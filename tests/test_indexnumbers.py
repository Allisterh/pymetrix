"""Index numbers (pymetrix.indexnumbers): rebasing, splicing, deflating, index formulas, chain-linking and contributions
to growth, against hand calculations with the formulas written out here; the formula functions; the dialog.

The references are hand calculations: the formulas of the IMF Quarterly National Accounts Manual (2017, chapter 8)
and the ILO/IMF Consumer Price Index Manual (2020), applied by hand (or by plain loops below) to small examples. The
manuals' published examples are in tests/test_qna_manual_examples.py and tests/test_cpi_manual_examples.py."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from pymetrix import (Dataset, chain_link, contributions_to_growth, deflate, implicit_deflator, link_factor, price_index,
                      price_update_weights, quantity_index, rebase, splice, with_chain_linked, with_contributions, with_index)
from pymetrix.errors import DataError, SpecificationError
from pymetrix.expr import ExpressionError
from pymetrix.indexnumbers import CONTRIBUTION_METHODS, fisher_contributions

# -- the two-product example of the help page (annual) -----------------------------------------------------------------

YEARS = pd.period_range("2001", periods=3, freq="Y")
P_ANNUAL = pd.DataFrame({"a": [1.0, 1.2, 1.5], "b": [2.0, 2.1, 2.0]}, index=YEARS)
Q_ANNUAL = pd.DataFrame({"a": [10.0, 11.0, 12.0], "b": [5.0, 6.0, 8.0]}, index=YEARS)
V_ANNUAL = P_ANNUAL * Q_ANNUAL  # 20, 25.8, 34


def _quarterly():
    """Two items over 2001Q1-2003Q4 (three complete years) and 2004Q1-Q2."""
    quarters = pd.period_range("2001Q1", periods=14, freq="Q")
    qa = [10, 11, 9, 12, 12, 13, 11, 14, 13, 15, 12, 16, 15, 16]
    qb = [20, 19, 22, 21, 23, 22, 25, 24, 26, 25, 27, 26, 28, 27]
    pa = [1.0, 1.02, 1.05, 1.04, 1.08, 1.10, 1.12, 1.15, 1.18, 1.20, 1.21, 1.25, 1.27, 1.30]
    pb = [2.0, 1.98, 1.95, 1.97, 1.94, 1.90, 1.92, 1.88, 1.86, 1.85, 1.83, 1.80, 1.78, 1.79]
    q = pd.DataFrame({"a": qa, "b": qb}, index=quarters, dtype=float)
    p = pd.DataFrame({"a": pa, "b": pb}, index=quarters, dtype=float)
    return q, p


def _by_hand(q, p, method, reference, year_of=None, n=4):
    """The QNA Manual's chain-linking (chapter 8), in plain loops over the items: annual average prices
    pbar(y) = sum_q v / sum_q q; W(y, q) = sum_i q_i(y, q) pbar_i(y - 1) (the first year at its own prices);
    X(y, q) = sum_i q_i(y, q) pbar_i(y); then the three linking rules and the reference year's scaling. ``year_of``
    names each period's year (a fiscal year), ``n`` periods to a year; the data start with a whole year."""
    years = [year_of(per) if year_of else per.year for per in q.index]
    items = list(q.columns)
    complete = [y for y in sorted(set(years)) if years.count(y) == n]
    pbar = {y: {i: sum(p[i].iloc[t] * q[i].iloc[t] for t in range(len(years)) if years[t] == y)
                / sum(q[i].iloc[t] for t in range(len(years)) if years[t] == y) for i in items} for y in complete}
    first = complete[0]
    W = [sum(q[i].iloc[t] * pbar[max(years[t] - 1, first)][i] for i in items) for t in range(len(years))]
    X = [sum(q[i].iloc[t] * pbar[years[t]][i] for i in items) if years[t] in pbar else math.nan for t in range(len(years))]
    V = [sum(p[i].iloc[t] * q[i].iloc[t] for i in items) for t in range(len(years))]
    CL = [math.nan] * len(years)
    if method == "annual-overlap":
        link = 1.0
        for y in sorted(set(years)):
            rows = [t for t in range(len(years)) if years[t] == y]
            for t in rows:
                CL[t] = link * W[t]
            if y in complete:
                link = sum(CL[t] for t in rows) / sum(V[t] for t in rows)  # CL_A(y) / V_A(y), applied to y + 1
    else:
        for t in range(len(years)):
            if years[t] == first:
                CL[t] = W[t]
            elif method == "one-period-overlap":
                q4 = max(s for s in range(len(years)) if years[s] == years[t] - 1)  # Q4 of the year before
                CL[t] = W[t] * CL[q4] / X[q4]
            else:  # over the year: the same quarter a year before
                CL[t] = W[t] * CL[t - n] / X[t - n]
    rows = [t for t in range(len(years)) if years[t] == reference]
    scale = sum(V[t] for t in rows) / sum(CL[t] for t in rows)
    return np.array(CL) * scale, W, V


# -- rebasing, splicing, deflating -----------------------------------------------------------------------------------


@pytest.mark.reference("rebase", ref="hand calculation (x / its average over the base x 100)", what="rebased values",
                       tol="1e-12")
def test_rebase_by_hand():
    quarters = pd.period_range("2019Q1", periods=8, freq="Q")
    x = pd.Series([90.0, 92, 94, 96, 98, 100, 102, 104], index=quarters)
    out = rebase(x, 2020)  # 2020's quarters average 101
    assert out.iloc[0] == pytest.approx(100 * 90 / 101, abs=1e-12) and out["2020"].mean() == pytest.approx(100)
    assert rebase(x, "2020Q2")["2020Q2"] == pytest.approx(100) and rebase(x, "2020Q2", value=1)["2019Q1"] == pytest.approx(0.9)
    assert rebase(x, "2019:2020").mean() == pytest.approx(100)  # a span: every period in it averaged
    assert rebase(x, ("2019Q4", "2020Q1")).iloc[0] == pytest.approx(100 * 90 / 97)
    frame = rebase(pd.DataFrame({"x": x, "y": 2 * x}), 2019)
    assert frame["x"].tolist() == pytest.approx(frame["y"].tolist())  # each column on its own base
    monthly = pd.Series(np.arange(1.0, 25.0), index=pd.period_range("2020-01", periods=24, freq="M"))
    assert rebase(monthly, 2021)["2021"].mean() == pytest.approx(100) and rebase(monthly, "2020-06")["2020-06"] == 100
    with pytest.raises(DataError, match="no period"):
        rebase(x, 2030)
    with pytest.raises(DataError, match="no period"):
        rebase(pd.Series([1.0, 2.0], index=pd.period_range("2019", periods=2, freq="Y")), "2019Q1")
    with pytest.raises(SpecificationError, match="not a period"):
        rebase(x, "soon")
    with pytest.raises(DataError, match="missing"):
        rebase(x.where(x != 98), 2020)


@pytest.mark.reference("splice", "link_factor", ref="hand calculation (ratio and difference links at an overlap)",
                       what="spliced values and the link factor", tol="1e-12")
def test_splice_by_hand():
    old = pd.Series([50.0, 51, 52, 53, 54], index=pd.period_range("2019Q1", periods=5, freq="Q"), name="old")
    new = pd.Series([106.0, 108, 111], index=pd.period_range("2019Q4", periods=3, freq="Q"), name="new")
    # the first period both have is 2019Q4: k = 106 / 53 = 2, the old series doubled before it
    out = splice(old, new)
    assert out.tolist() == pytest.approx([100, 102, 104, 106, 108, 111]) and out.attrs["link_factor"] == 2.0
    assert link_factor(old, new) == 2.0 and out.name == "new"
    # forward: the old level kept, the new series divided by 2 after the overlap
    assert splice(old, new, backcast=False).tolist() == pytest.approx([50, 51, 52, 53, 54, 55.5])
    # over a span: k = mean(106, 108) / mean(53, 54) = 214 / 107 = 2
    assert link_factor(old, new, "2019Q4:2020Q1") == pytest.approx(2.0)
    # the difference: 106 - 53 = 53 added to the old values
    diff = splice(old, new, method="difference")
    assert diff.tolist() == pytest.approx([103, 104, 105, 106, 108, 111]) and diff.attrs["link_factor"] == 53
    assert splice(old, new, "2020Q1", method="difference", backcast=False).tolist() == pytest.approx([50, 51, 52, 53, 54, 57])
    with pytest.raises(DataError, match="no period in common"):
        splice(old["2019Q1":"2019Q2"], new)
    with pytest.raises(DataError, match="do not both have"):
        splice(old, new, "2019")
    with pytest.raises(SpecificationError, match="method"):
        splice(old, new, method="chain")


@pytest.mark.reference("deflate", "implicit_deflator", ref="hand calculation (nominal x 100 / price index; 100 nominal / real)",
                       what="real values and the deflator", tol="1e-12")
def test_deflate_by_hand():
    years = pd.period_range("2019", periods=3, freq="Y")
    nominal = pd.Series([200.0, 220, 250], index=years)
    price = pd.Series([1.0, 1.1, 1.25], index=years)
    assert deflate(nominal, price, value=1).tolist() == pytest.approx([200, 200, 200])
    real = deflate(nominal, price, base=2020)  # in 2020 prices: the index rebased to 100 in 2020 first
    assert real.tolist() == pytest.approx([220, 220, 220])
    assert real["2020"] == pytest.approx(nominal["2020"])  # equal to the nominal value in the base year
    assert implicit_deflator(nominal, real).tolist() == pytest.approx([100 / 1.1, 100, 125 / 1.1])
    assert deflate(pd.DataFrame({"x": nominal, "y": 2 * nominal}), price, base=2019, value=1)["y"].tolist() == pytest.approx([400] * 3)


# -- index formulas --------------------------------------------------------------------------------------------------


@pytest.mark.reference("price_index", "quantity_index",
                       ref="hand calculation of the Laspeyres, Paasche, Fisher and Törnqvist formulas (ILO/IMF CPI Manual 2020)",
                       what="fixed-base and chained price and quantity indices", tol="1e-12")
def test_index_formulas_by_hand():
    p, q = P_ANNUAL, Q_ANNUAL
    # year 2 on year 1, by hand
    las = (1.2 * 10 + 2.1 * 5) / (1 * 10 + 2 * 5)  # 22.5 / 20 = 1.125
    paa = (1.2 * 11 + 2.1 * 6) / (1 * 11 + 2 * 6)  # 25.8 / 23
    s0, s1 = np.array([10, 10]) / 20, np.array([13.2, 12.6]) / 25.8
    tor = math.exp(sum(0.5 * (s0 + s1) * np.log([1.2 / 1.0, 2.1 / 2.0])))
    expected = {"laspeyres": las, "paasche": paa, "fisher": math.sqrt(las * paa), "tornqvist": tor}
    for formula, value in expected.items():
        out = price_index(p, q, formula=formula)
        assert out.iloc[0] == pytest.approx(100, abs=1e-12) and out.iloc[1] == pytest.approx(100 * value, abs=1e-12), formula
        assert price_index(p, values=p * q, formula=formula).tolist() == pytest.approx(out.tolist(), abs=1e-12)
    # fixed base, year 3 on year 1: Laspeyres (1.5 * 10 + 2 * 5) / 20
    assert price_index(p, q, formula="laspeyres").iloc[2] == pytest.approx(100 * 25 / 20, abs=1e-12)
    # chained: year 3 on year 2 linked on: Laspeyres (1.5 * 11 + 2 * 6) / 25.8
    chained = price_index(p, q, formula="laspeyres", chained=True)
    assert chained.iloc[2] == pytest.approx(100 * las * (1.5 * 11 + 2 * 6) / 25.8, abs=1e-12)
    # quantity indices swap the roles: Laspeyres sum p0 q1 / sum p0 q0 = 23 / 20
    assert quantity_index(p, q, formula="laspeyres").iloc[1] == pytest.approx(115, abs=1e-12)
    assert quantity_index(p, q, formula="paasche").iloc[1] == pytest.approx(100 * 25.8 / 22.5, abs=1e-12)
    # Fisher passes the factor reversal test: P x Q = the value ratio, every period, fixed-base and chained
    for chain in (False, True):
        ratio = price_index(p, q, chained=chain) * quantity_index(p, q, chained=chain) / 1e4
        value_ratio = (p * q).sum(axis=1) / (p * q).sum(axis=1).iloc[0]
        assert ratio.tolist() == pytest.approx(value_ratio.tolist(), abs=1e-12)
    # a base as reference: 100 at year 2; a span as base: each item's unit value over it as reference prices
    assert price_index(p, q, base=2002).iloc[1] == pytest.approx(100)
    span = price_index(p, q, formula="laspeyres", base="2001:2002")
    p0 = (p * q).iloc[:2].sum() / q.iloc[:2].sum()
    q0 = q.iloc[:2].mean()
    raw = (p * q0).sum(axis=1) / (p0 * q0).sum()
    assert span.tolist() == pytest.approx((100 * raw / raw.iloc[:2].mean()).tolist(), abs=1e-12)
    with pytest.raises(SpecificationError, match="formula"):
        price_index(p, q, formula="carli")
    with pytest.raises(SpecificationError, match="one of the two"):
        price_index(p)


# -- chain-linking ---------------------------------------------------------------------------------------------------


@pytest.mark.reference("chain_link", ref="hand calculation of the IMF QNA Manual 2017 (ch. 8) annual-overlap, one-period-overlap "
                       "and over-the-year chain-linking formulas", what="chain-linked volumes and their discrepancy", tol="1e-10")
def test_chain_linking_by_hand():
    # the help page's annual example: 20, 20 x 23 / 20, 23 x 31.2 / 25.8; components at year-1 prices
    cl = chain_link(V_ANNUAL, P_ANNUAL, reference=2001)
    assert cl["total"].tolist() == pytest.approx([20, 23, 23 * 31.2 / 25.8], abs=1e-12)
    assert cl["a"].tolist() == pytest.approx([10, 11, 12]) and cl["b"].tolist() == pytest.approx([10, 12, 16])
    assert cl["discrepancy"].tolist() == pytest.approx([0, 0, 23 * 31.2 / 25.8 - 28], abs=1e-12)
    # referenced to 2003: its sum is its current-price value, 34
    assert chain_link(V_ANNUAL, P_ANNUAL, reference=2003)["total"].iloc[2] == pytest.approx(34)
    # quarterly: the three techniques against plain loops
    q, p = _quarterly()
    for method in ("annual-overlap", "one-period-overlap", "over-the-year"):
        for reference in (2001, 2002):
            expected, _, _ = _by_hand(q, p, method, reference)
            got = chain_link(quantities=q, prices=p, method=method, reference=reference)
            assert np.allclose(got["total"].to_numpy(), expected, rtol=1e-12, equal_nan=True), (method, reference)
            for item in ("a", "b"):
                one, _, _ = _by_hand(q[[item]], p[[item]], method, reference)
                assert np.allclose(got[item].to_numpy(), one, rtol=1e-12, equal_nan=True), (method, item)
            total = got["a"] + got["b"]
            assert np.allclose(got["discrepancy"], got["total"] - total, atol=1e-12)
            ref_rows = got.index.year == reference
            assert got["total"][ref_rows].sum() == pytest.approx((p * q)[ref_rows].sum().sum(), rel=1e-12)
    # the three agree in the first year; the over-the-year and one-quarter overlap ones in every Q4
    ao, qo, oty = (chain_link(quantities=q, prices=p, method=m)["total"] for m in
                   ("annual-overlap", "one-period-overlap", "over-the-year"))
    assert np.allclose(ao.iloc[:4], qo.iloc[:4]) and np.allclose(qo.iloc[:4], oty.iloc[:4])
    q4 = q.index.quarter == 4
    assert np.allclose(qo[q4], oty[q4], rtol=1e-12)
    # annual overlap: the quarters add up to the annual chain-linked Laspeyres of the annual data
    annual_v, annual_q = (p * q).groupby(q.index.year).sum(), q.groupby(q.index.year).sum()
    annual = (annual_v / annual_q).iloc[:3]  # annual average prices
    years = pd.period_range("2001", periods=3, freq="Y")
    annual_cl = chain_link(annual_v.iloc[:3].set_axis(years), annual.set_axis(years))["total"]
    sums = ao.groupby(ao.index.year).sum().iloc[:3]
    assert np.allclose(sums.to_numpy(), annual_cl.to_numpy(), rtol=1e-12)
    # additive in the reference year (annually) and in the quarters of the year after it
    cl = chain_link(quantities=q, prices=p, reference=2002)
    assert abs(cl["discrepancy"]["2002"].sum()) < 1e-10 and np.allclose(cl["discrepancy"]["2003"], 0, atol=1e-10)
    assert not np.allclose(cl["discrepancy"]["2001"], 0, atol=1e-6)  # but not before
    # values at previous-year prices give the same quarters after the first year
    pyp = q * p.shift(0)  # placeholder shape; replaced below by the components' own values at previous-year prices
    for item in ("a", "b"):
        _, Wi, _ = _by_hand(q[[item]], p[[item]], "annual-overlap", 2002)
        pyp[item] = Wi
    from_pyp = chain_link(p * q, previous_year_prices=pyp, reference=2002)
    assert np.allclose(from_pyp["total"]["2002":], cl["total"]["2002":], rtol=1e-12)
    assert from_pyp["total"]["2001"].sum() == pytest.approx(cl["total"]["2001"].sum())  # the first year spread pro rata
    with pytest.raises(SpecificationError, match="own year's average prices"):
        chain_link(p * q, previous_year_prices=pyp, method="one-period-overlap")
    with pytest.raises(DataError, match="reference year"):
        chain_link(quantities=q, prices=p, reference=2004)  # incomplete
    with pytest.raises(SpecificationError, match="method"):
        chain_link(quantities=q, prices=p, method="annual")


def _april(per):
    """The April-March year a quarter or month falls in, named by the calendar year it ends in (pandas' Y-MAR)."""
    return per.start_time.year + (per.start_time.month >= 4)


@pytest.mark.reference("chain_link", ref="hand calculation of the IMF QNA Manual 2017 (ch. 8) chain-linking formulas on April-March "
                       "fiscal years", what="chain-linked volumes on fiscal years", tol="1e-12")
def test_chain_linking_on_fiscal_years_by_hand():
    q, p = _quarterly()
    q, p = q.loc["2001Q2":], p.loc["2001Q2":]  # April-March years 2002, 2003, 2004 complete, and 2005's first quarter
    for method in ("annual-overlap", "one-period-overlap", "over-the-year"):
        for reference in (2002, 2003):
            expected, _, _ = _by_hand(q, p, method, reference, year_of=_april)
            got = chain_link(quantities=q, prices=p, method=method, reference=reference, year_start=4)
            assert got.notna().all().all()
            assert np.allclose(got["total"].to_numpy(), expected, rtol=1e-12, equal_nan=True), (method, reference)
            for item in ("a", "b"):
                one, _, _ = _by_hand(q[[item]], p[[item]], method, reference, year_of=_april)
                assert np.allclose(got[item].to_numpy(), one, rtol=1e-12, equal_nan=True), (method, item)
            fy = np.array([_april(per) for per in q.index])
            assert got["total"][fy == reference].sum() == pytest.approx((p * q)[fy == reference].sum().sum(), rel=1e-12)
        calendar = chain_link(quantities=q, prices=p, method=method, reference="2002Q2")
        fiscal = chain_link(quantities=q, prices=p, method=method, reference="2002Q2", year_start="april")
        assert np.nanmax(np.abs(fiscal["total"] - calendar["total"])) > 0.01, method  # a different answer from calendar years
        assert fiscal.attrs["year_start"] == 4 and fiscal.attrs["reference"] == 2003 and calendar.attrs["reference"] == 2002
        assert fiscal.attrs["link_period"] == "the quarter ending in March" and fiscal.attrs["method"] == method
    fy = np.array([_april(per) for per in q.index])
    ao, qo, oty = (chain_link(quantities=q, prices=p, method=m, year_start=4)["total"] for m in
                   ("annual-overlap", "one-period-overlap", "over-the-year"))
    # the one-quarter overlap and over the year agree in the last quarter of every fiscal year (January-March)
    last = q.index.quarter == 1
    assert np.allclose(qo[last], oty[last], rtol=1e-12) and not np.allclose(qo[~last].iloc[4:], oty[~last].iloc[4:])
    # annual overlap: the quarters add up to the annual chain-linked Laspeyres of the fiscal-year data
    full = fy <= 2004
    annual_v, annual_q = (p * q)[full].groupby(fy[full]).sum(), q[full].groupby(fy[full]).sum()
    years = pd.period_range("2002", periods=3, freq="Y-MAR")
    annual_cl = chain_link(annual_v.set_axis(years), (annual_v / annual_q).set_axis(years))["total"]
    assert np.allclose(ao[full].groupby(fy[full]).sum().to_numpy(), annual_cl.to_numpy(), rtol=1e-12)
    # additive in the reference year (its sum) and in each quarter of the year after it, as with calendar years
    cl = chain_link(quantities=q, prices=p, reference="2002/03", year_start=4)
    assert cl.attrs["reference"] == 2003
    assert abs(cl["discrepancy"][fy == 2003].sum()) < 1e-10 and np.allclose(cl["discrepancy"][fy == 2004], 0, atol=1e-10)
    assert not np.allclose(cl["discrepancy"][fy == 2002], 0, atol=1e-6)
    # the contributions to the fiscal-year volume's growth add up to it, across the fiscal year's boundary too
    c = contributions_to_growth(p * q, p, method="annual-overlap", year_start=4)
    assert np.nanmax(np.abs(c[["a", "b"]].sum(axis=1) - c["total"])) < 1e-12
    assert np.allclose(c["total"].iloc[1:], 100 * ao.pct_change().iloc[1:], atol=1e-12, equal_nan=True)
    assert c.attrs["year_start"] == 4
    with pytest.raises(DataError, match="reference year 2001 .*April"):
        chain_link(quantities=q, prices=p, reference=2001, year_start=4)
    with pytest.raises(SpecificationError, match="do not start in May"):
        chain_link(quantities=q, prices=p, year_start=5)
    with pytest.raises(SpecificationError, match="year_start is a month"):
        chain_link(quantities=q, prices=p, year_start="smarch")
    with pytest.raises(SpecificationError, match="annual-overlap"):
        contributions_to_growth(p * q, p, method="fisher", year_start=4)
    with pytest.raises(SpecificationError, match="quarterly and monthly"):
        chain_link(V_ANNUAL, P_ANNUAL, year_start=7)
    with pytest.raises(SpecificationError, match="year_start too"):
        chain_link(quantities=q, prices=p, reference="2002/03")


@pytest.mark.reference("chain_link", ref="hand calculation of the IMF QNA Manual 2017 (ch. 8) chain-linking formulas on July-June "
                       "years of monthly data", what="chain-linked volumes", tol="1e-12")
def test_chain_linking_monthly_data_on_july_june_years():
    months = pd.period_range("2010-07", periods=40, freq="M")  # three July-June years and four months
    rng = np.random.default_rng(7)
    q = pd.DataFrame({"a": 10 + rng.random(40).cumsum(), "b": 30 - 0.2 * np.arange(40) + rng.random(40)}, index=months)
    p = pd.DataFrame({"a": 1 + 0.01 * np.arange(40), "b": 2 - 0.005 * np.arange(40) + 0.02 * rng.random(40)}, index=months)

    def july(per):
        return per.start_time.year + (per.start_time.month >= 7)

    for method in ("annual-overlap", "one-period-overlap", "over-the-year"):
        expected, _, _ = _by_hand(q, p, method, 2012, year_of=july, n=12)
        got = chain_link(quantities=q, prices=p, method=method, reference=2012, year_start=7)
        assert np.allclose(got["total"].to_numpy(), expected, rtol=1e-12, equal_nan=True), method
    june = months.month == 6
    qo, oty = (chain_link(quantities=q, prices=p, method=m, year_start="July")["total"] for m in ("one-period-overlap", "over-the-year"))
    assert np.allclose(qo[june], oty[june], rtol=1e-12)  # the one-month overlap links at June
    assert chain_link(quantities=q, prices=p, year_start=7).attrs["link_period"] == "June"


def test_year_start_january_is_the_calendar_year_exactly():
    q, p = _quarterly()
    months = pd.period_range("2001-01", periods=30, freq="M")
    qm = pd.DataFrame({"a": np.linspace(10, 14, 30), "b": np.linspace(20, 17, 30) + np.sin(np.arange(30))}, index=months)
    pm = pd.DataFrame({"a": np.linspace(1, 1.2, 30), "b": np.linspace(2, 1.9, 30)}, index=months)
    for quantities, prices in ((q, p), (qm, pm), (Q_ANNUAL, P_ANNUAL)):
        for method in ("annual-overlap", "one-period-overlap", "over-the-year"):
            today = chain_link(quantities=quantities, prices=prices, method=method)
            for january in (1, "january", "Jan", None):
                pd.testing.assert_frame_equal(chain_link(quantities=quantities, prices=prices, method=method, year_start=january),
                                              today, check_exact=True)
        pd.testing.assert_frame_equal(contributions_to_growth(prices * quantities, prices, method="annual-overlap", year_start=1),
                                      contributions_to_growth(prices * quantities, prices, method="annual-overlap"), check_exact=True)


# -- contributions to growth -----------------------------------------------------------------------------------------


@pytest.mark.reference("contributions_to_growth", ref="hand calculation (BEA Fisher contributions, Reinsdorf, Diewert and Ehemann "
                       "2002; IMF QNA Manual 2017 annual-overlap contributions)", what="contributions adding up to the growth",
                       tol="1e-12")
def test_contributions_by_hand():
    # annual example: year 3, A (12 x 1.2 - 13.2) / 25.8, B (8 x 2.1 - 12.6) / 25.8
    c = contributions_to_growth(V_ANNUAL, P_ANNUAL, method="annual-overlap")
    assert c.loc[YEARS[1]].tolist() == pytest.approx([5, 10, 15], abs=1e-12)
    assert c.loc[YEARS[2], "a"] == pytest.approx(100 * (14.4 - 13.2) / 25.8, abs=1e-12)
    assert c.loc[YEARS[2], "b"] == pytest.approx(100 * (16.8 - 12.6) / 25.8, abs=1e-12)
    assert np.isnan(c.iloc[0]).all()
    q, p = _quarterly()
    for method in ("fisher", "annual-overlap", "laspeyres"):
        c = contributions_to_growth(p * q, p, method=method)
        parts = c[["a", "b"]].sum(axis=1)
        assert np.nanmax(np.abs(parts - c["total"])) < 1e-12, method  # they add up
    # Fisher: the total is the chained Fisher quantity index's growth
    fisher = contributions_to_growth(p * q, p, method="fisher")
    growth = 100 * quantity_index(p, q, chained=True).pct_change()
    assert np.allclose(fisher["total"].iloc[1:], growth.iloc[1:], atol=1e-12)
    # by hand for one quarter (2001Q2 on Q1): V0 = (10, 40); r = (1.1, 0.95); p = (1.02, 0.99)
    v0, r, pr = np.array([10.0, 40.0]), np.array([1.1, 0.95]), np.array([1.02, 0.99])
    big_p = math.sqrt((v0 @ pr / v0.sum()) * ((v0 * pr * r).sum() / (v0 * r).sum()))
    w = (pr / big_p + 1) * v0
    assert fisher.iloc[1][["a", "b"]].tolist() == pytest.approx((100 * w * (r - 1) / w.sum()).tolist(), abs=1e-12)
    Q, C = fisher_contributions(v0, r, pr)
    assert C.sum() == pytest.approx(Q - 1, abs=1e-15)
    # annual overlap: the total is the chain-linked volume's growth, across the year boundary too
    ao = contributions_to_growth(p * q, p, method="annual-overlap")
    cl = chain_link(quantities=q, prices=p)["total"]
    assert np.allclose(ao["total"].iloc[1:], 100 * cl.pct_change().iloc[1:], atol=1e-12)
    # ... each component's by the QNA Manual's equations (29) and (30), from the chain-linked volumes x (components)
    # and z (total) and the annual chain deflators D = current prices / chain volume
    linked = chain_link(quantities=q, prices=p)
    def yearly(s):
        return s.groupby(s.index.year).sum()

    rel = {k: (yearly((p * q)[k]) / yearly(linked[k])) / (yearly((p * q).sum(axis=1)) / yearly(linked["total"]))
           for k in ("a", "b")}
    z = linked["total"]
    for t in ("2002Q3", "2003Q2", "2004Q2"):  # equation (29): within the year
        s = linked.index.get_loc(t)
        for k in ("a", "b"):
            x, y = linked[k], linked.index[s].year
            assert ao.iloc[s][k] == pytest.approx(100 * (x.iloc[s] - x.iloc[s - 1]) / z.iloc[s - 1] * rel[k][y - 1], abs=1e-12)
    for t, adjusted in (("2002Q1", False), ("2003Q1", True), ("2004Q1", True)):  # equation (30): across the year boundary
        s = linked.index.get_loc(t)
        y = linked.index[s].year
        for k in ("a", "b"):
            x = linked[k]
            share = x.iloc[s - 1] / z.iloc[s - 1] - yearly(x)[y - 1] / yearly(z)[y - 1]
            change = rel[k][y - 1] - rel[k][y - 2] if adjusted else 0.0  # into the year after the first: none
            expected = 100 * ((x.iloc[s] - x.iloc[s - 1]) / z.iloc[s - 1] * rel[k][y - 1] + share * change)
            assert ao.iloc[s][k] == pytest.approx(expected, abs=1e-12), (t, k)
    # Laspeyres chained period to period: s_i (r_i - 1)
    las = contributions_to_growth(p * q, p, method="laspeyres")
    assert las.iloc[1][["a", "b"]].tolist() == pytest.approx((100 * v0 * (r - 1) / v0.sum()).tolist(), abs=1e-12)
    with pytest.raises(DataError, match="positive"):
        fisher_contributions([1.0, -2.0], [1.0, 1.0])


def test_the_nowcast_bridges_use_the_same_fisher_decomposition():
    from pymetrix.nowcast_components import chained_contributions

    v, x, p = np.array([60.0, 20, 25, -5]), np.array([2.0, 8.0, -3.0, 6.0]), np.array([1.01, 0.99, 1.02, 1.0])
    total, parts = chained_contributions(x, v, p, "percent", 400.0)
    Q, C = fisher_contributions(v, 1 + x / 400, p)
    assert total == pytest.approx(400 * (Q - 1)) and parts.tolist() == pytest.approx((400 * C).tolist())


# -- formula functions -------------------------------------------------------------------------------------------------


def _data():
    quarters = pd.period_range("2019Q1", periods=8, freq="Q")
    return Dataset.from_frame(pd.DataFrame({"cpi": [90.0, 92, 94, 96, 98, 100, 102, 104], "y": np.arange(200.0, 208.0),
                                 "old": [50.0, 51, 52, 53, np.nan, np.nan, np.nan, np.nan],
                                 "new": [np.nan, np.nan, np.nan, 106, 108, 111, 112, 113]}, index=quarters))


def test_rebase_splice_and_deflate_are_formula_functions():
    data = _data()
    out = data.derive(c20="rebase(cpi, 2020)", c1='rebase(cpi, "2020Q2", 1)', joined="splice(old, new)",
                      fwd='splice(old, new, "2019Q4", "difference", "forward")', real="deflate(y, cpi, 2020)")
    f = out.frame
    assert f["c20"].tolist() == pytest.approx(rebase(data["cpi"], 2020).tolist())
    assert f["c1"]["2020Q2"] == 1.0
    assert f["joined"].tolist() == pytest.approx([100, 102, 104, 106, 108, 111, 112, 113])
    assert f["fwd"].tolist() == pytest.approx([50, 51, 52, 53, 55, 58, 59, 60])
    assert f["real"].tolist() == pytest.approx(deflate(data["y"], data["cpi"], base=2020).tolist())
    # derived: they follow their inputs
    edited = out.with_series(cpi=data["cpi"] * 2)
    assert edited.frame["c20"].tolist() == pytest.approx(f["c20"].tolist())
    assert edited.frame["real"].tolist() == pytest.approx(f["real"].tolist())
    from pymetrix.expr import parse_expression

    for text in ('rebase(cpi, 2020)', 'rebase(cpi, "2020Q1", 1)', 'splice(old, new, "2015", "difference", "forward")',
                 'deflate(y, cpi, "2019:2020", 1)'):
        assert str(parse_expression(text)) == text  # printed back as typed
    for bad, message in (("rebase(cpi)", "takes"), ("rebase(cpi, y)", "after the series"), ("rebase(cpi, 2020.5)", "a year"),
                         ("d(rebase(cpi, 2020))", "cannot be lagged"), ('rebase("2020", cpi)', "takes"),
                         ("deflate(y, cpi, 2020, x)", "a number")):
        with pytest.raises(ExpressionError, match=message):
            data.eval(bad)
    with pytest.raises(ExpressionError, match="no period"):
        data.eval("rebase(cpi, 2030)")


def test_the_formula_functions_work_within_each_entity_of_a_panel():
    rows = []
    for country, scale in (("fr", 1.0), ("de", 3.0)):
        for i, per in enumerate(pd.period_range("2019Q1", periods=8, freq="Q")):
            rows.append({"country": country, "time": per, "cpi": scale * (90 + 2 * i)})
    panel = Dataset.from_frame(pd.DataFrame(rows), time="time", entity="country")
    out = panel.derive(c20="rebase(cpi, 2020)").frame["c20"]
    assert out.loc["fr"].tolist() == pytest.approx(out.loc["de"].tolist())  # each on its own base
    assert out.loc["de"]["2020"].mean() == pytest.approx(100)


def test_models_and_derivatives_refuse_them():
    from pymetrix import Equation, Model
    from pymetrix.models.solvers import ModelError
    from pymetrix.expr import Name, diff, parse_expression
    from pymetrix.expr.compile import compilable

    node = parse_expression("rebase(cpi, 2020) * y")
    assert not compilable(node)
    with pytest.raises(ExpressionError, match="whole series"):
        diff(node, Name("cpi"))
    with pytest.raises(ModelError, match="whole series"):
        Model([Equation("y = 0.5*y[-1] + rebase(x, 2020)")])


# -- on a dataset, and the dialog ------------------------------------------------------------------------------------


def _accounts():
    q, p = _quarterly()
    frame = pd.concat([(p * q), p.add_prefix("p_"), q.add_prefix("q_")], axis=1)
    return Dataset.from_frame(frame), q, p


def test_the_dataset_functions_add_series():
    data, q, p = _accounts()
    out = with_index(data, "pi", ["p_a", "p_b"], values=["a", "b"], formula="tornqvist", chained=True)
    assert out["pi"].tolist() == pytest.approx(price_index(p, q, formula="tornqvist", chained=True).tolist())
    out = with_chain_linked(data, "vol", ["a", "b"], ["p_a", "p_b"], method="over-the-year", reference=2002, components=True)
    cl = chain_link(p * q, p, method="over-the-year", reference=2002)
    assert np.allclose(out["vol"], cl["total"], equal_nan=True) and np.allclose(out["vol_a"], cl["a"], equal_nan=True)
    assert np.allclose(out["vol_discrepancy"], cl["discrepancy"], equal_nan=True)
    out = with_contributions(data, "g", "a, b", "p_a, p_b")
    c = contributions_to_growth(p * q, p)
    assert np.allclose(out["g"], c["total"], equal_nan=True) and np.allclose(out["g_b"], c["b"], equal_nan=True)
    with pytest.raises(Exception, match="no series"):
        with_index(data, "pi", ["p_a", "nope"], values=["a", "b"])


def test_the_dialog_records_steps_that_replay(tmp_path):
    from pymetrix.commands import IndexNumbers, Session, load_project, save_project

    data, q, p = _accounts()
    s = Session()
    s.objects["data"] = data
    s.run(IndexNumbers("pa20", "rebase", series="p_a", base="2002"))
    s.run(IndexNumbers("joined", "splice", old="p_a", new="p_b", at="2002", splice_method="difference", backcast=False))
    s.run(IndexNumbers("real_a", "deflate", series="a", price="p_a", base="2002Q1"))
    s.run(IndexNumbers("defl", "implicit-deflator", series="a", real="real_a"))
    s.run(IndexNumbers("pf", "index", values="a, b", prices="p_a, p_b", chained=True))
    s.run(IndexNumbers("vol", "chain-link", values="a, b", prices="p_a, p_b", linking="one-period-overlap", reference="2002",
                       components=True))
    s.run(IndexNumbers("g", "contributions", values="a, b", prices="p_a, p_b", contribution_method="annual-overlap"))
    after = s["data"]
    assert after["pa20"]["2002"].mean() == pytest.approx(100)
    assert after["joined"].tolist() == pytest.approx(splice(data["p_a"], data["p_b"], "2002", method="difference", backcast=False).tolist())
    assert after["defl"]["2002Q1"] == pytest.approx(100)
    assert np.allclose(after["vol"], chain_link(p * q, p, method="one-period-overlap", reference=2002)["total"], equal_nan=True)
    assert {"vol_a", "vol_b", "vol_discrepancy", "g", "g_a", "g_b"} <= set(after.names)
    script = s.script()
    assert "rebase(p_a, 2002)" in script and "with_chain_linked(" in script and "method='one-period-overlap'" in script
    ns = {"data": data}
    exec(script, ns)  # noqa: S102 - the session's own script
    pd.testing.assert_frame_equal(ns["data"].frame, after.frame)
    reopened = load_project(save_project(s, tmp_path / "index.pymx"))
    pd.testing.assert_frame_equal(reopened["data"].frame, after.frame)
    problems = IndexNumbers("x", "rebase", series="p_a").validate(s)
    assert problems == ["give the base"]
    assert IndexNumbers("pa20", "rebase", series="p_a", base="2002").validate(s)[0].startswith("data already has")
    assert "no series 'zz' in data" in IndexNumbers("v", "chain-link", values="a, zz", prices="p_a, p_b").validate(s)


# -- panels ------------------------------------------------------------------------------------------------------------


def _panel(missing=None):
    """Three countries' accounts: fr as the quarterly example, de scaled and with other prices, it starting a year
    later; ``missing``, a country whose component b is never observed."""
    q, p = _quarterly()
    frames = []
    for country, scale, tilt, start in (("fr", 1.0, 0.0, 0), ("de", 3.0, 0.02, 0), ("it", 0.5, -0.01, 4)):
        pc = p * (1 + tilt * np.arange(len(p)))[:, None]
        qc = q * scale
        frame = pd.concat([pc * qc, pc.add_prefix("p_"), qc.add_prefix("q_")], axis=1).iloc[start:]
        if country == missing:
            frame[["b", "q_b"]] = np.nan
        frames.append(frame.rename_axis("time").reset_index().assign(country=country))
    return Dataset.from_frame(pd.concat(frames, ignore_index=True), time="time", entity="country")


def _each(panel, step):
    """``step`` run on each country's time series alone, put back on the panel's rows."""
    out = {}
    for country in ("fr", "de", "it"):
        alone = step(panel.entity(country)).frame
        for name in alone.columns:
            out.setdefault(name, pd.Series(np.nan, index=panel.frame.index))
            rows = panel.frame.index.get_level_values("country") == country
            times = panel.frame.index[rows].get_level_values("time")
            out[name][rows] = alone[name].reindex(times).to_numpy()
    return pd.DataFrame(out)


def test_the_dataset_functions_work_within_each_entity_of_a_panel():
    panel = _panel()
    assert panel.kind == "panel"
    steps = (
        lambda d: with_index(d, "pi", ["p_a", "p_b"], values=["a", "b"], formula="tornqvist", chained=True),
        lambda d: with_index(d, "qi", "p_a p_b", "q_a q_b", kind="quantity", formula="laspeyres", base=2003),
        lambda d: with_chain_linked(d, "vol", ["a", "b"], ["p_a", "p_b"], method="over-the-year", components=True),
        lambda d: with_chain_linked(d, "fy", ["a", "b"], ["p_a", "p_b"], reference=2004, year_start=4),
        lambda d: with_contributions(d, "g", "a, b", "p_a, p_b"),
        lambda d: with_contributions(d, "ga", "a, b", "p_a, p_b", method="annual-overlap", year_start="april"),
    )
    for step in steps:
        got = step(panel).frame
        expected = _each(panel, step)
        pd.testing.assert_frame_equal(got[expected.columns], expected, check_exact=False, rtol=1e-12, atol=1e-12)
    # each entity on its own reference: every country's chain-linked volume sums to its own value in its first year
    vol = with_chain_linked(panel, "vol", ["a", "b"], ["p_a", "p_b"]).frame
    for country, first in (("fr", "2001"), ("de", "2001"), ("it", "2002")):
        part = vol.xs(country, level="country")
        assert part["vol"][first].sum() == pytest.approx(part[["a", "b"]].loc[first].sum().sum(), rel=1e-12)
    assert vol.xs("it", level="country")["vol"].notna().all()  # it's own years, not fr's
    with pytest.raises(DataError, match="country=it: the reference year 2001"):
        with_chain_linked(panel, "vol", ["a", "b"], ["p_a", "p_b"], reference=2001)


def test_an_entity_with_a_missing_component_is_handled_as_a_single_series_is():
    panel = _panel(missing="de")
    # chain-linking refuses data with no complete year, naming the entity
    with pytest.raises(DataError, match="country=de: chain-linking needs at least one complete year"):
        with_chain_linked(panel, "vol", ["a", "b"], ["p_a", "p_b"])
    with pytest.raises(DataError, match="at least one complete year"):
        with_chain_linked(panel.entity("de"), "vol", ["a", "b"], ["p_a", "p_b"])
    # period-to-period contributions and indices are missing where a component is, as for one series
    for step in (lambda d: with_contributions(d, "g", "a, b", "p_a, p_b"),
                 lambda d: with_index(d, "qi", "p_a p_b", "q_a q_b", kind="quantity", chained=True)):
        got = step(panel).frame
        expected = _each(panel, step)
        pd.testing.assert_frame_equal(got[expected.columns], expected, check_exact=False, rtol=1e-12, atol=1e-12)
    g = with_contributions(panel, "g", "a, b", "p_a, p_b").frame
    assert g.xs("de", level="country")["g"].isna().all() and g.xs("fr", level="country")["g"].iloc[1:].notna().all()


def test_panel_steps_record_save_and_replay(tmp_path):
    from pymetrix.commands import IndexNumbers, Session, load_project, save_project

    panel = _panel()
    s = Session()
    s.objects["data"] = panel
    s.run(IndexNumbers("pf", "index", values="a, b", prices="p_a, p_b", chained=True))
    s.run(IndexNumbers("vol", "chain-link", values="a, b", prices="p_a, p_b", linking="one-period-overlap", reference="2003/04",
                       year_start="april", components=True))
    s.run(IndexNumbers("g", "contributions", values="a, b", prices="p_a, p_b", contribution_method="annual-overlap",
                       year_start="april"))
    after = s["data"]
    fr = after.entity("fr").frame
    q, p = _quarterly()
    expected = chain_link(p * q, p, method="one-period-overlap", reference=2004, year_start=4)
    assert np.allclose(fr["vol"], expected["total"], rtol=1e-12, equal_nan=True)
    script = s.script()
    assert "year_start=4" in script and script.count("year_start") == 2
    ns = {"data": panel}
    exec(script, ns)  # noqa: S102 - the session's own script
    pd.testing.assert_frame_equal(ns["data"].frame, after.frame)
    reopened = load_project(save_project(s, tmp_path / "panel.pymx"))
    pd.testing.assert_frame_equal(reopened["data"].frame, after.frame)
    # without the field set, the step is as before: no year_start written
    plain = IndexNumbers("v2", "chain-link", values="a, b", prices="p_a, p_b")
    assert "year_start" not in plain.to_code()
    assert IndexNumbers("g2", "contributions", values="a, b", prices="p_a, p_b", year_start="july").validate(s) == [
        "the year's first month is for contributions to the annual-overlap volume only"]


# -- Lowe and Young price indices ---------------------------------------------------------------------------------------


@pytest.mark.reference("price_index", ref="hand calculation of the Lowe and Young formulas (ILO et al. CPI Manual 2020, "
                       "paragraphs 9.53-9.58) and of price-updating weights (Table 9.2's method)",
                       what="Lowe and Young indices with a weight period other than the price reference period; "
                            "price-updated weights", tol="1e-12")
def test_lowe_and_young_by_hand():
    # weight period 2001 (b), price reference period 2002 (0): Lowe sum p_t q_b / sum p_0 q_b, Young sum s_b p_t / p_0
    lowe = price_index(P_ANNUAL, Q_ANNUAL, formula="lowe", weight_period=2001, base=2002)
    assert lowe.tolist() == pytest.approx([100 * 20 / 22.5, 100, 100 * 25 / 22.5], abs=1e-12)  # q_b = 10, 5
    young = price_index(P_ANNUAL, Q_ANNUAL, formula="young", weight_period=2001, base=2002)
    shares = np.array([10, 10]) / 20  # b's expenditure shares
    assert young.tolist() == pytest.approx([100 * (shares @ [1 / 1.2, 2 / 2.1]), 100, 100 * (shares @ [1.5 / 1.2, 2 / 2.1])],
                                           abs=1e-12)
    # with the weight period as the base, both are Laspeyres
    las = price_index(P_ANNUAL, Q_ANNUAL, formula="laspeyres")
    for f in ("lowe", "young"):
        assert price_index(P_ANNUAL, Q_ANNUAL, formula=f, weight_period=2001).tolist() == pytest.approx(las.tolist(), abs=1e-12)
    # Lowe is Young with b's shares price-updated to 0 (the CPI Manual's Table 9.2)
    updated = price_update_weights(V_ANNUAL.iloc[0], P_ANNUAL, 2001, 2002)
    assert updated["factor"].tolist() == pytest.approx([1.2, 1.05], abs=1e-12)
    assert updated["updated"].tolist() == pytest.approx([12, 10.5], abs=1e-12)
    assert updated["share"].tolist() == pytest.approx([100 * 12 / 22.5, 100 * 10.5 / 22.5], abs=1e-12)
    relatives = P_ANNUAL / P_ANNUAL.iloc[1]
    assert (relatives @ updated["share"]).tolist() == pytest.approx(lowe.tolist(), abs=1e-12)
    # only the weight period needs quantities; spans: quantities summed over the weight period, prices averaged over the base
    sparse = Q_ANNUAL.copy()
    sparse.iloc[1:] = np.nan
    assert price_index(P_ANNUAL, sparse, formula="lowe", weight_period=2001, base=2002).tolist() == pytest.approx(lowe.tolist())
    span = price_index(P_ANNUAL, Q_ANNUAL, formula="lowe", weight_period="2001:2002", base="2002:2003")
    q_b = Q_ANNUAL.iloc[:2].sum().to_numpy()
    p_0 = P_ANNUAL.iloc[1:].mean().to_numpy()
    assert span.tolist() == pytest.approx((100 * P_ANNUAL.to_numpy() @ q_b / (p_0 @ q_b)).tolist(), abs=1e-12)


def test_lowe_and_young_refuse_what_they_are_not():
    with pytest.raises(SpecificationError, match="needs the weight_period"):
        price_index(P_ANNUAL, Q_ANNUAL, formula="lowe")
    with pytest.raises(SpecificationError, match="not chained"):
        price_index(P_ANNUAL, Q_ANNUAL, formula="young", weight_period=2001, chained=True)
    with pytest.raises(SpecificationError, match="price index"):
        quantity_index(P_ANNUAL, Q_ANNUAL, formula="lowe")
    with pytest.raises(SpecificationError, match="for the Lowe and Young"):
        price_index(P_ANNUAL, Q_ANNUAL, formula="laspeyres", weight_period=2001)
    gap = Q_ANNUAL.copy()
    gap.iloc[0, 0] = np.nan
    with pytest.raises(DataError, match="weight period"):
        price_index(P_ANNUAL, gap, formula="lowe", weight_period=2001)
    with pytest.raises(SpecificationError, match="no prices for c"):
        price_update_weights({"a": 1.0, "c": 2.0}, P_ANNUAL, 2001, 2002)


# -- contributions to the change on a year before ----------------------------------------------------------------------


def _monthly(n=40, seed=3):
    rng = np.random.default_rng(seed)
    months = pd.period_range("2015-01", periods=n, freq="M")
    q = pd.DataFrame(np.exp(rng.normal(0, 0.04, (n, 3)).cumsum(axis=0)) * [10, 20, 5], index=months, columns=list("xyz"))
    p = pd.DataFrame(np.exp(rng.normal(0.004, 0.02, (n, 3)).cumsum(axis=0)), index=months, columns=list("xyz"))
    return q, p


def test_year_on_year_contributions_add_up():
    q, p = _quarterly()
    qm, pm = _monthly()
    for quantities, prices, n in ((q, p, 4), (qm, pm, 12)):
        for method in CONTRIBUTION_METHODS:
            got = contributions_to_growth(quantities=quantities, prices=prices, method=method, change="year")
            parts = got.drop(columns="total")
            ok = got["total"].notna()
            assert ok.sum() >= len(got) - 2 * n, method
            assert np.abs(parts[ok].sum(axis=1) - got["total"][ok]).max() < 1e-12, (method, n)
            assert got.attrs["change"] == "year"
        # the totals are the aggregates' own changes on a year before
        fisher = quantity_index(prices, quantities, formula="fisher", chained=True).to_numpy()
        got = contributions_to_growth(quantities=quantities, prices=prices, method="fisher", change="year")["total"]
        assert np.allclose(got.iloc[n:], 100 * (fisher[n:] / fisher[:-n] - 1), rtol=1e-12)
        vol = chain_link(quantities=quantities, prices=prices)["total"].to_numpy()
        got = contributions_to_growth(quantities=quantities, prices=prices, method="annual-overlap", change="year")["total"]
        ok = got.iloc[n:].notna().to_numpy()
        assert np.allclose(got.iloc[n:][ok], (100 * (vol[n:] / vol[:-n] - 1))[ok], rtol=1e-12)
    # annual data: the change on a year before is the change on the period before
    for method in CONTRIBUTION_METHODS:
        a = contributions_to_growth(V_ANNUAL, P_ANNUAL, method=method, change="year")
        b = contributions_to_growth(V_ANNUAL, P_ANNUAL, method=method)
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12, atol=1e-12)
    with pytest.raises(SpecificationError, match="change is period"):
        contributions_to_growth(V_ANNUAL, P_ANNUAL, change="quarter")


@pytest.mark.reference("contributions_to_growth", ref="hand calculation of the IMF QNA Manual 2017 (ch. 8, paragraph "
                       "8.88, equation 31) year-on-year contributions, and of chained Fisher period contributions "
                       "cumulated over a year", what="contributions to the change on the same quarter a year before",
                       tol="1e-12")
def test_year_on_year_contributions_by_hand():
    q, p = _quarterly()
    # the annual overlap: equation (31) from the chain-linked components x, the total z, their annual sums X, Z and
    # the annual chain deflators D = V / X (D_x / D_z per component), written out
    cl = chain_link(quantities=q, prices=p, reference=2001)
    v = p * q
    years = q.index.year
    full = years <= 2003
    X = cl[full].groupby(years[full]).sum()
    V = v[full].groupby(years[full]).sum()
    rel = {y: (V.loc[y] / X.loc[y, ["a", "b"]]) / (V.loc[y].sum() / X.loc[y, "total"]) for y in (2001, 2002, 2003)}
    got = contributions_to_growth(quantities=q, prices=p, method="annual-overlap", change="year")
    for t in range(4, 14):
        y = years[t]
        then = rel.get(y - 2, rel[y - 1])
        for item in ("a", "b"):
            share = cl[item].iloc[t - 4] / cl["total"].iloc[t - 4] - X.loc[y - 1, item] / X.loc[y - 1, "total"]
            hand = 100 * ((cl[item].iloc[t] - cl[item].iloc[t - 4]) / cl["total"].iloc[t - 4] * rel[y - 1][item]
                          + share * (rel[y - 1][item] - then[item]))
            assert got[item].iloc[t] == pytest.approx(hand, abs=1e-12), (t, item)
    # Fisher: the four quarters' contributions, each weighted by the index at its start relative to a year before
    period = contributions_to_growth(quantities=q, prices=p, method="fisher")
    level = quantity_index(p, q, formula="fisher", chained=True).to_numpy()
    got = contributions_to_growth(quantities=q, prices=p, method="fisher", change="year")
    for t in (4, 9, 13):
        weights = level[t - 4:t] / level[t - 4]
        for item in ("a", "b"):
            assert got[item].iloc[t] == pytest.approx(weights @ period[item].to_numpy()[t - 3:t + 1], abs=1e-12)


@pytest.mark.reference("contributions_to_growth", ref="hand calculation from the IMF QNA Manual 2017, Example 8.9 (p. 197): "
                       "equation (31) applied to its printed chain volumes and annual chain deflators",
                       what="contributions to the change on a year before, 2013Q1 and 2012Q3",
                       tol="0.01 (the example's figures are printed to two decimals)")
def test_year_on_year_contributions_against_the_qna_manuals_example():
    from test_qna_manual_examples import _chain_inputs

    prices, quantities = _chain_inputs()
    got = contributions_to_growth(quantities=quantities, prices=prices, method="annual-overlap", change="year")

    def eq31(x_now, x_then, z_then, dx1, dz1, dx2, dz2, x_year, z_year):
        return 100 * ((x_now - x_then) / z_then * dx1 / dz1 + (x_then / z_then - x_year / z_year) * (dx1 / dz1 - dx2 / dz2))

    # 2013Q1 on 2012Q1: x 214.16 and 165.59 (A), 171.38 and 213.61 (B), z 379.38; 2012's deflators 104.40 (A), 96.86
    # (B), 100.25 (total), 2011's 102.63, 98.50, 100.26; 2012's chain volumes 727.02 (A), 794.42 (B), 1,524.71
    a = eq31(214.16, 165.59, 379.38, 104.40, 100.25, 102.63, 100.26, 727.02, 1524.71)
    b = eq31(171.38, 213.61, 379.38, 96.86, 100.25, 98.50, 100.26, 794.42, 1524.71)
    assert got.loc["2013Q1", "A"] == pytest.approx(a, abs=0.01) and got.loc["2013Q1", "B"] == pytest.approx(b, abs=0.01)
    assert a + b == pytest.approx(100 * (388.62 / 379.38 - 1), abs=0.01)
    # 2012Q3 on 2011Q3: 2011's deflators against 2010's (all 100, the first year at its own prices)
    a = eq31(182.23, 162.52, 377.42, 102.63, 100.26, 100.0, 100.0, 643.07, 1510.98)
    assert got.loc["2012Q3", "A"] == pytest.approx(a, abs=0.01)


# -- metadata on the results ---------------------------------------------------------------------------------------------


def test_formulas_describe_the_series_they_make():
    from pymetrix.metadata import Measure, Prices

    data, _, _ = _accounts()
    data = data.with_info("a", units="USD bn", scale=9).with_info("p_b", base_period="2002")
    d = data.derive(pa="rebase(p_a, 2002)", ra="deflate(a, pa)", rb="deflate(a, p_a, \"2002Q1\", 1)",
                    sp="splice(p_b, pa, 2001)", fw="splice(p_b, pa, \"forward\")", dfl="implicit_deflator(a, ra)",
                    plain="p_a * 2")
    v = d.variables
    assert (v["pa"].base_period, v["pa"].measure, v["pa"].extra["index"]) == (
        "2002", Measure.INDEX, {"operation": "rebase", "reference_value": 100.0})
    assert (v["ra"].prices, v["ra"].base_period, v["ra"].units, v["ra"].scale) == (Prices.CONSTANT, "2002", "USD bn", 9)
    assert (v["rb"].base_period, v["rb"].extra["index"]["reference_value"]) == ("2002Q1", 1.0)
    assert v["sp"].base_period == "2002" and v["sp"].extra["index"] == {"operation": "splice", "at": "2001",
                                                                        "method": "ratio", "backcast": True}
    assert v["fw"].base_period == "2002"  # going forward: the old series' (p_b's) base
    assert (v["dfl"].measure, v["dfl"].base_period) == (Measure.INDEX, "2002")
    assert v["plain"].base_period is None and "index" not in v["plain"].extra
    # with_series too (values fixed), and the numbers are those of the functions
    w = data.with_series(real="deflate(a, p_a, 2002)")
    assert w.variables["real"].prices == Prices.CONSTANT and w.variables["real"].base_period == "2002"
    assert w["real"].tolist() == pytest.approx(deflate(data["a"], data["p_a"], base=2002).tolist())
    assert d["dfl"].tolist() == pytest.approx(implicit_deflator(data["a"], d["ra"]).tolist())


def test_dataset_functions_describe_their_series():
    from pymetrix.metadata import Measure, Prices

    data, _, _ = _accounts()
    data = data.with_info("a", units="USD bn").with_info("b", units="USD bn")
    d = with_index(data, "pi", "p_a p_b", values="a b", formula="young", weight_period=2001, base="2002Q4", value=1)
    assert (d.variables["pi"].base_period, d.variables["pi"].measure) == ("2002Q4", Measure.INDEX)
    assert d.variables["pi"].extra["index"] == {"operation": "price_index", "formula": "young", "chained": False,
                                                "reference_value": 1.0, "weight_period": "2001"}
    assert with_index(data, "qi", "p_a p_b", values="a b", kind="quantity").variables["qi"].base_period == "2001Q1"
    d = with_chain_linked(data, "vol", "a b", "p_a p_b", method="one-quarter-overlap", reference=2002, components=True)
    for name in ("vol", "vol_a", "vol_discrepancy"):
        v = d.variables[name]
        assert (v.prices, v.base_period, v.units) == (Prices.CHAINED, "2002", "USD bn")
        assert v.extra["index"]["method"] == "one-period-overlap" and v.extra["index"]["reference"] == 2002
    fiscal = with_chain_linked(data, "fy", "a b", "p_a p_b", reference=2003, year_start=4)
    assert fiscal.variables["fy"].base_period == "2002/03" and fiscal.variables["fy"].extra["index"]["year_start"] == 4
    g = with_contributions(data, "g", "a b", "p_a p_b", change="year")
    assert (g.variables["g"].units, g.variables["g_a"].units) == ("percent", "percentage points")
    assert g.variables["g_a"].extra["index"] == {"operation": "contributions", "method": "fisher", "change": "year"}
    # a panel: each entity's own base, recorded when they agree
    panel = _panel()
    assert with_chain_linked(panel, "vol", "a b", "p_a p_b", reference=2003).variables["vol"].base_period == "2003"
    assert with_chain_linked(panel, "vol", "a b", "p_a p_b").variables["vol"].base_period is None  # it starts in 2002


def test_metadata_survives_save_reload_and_replay(tmp_path):
    from pymetrix.commands import IndexNumbers, Session, load_project, save_project
    from pymetrix.metadata import Prices, Variable

    data, q, p = _accounts()
    s = Session()
    s.objects["data"] = data
    s.run(IndexNumbers("pa20", "rebase", series="p_a", base="2002"))
    s.run(IndexNumbers("real_a", "deflate", series="a", price="p_a", base="2002Q1"))
    s.run(IndexNumbers("defl", "implicit-deflator", series="a", real="real_a"))
    s.run(IndexNumbers("lowe", "index", values="a, b", prices="p_a, p_b", formula="lowe", weight_period="2001",
                       base="2002Q4"))
    s.run(IndexNumbers("vol", "chain-link", values="a, b", prices="p_a, p_b", reference="2002"))
    s.run(IndexNumbers("g", "contributions", values="a, b", prices="p_a, p_b", contribution_method="annual-overlap",
                       change="year"))
    after = s["data"]
    assert after.variables["defl"].base_period == "2002Q1" and after.variables["real_a"].prices == Prices.CONSTANT
    assert after["lowe"].tolist() == pytest.approx(
        price_index(p, values=p * q, formula="lowe", weight_period=2001, base="2002Q4").tolist())
    assert after["g"].tolist() == pytest.approx(
        contributions_to_growth(p * q, p, method="annual-overlap", change="year")["total"].tolist(), nan_ok=True)
    described = {n: after.variables[n] for n in ("pa20", "real_a", "defl", "lowe", "vol", "vol_discrepancy", "g", "g_a")}
    for v in described.values():
        assert Variable.from_dict(v.to_dict()) == v
    script = s.script()
    assert "implicit_deflator(a, real_a)" in script and "weight_period=2001" in script and "change='year'" in script
    ns = {"data": data}
    exec(script, ns)  # noqa: S102 - the session's own script
    for name, v in described.items():
        assert ns["data"].variables[name] == v, name
    reopened = load_project(save_project(s, tmp_path / "described.pymx"))
    for name, v in described.items():
        got = reopened["data"].variables[name]
        assert (got.base_period, got.prices, got.measure, got.units, dict(got.extra)) == (
            v.base_period, v.prices, v.measure, v.units, dict(v.extra)), name


def test_the_one_quarter_overlap_is_the_one_period_overlap():
    from pymetrix.commands.registry import upgrade

    q, p = _quarterly()
    old = chain_link(quantities=q, prices=p, method="one-quarter-overlap")
    new = chain_link(quantities=q, prices=p, method="one-period-overlap")
    pd.testing.assert_frame_equal(old, new)
    assert old.attrs["method"] == "one-period-overlap"
    qm, pm = _monthly()
    monthly = chain_link(quantities=qm, prices=pm, method="one-period-overlap")
    assert monthly.attrs["link_period"] == "December"
    # a dialog step saved with the earlier name opens with the new one
    fields = upgrade("pymetrix:index_numbers", 1, {"series_name": "vol", "operation": "chain-link", "values": "a, b",
                                                   "prices": "p_a, p_b", "linking": "one-quarter-overlap"})
    assert fields["linking"] == "one-period-overlap"
    # steps without the new fields write what they wrote before
    from pymetrix.commands import IndexNumbers

    code = IndexNumbers("g", "contributions", values="a, b", prices="p_a, p_b").to_code()
    assert "change" not in code
    code = IndexNumbers("pi", "index", values="a, b", prices="p_a, p_b", formula="laspeyres").to_code()
    assert "weight_period" not in code
