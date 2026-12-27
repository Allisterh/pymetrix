"""A synthetic QNA round end to end, where the answer is known: three aggregates (one subtracted) whose indicators
move exactly as their current-price values, so benchmarking must give the values back; their volumes chain-linked
by the annual overlap, checked against the QNA Manual's formulas (chapter 8, equations 21-24) computed here by hand;
the totals, deflators and contributions; seasonal adjustment direct and indirect; a flash round and the revisions
between it and the full round; and what the round refuses."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.errors import DataError, NotFoundError, SpecificationError
from pymetrix_official_stats import QNAAggregate, QNARound, compile_qna, qna_revisions
from pymetrix_official_stats.qna import parse_qna_aggregates, residual_seasonality

QUARTERS = pd.period_range("2018Q1", "2023Q4", freq="Q")
NAMES = ("a", "b", "m")


def _truth(seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantities with a seasonal pattern and prices (continuous indices) of three aggregates."""
    rng = np.random.default_rng(seed)
    n = len(QUARTERS)
    season = np.array([-0.06, 0.02, 0.05, -0.01])[np.asarray(QUARTERS.quarter) - 1]
    q = pd.DataFrame({k: lvl * np.exp(np.cumsum(g + rng.normal(0, 0.01, n)) + s * season)
                      for k, lvl, g, s in (("a", 100, 0.008, 1.0), ("b", 60, 0.004, 0.0), ("m", 40, 0.01, 0.8))},
                     index=QUARTERS)
    p = pd.DataFrame({k: 100 * np.exp(np.cumsum(g + rng.normal(0, 0.005, n)))
                      for k, g in (("a", 0.006), ("b", 0.003), ("m", -0.002))}, index=QUARTERS)
    return q, p


def _inputs(q: pd.DataFrame, p: pd.DataFrame):
    values = q * p / 100
    indicators = pd.DataFrame({f"{k}_ind": values[k] * (1.25 + 0.1 * i) for i, k in enumerate(NAMES)}, index=QUARTERS)
    deflators = p.rename(columns=lambda k: f"{k}_price")
    annual = values.groupby(QUARTERS.year).sum().loc[2018:2022]  # 2023 not yet benchmarked: extrapolated
    return values, indicators, deflators, annual


def _round(seasonal: str = "", **settings) -> QNARound:
    """The three aggregates adding up to GDP, m subtracted; a and m adjusted by ``seasonal`` (b is not seasonal)."""
    return QNARound([QNAAggregate(k, indicator=f"{k}_ind", deflator=f"{k}_price", sign=-1 if k == "m" else 1,
                                  seasonal=seasonal if k != "b" else "")
                     for k in NAMES], aggregation="GDP", **settings)


def _hand_annual_overlap(values: pd.DataFrame, q: pd.DataFrame, signs: dict[str, float]) -> pd.Series:
    """The total's annual-overlap chain volume (QNA Manual 2017, chapter 8, equations 21-24): each quarter's link is
    the total at the previous year's average prices over a quarter of the previous year's current-price total, chained
    through the annual links, and scaled to the first year's current-price value (the reference year)."""
    years = QUARTERS.year
    first = years[0]
    unit = (values.groupby(years).sum() / q.groupby(years).sum())  # each year's average price (unit value)
    cp_year = sum(signs[k] * values[k] for k in NAMES).groupby(years).sum()
    out = pd.Series(np.nan, index=QUARTERS)
    chain = 1.0  # the annual chain index up to the year before
    for y in sorted(set(years)):
        rows = years == y
        if y == first:  # the reference year: its quarters at its own average prices
            out[rows] = sum(signs[k] * q[k][rows] * unit.loc[y, k] for k in NAMES)
            continue
        pyp = sum(signs[k] * q[k][rows] * unit.loc[y - 1, k] for k in NAMES)
        out[rows] = chain * pyp / (cp_year[y - 1] / 4) * cp_year[first] / 4
        chain *= pyp.sum() / cp_year[y - 1]
    return out


@pytest.mark.reference("TemporalDisaggregation", "chain_link", "contributions_to_growth",
                       ref="hand calculation of the IMF QNA Manual 2017 (ch. 6 and 8) steps on a synthetic round "
                           "through compile_qna, whose indicators move as the values",
                       what="benchmarked values, annual-overlap chain volumes of the total, discrepancy, deflators, "
                            "contributions",
                       tol="1e-9 relative")
def test_a_synthetic_round_end_to_end():
    q, p = _truth()
    values, indicators, deflators, annual = _inputs(q, p)
    qna = compile_qna(_round(), annual, indicators, deflators=deflators, release="2024-02-28")
    # benchmarking: the indicators move as the values, so proportional Denton gives the values back, 2023 included
    np.testing.assert_allclose(qna.current[list(NAMES)], values, rtol=1e-9)
    np.testing.assert_allclose(qna.benchmarks.loc[2018:2022, ("a", "quarterly sum")], annual["a"], rtol=1e-12)
    # aggregation: imports subtracted at current prices; the total's chain volume by the Manual's formulas
    signs = {"a": 1.0, "b": 1.0, "m": -1.0}
    np.testing.assert_allclose(qna.current["GDP"], values["a"] + values["b"] - values["m"], rtol=1e-9)
    np.testing.assert_allclose(qna.volume["GDP"], _hand_annual_overlap(values, q, signs), rtol=1e-9)
    # each component alone the same way; imports given positive
    for k in NAMES:
        one = {j: float(j == k) for j in NAMES}
        np.testing.assert_allclose(qna.volume[k], _hand_annual_overlap(values, q, one), rtol=1e-9)
    assert (qna.volume["m"] > 0).all() and (qna.current["m"] > 0).all()
    # chain-linked components add up in the reference year and the year after, not later
    gap = qna.discrepancy["GDP"]
    np.testing.assert_allclose(gap.loc["2018Q1":"2019Q4"], 0, atol=1e-9)
    assert gap.loc["2021Q1":].abs().max() > 1e-6
    np.testing.assert_allclose(gap, qna.volume["a"] + qna.volume["b"] - qna.volume["m"] - qna.volume["GDP"], atol=1e-9)
    # with the annual overlap, the quarters' volumes add up to the annual chain-linked volume; the deflator is 100 in
    # the reference year and current prices over volume
    assert qna.reference == 2018
    np.testing.assert_allclose(qna.annual("deflator").loc[2018], 100.0, rtol=1e-12)
    np.testing.assert_allclose(qna.deflator["GDP"], 100 * qna.current["GDP"] / qna.volume["GDP"], rtol=1e-12)
    # contributions add up to the total's volume change, on the quarter and on the year before
    for over in (1, 4):
        c = qna.contributions("GDP", over=over).dropna()
        np.testing.assert_allclose(c[list(NAMES)].sum(axis=1), c["GDP"], atol=1e-9)
        np.testing.assert_allclose(c["GDP"], qna.growth(over=over)["GDP"].loc[c.index], atol=1e-9)
    assert (qna.contributions("GDP")["m"].dropna() * qna.growth()["m"].dropna() <= 1e-12).all()  # imports subtract
    np.testing.assert_allclose(qna.previous_year_prices().loc["2019Q1":, "a"],
                               (q["a"] * values["a"].groupby(QUARTERS.year).sum().shift(1).reindex(QUARTERS.year).to_numpy()
                                / q["a"].groupby(QUARTERS.year).sum().shift(1).reindex(QUARTERS.year).to_numpy()).loc["2019Q1":],
                               rtol=1e-9)
    text = qna.summary().to_text() if hasattr(qna.summary(), "to_text") else str(qna.summary())
    assert "annual-overlap" in text and "2024-02-28" in text


def test_seasonal_adjustment_direct_and_indirect():
    q, p = _truth()
    _, indicators, deflators, annual = _inputs(q, p)
    qna = compile_qna(_round(seasonal="stl"), annual, indicators, deflators=deflators)
    adjusted = qna.adjusted["current"]

    def stl(series: pd.Series) -> np.ndarray:
        data = Dataset.from_frame(pd.DataFrame({"x": series.to_numpy()}, index=pd.PeriodIndex(series.index, name="time")))
        return data.seasonal_adjust("x", __import__("pymetrix").STL(), derived=False).frame["x_sa"].to_numpy()

    np.testing.assert_allclose(adjusted["a"], stl(qna.current["a"]), rtol=1e-10)
    np.testing.assert_allclose(adjusted["b"], qna.current["b"], rtol=1e-12)  # b names no method: as it is
    np.testing.assert_allclose(adjusted["GDP (indirect)"], adjusted["a"] + adjusted["b"] - adjusted["m"], rtol=1e-12)
    np.testing.assert_allclose(adjusted["GDP (direct)"], stl(qna.current["GDP"]), rtol=1e-10)
    np.testing.assert_allclose(qna.adjusted["volume"]["GDP (direct)"], stl(qna.volume["GDP"]), rtol=1e-10)
    side = qna.direct_indirect("GDP")
    np.testing.assert_allclose(side["indirect less direct"], side["GDP (indirect)"] - side["GDP (direct)"], atol=1e-12)
    tests = qna.residual_seasonality()
    assert tests.loc[("GDP, unadjusted", "volume"), "p-value"] < 0.001  # the seasonal pattern is there before
    for how in ("directly", "indirectly"):  # and mostly gone after
        assert tests.loc[(f"GDP, {how} adjusted", "volume"), "F"] < tests.loc[("GDP, unadjusted", "volume"), "F"] / 20
    assert qna.series("GDP", adjusted="direct").name == "GDP (direct)"
    assert np.isfinite(qna.contributions("GDP", adjusted=True).dropna().to_numpy()).all()
    # the F test by hand: changes on quarter dummies
    s = qna.volume["GDP"]
    y = 100 * np.log(s).diff().dropna()
    groups = [y[pd.PeriodIndex(y.index).quarter == k] for k in (1, 2, 3, 4)]
    from scipy import stats

    np.testing.assert_allclose(residual_seasonality(s)["F"], stats.f_oneway(*groups).statistic, rtol=1e-10)


def test_a_flash_round_and_its_revision():
    q, p = _truth()
    _, indicators, deflators, annual = _inputs(q, p)
    early = indicators.copy()
    early.loc["2023Q4", "b_ind"] = np.nan  # b's indicator is not in yet
    flash = compile_qna(_round(), annual, early, deflators=deflators, release="2024-01-30", flash=True, name="flash")
    full = compile_qna(_round(), annual, indicators, deflators=deflators, release="2024-02-28")
    assert flash.stage == "flash" and flash.flash_filled == {"b": 1}
    x = early["b_ind"]
    expected = x["2023Q3"] * (x["2023Q3"] / x["2022Q3"]) ** 0.25  # the year before's average growth
    np.testing.assert_allclose(flash.bi_ratios.loc["2023Q4", "b"] * expected, flash.current.loc["2023Q4", "b"], rtol=1e-12)
    np.testing.assert_allclose(flash.current.loc["2023Q4", "b"], expected / 1.35, rtol=1e-9)
    with pytest.raises(DataError, match="b's indicator is missing|cover different quarters"):
        compile_qna(_round(), annual, early, deflators=deflators)  # without flash=True, a missing quarter is refused
    rev = qna_revisions([full, flash], series="GDP")  # in any order: ordered by release
    assert list(rev.triangle().index) == ["2024-01-30 (flash)", "2024-02-28"]
    growth = {r: 100 * (r.volume["GDP"].iloc[-1] / r.volume["GDP"].iloc[-2] - 1) for r in (flash, full)}
    row = rev.flash().iloc[0]
    assert row["quarter"] == "2023Q4"
    np.testing.assert_allclose([row["flash"], row["next estimate"], row["revision"]],
                               [growth[flash], growth[full], growth[full] - growth[flash]], rtol=1e-10)
    ind = rev.indicators()
    assert ind.loc["second estimate against the first", "n"] == len(QUARTERS) - 1
    level = qna_revisions([flash, full], series="b", measure="level", prices="current")
    np.testing.assert_allclose(level.revisions()["second estimate less first"].iloc[-1],
                               full.current["b"].iloc[-1] - flash.current["b"].iloc[-1], rtol=1e-10)


def test_one_quarter_overlap_and_other_settings():
    q, p = _truth()
    _, indicators, deflators, annual = _inputs(q, p)
    qo = compile_qna(_round(chain="one-quarter-overlap", reference=2020), annual, indicators, deflators=deflators)
    np.testing.assert_allclose(qo.annual("volume").loc[2020, "GDP"], qo.annual("current").loc[2020, "GDP"], rtol=1e-10)
    with pytest.raises(SpecificationError, match="annual-overlap"):
        qo.contributions()
    # a volume indicator is multiplied by its deflator before benchmarking
    vol = QNARound([QNAAggregate("a", indicator="a_qty", deflator="a_price", kind="volume")])
    got = compile_qna(vol, annual[["a"]], pd.concat([q[["a"]].rename(columns={"a": "a_qty"}), deflators], axis=1))
    np.testing.assert_allclose(got.current["a"], (q["a"] * p["a"] / 100), rtol=1e-9)
    # chow-lin benchmarking holds the annual values too
    cl = QNARound([QNAAggregate("a", indicator="a_ind", deflator="a_price", method="chow-lin")])
    got = compile_qna(cl, annual[["a"]], pd.concat([indicators, deflators], axis=1))
    np.testing.assert_allclose(got.annual("current").loc[2018:2022, "a"], annual["a"], rtol=1e-9)


def test_the_round_refuses():
    a = QNAAggregate("a")
    with pytest.raises(SpecificationError):
        QNAAggregate("a b")
    with pytest.raises(SpecificationError):
        QNAAggregate("a", method="guess")
    with pytest.raises(SpecificationError):
        QNAAggregate("a", sign=2)
    with pytest.raises(SpecificationError):
        QNARound([a, a])
    with pytest.raises(SpecificationError):
        QNARound([QNAAggregate("a", aggregation="b"), QNAAggregate("b")])
    with pytest.raises(SpecificationError):
        QNARound([a], chain="over-the-year")
    with pytest.raises(SpecificationError):
        QNARound([QNAAggregate("a", kind="volume")], deflators="previous-year")
    q, p = _truth()
    _, indicators, deflators, annual = _inputs(q, p)
    with pytest.raises(NotFoundError, match="no column"):
        compile_qna(QNARound([QNAAggregate("a", indicator="nothing", deflator="a_price")]), annual, indicators, deflators=deflators)
    bad = deflators.copy()
    bad.loc["2020Q2", "a_price"] = -1
    with pytest.raises(DataError, match="not positive"):
        compile_qna(QNARound([QNAAggregate("a", indicator="a_ind", deflator="a_price")]), annual, indicators, deflators=bad)
    with pytest.raises(SpecificationError):
        compile_qna("round", annual, indicators)
    with pytest.raises(SpecificationError):
        qna_revisions([compile_qna(_round(), annual, indicators, deflators=deflators)])  # one round, and no release date


def test_aggregates_written_as_text():
    got = parse_qna_aggregates("consumption: indicator=retail deflator=cpi seasonal=stl total=GDP,domestic\n"
                               "imports: indicator=customs deflator=pm minus chow-lin; government: volume")
    c, m, g = got
    assert c.indicator_column == "retail" and c.seasonal == "stl" and c.aggregation == ("GDP", "domestic")
    assert m.sign == -1 and m.method == "chow-lin" and m.deflator_column == "pm"
    assert g.kind == "volume" and g.indicator_column == "government"
    for bad in ("x: sideways", "x: sign=2", "", "x y: denton"):
        with pytest.raises(SpecificationError):
            parse_qna_aggregates(bad)
