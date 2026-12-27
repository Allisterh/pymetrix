"""The QNA workflow against the worked examples of the IMF Quarterly National Accounts Manual (2017), transcribed in
tests/fixtures with their chapter, page and example:

- Example 6.2 (p. 95): proportional Denton benchmarking, through ``compile_qna`` (one aggregate, its indicator and
  three annual values; 2013 extrapolated);
- Example 6.3 (p. 101): proportional Cholette-Dagum with an AR(1) error (rho 0.84, the historical BI ratio as the
  bias), through ``compile_qna`` with ``method="cholette-dagum"`` and the method's defaults;
- Examples 6.5 to 6.8 (pp. 112-116): three components reconciled with an independent quarterly total and their
  annual benchmarks, through ``compile_qna`` with ``QNARound(reconcile=...)``: ``"denton"``, the multivariate
  proportional Denton (Example 6.6), and ``"two-step"``, univariate Denton then relative least squares (Examples 6.7
  and 6.8). The printed inputs are rounded (2011's quarterly totals add to 119.8, its benchmarks to 119.9), so the
  0.1 is spread over 2011's totals in proportion and the values are compared within a whole printed digit (0.1);
- Examples 8.6 (pp. 187-188) and 8.7 (p. 190): annual-overlap and one-quarter-overlap chain-linking of two components
  and their total, through ``compile_qna`` from Example 8.2's current prices and price indices (previous year = 100);
- Examples 12.1 and 12.2 (pp. 260-261): a real-time database (revisions triangle) and its revisions indicators,
  through ``qna_revisions``.

Each printed figure is compared within half its last printed digit (0.05 for one decimal, 0.005 for two), plus a
hair for the binary representation of a printed 5.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from _officialstats_manual import FIXTURES
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix_official_stats import QNAAggregate, QNARound, compile_qna, qna_revisions
from pymetrix_official_stats.qna import parse_qna_aggregates


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(FIXTURES / name, comment="#", dtype={"period": str, "row": str, "release": str})


def _printed(got, printed, decimals: int, what: str) -> None:
    got, printed = np.asarray(got, dtype=float), np.asarray(printed, dtype=float)
    off = np.abs(got - printed)
    assert off.max() <= 0.5 * 10.0 ** -decimals + 1e-9, (
        f"{what}: off by {off.max():.4f} at {int(off.argmax())} (printed {printed[off.argmax()]}, got {got[off.argmax()]:.4f})")


def _split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    quarterly = frame[frame["period"].str.contains("Q")].set_index("period")
    annual = frame[~frame["period"].str.contains("Q")].set_index("period")
    annual.index = annual.index.astype(int)
    return quarterly, annual


@pytest.mark.reference("TemporalDisaggregation", ref="published (IMF QNA Manual 2017, Example 6.2 through "
                       "compile_qna, proportional Denton, p. 95)",
                       what="16 benchmarked quarters (2013 extrapolated), quarterly BI ratios, annual sums",
                       tol="half the last printed digit (0.05; 0.00005 for the ratios)")
def test_example_6_2_proportional_denton_through_the_round():
    quarters, years = _split(_read("qna_manual_2017_example_6_2.csv"))
    index = pd.PeriodIndex(quarters.index, freq="Q")
    indicators = pd.DataFrame({"x": quarters["indicator"].to_numpy(), "flat": 100.0}, index=index)
    annual = years[["annual"]].rename(columns={"annual": "x"}).dropna()
    assert list(annual.index) == [2010, 2011, 2012]  # 2013 has no annual value: extrapolated
    round = QNARound([QNAAggregate("x", deflator="flat", method="denton")])
    qna = compile_qna(round, annual, indicators)
    _printed(qna.current["x"], quarters["benchmarked"], 1, "benchmarked data (column 4)")
    _printed(qna.bi_ratios["x"], quarters["bi_ratio"], 4, "estimated quarterly BI ratios (column 5)")
    _printed(qna.annual("current")["x"], years["benchmarked"], 1, "annual sums of the benchmarked quarters")
    np.testing.assert_allclose(qna.benchmarks.loc[[2010, 2011, 2012], ("x", "quarterly sum")], annual["x"], rtol=1e-10)
    _printed(qna.benchmarks.loc[[2010, 2011, 2012], ("x", "benchmark-indicator ratio")], [2.5000, 2.5329, 2.4884], 4,
             "annual BI ratios (column 3)")
    # with a flat deflator the volume is the value, and the quarters' growth is the printed one
    np.testing.assert_allclose(qna.volume["x"], qna.current["x"], rtol=1e-12)



@pytest.mark.reference("TemporalDisaggregation", ref="published (IMF QNA Manual 2017, Example 6.3 through "
                       "compile_qna, proportional Cholette-Dagum with AR error, p. 101)",
                       what="16 benchmarked quarters (2013 extrapolated), quarterly BI ratios, annual sums, the "
                            "historical BI ratio",
                       tol="half the last printed digit (0.05; 0.00005 for the ratios)")
def test_example_6_3_proportional_cholette_dagum_through_the_round():
    quarters, years = _split(_read("qna_manual_2017_example_6_3.csv"))
    index = pd.PeriodIndex(quarters.index, freq="Q")
    indicators = pd.DataFrame({"x": quarters["indicator"].to_numpy(), "flat": 100.0}, index=index)
    annual = years[["annual"]].rename(columns={"annual": "x"}).dropna()
    assert list(annual.index) == [2010, 2011, 2012]  # 2013 has no annual value: extrapolated
    round = QNARound([QNAAggregate("x", deflator="flat", method="cholette-dagum")])
    qna = compile_qna(round, annual, indicators)
    _printed(qna.current["x"], quarters["benchmarked"], 1, "benchmarked data (column 5)")
    _printed(qna.bi_ratios["x"], quarters["bi_ratio"], 4, "estimated quarterly BI ratios (column 6)")
    _printed(qna.annual("current")["x"], years["benchmarked"], 1, "annual sums of the benchmarked quarters")
    np.testing.assert_allclose(qna.benchmarks.loc[[2010, 2011, 2012], ("x", "quarterly sum")], annual["x"], rtol=1e-10)
    record = qna.provenance.resolved["benchmarking"]["x"]
    assert record["method"] == "cholette-dagum" and record["rho"] == 0.84 and "not estimated" in record["rho is"]
    _printed(record["bias (historical BI ratio)"], 2.5069, 4, "the historical BI ratio")
    _printed(record["bias (historical BI ratio)"] * quarters["indicator"], quarters["bias_adjusted"], 1,
             "bias-adjusted indicator (column 2)")
    # the dialog's line form names it too
    (parsed,) = parse_qna_aggregates("x: deflator=flat cholette-dagum")
    assert parsed.method == "cholette-dagum"

def _example_6_5(reconcile: str) -> tuple[pd.DataFrame, object]:
    quarters, years = _split(_read("qna_manual_2017_examples_6_5_to_6_8.csv"))
    index = pd.PeriodIndex(quarters.index, freq="Q")
    indicators = pd.DataFrame({c: quarters[f"indicator_{c}"].to_numpy() for c in "abc"}, index=index).assign(flat=100.0)
    annual = years[[f"annual_{c}" for c in "abc"]].rename(columns=lambda c: c.removeprefix("annual_"))
    control = quarters["total"].to_numpy(dtype=float, copy=True)
    control[4:] *= 119.9 / 119.8  # the printed totals' rounding
    controls = pd.DataFrame({"total": control}, index=index)
    round = QNARound([QNAAggregate(c, deflator="flat") for c in "abc"], reconcile=reconcile, reference=2010)
    return quarters, compile_qna(round, annual, indicators, controls=controls)


@pytest.mark.reference("reconcile", ref="published (IMF QNA Manual 2017, Examples 6.5 to 6.8 through compile_qna: "
                       "multivariate proportional Denton and the two-step reconciliation, pp. 112-116)",
                       what="3 components x 8 reconciled quarters by each method, the benchmarked quarters of the two-step "
                            "procedure, and the annual and quarterly constraints",
                       tol="a whole printed digit (0.1): the printed inputs are rounded")
@pytest.mark.parametrize("how, column", [("denton", "denton"), ("two-step", "two_step")])
def test_examples_6_6_to_6_8_reconciliation_through_the_round(how, column):
    quarters, qna = _example_6_5(how)
    for c in "abc":
        off = np.abs(qna.current[c].to_numpy() - quarters[f"{column}_{c}"].to_numpy())
        assert off.max() <= 0.1 + 1e-9, f"{how}: reconciled {c} off by {off.max():.4f} at {int(off.argmax())}"
        np.testing.assert_allclose(qna.annual("current")[c], qna.benchmarks[(c, "annual")], rtol=1e-10)
    np.testing.assert_allclose(qna.current["total"].to_numpy(), qna.reconciliation["total"].total.to_numpy(), rtol=1e-12)
    record = qna.provenance.resolved["reconciliation"]["total"]
    assert record["components"] == ["a", "b", "c"] and record["control"] == "total"
    assert "reconciliation" in qna.provenance.method["steps"]
    assert "total, reconciled" in str(qna.summary())
    if how == "two-step":  # Example 6.7: the first step is each aggregate's own (Denton) benchmarking
        assert qna.provenance.resolved["benchmarking"]["a"]["method"] == "denton"
        assert record["largest change to a benchmarked value (%)"] < 5
    else:
        assert "multivariate" in qna.provenance.resolved["benchmarking"]["a"]["method"]


def test_one_step_denton_warns_when_an_indicator_is_off_the_values_scale():
    quarters, _ = _split(_read("qna_manual_2017_examples_6_5_to_6_8.csv"))
    _, years = _split(_read("qna_manual_2017_examples_6_5_to_6_8.csv"))
    index = pd.PeriodIndex(quarters.index, freq="Q")
    indicators = pd.DataFrame({c: quarters[f"indicator_{c}"].to_numpy() * (100 if c == "c" else 1) for c in "abc"},
                              index=index).assign(flat=100.0)
    annual = years[[f"annual_{c}" for c in "abc"]].rename(columns=lambda c: c.removeprefix("annual_"))
    control = quarters["total"].to_numpy(dtype=float, copy=True)
    control[4:] *= 119.9 / 119.8
    controls = pd.DataFrame({"total": control}, index=index)
    for how, warned in (("denton", True), ("two-step", False)):
        round = QNARound([QNAAggregate(c, deflator="flat") for c in "abc"], reconcile=how)
        record = compile_qna(round, annual, indicators, controls=controls).provenance.resolved["reconciliation"]["total"]
        assert ("warnings" in record) is warned
        if warned:
            assert record["warnings"][0].startswith("c's annual values are 0.01")


def test_reconciliation_refuses_what_it_cannot_do():
    _, years = _split(_read("qna_manual_2017_examples_6_5_to_6_8.csv"))
    quarters, _ = _split(_read("qna_manual_2017_examples_6_5_to_6_8.csv"))
    index = pd.PeriodIndex(quarters.index, freq="Q")
    indicators = pd.DataFrame({c: quarters[f"indicator_{c}"].to_numpy() for c in "abc"}, index=index).assign(flat=100.0)
    annual = years[[f"annual_{c}" for c in "abc"]].rename(columns=lambda c: c.removeprefix("annual_"))
    controls = pd.DataFrame({"total": quarters["total"].to_numpy(dtype=float)}, index=index)
    plain = QNARound([QNAAggregate(c, deflator="flat") for c in "abc"])
    with pytest.raises(SpecificationError, match="does not reconcile"):
        compile_qna(plain, annual, indicators, controls=controls)
    two = QNARound([QNAAggregate(c, deflator="flat") for c in "abc"], reconcile="two-step")
    with pytest.raises(SpecificationError, match="give controls"):
        compile_qna(two, annual, indicators)
    with pytest.raises(NotFoundError, match="no column named after a total"):
        compile_qna(two, annual, indicators, controls=controls.rename(columns={"total": "GDP"}))
    with pytest.raises(SpecificationError, match=r"^total: the constraints contradict each other"):
        compile_qna(two, annual, indicators, controls=controls)  # 2011's printed totals: 119.8 against 119.9
    mixed = QNARound([QNAAggregate("a", deflator="flat", method="chow-lin"), QNAAggregate("b", deflator="flat"),
                      QNAAggregate("c", deflator="flat")], reconcile="denton")
    with pytest.raises(SpecificationError, match="their benchmarking is denton"):
        compile_qna(mixed, annual, indicators, controls=controls)
    with pytest.raises(SpecificationError, match="reconciliation is none, two-step, denton"):
        QNARound([QNAAggregate("a")], reconcile="stone")
    short = controls.copy()
    short.iloc[-1, 0] = np.nan
    with pytest.raises(Exception, match="the control is missing in 2011Q4"):
        compile_qna(two, annual, indicators, controls=short)


def _example_8_round(chain: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, QNARound]:
    """Example 8.2's inputs as a round: each component's indicator is its current-price value, benchmarked to the
    annual values (the quarters already add up to them, so proportional Denton leaves them as they are); the price
    indices are on the previous year's average = 100. 2010 is given only as a year: its quarters are spread evenly,
    which changes nothing after it (2011's links are to 2010's annual values)."""
    quarters, years = _split(_read("qna_manual_2017_example_8_6.csv"))
    index = pd.period_range("2010Q1", "2013Q4", freq="Q")
    ind = pd.DataFrame({c: np.r_[[years.loc[2010, f"cp_{c}"] / 4] * 4, quarters[f"cp_{c}"].to_numpy()] for c in "AB"},
                       index=index)
    prices = pd.DataFrame({c: np.r_[[np.nan] * 4, quarters[f"price_{c}"].to_numpy()] for c in "AB"}, index=index)
    annual = years[["cp_A", "cp_B"]].rename(columns={"cp_A": "A", "cp_B": "B"})
    round = QNARound([QNAAggregate("A"), QNAAggregate("B")], chain=chain, reference=2010, deflators="previous-year")
    return ind, prices, annual, round


@pytest.mark.reference("chain_link", ref="published (IMF QNA Manual 2017, Example 8.6 through compile_qna, "
                       "annual-overlap chain-linking, pp. 187-188, from Example 8.2's inputs)",
                       what="chain indices, chain volumes and discrepancies of A, B and the total, quarterly and annual",
                       tol="half the last printed digit (0.05; 0.005 for indices)")
def test_example_8_6_annual_overlap_through_the_round():
    quarters, years = _split(_read("qna_manual_2017_example_8_6.csv"))
    qna = _compile("annual-overlap")
    got = qna.volume.loc["2011Q1":]
    for name, column in (("A", "A"), ("B", "B"), ("total", "total")):
        _printed(got[column], quarters[f"volume_{name}"], 1, f"{name}: chain volume measures (Step 3)")
        _printed(got[column] / (years.loc[2010, f"volume_{name}"] / 4) * 100, quarters[f"index_{name}"], 2,
                 f"{name}: chain indices, 2010 = 100 (Step 2)")
    _printed(qna.discrepancy.loc["2011Q1":, "total"], quarters["discrepancy"], 1, "discrepancies (last column)")
    annual = qna.annual("volume")
    for name in ("A", "B", "total"):
        _printed(annual[name], years[f"volume_{name}"], 1, f"{name}: annual chain volumes (the quarters' sums)")
        _printed(annual[name] / years.loc[2010, f"volume_{name}"] * 100, years[f"index_{name}"], 2, f"{name}: annual chain indices")
    _printed(qna.discrepancy["total"].groupby(qna.quarters.year).sum(), years["discrepancy"], 1, "annual discrepancies")
    # the values at the previous year's prices the round deflated to (column 2): the quarters' volumes before linking
    pyp = qna.previous_year_prices()
    for name in ("A", "B"):
        _printed(pyp.loc["2011Q1":, name], quarters[f"pyp_{name}"], 1, f"{name}: at the previous year's prices (column 2)")
    # the deflators the round implies: 2010 = 100 on average, by construction of the chain volumes
    _printed(qna.annual("deflator").loc[2010, "total"], 100.0, 6, "the reference year's deflator")


def _compile(chain: str):
    ind, prices, annual, round = _example_8_round(chain)
    return compile_qna(round, annual, ind, deflators=prices)


@pytest.mark.reference("chain_link", ref="published (IMF QNA Manual 2017, Example 8.7 through compile_qna, "
                       "one-quarter-overlap chain-linking, p. 190, from Example 8.2's inputs)",
                       what="chain indices, chain volumes and discrepancies of A, B and the total; the quarters' sums",
                       tol="half the last printed digit (0.05; 0.005 for indices)")
def test_example_8_7_one_quarter_overlap_through_the_round():
    printed = _read("qna_manual_2017_example_8_7.csv")
    quarters, years = _split(printed)
    base = {"A": 600.0, "B": 900.0, "total": 1500.0}
    qna = _compile("one-quarter-overlap")
    got = qna.volume.loc["2011Q1":]
    for name in ("A", "B", "total"):
        _printed(got[name], quarters[f"volume_{name}"], 1, f"{name}: chain volume measures (Step 3)")
        _printed(got[name] / (base[name] / 4) * 100, quarters[f"index_{name}"], 2, f"{name}: chain indices (Step 2)")
        _printed(qna.annual("volume").loc[2011:, name], years[f"volume_{name}"], 1, f"{name}: the quarters' sums")
    _printed(qna.discrepancy.loc["2011Q1":, "total"], quarters["discrepancy"], 1, "discrepancies")
    _printed(qna.discrepancy["total"].groupby(qna.quarters.year).sum().loc[2011:], years["discrepancy"], 1, "annual discrepancies")
    with pytest.raises(Exception, match="annual-overlap"):
        qna.contributions()  # contributions that add up are for the annual overlap


def _published_releases() -> dict[str, pd.Series]:
    table = _read("qna_manual_2017_example_12_1.csv").set_index("release")
    return {release: row.dropna().astype(float) for release, row in table.iterrows()}


@pytest.mark.reference("VintageTable", "revision_analysis", ref="published (IMF QNA Manual 2017, Examples 12.1 and "
                       "12.2 through qna_revisions: the real-time database and its revisions indicators, pp. 260-261)",
                       what="first, second, one-year-later and latest estimates; MR, MAR, STDR and RR of each against "
                            "the first",
                       tol="half the last printed digit (0.05 for estimates; 0.005 for the indicators)")
def test_examples_12_1_and_12_2_revisions_triangle():
    releases = _published_releases()
    rev = qna_revisions(releases, series="QNA aggregate")
    triangle = rev.triangle()
    assert list(triangle.index) == list(releases)  # a row per release, in order
    assert triangle.shape == (13, 12) and triangle.iloc[0].notna().sum() == 1 and triangle.iloc[-1].notna().all()
    table = _read("qna_manual_2017_example_12_2.csv").set_index("row")
    quarters = table[~table.index.str.startswith("indicator")]
    got = rev.revisions()
    assert list(got.index) == list(quarters.index)
    for column, printed in (("first estimate", "first"), ("second estimate", "second"),
                            ("estimate after one year", "after_one_year"), ("latest estimate", "latest")):
        both = quarters[printed].notna()
        _printed(got.loc[both, column], quarters.loc[both, printed], 1, f"{column} (Example 12.2)")
        assert got.loc[~both, column].isna().all()  # not yet a year old in the latest release
    indicators = rev.indicators()
    names = {"second": "second estimate against the first", "after_one_year": "estimate after one year against the first",
             "latest": "latest estimate against the first"}
    for printed, label in names.items():
        for row, column in (("indicator MR", "mean revision"), ("indicator MAR", "mean absolute revision"),
                            ("indicator STDR", "standard deviation"), ("indicator RR", "range")):
            _printed(indicators.loc[label, column], table.loc[row, printed], 2, f"{row} of the {printed} estimate")
    assert indicators["n"].tolist() == [12, 9, 12]
    # the core vintages agree: the k-th estimate is VintageTable.release(k), and revision_analysis's mean, mean
    # absolute and standard deviation of revisions are the Manual's MR, MAR and STDR
    np.testing.assert_allclose(rev.vintages.release(2).to_numpy(), quarters["second"].to_numpy(), atol=1e-12)
    core = rev.analysis(releases=2).by_release
    for row, printed in (("release 2", "second"), ("final (latest)", "latest")):
        for column, indicator in (("mean", "indicator MR"), ("mean absolute", "indicator MAR"), ("sd", "indicator STDR")):
            _printed(core.loc[row, column], table.loc[indicator, printed], 2, f"revision_analysis {row}: {column}")
