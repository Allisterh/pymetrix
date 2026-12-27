"""Simulated paths aggregated to fiscal years draw by draw, with coverage (issue #28): sums, closing stocks, actual and
forecast counts, partial and unavailable periods, boundaries inside a quarter, draw labels kept, annual identities
checked independently, and the named bound or contradiction when fixed components exceed a hard total."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Constraints, Dataset, Paths, aggregate_paths, reconcile, reconcile_paths
from pymetrix.errors import NotFoundError, SpecificationError

FY = pd.period_range("2020Q3", "2021Q2", freq="Q")  # July 2020 to June 2021


def _fixture(draws: int = 1) -> Paths:
    flows = np.tile([100.0, 102, 103, 105], (draws, 1))
    debt = np.tile([190.0, 195, 200, 205], (draws, 1))
    return Paths.from_draws({"flow": flows, "debt": debt}, FY)


@pytest.mark.reference("aggregate_paths", ref="hand calculation: July-June flows 100 + 102 + 103 + 105 = 410, closing debt "
                       "205, debt over flows 205 / 410 = 50%", what="a July-June fiscal year from quarterly paths", tol="1e-12")
def test_a_july_june_year_by_hand():
    agg = aggregate_paths(_fixture(), "Y-JUN", {"flow": "sum", "debt": "last"}, actual="2020Q4",
                          ratios={"debt ratio": ("debt", "flow")})
    year = pd.Period("2021", freq="Y-JUN")
    assert agg.paths.index.tolist() == [year]
    assert agg.frame("flow").loc[year].tolist() == pytest.approx([410.0], abs=1e-12)
    assert agg.frame("debt").loc[year].tolist() == pytest.approx([205.0], abs=1e-12)
    assert agg.frame("debt ratio").loc[year].tolist() == pytest.approx([0.5], abs=1e-12)
    cov = agg.coverage.set_index("series")
    assert cov.loc["flow", "period"] == "2021 Y-JUN"
    assert (cov.loc["flow", "first period"], cov.loc["flow", "last period"]) == ("2020Q3", "2021Q2")
    assert (cov.loc["flow", "periods"], cov.loc["flow", "needed"]) == (4, 4)
    assert (cov.loc["flow", "actual"], cov.loc["flow", "forecast"], cov.loc["flow", "status"]) == (2, 2, "mixed")
    # the closing stock is made of its last quarter only, a forecast
    assert (cov.loc["debt", "periods"], cov.loc["debt", "actual"], cov.loc["debt", "forecast"]) == (1, 0, 1)
    assert cov.loc["debt", "status"] == "forecast"
    assert agg.provenance.spec["rules"] == {"flow": "sum", "debt": "last"} and agg.provenance.spec["freq"] == "Y-JUN"
    assert agg.provenance.spec["actual"] == {"flow": "2020Q4", "debt": "2020Q4"}
    assert "Aggregated paths" in str(agg.summary()) and "Y-JUN" in repr(agg)


def test_a_missing_closing_debt_stays_unavailable():
    paths = _fixture(3)
    values = paths.values.copy()
    values[1, 7] = np.nan  # draw 2's June 2021 debt is not known
    gappy = Paths(values, paths.names, paths.index, paths.point)
    agg = aggregate_paths(gappy, "Y-JUN", {"flow": "sum", "debt": "last"})
    debt = agg.frame("debt").iloc[0]
    assert np.isnan(debt.iloc[1]) and debt.iloc[0] == 205.0  # never an earlier quarter's value
    cov = agg.coverage.set_index("series")
    assert cov.loc["debt", "draws missing"] == 1 and cov.loc["debt", "status"] == "partly unavailable"
    assert cov.loc["flow", "status"] == "complete"
    values[:, 7] = np.nan
    none = aggregate_paths(Paths(values, paths.names, paths.index, paths.point), "Y-JUN", {"flow": "sum", "debt": "last"})
    assert none.coverage.set_index("series").loc["debt", "status"] == "unavailable"
    assert np.isnan(none.quantiles([0.5], name="debt").iloc[0, 0])


def test_an_incomplete_flow_year_fails_by_default_and_can_be_dropped_or_kept():
    idx = pd.period_range("2020Q3", "2021Q4", freq="Q")  # FY2021 whole, FY2022 half
    paths = Paths.from_draws({"flow": np.array([[100.0, 102, 103, 105, 106, 107]]),
                              "debt": np.array([[190.0, 195, 200, 205, 207, 209]])}, idx)
    rules = {"flow": "sum", "debt": "last"}
    with pytest.raises(SpecificationError, match=r"flow 2022 Y-JUN \(2 of 4 Q-DEC periods\)") as err:
        aggregate_paths(paths, "Y-JUN", rules)
    assert "partial='drop'" in str(err.value)
    dropped = aggregate_paths(paths, "Y-JUN", rules, partial="drop")
    assert dropped.paths.index.tolist() == [pd.Period("2021", freq="Y-JUN")]
    cov = dropped.coverage.set_index(["series", "period"])
    assert cov.loc[("flow", "2022 Y-JUN"), "status"] == "partial" and not cov.loc[("flow", "2022 Y-JUN"), "included"]
    assert cov.loc[("debt", "2022 Y-JUN"), "status"] == "partial"  # June 2022 debt is not there either
    kept = aggregate_paths(paths, "Y-JUN", rules, partial="keep")
    assert len(kept.paths.index) == 2 and np.isnan(kept.frame("flow").iloc[1, 0])  # missing, never a partial sum
    # a closing stock needs its last quarter only: a year whose first quarters are before the paths is complete
    late = Paths.from_draws({"debt": np.array([[200.0, 205, 207]])}, pd.period_range("2021Q1", "2021Q3", freq="Q"))
    agg = aggregate_paths(late, "Y-JUN", "last", partial="drop")
    assert agg.frame("debt").iloc[0, 0] == 205.0 and agg.paths.index.tolist() == [pd.Period("2021", freq="Y-JUN")]


def test_a_fiscal_boundary_inside_a_quarter_is_refused():
    with pytest.raises(SpecificationError, match="Y-FEB period ends inside 2021Q1"):
        aggregate_paths(_fixture(), "Y-FEB", "sum")
    with pytest.raises(SpecificationError, match="not a lower frequency"):
        aggregate_paths(_fixture(), "M", "sum")
    for freq in ("Y-MAR", "Y-SEP", "Y-DEC", "Y"):
        aggregate_paths(_fixture(), freq, "sum", partial="keep")  # quarter ends are fine


def test_each_draw_is_aggregated_before_its_quantiles_and_labels_are_kept():
    rng = np.random.default_rng(3)
    labels = [f"sim-{i:03d}" for i in range(200)]
    raw = rng.normal(100, 5, size=(200, 4))
    frame = pd.DataFrame(raw, index=labels, columns=[str(p) for p in FY])
    paths = Paths.from_draws({"flow": frame.iloc[::-1]}, FY)  # rows in another order: kept as given
    assert paths.labels == labels[::-1]
    agg = aggregate_paths(paths, "Y-JUN", "sum")
    assert agg.labels == labels[::-1] and list(agg.frame("flow").columns) == labels[::-1]
    sums = raw.sum(axis=1)
    assert agg.frame("flow")["sim-017"].iloc[0] == pytest.approx(sums[17], abs=1e-9)
    q = agg.quantiles([0.05, 0.95]).iloc[0]
    assert q[0.05] == pytest.approx(np.quantile(sums, 0.05), abs=1e-9)
    # the sum of quarterly quantiles is wider: the aggregation is not of quantiles
    assert np.quantile(raw, 0.05, axis=0).sum() < q[0.05]
    assert agg.to_frame("draws").shape == (1, 200)


def test_annual_identities_hold_on_each_aggregated_draw_checked_independently():
    rng = np.random.default_rng(7)
    a, b = rng.normal(50, 3, (100, 4)), rng.normal(50, 3, (100, 4))
    total = a + b + rng.normal(0, 2, (100, 4))
    paths = Paths.from_draws({"a": a, "b": b, "total": total}, FY)
    data = Dataset.from_frame(pd.DataFrame(paths.mean(), index=FY))
    c = Constraints.from_identities(data, "total = a + b")
    coherent = reconcile_paths(paths, c)
    assert coherent.check() < 1e-9
    agg = aggregate_paths(coherent, "Y-JUN", "sum")
    # independently: every draw's annual total is its annual components' sum, and each annual value is its quarters'
    annual = {n: agg.frame(n).iloc[0].to_numpy() for n in ("a", "b", "total")}
    assert np.max(np.abs(annual["total"] - annual["a"] - annual["b"])) < 1e-9
    for n in ("a", "b", "total"):
        assert np.allclose(annual[n], coherent.frame(n).sum(axis=0).to_numpy(), atol=1e-9)
    # and with Constraints on the annual values
    year = Dataset.from_frame(agg.mean())
    assert float(Constraints.from_identities(year, "total = a + b").gaps(year).abs().max()) < 1e-9


def test_fixed_components_over_a_hard_total_name_the_rows_and_the_bound():
    q = pd.period_range("2021Q1", periods=4, freq="Q")
    data = Dataset.from_frame(pd.DataFrame({"a": [60.0] * 4, "b": [50.0] * 4, "total": [100.0] * 4}, index=q))
    low = Dataset.from_frame(pd.DataFrame({"total": [400.0]}, index=pd.period_range("2021", periods=1, freq="Y")))
    c = Constraints.from_identities(data, "total = a + b", low=low)
    with pytest.raises(SpecificationError, match=r"total \[2021, sum\].*fixed series in them: a, b") as err:
        reconcile(data, constraints=c, fixed="a b")
    assert err.value.code == "contradictory_constraints"
    assert err.value.details["fixed"] == ["a", "b"] and "total [2021, sum]" in err.value.details["rows"]
    assert set(err.value.details["groups"]) == {"total = a + b", "total"}
    # the total held and the components bounded below: the bounds that must give are named. The least relaxation
    # (20 in all) is not unique, so which bounds give depends on the LP solver's version: check the total only
    with pytest.raises(SpecificationError, match=r"the least relaxation that lets them \(in total 20\)") as err:
        reconcile(data, constraints=Constraints.from_identities(data, "total = a + b"), fixed="total",
                  bounds={"a": (55, None), "b": (50, None)})
    assert err.value.code == "infeasible_bounds"
    given = err.value.details["bounds"]
    assert given and sum(b["relaxation"] for b in given) == pytest.approx(20.0)
    assert {b["series"] for b in given} <= {"a", "b", "total"}


def test_bad_rules_and_arguments_are_refused():
    p = _fixture()
    with pytest.raises(SpecificationError, match="not guessed"):
        aggregate_paths(p, "Y-JUN", None)
    with pytest.raises(SpecificationError, match="debt has none"):
        aggregate_paths(p, "Y-JUN", {"flow": "sum"})
    with pytest.raises(NotFoundError, match="'gdp'"):
        aggregate_paths(p, "Y-JUN", {"flow": "sum", "debt": "last", "gdp": "sum"})
    with pytest.raises(SpecificationError, match="flow's rule is one of"):
        aggregate_paths(p, "Y-JUN", {"flow": "total", "debt": "last"})
    with pytest.raises(SpecificationError, match="partial is one of"):
        aggregate_paths(p, "Y-JUN", "sum", partial="ignore")
    with pytest.raises(SpecificationError, match="pandas period frequency"):
        aggregate_paths(p, "fiscal", "sum")
    with pytest.raises(NotFoundError, match="'gdp'"):
        aggregate_paths(p, "Y-JUN", "sum", ratios={"r": ("debt", "gdp")})
    assert p.aggregate("Y-JUN", "sum").frame("flow").iloc[0, 0] == 410.0  # the method is the function


def test_the_call_records_saves_and_replays(tmp_path):
    from pymetrix.commands import Session, load_project, save_project

    s = Session()
    s.run_code('import numpy as np\nimport pandas as pd\n'
               'p = Paths.from_draws({"flow": np.array([[100.0, 102, 103, 105], [99, 101, 104, 106]]), '
               '"debt": np.array([[190.0, 195, 200, 205], [190, 196, 199, 210]])}, '
               'pd.period_range("2020Q3", "2021Q2", freq="Q"))')
    s.run_code('agg = aggregate_paths(p, "Y-JUN", {"flow": "sum", "debt": "last"}, actual="2020Q4")')
    step = s.history[-1]
    assert step.ok and step.command.function == "pymetrix:aggregate_paths"
    assert "agg = aggregate_paths(p, 'Y-JUN', {'flow': 'sum', 'debt': 'last'}, actual='2020Q4')" in s.script()
    before = s["agg"]
    reopened = load_project(save_project(s, tmp_path / "fiscal.pymx"))
    after = reopened["agg"]
    pd.testing.assert_frame_equal(after.coverage, before.coverage)
    assert np.array_equal(after.paths.values, before.paths.values)
    assert after.provenance.spec == before.provenance.spec


@pytest.mark.reference("aggregate_paths", ref="Constraints.gaps on each draw's annual values, computed apart; a draw "
                       "perturbed by hand", what="named reconciliation residuals of aggregated draws", tol="1e-10")
def test_reconciliation_residuals_of_aggregated_draws_by_name_draw_and_year():
    """Quarterly draws reconciled to total = a + b, aggregated to July-June years: every draw meets the annual identity
    (residuals named by identity and year, a column per draw label), and a draw perturbed after reconciliation shows
    its own nonzero residual, in its own year, and no other."""
    q = pd.period_range("2020Q3", "2022Q2", freq="Q")  # two complete July-June years
    rng = np.random.default_rng(7)
    a, b = 100 + rng.normal(size=(6, 8)), 50 + rng.normal(size=(6, 8))
    paths = Paths.from_draws({"a": a, "b": b, "total": a + b + rng.normal(size=(6, 8))}, q)
    c = Constraints.from_identities(Dataset.from_frame(pd.DataFrame(paths.mean(), index=q)), "total = a + b")
    coherent = reconcile_paths(paths, c)
    agg = aggregate_paths(coherent, "Y-JUN", "sum")
    annual = Constraints.from_identities(Dataset.from_frame(agg.mean()), "total = a + b")
    residuals = agg.residuals(annual)
    assert list(residuals.columns) == coherent.labels == agg.labels  # draw labels unchanged
    assert list(residuals.index) == ["total = a + b [2021]", "total = a + b [2022]"] and residuals.index.name == "constraint"
    assert float(residuals.abs().max().max()) <= 1e-10
    for k, label in enumerate(agg.labels):  # independently: each draw's annual values through Constraints.gaps
        values = pd.DataFrame({n: agg.frame(n)[label] for n in ("a", "b", "total")})
        np.testing.assert_allclose(annual.gaps(values).to_numpy(), residuals[label].to_numpy(), atol=1e-12)
    # one draw's total moved by 2.5 in 2021Q4, after reconciliation: its 2021 residual is -2.5, nothing else moves
    values = coherent.values.copy()
    values[3, 2 * len(q) + 1] += 2.5
    bent = aggregate_paths(Paths(values, coherent.names, coherent.index, coherent.point, draw_ids=coherent.draw_ids),
                           "Y-JUN", "sum").residuals(annual)
    assert bent.loc["total = a + b [2021]", "draw 4"] == pytest.approx(-2.5, abs=1e-10)
    others = bent.drop(columns="draw 4").abs().max().max()
    assert others <= 1e-10 and abs(bent.loc["total = a + b [2022]", "draw 4"]) <= 1e-10
    with pytest.raises(SpecificationError):  # quarterly constraints on annual paths
        agg.residuals(c)
