"""``DSA.simulate`` (issue #25): the deterministic identity over joint draws, against fixtures worked by hand.

Zero volatility gives ``DSA.project`` back year by year; a known roll-forward, a depreciation that revalues foreign-
currency debt once, short-term rollover at original maturity; breach frequencies with equal and unequal weights; a
binding borrowing limit and unmet financing kept apart from numerical failure; weighted fan quantiles; and the draws'
IDs carried through ``aggregate_paths`` and a save and load. Synthetic data only."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from pymetrix import Paths, aggregate_paths
from pymetrix.errors import MODEL_ERROR_CODES, DataError, ModelError, SpecificationError
from pymetrix_fiscal import DSA, Assumptions, DebtProfile, DebtSimulation, FinancingLimit, layout

YEARS = ["2026", "2027", "2028"]


def _dsa(history: dict, projection: dict, **kw) -> DSA:
    hist = layout.to_annual(pd.DataFrame(history))
    proj = layout.to_annual(pd.DataFrame(projection))
    return DSA(DebtProfile(hist), Assumptions(proj), **kw)


def _flat(d0: float = 50.0, years: list[str] = YEARS, **extra) -> DSA:
    """No growth, inflation or interest: debt moves by the primary deficit alone, d(t) = d(t-1) - pb(t)."""
    n = len(years)
    proj = {"year": [int(y) for y in years], "growth": [0.0] * n, "inflation": [0.0] * n, "interest": [0.0] * n,
            "primary_balance": [0.0] * n, **{k: v for k, v in extra.items() if k != "history"}}
    hist = {"year": [int(years[0]) - 1], "debt": [d0], **extra.get("history", {})}
    return _dsa(hist, proj)


def _paths(series: dict[str, list[list[float]]], years: list[str] = YEARS, **kw) -> Paths:
    return Paths.from_draws({k: np.array(v, dtype=float) for k, v in series.items()}, pd.PeriodIndex(years, freq="Y"),
                            **kw)


# deterministic inputs ---------------------------------------------------------------------------------------------------


def _example() -> DSA:
    f = layout.example_file()
    return DSA(DebtProfile.read(f), Assumptions.read(f))


@pytest.mark.reference("pymetrix_fiscal.DSA", ref="DSA.project (zero volatility)", what="DSA.simulate: debt and gross financing needs by draw and year", tol="1e-12")
@pytest.mark.parametrize("fx", ["depreciation", "exchange_rate"])
def test_zero_volatility_reproduces_project(fx):
    """Identical draws equal to the assumptions give DSA.project's debt and gross financing needs, year by year, to
    1e-12, whether the exchange rate is mapped as depreciation or as the end-of-year level."""
    dsa = _example()
    base = dsa.project()
    inputs = dsa.inputs()
    columns = ["growth", "inflation", "interest_domestic", "interest_foreign", "primary_balance", "other_flows"]
    source = {c: inputs[c] for c in columns}
    source[fx] = inputs["depreciation"] if fx == "depreciation" else dsa.assumptions.frame["exchange_rate"]
    draws = 5
    paths = _paths({f"s_{c}": [list(v.to_numpy(dtype=float))] * draws for c, v in source.items()},
                   [str(y) for y in dsa.years])
    sim = dsa.simulate(paths, mapping={c: f"s_{c}" for c in source})
    assert isinstance(sim, DebtSimulation)
    assert sim.failed_count == 0 and sim.valid_weight == 1.0
    for i in range(draws):
        np.testing.assert_allclose(sim.debt[i], base.debt.to_numpy(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(sim.gfn[i], base.gfn.to_numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(sim.baseline["debt"], base.debt.to_numpy(), rtol=0, atol=0)
    q = sim.quantiles((0.05, 0.5, 0.95))
    np.testing.assert_allclose(q.to_numpy(), np.repeat(base.debt.to_numpy()[:, None], 3, axis=1), atol=1e-12)


def test_zero_innovations_reproduce_project():
    """Innovations are added to the assumptions: zero innovations give the baseline exactly."""
    dsa = _example()
    zeros = np.zeros((3, len(dsa.years)))
    paths = Paths.from_draws({"g": zeros, "pb": zeros}, dsa.years, kind="innovations")
    sim = dsa.simulate(paths, mapping={"growth": "g", "primary_balance": "pb"})
    np.testing.assert_allclose(sim.debt, np.tile(dsa.project().debt.to_numpy(), (3, 1)), rtol=0, atol=1e-12)
    shocked = Paths.from_draws({"pb": np.array([[1.0] + [0.0] * (len(dsa.years) - 1)])}, dsa.years, kind="innovations")
    one = dsa.simulate(shocked, mapping={"primary_balance": "pb"})
    pb = float(dsa.inputs()["primary_balance"].iloc[0])
    same = dsa.scenario("one more point", primary_balance={str(dsa.years[0]): pb + 1.0}).debt  # DSA.scenario's own
    np.testing.assert_allclose(one.debt[0], same.to_numpy(), rtol=0, atol=1e-12)


@pytest.mark.reference("pymetrix_fiscal.DSA", ref="hand formula (the identity, Escolano 2010)", what="DSA.simulate: debt roll-forward by draw", tol="1e-12")
def test_known_debt_roll_forward():
    """Two draws worked by hand: 50 per cent of GDP with 5 per cent interest, 2 per cent growth, 3 per cent inflation
    and a surplus of 1 gives 52.5/1.0506 - 1; with no growth or inflation, 4 per cent interest and a deficit of 2,
    50 x 1.04 + 2 = 54; the second year rolls on from each."""
    dsa = _dsa({"year": [2025], "debt": [50.0]},
               {"year": [2026, 2027], "growth": [2.0, 2.0], "inflation": [3.0, 3.0], "interest": [5.0, 5.0],
                "primary_balance": [1.0, 1.0]})
    paths = _paths({"g": [[2.0, 2.0], [0.0, 0.0]], "p": [[3.0, 3.0], [0.0, 0.0]], "i": [[5.0, 5.0], [4.0, 4.0]],
                    "pb": [[1.0, 1.0], [-2.0, 0.0]]}, ["2026", "2027"], draw_ids=["a", "b"])
    sim = dsa.simulate(paths, mapping={"growth": "g", "inflation": "p", "interest": "i", "primary_balance": "pb"})
    a1 = 52.5 / 1.0506 - 1
    assert sim.debt[0, 0] == pytest.approx(a1, abs=1e-12)
    assert sim.debt[0, 1] == pytest.approx(a1 * 1.05 / 1.0506 - 1, abs=1e-12)
    assert sim.debt[1, 0] == pytest.approx(54.0, abs=1e-12)
    assert sim.debt[1, 1] == pytest.approx(54.0 * 1.04, abs=1e-12)
    assert sim.frame("debt").columns.tolist() == ["a", "b"]
    # gross financing needs: the deficit and interest on last year's debt, over nominal growth
    assert sim.gfn[1, 0] == pytest.approx(2.0 + 0.04 * 50, abs=1e-12)


@pytest.mark.reference("pymetrix_fiscal.DSA", ref="hand formula (DDT equation (8))", what="DSA.simulate: foreign-currency debt revalued once", tol="1e-12")
def test_depreciation_revalues_foreign_debt_once():
    """60 per cent of 50 in foreign currency, a 30 per cent depreciation and nothing else: debt 50 (1 + 0.6 x 0.3) =
    59, not 50 (1 + 0.6 x 0.3)^2 or 50 (1 + 0.6 x 0.6). With rates of 4 per cent on local- and 2 per cent on foreign-
    currency debt, the foreign interest is valued at the new rate once: j = 0.6 x 0.02 x 1.3 + 0.4 x 0.04."""
    hist = {"fx_share": [60.0], "exchange_rate": [100.0]}
    dsa = _flat(history=hist, fx_share=[60.0] * 3)
    paths = _paths({"dep": [[30.0, 0.0, 0.0], [0.0, 0.0, 0.0]]})
    sim = dsa.simulate(paths, mapping={"depreciation": "dep"})
    assert sim.debt[0, 0] == pytest.approx(59.0, abs=1e-12)
    assert sim.debt[1, 0] == pytest.approx(50.0, abs=1e-12)
    # the same shock as a level of the exchange rate: 100 to 130
    levels = _paths({"e": [[130.0, 130.0, 130.0]]})
    assert dsa.simulate(levels, mapping={"exchange_rate": "e"}).debt[0, 0] == pytest.approx(59.0, abs=1e-12)

    split = _dsa({"year": [2025], "debt": [50.0], **hist},
                 {"year": [2026], "growth": [0.0], "inflation": [0.0], "interest_domestic": [4.0],
                  "interest_foreign": [2.0], "primary_balance": [0.0], "fx_share": [60.0]})
    one = split.simulate(_paths({"dep": [[30.0]]}, ["2026"]), mapping={"depreciation": "dep"})
    j = 0.6 * 0.02 * 1.3 + 0.4 * 0.04
    assert one.debt[0, 0] == pytest.approx(50 * (1 + 0.18 + j), abs=1e-12)


def test_a_mapping_that_revalues_twice_is_refused():
    """The exchange rate and its depreciation both, or a foreign rate already in local currency with an exchange-rate
    path, would revalue foreign-currency debt or its interest twice: refused, saying so."""
    hist = {"year": [2025], "debt": [50.0], "fx_share": [60.0], "exchange_rate": [100.0]}
    dsa = _dsa(hist, {"year": [2026], "growth": [0.0], "inflation": [0.0], "interest_domestic": [4.0],
                      "interest_foreign": [2.0], "primary_balance": [0.0], "fx_share": [60.0]})
    both = _paths({"e": [[130.0]], "dep": [[30.0]]}, ["2026"])
    with pytest.raises(SpecificationError, match="revalued twice"):
        dsa.simulate(both, mapping={"exchange_rate": "e", "depreciation": "dep"})
    local = _paths({"if": [[2.6]], "dep": [[30.0]]}, ["2026"], units={"if": "% a year, local currency"})
    with pytest.raises(SpecificationError, match="revalued twice"):
        dsa.simulate(local, mapping={"interest_foreign": "if", "depreciation": "dep"})
    # in foreign currency it is fine
    fine = _paths({"if": [[2.0]], "dep": [[30.0]]}, ["2026"], units={"if": "% a year, foreign currency"})
    assert np.isfinite(dsa.simulate(fine, mapping={"interest_foreign": "if", "depreciation": "dep"}).debt).all()
    with pytest.raises(SpecificationError, match="effective interest rate"):
        dsa.simulate(_paths({"i": [[3.0]]}, ["2026"]), mapping={"interest": "i"})
    with pytest.raises(SpecificationError, match="map each series once"):
        dsa.simulate(_paths({"x": [[1.0]]}, ["2026"]), mapping={"growth": "x", "inflation": "x"})


@pytest.mark.reference("pymetrix_fiscal.DSA", ref="hand formula", what="DSA.simulate: short-term rollover and gross financing needs", tol="1e-12")
def test_rollover_at_original_maturity():
    """Short-term debt is refinanced the next year at original maturity, its foreign part at the new exchange rate:
    with 20 per cent of 50 short term, half the debt foreign, a 10 per cent depreciation, 5 per cent effective
    interest and amortisation of 4, the needs are 0.2 x 50 x (1 + 0.5 x 0.1) + 0.05 x 50 + 4 = 17."""
    dsa = _dsa({"year": [2025], "debt": [50.0], "fx_share": [50.0], "short_term_share": [20.0], "exchange_rate": [1.0]},
               {"year": [2026], "growth": [0.0], "inflation": [0.0], "interest": [5.0], "primary_balance": [0.0],
                "fx_share": [50.0], "short_term_share": [20.0], "amortisation": [4.0]})
    sim = dsa.simulate(_paths({"dep": [[10.0], [0.0]]}, ["2026"]), mapping={"depreciation": "dep"})
    assert sim.financing_needs["short_term"][0, 0] == pytest.approx(10.5, abs=1e-12)
    assert sim.gfn[0, 0] == pytest.approx(10.5 + 2.5 + 4.0, abs=1e-12)
    assert sim.gfn[1, 0] == pytest.approx(10.0 + 2.5 + 4.0, abs=1e-12)


# breaches ----------------------------------------------------------------------------------------------------------------


def _three() -> DSA:
    """Three draws from 50: a breaches 60 in 2026 and 2027 (65, 65, 60), b and c never (50s; 45, 40, 35)."""
    return _flat()


def _breach_paths(**kw) -> Paths:
    return _paths({"pb": [[-15.0, 0.0, 5.0], [0.0, 0.0, 0.0], [5.0, 5.0, 5.0]]}, draw_ids=["a", "b", "c"], **kw)


@pytest.mark.reference("pymetrix_fiscal.DebtSimulation", ref="hand count", what="annual and any-year breach frequencies, first breach, conditional excess", tol="1e-15")
def test_breaches_three_equal_paths():
    """One of three equally weighted paths breaches twice, two never: the any-year frequency is 1/3, by year 1/3, 1/3
    and 0, the first breach is in 2026 for a third of the draws and never for two thirds, and the excess over 60 is 5."""
    sim = _three().simulate(_breach_paths(), mapping={"primary_balance": "pb"})
    np.testing.assert_allclose(sim.debt[0], [65.0, 65.0, 60.0], atol=1e-12)
    b = sim.breaches("debt", 60.0)
    assert b.any_year == pytest.approx(1 / 3, abs=1e-15)
    np.testing.assert_allclose(b.annual["frequency"], [1 / 3, 1 / 3, 0.0], atol=1e-15)
    assert b.first_breach["2026"] == pytest.approx(1 / 3) and b.first_breach["never"] == pytest.approx(2 / 3)
    assert b.first_breach.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(b.annual["conditional_excess"].iloc[:2], [5.0, 5.0], atol=1e-12)
    assert np.isnan(b.annual["conditional_excess"].iloc[2])
    assert b.conditional_excess == pytest.approx(5.0, abs=1e-12)
    assert b.first_breach_ids == {"a": "2026"}
    assert (b.draws, b.failed, b.valid_weight) == (3, 0, 1.0)
    # a country's own thresholds, by year; and below a floor
    by_year = sim.breaches("debt", {"2026": 70.0, "2027": 64.0, "2028": 49.0})
    assert by_year.any_year == pytest.approx(2 / 3)  # a in 2027 and 2028, b in 2028 (50 > 49); c never
    assert sim.breaches("debt", 40.0, above=False).any_year == pytest.approx(1 / 3)  # c reaches 35
    assert b.table().title


@pytest.mark.parametrize("weights, expected", [([0.5, 0.3, 0.2], 0.5), ([0.2, 0.5, 0.3], 0.2)])
def test_breaches_unequal_weights(weights, expected):
    """The same paths with unequal weights: the any-year frequency is the breaching draw's weight."""
    sim = _three().simulate(_breach_paths(weights=weights), mapping={"primary_balance": "pb"})
    b = sim.breaches("debt", 60.0)
    assert b.any_year == pytest.approx(expected, abs=1e-15)
    assert b.first_breach["never"] == pytest.approx(1 - expected, abs=1e-15)
    assert b.weighted


# financing --------------------------------------------------------------------------------------------------------------


@pytest.mark.reference("pymetrix_fiscal.FinancingLimit", ref="hand formula", what="borrowing, buffer and unmet financing; failed count and valid weight", tol="1e-12")
def test_binding_limit_and_unmet_financing_are_not_failures():
    """A borrowing limit of 10 with a buffer of 3, no growth: a deficit of 15 needs 15, 5 over the limit, 3 from the
    buffer and 2 unmet; a deficit of 12 is 2 over, met from the buffer (the limit binds), then 1 over, met from the 1
    left, then 1 over and unmet. A draw the paths mark failed and one with a missing value are the only failures:
    counted, left out of the denominator, their financing not evaluated."""
    dsa = _flat()
    paths = _paths({"pb": [[-15.0, 0.0, 0.0], [-12.0, -11.0, -11.0], [0.0, 0.0, 0.0], [np.nan, 0.0, 0.0]]},
                   draw_ids=["a", "b", "c", "d"], status=["ok", "ok", "failed", "ok"])
    sim = dsa.simulate(paths, mapping={"primary_balance": "pb"}, financing=FinancingLimit(10.0, buffer=3.0))
    out = sim.outcomes.set_index(["draw", "year"])
    assert out.loc[("a", "2026"), "financing"] == "unmet"
    assert out.loc[("a", "2026"), "unmet"] == pytest.approx(2.0, abs=1e-12)
    assert out.loc[("a", "2026"), "buffer_used"] == pytest.approx(3.0, abs=1e-12)
    assert out.loc[("a", "2026"), "borrowing"] == pytest.approx(10.0, abs=1e-12)
    assert out.loc[("a", "2027"), "financing"] == "met"
    assert list(out.loc["b", "financing"]) == ["limit_binding", "limit_binding", "unmet"]
    np.testing.assert_allclose(out.loc["b", "unmet"], [0.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(out.loc["b", "buffer"], [1.0, 0.0, 0.0], atol=1e-12)
    assert list(out.loc["c", "financing"]) == ["not_evaluated"] * 3
    assert list(out.loc["d", "financing"]) == ["not_evaluated"] * 3
    # numerical status: only c (failed upstream) and d (a missing value); a and b are ok despite the shortfall
    assert sim.status == ("ok", "ok", "failed", "failed")
    assert sim.failed == ("c", "d") and sim.failed_count == 2
    assert sim.valid_weight == pytest.approx(0.5)
    assert "missing" not in sim.failure_reasons["c"] and "not finite" in sim.failure_reasons["d"]
    assert np.isnan(sim.debt[2]).all() and np.isnan(sim.debt[3]).all()
    # the debt path is the identity's: as if financed in full
    np.testing.assert_allclose(sim.debt[0], [65.0, 65.0, 65.0], atol=1e-12)
    gap = sim.breaches("financing_gap", 0.0)
    assert gap.any_year == pytest.approx(1.0)  # both valid draws have unmet needs in some year
    np.testing.assert_allclose(gap.annual["frequency"], [0.5, 0.0, 0.5], atol=1e-15)
    assert (gap.draws, gap.failed, gap.valid_weight) == (4, 2, 0.5)
    shares = sim.financing_counts()
    np.testing.assert_allclose(shares.sum(axis=1), 1.0)
    assert shares.loc["2026", "limit_binding"] == pytest.approx(0.5)
    # a number is a limit with no buffer
    plain = dsa.simulate(paths, mapping={"primary_balance": "pb"}, financing=12.0)
    assert plain.outcomes.set_index(["draw", "year"]).loc[("b", "2026"), "financing"] == "met"
    assert plain.outcomes.set_index(["draw", "year"]).loc[("a", "2026"), "unmet"] == pytest.approx(3.0)


def test_limits_by_year_and_buffer_carried_over_growth():
    """A limit by year, and a buffer carried as a ratio to GDP: 4 per cent of GDP becomes 4/1.1 when nominal GDP
    grows 10 per cent."""
    dsa = _dsa({"year": [2025], "debt": [50.0]},
               {"year": [2026], "growth": [10.0], "inflation": [0.0], "interest": [0.0], "primary_balance": [-12.0]})
    sim = dsa.simulate(_paths({"pb": [[-12.0]]}, ["2026"]), mapping={"primary_balance": "pb"},
                       financing=FinancingLimit({"2026": 10.0}, buffer=4.0))
    row = sim.outcomes.iloc[0]
    assert row["buffer_used"] == pytest.approx(2.0) and row["buffer"] == pytest.approx(4 / 1.1 - 2.0)
    assert row["financing"] == "limit_binding"
    with pytest.raises(DataError, match="no value for 2026"):
        dsa.simulate(_paths({"pb": [[-12.0]]}, ["2026"]), mapping={"primary_balance": "pb"},
                     financing=FinancingLimit({"2027": 10.0}))


# quantiles ---------------------------------------------------------------------------------------------------------------


@pytest.mark.reference("pymetrix_fiscal.DebtSimulation", ref="hand formula (weighted type-7 quantile)", what="weighted fan quantiles", tol="1e-12")
def test_fan_quantiles_weighted_by_hand():
    """Debts of 40, 50, 60 and 70 with weights 0.1, 0.2, 0.3 and 0.4: the sorted draws sit at (S - w)/(1 - w_last) =
    0, 1/6, 1/2 and 1, so the median is 60 and the lower quartile 50 + (1/4 - 1/6)/(1/3) x 10 = 52.5; with equal
    weights, NumPy's 55 and 47.5."""
    dsa = _flat(years=["2026"])
    pb = [[10.0], [0.0], [-10.0], [-20.0]]
    sim = dsa.simulate(_paths({"pb": pb}, ["2026"], weights=[0.1, 0.2, 0.3, 0.4]), mapping={"primary_balance": "pb"})
    q = sim.quantiles((0.25, 0.5)).iloc[0]
    assert q[0.25] == pytest.approx(52.5, abs=1e-12) and q[0.5] == pytest.approx(60.0, abs=1e-12)
    assert sim.mean().iloc[0] == pytest.approx(0.1 * 40 + 0.2 * 50 + 0.3 * 60 + 0.4 * 70, abs=1e-12)
    fan = sim.fan()
    assert fan["baseline"].iloc[0] == pytest.approx(50.0)
    equal = dsa.simulate(_paths({"pb": pb}, ["2026"]), mapping={"primary_balance": "pb"}).quantiles((0.25, 0.5)).iloc[0]
    assert equal[0.5] == pytest.approx(55.0) and equal[0.25] == pytest.approx(47.5)
    # a failed draw is left out: the rest's weights are scaled to sum to one over them
    failed = dsa.simulate(_paths({"pb": pb}, ["2026"], weights=[0.1, 0.2, 0.3, 0.4], status=["ok", "ok", "ok", "failed"]),
                          mapping={"primary_balance": "pb"})
    assert failed.mean().iloc[0] == pytest.approx((0.1 * 40 + 0.2 * 50 + 0.3 * 60) / 0.6, abs=1e-12)
    assert failed.valid_weight == pytest.approx(0.6)


def test_tail_stability_across_draw_counts():
    """A report, not a bound: the 95th percentile of debt in the last year and the share above 60 in any year, with 250, 1,000,
    4,000 and 16,000 draws of growth (normal around 2 per cent, sd 2), settle as the draws grow."""
    dsa = _example()
    rng = np.random.default_rng(25)
    base = dsa.inputs()["growth"].to_numpy(dtype=float)
    rows = []
    for n in (250, 1000, 4000, 16000):
        g = base[None, :] + rng.normal(0.0, 2.0, (n, len(base)))
        sim = dsa.simulate(Paths.from_draws({"g": g}, dsa.years), mapping={"growth": "g"})
        rows.append((n, float(sim.quantiles((0.95,)).iloc[-1, 0]), sim.breaches("debt", 60.0).any_year))
    report = pd.DataFrame(rows, columns=["draws", "p95_last_year", "any_year_above_60"])
    print(report.to_string(index=False))
    assert np.isfinite(report[["p95_last_year", "any_year_above_60"]].to_numpy()).all()


# draw identity ------------------------------------------------------------------------------------------------------------


def test_draw_ids_survive_aggregation_and_save_and_load(tmp_path):
    """The draws' IDs, status and weights go from the input paths through simulate, aggregate_paths (#28), the long
    frame and a pickle, unchanged."""
    ids = ["s-007", "s-003", "s-011"]
    weights = [0.5, 0.25, 0.25]
    sim = _three().simulate(_paths({"pb": [[-15.0, 0.0, 5.0], [0.0, 0.0, 0.0], [5.0, 5.0, 5.0]]}, draw_ids=ids,
                                   weights=weights, status=["ok", "failed", "ok"]),
                            mapping={"primary_balance": "pb"})
    assert sim.draw_ids == tuple(ids)
    paths = sim.paths()
    assert paths.draw_ids == tuple(ids) and paths.status == ("ok", "failed", "ok")
    np.testing.assert_allclose(paths.weights, weights)
    agg = aggregate_paths(paths, "Y", {"debt": "last", "gfn": "sum", "financing_gap": "sum"})
    assert agg.paths.draw_ids == tuple(ids) and agg.paths.status == ("ok", "failed", "ok")
    np.testing.assert_allclose(agg.paths.weights, weights)
    back = Paths.from_frame(paths.to_frame())
    assert back.draw_ids == tuple(ids) and back.status == ("ok", "failed", "ok")
    np.testing.assert_allclose(back.weights, weights)
    np.testing.assert_allclose(back.frame("debt")["s-007"], [65.0, 65.0, 60.0])
    f = tmp_path / "sim.pkl"
    f.write_bytes(pickle.dumps(sim))
    again = pickle.loads(f.read_bytes())
    assert again.draw_ids == tuple(ids)
    assert again.breaches("debt", 60.0).any_year == pytest.approx(sim.breaches("debt", 60.0).any_year)
    long = sim.to_frame()
    assert list(long["draw"].unique()) == ids and set(long.columns) >= {"debt", "gfn", "financing_gap", "status", "weight"}


def test_inputs_refused():
    dsa = _flat()
    with pytest.raises(SpecificationError, match="pymetrix.Paths"):
        dsa.simulate({"pb": [0.0]}, mapping={"primary_balance": "pb"})
    with pytest.raises(ModelError, match="do not cover") as err:
        dsa.simulate(_paths({"pb": [[0.0, 0.0]]}, ["2026", "2027"]), mapping={"primary_balance": "pb"})
    assert err.value.code == "missing_input" and err.value.details["periods"] == ["2028"]
    assert err.value.code in MODEL_ERROR_CODES
    with pytest.raises(ModelError, match="not assumptions") as err:
        dsa.simulate(_paths({"pb": [[0.0] * 3]}), mapping={"debt": "pb"})
    assert err.value.code == "unknown_name"
    assert err.value.details == {"field": "mapping", "names": ["debt"], "role": "assumption"}
    with pytest.raises(ModelError, match="not series") as err:
        dsa.simulate(_paths({"pb": [[0.0] * 3]}), mapping={"primary_balance": "x"})
    assert err.value.details == {"field": "mapping", "names": ["x"], "role": "series of the paths"}
    quarterly = Paths.from_draws({"pb": np.zeros((1, 4))}, pd.period_range("2026Q1", periods=4, freq="Q"))
    with pytest.raises(DataError, match="aggregate them first"):
        dsa.simulate(quarterly, mapping={"primary_balance": "pb"})
    with pytest.raises(SpecificationError, match="FinancingLimit"):
        dsa.simulate(_paths({"pb": [[0.0] * 3]}), mapping={"primary_balance": "pb"}, financing="lots")
    with pytest.raises(SpecificationError, match="metric"):
        dsa.simulate(_paths({"pb": [[0.0] * 3]}), mapping={"primary_balance": "pb"}).breaches("deficit", 3.0)


def test_without_a_buffer_only_the_limit_and_the_gap():
    """The buffer is an opt-in closure: by default nothing closes the gap, so each year is met or unmet, and the
    unmet amount is all of the needs above the limit (15 - 10 = 5; 12 - 10 = 2, 11 - 10 = 1)."""
    paths = _paths({"pb": [[-15.0, 0.0, 0.0], [-12.0, -11.0, -11.0]]}, draw_ids=["a", "b"])
    sim = _flat().simulate(paths, mapping={"primary_balance": "pb"}, financing=FinancingLimit(10.0))
    out = sim.outcomes.set_index(["draw", "year"])
    assert set(out["financing"]) == {"met", "unmet"}
    np.testing.assert_allclose(out.loc["a", "unmet"], [5.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(out.loc["b", "unmet"], [2.0, 1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(out["buffer_used"], 0.0, atol=0)
    assert sim.failed_count == 0


# debt structure: maturity buckets, currencies and repricing dates (scope 2) -------------------------------------------

from pymetrix_fiscal import DebtBucket, DebtStructure  # noqa: E402

ZERO = {"primary_balance": "pb"}


def _zero(years: list[str] = YEARS, draws: int = 1) -> Paths:
    return _paths({"pb": [[0.0] * len(years)] * draws}, years)


@pytest.mark.reference("pymetrix_fiscal.DebtStructure", ref="hand formula", what="interest repricing at a date",
                       tol="1e-12")
def test_repricing_date_by_hand():
    """All 50 of debt in one bond at 3 per cent, repricing in 2027 to the market's 6, no growth: 2026 pays 1.5 (debt
    51.5, the 1.5 new debt at 6 per cent for a year); 2027 pays 50 x 0.06 + 1.5 x 0.06 = 3.09 (debt 54.59; the 1.5 is
    repaid and 4.59 issued); 2028 pays 54.59 x 0.06 = 3.2754 (debt 57.8654), needs 3.2754 + 4.59."""
    s = DebtStructure((DebtBucket("bond", 100.0, rate=3.0, matures=2035, reprices=["2027"]),), market_rates={"local": 6.0})
    sim = _flat().simulate(_zero(), mapping=ZERO, structure=s)
    np.testing.assert_allclose(sim.debt[0], [51.5, 54.59, 57.8654], rtol=0, atol=1e-12)
    np.testing.assert_allclose(sim.structure["interest"][0], [1.5, 3.09, 3.2754], atol=1e-12)
    np.testing.assert_allclose(sim.structure["amortisation"][0], [0.0, 1.5, 4.59], atol=1e-12)
    np.testing.assert_allclose(sim.gfn[0], [1.5, 4.59, 7.8654], atol=1e-12)
    np.testing.assert_allclose(sim.structure["effective_interest"][0], [3.0, 309 / 51.5, 6.0], atol=1e-12)
    # held to maturity (no repricing): 3 per cent on the bond throughout
    held = DebtStructure((DebtBucket("bond", 100.0, rate=3.0, matures=2035),), market_rates={"local": 6.0})
    assert _flat().simulate(_zero(), mapping=ZERO, structure=held).debt[0, 1] == pytest.approx(51.5 + 1.5 + 0.09, abs=1e-12)


@pytest.mark.reference("pymetrix_fiscal.DebtStructure", ref="hand formula", what="maturity buckets and rollover",
                       tol="1e-12")
def test_maturity_buckets_by_hand():
    """40 per cent of 50 at 2 per cent falling due in 2026, 60 per cent at 4 per cent to 2040; new debt at the
    market's 5 per cent for two years. 2026: interest 0.4 + 1.2, 20 repaid, debt 51.6, 21.6 issued to 2028; 2027:
    interest 1.2 + 1.08, debt 53.88; 2028: interest 1.2 + 1.08 + 0.114, the 21.6 repaid: needs 23.994, debt 56.274."""
    s = DebtStructure((DebtBucket("short", 40.0, rate=2.0, matures=2026), DebtBucket("long", 60.0, rate=4.0, matures=2040)),
                      market_rates={"local": 5.0}, new_maturity=2)
    sim = _flat().simulate(_zero(), mapping=ZERO, structure=s)
    np.testing.assert_allclose(sim.debt[0], [51.6, 53.88, 56.274], atol=1e-12)
    np.testing.assert_allclose(sim.gfn[0], [21.6, 2.28, 23.994], atol=1e-12)
    np.testing.assert_allclose(sim.structure["stocks"]["short"][0], [0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(sim.structure["stocks"]["long"][0], [30.0, 30.0, 30.0], atol=1e-12)
    np.testing.assert_allclose(sim.structure["new_local"][0], [21.6, 23.88, 26.274], atol=1e-12)


@pytest.mark.reference("pymetrix_fiscal.DebtStructure", ref="hand formula (DDT equation (8))",
                       what="foreign-currency bucket revalued once", tol="1e-12")
def test_currency_buckets_revalue_once():
    """60 of 100 per cent in foreign currency at 2 per cent, 40 local at 4, a 30 per cent depreciation: interest
    30 x 0.02 x 1.3 + 20 x 0.04 = 1.58, debt 50 + 9 + 1.58 = 60.58 (the identity with split rates); the foreign
    stock is 39 and new debt (local) 1.58, so the foreign share is 39/60.58."""
    dsa = _dsa({"year": [2025], "debt": [50.0], "fx_share": [60.0], "exchange_rate": [100.0]},
               {"year": [2026], "growth": [0.0], "inflation": [0.0], "interest": [0.0], "primary_balance": [0.0]})
    s = DebtStructure((DebtBucket("usd", 60.0, "foreign", rate=2.0), DebtBucket("lcl", 40.0, rate=4.0)),
                      market_rates={"local": 4.0, "foreign": 2.0}, new_foreign_share=0.0)
    sim = dsa.simulate(_paths({"dep": [[30.0]]}, ["2026"]), mapping={"depreciation": "dep"}, structure=s)
    assert sim.debt[0, 0] == pytest.approx(60.58, abs=1e-12)
    assert sim.structure["stocks"]["usd"][0, 0] == pytest.approx(39.0, abs=1e-12)
    assert sim.structure["fx_share"][0, 0] == pytest.approx(100 * 39 / 60.58, abs=1e-12)


def test_structure_at_constant_rates_reproduces_project():
    """When every bucket and new debt pay the assumptions' constant rate, the effective rate is that rate and the
    debt is DSA.project's, year by year, whatever the maturities and repricing."""
    years = [str(y) for y in range(2026, 2034)]
    rng = np.random.default_rng(3)
    proj = {"year": [int(y) for y in years], "growth": list(rng.uniform(0, 4, 8)), "inflation": list(rng.uniform(1, 5, 8)),
            "interest": [5.0] * 8, "primary_balance": list(rng.uniform(-3, 2, 8)), "amortisation": [0.0] * 8}
    dsa = _dsa({"year": [2025], "debt": [60.0]}, proj)
    s = DebtStructure((DebtBucket("a", 30.0, rate=5.0, matures=2027), DebtBucket("b", 50.0, rate=5.0, reprices="annual"),
                       DebtBucket("c", 20.0, rate=5.0, matures=2031, reprices=["2029"])),
                      market_rates={"local": 5.0}, new_maturity=3)
    paths = _paths({"pb": [proj["primary_balance"]] * 3}, years)
    sim = dsa.simulate(paths, mapping=ZERO, structure=s)
    for i in range(3):
        np.testing.assert_allclose(sim.debt[i], dsa.project().debt.to_numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(sim.structure["effective_interest"], 5.0, atol=1e-12)
    np.testing.assert_allclose(sim.baseline["debt"], dsa.project().debt.to_numpy(), atol=1e-12)


def test_stocks_add_up_with_intra_year_exchange_rate_effects():
    """With the average exchange rate not the end-of-year one, the foreign share depends on the year's debt and is
    found by iteration: the stocks still add up to the debt, the share is the foreign stocks over it, and the
    identity's residual is zero."""
    years = ["2026", "2027", "2028", "2029"]
    dsa = _dsa({"year": [2025], "debt": [55.0], "fx_share": [45.0], "exchange_rate": [10.0]},
               {"year": [2026, 2027, 2028, 2029], "growth": [2.0, 1.0, 3.0, 2.0], "inflation": [4.0, 3.0, 2.0, 3.0],
                "interest": [0.0] * 4, "primary_balance": [-2.0, -1.0, 0.0, 1.0],
                "exchange_rate": [11.0, 12.5, 12.0, 13.0], "exchange_rate_avg": [10.6, 11.8, 12.3, 12.4]})
    s = DebtStructure((DebtBucket("usd", 45.0, "foreign", rate=3.0, matures=2028),
                       DebtBucket("lcl", 55.0, rate=7.0, reprices="annual", spread=0.5)),
                      market_rates={"local": {y: 6.0 + i for i, y in enumerate(years)}, "foreign": 4.0},
                      new_maturity=2, new_foreign_share=30.0)
    sim = dsa.simulate(_paths({"m": [[6.0, 7.0, 8.0, 9.0], [5.0, 5.0, 5.0, 5.0]]}, years),
                       mapping={"market_rate_local": "m"}, structure=s)
    st = sim.structure
    total = sum(st["stocks"].values()) + st["new_local"] + st["new_foreign"]
    np.testing.assert_allclose(total, sim.debt, rtol=0, atol=1e-10)
    foreign = st["stocks"]["usd"] + st["new_foreign"]
    np.testing.assert_allclose(st["fx_share"], 100 * foreign / sim.debt, atol=1e-10)
    assert not np.allclose(sim.debt[0], sim.debt[1])  # the drawn market rate moves the debt


def test_market_rates_drawn_and_floating_debt():
    """A floating-rate bucket pays each draw's market rate: from 50, no growth, rates of 4 and 8 per cent give 52 and
    54 in the first year; innovations are added to the structure's market rate."""
    s = DebtStructure((DebtBucket("floating", 100.0, reprices="annual"),), market_rates={"local": 4.0})
    sim = _flat().simulate(_paths({"m": [[4.0] * 3, [8.0] * 3], "pb": [[0.0] * 3] * 2}),
                           mapping={"market_rate_local": "m", "primary_balance": "pb"}, structure=s)
    np.testing.assert_allclose(sim.debt[:, 0], [52.0, 54.0], atol=1e-12)
    np.testing.assert_allclose(sim.debt[0], [52.0, 54.08, 56.2432], atol=1e-12)
    shocks = Paths.from_draws({"m": np.array([[4.0, 0.0, 0.0]])}, pd.PeriodIndex(YEARS, freq="Y"), kind="innovations")
    up = _flat().simulate(shocks, mapping={"market_rate_local": "m"}, structure=s)
    assert up.debt[0, 0] == pytest.approx(54.0, abs=1e-12)
    np.testing.assert_allclose(up.baseline["debt"], [52.0, 54.08, 56.2432], atol=1e-12)
    # a failed draw stays failed, the others are unaffected
    bad = _flat().simulate(_paths({"m": [[4.0] * 3, [np.nan, 8.0, 8.0]]}), mapping={"market_rate_local": "m"}, structure=s)
    assert bad.status == ("ok", "failed") and np.isnan(bad.structure["stocks"]["floating"][1]).all()


def test_structure_refusals():
    fx = _dsa({"year": [2025], "debt": [50.0], "fx_share": [60.0], "exchange_rate": [100.0]},
              {"year": [2026], "growth": [0.0], "inflation": [0.0], "interest": [0.0], "primary_balance": [0.0]})
    one = _paths({"m": [[5.0]], "dep": [[10.0]], "i": [[3.0]]}, ["2026"], units={"m": "% a year, local currency"})
    with pytest.raises(DataError, match="add up to 100"):
        DebtStructure((DebtBucket("a", 60.0),), market_rates={"local": 5.0})
    with pytest.raises(DataError, match="fx_share"):
        fx.simulate(one, mapping={"depreciation": "dep"},
                    structure=DebtStructure((DebtBucket("a", 100.0),), market_rates={"local": 5.0}))
    s = DebtStructure((DebtBucket("usd", 60.0, "foreign", reprices="annual"), DebtBucket("lcl", 40.0)),
                      market_rates={"local": 5.0, "foreign": 3.0})
    with pytest.raises(SpecificationError, match="come from the buckets"):
        fx.simulate(one, mapping={"interest": "i"}, structure=s)
    with pytest.raises(SpecificationError, match="revalued twice"):
        fx.simulate(one, mapping={"market_rate_foreign": "m", "depreciation": "dep"}, structure=s)
    with pytest.raises(SpecificationError, match="give a debt structure"):
        fx.simulate(one, mapping={"market_rate_local": "m"})
    with pytest.raises(SpecificationError, match="foreign-currency rate"):
        fx.simulate(one, mapping={"depreciation": "dep"},
                    structure=DebtStructure(s.buckets, market_rates={"local": 5.0}))
    with pytest.raises(DataError, match="not after the history"):
        fx.simulate(one, mapping={"depreciation": "dep"},
                    structure=DebtStructure((DebtBucket("usd", 60.0, "foreign", matures=2024), DebtBucket("lcl", 40.0)),
                                            market_rates={"local": 5.0, "foreign": 3.0}))
    with pytest.raises(SpecificationError, match="DebtStructure"):
        fx.simulate(one, mapping={"depreciation": "dep"}, structure={"a": 1})
    with pytest.raises(SpecificationError, match="currency"):
        DebtBucket("x", 10.0, "euro")


@pytest.mark.parametrize("status, weights, failed", [
    (["failed"] * 3, None, 3),
    (["failed", "ok", "ok"], [1, 0, 0], 1),
])
def test_breaches_without_valid_weight(status, weights, failed):
    sim = _three().simulate(_breach_paths(status=status, weights=weights), mapping={"primary_balance": "pb"})
    result = sim.breaches("debt", 60)
    assert result.valid_weight == 0 and result.failed == failed
    assert sim.failed == tuple(k for k, s in zip(["a", "b", "c"], status) if s == "failed")
    assert np.isnan(result.any_year) and result.annual["frequency"].isna().all()
    assert result.first_breach.isna().all() and "never" in result.first_breach
    assert "Any year: nan" in str(result.table())


def test_breaches_no_events_with_positive_surviving_weight():
    paths = _breach_paths(status=["failed", "ok", "ok"], weights=[0.5, 0.3, 0.2])
    result = _three().simulate(paths, mapping={"primary_balance": "pb"}).breaches("debt", 60)
    assert result.valid_weight == pytest.approx(0.5)
    assert result.any_year == 0
    assert result.first_breach.tolist() == [0., 0., 0., 1.]
