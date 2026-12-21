"""Pseudo-disaggregation, indicator provenance and overlap, and estimates across simulated paths (P7)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import pymetrix as pm
from pymetrix.disaggregation_study import METRICS, overlap_findings


def _simulate(rng: np.random.Generator, years: int = 30, beta: float = 1.0, gamma: float = 0.5, rho: float = 0.0):
    n = 4 * years
    idx = pd.period_range("1990Q1", periods=n, freq="Q")
    x = np.cumsum(rng.normal(0.5, 1, n)) + 50
    z = np.cumsum(rng.normal(0.2, 1, n)) + 20
    u = np.zeros(n)
    e = rng.normal(0, 1, n)
    for t in range(n):
        u[t] = rho * (u[t - 1] if t else 0.0) + e[t]
    y = 10 + beta * x + gamma * z + u
    q = pm.Dataset.from_frame(pd.DataFrame({"y": y, "x": x, "z": z}, index=idx))
    a = pm.Dataset.from_frame(pd.DataFrame({"y": y.reshape(-1, 4).sum(1)}, index=pd.period_range("1990", periods=years, freq="Y")))
    return q, a


@pytest.fixture(scope="module")
def macro():
    return pm.Dataset.example("sample_macro")


@pytest.fixture(scope="module")
def built(macro):
    fit = pm.TemporalDisaggregation("y ~ c + dlog(i)").fit(macro.to_freq("Y"), macro)
    return fit, fit.to_dataset(macro)


# -- indicator provenance ---------------------------------------------------------------------------------------------


def test_to_dataset_records_indicators_lags_and_transformations(built):
    fit, data = built
    v = data.variables["y"]
    rec = v.extra["disaggregation"]
    assert rec["indicators"] == ["c", "i"] and rec["method"] == "chow-lin" and rec["target"] == "y"
    terms = {t["term"]: t for t in rec["terms"]}
    assert terms["c"] == {"term": "c", "series": ["c"], "lags": [0], "transformed": False}
    assert terms["dlog(i)"]["lags"] == [0, 1] and terms["dlog(i)"]["transformed"]
    assert v.derived_from == "temporal disaggregation of y (chow-lin) with c, dlog(i)"
    assert fit.draws(5).indicators == ("c", "i")


def test_reconciliation_to_dataset_records_links_and_keeps_disaggregation(built):
    _, data = built
    rec = pm.reconcile(data.with_series(z="c + i + g"), ["c", "i", "g"], "z")
    assert rec.links()["c"] == ["g", "i", "z"]
    out = rec.to_dataset(data)
    assert out.variables["c"].extra["reconciliation"]["linked"] == ["g", "i", "z"]
    con = pm.Constraints.from_identities(data, ["y = c + i + g"])
    out = pm.reconcile(data, constraints=con, fixed=["c", "i", "g"]).to_dataset(data)
    extra = out.variables["y"].extra
    assert "disaggregation" in extra and extra["reconciliation"]["linked"] == ["c", "g", "i"]
    assert extra["reconciliation"]["constraints"] == ["y = c + i + g"]
    assert out.flags["y"].notna().any() and out.flags["c"].isna().all()  # only what moved is flagged


# -- overlap ----------------------------------------------------------------------------------------------------------


def _kinds(model, data):
    return {(f.kind, f.regressor) for f in overlap_findings(model, data)}


def test_overlap_direct_lagged_transformed(built):
    _, data = built
    assert _kinds("y ~ c", data) == {("direct", "c")}
    assert _kinds("y ~ c[-1]", data) == {("lagged", "c[-1]")}
    assert _kinds("y ~ log(c)", data) == {("transformed", "log(c)")}
    assert _kinds("y ~ dlog(i)", data) == {("direct", "dlog(i)")}  # the same term as the interpolation used
    assert _kinds("y ~ g + y[-1]", data) == set()  # own lags and other series are not overlap
    derived = data.with_series(gi="dlog(i)")
    assert _kinds("y ~ gi", derived) == {("transformed", "gi")}


def test_overlap_shared_reverse_accounting_and_common_input(macro):
    annual = macro.to_freq("Y")
    hi = macro.drop("y", "i")
    data = pm.TemporalDisaggregation("y ~ c").fit(annual, hi).to_dataset(macro)
    data = pm.TemporalDisaggregation("i ~ c").fit(annual, data.drop("i")).to_dataset(data)
    assert ("shared indicator", "i") in _kinds("y ~ i", data)
    rev = pm.TemporalDisaggregation("i ~ y").fit(annual, macro.drop("i")).to_dataset(macro)
    assert _kinds("y ~ i", rev) == {("direct", "i")}  # the regressor was built from the dependent variable
    rec = pm.reconcile(data, constraints=pm.Constraints.from_identities(data, ["y = c + i + g"]), fixed=["c", "g"]).to_dataset(data)
    kinds = _kinds("y ~ g", rec)
    assert ("accounting", "g") in kinds
    f = pm.TemporalDisaggregation("y ~ x").fit(annual, macro.drop("y").with_series(x="c + g"))
    common = f.to_dataset(macro.with_series(x="c + g"))
    assert ("common input", "g") in _kinds("y ~ g", common)


def test_indicator_overlap_table_and_no_records(built, macro):
    _, data = built
    t = pm.indicator_overlap("y ~ c + g", data)
    assert t.columns == ["kind", "series", "regressor", "through", "detail"] and len(t.rows) == 1
    assert "not proof" in t.notes[0]
    empty = pm.indicator_overlap("y ~ c", macro)
    assert not empty.rows and empty.notes[0].startswith("No overlap")


def test_equation_fit_cautions_without_raising(built, macro):
    _, data = built
    fit = pm.Equation("y ~ c + g").fit(data)
    warned = [w for w in fit.provenance.warnings if w.startswith("IndicatorOverlapWarning")]
    assert len(warned) == 1 and "direct overlap" in warned[0]
    assert any("IndicatorOverlapWarning" in n for n in fit.summary().notes)
    assert not any("IndicatorOverlap" in w for w in pm.Equation("y ~ c + g").fit(macro).provenance.warnings)
    assert not any("IndicatorOverlap" in w for w in pm.Equation("y ~ g").fit(data).provenance.warnings)
    odd = pm.Dataset.example()  # a malformed record (an older build, a plugin) cautions; the fit still runs
    odd.variables["y"].extra["disaggregation"] = {"method": "chow-lin", "indicators": 7}
    assert any("could not read" in w for w in pm.Equation("y ~ c + g").fit(odd).provenance.warnings)


# -- metrics ----------------------------------------------------------------------------------------------------------


def test_metrics_perfect_and_short_sample(macro):
    y = macro["y"]
    m, notes = pm.disaggregation_metrics(y, y)
    assert list(m.index) == list(METRICS)
    assert m["level_rmse"] == 0 and m["growth_correlation"] == pytest.approx(1) and m["volatility_ratio"] == pytest.approx(1)
    assert m["acf_distortion"] == 0 and m["spectral_distortion"] == 0 and m["turning_points_matched"] == 1
    short, notes = pm.disaggregation_metrics(y.iloc[:12], y.iloc[:12])
    assert np.isnan(short["acf_distortion"]) and np.isnan(short["spectral_distortion"])
    assert any("autocorrelation" in n for n in notes) and any("spectral" in n for n in notes)


def test_metrics_intervals_and_negative_series(macro):
    y = macro["y"]

    def around(e):
        iv = pd.DataFrame({"lower": e - 1, "upper": e + 1}, index=y.index)
        iv.attrs["coverage"] = 0.9
        return iv

    m, _ = pm.disaggregation_metrics(y + 0.5, y, intervals=around(y + 0.5))
    assert m["coverage"] == 1 and m["interval_score"] == pytest.approx(2.0) and m["level_bias"] == pytest.approx(0.5)
    m, _ = pm.disaggregation_metrics(y + 2, y, intervals=around(y + 2))
    assert m["coverage"] == 0 and m["interval_score"] == pytest.approx(2 + 20 * 1)  # width + (2 / alpha) x the miss
    d = y.diff().dropna()
    m, notes = pm.disaggregation_metrics(d, d)
    assert m["growth_rmse"] == 0 and any("first difference" in n for n in notes)
    shifted = d - d.min() + 1  # positive, against an actual that is not: both in first differences, so equal changes
    m, _ = pm.disaggregation_metrics(shifted, d)
    assert m["growth_rmse"] == pytest.approx(0, abs=1e-9)


# -- pseudo-disaggregation --------------------------------------------------------------------------------------------


def test_pseudo_disaggregation_scenarios(macro):
    T = pm.TemporalDisaggregation
    study = pm.pseudo_disaggregation(macro, [T("y ~ c + i"), T("y ~ c", method="denton")],
                                     scenarios=[pm.Scarcity(), pm.Scarcity(years=8), pm.Scarcity(withhold=2),
                                                pm.Scarcity(noise=0.02, name="noisy")], replications=3, seed=4)
    r = study.results
    assert len(r) == 2 * (1 + 1 + 1 + 3)
    t = study.table()
    assert (t["benchmark_gap"].fillna(0) < 1e-6).all()
    full = t.xs("full information", level="scenario")
    assert np.isnan(full.loc["denton: y ~ c", "coverage"]) and 0 <= full.loc["chow-lin: y ~ c + i", "coverage"] <= 1
    withheld = t.xs("2 withheld", level="scenario")
    assert withheld["extrapolated_growth_rmse"].notna().all() and withheld["revision_rmse"].notna().all()
    assert np.isnan(full["revision_rmse"]).all()
    noisy = r[r.scenario == "noisy"]
    assert noisy.groupby("method").growth_rmse.nunique().min() == 3  # fresh noise in each replication
    assert (t.xs("noisy", level="scenario").growth_rmse > full.growth_rmse).all()
    again = pm.pseudo_disaggregation(macro, [T("y ~ c + i"), T("y ~ c", method="denton")],
                                     scenarios=[pm.Scarcity(noise=0.02, name="noisy")], replications=3, seed=4)
    pd.testing.assert_frame_equal(again.results.reset_index(drop=True), noisy.reset_index(drop=True))
    s = study.summary()
    assert "level RMSE" in s.columns and any("Monte Carlo standard error" in n for n in s.notes)
    c = study.compare("level_rmse")
    assert c.rows[0][1] == 1.0
    assert study.plot() is not None
    assert study.provenance.data_fingerprint


def test_pseudo_disaggregation_withholds_the_target_and_checks_methods(macro):
    T = pm.TemporalDisaggregation
    with pytest.raises(pm.SpecificationError, match="withheld"):
        pm.pseudo_disaggregation(macro, [T("y ~ y[-1]")])
    with pytest.raises(pm.SpecificationError, match="one target"):
        pm.pseudo_disaggregation(macro, [T("y ~ c"), T("c ~ y")])
    with pytest.raises(pm.SpecificationError, match="aggregated by"):
        pm.pseudo_disaggregation(macro, [T("y ~ c", conversion="average")])
    with pytest.raises(pm.SpecificationError, match="different names"):
        pm.pseudo_disaggregation(macro, [T("y ~ c")], scenarios=[pm.Scarcity(), pm.Scarcity()])
    with pytest.raises(pm.SpecificationError):
        pm.Scarcity(years=2)


def test_recovery_reports_interpolation_effect_and_overlap(macro):
    study = pm.pseudo_disaggregation(macro, [pm.TemporalDisaggregation("y ~ c")])
    t = study.recovery("y ~ c + g")
    assert [i.split(" | ")[1] for i in t.index] == ["const", "c", "g"]
    assert any("direct (c)" in n for n in t.notes)
    t2 = study.recovery(lambda d: pm.Equation("y ~ g").fit(d))
    assert len(t2.rows) == 2


# -- estimates across simulated paths ---------------------------------------------------------------------------------


def test_propagate_labels_sensitivity_unless_d12_holds(macro):
    fit = pm.TemporalDisaggregation("y ~ c + i").fit(macro.to_freq("Y"), macro)
    drawn = fit.draws(30, parameters=True, seed=2)
    mi = drawn.propagate("y ~ c + i", macro)
    assert mi.rubin and mi.inference == "multiple imputation"
    c = mi.combined()
    assert (c["std err"] > mi.table()["sd between draws"]).all() and c["fraction missing information"].between(0, 1).all()
    other = drawn.propagate("y ~ c + g", macro)
    assert not other.rubin and "g is in the analysis but not an indicator" in other.reason
    with pytest.raises(pm.errors.NotSupportedError, match="sensitivity analysis"):
        other.combined()
    held = fit.draws(30, seed=2).propagate("y ~ c", macro)
    assert not held.rubin and "parameters at their estimates" in held.reason
    stat = drawn.propagate("y ~ c + i", macro, statistic=lambda f: {"mpc": f.params.values[1]})
    assert stat.names == ("mpc",) and not stat.rubin and "no standard errors" in stat.reason
    unknown = drawn.propagate(lambda d: pm.Equation("y ~ c").fit(d), macro, draws=10)
    assert unknown.draws == 10 and "not known" in unknown.reason
    known = drawn.propagate(lambda d: pm.Equation("y ~ c").fit(d), macro, draws=10, variables=["y", "c"])
    assert known.rubin
    assert "sensitivity analysis" in other.summary().title and other.plot() is not None
    again = fit.draws(30, parameters=True, seed=2).propagate("y ~ c + i", macro)
    np.testing.assert_array_equal(again.estimates, mi.estimates)


# -- Monte Carlo evidence (slow tier) ---------------------------------------------------------------------------------


@pytest.mark.slow
def test_interpolation_attenuates_a_regressor_left_out_of_the_indicators_and_rubin_covers():
    """Brief section 14: y = 10 + x + 0.5 z + e at the quarterly frequency, observed annually. Interpolated with x
    alone, a regression of the reconstruction on x and z attenuates z's coefficient; with x and z as indicators it
    does not. Rubin's rules over draws with the parameters cover the true coefficient near the nominal rate, where the
    point path alone (its OLS standard errors taken at face value) covers far too rarely."""
    rng = np.random.default_rng(20261219)
    reps, nominal = 120, 0.9
    out = []
    for r in range(reps):
        q, a = _simulate(rng)
        hi = q.drop("y")
        without = pm.TemporalDisaggregation("y ~ x").fit(a, hi)
        with_z = pm.TemporalDisaggregation("y ~ x + z").fit(a, hi)
        g1 = pm.Equation("y ~ x + z").fit(without.to_dataset(q)).params.as_dict()["z"]
        point = pm.Equation("y ~ x + z").fit(with_z.to_dataset(q)).params
        mi = with_z.draws(30, parameters=True, seed=r).propagate("y ~ x + z", q)
        assert mi.rubin
        c = mi.combined().loc["z"]
        from scipy import stats

        z_mi = stats.t.ppf(0.5 + nominal / 2, c["df"])
        z_n = stats.norm.ppf(0.5 + nominal / 2)
        out.append((g1, point.values[2], abs(c["estimate"] - 0.5) <= z_mi * c["std err"], abs(point.values[2] - 0.5) <= z_n * point.se[2]))
    res = np.array(out, float)
    bias = res[:, :2].mean(axis=0) - 0.5
    mcse = res[:, :2].std(axis=0, ddof=1) / np.sqrt(reps)
    assert bias[0] < -5 * mcse[0]  # attenuated when z is not an indicator
    assert abs(bias[1]) < 3 * mcse[1]  # not when it is
    cover_mi, cover_point = res[:, 2].mean(), res[:, 3].mean()
    se_cover = np.sqrt(nominal * (1 - nominal) / reps)
    assert abs(cover_mi - nominal) < 3 * se_cover
    assert cover_point < cover_mi - 3 * se_cover


@pytest.mark.slow
def test_pseudo_disaggregation_coverage_under_the_model():
    """Chow-Lin's intervals (parameters included) cover the withheld quarters near the nominal rate when the data
    come from its model. Observed: about 0.93 for 0.90 (Monte Carlo se 0.01), a little over, as rho's maximum
    likelihood estimate in 30 years runs high; the check allows 0.05 either way."""
    rng = np.random.default_rng(7)
    covers = []
    for _ in range(60):
        q, _ = _simulate(rng, rho=0.6)
        study = pm.pseudo_disaggregation(q, [pm.TemporalDisaggregation("y ~ x + z")], coverage=0.9)
        covers.append(study.results["coverage"].iloc[0])
    covers = np.array(covers)
    mcse = covers.std(ddof=1) / np.sqrt(len(covers))
    assert abs(covers.mean() - 0.9) < 0.05 and mcse < 0.02
