"""The renames of docs/notes/api-conventions.md keep the old names working, group by group, as tests/
test_target_renames.py does for ``target``: the old keyword gives the same result with a DeprecationWarning; a value
saved under the old field name, a recorded call saved at the old version and a dialog step saved at the old schema all
read back silently and give the same numbers."""

import importlib.util
import warnings

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.codec import decode, encode
from pymetrix.commands.registry import from_json

import _gallery

FINANCE = importlib.util.find_spec("pymetrix_finance") is not None


def _old(name, old, new):
    return pytest.warns(DeprecationWarning, match=rf"argument '{old}' of {name}\(\) is now called '{new}'")


def _silent():
    w = warnings.catch_warnings()
    w.__enter__()
    warnings.simplefilter("error", DeprecationWarning)
    return w


def _build(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _gallery.build(name)


def _replay_old(session, code, version, renames):
    """Run ``code`` (one recorded call), then replay the same call as saved at ``version`` with the old names: the two
    results, and the recorded call (at the new version, with the new names)."""
    from pymetrix.calls import Call

    session.run_code(code)
    call = session.history[-1].command
    assert call.version == version + 1, (call.function, call.version)
    saved = dict(call.arguments)
    for old, new in renames.items():
        if old == "alpha" and new == "coverage" or old == "level" and new == "alpha":  # the value as saved before: 1 - x
            assert new in saved, (new, sorted(saved))
            saved[old] = round(1 - saved.pop(new), 12)
            continue
        assert new in saved, (new, sorted(saved))
        saved[old] = saved.pop(new)
    w = _silent()
    try:
        session.run(Call(call.function, version, call.receiver, saved, output="older"))
    finally:
        w.__exit__(None, None, None)
    return session.objects[call.output] if call.output else None, session.objects["older"], call


def _walks(T=150, seed=3):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(size=T))
    y = 1 + x + rng.normal(size=T) * 0.5
    return Dataset.from_frame(pd.DataFrame({"y": y, "x": x}, index=pd.period_range("1950Q1", periods=T, freq="Q", name="time")))


# -- H1: GIRFs horizons -> periods --------------------------------------------------------------------------------------


def test_h1_girf_horizons():
    from pymetrix.commands import Session

    tar = _build("FittedThresholdAR")
    new = tar.girf(size=(1, -1), periods=4, draws=20, seed=1)
    with _old(r"FittedThresholdAR\.girf", "horizons", "periods"):
        old = tar.girf(size=(1, -1), horizons=4, draws=20, seed=1)
    pd.testing.assert_frame_equal(old.to_frame(), new.to_frame())
    s = Session()
    s.objects["tar"] = tar
    a, b, _ = _replay_old(s, "g = tar.girf(size=(1, -1), periods=4, draws=20, seed=1)", 1, {"horizons": "periods"})
    pd.testing.assert_frame_equal(a.to_frame(), b.to_frame())
    step = from_json({"kind": "command", "id": "pymetrix:generalised_impulse_responses", "version": 1,
                      "fields": {"fit": "tar", "horizons": 4, "draws": 20}})
    assert step.periods == 4 and step.to_code() == "girf = tar.girf(periods=4, draws=20)"


# -- H2, H3: h -> horizon -----------------------------------------------------------------------------------------------


@pytest.mark.skipif(not FINANCE, reason="the finance plugin")
def test_h2_finance_forecasts():
    har = _build("FittedHAR")
    with _old(r"FittedHAR\.forecast", "h", "horizon"):
        old = har.forecast(h=5)
    pd.testing.assert_series_equal(old, har.forecast(horizon=5))


def test_h3_sensitivity_irf():
    from pymetrix.sensitivity import irf

    with _old("irf", "h", "horizon"):
        assert irf("r", "y", h=8) == irf("r", "y", horizon=8)


# -- S1: reps -> draws --------------------------------------------------------------------------------------------------


def test_s1_bootstrap_counts():
    pytest.importorskip("arch")  # spa, the MCS and StepM are arch's
    from pymetrix import gregory_hansen
    from pymetrix.stats.evaluation import model_confidence_set, spa, stepm

    rng = np.random.default_rng(0)
    losses = {k: pd.Series(rng.normal(size=120) ** 2 * s) for k, s in (("a", 1.0), ("b", 1.3), ("c", 1.1))}
    with _old("spa", "reps", "draws"):
        old = spa(losses["a"], {"b": losses["b"]}, reps=100, seed=1)
    assert old.p_value == spa(losses["a"], {"b": losses["b"]}, draws=100, seed=1).p_value
    with _old("model_confidence_set", "reps", "draws"):
        old = model_confidence_set(losses, reps=100, seed=1)
    assert str(old) == str(model_confidence_set(losses, draws=100, seed=1))
    with _old("stepm", "reps", "draws"):
        old = stepm(losses["a"], {"b": losses["b"], "c": losses["c"]}, reps=100, seed=1)
    assert str(old) == str(stepm(losses["a"], {"b": losses["b"], "c": losses["c"]}, draws=100, seed=1))
    tar = _build("FittedThresholdAR")
    with _old(r"FittedThresholdAR\.linearity_test", "reps", "draws"):
        assert tar.linearity_test(reps=19, seed=2).p_value == tar.linearity_test(draws=19, seed=2).p_value
    with _old("gregory_hansen", "reps", "draws"):
        old = gregory_hansen(_walks(), "y", ["x"], reps=30, seed=1)
    assert old.p_value == gregory_hansen(_walks(), "y", ["x"], draws=30, seed=1).p_value


def test_s1_backtest_spa_replays_and_dialog_steps_open():
    pytest.importorskip("arch")
    from pymetrix.commands import Session

    bt = _build("Backtest")
    s = Session()
    s.objects.update(bt=bt, other=bt)
    variable = bt.errors["variable"].iloc[0]
    a, b, _ = _replay_old(s, f"r = bt.spa({{'other': other}}, {variable!r}, draws=50, seed=1)", 1, {"reps": "draws"})
    assert a.statistic == b.statistic
    for cid, fields, new in [
        ("pymetrix:superior_predictive_ability", {"benchmark": "a", "models": "b", "variable": "y", "reps": 300}, 300),
        ("pymetrix:compare_many_forecasts", {"backtests": "a, b", "variable": "y", "reps": 300}, 300),
        ("pymetrix:propensity_weighting", {"outcome": "y", "treatment": "d", "covariates": "x", "reps": 300}, 300),
    ]:
        step = from_json({"kind": "command", "id": cid, "version": 1, "fields": fields})
        assert step.draws == new and not hasattr(step, "reps")
    assert from_json({"kind": "command", "id": "pymetrix:propensity_weighting", "version": 1,
                      "fields": {"outcome": "y", "treatment": "d", "covariates": "x"}}).controls == "x"


# -- S2: the copulas' n_boot -> draws -----------------------------------------------------------------------------------


@pytest.mark.skipif(not FINANCE, reason="the finance plugin")
def test_s2_copula_goodness_of_fit():
    from pymetrix.commands import Session
    from pymetrix_finance import copulas as cp

    U = np.random.default_rng(1).uniform(size=(150, 2))
    with _old("gof_test", "n_boot", "draws"):
        old = cp.gof_test(U, "clayton", n_boot=20, seed=3)
    assert old == cp.gof_test(U, "clayton", draws=20, seed=3)
    s = Session()
    s.objects["data"] = _gallery._two_returns()
    s.run_code("from pymetrix import copula")
    a, b, call = _replay_old(s, "c = copula(data, ['x', 'y'], family='clayton', gof=True, draws=10)", 1, {"n_boot": "draws"})
    assert a.gof_result == b.gof_result and call.arguments["draws"] == 10


# -- S3, S4, S5: replications and reps -> draws -------------------------------------------------------------------------


@pytest.mark.macro  # the whole product's lists, the DSGE layer's dialogs and results among them
def test_s3_third_order_irf():
    sol = _build("ThirdOrderSolution")
    with _old(r"ThirdOrderSolution\.irf", "replications", "draws"):
        old = sol.irf(4, replications=20, seed=1)
    new = sol.irf(4, draws=20, seed=1)
    assert np.allclose(np.asarray(old.values), np.asarray(new.values))


def test_s4_panel_tests_and_s5_perron():
    from pymetrix.stats.panel_tests import CIPS
    from pymetrix.stats.unit_root_extra import PerronBreak, perron_simulated

    with _old("CIPS", "replications", "draws"):
        assert CIPS("y", replications=200) == CIPS("y", draws=200)
    with pytest.warns(DeprecationWarning, match=r"CIPS\.replications is deprecated .* use \.draws"):
        assert CIPS("y", draws=200).replications == 200
    for value, old in ((CIPS("y", draws=200), "replications"), (PerronBreak("y", draws=300), "reps")):
        saved = encode(value)
        saved[old] = saved.pop("draws")  # as a project saved before the rename has it
        w = _silent()
        try:
            assert decode(saved) == value
        finally:
            w.__exit__(None, None, None)
    with _old("PerronBreak", "reps", "draws"):
        assert PerronBreak("y", reps=300) == PerronBreak("y", draws=300)
    with _old("perron_simulated", "reps", "draws"):
        assert np.array_equal(perron_simulated(60, 30, "A", 0, reps=20, seed=1), perron_simulated(60, 30, "A", 0, draws=20, seed=1))


# -- R1, R2: y, x -> outcome, regressors --------------------------------------------------------------------------------


def test_r1_r2_outcome_and_regressors():
    from pymetrix import cointegrating_regression
    from pymetrix.commands import Session

    data = _walks()
    new = cointegrating_regression(data, outcome="y", regressors=["x"])
    with pytest.warns(DeprecationWarning, match="argument 'y' of cointegrating_regression"):
        old = cointegrating_regression(data, y="y", x=["x"])
    assert np.allclose(old.params, new.params)
    s = Session()
    s.objects["data"] = data
    a, b, _ = _replay_old(s, "c = cointegrating_regression(data, 'y', ['x'])", 1, {"y": "outcome", "x": "regressors"})
    assert np.allclose(a.params, b.params)
    for cid, version in (("pymetrix:fit_cointegrating_regression", 2), ("pymetrix:fit_kernel_regression", 1),
                         ("pymetrix:fit_panel_mean_group", 1), ("pymetrix:gregory_hansen_test", 1)):
        step = from_json({"kind": "command", "id": cid, "version": version, "fields": {"y": "y", "x": "a, b"}})
        assert (step.outcome, step.regressors) == ("y", "a, b") and not hasattr(step, "y")


# -- R3: covariates -> controls -----------------------------------------------------------------------------------------


def test_r3_controls():
    from pymetrix import treatment_effect
    from pymetrix.treatment import TreatmentEffect

    rng = np.random.default_rng(4)
    n = 400
    z = rng.integers(0, 2, n).astype(float)
    d = (rng.random(n) < np.where(z == 1, 0.7, 0.3)).astype(float)
    data = Dataset.from_frame(pd.DataFrame({"i": range(n), "y": 1 + 2 * z + 1.5 * d + rng.normal(size=n), "d": d, "z": z}), entity="i")
    new = treatment_effect(data, "y", "d", controls=["z"], draws=5)
    with pytest.warns(DeprecationWarning, match="argument 'covariates' of treatment_effect"):
        old = treatment_effect(data, "y", "d", covariates=["z"], reps=5)
    assert (old.estimate, old.se) == (new.estimate, new.se) and new.controls == ("z",) and new.draws == 5
    with pytest.warns(DeprecationWarning, match=r"TreatmentEffect\.covariates is deprecated"):
        assert new.covariates == ("z",)
    state = dict(new.__dict__)
    state["covariates"], state["reps"] = state.pop("controls"), state.pop("draws")  # pickled before the rename
    restored = object.__new__(TreatmentEffect)
    restored.__setstate__(state)
    assert restored.controls == ("z",) and restored.draws == 5
    step = from_json({"kind": "command", "id": "pymetrix:fit_staggered_did", "version": 1,
                      "fields": {"outcome": "y", "treatment": "d", "covariates": "x"}})
    assert step.controls == "x"


# -- R4: predictors -> regressors ---------------------------------------------------------------------------------------


def test_r4_regressors():
    # growth_at_risk and its predictors= went in 0.1.0a31 (at_risk replaces it outright); the dialog's steps still open
    step = from_json({"kind": "command", "id": "pymetrix:fit_growth_at_risk", "version": 1,
                      "fields": {"growth": "g", "predictors": "nfci"}})
    assert (step.outcome, step.regressors) == ("g", "nfci")


# -- I5, I6: test levels -> alpha, diagnostics_alpha --------------------------------------------------------------------


@pytest.mark.skipif(not FINANCE, reason="the finance plugin")
def test_i5_vine_alpha():
    from pymetrix_finance.vines import vine_copula

    data = _gallery._three_returns()
    new = vine_copula(data, ["x", "y", "z"], indeptest=True, alpha=0.2)
    with pytest.warns(DeprecationWarning, match="argument 'level' of vine_copula"):
        old = vine_copula(data, ["x", "y", "z"], indeptest=True, level=0.2)
    assert str(old.summary()) == str(new.summary())


def test_i6_specification_grid():
    grid = _build("SpecificationResults")
    with pytest.warns(DeprecationWarning, match=r"SpecificationResults\.level is deprecated"):
        assert grid.level == grid.diagnostics_alpha == 0.05
    saved = grid.__dict__.copy()
    saved["level"] = saved.pop("diagnostics_alpha")
    restored = object.__new__(type(grid))
    restored.__setstate__(saved)
    assert restored.diagnostics_alpha == 0.05


# -- I1, I2: band and forecast alpha -> coverage (alpha=0.05 is coverage=0.95) ----------------------------------------


def _var():
    from pymetrix import VAR

    return VAR(["dly", "dlc"], lags=1).fit(_macro_growth())


def _macro_growth():
    return _gallery._macro().derive(dly="100*dlog(y)", dlc="100*dlog(c)")


def test_i1_band_alpha_converts():
    from pymetrix.commands import Session

    var = _var()
    new = var.irf(6, draws=40, coverage=0.68, seed=1)
    with pytest.warns(DeprecationWarning, match=r"argument 'alpha' of FittedVAR\.irf\(\) is now called 'coverage', with coverage = "
                                                 r"1 - alpha: alpha=0\.32 is coverage=0\.68"):
        old = var.irf(6, draws=40, alpha=0.32, seed=1)
    assert old.coverage == new.coverage == pytest.approx(0.68)
    assert np.array_equal(old.lower, new.lower) and np.array_equal(old.upper, new.upper)
    s = Session()
    s.objects["var"] = var
    a, b, call = _replay_old(s, "r = var.irf(6, draws=40, coverage=0.68, seed=1)", 1, {"alpha": "coverage"})
    assert call.arguments["coverage"] == 0.68 and np.array_equal(a.lower, b.lower)
    # the default: saved before as alpha=0.05, replayed as coverage=0.95, the same bands bit for bit
    a, b, _ = _replay_old(s, "r = var.irf(6, draws=40, seed=1)", 1, {"alpha": "coverage"})
    assert b.coverage == a.coverage == 0.95 and np.array_equal(a.upper, b.upper)


def test_i1_dialog_steps_saved_with_alpha():
    step = from_json({"kind": "command", "id": "pymetrix:fit_local_projection", "version": 1,
                      "fields": {"response": "y", "shock": "s", "alpha": 0.32}})
    assert step.coverage == 0.68 and not hasattr(step, "alpha")
    step = from_json({"kind": "command", "id": "pymetrix:proxy_svar", "version": 2, "fields": {"instrument": "z", "alpha": 0.1}})
    assert step.coverage == 0.9
    assert from_json({"kind": "command", "id": "pymetrix:proxy_svar", "version": 1,  # both renames, through two migrations
                      "fields": {"instrument": "z", "target": "y", "alpha": 0.05}}).coverage == 0.95


def test_i2_forecast_alpha_converts():
    from pymetrix import Equation
    from pymetrix.commands import Session

    data = _gallery._macro()
    fit = Equation("c ~ y + c[-1]").fit(data, span=("1960Q1", "2015Q4"))
    span = ("2016Q1", "2017Q4")
    new = fit.forecast(data, span, coverage=0.9).frame
    with pytest.warns(DeprecationWarning, match=r"argument 'alpha' of FittedEquation\.forecast\(\) is now called 'coverage'"):
        old = fit.forecast(data, span, alpha=0.1).frame
    pd.testing.assert_frame_equal(old, new)
    s = Session()
    s.objects.update(data=data, fit=fit)
    a, b, _ = _replay_old(s, "f = fit.forecast(data, ('2016Q1', '2017Q4'))", 1, {"alpha": "coverage"})
    pd.testing.assert_frame_equal(a.frame, b.frame)


def test_the_band_dialogs_write_coverage():
    from pymetrix.commands import Session
    from pymetrix.commands.builtin import ImpulseResponse

    s = Session()
    s.objects["var"] = _var()
    s.objects["data"] = _macro_growth()
    s.run(ImpulseResponse(var="var", periods=6, draws=40, coverage=0.68))
    assert "coverage=0.68" in s.history[-1].code and "alpha" not in s.history[-1].code


# -- I3: nowcast densities level -> coverage ----------------------------------------------------------------------------


def test_i3_nowcast_density_coverage():
    from pymetrix.nowcast import NowcastDensity

    density = NowcastDensity("gy", pd.Series([1.0, 2.0]), pd.Series([0.5, 0.5]), 0.8)
    assert density.coverage == 0.8
    with pytest.warns(DeprecationWarning, match=r"NowcastDensity\.level is deprecated"):
        assert density.level == 0.8
    with _old("NowcastDensity", "level", "coverage"):
        assert NowcastDensity("gy", pd.Series([1.0]), pd.Series([0.5]), level=0.8).coverage == 0.8
    with _old(r"NowcastDensity\.interval", "level", "coverage"):
        old = density.interval(level=0.5)
    pd.testing.assert_frame_equal(old, density.interval(coverage=0.5))
    state = dict(density.__dict__)
    state["level"] = state.pop("coverage")  # pickled (a project's cache) before the rename
    restored = object.__new__(NowcastDensity)
    restored.__setstate__(state)
    assert restored.coverage == 0.8


# -- I4: parameter intervals level -> alpha (level=0.9 is alpha=0.1) ----------------------------------------------------


def test_i4_coefficient_figure_and_its_dialog():
    from pymetrix import Equation, coefficient_figure

    fit = Equation("c ~ y").fit(_gallery._macro())
    with _old("coefficient_figure", "level", "alpha"):
        old = coefficient_figure(fit, level=0.9)
    new = coefficient_figure(fit, alpha=0.1)
    assert [(l.lower.tolist(), l.upper.tolist()) for l in old.panels[0].layers] == [(l.lower.tolist(), l.upper.tolist()) for l in new.panels[0].layers]
    step = from_json({"kind": "command", "id": "pymetrix:coefficient_plot", "version": 1, "fields": {"results": "fit", "level": "90"}})
    assert step.alpha == "0.1" and not hasattr(step, "level")
    step = from_json({"kind": "command", "id": "pymetrix:double_ml_sensitivity_analysis", "version": 1,
                      "fields": {"fit": "dml", "level": 0.9}})
    assert step.alpha == 0.1
