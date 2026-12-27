"""Advanced settings of five dialogs, each against the API call that gives the same result: the conditional forecast
(conditions on the shocks only; the Bootstrap group's inactive settings; moving or stationary blocks), the forecast
(Advanced settings filtered by the model chosen: equation, least-squares VAR, Bayesian VAR), the VAR (lag decay of
the Minnesota and independent priors), the dynamic factor model (idiosyncratic dynamics, EM iterations, the outlier
measure, masks by series) and a solved model's impulse responses (correlated shocks orthogonalised in the model's
order, several shocks in one run, sizes and correlations from an estimated model).

For each: the dialog's code is the API call (numbers compared), validation accepts the valid combinations and only
those, a saved project reopens and replays, and a step saved before the new fields replays as before. The shared
form rule (hidden and inactive fields at their defaults: ``forms.active_values``) is checked on two other dialogs
with conditional fields too."""

import os
import warnings

import numpy as np
import pandas as pd
import pytest

from pymetrix import VAR, Bayes, Bootstrap, Dataset, Equation, Minnesota, NormalWishart
from pymetrix.codec import decode
from pymetrix.commands import ConditionalForecast, FitVAR, Session, load_project, save_project
from pymetrix.commands.builtin import Forecast
from _macro import missing  # noqa: E402 - stand-ins for the pymetrix-macro plugin's names (tests/_macro.py)
try:  # the DSGE layer, the pymetrix-macro plugin's (without it, the tests that use it skip: tests/_macro.py)
    from pymetrix.commands.model_irf import ModelImpulseResponses
except (ImportError, LookupError):  # the plugin is not installed
    ModelImpulseResponses = missing("ModelImpulseResponses")
from pymetrix.commands.nowcast import FitDynamicFactor
from pymetrix.forms import active_values, form_spec, missing_fields
from pymetrix.nowcast import DynamicFactor

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SPAN = ("2025Q1", "2025Q4")


@pytest.fixture(scope="module")
def macro():
    data = Dataset.example("sample_macro")
    return data, VAR(["c", "y", "i"], lags=2).fit(data), VAR(["c", "y", "i"], lags=2).fit(data, method=Bayes(draws=60, seed=1))


@pytest.fixture
def session(macro):
    data, _, bvar = macro
    s = Session()
    s.objects["data"] = data
    s.run(FitVAR("c, y, i"))  # a step, so a saved project makes it again
    s.objects.update(bvar=bvar, eq=Equation("c ~ y + c[-1]").fit(data))
    return s


@pytest.fixture
def form():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from pymetrix.ui.qt import command_dialog

    app = QApplication.instance() or QApplication([])
    made = []

    def make(session, command, cls=None):
        dialog = command_dialog(cls or type(command), session, initial=command)
        made.append(dialog)
        return dialog

    yield make
    for dialog in made:
        dialog.close()
        dialog.deleteLater()
    app.processEvents()


def _ok(dialog, session, monkeypatch):
    """Press OK (the step run on this thread) and return the step recorded."""
    from PySide6.QtWidgets import QDialogButtonBox

    from pymetrix.ui import qt

    monkeypatch.setattr(qt, "run_blocking", lambda fn, title: fn())
    before = len(session.history)
    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
    assert len(session.history) == before + 1, getattr(dialog, "last_error", None)
    return session.history[-1]


def _reopen(session, tmp_path, name="p.pymx"):
    return load_project(save_project(session, tmp_path / name), trust=False)


# ---------------------------------------------------------------------------------------------- conditional forecast

def test_conditions_on_the_shocks_alone_are_accepted_and_match_the_api(session, macro, form, monkeypatch, tmp_path):
    _, var, _ = macro
    cmd = ConditionalForecast("var", *SPAN, shock_conditions="y=0")
    assert cmd.validate(session) == []
    spec = {s.name: s for s in form_spec(ConditionalForecast)}["conditions"]
    assert not missing_fields([spec], {"conditions": ""})  # not marked required: the shocks may carry the conditions
    expected = var.conditional_forecast(session["data"], SPAN, {}, shock_conditions={"y": 0.0})
    assert len(expected.frame) == 4
    dialog = form(session, cmd)
    code = dialog.code_text()
    assert code == "conditional = var.conditional_forecast(data, ('2025Q1', '2025Q4'), {}, shock_conditions={'y': 0.0})"
    record = _ok(dialog, session, monkeypatch)
    assert record.ok and record.code == code
    pd.testing.assert_frame_equal(session["conditional"].frame, expected.frame)
    reopened = _reopen(session, tmp_path)
    pd.testing.assert_frame_equal(reopened["conditional"].frame, expected.frame)
    assert form(reopened, reopened.history[-1].command).code_text() == code


def test_some_condition_is_still_required(session):
    assert "at least one condition" in ConditionalForecast("var", *SPAN).validate(session)[0]
    assert ConditionalForecast("var", *SPAN, conditions="y=600", shock_conditions="c=0").validate(session) == []


def test_switching_the_bootstrap_to_none_leaves_the_hidden_block_length_out(session, macro, form, monkeypatch):
    _, var, _ = macro
    dialog = form(session, ConditionalForecast("var", *SPAN, conditions="y=600", bootstrap_kind="block", block_length=5))
    dialog.show_advanced(True)
    dialog.editors["bootstrap_kind"].set("none")
    assert not dialog.row_visible("block_length")
    assert dialog.editors["block_length"].get() == 5  # kept in its box, should Block be chosen again
    assert "bootstrap" not in dialog.code_text()
    record = _ok(dialog, session, monkeypatch)
    assert record.ok and record.command.block_length == 0 and record.command.bootstrap_kind == "none"
    pd.testing.assert_frame_equal(session["conditional"].frame, var.conditional_forecast(session["data"], SPAN, {"y": 600.0}).frame)
    # the command alone (a script, an old step) with an inactive setting: not an error, not used
    stale = ConditionalForecast("var", *SPAN, conditions="y=600", block_length=5, wild_dist="mammen")
    assert stale.validate(session) == [] and stale.to_call(session).arguments["bootstrap"] is None


def test_only_the_chosen_kinds_settings_reach_the_bootstrap(session):
    wild = ConditionalForecast("var", *SPAN, conditions="y=600", bootstrap_kind="wild", wild_dist="mammen", block_length=7,
                               block_type="stationary")
    assert decode(wild.to_call(session).arguments["bootstrap"]) == Bootstrap("wild", wild_dist="mammen")
    residual = ConditionalForecast("var", *SPAN, conditions="y=600", bootstrap_kind="residual", wild_dist="mammen")
    assert decode(residual.to_call(session).arguments["bootstrap"]) == Bootstrap("residual")


def test_stationary_blocks_match_the_api_and_replay(session, macro, form, monkeypatch, tmp_path):
    _, var, _ = macro
    dialog = form(session, ConditionalForecast("var", *SPAN, conditions="y=600", seed=3))
    dialog.show_advanced(True)
    assert not dialog.row_visible("block_type")
    dialog.editors["bootstrap_kind"].set("block")
    assert dialog.row_visible("block_type")
    dialog.editors["block_length"].set(4)
    dialog.editors["bootstrap_draws"].set(30)
    dialog.editors["block_type"].set("stationary")
    code = dialog.code_text()
    assert "Bootstrap('block', draws=30, block_length=4, block_type='stationary')" in code
    record = _ok(dialog, session, monkeypatch)
    assert record.code == code
    data = session["data"]
    stationary = var.conditional_forecast(data, SPAN, {"y": 600.0}, seed=3,
                                          bootstrap=Bootstrap("block", draws=30, block_length=4, block_type="stationary"))
    moving = var.conditional_forecast(data, SPAN, {"y": 600.0}, seed=3, bootstrap=Bootstrap("block", draws=30, block_length=4))
    pd.testing.assert_frame_equal(session["conditional"].frame, stationary.frame)
    assert not np.allclose(stationary.frame["y_lower"], moving.frame["y_lower"]) or \
        not np.allclose(stationary.frame["c_lower"], moving.frame["c_lower"])
    ns = {"var": var, "data": data, "Bootstrap": Bootstrap}
    exec(code, ns)
    pd.testing.assert_frame_equal(ns["conditional"].frame, stationary.frame)
    reopened = _reopen(session, tmp_path)
    pd.testing.assert_frame_equal(reopened["conditional"].frame, stationary.frame)
    restored = form(reopened, reopened.history[-1].command)
    assert restored.code_text() == code and restored.editors["block_type"].get() == "stationary"


def test_a_bayesian_var_hides_the_bootstrap_and_a_var_update_posterior(session, form):
    dialog = form(session, ConditionalForecast("var", *SPAN, conditions="y=600"))
    dialog.show_advanced(True)
    assert dialog.row_visible("bootstrap_kind") and not dialog.row_visible("update_posterior")
    dialog.editors["bootstrap_kind"].set("wild")
    dialog.editors["fit"].set("bvar")
    assert not dialog.row_visible("bootstrap_kind") and not dialog.row_visible("wild_dist")
    assert dialog.row_visible("update_posterior")
    assert "bootstrap" not in dialog.code_text() and dialog.code_text().startswith("conditional = bvar.")


def test_a_step_saved_before_the_new_fields_replays_unchanged(session, macro):
    _, var, _ = macro
    old = ConditionalForecast("var", *SPAN, conditions="y=600", seed=7, bootstrap_kind="block", block_length=4, bootstrap_draws=20)
    assert old.block_type == "moving"
    assert decode(old.to_call(session).arguments["bootstrap"]) == Bootstrap("block", draws=20, block_length=4)
    expected = var.conditional_forecast(session["data"], SPAN, {"y": 600.0}, seed=7, bootstrap=Bootstrap("block", draws=20, block_length=4))
    pd.testing.assert_frame_equal(session.run(old).frame, expected.frame)


# ----------------------------------------------------------------------------------------------------- forecast

def test_forecast_advanced_settings_follow_the_model_chosen(session, form, monkeypatch, macro):
    _, var, _ = macro
    dialog = form(session, Forecast("eq", *SPAN))
    dialog.show_advanced(True)
    single = ("coefficients", "uncertainty", "errors")
    assert all(dialog.row_visible(n) for n in (*single, "draws", "seed", "coverage"))
    dialog.editors["coefficients"].set(False)
    assert "coefficients=False" in dialog.code_text()
    dialog.editors["fit"].set("var")  # a least-squares VAR: none of them but Coverage
    assert not any(dialog.row_visible(n) for n in (*single, "draws", "seed")) and dialog.row_visible("coverage")
    assert dialog.code_text() == "forecast = var.forecast(data, ('2025Q1', '2025Q4'))"
    dialog.editors["fit"].set("bvar")  # a Bayesian VAR: Draws and Seed
    assert dialog.row_visible("draws") and dialog.row_visible("seed") and not any(dialog.row_visible(n) for n in single)
    dialog.editors["seed"].set(4)
    assert dialog.code_text() == "forecast = bvar.forecast(data, ('2025Q1', '2025Q4'), seed=4)"
    dialog.editors["fit"].set("var")
    assert dialog.code_text() == "forecast = var.forecast(data, ('2025Q1', '2025Q4'))"  # the seed set for bvar not used
    record = _ok(dialog, session, monkeypatch)
    assert record.ok
    pd.testing.assert_frame_equal(session["forecast"].frame, var.forecast(session["data"], SPAN).frame)
    reopen = form(session, Forecast("eq", *SPAN))
    reopen.show_advanced(True)
    reopen.editors["coefficients"].set(False)
    reopen.editors["fit"].set("var")
    reopen.editors["fit"].set("eq")  # back to the equation: its setting shows again, as left
    assert reopen.row_visible("coefficients") and "coefficients=False" in reopen.code_text()


def test_forecast_validation_still_refuses_an_option_the_model_does_not_take(session):
    assert "take no coefficients" in Forecast("var", *SPAN, coefficients=False).validate(session)[0]
    assert Forecast.inactive_fields({"fit": "var"}, session) == {"draws", "seed", "uncertainty", "errors", "coefficients"}
    assert Forecast.inactive_fields({"fit": "bvar"}, session) == {"uncertainty", "errors", "coefficients"}
    assert Forecast.inactive_fields({"fit": "eq"}, session) == set()


# ------------------------------------------------------------------------------------------------------------ VAR

@pytest.mark.parametrize("independent", [False, True])
def test_var_lag_decay_matches_the_prior_and_shows_only_for_it(session, form, independent):
    data = session["data"]
    cmd = FitVAR("c, y, i", bayesian=True, independent=independent, decay=0.5, draws=100, seed=3)
    prior = (NormalWishart(decay=0.5) if independent else Minnesota(decay=0.5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = VAR(["c", "y", "i"], lags=2).fit(data, method=Bayes(prior=prior, draws=100, seed=3))
        got = cmd.to_call().run(session)
        default = FitVAR("c, y, i", bayesian=True, independent=independent, draws=100, seed=3).to_call().run(session)
    assert np.allclose(got.coefs, expected.coefs)
    assert not np.allclose(got.coefs, default.coefs)
    assert f"{type(prior).__name__}(decay=0.5)" in cmd.to_code()
    dialog = form(session, FitVAR("c, y, i"))
    dialog.show_advanced(True)
    assert not dialog.row_visible("decay")  # least squares
    dialog.editors["bayesian"].set(True)
    assert dialog.row_visible("decay")
    dialog.editors["decay"].set(0.5)
    assert "Minnesota(decay=0.5)" in dialog.code_text()
    dialog.editors["hierarchical"].set(True)  # GLP: its own lag decay setting (Estimate the lag decay), not this one
    assert not dialog.row_visible("decay") and dialog.row_visible("hyper_decay")
    assert "decay=0.5" not in dialog.code_text()
    assert dialog.row_label("decay").text() != dialog.row_label("hyper_decay").text()


def test_var_without_the_lag_decay_field_replays_as_before():
    cmd = FitVAR("c, y, i", bayesian=True, draws=100)
    assert cmd.decay == 2.0 and "decay" not in cmd.to_code()


# -------------------------------------------------------------------------------------------- dynamic factor model

@pytest.fixture(scope="module")
def monthly():
    return Dataset.example("sample_monthly").derive(gip="400*dlog(ip)", gemp="400*dlog(emp)")


def test_dynamic_factor_dynamics_and_iterations_match_the_api(monthly, form, monkeypatch, tmp_path):
    s = Session()
    s.objects["data"] = monthly
    dialog = form(s, FitDynamicFactor("gip, gemp"))
    dialog.show_advanced(True)
    dialog.editors["idiosyncratic"].set("white_noise")
    dialog.editors["max_iter"].set(5)
    code = dialog.code_text()
    assert code == "dfm = DynamicFactor(monthly=['gip', 'gemp'], idiosyncratic_ar1=False, max_iter=5).fit(None, data)"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = _ok(dialog, s, monkeypatch)
        expected = DynamicFactor(("gip", "gemp"), idiosyncratic_ar1=False, max_iter=5).fit(None, monthly)
    assert record.code == code
    got = s["dfm"]
    assert got.spec.idiosyncratic_ar1 is False and got.spec.max_iter == 5
    assert np.allclose(got.factors.to_numpy(), expected.factors.to_numpy())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reopened = _reopen(s, tmp_path)
    assert np.allclose(reopened["dfm"].factors.to_numpy(), expected.factors.to_numpy())
    assert form(reopened, reopened.history[-1].command).code_text() == code


def test_dynamic_factor_outlier_measure_and_masks_by_series(monthly, form):
    s = Session()
    s.objects["data"] = monthly
    dialog = form(s, FitDynamicFactor("gip, gemp"))
    dialog.show_advanced(True)
    assert not dialog.row_visible("outlier_method")  # Outliers is 0: no measure to choose
    dialog.editors["outlier_method"].set("mad")
    dialog.editors["outliers"].set(5)
    assert dialog.row_visible("outlier_method")
    dialog.editors["series_mask"].set("gip: 2020-03 to 2020-12, 2021-01; gemp: 2020-04")
    dialog.editors["mask"].set("2008-10 to 2009-03")
    cmd = FitDynamicFactor("gip, gemp", outliers=5, outlier_method="mad", mask="2008-10 to 2009-03",
                           series_mask="gip: 2020-03 to 2020-12, 2021-01; gemp: 2020-04", max_iter=20)
    mask = {"*": {"2008-10": "2009-03"}, "gip": {"2020-03": "2020-12", "2021-01": "2021-01"}, "gemp": ["2020-04"]}
    assert cmd._spec() == DynamicFactor(("gip", "gemp"), mask=mask, outliers=5.0, outlier_method="mad", max_iter=20)
    assert "outlier_method='mad'" in dialog.code_text() and "'gip': {'2020-03': '2020-12'" in dialog.code_text()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = cmd.to_call().run(s)
        expected = DynamicFactor(("gip", "gemp"), mask=mask, outliers=5.0, outlier_method="mad", max_iter=20).fit(None, monthly)
    assert np.allclose(got.factors.to_numpy(), expected.factors.to_numpy())
    dialog.editors["outliers"].set(0)  # outliers off: the measure is not used
    assert "outlier_method" not in dialog.code_text()
    assert cmd.validate(s) == []
    assert "not one of the model's series" in FitDynamicFactor("gip, gemp", series_mask="pmi: 2020-04").validate(s)[0]
    assert "write series: periods" in FitDynamicFactor("gip, gemp", series_mask="2020-04").validate(s)[0]
    assert "Maximum EM iterations" in FitDynamicFactor("gip, gemp", max_iter=0).validate(s)[0]


def test_dynamic_factor_saved_before_the_new_fields_replays_as_before():
    old = FitDynamicFactor("gip, gemp", mask="2020-03 to 2021-06", outliers=10)
    assert old._spec() == DynamicFactor(("gip", "gemp"), mask={"2020-03": "2021-06"}, outliers=10.0)
    assert old._spec().idiosyncratic_ar1 is True and old._spec().max_iter == 500
    assert "em_initialization" not in old.to_code()  # the engine's own default (False, set in DynamicFactor) is kept
    assert FitDynamicFactor("gip, gemp").to_code() == "dfm = DynamicFactor(monthly=['gip', 'gemp']).fit(None, data)"


# ------------------------------------------------------------------------------------- solved model's impulse responses

@pytest.fixture
def nk():
    from pymetrix.commands import LoadTemplate

    s = Session()
    s.run(LoadTemplate("new_keynesian", name="nk"))
    s.run_code("sol = nk.solve()")  # steps, so a saved project makes it again
    return s


def test_correlated_shocks_are_orthogonalised_in_the_models_order(nk, form, monkeypatch, tmp_path):
    sol = nk["sol"]
    dialog = form(nk, ModelImpulseResponses("sol", "ey", size=0.5, periods=8))
    dialog.show_advanced(True)
    dialog.editors["correlations"].set("ey, ei = 0.4")
    dialog.editors["shock_sds"].set("ei=0.25")
    dialog.editors["also"].set("ei")
    code = dialog.code_text()
    assert code == ("irf = sol.irf(periods=8, shock_sd={'ei': 0.25, 'ey': 0.5}, shock_corr={('ey', 'ei'): 0.4}, "
                    "shocks=['ey', 'ei'])")
    record = _ok(dialog, nk, monkeypatch)
    assert record.code == code
    expected = sol.irf(8, shock_sd={"ey": 0.5, "ei": 0.25}, shock_corr={("ey", "ei"): 0.4}, shocks=["ey", "ei"])
    assert np.allclose(nk["irf"].values, expected.values) and nk["irf"].shocks == ["ey", "ei"]
    independent = sol.irf(8, shock_sd={"ey": 0.5}, shocks=["ey"])
    assert not np.allclose(nk["irf"].values[:, :, 0], independent.values[:, :, 0])
    assert "orthogonalised" in nk["irf"].identification
    reopened = load_project(save_project(nk, tmp_path / "irf.pymx"), trust=True)  # typed code: a trusted project
    assert np.allclose(reopened["irf"].values, expected.values)
    assert form(reopened, reopened.history[-1].command).code_text() == code


def test_impulse_response_settings_are_checked(nk):
    good = ModelImpulseResponses("sol", "ey", correlations="ey, ei = 0.4; epi, ei = -0.2")
    assert good.validate(nk) == []
    for bad, words in (({"correlations": "ey, ei = 1.5"}, "outside"), ({"correlations": "ey = 0.4"}, "shock, shock = value"),
                       ({"correlations": "ey, ez = 0.4"}, "not a shock"), ({"shock_sds": "ez=1"}, "no shock 'ez'"),
                       ({"shock_sds": "ei=-1"}, "positive"), ({"also": "ez"}, "no shock 'ez'")):
        problems = ModelImpulseResponses("sol", "ey", **bad).validate(nk)
        assert problems and words in problems[0], (bad, problems)


def test_impulse_responses_saved_before_the_new_fields_replay_as_before(nk):
    old = ModelImpulseResponses("sol", "ey", size=0.5, periods=8)
    assert old.to_code() == "irf = sol.irf(periods=8, shock_sd={'ey': 0.5}, shocks=['ey'])"
    assert np.allclose(old.run(nk).values, nk["sol"].irf(8, shock_sd={"ey": 0.5}, shocks=["ey"]).values)


def test_sizes_and_correlations_from_an_estimated_model(form):
    from pymetrix import Equation as ModelEquation
    from pymetrix import Model

    shocks = ["e1", "e2", "e3"]
    ar = Model([ModelEquation("a ~ r*a[-1] + e1", params=["r"]), ModelEquation("b = e2"), ModelEquation("c = e3")], params={"r": 0.5})
    corr = {("e1", "e2"): 0.3}
    frame = ar.linearize(shocks=shocks).solve().simulate(80, {"e1": 1.0, "e2": 0.5, "e3": 1.0}, seed=2, shock_corr=corr)
    frame.index = pd.period_range("2000Q1", periods=80, freq="Q")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ar.estimate(Dataset.from_frame(frame), ["a", "b", "c"], shocks=shocks, shock_corr=corr,
                          estimate=["corr_e1_e2"], start="stationary")
    s = Session()
    s.objects.update(fit=fit, sol=fit.solution)
    cmd = ModelImpulseResponses("sol", "e1", estimates="fit", also="e2", periods=6)
    assert cmd.validate(s) == []
    expected = fit.solution.irf(6, shock_sd=fit.shock_sd, shock_corr=fit.shock_corr, shocks=["e1", "e2"])
    assert np.allclose(cmd.run(s).values, expected.values)
    dialog = form(s, cmd)
    dialog.show_advanced(True)
    assert not dialog.row_visible("size") and not dialog.row_visible("correlations")  # the estimated model's
    r = fit.shock_corr[("e1", "e2")]
    assert f"shock_corr={{('e1', 'e2'): {r!r}}}" in dialog.code_text()
    ns = {"sol": fit.solution, "fit": fit}
    exec(cmd.to_code(), ns)  # the code without the session: by the estimated model's own names
    assert np.allclose(ns["irf"].values, expected.values)


# ---------------------------------------------------------------- the shared rule: hidden fields at their defaults

def test_active_values_puts_hidden_and_inactive_fields_at_their_defaults():
    specs = form_spec(ConditionalForecast)
    values = {"fit": "var", "start": "2025Q1", "end": "2025Q4", "conditions": "y=1", "bootstrap_kind": "none",
              "block_length": 5, "wild_dist": "mammen", "bootstrap_draws": 40, "block_type": "stationary"}
    out = active_values(specs, values)
    assert (out["block_length"], out["wild_dist"], out["bootstrap_draws"], out["block_type"]) == (0, "rademacher", 500, "moving")
    assert active_values(specs, {**values, "bootstrap_kind": "block"})["block_length"] == 5
    assert active_values(specs, values, {"fit"})["fit"] == "var"  # a field without a default is kept
    # a cascade: Bayesian off hides Independent, which hides Cross-variable tightness
    var = active_values(form_spec(FitVAR), {"variables": "a", "bayesian": False, "independent": True, "cross_tightness": 0.2})
    assert var["independent"] is False and var["cross_tightness"] == 0.5


def test_other_dialogs_with_conditional_fields_leave_hidden_values_out(session, form, monkeypatch):
    from pymetrix.commands.builtin import BootstrapIntervals

    data = session["data"]
    session.objects["ols"] = Equation("c ~ y").fit(data)
    dialog = form(session, BootstrapIntervals("ols", bootstrap_kind="wild", wild_dist="mammen", draws=49))
    dialog.editors["bootstrap_kind"].set("residual")
    assert "mammen" not in dialog.code_text()
    dialog = form(session, FitVAR("c, y, i", bayesian=True, independent=True, cross_tightness=0.2))
    dialog.editors["bayesian"].set(False)
    assert "Bayes" not in dialog.code_text() and dialog.code_text().endswith(".fit(data)")
    record = _ok(dialog, session, monkeypatch)
    assert record.command.independent is False and record.command.cross_tightness == 0.5
