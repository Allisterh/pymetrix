"""The Bootstrap group for a panel VAR's responses and historical decomposition (the Impulse responses and Historical
decomposition dialogs: pairs only, whole entities resampled) and the Conditional forecast dialog's Bootstrap group
(one conditioned path under each re-estimated VAR).

For each: the call the dialog builds equals the library called directly, its code replays to the same numbers, a step
saved before the group existed replays to exactly the call it made, and validation refuses what the library refuses,
with the library's reason."""

import json

import numpy as np
import pytest
from test_historical_decomposition_panel_proxy import _panel

from pymetrix import VAR, Bayes, Bootstrap, Cholesky, Dataset, Minnesota
from pymetrix.commands import ConditionalForecast, HistoricalDecomposition, ImpulseResponse, Session
from pymetrix.commands.registry import from_json, to_json

SPAN = ("2025Q1", "2025Q4")


@pytest.fixture(scope="module")
def panel():
    return _panel()


@pytest.fixture(scope="module")
def macro():
    return Dataset.example("sample_macro")


def _panel_session(panel, **fit):
    session = Session()
    session.objects["panel"] = panel
    session.objects["pvar"] = VAR(["a", "b"], lags=1, by="firm").fit(panel, **fit)
    return session


def _replayed(session, namespace, name):
    ns = dict(namespace)
    exec(session.history[-1].code, ns)  # noqa: S102
    return ns[name]


def _old_step(cmd, *fields):
    """The step as a project saved before the Bootstrap group existed has it: without the group's fields."""
    saved = json.loads(json.dumps(to_json(cmd)))
    for field in fields:
        saved["fields"].pop(field, None)
    return from_json(saved)


# -- panel VARs ---------------------------------------------------------------------------------------------------------


def test_panel_var_responses_with_the_pairs_bootstrap(panel):
    session = _panel_session(panel)
    step = ImpulseResponse("pvar", periods=6, draws=30, seed=3, bootstrap_kind="pairs", band_type="hall")
    assert step.validate(session) == []
    session.run(step)
    code = session.history[-1].code
    assert code == "irf = pvar.irf(periods=6, draws=30, seed=3, bootstrap=Bootstrap('pairs', interval='hall'))"
    direct = session["pvar"].irf(6, draws=30, seed=3, bootstrap=Bootstrap("pairs", interval="hall"))
    got = session["irf"]
    assert np.array_equal(got.lower, direct.lower) and np.array_equal(got.upper, direct.upper)
    assert "pairs bootstrap of the entities" in got.bootstrap.procedure
    replayed = _replayed(session, {"pvar": session["pvar"], "Bootstrap": Bootstrap}, "irf")
    assert np.array_equal(replayed.lower, got.lower)
    # the default: the coefficient draws, as before; an ordering identifies as for a VAR
    session.run(ImpulseResponse("pvar", periods=6, draws=30, ordering="b, a", name="plain"))
    assert session.history[-1].code == "plain = pvar.identify(Cholesky(['b', 'a'])).irf(periods=6, draws=30)"
    plain = session["pvar"].identify(Cholesky(["b", "a"])).irf(6, draws=30)
    assert np.array_equal(session["plain"].lower, plain.lower) and session["plain"].bootstrap is None


def test_panel_var_historical_decomposition_with_the_pairs_bootstrap(panel):
    session = _panel_session(panel)
    step = HistoricalDecomposition("pvar", draws=20, entity="f2", bootstrap_kind="pairs")
    assert step.validate(session) == []
    session.run(step)
    assert session.history[-1].code == "hd = pvar.historical_decomposition(draws=20, entity='f2', bootstrap=Bootstrap('pairs'))"
    direct = session["pvar"].historical_decomposition(draws=20, entity="f2", bootstrap="pairs")
    got = session["hd"]
    assert got.entity == "f2"
    for v in ("a", "b"):
        assert got.selected.lower[v].equals(direct.selected.lower[v]) and got.selected.upper[v].equals(direct.selected.upper[v])
    replayed = _replayed(session, {"pvar": session["pvar"], "Bootstrap": Bootstrap}, "hd")
    assert replayed.selected.upper["a"].equals(got.selected.upper["a"])


def test_a_panel_var_step_saved_before_replays_unchanged(panel):
    session = _panel_session(panel)
    group = ("bootstrap_kind", "block_length", "wild_dist", "bias_correct", "bootstrap_design", "band_type")
    hd = _old_step(HistoricalDecomposition("pvar", draws=20, entity="f1"), *group)
    assert hd.validate(session) == []
    assert session.run(hd) is not None
    assert session.history[-1].code == "hd = pvar.historical_decomposition(draws=20, entity='f1')"
    assert session.history[-1].call.arguments["bootstrap"] is None  # the default, as recorded before


def test_panel_var_validation_says_what_the_library_says(panel):
    from pymetrix.errors import SpecificationError

    session = _panel_session(panel)
    fit = session["pvar"]
    for kind in ("residual", "wild", "block", "parametric"):
        problems = ImpulseResponse("pvar", bootstrap_kind=kind).validate(session)
        with pytest.raises(SpecificationError) as refused:
            fit.irf(6, draws=5, bootstrap=kind)
        assert problems == [str(refused.value)]
    for settings in ({"bias_correct": True}, {"bootstrap_design": "fixed"}, {"block_length": 4}):
        problems = HistoricalDecomposition("pvar", draws=20, bootstrap_kind="pairs", **settings).validate(session)
        assert problems == ["a panel VAR's pairs bootstrap resamples entities: it takes no bias correction, blocks or design"]
    problems = ImpulseResponse("pvar", band_type="hall").validate(session)  # the coefficient draws take no band type
    assert len(problems) == 1 and "choose pairs" in problems[0]
    assert HistoricalDecomposition("pvar", bootstrap_kind="pairs").validate(session) == [
        "bootstrap bands need draws: give Draws above 0"]
    over = _panel_session(panel, instrument_lags=2)
    problems = ImpulseResponse("pvar", bootstrap_kind="pairs").validate(over)
    with pytest.raises(SpecificationError) as refused:
        over["pvar"].irf(6, draws=5, bootstrap="pairs")
    assert problems == [str(refused.value)]


# -- conditional forecasts ----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def var(macro):
    return VAR(["c", "y", "i"], lags=2).fit(macro)


def _var_session(macro, var):
    session = Session()
    session.objects.update({"data": macro, "var": var})
    return session


def test_the_conditional_forecast_dialog_bootstraps_the_var(macro, var):
    session = _var_session(macro, var)
    step = ConditionalForecast("var", "2025Q1", "2025Q4", conditions="y[2025Q1:2025Q2]=600, i=64", seed=2, bootstrap_kind="wild",
                               bootstrap_draws=60, wild_dist="mammen")
    assert step.validate(session) == []
    session.run(step)
    code = session.history[-1].code
    assert code == ("conditional = var.conditional_forecast(data, ('2025Q1', '2025Q4'), {'y': {'2025Q1': 600.0, '2025Q2': 600.0}, "
                    "'i': 64.0}, seed=2, bootstrap=Bootstrap('wild', draws=60, wild_dist='mammen'))")
    assert step.to_code() == code
    conditions = {"y": {"2025Q1": 600.0, "2025Q2": 600.0}, "i": 64.0}
    direct = var.conditional_forecast(macro, SPAN, conditions, seed=2, bootstrap=Bootstrap("wild", draws=60, wild_dist="mammen"))
    got = session["conditional"]
    assert got.frame.equals(direct.frame) and got.meta.extra["bootstrap"]["succeeded"] == 60
    replayed = _replayed(session, {"data": macro, "var": var, "Bootstrap": Bootstrap}, "conditional")
    assert replayed.frame.equals(got.frame)
    # the default draws (500) are the library's: not written
    assert ConditionalForecast("var", "2025Q1", "2025Q4", conditions="y=600", bootstrap_kind="block", block_length=6).to_code().endswith(
        "{'y': 600.0}, bootstrap=Bootstrap('block', block_length=6))")


def test_a_conditional_forecast_step_saved_before_replays_unchanged(macro, var):
    session = _var_session(macro, var)
    group = ("bootstrap_kind", "bootstrap_draws", "block_length", "wild_dist", "bias_correct", "bootstrap_design")
    step = _old_step(ConditionalForecast("var", "2025Q1", "2025Q4", conditions="y[2025Q1:2025Q2]=600, i=64", coverage=0.9), *group)
    assert step.bootstrap_kind == "none" and step.validate(session) == []
    session.run(step)
    assert session.history[-1].code == ("conditional = var.conditional_forecast(data, ('2025Q1', '2025Q4'), "
                                        "{'y': {'2025Q1': 600.0, '2025Q2': 600.0}, 'i': 64.0}, coverage=0.9)")
    assert session.history[-1].call.arguments["bootstrap"] is None  # the default, as recorded before
    direct = var.conditional_forecast(macro, SPAN, {"y": {"2025Q1": 600.0, "2025Q2": 600.0}, "i": 64.0}, coverage=0.9)
    assert session["conditional"].frame.equals(direct.frame)


def test_conditional_forecast_bootstrap_validation(macro, var):
    session = _var_session(macro, var)
    base = ("var", "2025Q1", "2025Q4")
    inactive = ConditionalForecast(*base, conditions="y=600", bias_correct=True)  # the group's settings apply only with a kind: ignored
    assert inactive.validate(session) == [] and inactive.to_call(session).arguments["bootstrap"] is None
    assert ConditionalForecast(*base, conditions="y=600", bootstrap_kind="pairs", bias_correct=True).validate(session) == [
        "bias correction needs the recursive design (and not pairs)"]
    assert ConditionalForecast(*base, conditions="y=600", bootstrap_kind="residual", bias_correct=True, bootstrap_design="fixed").validate(session) == [
        "bias correction needs the recursive design (and not pairs)"]
    assert ConditionalForecast(*base, conditions="y=600", bootstrap_kind="residual", bias_correct=True).validate(session) == []
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session.objects["bvar"] = VAR(["c", "y"], lags=1).fit(macro, method=Bayes(prior=Minnesota(), draws=50))
    problems = ConditionalForecast("bvar", "2025Q1", "2025Q4", conditions="y=600", bootstrap_kind="residual").validate(session)
    assert len(problems) == 1 and problems[0].startswith("FittedBVAR conditional forecasts take no bootstrap")
