"""Measurement maps, the state-space system as a result, and template models."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, MeasurementMap, StateSpaceSystem, templates
from pymetrix import statespace as ss
from pymetrix.models import ModelError


def _dataset(frame):
    frame = frame.copy()
    frame.index = pd.period_range("1990Q1", periods=len(frame), freq="Q", name="time")
    return Dataset.from_frame(frame)


@pytest.fixture(scope="module")
def nk():
    t = templates.new_keynesian()
    return t, t.solve()


@pytest.fixture(scope="module")
def simulated(nk):
    """Model variables simulated from the NK model, and the data they imply through its measurement equations."""
    t, solution = nk
    truth = _dataset(solution.simulate(200, t.shock_sd, seed=4))
    observed = t.measurement.apply(truth)
    return truth, observed


def test_measurement_equations_linearised_by_hand(nk):
    t, solution = nk
    system = t.system()
    assert isinstance(system, StateSpaceSystem) and system.observables == ("infl", "rate", "growth")
    assert system.states == ("y", "pi", "i", "y[-1]", "pi[-1]", "i[-1]")  # growth uses y[-1]: lagged states added
    Z = pd.DataFrame(system.Z, index=system.observables, columns=system.states)
    assert Z.loc["infl", "pi"] == 4 and Z.loc["rate", "i"] == 4  # infl = pi_ss + 4*pi; rate = r_ss + pi_ss + 4*i
    assert Z.loc["growth", "y"] == 4 and Z.loc["growth", "y[-1]"] == -4 and Z.loc["growth", "pi"] == 0
    assert np.allclose(system.d, [2.0, 3.0, 2.0])  # the steady state in the units of the data
    T = pd.DataFrame(system.T, index=system.states, columns=system.states)
    assert T.loc["y[-1]", "y"] == 1 and np.allclose(T.iloc[:3, :3], solution.P)


def test_the_filter_recovers_the_model_from_data_in_data_units(nk, simulated):
    t, _ = nk
    truth, observed = simulated
    estimated = t.system().filter(observed)
    for v in ("pi", "i"):  # observed through annualised inflation and the policy rate: exact
        assert np.allclose(estimated[v].to_numpy()[5:], truth[v].to_numpy()[5:], atol=1e-6)
    offset = estimated["y"].to_numpy() - truth["y"].to_numpy()
    assert np.std(offset) < 1e-6  # GDP growth pins down changes in the gap, not its level: right up to a constant
    assert np.allclose(estimated["growth_fitted"].to_numpy()[5:], observed["growth"].to_numpy()[5:], atol=1e-6)


def test_likelihood_matches_statsmodels_kalman_filter(nk, simulated, monkeypatch):
    t, _ = nk
    _, observed = simulated
    system = t.system(measurement_sd={"growth": 0.5, "infl": 0.2})
    monkeypatch.setattr(ss, "ENGINE", "native")
    native = system.loglike(observed)
    monkeypatch.setattr(ss, "ENGINE", "statsmodels")
    pytest.importorskip("statsmodels")
    assert native == pytest.approx(system.loglike(observed), rel=1e-9)
    assert np.isfinite(native)


def test_apply_is_exact_and_nonlinear():
    t = templates.rbc()
    levels = _dataset(t.solve().simulate(40, t.shock_sd, seed=1))
    observed = t.measurement.apply(levels)
    assert np.allclose(observed["log_y"], np.log(levels["y"])) and np.allclose(observed["log_c"], np.log(levels["c"]))


def test_an_unobserved_output_gap_from_inflation_and_the_policy_rate():
    t = templates.gap_model()
    solution = t.solve()
    truth = _dataset(solution.simulate(240, t.shock_sd, seed=7))
    rng = np.random.default_rng(0)
    observed = t.measurement.apply(truth).frame.assign(infl=lambda f: f["infl"] + rng.normal(0, 0.1, len(f)))
    gap = t.system().filter(Dataset.from_frame(observed))["y_gap"]
    assert np.corrcoef(gap, truth["y_gap"])[0, 1] > 0.9  # the gap is never observed
    assert t.check().ok


def test_measurement_errors_and_mistakes(nk):
    t, solution = nk
    system = t.system(measurement_sd={"growth": 0.5})
    assert system.H[2, 2] == pytest.approx(0.25) and system.H[0, 0] == 0
    with pytest.raises(ModelError, match="cannot depend on the future"):
        MeasurementMap(["x = pi[+1]"])
    with pytest.raises(ModelError, match="more than one"):
        MeasurementMap(["x = pi", "x = i"])
    with pytest.raises(ModelError, match="not variables of the model"):
        solution.system(MeasurementMap(["x = output"]), shock_sd=t.shock_sd)
    with pytest.raises(ModelError, match="observed = expression"):
        MeasurementMap(["x ~ pi"])
    with pytest.raises(ValueError, match="no infl"):
        system.filter(_dataset(pd.DataFrame({"rate": np.zeros(10)})))


def test_a_known_constant_is_an_observation_the_data_need_not_hold(nk, simulated):
    """constants: a series observed at the same known value in every period, so the data have no column for it (a prior
    written as an observation, as Benes et al.'s steady-state prior). The filter is the one with that column given."""
    t, solution = nk
    _, observed = simulated
    m = MeasurementMap(["infl = pi_ss + 4*pi", "rate = r_ss + pi_ss + 4*i", "calm = y"], params={"pi_ss": 2.0, "r_ss": 1.0},
                       errors={"calm": 0.5}, constants={"calm": 0.0})
    assert m.data_series() == ("infl", "rate") and m.table().to_frame().loc["calm", "data series"] == "(constant 0)"
    data = Dataset.from_frame(observed.frame[["infl", "rate"]])
    with_column = Dataset.from_frame(observed.frame[["infl", "rate"]].assign(calm=0.0))
    plain = MeasurementMap(m.equations, params=m.params, errors=m.errors)
    one, other = solution.system(m, shock_sd=t.shock_sd).filter(data), solution.system(plain, shock_sd=t.shock_sd).filter(with_column)
    np.testing.assert_allclose(one["y"].to_numpy(float), other["y"].to_numpy(float), rtol=0, atol=1e-12)
    with pytest.raises(ModelError, match="not observed"):
        MeasurementMap(["infl = pi"], constants={"other": 1.0})
    with pytest.raises(ModelError, match="known constants"):
        MeasurementMap(["infl = pi"], constants={"infl": 1.0}, sources={"infl": "cpi"})


def test_templates_and_shocks_from_roles():
    for make in (templates.new_keynesian, templates.rbc, templates.gap_model):
        t = make()
        assert t.check().ok, t.check().errors()
        assert np.allclose(t.model.linearize(t.steady_state()).solve().P, t.solve().P)  # shocks default to Role.SHOCK
    passive = templates.new_keynesian(phi_pi=0.8).check()
    assert not passive.ok and "not unique" in passive.errors()[0]


def test_dialogs_views_and_projects(simulated, tmp_path):
    from pymetrix.commands import KalmanFilter, LoadTemplate, Session, StateSpaceForm, load_project, save_project
    from pymetrix.views import view_sections

    _, observed = simulated
    s = Session()
    s.objects["data"] = observed
    s.run(LoadTemplate("new_keynesian", name="nk"))
    s.run(StateSpaceForm("nk", errors="growth=0.5"))
    s.run(StateSpaceForm("nk", measurement="infl = pi_ss + 4*pi\nrate = 3 + 4*i", measurement_params="pi_ss=2", shock_sd="ei=0.3",
                         name="custom"))
    s.run(KalmanFilter("system", name="filtered"))
    script = s.script()
    for line in ("nk = templates.new_keynesian()", "system = nk.system(measurement_sd={'growth': 0.5})",
                 "custom = nk.system(MeasurementMap(['infl = pi_ss + 4*pi', 'rate = 3 + 4*i'], params={'pi_ss': 2.0}), shock_sd={'ei': 0.3})",
                 "filtered = system.filter(data)"):
        assert line in script
    namespace = {"data": observed}
    exec(script, namespace)  # the generated code runs as plain Python and gives the same result
    assert np.allclose(namespace["filtered"]["y"], s["filtered"]["y"])
    reopened = load_project(save_project(s, tmp_path / "nk.pymx"))
    assert np.allclose(reopened["filtered"]["pi"], s["filtered"]["pi"])
    assert [t for t, _ in view_sections(s["system"])] == ["Measurement", "Measurement matrix", "Transition", "Shocks", "Shock sizes"]
    assert [t for t, _ in view_sections(s["nk"])] == ["Equations", "Parameters", "Measurement", "Shocks"]
    assert StateSpaceForm("missing", measurement="").validate(s) == ["write measurement equations (a solution has none of its own)"]


@pytest.mark.parametrize("engine", ["statsmodels", "native"])
def test_exact_tunes_hold_or_are_refused_on_both_engines(simulated, engine, monkeypatch):
    """Exact tunes are observations without error. Where the data and the tunes can all hold, they do, on either engine
    and with any version of statsmodels; where they cannot (growth is measured without error, so after one exact tune
    on output the data pin its path, and a second exact tune contradicts them), the filter and the contributions
    refuse with an error naming the tune, instead of keeping whichever observation rounding favours (statsmodels'
    filter dropped one or the other by the versions of NumPy and statsmodels, and the machine)."""
    from pymetrix.errors import SpecificationError

    _, observed = simulated
    system = templates.new_keynesian().system()
    monkeypatch.setattr(ss, "ENGINE", engine)
    tunes, sd = {"y": {"2010Q1": 0.5, "2010Q2": 0.0, "2010Q3": 0.0}}, {"y": {"2010Q1": 0.2, "2010Q3": 0.3}}
    filtered = system.filter(observed, tunes=tunes, tune_sd=sd)
    assert filtered["y"].loc["2010Q2"] == pytest.approx(0.0, abs=1e-9)
    for name in system.observables:  # the series measured without error still hold
        seen = observed[name].notna()
        np.testing.assert_allclose(filtered[f"{name}_fitted"][seen], observed[name][seen], atol=1e-8)
    parts = system.contributions(observed, tunes=tunes, tune_sd=sd)
    np.testing.assert_allclose(parts.deviations["y"], filtered["y"] - system.levels.get("y", 0.0), atol=1e-8)
    monkeypatch.setattr(ss, "ENGINE", "native" if engine == "statsmodels" else "statsmodels")
    np.testing.assert_allclose(system.filter(observed, tunes=tunes, tune_sd=sd).frame, filtered.frame, atol=1e-8)
    monkeypatch.setattr(ss, "ENGINE", engine)
    for contradicting in ({"y": {"2010Q2": 0.0, "2010Q3": 0.0}}, {"y": {"2010Q1": (0.5, 0.2), "2010Q2": 0.0, "2010Q3": 0.0}}):
        with pytest.raises(SpecificationError, match=r"exact tunes cannot all hold.*2010Q3"):
            system.filter(observed, tunes=contradicting)
        with pytest.raises(SpecificationError, match=r"exact tunes cannot all hold.*2010Q3"):
            system.contributions(observed, tunes=contradicting)


def test_the_kalman_filter_dialog_takes_tunes_and_an_estimated_model(simulated, tmp_path):
    """Tunes (soft by their standard deviations), standard errors and smoothed shocks from the dialog, on a state-space
    form and on an estimated model (at its estimates, on its own data): the same as the calls, recorded as them, and the
    script replays; a project saved before the dialog had these settings opens with the same results."""
    import json
    import zipfile

    from pymetrix.commands import (DataContributions, EstimateModel, KalmanFilter, LoadTemplate, Session, StateSpaceForm,
                                   load_project, save_project)

    _, observed = simulated
    s = Session()
    s.objects["data"] = observed
    s.run(LoadTemplate("new_keynesian", name="nk"))
    s.run(StateSpaceForm("nk"))
    # growth is measured without error, so once y[2010Q2] is exact the data pin y down: the other tunes are soft
    s.run(KalmanFilter("system", tunes="y[2010Q1]=0.5, y[2010Q2:2010Q3]=0", tune_sd="y[2010Q1]=0.2, y[2010Q3]=0.3", se=True,
                       shocks=True, name="tuned"))
    tunes, sd = {"y": {"2010Q1": 0.5, "2010Q2": 0.0, "2010Q3": 0.0}}, {"y": {"2010Q1": 0.2, "2010Q3": 0.3}}
    nk = s["nk"]
    direct = nk.system().filter(observed, tunes=tunes, tune_sd=sd, shocks=True, se=True)
    pd.testing.assert_frame_equal(s["tuned"].frame, direct.frame)
    assert s["tuned"].frame.loc["2010Q2", "y"] == pytest.approx(0.0, abs=1e-9)  # exact: no standard deviation
    assert {"y_se", "ey"} <= set(s["tuned"].frame.columns)
    s.objects["fit"] = fit = nk.estimate(observed, estimate=["rho"])
    s.run(KalmanFilter("fit", data="", se=True, name="at_fit"))
    pd.testing.assert_frame_equal(s["at_fit"].frame, fit.filter(se=True).frame)
    s.run(KalmanFilter("fit", data="data", tunes="y[2010Q1]=0.5", tune_sd="y=0.2", name="fit_tuned"))
    pd.testing.assert_frame_equal(s["fit_tuned"].frame, fit.filter(observed, tunes={"y": {"2010Q1": 0.5}}, tune_sd={"y": 0.2}).frame)
    script = s.script()
    for line in (f"tuned = system.filter(data, tunes={tunes!r}, tune_sd={sd!r}, shocks=True, se=True)",
                 "at_fit = fit.filter(se=True)",
                 "fit_tuned = fit.filter(data, tunes={'y': {'2010Q1': 0.5}}, tune_sd={'y': 0.2})"):
        assert line in script, line
    namespace = {"data": observed, "fit": fit}
    exec(script, namespace)  # noqa: S102 - the generated code runs as plain Python and gives the same result
    pd.testing.assert_frame_equal(namespace["tuned"].frame, s["tuned"].frame)
    assert KalmanFilter("fit", data="", start="2001Q1").validate(s) == []  # an estimated model takes a sample too
    s.run(KalmanFilter("fit", data="", start="2001Q1", end="2009Q4", name="fit_part"))
    part = fit.filter(span=("2001Q1", "2009Q4"))
    pd.testing.assert_frame_equal(s["fit_part"].frame, part.frame)
    assert str(part.frame.index[0]) == "2001Q1" and str(part.frame.index[-1]) == "2009Q4"
    assert "fit_part = fit.filter(span=('2001Q1', '2009Q4'))" in s.script()
    assert KalmanFilter("system", data="").validate(s) == ["choose the data to filter (only an estimated model has data of its own)"]
    assert KalmanFilter("system", tunes="y[2010Q1]=x").validate(s) == ["tunes: 'x' in 'y[2010Q1]=x' is not a number"]
    assert KalmanFilter("system", tunes="y[2010Q1]=1", tune_sd="y=-1").validate(s) == [
        "tune standard deviations: 'y=-1' is negative; a standard deviation is zero or positive"]
    assert KalmanFilter("system", tunes="y[2010Q1]=1", tune_sd="y[2010Q2]=1").validate(s) == [
        "tune standard deviations for y[2010Q2], which have no tune"]

    old = Session()  # a project saved before the dialogs had tunes: its steps have none of the new settings
    old.objects["data"] = observed
    old.run(LoadTemplate("new_keynesian", name="nk"))
    old.run(StateSpaceForm("nk"))
    old.run(KalmanFilter("system", name="filtered"))
    old.run(EstimateModel("nk", data="data", estimate="rho", name="fit"))
    old.run(DataContributions("fit", horizon=2))
    path = save_project(old, tmp_path / "old.pymx")
    with zipfile.ZipFile(path) as z:
        files = {n: z.read(n) for n in z.namelist()}
    steps = json.loads(files["commands.json"])
    for step in steps:
        for field in ("tunes", "tune_sd", "se", "shocks"):
            step.get("fields", {}).pop(field, None)
    files["commands.json"] = json.dumps(steps).encode()
    with zipfile.ZipFile(path, "w") as z:
        for n, content in files.items():
            z.writestr(n, content)
    reopened = load_project(path)
    pd.testing.assert_frame_equal(reopened["filtered"].frame, old["filtered"].frame)
    pd.testing.assert_frame_equal(reopened["contributions"].contributions["y"], old["contributions"].contributions["y"])
    assert [r.code for r in reopened.history] == [r.code for r in old.history]
