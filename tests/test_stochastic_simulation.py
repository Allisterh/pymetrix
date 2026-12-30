"""Stochastic simulation of models, checked against exact distributions and other implementations.

- A fitted AR(1): the h-step forecast's mean and standard deviation, and its quantiles, against the exact normal.
- Two fitted equations with correlated errors (a VAR(1)): the h-step covariance against statsmodels' VAR forecast MSE.
- A nonlinear equation (a random walk in logs): the draws' quantiles against the exact lognormal ones.
- Bootstrapped errors: every one-step deviation is one of the residuals; their quantiles match the residuals'.
- Coefficient draws: the one-step variance against s^2 + x'Vx; a SUR system's draws against its covariance, the
  cross-equation blocks included.
- A first-order solution: the h-step variance against the decision rules' sum, and the long-run standard deviations
  against the theoretical moments (the Lyapunov equation).
- An estimated model's forecast: each draw's observed series are the measurement equations applied to its paths.

Tolerances are four Monte Carlo standard errors."""

import pickle

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Equation, Model, Scenario
from _macro import missing  # noqa: E402 - stand-ins for the pymetrix-macro plugin's names (tests/_macro.py)
try:  # the DSGE layer, the pymetrix-macro plugin's (without it, the tests that use it skip: tests/_macro.py)
    from pymetrix import templates
except (ImportError, LookupError):  # the plugin is not installed
    templates = missing("templates")
from pymetrix.commands import Session
from pymetrix.commands.builtin import ForecastModel, SolveModel
from pymetrix.errors import SpecificationError
from pymetrix.models.solvers import FirstOrder, PerfectForesight

D = 20_000


def _data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.zeros(n), np.zeros(n)
    for t in range(1, n):
        e = rng.multivariate_normal([0, 0], [[0.25, 0.1], [0.1, 0.36]])
        y[t] = 1 + 0.6 * y[t - 1] + 0.1 * x[t - 1] + e[0]
        x[t] = 0.5 + 0.2 * y[t - 1] + 0.5 * x[t - 1] + e[1]
    idx = pd.period_range("1990Q1", periods=n, freq="Q", name="time")
    return Dataset.from_frame(pd.DataFrame({"y": y, "x": x, "level": 100 * np.exp(np.cumsum(rng.normal(0.005, 0.01, n)))}, index=idx))


SPAN = ("2020Q1", "2022Q4")  # the twelve quarters after the data


def test_ar1_matches_the_exact_forecast_distribution():
    data = _data()
    fit = Equation("y ~ y[-1]").fit(data)
    sol = Model([fit]).solve(data, SPAN, draws=D, seed=1)
    c, b = fit.params.values
    s, last = fit.stats["se_regression"], data.frame["y"].iloc[-1]
    h = np.arange(1, 13)
    mean = np.array([c * sum(b ** i for i in range(k)) + b ** k * last for k in h])
    sd = s * np.sqrt([sum(b ** (2 * i) for i in range(k)) for k in h])
    assert np.allclose(sol.mean()["y"].to_numpy(), mean, atol=4 * sd / np.sqrt(D))
    assert np.allclose(sol.sd()["y"].to_numpy(), sd, rtol=4 / np.sqrt(2 * D))
    q = sol.quantiles([0.05, 0.95])
    tail = 4 * np.sqrt(0.05 * 0.95) / (0.1031 / sd * np.sqrt(D))  # four standard errors of a 5% or 95% quantile
    assert np.allclose(q["y_q5"].to_numpy(), mean - 1.6449 * sd, atol=tail) and np.allclose(q["y_q95"].to_numpy(), mean + 1.6449 * sd, atol=tail)
    assert np.allclose(sol.solved()["y"].to_numpy(), mean)  # the deterministic path: a linear model's mean
    assert sol.provenance.method["stochastic"]["draws"] == D and sol.simulation.info["failed"] == 0


def test_correlated_equations_match_statsmodels_var_mse():
    from statsmodels.tsa.api import VAR

    data = _data()
    fy, fx = Equation("y ~ y[-1] + x[-1]").fit(data), Equation("x ~ y[-1] + x[-1]").fit(data)
    sol = Model([fy, fx]).solve(data, SPAN, draws=D, seed=2)
    var = VAR(data.frame[["y", "x"]].to_numpy()).fit(1)
    mse = var.mse(12)  # sigma_u with n - k, as each equation's standard error here
    draws = sol.simulation.values  # draws x periods x (y, x)
    for h in (0, 3, 11):
        cov = np.cov(draws[:, h, :].T)
        assert np.allclose(cov, mse[h], rtol=0.05, atol=0.01), h
    assert np.allclose(sol.solved().frame[["y", "x"]].to_numpy(), var.forecast(data.frame[["y", "x"]].to_numpy()[-1:], 12), atol=1e-8)


def test_a_nonlinear_equation_matches_the_lognormal():
    data = _data()
    fit = Equation("dlog(level) ~ 1").fit(data)
    sol = Model([fit]).solve(data, SPAN, draws=D, seed=3)
    mu, s, last = fit.params.values[0], fit.stats["se_regression"], data.frame["level"].iloc[-1]
    h = np.arange(1, 13)
    for q, z in ((0.05, -1.6449), (0.5, 0.0), (0.95, 1.6449)):
        exact = last * np.exp(h * mu + z * s * np.sqrt(h))
        assert np.allclose(sol.quantiles([q])[f"level_{Solution_label(q)}"].to_numpy(), exact, rtol=0.003), q


def Solution_label(q):  # noqa: N802 - the column suffix quantiles uses
    from pymetrix.models.solution import Solution

    return Solution._label(q)


def test_bootstrap_draws_only_the_residuals():
    data = _data()
    fit = Equation("y ~ y[-1]").fit(data)
    sol = Model([fit]).solve(data, SPAN, draws=5000, seed=4, errors="bootstrap")
    first = sol.simulation.values[:, 0, 0] - sol.solved()["y"].to_numpy()[0]
    resid = fit.resid.dropna().to_numpy()
    assert np.allclose(np.min(np.abs(first[:, None] - resid[None, :]), axis=1), 0, atol=1e-9)  # each draw a residual
    assert np.allclose(np.quantile(first, [0.1, 0.5, 0.9]), np.quantile(resid, [0.1, 0.5, 0.9]), atol=0.06)
    assert sol.simulation.info["errors"] == "bootstrap" and sol.simulation.info["periods resampled"] == len(resid)


def test_coefficient_draws_add_parameter_uncertainty():
    data = _data()
    fit = Equation("y ~ y[-1]").fit(data)
    sol = Model([fit]).solve(data, SPAN, draws=D, seed=5, coefficients=True)
    x = np.array([1.0, data.frame["y"].iloc[-1]])
    exact = fit.stats["se_regression"] ** 2 + x @ np.asarray(fit.params.cov) @ x
    assert np.isclose(np.var(sol.simulation.values[:, 0, 0], ddof=1), exact, rtol=4 * np.sqrt(2 / D))
    assert "coefficients" in sol.simulation.info


def test_coefficient_draws_of_a_system_are_joint():
    """A SUR system's coefficients are drawn together: their sample covariance is the system's, cross-equation blocks
    included; equations fitted one at a time are still drawn separately, from the same random stream as before."""
    from pymetrix import SUR, System
    from pymetrix.models.stochastic import _coefficient_draws

    data = _data()
    fit = System({"y": Equation("y ~ y[-1] + x[-1]"), "x": Equation("x ~ y[-1] + x[-1]")}).fit(data, method=SUR())
    model = fit.model()
    drawn, joint = _coefficient_draws(model, D, np.random.default_rng(1))
    assert joint
    labels = {f"{name}.{c}": f"{eq.equation.label}.{c}" for name, eq in zip(fit.names, fit.equations) for c in eq.params.names}
    sample = np.cov(np.stack([drawn[labels[n]] for n in fit.params.names]))
    V = np.asarray(fit.params.cov)
    sd = np.sqrt(np.diag(V))
    assert np.abs(V[:3, 3:] / np.outer(sd[:3], sd[3:])).max() > 0.3  # the cross-equation blocks are far from zero
    assert np.allclose(sample / np.outer(sd, sd), V / np.outer(sd, sd), atol=4 / np.sqrt(D))  # correlations, all blocks
    assert np.allclose(np.diag(sample), np.diag(V), rtol=4 * np.sqrt(2 / D))
    sol = model.solve(data, SPAN, draws=200, seed=5, coefficients=True)
    assert "jointly" in sol.simulation.info["coefficients"]

    single = Model([Equation("y ~ y[-1] + x[-1]").fit(data), Equation("x ~ y[-1] + x[-1]").fit(data)])
    drawn, joint = _coefficient_draws(single, 50, np.random.default_rng(2))
    rng = np.random.default_rng(2)  # equation by equation, in order: the stream of earlier releases
    for f in single.equations:
        expected = rng.multivariate_normal(f.params.values, np.asarray(f.params.cov), size=50, method="eigh")
        for j, c in enumerate(f.params.names):
            np.testing.assert_array_equal(drawn[f"{f.equation.label}.{c}"], expected[:, j])
    assert not joint


def test_coefficient_draws_keep_a_shrinkage_fits_coefficients():
    """An equation with no coefficient covariance (a shrinkage fit) keeps its estimated coefficients in every draw,
    rather than stopping the simulation; the others are drawn as without it, and the simulation's info says which."""
    pytest.importorskip("sklearn")
    from pymetrix import Lasso, Ridge
    from pymetrix.models.stochastic import _coefficient_draws

    macro = Dataset.example("sample_macro")
    sample, span = (None, "2020Q4"), ("2021Q1", "2021Q4")
    ols = Equation("dlog(y) ~ dlog(y)[-1]").fit(macro, span=sample)
    lasso = Equation("dlog(c) ~ dlog(c)[-1] + dlog(y)").fit(macro, span=sample, method=Lasso())
    ridge = Equation("dlog(i) ~ dlog(i)[-1]").fit(macro, span=sample, method=Ridge(alpha=1.0))
    assert lasso.params.cov is None and ridge.params.cov is None
    mixed = Model([ols, lasso, ridge])
    drawn, _ = _coefficient_draws(mixed, 50, np.random.default_rng(3))
    alone, _ = _coefficient_draws(Model([ols]), 50, np.random.default_rng(3))
    assert set(drawn) == set(alone) and all(np.array_equal(drawn[k], alone[k]) for k in alone)  # the same stream

    sim = mixed.solve(macro, span, draws=200, seed=5, coefficients=True).simulation
    assert sim.info["coefficients not drawn"] == ["c", "i"]
    assert sim.info["coefficients"].startswith("drawn from their estimated covariance, each equation separately; not drawn for 'c', 'i'")
    assert "their parameter uncertainty is left out" in sim.info["coefficients"]
    assert np.isfinite(sim.values).all()
    from pymetrix.views import sections

    quantiles = dict(sections(mixed.solve(macro, span, draws=50, seed=5, coefficients=True)))["Quantiles"]
    assert any(n.startswith("Coefficients drawn") and "not drawn for 'c', 'i'" in n for n in quantiles.notes)  # the view says so

    # only shrinkage fits: nothing to draw, so the draws are exactly those of the errors alone
    only = Model([lasso])
    with_draws = only.solve(macro, span, draws=200, seed=5, coefficients=True).simulation
    errors_only = only.solve(macro, span, draws=200, seed=5).simulation
    np.testing.assert_array_equal(with_draws.values, errors_only.values)
    assert with_draws.info["coefficients"].startswith("not drawn for 'c'") and "its parameter uncertainty" in with_draws.info["coefficients"]
    assert "coefficients not drawn" not in Model([ols]).solve(macro, span, draws=20, seed=5, coefficients=True).simulation.info


def test_first_order_matches_the_decision_rules_and_moments():
    nk = templates.new_keynesian()
    sol = nk.solve()
    out = sol.solve(None, ("2025Q1", "2049Q4"), draws=D, shock_sd=nk.shock_sd, seed=6)
    S = np.diag([nk.shock_sd[s] ** 2 for s in sol.shocks])
    k = len(sol.model.observed)
    V = np.zeros_like(sol.P)
    for h in range(8):  # the h-step variance: sum of P^i Q S Q' P^i'
        V = sol.P @ V @ sol.P.T + sol.Q @ S @ sol.Q.T
        sims = out.simulation.values[:, h, :]
        assert np.allclose(np.var(sims, axis=0, ddof=1), np.diag(V)[:k], rtol=4 * np.sqrt(2 / D)), h
    longrun = out.sd().frame.iloc[-1]
    assert np.allclose(longrun[list(sol.model.observed)].to_numpy(), sol.moments(nk.shock_sd).std.to_numpy(), rtol=0.02)
    model = Model([Equation("y = 0.9*y[-1] + e")])  # Model.solve with the first-order solver draws the same way
    model_sol = model.solve(Dataset.from_frame(pd.DataFrame({"y": [0.0], "e": [0.0]}, index=pd.period_range("2024Q4", periods=1, freq="Q", name="time"))),
                            ("2025Q1", "2026Q4"), solver=FirstOrder(), draws=D, shock_sd={"e": 1.0}, seed=7)
    assert np.allclose(model_sol.sd()["y"].to_numpy(), np.sqrt(np.cumsum(0.81 ** np.arange(8))), rtol=4 * np.sqrt(2 / D))


@pytest.fixture(scope="module")
def nk_demo():
    """The New Keynesian estimation demo, built once (some 20 s): fitted on US data to 2019Q4, so forecasts start in 2020Q1."""
    return pytest.importorskip("pymetrix").demo("nk_estimation")


def test_estimated_model_forecasts_draw_the_estimated_shocks(nk_demo):
    session = nk_demo
    fit = next(v for v in session.objects.values() if type(v).__name__ == "FittedModel")
    out = fit.forecast(("2020Q1", "2021Q4"), draws=400, seed=8)
    sims = out.simulation
    observed = [m.observable for m in fit.measurement.measurements]
    assert set(observed) <= set(sims.names)
    i = 17  # one draw, its model paths put in the solution, through the measurement equations
    frame = out.frame.copy()
    for v in fit.solution.model.observed:
        frame.loc[sims.periods, v] = sims.values[i, :, sims.names.index(v)]
    applied = fit.measurement.apply(Dataset.from_frame(frame)).frame.loc[sims.periods]
    for v in observed:
        assert np.allclose(sims.values[i, :, sims.names.index(v)], applied[v].to_numpy())
    assert out.simulation.info["shock_sd"] == {k: v for k, v in fit.shock_sd.items() if v > 0}
    assert len(out.fan(observed[:2]).panels) == 2


def test_fixed_variables_and_targets_hold_in_every_draw():
    data = _data()
    fy, fx = Equation("y ~ y[-1] + x[-1]").fit(data), Equation("x ~ y[-1] + x[-1]").fit(data)
    sol = Model([fy, fx]).solve(data, SPAN, Scenario(fix={"x": 2.0}), draws=500, seed=9)
    assert np.allclose(sol.simulation.values[:, :, sol.simulation.names.index("x")], 2.0)
    level = Equation("level ~ level[-1] + g").fit(Dataset.from_frame(data.frame.assign(g=np.random.default_rng(1).normal(size=len(data.frame)))))
    model = Model([level])
    g = data.frame.assign(g=0.0)
    sol = model.solve(Dataset.from_frame(g), SPAN, Scenario(hold={"level": 150.0}, free=["g"]), draws=300, seed=10)
    assert np.allclose(sol.simulation.values[:, :, sol.simulation.names.index("level")], 150.0)
    assert np.std(sol.simulation.values[:, :, sol.simulation.names.index("g")]) > 0  # the free variable absorbs the errors


def test_draws_that_cannot_be_solved_are_dropped_and_counted():
    data = _data()
    fit = Equation("y ~ y[-1]").fit(data)
    model = Model([fit, Equation("z = log(y)")])
    sol = model.solve(data.with_series(z=np.log(np.abs(data.frame["y"]) + 1)), SPAN, draws=2000, seed=11, shock_sd={"y": 3.0})
    failed = sol.simulation.info["failed"]
    assert 0 < failed < 2000 and np.isnan(sol.simulation.values).any(axis=(1, 2)).sum() == failed
    assert np.isfinite(sol.quantiles([0.5])["z_q50"].to_numpy()).all()


def test_same_seed_same_draws_and_refusals():
    data = _data()
    model = Model([Equation("y ~ y[-1]").fit(data)])
    a, b = (model.solve(data, SPAN, draws=50, seed=12) for _ in range(2))
    assert np.array_equal(a.simulation.values, b.simulation.values)
    assert pickle.loads(pickle.dumps(a)).simulation.values.shape == (50, 12, 1)
    for kwargs, message in (({"draws": 1}, "at least 2"), ({"draws": 10, "errors": "t"}, "normal' or 'bootstrap"),
                            ({"draws": 10, "shock_sd": {"nope": 1.0}}, "not stochastic equations")):
        with pytest.raises(SpecificationError, match=message):
            model.solve(data, SPAN, **kwargs)
    with pytest.raises(SpecificationError, match="needs the shocks' standard deviations"):
        templates.new_keynesian().solve().solve(None, ("2025Q1", "2025Q4"), draws=10)
    with pytest.raises(SpecificationError, match="has no draws"):
        model.solve(data, SPAN).quantiles()
    with pytest.raises(SpecificationError, match="first-order solution"):
        Model([Equation("y = 0.5*y[+1] + e")]).solve(Dataset.from_frame(data.frame.assign(e=0.0)), SPAN, solver=PerfectForesight(), draws=10)


def test_dialogs_record_the_simulation(nk_demo):
    data = _data()
    session = Session()
    session.objects["data"] = data
    session.objects["eq"] = Equation("y ~ y[-1]").fit(data)
    sol = session.run(SolveModel("eq", "2020Q1", "2022Q4", draws=200, seed=3, errors="bootstrap"))
    assert sol.simulation.values.shape == (200, 12, 1)
    assert "draws=200, seed=3, errors='bootstrap'" in session.script()
    demo = nk_demo
    name = next(k for k, v in demo.objects.items() if type(v).__name__ == "FittedModel")
    out = demo.run(ForecastModel(name, "2020Q1", "2020Q4", draws=100, seed=1))
    assert out.simulation.values.shape[0] == 100 and "draws=100, seed=1" in demo.script()


@pytest.fixture(scope="module")
def ar1_posterior():
    """An AR(1) model, every variable observed, estimated with priors and sampled by Metropolis-Hastings."""
    from pymetrix import MeasurementMap, priors
    from pymetrix.metadata import Role

    rng = np.random.default_rng(0)
    y = np.zeros(80)
    for t in range(1, 80):
        y[t] = 0.7 * y[t - 1] + rng.normal(0, 1)
    data = Dataset.from_frame(pd.DataFrame({"y": y}, index=pd.period_range("2005Q1", periods=80, freq="Q", name="time")))
    model = Model([Equation("y ~ rho*y[-1] + e", params=["rho"])], params={"rho": 0.5}, roles={"e": Role.SHOCK})
    fit = model.estimate(data, MeasurementMap.direct(["y"]), shocks=["e"], shock_sd={"e": 1.0}, estimate=["rho", "sd_e"],
                         priors={"rho": priors.Normal(0.5, 0.3), "sd_e": priors.InvGamma1(1.0, 1.0)})
    return fit.mcmc(draws=1500, chains=2, seed=1), y[-1]


def test_posterior_forecasts_solve_the_model_at_each_draw(ar1_posterior):
    post, last = ar1_posterior
    n = 600  # the tolerances below are in standard errors of n draws
    rho = np.array([v["rho"] for v in post._subsample(n)])
    sd = np.array([v["sd_e"] for v in post._subsample(n)])
    alone = post.forecast(("2025Q1", "2026Q4"), draws=n, shocks=False)  # each draw: rho^h y_T, exactly
    assert np.allclose(alone.simulation.values[:, :, 0], rho[:, None] ** np.arange(1, 9)[None, :] * last, atol=1e-12)
    assert np.allclose(alone.solved()["y"].to_numpy(), post.fit.params.as_dict()["rho"] ** np.arange(1, 9) * last)  # at the mode
    full = post.forecast(("2025Q1", "2026Q4"), draws=n, seed=2)
    one = full.simulation.values[:, 0, 0]  # the one-step predictive: mean E[rho] y_T, variance E[sd^2] + Var(rho y_T)
    variance = np.mean(sd ** 2) + np.var(rho * last)
    assert abs(one.mean() - np.mean(rho * last)) < 4 * np.sqrt(variance / n)
    assert abs(np.var(one, ddof=1) / variance - 1) < 4 * np.sqrt(2 / n)
    info = full.simulation.info
    assert (info["draws"], info["parameter draws"], info["failed"], info["shocks"]) == (n, n, 0, True)
    few = post.forecast(("2025Q1", "2026Q4"), draws=50, seed=2).simulation.values  # reproducible: the same seed, the same draws
    assert np.array_equal(few, post.forecast(("2025Q1", "2026Q4"), draws=50, seed=2).simulation.values)


def test_posterior_forecast_draws_skip_the_data_records(ar1_posterior, monkeypatch):
    """Each draw keeps only its numbers, so the filter and solution records of the data read are made for the
    forecast's own result and not again at every draw; outside the forecast, filters and solutions record as before."""
    from pymetrix import _lineage

    post, _ = ar1_posterior
    calls = []
    for name in ("filter_lineage", "solution_record"):
        original = getattr(_lineage, name)
        monkeypatch.setattr(_lineage, name, lambda *a, _f=original, _n=name, **k: calls.append(_n) or _f(*a, **k))
    span = ("2025Q1", "2025Q4")
    few = post.forecast(span, draws=10, seed=4)
    made = len(calls)
    many = post.forecast(span, draws=40, seed=4)
    assert len(calls) == 2 * made  # the same records for 10 draws as for 40
    assert few.provenance.method["forecast"] == many.provenance.method["forecast"] and few.provenance.data_fingerprint
    assert _lineage.recording()
    with _lineage.unrecorded():
        assert not _lineage.recording()
    assert _lineage.recording()


def test_posterior_forecast_refusals_and_dialog(ar1_posterior):
    post, _ = ar1_posterior
    with pytest.raises(SpecificationError, match="at least 2"):
        post.forecast(("2025Q1", "2025Q4"), draws=1)
    with pytest.raises(SpecificationError, match="shocks=False"):
        post.forecast(("2025Q1", "2025Q4"), scenario=Scenario(hold={"y": 0.0}, free=["e"]), draws=10)
    session = Session()
    session.objects.update(post=post, fit=post.fit)
    assert ForecastModel("post", "2025Q1", "2025Q4").validate(session) == ["give the number of posterior draws to forecast at (draws), e.g. 500"]
    assert ForecastModel("fit", "2025Q1", "2025Q4", shocks=False).validate(session)
    out = session.run(ForecastModel("post", "2025Q1", "2025Q4", draws=50, seed=3, shocks=False))
    assert out.simulation.values.shape == (50, 4, 1) and "post.forecast(('2025Q1', '2025Q4'), draws=50, shocks=False, seed=3)" in session.script()
    assert ForecastModel("post", "2025Q1", "2025Q4", draws=50, seed=3, shocks=False).to_code() == session.script().splitlines()[-1]


def test_the_forecast_dialog_holds_variables_and_reads_its_old_field_name():
    from pymetrix.commands.registry import from_json

    dialog = ForecastModel("fit", "2025Q1", "2025Q4", hold="y[2025Q1:2025Q2]=0.5", free="e")
    scenario = dialog._scenario()
    assert set(scenario.hold) == {"y"} and tuple(scenario.free) == ("e",)
    # a step saved at schema 1, when the field was called target
    old = from_json({"kind": "command", "id": "pymetrix:forecast_model", "version": 1,
                     "fields": {"source": "fit", "start": "2025Q1", "end": "2025Q4", "target": "y[2025Q1:2025Q2]=0.5", "free": "e"}})
    assert old == dialog


@pytest.fixture(scope="module")
def noisy_posterior():
    """An AR(1) model observed with a measurement error (sd 0.5, given), sampled by Metropolis-Hastings."""
    from pymetrix import MeasurementMap, priors
    from pymetrix.metadata import Role

    rng = np.random.default_rng(1)
    y = np.zeros(80)
    for t in range(1, 80):
        y[t] = 0.7 * y[t - 1] + rng.normal(0, 1)
    obs = 2 * y + rng.normal(0, 0.5, 80)
    data = Dataset.from_frame(pd.DataFrame({"yobs": obs}, index=pd.period_range("2005Q1", periods=80, freq="Q", name="time")))
    model = Model([Equation("y ~ rho*y[-1] + e", params=["rho"])], params={"rho": 0.5}, roles={"e": Role.SHOCK})
    fit = model.estimate(data, MeasurementMap(["yobs = 2*y"], errors={"yobs": 0.5}), shocks=["e"], shock_sd={"e": 1.0},
                         estimate=["rho", "sd_e"], priors={"rho": priors.Normal(0.5, 0.3), "sd_e": priors.InvGamma1(1.0, 1.0)})
    return fit.mcmc(draws=600, chains=2, seed=1)


def test_posterior_forecasts_draw_measurement_errors_as_an_option(noisy_posterior):
    post = noisy_posterior
    span = ("2025Q1", "2025Q4")
    plain = post.forecast(span, draws=400, shocks=False, seed=5)
    assert np.array_equal(plain.simulation.values, post.forecast(span, draws=400, shocks=False, seed=5).simulation.values)
    noisy = post.forecast(span, draws=400, shocks=False, seed=5, measurement_errors=True)
    j = noisy.simulation.names.index("yobs")
    k = noisy.simulation.names.index("y")
    # the model's variable is as without the errors; the observed series differs from 2*y by draws of sd 0.5
    np.testing.assert_allclose(noisy.simulation.values[:, :, k], plain.simulation.values[:, :, k], atol=1e-12)
    noise = noisy.simulation.values[:, :, j] - 2 * noisy.simulation.values[:, :, k]
    assert abs(noise.std(ddof=1) / 0.5 - 1) < 0.06 and abs(noise.mean()) < 0.05
    assert np.allclose(plain.simulation.values[:, :, plain.simulation.names.index("yobs")], 2 * plain.simulation.values[:, :, k])
    assert "measurement errors" in noisy.simulation.info["method"]
    with pytest.raises(SpecificationError, match="OccBin"):
        post.forecast(span, draws=10, occbin=True, measurement_errors=True)
    session = Session()
    session.objects.update(post=post, fit=post.fit)
    dialog = ForecastModel("post", "2025Q1", "2025Q4", draws=400, seed=5, shocks=False, measurement_errors=True, name="f")
    out = session.run(dialog)
    np.testing.assert_array_equal(out.simulation.values, noisy.simulation.values)
    assert dialog.to_code() == session.script().splitlines()[-1] and "measurement_errors=True" in dialog.to_code()
    assert ForecastModel("fit", "2025Q1", "2025Q4", measurement_errors=True).validate(session)


def test_a_system_coefficient_not_identified_is_held_and_the_rest_drawn():
    """A SUR of US GDP and consumption growth with a COVID dummy, estimated to 2019Q4: the dummy is 0 in every
    observation, so its coefficients have no standard error (NaN in the covariance). Coefficient draws refused the
    whole system ("no coefficient covariance"); they now hold those coefficients at their estimates, as the
    pseudo-inverse covariance did, draw the others jointly from their block, and say which were held."""
    import pandas as pd

    from pymetrix import SUR, Dataset, System
    from pymetrix.models.stochastic import _coefficient_draws

    q = Dataset.example("us_macro").derive(dy="400*dlog(gdpc1)", dc="400*dlog(pcecc96)")
    f = q.frame[["dy", "dc"]].dropna()
    f["covid"] = ((f.index >= pd.Period("2020Q2")) & (f.index <= pd.Period("2020Q3"))).astype(float)
    data = Dataset.from_frame(f)
    with pytest.warns(RuntimeWarning, match="not identified"):
        fit = System([Equation("dy ~ dy[-1] + covid"), Equation("dc ~ dc[-1] + covid")]).fit(data.with_sample(end="2019Q4"), method=SUR())
    model = fit.model()
    drawn, joint = _coefficient_draws(model, 4000, np.random.default_rng(3))
    assert joint
    est = fit.params.as_dict()
    labels = {f"{name}.{c}": f"{eq.equation.label}.{c}" for name, eq in zip(fit.names, fit.equations) for c in eq.params.names}
    for held in ("dy.covid", "dc.covid"):
        assert np.all(drawn[labels[held]] == est[held])
    rest = [n for n in fit.params.names if not n.endswith("covid")]
    V = np.asarray(fit.params.cov)[np.ix_(*[[fit.params.names.index(n) for n in rest]] * 2)]
    sample = np.cov(np.stack([drawn[labels[n]] for n in rest]))
    assert np.allclose(np.diag(sample), np.diag(V), rtol=4 * np.sqrt(2 / 4000))
    sol = model.solve(data, ("2020Q1", "2021Q4"), draws=200, seed=1, coefficients=True)
    assert np.isfinite(sol.simulation.values).all()
    assert sol.simulation.info["coefficients not identified"] == ["dy.covid", "dc.covid"]
    assert "held at their estimates" in sol.simulation.info["coefficients"]
