"""From the fit-reliability QA sweep: fits with no finite maximum, fit status in printed summaries, forecast options
an error-model fit cannot honour, the approximation in multi-step GARCH bands and the meaning of a back-transformed
level forecast.

References are independent of PyMetrix: statsmodels (Logit, MarkovRegression, OLS), the likelihood along a ray
written out by hand, Monte Carlo simulation of the fitted model with its own seed, and lognormal closed forms."""

import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.special import expit
from scipy.stats import norm
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from pymetrix import ARMA, Dataset, Equation, Logit, MarkovSwitching, ML, Probit
from pymetrix.commands import ExportReport, Session
from pymetrix.errors import SpecificationError
from pymetrix.metadata import NOT_CONVERGED
from pymetrix.ui.render import view_sections


INDEX = pd.period_range("1960Q1", periods=126, freq="Q")
TRAIN = 120
SPAN = (str(INDEX[TRAIN]), str(INDEX[-1]))


def _quarterly(**columns):
    n = len(next(iter(columns.values())))
    return Dataset.from_frame(pd.DataFrame(columns, index=pd.period_range("1950Q1", periods=n, freq="Q")))


# N1: complete and quasi-complete separation in explicit-form ML


def _separated(scale=1.0):
    x = scale * np.r_[np.linspace(-2, -0.1, 50), np.linspace(0.1, 2, 50)]
    return x, (x > 0).astype(float)


def _quasi_separated():
    rng = np.random.default_rng(1)
    x = np.r_[np.linspace(-2, 0, 50), np.zeros(10), np.linspace(0.1, 2, 40)]
    y = np.r_[np.zeros(50), rng.binomial(1, 0.5, 10), np.ones(40)].astype(float)
    return x, y


@pytest.mark.parametrize("scale", [1.0, 10.0])
@pytest.mark.parametrize("family", [Logit(), Probit()], ids=["logit", "probit"])
def test_complete_separation_is_refused_on_the_explicit_path_as_on_the_formula_path(scale, family):
    x, y = _separated(scale)
    # independently: the logit likelihood rises strictly along the ray b * x, so there is no finite maximum
    loglike = [-np.logaddexp(0, -(2 * y - 1) * b * x).sum() for b in (0.0, 0.1, 1.0, 10.0, 50.0, 250.0)]
    assert np.all(np.diff(loglike) > 0) and loglike[-1] > -1e-6
    data = _quarterly(y=y, x=x)
    with pytest.raises(SpecificationError, match="complete separation"):
        Equation("y ~ a + b*x", params=["a", "b"], family=family).fit(data, method=ML())
    with pytest.raises(SpecificationError, match="complete separation"):  # the formula path, with the same words
        Equation("y ~ x", family=family).fit(data, method=ML())


def test_quasi_complete_separation_is_refused_for_a_linear_index():
    x, y = _quasi_separated()
    data = _quarterly(y=y, x=x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = sm.Logit(y, sm.add_constant(x)).fit(disp=False, maxiter=200)
    assert not reference.mle_retvals["converged"] or abs(reference.params[1]) > 50  # no finite slope
    for eq in (Equation("y ~ a + b*x", params=["a", "b"], family=Logit()), Equation("y ~ x", family=Logit())):
        with pytest.raises(SpecificationError, match="quasi-complete separation"):
            eq.fit(data, method=ML())


def test_a_nonlinear_index_that_predicts_every_observation_is_refused():
    x, y = _separated()
    with pytest.raises(SpecificationError, match="perfectly predicted"):
        Equation("y ~ a + exp(b)*x", params=["a", "b"], family=Logit()).fit(_quarterly(y=y, x=x), method=ML())


def test_a_nonlinear_index_that_predicts_some_observations_exactly_is_not_called_converged():
    x, y = _quasi_separated()
    with pytest.warns(RuntimeWarning, match="quasi-separation"):
        fit = Equation("y ~ a + exp(b)*x", params=["a", "b"], family=Logit()).fit(_quarterly(y=y, x=x), method=ML())
    assert fit.extra["converged"] is False and fit.provenance.converged is False
    assert any("quasi-separation" in w for w in fit.provenance.warnings)
    notes = fit.summary().notes
    assert NOT_CONVERGED in notes and any("quasi-separation" in n for n in notes)


@pytest.mark.parametrize("start", [{"a": -3.0, "b": -2.0}, {"a": 1.0, "b": 2.0}, {"a": 4.0, "b": -0.5}])
def test_a_regular_explicit_logit_still_matches_statsmodels_and_converges(start):
    rng = np.random.default_rng(216)
    x = rng.normal(size=240)
    y = rng.binomial(1, expit(0.3 + 0.8 * x)).astype(float)
    reference = sm.Logit(y, sm.add_constant(x)).fit(disp=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no separation warning on ordinary data
        fit = Equation("y ~ a + b*x", params=["a", "b"], family=Logit()).fit(_quarterly(y=y, x=x), method=ML(start_params=start))
    np.testing.assert_allclose(fit.params.values, reference.params, rtol=0, atol=2e-7)
    assert fit.stats["loglike"] == pytest.approx(reference.llf, abs=1e-8)
    assert fit.extra["converged"] and fit.provenance.converged
    assert NOT_CONVERGED not in fit.summary().notes


def test_the_separation_check_finds_no_separation_in_overlapping_data():
    from pymetrix.estimation.ml import separation

    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(200), rng.normal(size=200)])
    y = rng.binomial(1, expit(X[:, 1])).astype(float)
    assert separation(Logit(), y, X) is None
    x, y = _separated()
    assert separation(Logit(), y, np.column_stack([np.ones(100), x])) == "complete"
    assert separation(Logit(), y, np.column_stack([np.ones(100), x]), w=np.r_[np.ones(99), 0.0]) == "complete"
    x, y = _quasi_separated()
    assert separation(Probit(), y, np.column_stack([np.ones(100), x])) == "quasi"


# N2: fit status in printed summaries


def test_a_markov_fit_that_did_not_converge_says_so_in_its_summary_window_and_report(tmp_path):
    rng = np.random.default_rng(227)
    y = np.r_[rng.normal(0.05, 1, 100), rng.normal(-0.05, 1, 100)]
    fit = MarkovSwitching("y ~ 1", search=0, backend_options={"fit.maxiter": 1, "fit.em_iter": 0}).fit(_quarterly(y=y))
    reference = MarkovRegression(y, 2).fit(disp=False, maxiter=1, em_iter=0)
    assert not reference.mle_retvals["converged"] and fit.provenance.converged is False
    assert fit.stats["loglike"] == pytest.approx(reference.llf, abs=1e-9)
    session = Session()
    session.objects["markov"] = fit
    path = tmp_path / "markov.md"
    session.run(ExportReport("markov", path=str(path)))
    window = "\n".join(str(tuple(item)) for item in view_sections(fit) if item[0] == "Summary")
    notes = fit.summary().notes
    assert NOT_CONVERGED in notes and any(n.startswith("Warnings: ") and "converge" in n for n in notes)
    for text in (str(fit.summary()), window, path.read_text()):
        assert "did not converge" in text.lower()
    assert window.count(NOT_CONVERGED) == 1  # the window adds the caution only where the summary lacks it


def test_a_converged_markov_summary_has_no_status_note():
    rng = np.random.default_rng(411)
    y = rng.normal(size=220)
    y[80:160] += 3.0
    fit = MarkovSwitching("y ~ 1", seed=1, search=2).fit(_quarterly(y=y))
    assert fit.provenance.converged is True
    assert NOT_CONVERGED not in fit.summary().notes


# F1: forecast options an ARMA-error or GARCH fit cannot honour


def _arma_fit():
    rng = np.random.default_rng(5192)
    x = rng.normal(size=len(INDEX))
    u = rng.normal(size=len(INDEX))
    for i in range(1, len(u)):
        u[i] += 0.55 * u[i - 1]
    data = Dataset.from_frame(pd.DataFrame({"y": 1 + 0.8 * x + u, "x": x}, index=INDEX))
    return Equation("y ~ x", errors=ARMA(ar=1)).fit(data, method=ML(), span=(None, str(INDEX[TRAIN - 1]))), data


@pytest.mark.parametrize("options", [{"uncertainty": "simulation"}, {"draws": 500}, {"seed": 7}, {"errors": "bootstrap"},
                                     {"coefficients": True, "uncertainty": "simulation", "draws": 500}])
def test_simulation_options_are_refused_for_an_arma_error_forecast(options):
    fit, data = _arma_fit()
    with pytest.raises(SpecificationError, match="unsupported for an equation with ARMA errors or GARCH variance"):
        fit.forecast(data, SPAN, dynamic=True, **options)


def test_an_arma_error_forecast_records_shock_only_analytic_intervals():
    fit, data = _arma_fit()
    default = fit.forecast(data, SPAN, dynamic=True)
    shocks = fit.forecast(data, SPAN, dynamic=True, coefficients=False, uncertainty="analytic")
    np.testing.assert_array_equal(default.frame.to_numpy(), shocks.frame.to_numpy())  # coefficients do not apply
    # closed form: AR(1) errors, h steps from an observed error, variance sigma2 * sum phi^(2j), j < h
    phi, sigma2 = fit.params["ar[1]"], fit.params["sigma2"]
    expected = np.sqrt(sigma2 * np.cumsum(phi ** (2 * np.arange(6))))
    np.testing.assert_allclose(default.frame["se"], expected, rtol=1e-10)
    assert default.frame["se"].iloc[0] == pytest.approx(0.9827144773469831, rel=1e-7)  # the QA report's numbers
    assert default.frame["se"].iloc[-1] == pytest.approx(1.183450206900874, rel=1e-7)
    extra = default.meta.extra
    assert extra["intervals"] == "analytic" and extra["uncertainty"] == "shock uncertainty only"
    assert "interval_note" not in extra  # Gaussian ARMA errors: the multi-step bands are exact under the model


def test_the_forecast_dialog_hides_and_refuses_simulation_settings_for_an_error_model_fit():
    from pymetrix.commands.builtin import Forecast

    fit, data = _arma_fit()
    session = Session()
    session.objects.update({"data": data, "arma": fit, "ols": Equation("y ~ x").fit(data)})
    assert Forecast.inactive_fields({"fit": "arma"}, session) == {"draws", "seed", "uncertainty", "errors", "coefficients"}
    assert not Forecast.inactive_fields({"fit": "ols"}, session)
    problems = Forecast("arma", SPAN[0], SPAN[1], dynamic=True, draws=500, uncertainty="simulation").validate(session)
    assert len(problems) == 2 and all("ARMA errors or GARCH variance" in p for p in problems)
    assert not Forecast("arma", SPAN[0], SPAN[1], dynamic=True, uncertainty="analytic").validate(session)


# F2: multi-step GARCH bands are an approximation, and say so


def _garch_case():
    from pymetrix import GARCH

    rng = np.random.default_rng(996)
    index = pd.period_range("1940Q1", periods=706, freq="Q")
    y = np.zeros(len(index))
    var = 0.5
    for i in range(len(y)):
        y[i] = np.sqrt(var) * rng.normal()
        var = 0.04 + 0.46 * y[i] ** 2 + 0.48 * var
    data = Dataset.from_frame(pd.DataFrame({"y": y}, index=index))
    fit = Equation("y ~ 0", variance=GARCH()).fit(data, method=ML(), span=(None, str(index[-7])))
    return fit, data, y, (str(index[-6]), str(index[-1]))


def test_multi_step_garch_bands_are_labelled_approximate_against_a_conditional_simulation():
    from pymetrix.figures import forecast_figure

    fit, data, y, span = _garch_case()
    got = fit.forecast(data, span, dynamic=True, coverage=0.8)
    p = fit.params.as_dict()
    omega, alpha, beta = p["omega"], p["alpha[1]"], p["beta[1]"]
    var = omega + (alpha + beta) * fit.extra["backcast"]  # the documented backcast, then the recursion by hand
    for residual in y[:-6]:
        var = omega + alpha * residual**2 + beta * var
    shocks = np.random.default_rng(2024).normal(size=(100_000, 6))
    paths = np.empty_like(shocks)
    for h in range(6):
        paths[:, h] = np.sqrt(var) * shocks[:, h]
        var = omega + alpha * paths[:, h] ** 2 + beta * var
    hit = ((paths >= got.frame["lower"].to_numpy()) & (paths <= got.frame["upper"].to_numpy())).mean(axis=0)
    assert hit[0] == pytest.approx(0.8, abs=0.008)  # one step ahead: exact
    assert hit[-1] > 0.84  # later: the normal bands over-cover the fat-tailed mixture (QA sweep: 86.65% at h = 6)
    extra = got.meta.extra
    assert extra["intervals"] == "analytic, approximate beyond one step"
    assert "approximation" in got.meta.description and "approximation" in extra["interval_note"]
    assert "approximation" in forecast_figure(got).footnote  # the chart says it too
    overview = "\n".join(str(tuple(item)) for item in view_sections(got))
    assert "approximation" in overview  # and the forecast's window (and so its report)


def test_arch_backed_garch_forecasts_say_the_same():
    pytest.importorskip("arch")
    from pymetrix import GARCH

    _, data, _, span = _garch_case()
    arch_fit = Equation("y ~ 1", variance=GARCH(backend="arch")).fit(data, span=(None, str(data.frame.index[-7])))
    dynamic = arch_fit.forecast(data, span, dynamic=True, coverage=0.8)
    static = arch_fit.forecast(data, span, coverage=0.8)
    assert dynamic.meta.extra["intervals"] == "analytic, approximate beyond one step"
    assert "approximation" in dynamic.meta.description
    assert static.meta.extra["intervals"] == "analytic" and "approximation" not in static.meta.description
    with pytest.raises(SpecificationError, match="unsupported"):
        arch_fit.forecast(data, span, dynamic=True, draws=500)


def test_one_step_garch_bands_are_not_labelled_approximate():
    fit, data, _, span = _garch_case()
    static = fit.forecast(data, span, coverage=0.8)
    one = fit.forecast(data, (span[0], span[0]), dynamic=True, coverage=0.8)
    for forecast in (static, one):
        assert forecast.meta.extra["intervals"] == "analytic" and "approximation" not in forecast.meta.description


# U1: a back-transformed level forecast is the zero-shock path (the median), with the mean beside it


def test_a_log_level_forecast_is_labelled_the_median_and_carries_the_simulated_mean():
    from pymetrix.figures import forecast_figure

    index = pd.period_range("1980Q1", periods=112, freq="Q")
    n = 100
    rng = np.random.default_rng(516)
    y = np.exp(0.4 + rng.normal(0, 0.65, len(index)))
    data = Dataset.from_frame(pd.DataFrame({"y": y}, index=index))
    fit = Equation("log(y) ~ 1").fit(data, span=(None, str(index[n - 1])))
    forecast = fit.forecast(data, (str(index[n]), str(index[-1])), dynamic=True, draws=15000, coefficients=False, seed=11)
    mu, sigma = np.mean(np.log(y[:n])), np.std(np.log(y[:n]), ddof=1)
    median, mean = np.exp(mu), np.exp(mu + sigma**2 / 2)  # lognormal closed forms
    row = forecast.frame.iloc[0]
    assert row["forecast"] == pytest.approx(median, rel=1e-8)  # unchanged: the deterministic path
    assert row["forecast"] == pytest.approx(1.514438536, rel=1e-8) and mean == pytest.approx(1.970018583, rel=1e-8)
    np.testing.assert_allclose([row["lower"], row["upper"]], np.exp(mu + norm.ppf([0.025, 0.975]) * sigma), rtol=0.045)
    # an independent simulation of the same model with its own seed
    independent = np.exp(mu + sigma * np.random.default_rng(99).standard_normal(15000)).mean()
    np.testing.assert_allclose(forecast.frame["mean"], mean, rtol=0.03)
    assert row["mean"] == pytest.approx(independent, rel=0.03)
    extra = forecast.meta.extra
    assert extra["point"] == "deterministic (zero-shock) path" and extra["intervals"] == "simulation quantiles"
    assert (extra["draws"], extra["seed"], extra["errors"]) == (15000, 11, "normal")
    assert extra["uncertainty"] == "shock uncertainty only"
    assert "median" in forecast.meta.description and "median" in forecast_figure(forecast).footnote
    data_table = dict(view_sections(forecast))["Data"]
    assert any("median" in note for note in data_table.notes) and data_table.title.startswith("95% prediction intervals")


def test_an_analytic_dynamic_forecast_is_the_mean_and_has_no_mean_column():
    rng = np.random.default_rng(172)
    y = np.zeros(len(INDEX))
    for k in range(1, len(y)):
        y[k] = 0.2 + 0.58 * y[k - 1] + rng.normal(scale=0.9)
    data = Dataset.from_frame(pd.DataFrame({"y": y}, index=INDEX))
    fit = Equation("y ~ y[-1]").fit(data, span=(None, str(INDEX[TRAIN - 1])))
    forecast = fit.forecast(data, SPAN, dynamic=True)
    assert list(forecast.frame.columns) == ["forecast", "se", "lower", "upper", "actual"]
    assert forecast.meta.extra == {"coverage": 0.95, "uncertainty": "shock and parameter uncertainty", "point": "mean",
                                   "intervals": "analytic"}
    assert forecast.meta.description == ""
