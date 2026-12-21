"""Cholette-Dagum regression-based benchmarking (``TemporalDisaggregation(method="cholette-dagum")``): the defining
properties on synthetic data. The published check, the IMF QNA Manual's Example 6.3, is in test_qna_manual_examples.py.

- the benchmarks hold exactly, for every form, bias and conversion, and with an aggregation matrix;
- the series minimises the stated GLS criterion, e' V^-1 e with e = s* - x (s* the bias-corrected indicator,
  V = diag(|s|^lambda) R(rho) diag(|s|^lambda), R the AR(1) correlations), subject to the benchmarks: it equals the
  solution of the KKT system solved directly with NumPy, and no feasible move lowers the criterion;
- as rho goes to 1 it approaches Denton (proportional with lambda 1 and additive with lambda 0, the QNA Manual's
  Annex 6.1, paragraph 29), the gap shrinking in proportion to 1 - rho;
- past the last benchmark the standardised error decays as rho^k (the Manual's equation 15);
- an indicator proportional to the target is returned times the bias: nothing left to spread.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, TemporalDisaggregation, aggregation_matrix
from pymetrix.disaggregation import conversion_matrix
from pymetrix.errors import SpecificationError


@pytest.fixture(scope="module")
def data():
    """A quarterly indicator 2000Q1-2012Q2 (positive, trending, with an AR(1) wedge from the target) and the target's
    annual sums 2000-2011: the last two quarters are extrapolated."""
    rng = np.random.default_rng(11)
    q = pd.period_range("2000Q1", "2012Q2", freq="Q", name="time")
    ip = 100 * np.exp(np.cumsum(rng.normal(0.005, 0.01, len(q))))
    wedge = np.zeros(len(q))
    for t in range(1, len(q)):
        wedge[t] = 0.7 * wedge[t - 1] + rng.normal(0, 0.01)
    target = 2.4 * ip * (1 + wedge)
    years = pd.period_range("2000", "2011", freq="Y", name="time")
    sums = target[:48].reshape(12, 4).sum(axis=1)
    high = Dataset.from_frame(pd.DataFrame({"ip": ip}, index=q))
    low = Dataset.from_frame(pd.DataFrame({"gdp": sums}, index=years))
    return low, high


def _reference(y_low, s, C, rho, lam, bias):
    """The GLS problem solved from its KKT system with NumPy: min (s* - x)' V^-1 (s* - x) subject to C x = y_low."""
    if bias == "multiplicative":
        s_star = s * y_low.sum() / (C @ s).sum()
    elif bias == "additive":
        s_star = s + (y_low.sum() - (C @ s).sum()) / C.sum()
    else:
        s_star = s
    n, m = len(s), len(y_low)
    i = np.arange(n)
    scale = np.abs(s) ** lam
    V = np.outer(scale, scale) * rho ** np.abs(i[:, None] - i[None, :])
    P = np.linalg.inv(V)
    K = np.block([[2 * P, C.T], [C, np.zeros((m, m))]])
    x = np.linalg.solve(K, np.r_[2 * P @ s_star, y_low])[:n]
    return x, s_star, P


def _objective(x, s_star, P):
    e = s_star - x
    return float(e @ P @ e)


@pytest.mark.reference("TemporalDisaggregation", ref="closed form (the GLS criterion's KKT system, solved with NumPy)",
                       what="Cholette-Dagum: the benchmarked series, every bias and lambda, rho 0 to 0.95; the criterion "
                            "at the optimum against feasible moves", tol="1e-8 relative")
@pytest.mark.parametrize("lam, bias", [(1.0, "multiplicative"), (1.0, "none"), (1.0, "additive"), (0.0, "additive"),
                                       (0.0, "none"), (0.5, "multiplicative")])
@pytest.mark.parametrize("rho", [0.0, 0.5, 0.84, 0.95])
def test_the_series_minimises_the_gls_criterion_subject_to_the_benchmarks(data, lam, bias, rho):
    low, high = data
    fit = TemporalDisaggregation("gdp ~ ip", method="cholette-dagum", rho=rho, lambda_=lam, bias=bias).fit(low, high)
    s = high["ip"].to_numpy(float)
    C = conversion_matrix(pd.PeriodIndex(low.frame.index), pd.PeriodIndex(high.frame.index), "sum")
    y_low = low["gdp"].to_numpy(float)
    x, s_star, P = _reference(y_low, s, C, rho, lam, bias)
    got = fit.series.to_numpy(float)
    np.testing.assert_allclose(got, x, rtol=1e-8)
    np.testing.assert_allclose(C @ got, y_low, rtol=1e-12)  # the benchmarks hold exactly
    assert fit.check < 1e-8 * y_low.max()
    # no feasible move (in the benchmarks' null space) lowers the criterion
    null = np.linalg.svd(C)[2][C.shape[0]:].T
    best = _objective(got, s_star, P)
    rng = np.random.default_rng(0)
    for _ in range(20):
        move = null @ rng.normal(size=null.shape[1]) * 0.01 * s.mean()
        assert _objective(got + move, s_star, P) > best
    assert fit.info["bias"] == bias and fit.rho == rho


@pytest.mark.reference("TemporalDisaggregation", ref="closed form (rho -> 1: Denton, IMF QNA Manual 2017, Annex 6.1 para. 29)",
                       what="Cholette-Dagum against proportional and additive Denton as rho -> 1, back series and extrapolation",
                       tol="gap below 0.2% at rho 0.9999, shrinking in proportion to 1 - rho")
@pytest.mark.parametrize("lam, denton", [(1.0, "denton"), (0.0, "denton-additive")])
def test_rho_near_one_gives_denton(data, lam, denton):
    low, high = data
    reference = TemporalDisaggregation("gdp ~ ip", method=denton).fit(low, high).series.to_numpy()
    gaps = []
    for rho in (0.99, 0.999, 0.9999):
        got = TemporalDisaggregation("gdp ~ ip", method="cholette-dagum", rho=rho, lambda_=lam).fit(low, high).series.to_numpy()
        gaps.append(np.abs(got - reference).max() / np.abs(reference).max())
    assert gaps[-1] < 2e-3
    assert gaps[1] < gaps[0] / 5 and gaps[2] < gaps[1] / 5  # about tenfold for each tenfold step towards 1


def test_extrapolation_decays_the_standardised_error_at_rate_rho(data):
    low, high = data
    fit = TemporalDisaggregation("gdp ~ ip", method="cholette-dagum", rho=0.7).fit(low, high)
    s_star = high["ip"].to_numpy() * fit.info["bias_value"]
    standardised = (s_star - fit.series.to_numpy()) / s_star
    np.testing.assert_allclose(standardised[48:], standardised[47] * 0.7 ** np.arange(1, 3), rtol=1e-9)
    additive = TemporalDisaggregation("gdp ~ ip", method="cholette-dagum", rho=0.7, lambda_=0).fit(low, high)
    error = high["ip"].to_numpy() + additive.info["bias_value"] - additive.series.to_numpy()
    np.testing.assert_allclose(error[48:], error[47] * 0.7 ** np.arange(1, 3), rtol=1e-9)


@pytest.mark.reference("TemporalDisaggregation", ref="closed form (an indicator proportional to the target)",
                       what="Cholette-Dagum: the indicator times the bias, back series and extrapolation", tol="1e-10")
def test_an_indicator_proportional_to_the_target_is_kept(data):
    _, high = data
    ip = high["ip"].to_numpy()
    years = pd.period_range("2000", "2011", freq="Y", name="time")
    low = Dataset.from_frame(pd.DataFrame({"gdp": 3.1 * ip[:48].reshape(12, 4).sum(axis=1)}, index=years))
    fit = TemporalDisaggregation("gdp ~ ip", method="cholette-dagum").fit(low, high)
    np.testing.assert_allclose(fit.series.to_numpy(), 3.1 * ip, rtol=1e-10)
    assert fit.info["bias_value"] == pytest.approx(3.1, rel=1e-12)


def test_conversions_and_an_aggregation_matrix_hold(data):
    low, high = data
    q = pd.PeriodIndex(high.frame.index)
    averages = Dataset.from_frame(low.frame / 4)
    fit = TemporalDisaggregation("gdp ~ ip", method="cholette-dagum", conversion="average").fit(averages, high)
    total = TemporalDisaggregation("gdp ~ ip", method="cholette-dagum").fit(low, high)
    np.testing.assert_allclose(fit.series, total.series, rtol=1e-10)  # averages of a quarter of the totals: the same quarters
    last = Dataset.from_frame(pd.DataFrame({"gdp": total.series.to_numpy()[3:48:4]}, index=low.frame.index))
    stock = TemporalDisaggregation("gdp ~ ip", method="cholette-dagum", conversion="last", lambda_=0).fit(last, high)
    np.testing.assert_allclose(stock.series.to_numpy()[3:48:4], last["gdp"].to_numpy(), rtol=1e-12)
    periods = [pd.Period(str(y), "Y") for y in range(2000, 2006)] + [pd.Period(str(y), "Y-JUN") for y in range(2007, 2012)]
    C = aggregation_matrix(q, periods)
    values = C.values @ total.series.to_numpy()
    mixed = Dataset.from_frame(pd.DataFrame({"gdp": values, "period": list(C.rows)}), entity="period")
    matrix = TemporalDisaggregation("gdp ~ ip", method="cholette-dagum").fit(mixed, high, aggregation=C)
    np.testing.assert_allclose(C.values @ matrix.series.to_numpy(), values, rtol=1e-12)


def test_defaults_options_and_refusals(data):
    low, high = data
    fit = TemporalDisaggregation("gdp ~ ip", method="cholette-dagum").fit(low, high)
    assert fit.rho == 0.84 and fit.info["bias"] == "multiplicative"
    assert TemporalDisaggregation("gdp ~ ip", method="cholette-dagum", lambda_=0).fit(low, high).info["bias"] == "additive"
    text = str(fit.summary())
    assert "Cholette-Dagum, proportional (lambda 1), AR(1) error; multiplicative bias" in text and "rho = 0.8400" in text
    assert fit.provenance.method["rho"] == 0.84 and fit.provenance.method["bias"] == "multiplicative"
    smooth = TemporalDisaggregation("gdp ~ 1", method="cholette-dagum").fit(low, high)  # no indicator: a constant
    assert smooth.check < 1e-8 * low["gdp"].max()
    # monthly data: the same half-life of a year, 0.84 ** (1/3) a month
    m = pd.period_range("2000-01", periods=48, freq="M", name="time")
    monthly = Dataset.from_frame(pd.DataFrame({"ip": np.linspace(100, 120, 48)}, index=m))
    annual = Dataset.from_frame(pd.DataFrame({"gdp": [1300.0, 1350.0, 1420.0, 1500.0]},
                                             index=pd.period_range("2000", periods=4, freq="Y", name="time")))
    assert TemporalDisaggregation("gdp ~ ip", method="cholette-dagum").fit(annual, monthly).rho == pytest.approx(0.84 ** (1 / 3))
    for bad in ({"rho": 1.0}, {"soft": 5.0}, {"bias": "ratio"}, {"lambda_": -1}):
        with pytest.raises(SpecificationError):
            TemporalDisaggregation("gdp ~ ip", method="cholette-dagum", **bad)
    with pytest.raises(SpecificationError, match="Cholette-Dagum"):
        TemporalDisaggregation("gdp ~ ip", method="denton", lambda_=0)
    with pytest.raises(SpecificationError, match="Cholette-Dagum"):
        TemporalDisaggregation("gdp ~ ip", method="chow-lin", bias="none")
    zeros = high.with_series(ip=high["ip"].where(np.arange(len(high["ip"])) != 5, 0.0))
    with pytest.raises(SpecificationError, match="lambda_=0"):
        TemporalDisaggregation("gdp ~ ip", method="cholette-dagum").fit(low, zeros)
    with pytest.raises(SpecificationError, match="one indicator"):
        TemporalDisaggregation("gdp ~ ip + ip[-1]", method="cholette-dagum").fit(low, high)


def test_the_dialog_runs_it_and_its_script_replays_the_same_numbers(data):
    from pymetrix.commands import Disaggregate, Session

    low, high = data
    s = Session()
    s.objects["annual"], s.objects["data"] = low, high
    fit = s.run(Disaggregate("gdp ~ ip", "annual", method="cholette-dagum", rho=0.9, lambda_=0.5, bias="additive",
                             soft=3.0, add_to_high=False, name="cd"))
    api = TemporalDisaggregation("gdp ~ ip", method="cholette-dagum", rho=0.9, lambda_=0.5, bias="additive").fit(low, high)
    assert np.array_equal(fit.series, api.series)
    script = s.script()
    assert ("TemporalDisaggregation(formula='gdp ~ ip', method='cholette-dagum', conversion='sum', rho=0.9, lambda_=0.5, bias='additive')"
            ".fit(annual, data)") in script
    ns = {"annual": low, "data": high}
    exec(script, ns)  # noqa: S102 - the session's own script
    assert np.array_equal(ns["cd"].series, fit.series)
    default = s.run(Disaggregate("gdp ~ ip", "annual", method="cholette-dagum", name="plain"))
    assert np.array_equal(default.series, TemporalDisaggregation("gdp ~ ip", method="cholette-dagum").fit(low, high).series)
    assert "method='cholette-dagum', conversion='sum')" in s.script()
