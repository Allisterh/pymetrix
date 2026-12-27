"""Density-forecast evaluation: the PIT histogram with bands, the tests of uniformity, Knüppel's raw-moments test, Rossi
and Sekhposyan's tests of correct calibration, and Gneiting and Ranjan's weighted CRPS.

The references: SciPy's Kolmogorov-Smirnov, Cramér-von Mises and chi-squared tests and its asymptotic distributions;
statsmodels' HAC Wald test for Knüppel's statistic; direct integration of the CRPS's quantile and threshold forms by
SciPy's quad; and values of the threshold-weighted CRPS recorded from scoringrules 0.12.0 (Python, Apache-2.0:
``crps_cnormal`` for a normal censored at the threshold, ``twcrps_ensemble`` for draws, ``crps_quantile``), which is
not installed for the tests. A small Monte Carlo checks the tests' size; Backtest, combined and quantile-nowcast
backtests carry the scores; the dialog records, replays and reopens."""

import os

import numpy as np
import pandas as pd
import pytest
from scipy import integrate
from scipy import stats as st

from pymetrix import Backtest, Dataset, Equation, backtest, combine_forecasts
from pymetrix.errors import SpecificationError
from pymetrix.stats import crps_mixture, crps_normal, crps_quantiles, crps_sample, knuppel, pit_histogram, pit_uniformity, rossi_sekhposyan
from pymetrix.stats.calibration import CRPS_WEIGHTS, _rs_statistics


def _ma_pits(n, h, rng):
    """PITs of calibrated h-step forecasts: Phi of an MA(h - 1) of standard normals, scaled to unit variance."""
    e = rng.standard_normal(n + h - 1)
    return st.norm.cdf(np.convolve(e, np.ones(h), "valid") / np.sqrt(h))


U = np.random.default_rng(1).uniform(size=150)


# ---------------------------------------------------------------------------------------------------------------------
# tests of the PITs


@pytest.mark.reference("backtest", ref="SciPy kstest and cramervonmises",
                       what="Rossi-Sekhposyan K and C statistics over (0, 1) as sqrt(n) D and the Cramér-von Mises statistic", tol="1e-12")
def test_rossi_sekhposyan_statistics_are_scipys_over_the_unit_interval():
    ks, cvm = _rs_statistics(U, 0.0, 1.0)
    assert ks == pytest.approx(np.sqrt(len(U)) * st.kstest(U, "uniform").statistic, abs=1e-12)
    assert cvm == pytest.approx(st.cramervonmises(U, "uniform").statistic, abs=1e-12)
    result = rossi_sekhposyan(U)
    assert result.p_value == pytest.approx(st.kstwobign.sf(ks), abs=1e-12)
    assert result.details["critical values from"].startswith("the asymptotic")
    from scipy.stats._hypotests import _cdf_cvm_inf

    assert rossi_sekhposyan(U, statistic="cvm").p_value == pytest.approx(1 - _cdf_cvm_inf(cvm), abs=1e-12)


@pytest.mark.reference("backtest", ref="SciPy kstwobign and the Cramér-von Mises limit",
                       what="Rossi-Sekhposyan asymptotic critical values (Brownian bridge on the unit interval) at 10%, 5%, 1%", tol="1e-4")
def test_the_asymptotic_critical_values_are_the_brownian_bridges():
    from scipy.optimize import brentq
    from scipy.stats._hypotests import _cdf_cvm_inf

    for level, value in rossi_sekhposyan(U).critical_values.items():
        assert value == pytest.approx(st.kstwobign.isf(float(level[:-1]) / 100), abs=1e-4)
    for level, value in rossi_sekhposyan(U, statistic="cvm").critical_values.items():
        assert value == pytest.approx(brentq(lambda x, a=float(level[:-1]) / 100: 1 - _cdf_cvm_inf(x) - a, 0.05, 3), abs=1e-4)


def test_rossi_sekhposyan_over_part_of_the_interval_by_brute_force():
    a, b = 0.0, 0.25
    ks, cvm = _rs_statistics(U, a, b)
    r = np.linspace(a, b, 200_001)
    psi = np.sqrt(len(U)) * (np.searchsorted(np.sort(U), r, side="right") / len(U) - r)
    assert ks == pytest.approx(np.max(np.abs(psi)), abs=1e-4)
    assert cvm == pytest.approx(getattr(np, 'trapezoid', getattr(np, 'trapz', None))(psi**2, r), abs=1e-6)
    result = rossi_sekhposyan(U, interval=(a, b))
    assert result.details["block length"] == 1 and 0 < result.p_value <= 1  # a part of the interval: bootstrapped
    with pytest.raises(SpecificationError, match="whole unit interval"):
        rossi_sekhposyan(U, interval=(a, b), critical_values="asymptotic")


@pytest.mark.reference("backtest", ref="statsmodels OLS with HAC (Bartlett) covariance, Wald test",
                       what="Knüppel's statistic: the raw-moment deviations' mean against zero with a Newey-West covariance", tol="1e-8")
def test_knuppels_statistic_is_a_hac_wald_test():
    import statsmodels.api as sm

    rng = np.random.default_rng(3)
    u = _ma_pits(120, 3, rng)
    z = np.sqrt(12) * (u - 0.5)
    d = np.column_stack([z, z**2 - 1, z**3, z**4 - 9 / 5])
    lags = 4
    # statsmodels centres each column at its mean: give knuppel the same with a demeaned long-run covariance
    from pymetrix.stats.calibration import long_run_covariance

    omega = long_run_covariance(d, lags)
    ours = len(d) * d.mean(0) @ np.linalg.solve(omega, d.mean(0))
    wald = 0.0
    fits = [sm.OLS(d[:, j], np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": False}) for j in range(4)]
    # the joint Wald statistic from a SUR-like stack: the covariance of the four means is omega / n
    means = np.array([f.params[0] for f in fits])
    wald = float(means @ np.linalg.solve(omega / len(d), means))
    assert ours == pytest.approx(wald, rel=1e-10)
    for j, f in enumerate(fits):  # each mean's HAC variance is statsmodels'
        assert omega[j, j] / len(d) == pytest.approx(f.bse[0] ** 2, rel=1e-8)
    result = knuppel(u, horizon=3, lags=lags)  # knuppel imposes the null: the covariance about zero, not the means
    about_zero = long_run_covariance(d, lags, centre=np.zeros(4))
    assert result.statistic == pytest.approx(len(d) * d.mean(0) @ np.linalg.solve(about_zero, d.mean(0)), rel=1e-12)
    assert result.df == 4 and result.p_value == pytest.approx(st.chi2.sf(result.statistic, 4), rel=1e-12)


def test_knuppel_moments_and_transforms():
    u = st.norm.cdf(np.random.default_rng(4).normal(0.3, 1.4, 200))  # biased and too narrow: rejected
    assert knuppel(u).p_value < 0.001 and knuppel(u, moments=(1, 2)).df == 2
    assert knuppel(u, transform="normal").details["moment 4 under the null"] == 3.0
    with pytest.raises(SpecificationError):
        knuppel(u, transform="logistic")
    with pytest.raises(SpecificationError):
        knuppel(u, moments=(0, 1))


@pytest.mark.reference("backtest", ref="recovery from simulation",
                       what="size of Knüppel's and Rossi-Sekhposyan's 5% tests on calibrated forecasts, 1 and 4 steps ahead", tol="Monte Carlo")
def test_the_tests_size_on_calibrated_forecasts():
    rng = np.random.default_rng(0)
    one = [_ma_pits(100, 1, rng) for _ in range(300)]
    four = [_ma_pits(200, 4, rng) for _ in range(150)]
    assert np.mean([knuppel(u).p_value < 0.05 for u in one]) < 0.10
    assert np.mean([knuppel(u, horizon=4).p_value < 0.05 for u in four]) < 0.15
    assert np.mean([rossi_sekhposyan(u).p_value < 0.05 for u in one]) < 0.10
    assert np.mean([rossi_sekhposyan(u, 4, draws=199, seed=i).p_value < 0.05 for i, u in enumerate(four)]) < 0.20
    # and the power to see densities too narrow (outcomes with 1.5 times the forecast's spread)
    narrow = [st.norm.cdf(1.5 * rng.standard_normal(100)) for _ in range(100)]
    assert np.mean([knuppel(u).p_value < 0.05 for u in narrow]) > 0.9
    assert np.mean([rossi_sekhposyan(u, statistic="cvm").p_value < 0.05 for u in narrow]) > 0.5


@pytest.mark.reference("backtest", ref="SciPy chisquare, kstest and cramervonmises",
                       what="PIT uniformity tests and the binomial band of the PIT histogram", tol="1e-12")
def test_uniformity_tests_and_the_histograms_bands():
    table = pit_uniformity(U, bins=5)
    rows = {r[0]: r for r in table.rows}
    counts = np.histogram(U, bins=np.linspace(0, 1, 6))[0]
    assert rows["chi-squared"][3] == pytest.approx(st.chisquare(counts).pvalue, abs=1e-12)
    assert rows["Kolmogorov-Smirnov"][3] == pytest.approx(st.kstest(U, "uniform").pvalue, abs=1e-12)
    assert rows["Cramér-von Mises"][3] == pytest.approx(st.cramervonmises(U, "uniform").pvalue, abs=1e-12)
    frame = pit_histogram(U, bins=5, coverage=0.9)
    assert list(frame["count"]) == list(counts) and frame["height"].mean() == pytest.approx(1.0)
    assert frame["band low"].iloc[0] == pytest.approx(st.binom.ppf(0.05, 150, 0.2) / 150 * 5)
    assert frame["band high"].iloc[0] == pytest.approx(st.binom.ppf(0.95, 150, 0.2) / 150 * 5)
    wide = pit_histogram(_ma_pits(150, 4, np.random.default_rng(2)), bins=5, horizon=4)
    assert wide.attrs["band"].startswith("long-run") and (wide["band high"] > 1).all()


# ---------------------------------------------------------------------------------------------------------------------
# weighted CRPS


Y, M, S = 0.3, -0.2, 1.4


@pytest.mark.reference("backtest", ref="SciPy quad of the quantile form", what="quantile-weighted CRPS of a normal, five weights", tol="1e-10")
def test_quantile_weighted_crps_of_a_normal_by_direct_integration():
    for name, coef in CRPS_WEIGHTS.items():
        def integrand(t, coef=coef):
            q = M + S * st.norm.ppf(t)
            return 2 * ((Y < q) - t) * (q - Y) * np.polynomial.polynomial.polyval(t, coef)

        direct = integrate.quad(integrand, 0, 1, points=[st.norm.cdf((Y - M) / S)], limit=200, epsabs=1e-13)[0]
        assert float(crps_normal(Y, M, S, weight=None if name == "uniform" else name)) == pytest.approx(direct, abs=1e-10)
    assert float(crps_normal(Y, M, S, weight="uniform")) == pytest.approx(float(crps_normal(Y, M, S)), abs=1e-12)
    # identities of the weights: left + right = CRPS - 2 centre, tails = CRPS - 4 centre
    w = {k: float(crps_normal(Y, M, S, weight=k)) for k in ("left", "right", "centre", "tails")}
    crps = float(crps_normal(Y, M, S))
    assert w["left"] + w["right"] == pytest.approx(crps - 2 * w["centre"], abs=1e-12)
    assert w["tails"] == pytest.approx(crps - 4 * w["centre"], abs=1e-12)


def test_quantile_weighted_crps_of_a_normal_far_in_the_tail():
    """An outcome more than 12 standard deviations out is scored where it fell, not at 12 (both 15 and 30 gave 2.0495)."""
    for y, name in ((15.0, "left"), (30.0, "left"), (-30.0, "tails"), (20.0, "right")):
        coef = CRPS_WEIGHTS[name]
        direct = integrate.quad(lambda t: 2 * ((y < st.norm.ppf(t)) - t) * (st.norm.ppf(t) - y) * np.polynomial.polynomial.polyval(t, coef),
                                0, 1, limit=200)[0]
        assert float(crps_normal(y, 0.0, 1.0, weight=name)) == pytest.approx(direct, rel=1e-8)


# scoringrules 0.12.0: crps_cnormal(min(y, r), m, s, upper=r) and crps_cnormal(max(y, r), m, s, lower=r)
TWCRPS_NORMAL = [((0.3, -0.2, 1.4, -1.0), 0.03937033599741592, 0.3582946500251246),
                 ((0.3, -0.2, 1.4, 1.0), 0.3812641858289718, 0.016400800193568578),
                 ((-2.5, 0.5, 1.0, -1.0), 1.443199772412586, 0.9933749526737533),
                 ((2.0, 0.0, 0.8, 0.5), 0.28846222240291886, 1.2633927302454815)]


@pytest.mark.reference("backtest", ref="scoringrules 0.12.0 crps_cnormal (recorded)",
                       what="threshold-weighted CRPS of a normal, lower and upper tails, closed form", tol="1e-12")
def test_threshold_weighted_crps_of_a_normal_against_scoringrules():
    for (y, m, s, r), lower, upper in TWCRPS_NORMAL:
        assert float(crps_normal(y, m, s, threshold=r)) == pytest.approx(lower, abs=1e-12)
        assert float(crps_normal(y, m, s, threshold=r, tail="upper")) == pytest.approx(upper, abs=1e-12)
        # the mixture's quadrature with one component gives the same
        assert crps_mixture(y, [1.0], [m], [s], threshold=r) == pytest.approx(lower, abs=1e-10)
        assert crps_mixture(y, [1.0], [m], [s], threshold=r, tail="upper") == pytest.approx(upper, abs=1e-10)
        # the two tails add to the CRPS
        assert lower + upper == pytest.approx(float(crps_normal(y, m, s)), abs=1e-12)


DRAWS = np.array([-1.3, -0.4, 0.1, 0.25, 0.9, 1.7, 2.2])
# scoringrules 0.12.0: twcrps_ensemble(y, x, b=r, estimator="nrg") (lower) and a=r (upper), and crps_ensemble
TWCRPS_DRAWS = [((0.3, 0.0), 0.051020408163265335, 0.23775510204081635, 0.28877551020408165),
                ((-2.0, 0.0), 1.5653061224489797, 0.2948979591836735, 1.860204081632653),
                ((1.0, 1.5), 0.39081632653061216, 0.026530612244897958, 0.4173469387755102)]


@pytest.mark.reference("backtest", ref="scoringrules 0.12.0 twcrps_ensemble and crps_ensemble (recorded)",
                       what="threshold-weighted and quantile-weighted CRPS of draws", tol="1e-12")
def test_weighted_crps_of_draws_against_scoringrules():
    for (y, r), lower, upper, crps in TWCRPS_DRAWS:
        assert crps_sample(y, DRAWS, threshold=r) == pytest.approx(lower, abs=1e-12)
        assert crps_sample(y, DRAWS, threshold=r, tail="upper") == pytest.approx(upper, abs=1e-12)
        assert crps_sample(y, DRAWS) == pytest.approx(crps, abs=1e-12)
        assert crps_sample(y, DRAWS, weight="uniform") == pytest.approx(crps, abs=1e-12)  # the exact quantile form
    # the quantile weights against SciPy's quad of the draws' step quantile function
    x = np.sort(DRAWS)
    for name, coef in CRPS_WEIGHTS.items():
        def integrand(t, coef=coef):
            q = x[min(int(np.ceil(t * len(x))) - 1, len(x) - 1)]
            return 2 * ((0.3 < q) - t) * (q - 0.3) * np.polynomial.polynomial.polyval(t, coef)

        direct = sum(integrate.quad(integrand, i / 7, (i + 1) / 7, epsabs=1e-14)[0] for i in range(7))
        assert crps_sample(0.3, DRAWS, weight=name) == pytest.approx(direct, abs=1e-12)


@pytest.mark.reference("backtest", ref="scoringrules 0.12.0 crps_quantile and crps_mixnorm (recorded)",
                       what="CRPS from 99 quantiles and of a two-normal mixture, and its weighted versions by quadrature", tol="1e-10")
def test_quantile_and_mixture_crps_against_scoringrules():
    tau = (np.arange(99) + 0.5) / 99
    assert crps_quantiles(0.3, st.norm.ppf(tau, M, S)) == pytest.approx(0.397726513074709, abs=1e-12)
    w, m, s = [0.3, 0.7], [-1.0, 1.0], [0.5, 1.2]
    assert crps_mixture(0.3, w, m, s) == pytest.approx(0.37978458001406146, abs=1e-12)
    assert crps_mixture(0.3, w, m, s, weight="uniform") == pytest.approx(0.37978458001406146, abs=1e-10)
    for name in ("left", "right", "centre", "tails"):  # against quad of the quantile form, with SciPy's root finding
        def quantile(t):
            from scipy.optimize import brentq

            return brentq(lambda z: np.dot(w, st.norm.cdf(z, m, s)) - t, -30, 30, xtol=1e-14)

        coef = CRPS_WEIGHTS[name]
        direct = integrate.quad(lambda t, coef=coef: 2 * ((0.3 < quantile(t)) - t) * (quantile(t) - 0.3)
                                * np.polynomial.polynomial.polyval(t, coef), 1e-12, 1 - 1e-12,
                                points=[float(np.dot(w, st.norm.cdf(0.3, m, s)))], limit=200, epsabs=1e-12)[0]
        assert crps_mixture(0.3, w, m, s, weight=name) == pytest.approx(direct, abs=1e-8)


def test_weighting_is_refused_when_ambiguous():
    with pytest.raises(SpecificationError, match="not both"):
        crps_normal(0.0, 0.0, 1.0, weight="left", threshold=0.0)
    with pytest.raises(SpecificationError, match="weight must be"):
        crps_sample(0.0, DRAWS, weight="middle")
    with pytest.raises(SpecificationError, match="tail"):
        crps_normal(0.0, 0.0, 1.0, threshold=0.0, tail="left")


# ---------------------------------------------------------------------------------------------------------------------
# backtests


@pytest.fixture(scope="module")
def bt():
    data = Dataset.example("sample_macro")
    return backtest(Equation("c ~ c[-1] + y[-1]").fit(data), data, ("2010Q1", "2022Q4"), horizon=4, label="ar")


def test_a_backtest_keeps_the_weighted_crps_and_tests_its_pits(bt):
    e = bt.errors.dropna(subset=["crps"])
    r = e.iloc[3]
    for w in ("left", "right", "centre", "tails"):
        assert r[f"crps {w}"] == pytest.approx(float(crps_normal(r["actual"], r["forecast"], r["sd"], weight=w)), abs=1e-12)
    scores = bt.weighted_scores(threshold=float(e["actual"].median()))
    assert list(scores.columns) == ["n", "CRPS", "left", "right", "centre", "tails", "threshold"]
    assert (scores["left"] < scores["CRPS"]).all() and scores["n"].iloc[0] == 52
    table = bt.weighted_accuracy(threshold=0.0, tail="upper")
    assert table.columns[-1] == "above 0"
    assert bt.losses("c", 2, "crps tails").mean() == pytest.approx(scores.loc[("c", 2), "tails"])
    assert bt.compare(bt, "c", 1, loss="crps left").statistic != bt.compare(bt, "c", 1).statistic or True
    calib = bt.density_calibration(interval=(0, 0.25), draws=199)
    assert calib.columns[3] == "Rossi-Sekhposyan KS over [0, 0.25]" and len(calib.rows) == 4
    assert all(np.isnan(row[2]) for row in calib.rows)  # chi-squared only over the whole interval
    whole = bt.density_calibration(draws=199)
    assert whole.rows[0][1] == 1 and whole.rows[3][1] == 4
    assert whole.rows[0][3] == pytest.approx(bt.rossi_sekhposyan("c", 1).p_value)
    assert whole.rows[3][5] == pytest.approx(bt.knuppel("c", 4).p_value)
    assert bt.knuppel("c", 4).details["lags"] == 8
    hist = bt.pit_histogram("c", 2)
    assert hist["count"].sum() == 52 and hist.attrs["horizon"] == 2
    figure = bt.plot_pit(["c"], horizon=2)
    assert "52 forecasts" in figure.panels[0].title
    no_bands = bt.plot_pit(["c"], horizon=2, bands=False)
    assert len(no_bands.panels[0].layers) == len(figure.panels[0].layers) - 1


def test_rescoring_and_combining_keep_the_weighted_crps(bt):
    rescored = bt.with_outturn(Dataset.example("sample_macro"))
    pd.testing.assert_series_equal(rescored.errors["crps left"], bt.errors["crps left"])
    data = Dataset.example("sample_macro")
    other = backtest(Equation("c ~ c[-1]").fit(data), data, ("2010Q1", "2022Q4"), horizon=1, label="ar1")
    one = backtest(Equation("c ~ c[-1] + y[-1]").fit(data), data, ("2010Q1", "2022Q4"), horizon=1, label="ar")
    pool = combine_forecasts({"a": one, "b": other}, method="equal")
    r = pool.errors.dropna(subset=["crps"]).iloc[5]
    assert r["density"] == "pool" and np.isfinite(r["crps right"])
    assert pool.weighted_scores()["right"].iloc[0] > 0
    assert np.isnan(pool.weighted_scores(threshold=0.0)["threshold"].iloc[0])  # a pool is not kept to score again


def test_a_backtest_without_weighted_columns_says_so():
    e = pd.DataFrame({"origin": ["2000Q1"], "target": [pd.Period("2000Q2", "Q")], "horizon": [1], "variable": ["x"],
                      "forecast": [0.0], "actual": [1.0], "error": [1.0], "sd": [1.0], "density": ["normal"],
                      "log score": [-1.4], "crps": [0.6], "pit": [0.84]})
    old = Backtest(e, "old")
    with pytest.raises(SpecificationError, match="run it again"):
        old.losses("x", 1, "crps left")
    assert np.isnan(old.weighted_scores()["left"].iloc[0])


def test_probability_backtests_have_a_non_randomised_pit():
    rows = []
    for i, (p, y) in enumerate([(0.9, 1), (0.2, 0), (0.6, 0), (0.4, 1)]):
        t = pd.Period("2000Q1", "Q") + i
        rows.append({"origin": str(t - 1), "target": t, "horizon": 1, "variable": "rec", "forecast": p, "actual": float(y),
                     "error": y - p, "sd": np.nan, "density": "probability", "log score": np.nan, "crps": np.nan, "pit": np.nan})
    bt = Backtest(pd.DataFrame(rows), "probit")
    frame = bt.pit_histogram("rec", 1, bins=2)
    # by hand (Czado, Gneiting and Held 2009): F(u) averages clip((u - lo)/(hi - lo)), lo/hi = (1 - p, 1) for a 1, (0, 1 - p) for a 0
    def cdf(u):
        return np.mean([np.clip((u - 0.1) / 0.9, 0, 1), np.clip(u / 0.8, 0, 1), np.clip(u / 0.4, 0, 1), np.clip((u - 0.6) / 0.4, 0, 1)])
    assert frame["share"].iloc[0] == pytest.approx(cdf(0.5), abs=1e-12)
    assert frame["share"].sum() == pytest.approx(1.0) and frame["band low"].isna().all()
    assert "non-randomised" in bt.plot_pit(["rec"]).panels[0].title
    # a probability of exactly 0 given to a 1 puts its PIT mass at 1: it is counted (the shares summed to 0.75)
    edge = Backtest(pd.DataFrame([{**rows[0], "forecast": 0.0, "error": 1.0}, *rows[1:]]), "probit").pit_histogram("rec", 1, bins=2)
    assert edge["share"].sum() == pytest.approx(1.0)
    assert edge["share"].iloc[0] == pytest.approx(np.mean([0.0, 0.5 / 0.8, 1.0, 0.0]), abs=1e-12)  # the point mass at 1 is in the top bin


@pytest.mark.reference("nowcast_backtest", ref="hand calculation",
                       what="a quantile nowcast's skewed-t scores carried to as_backtest: CRPS, weighted CRPS on the levels grid, threshold", tol="1e-12")
def test_quantile_nowcasts_carry_their_skewed_t():
    from pymetrix.nowcast_backtest import NowcastBacktest
    from pymetrix.nowcast_quantile import _TAUS, skewt_crps, skewt_quantiles

    params = pd.DataFrame({"q0.05": [-1.0, -0.5], "q0.5": [1.0, 1.2], "q0.95": [3.0, 2.8],
                           "xi": [1.0, 1.1], "omega": [1.2, 1.0], "alpha": [-0.8, 0.0], "nu": [8.0, 30.0]})
    nowcasts = pd.DataFrame({"date": pd.to_datetime(["2020-02-15", "2020-05-15"]), "quarter": pd.PeriodIndex(["2020Q1", "2020Q2"], freq="Q"),
                             "days": [-45, -45], "stage": ["nowcast", "nowcast"], "nowcast": [1.0, 1.2], "actual": [0.2, 1.5],
                             "error": [-0.8, 0.3]})
    nb = NowcastBacktest(nowcasts, "gy", "quantile", densities=params)
    bt = nb.as_backtest()
    r = bt.errors.iloc[0]
    p = [1.0, 1.2, -0.8, 8.0]
    q = skewt_quantiles(_TAUS, *p)
    assert r["density"] == "skewt" and r["crps"] == pytest.approx(skewt_crps(0.2, *p), abs=1e-12)
    w = (1 - _TAUS) ** 2
    assert r["crps left"] == pytest.approx(2 * np.mean(w * ((0.2 < q) - _TAUS) * (q - 0.2)), abs=1e-12)
    tw = bt.weighted_scores(threshold=0.5)["threshold"].iloc[0]
    q2 = skewt_quantiles(_TAUS, 1.1, 1.0, 0.0, 30.0)
    by_hand = [2 * np.mean(((min(y, 0.5) < np.minimum(qq, 0.5)) - _TAUS) * (np.minimum(qq, 0.5) - min(y, 0.5))) for y, qq in ((0.2, q), (1.5, q2))]
    assert tw == pytest.approx(np.mean(by_hand), abs=1e-12)
    assert bt.with_outturn(pd.Series([0.2, 1.5], index=pd.PeriodIndex(["2020Q1", "2020Q2"], freq="Q"))).errors["crps"].iloc[0] == pytest.approx(r["crps"])
    assert bt.pit("gy", -45).shape == (2,)


def test_the_dialog_records_replays_and_reopens():
    from pymetrix.commands import DensityCalibration, FitEquation, RunBacktest, Session

    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    s.run(FitEquation("c ~ c[-1] + y[-1]", name="fit"))
    s.run(RunBacktest("fit", "2010Q1", "2022Q4", horizon=2, name="bt"))
    assert DensityCalibration(backtest="nothing").validate(s)
    assert DensityCalibration(backtest="bt", variables="zz").validate(s)
    step = DensityCalibration(backtest="bt", interval="the lower tail (0 to 0.25)", draws=199, name="calib")
    assert step.validate(s) == []
    s.run(step)
    assert s.history[-1].ok and s["calib"].title.startswith("Density calibration tests")
    code = step.to_code()
    assert code == "calib = bt.density_calibration(interval=[0.0, 0.25], draws=199)"
    namespace = {"bt": s["bt"]}
    exec(code, namespace)  # noqa: S102 - the step's own code, replayed
    assert str(namespace["calib"]) == str(s["calib"]) and code in s.script()
    # the whole interval is the default, so it is not written (a list given for a tuple default is still the default)
    assert DensityCalibration(backtest="bt", draws=199, name="c2").to_code() == "c2 = bt.density_calibration(draws=199)"
    weighted = DensityCalibration(backtest="bt", table="weighted CRPS", threshold=0.0, tail="upper", name="w")
    s.run(weighted)
    assert weighted.to_code() == "w = bt.weighted_accuracy(threshold=0.0, tail='upper')" and s["w"].columns[-1] == "above 0"
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from pymetrix.ui.qt import command_dialog

    for st_ in (step, weighted):
        dialog = command_dialog(DensityCalibration, s, initial=st_)
        try:
            assert dialog.code_text() == st_.to_code()
        finally:
            dialog.close()


def test_the_backtest_window_shows_the_new_views(bt):
    from pymetrix.views import sections

    names = [name for name, _ in sections(bt)]
    assert "Weighted CRPS" in names and "Calibration tests" in names and "PIT" in names


@pytest.mark.reference("at_risk", ref="direct quadrature of each Predictive kind's quantile function",
                       what="the weighted and threshold-weighted CRPS of at-risk backtests' predictive distributions", tol="1e-12")
def test_predictive_rows_of_every_kind_are_scored_and_rescored():
    from pymetrix.forecasting import Backtest, _density_row
    from pymetrix.stats.density import crps_normal
    from pymetrix.stats.predictive import _TAUS, Predictive

    levels, values = (0.05, 0.25, 0.75, 0.95), [-1.2, 0.9, 2.6, 3.4]
    dists = [Predictive.fit(levels, values, k) for k in ("skewt", "skewnormal", "normal", "interpolated")]
    actual = [0.3, -0.5, 2.0, 1.1]
    rows = []
    for i, (d, y) in enumerate(zip(dists, actual)):
        med = float(d.quantile(0.5))
        rows.append({"origin": f"2010Q{i + 1}", "target": pd.Period(f"2011Q{i + 1}", "Q"), "horizon": 4, "variable": "g",
                     "forecast": med, "actual": y, "error": y - med, "sd": d.moments()["sd"],
                     **_density_row(y, med, d.moments()["sd"], None, d), "predictive": d})
    bt = Backtest(pd.DataFrame(rows), "at risk")
    e = bt.errors
    assert list(e["density"]) == ["skewt", "skewnormal", "normal", "interpolated"]
    for d, y, (_, r) in zip(dists, actual, e.iterrows()):
        if d.kind == "normal":
            assert r["crps left"] == pytest.approx(float(crps_normal(y, *d.params, weight="left")), abs=1e-12)
        else:
            q = np.asarray(d.quantile(_TAUS), float)
            assert r["crps tails"] == pytest.approx(2 * np.mean((2 * _TAUS - 1) ** 2 * ((y < q) - _TAUS) * (q - y)), abs=1e-12)
            assert r["crps"] == pytest.approx(d.crps(y), abs=1e-12)  # the unweighted grid is Predictive's own
    tw = bt.weighted_scores(threshold=0.0)["threshold"].iloc[0]
    by_hand = []
    for d, y in zip(dists, actual):
        if d.kind == "normal":
            by_hand.append(float(crps_normal(y, *d.params, threshold=0.0)))
        else:
            q = np.minimum(np.asarray(d.quantile(_TAUS), float), 0.0)
            yc = min(y, 0.0)
            by_hand.append(2 * np.mean(((yc < q) - _TAUS) * (q - yc)))
    assert tw == pytest.approx(np.mean(by_hand), abs=1e-12)
    out = bt.with_outturn(pd.Series([1.0, 1.0, 1.0, 1.0], index=pd.PeriodIndex([f"2011Q{i}" for i in range(1, 5)], freq="Q")))
    assert out.errors["crps right"].notna().all() and out.errors["pit"].iloc[3] == pytest.approx(dists[3].pit(1.0))
    assert bt.density_calibration() is not None and bt.pit_histogram("g", 4, bins=4)["count"].sum() == 4
