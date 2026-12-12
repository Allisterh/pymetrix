"""The tF procedure of Lee, McCrary, Moreira and Porter (2022) for one endogenous regressor and one instrument
(estimation.weak_iv_robust): the critical-value function from the paper's construction against its table, its size,
and the interval on fits, as a function, in the summary and in LP-IV."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from pymetrix import GMM, IV, LIML, Dataset, Equation, tf_interval
from pymetrix.errors import SpecificationError
from pymetrix.estimation import Cluster
from pymetrix.estimation import weak_iv_robust as wr

# The 5% tF critical values c(F) of Lee, McCrary, Moreira and Porter (2022, Table 3) at sqrt(F) = 2.0, 2.1, ..., 10.3,
# as the R package ivDiag (Lal, Lockhart, Xu and Zu; R/tF.R, function tF) carries them: two decimals, rounded up (the
# conservative way), and 1.96 from sqrt(F) = 10.3 (F = 106.09, past the paper's 104.67) on.
PUBLISHED = [
    18.66, 9.74, 7.37, 6.18, 5.43, 4.92, 4.54, 4.25, 4.01, 3.82, 3.65, 3.51, 3.39, 3.29, 3.19, 3.11, 3.03,
    2.97, 2.91, 2.85, 2.80, 2.75, 2.71, 2.67, 2.63, 2.60, 2.57, 2.54, 2.51, 2.48, 2.46, 2.43, 2.41, 2.39, 2.37,
    2.35, 2.33, 2.32, 2.30, 2.29, 2.27, 2.26, 2.24, 2.23, 2.22, 2.21, 2.20, 2.19, 2.17, 2.16, 2.16, 2.15, 2.14,
    2.13, 2.12, 2.11, 2.10, 2.10, 2.09, 2.08, 2.08, 2.07, 2.06, 2.06, 2.05, 2.04, 2.04, 2.03, 2.03, 2.02, 2.02,
    2.01, 2.01, 2.00, 2.00, 1.99, 1.99, 1.99, 1.98, 1.98, 1.97, 1.97, 1.97, 1.96,
]
Z975 = wr.tf_critical(1e6)  # 1.96 (scipy's norm.isf(0.025))


@pytest.mark.reference("tf_interval", ref="Lee, McCrary, Moreira and Porter (2022), Table 3 (as in R ivDiag's tF) and text",
                       what="tF critical values c(F) at 5% from the paper's construction; the 104.67 threshold", tol="0.01 (table rounding)")
def test_the_critical_values_reproduce_the_published_table():
    for i, published in enumerate(PUBLISHED):
        F = (2.0 + i / 10) ** 2
        c = wr.tf_critical(F)
        assert c <= published + 1e-9 and published - c < 0.01, (F, c, published)  # the table rounds up, to 0.01
    # the landmarks the paper states: no finite value up to F = 1.96^2; 18.66 at F = 4; 3.43 at F = 10; 1.96 from 104.67
    assert wr.tf_threshold() == pytest.approx(104.67, abs=0.005)
    assert wr.tf_critical(3.84) == np.inf and wr.tf_critical(3.8416) < np.inf
    assert round(wr.tf_critical(4.0), 2) == 18.65 and wr.tf_factor(4.0) == pytest.approx(9.52, abs=0.005)
    assert round(wr.tf_critical(10.0), 2) == 3.43 and wr.tf_factor(10.0) == pytest.approx(1.75, abs=0.005)
    assert wr.tf_critical(104.6) > Z975 and wr.tf_critical(104.7) == Z975 == pytest.approx(1.959964) and wr.tf_factor(1e6) == 1.0
    assert [wr.tf_critical(F) for F in (4.0, 50.0)] == pytest.approx(list(wr._tf_critical_root(np.sqrt([4.0, 50.0]))))


def test_the_factor_falls_with_f_and_is_one_above_the_threshold():
    Fs = np.concatenate([np.linspace(3.85, 20, 400), np.linspace(20, 110, 400)])
    factors = np.array([wr.tf_factor(F) for F in Fs])
    assert np.all(np.diff(factors) <= 0) and np.all(factors >= 1)
    assert np.all(factors[Fs >= wr.tf_threshold()] == 1.0) and np.all(factors[Fs < wr.tf_threshold()] > 1.0)
    assert wr.tf_factor(0.5) == np.inf
    with pytest.raises(SpecificationError, match="5% level"):
        wr.tf_critical(10.0, alpha=0.01)
    with pytest.raises(SpecificationError, match="non-negative"):
        wr.tf_critical(-1.0)


def _rejection(f0: float, rho: float) -> float:
    """P(|t| > c(F)) under the null with one instrument: (t_AR, f) normal, unit variances, correlation rho, means
    (0, f0), and t^2 = t_AR^2 / (1 - 2 rho t_AR / f + t_AR^2 / f^2); exact in t_AR given f, quadrature over f."""
    f = np.linspace(f0 - 9, f0 + 9, 180001)
    w = np.exp(-0.5 * (f - f0) ** 2) / np.sqrt(2 * np.pi) * (f[1] - f[0])
    c = wr._tf_critical_root(np.abs(f))  # tf_critical, for an array of sqrt(F)
    finite = np.isfinite(c)
    f, w, c = f[finite], w[finite], c[finite]
    if rho == 1.0:  # t_AR = f - f0: |t| = |f (f - f0) / f0|
        return float(np.sum(w * (np.abs(f * (f - f0) / f0) > c)))
    # |t| > c  <=>  a t_AR^2 + b t_AR - c^2 > 0, a = 1 - c^2/f^2, b = 2 rho c^2 / f
    a, b = 1 - c * c / (f * f), 2 * rho * c * c / f
    disc = b * b + 4 * a * c * c
    root = np.sqrt(np.maximum(disc, 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        r1, r2 = (-b - root) / (2 * a), (-b + root) / (2 * a)
    lo, hi = np.minimum(r1, r2), np.maximum(r1, r2)
    mu, sd = rho * (f - f0), np.sqrt(1 - rho * rho)
    inside = ndtr((hi - mu) / sd) - ndtr((lo - mu) / sd)
    p = np.where(a > 0, np.where(disc > 0, 1 - inside, 1.0), np.where(disc > 0, inside, 0.0))
    return float(np.sum(w * p))


@pytest.mark.reference("tf_interval", ref="Lee, McCrary, Moreira and Porter (2022), the construction of c(F)",
                       what="tF rejects 5% at |rho| = 1 for every f0, and no more for |rho| < 1", tol="2e-4")
def test_the_construction_has_size_five_percent():
    """c(F) is built to reject exactly 5% at the worst case |rho| = 1 for every first-stage strength f0 (up to the
    threshold, where 1.96 takes over); with |rho| < 1 it rejects less."""
    for f0 in (0.3, 1.0, 2.0, 4.0, 7.0):
        assert _rejection(f0, 1.0) == pytest.approx(0.05, abs=2e-4), f0
    for f0 in (1.0, 3.0, 9.0, 15.0):
        assert _rejection(f0, 1.0) <= 0.0502
        for rho in (0.0, 0.5, 0.9):
            assert _rejection(f0, rho) <= 0.0502, (f0, rho)


def _cross(n=600, pi=0.15, seed=5, rho=0.8, beta=1.0, het=False):
    rng = np.random.default_rng(seed)
    z, w, v = rng.normal(size=(3, n))
    u = rho * v + np.sqrt(1 - rho**2) * rng.normal(size=n) * ((0.5 + np.abs(z)) if het else 1.0)
    x = pi * z + 0.4 * w + v
    y = 0.5 + beta * x + 0.3 * w + u
    g = np.repeat(np.arange(n // 10), 10)
    frame = pd.DataFrame({"y": y, "x": x, "w": w, "z": z, "z2": rng.normal(size=n), "g": g},
                         index=pd.period_range("1900Q1", periods=n, freq="Q"))
    return Dataset.from_frame(frame)


EQ = Equation("y ~ x + w")


@pytest.mark.parametrize("cov", ["classic", "white", "hc0", "cluster", "hac"])
def test_the_interval_is_the_fits_2sls_with_its_covariance(cov):
    """The estimate and standard error are the IV fit's own; the F is the first-stage F with the same covariance (the
    effective F with one instrument under a robust one); the interval is estimate +- c(F) se and holds the usual one."""
    data = _cross(het=True)
    kw = {"cov": Cluster("g") if cov == "cluster" else cov, **({"hac_lags": 4} if cov == "hac" else {})}
    fit = EQ.fit(data, method=IV(endog=["x"], instruments=["z"], **kw))
    tf = fit.tf_interval()
    i = list(fit.params.names).index("x")
    assert tf.estimate == pytest.approx(float(fit.params.values[i]), rel=1e-10)
    assert tf.std_error == pytest.approx(float(np.sqrt(fit.params.cov[i, i])), rel=1e-10)
    F = fit.extra["first_stage_F"]["x"] if cov == "classic" else fit.extra["effective_first_stage_F"]["x"]
    assert tf.F == pytest.approx(F, rel=1e-9)
    assert tf.critical == pytest.approx(wr.tf_critical(F), rel=1e-12) and tf.factor == pytest.approx(tf.critical / Z975)
    assert tf.interval == pytest.approx((tf.estimate - tf.critical * tf.std_error, tf.estimate + tf.critical * tf.std_error))
    assert tf.interval[0] <= tf.usual[0] and tf.usual[1] <= tf.interval[1]  # nests the plain 2SLS interval
    standalone = tf_interval(EQ, data, "x", ["z"], cov=kw["cov"], hac_lags=kw.get("hac_lags"))
    assert standalone.interval == pytest.approx(tf.interval, rel=1e-10)
    assert tf.rejects == (abs(tf.estimate / tf.std_error) > tf.critical)


def test_weak_strong_and_hopeless_first_stages_are_said():
    weak = EQ.fit(_cross(pi=0.12, seed=7), method=IV(endog=["x"], instruments=["z"])).tf_interval(value=1.0)
    assert 3.84 < weak.F < 104.67 and weak.factor > 1 and weak.bounded and not weak.above_threshold
    assert "multiplied by" in weak.reading() and f"{weak.factor:.3f}" in weak.reading()
    strong = EQ.fit(_cross(pi=1.0, seed=7), method=IV(endog=["x"], instruments=["z"])).tf_interval()
    assert strong.F > 104.67 and strong.factor == 1.0 and strong.interval == pytest.approx(strong.usual, rel=1e-12)
    assert strong.above_threshold and "factor is 1" in strong.reading() and "valid as it is" in strong.reading()
    none = EQ.fit(_cross(pi=0.0, seed=3), method=IV(endog=["x"], instruments=["z"])).tf_interval()
    assert none.F <= 3.84 and none.interval == (-np.inf, np.inf) and not none.rejects and "whole line" in none.text()
    table = weak.table()
    assert table.index[4] == "adjustment factor" and table.rows[4][0] == pytest.approx(weak.factor)
    assert any("as the procedure requires" in note for note in table.notes)


def test_the_summary_and_the_robust_result_carry_it():
    data = _cross(pi=0.12, seed=7)
    fit = EQ.fit(data, method=IV(endog=["x"], instruments=["z"], cov="white"))
    robust = fit.weak_iv_robust()
    assert robust.tf is not None and robust.tf.interval == fit.tf_interval().interval
    notes = fit.summary().notes
    line = next(n for n in notes if n.startswith("  tF interval (Lee, McCrary, Moreira and Porter) for x: "))
    assert "first-stage F" in line and "tf_interval" in notes[0] and notes[0].startswith("Weak instruments: ")
    assert any(r[0] == "tF (Lee, McCrary, Moreira and Porter)" for r in
               [[i, *row] for i, row in zip(robust.table().index, robust.table().rows)])
    assert fit.weak_iv_robust(alpha=0.1).tf is None  # 5% only
    assert any("95% level only" in n for n in fit.weak_iv_robust(alpha=0.1).table().notes)
    # GMM, just identified, is 2SLS: the same estimate and F (with its own White covariance)
    gmm = EQ.fit(data, method=GMM(instruments=["w", "z"])).tf_interval()
    assert gmm.estimate == pytest.approx(robust.tf.estimate, rel=1e-8) and gmm.F == pytest.approx(robust.tf.F, rel=1e-8)


def test_liml_just_identified_gives_the_same_interval():
    pytest.importorskip("linearmodels")
    data = _cross(pi=0.12, seed=7)
    iv = EQ.fit(data, method=IV(endog=["x"], instruments=["z"], cov="white")).tf_interval()
    liml = EQ.fit(data, method=LIML(endog=["x"], instruments=["z"], cov="white")).tf_interval()
    assert liml.interval == pytest.approx(iv.interval, rel=1e-8)


def test_several_instruments_or_endogenous_regressors_are_refused():
    data = _cross()
    over = EQ.fit(data, method=IV(endog=["x"], instruments=["z", "z2"]))
    with pytest.raises(SpecificationError, match="one excluded instrument; there are 2"):
        over.tf_interval()
    assert over.weak_iv_robust().tf is None
    assert any("one instrument only" in n for n in over.weak_iv_robust().table().notes)
    with pytest.raises(SpecificationError, match="one excluded instrument, not 2"):
        tf_interval(EQ, data, "x", ["z", "z2"])
    rng = np.random.default_rng(1)
    f = pd.DataFrame(rng.normal(size=(300, 4)), columns=["x1", "x2", "z1", "z2"])
    f["y"] = f["x1"] + f["x2"] + rng.normal(size=300)
    f["id"] = range(300)
    two = Equation("y ~ x1 + x2").fit(Dataset.from_frame(f, entity="id"), method=IV(endog=["x1", "x2"], instruments=["z1", "z2"]))
    with pytest.raises(SpecificationError, match="tF procedure is for one endogenous regressor; this fit has 2"):
        two.tf_interval()
    with pytest.raises(SpecificationError, match="5% level"):
        EQ.fit(data, method=IV(endog=["x"], instruments=["z"])).tf_interval(alpha=0.01)
    with pytest.raises(SpecificationError, match="HC3"):
        tf_interval(EQ, data, "x", ["z"], cov="hc3")


def test_lp_iv_gives_the_tf_interval_by_horizon():
    from pymetrix import LocalProjection

    rng = np.random.default_rng(2)
    T = 400
    z = rng.normal(size=T)
    e = rng.normal(size=T)
    x = 0.6 * z + e + rng.normal(size=T)
    y = np.zeros(T)
    for t in range(1, T):
        y[t] = 0.5 * y[t - 1] + 0.8 * x[t] + 0.5 * e[t] + rng.normal()
    data = Dataset.from_frame(pd.DataFrame({"y": y, "x": x, "z": z}, index=pd.period_range("1920Q1", periods=T, freq="Q")))
    lp = LocalProjection("y", "x", horizons=2, lags=1, instruments=["z"], scale=2.0).fit(data)
    table = lp.weak_iv_robust(coverage=0.95)
    assert table.columns[-2:] == ["tF interval (95%)", "tF factor"]
    for h in range(3):
        tf = lp.fits[f"h={h}"].tf_interval()
        assert table.rows[h][-1] == pytest.approx(tf.factor)
        lo, hi = (2 * v for v in tf.interval)
        assert table.rows[h][-2] == f"[{lo:.4g}, {hi:.4g}]"
