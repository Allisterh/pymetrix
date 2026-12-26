"""Calibration of density forecasts, and scores that weight the tails: what a set of PITs says about the densities.

A density forecast is calibrated when its probability integral transforms (PITs, the predictive probability of a
value at or below the outcome) are uniform on (0, 1); one-step PITs are also independent, h-step ones are correlated
up to h - 1 lags even when the model is right. The tools here:

- ``pit_histogram``: the PITs binned, with a band for each bin that a calibrated forecast's histogram falls inside
  with probability ``coverage`` (binomial for one step; from the long-run variance of each bin's indicator for h > 1);
- ``pit_uniformity``: Pearson's chi-squared test on the bins and the Kolmogorov-Smirnov and Cramér-von Mises tests of
  uniformity (SciPy's, for independent PITs: one step ahead);
- ``knuppel``: Knüppel's (2015) test of the raw moments of the standardised PITs against their values under
  uniformity, with a long-run covariance so that it holds for h-step forecasts;
- ``rossi_sekhposyan``: Rossi and Sekhposyan's (2019) Kolmogorov-Smirnov and Cramér-von Mises tests of correct
  calibration over the unit interval or a part of it (a tail), with their asymptotic critical values one step ahead
  and a block multiplier bootstrap of them for h-step forecasts or a part of the interval;
- weighted CRPS (Gneiting and Ranjan 2011): ``crps_quantiles`` scores a density given by its quantile function with
  quantile weights (``"left"``, ``"right"``, ``"centre"``, ``"tails"``) or with a threshold weight (``threshold`` and
  ``tail``: only outcomes below, or above, the threshold count). ``crps_normal``, ``crps_sample`` and
  ``crps_mixture`` in ``pymetrix.stats.density`` take the same ``weight``, ``threshold`` and ``tail``.

The quantile-weighted CRPS is 2 int_0^1 QS_tau(F^-1(tau), y) w(tau) dtau, with the quantile score
QS_tau(q, y) = (1{y < q} - tau)(q - y) and w one of 1 (the CRPS itself), (1 - tau)^2 (left tail), tau^2 (right
tail), tau (1 - tau) (centre) and (2 tau - 1)^2 (both tails). The threshold-weighted CRPS is
int (F(z) - 1{y <= z})^2 u(z) dz with u(z) = 1{z <= threshold} (lower tail) or 1{z >= threshold} (upper tail): the
CRPS of the forecast and outcome both censored at the threshold. Each is in the units of the outcome; lower is better.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from pymetrix._lazy import stats as sps

from .._random import generator as make_rng
from ..errors import SpecificationError

__all__ = ["CRPS_WEIGHTS", "crps_quantiles", "knuppel", "pit_histogram", "pit_uniformity", "rossi_sekhposyan"]

#: quantile weight functions w(tau) as polynomial coefficients (constant first), by name (Gneiting and Ranjan 2011)
CRPS_WEIGHTS: dict[str, tuple[float, ...]] = {
    "uniform": (1.0,),
    "left": (1.0, -2.0, 1.0),     # (1 - tau)^2
    "right": (0.0, 0.0, 1.0),     # tau^2
    "centre": (0.0, 1.0, -1.0),   # tau (1 - tau)
    "tails": (1.0, -4.0, 4.0),    # (2 tau - 1)^2
}
_WEIGHT_TEXT = {"uniform": "1 (the CRPS)", "left": "(1 - tau)^2, the lower tail", "right": "tau^2, the upper tail",
                "centre": "tau (1 - tau), the centre", "tails": "(2 tau - 1)^2, both tails"}
_TAILS = ("lower", "upper")

# asymptotic critical values of the Kolmogorov-Smirnov sup |B(r)| and Cramér-von Mises int B(r)^2 dr statistics of a
# Brownian bridge B on the whole unit interval (Kolmogorov's distribution; Anderson and Darling 1952), as Rossi and
# Sekhposyan (2019) use them one step ahead; the tests check them against SciPy's distributions
_KS_CRITICAL = {"10%": 1.22385, "5%": 1.35810, "1%": 1.62762}
_CVM_CRITICAL = {"10%": 0.34730, "5%": 0.46136, "1%": 0.74346}


def _weight(weight: str | None) -> np.ndarray:
    key = "uniform" if weight is None else str(weight)
    if key == "center":
        key = "centre"
    if key not in CRPS_WEIGHTS:
        raise SpecificationError(f"weight must be one of {', '.join(repr(k) for k in CRPS_WEIGHTS)} (or None for the CRPS)")
    return np.asarray(CRPS_WEIGHTS[key], float)


def weight_text(weight: str | None) -> str:
    """What a quantile weight is, for a table's notes."""
    return _WEIGHT_TEXT["centre" if weight == "center" else (weight or "uniform")]


def _tail(tail: str) -> str:
    if tail not in _TAILS:
        raise SpecificationError("tail must be 'lower' or 'upper'")
    return tail


def check_weighting(weight: str | None, threshold: float | None, tail: str = "lower") -> None:
    """Refuse a quantile weight and a threshold together, an unknown weight or tail, and a threshold that is not a number."""
    if weight is not None and threshold is not None:
        raise SpecificationError("give a quantile weight or a threshold, not both")
    _weight(weight)
    _tail(tail)
    if threshold is not None and not np.isfinite(float(threshold)):
        raise SpecificationError("the threshold must be a finite number")


def chain(x: Any, threshold: float, tail: str) -> np.ndarray:
    """The chaining function of a threshold weight: min(x, threshold) for the lower tail, max for the upper."""
    x = np.asarray(x, float)
    return np.minimum(x, float(threshold)) if _tail(tail) == "lower" else np.maximum(x, float(threshold))


def _antiderivatives(coef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients of W0(t) = int_0^t w and W1(t) = int_0^t s w(s) ds, for w = sum_k coef[k] t^k."""
    k = np.arange(len(coef))
    w0 = np.zeros(len(coef) + 1)
    w0[1:] = coef / (k + 1)
    w1 = np.zeros(len(coef) + 2)
    w1[2:] = coef / (k + 2)
    return w0, w1


def qw_crps_sorted(y: float, x: np.ndarray, weight: str | None) -> float:
    """The quantile-weighted CRPS of the empirical distribution of the sorted draws ``x`` at ``y``, exactly: its
    quantile function is x_(i) on ((i - 1)/n, i/n], over which the weight's integrals are polynomials."""
    n = len(x)
    w0, w1 = _antiderivatives(_weight(weight))
    t = np.arange(n + 1) / n
    a0 = np.diff(np.polynomial.polynomial.polyval(t, w0))
    a1 = np.diff(np.polynomial.polynomial.polyval(t, w1))
    return float(2 * np.sum((x - y) * ((y < x) * a0 - a1)))


def crps_quantiles(y: Any, quantiles: Any, levels: Any = None, weight: str | None = None, threshold: float | None = None,
                   tail: str = "lower") -> float:
    """The CRPS of a density given by its quantiles, weighted: 2 int_0^1 QS_tau(Q(tau), y) w(tau) dtau by the midpoint
    rule over ``levels`` (equally spaced midpoints, (i + 0.5) / n; default: those of ``quantiles``' length).

    ``weight`` is a quantile weight (``"left"``, ``"right"``, ``"centre"``, ``"tails"``, or None for the CRPS);
    ``threshold`` with ``tail`` (``"lower"`` or ``"upper"``) is a threshold weight instead: the forecast's quantiles and
    the outcome are both censored at it (min, or max), which gives int (F(z) - 1{y <= z})^2 dz over the tail alone."""
    check_weighting(weight, threshold, tail)
    q = np.asarray(quantiles, float).ravel()
    tau = (np.arange(len(q)) + 0.5) / len(q) if levels is None else np.asarray(levels, float).ravel()
    if tau.shape != q.shape:
        raise SpecificationError("give one quantile for each level")
    y = float(y)
    if threshold is not None:
        q, y = chain(q, threshold, tail), float(chain(y, threshold, tail))
    w = np.polynomial.polynomial.polyval(tau, _weight(weight))
    return float(2 * np.mean(w * ((y < q) - tau) * (q - y)))


_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(96)


def _gauss(lo: np.ndarray, hi: np.ndarray, f: Callable[[np.ndarray], np.ndarray], panels: int = 1) -> np.ndarray:
    """int_lo^hi f by Gauss-Legendre on ``panels`` equal panels (lo, hi: arrays of the same shape; f is vectorised over
    a trailing axis of nodes)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    total = np.zeros(np.broadcast(lo, hi).shape)
    width = (hi - lo) / panels
    for p in range(panels):
        a = lo + p * width
        half = width / 2
        z = (a + half)[..., None] + half[..., None] * _NODES
        total = total + half * np.sum(_GL_WEIGHTS * f(z), axis=-1)
    return total


def qw_crps_normal(y: Any, mean: Any, sd: Any, weight: str | None) -> np.ndarray:
    """The quantile-weighted CRPS of N(mean, sd^2) at y: with tau = Phi(z), 2 int (1{y <= m + s z} - Phi(z)) (m + s z - y)
    w(Phi(z)) phi(z) dz, by Gauss-Legendre on either side of the outcome over z in (-12, 12)."""
    coef = _weight(weight)
    y, m, s = np.broadcast_arrays(*(np.asarray(a, float) for a in (y, mean, sd)))
    zy = (y - m) / s
    z0 = np.clip(zy, -12.0, 12.0)  # where the range is split; the integrand keeps the outcome itself, however far out

    def f(z: np.ndarray) -> np.ndarray:
        u = sps.norm.cdf(z)
        return ((z >= zy[..., None]) - u) * (z - zy[..., None]) * np.polynomial.polynomial.polyval(u, coef) * sps.norm.pdf(z)

    lo, hi = np.full(z0.shape, -12.0), np.full(z0.shape, 12.0)
    return 2 * s * (_gauss(lo, z0, f, 2) + _gauss(z0, hi, f, 2))


def tw_crps_normal(y: Any, mean: Any, sd: Any, threshold: float, tail: str) -> np.ndarray:
    """The threshold-weighted CRPS of N(mean, sd^2) at y in closed form: for the lower tail,
    int_-inf^r (F - 1{y <= z})^2 dz = s [S2(c) - 2 (S1(c) - S1(b))] + (r - a), with a = min(y, r), c = (r - m)/s,
    b = (a - m)/s, S1(t) = t Phi(t) + phi(t) and S2(t) = t Phi(t)^2 + 2 Phi(t) phi(t) - Phi(sqrt(2) t) / sqrt(pi) (the
    antiderivatives of Phi and Phi^2). The upper tail is the lower tail of -y, -mean and -threshold."""
    y, m, s = np.broadcast_arrays(*(np.asarray(a, float) for a in (y, mean, sd)))
    r = float(threshold)
    if _tail(tail) == "upper":
        y, m, r = -y, -m, -r
    a = np.minimum(y, r)
    c, b = (r - m) / s, (a - m) / s

    def s1(t: np.ndarray) -> np.ndarray:
        return t * sps.norm.cdf(t) + sps.norm.pdf(t)

    def s2(t: np.ndarray) -> np.ndarray:
        p = sps.norm.cdf(t)
        return t * p**2 + 2 * p * sps.norm.pdf(t) - sps.norm.cdf(np.sqrt(2) * t) / np.sqrt(np.pi)

    return s * (s2(c) - 2 * (s1(c) - s1(b))) + (r - a)


def qw_crps_mixture(y: float, w: np.ndarray, m: np.ndarray, s: np.ndarray, weight: str | None) -> float:
    """The quantile-weighted CRPS of a mixture of normals: 2 int (1{y <= z} - F(z)) (z - y) w(F(z)) f(z) dz."""
    coef = _weight(weight)
    lo, hi = float(np.min(m - 12 * s)), float(np.max(m + 12 * s))

    def f(z: np.ndarray) -> np.ndarray:
        u = np.sum(w[:, None] * sps.norm.cdf(z[None, :], m[:, None], s[:, None]), axis=0)
        d = np.sum(w[:, None] * sps.norm.pdf(z[None, :], m[:, None], s[:, None]), axis=0)
        return ((z >= y) - u) * (z - y) * np.polynomial.polynomial.polyval(u, coef) * d

    def piece(a: float, b: float) -> float:
        if b <= a:
            return 0.0
        return float(_gauss(np.array([a]), np.array([b]), lambda z: f(z.ravel()).reshape(z.shape), 24)[0])

    yc = min(max(float(y), lo), hi)
    return 2 * (piece(lo, yc) + piece(yc, hi))


def tw_crps_mixture(y: float, w: np.ndarray, m: np.ndarray, s: np.ndarray, threshold: float, tail: str) -> float:
    """The threshold-weighted CRPS of a mixture of normals: int over the tail of (F(z) - 1{y <= z})^2 dz, by
    Gauss-Legendre on either side of the outcome (the upper tail as the lower tail of the reflection)."""
    r, y = float(threshold), float(y)
    if _tail(tail) == "upper":
        m, y, r = -m, -y, -r
    lo = min(float(np.min(m - 12 * s)), y, r)

    def f(z: np.ndarray) -> np.ndarray:
        u = np.sum(w[:, None] * sps.norm.cdf(z.ravel()[None, :], m[:, None], s[:, None]), axis=0).reshape(z.shape)
        return (u - (z >= y)) ** 2

    def piece(a: float, b: float) -> float:
        return 0.0 if b <= a else float(_gauss(np.array([a]), np.array([b]), f, 24)[0])

    a = min(y, r)
    return piece(lo, a) + piece(a, r)


# ---------------------------------------------------------------------------------------------------------------------
# the PITs


def _pits(pit: Any, least: int, what: str) -> np.ndarray:
    u = np.asarray(pit, float).ravel()
    u = u[np.isfinite(u)]
    if np.any((u < 0) | (u > 1)):
        raise SpecificationError("PITs must lie between 0 and 1")
    if len(u) < least:
        raise SpecificationError(f"{what} needs at least {least} PITs")
    return u


def _horizon(horizon: int) -> int:
    h = int(horizon)
    if h < 1:
        raise SpecificationError("the horizon must be at least 1")
    return h


def default_lags(n: int, horizon: int) -> int:
    """The Bartlett kernel's lags for h-step PITs: none one step ahead (independent under the null), else the larger of
    h - 1 and Newey and West's rule, floor(4 (n / 100)^(2/9))."""
    return 0 if horizon <= 1 else max(horizon - 1, int(np.floor(4 * (n / 100) ** (2 / 9))))


def long_run_covariance(d: np.ndarray, lags: int, centre: np.ndarray | None = None) -> np.ndarray:
    """Newey-West (Bartlett kernel) long-run covariance of the rows of ``d`` (n x k), about ``centre`` (default: their
    mean): Gamma_0 + sum_(j=1..lags) (1 - j / (lags + 1)) (Gamma_j + Gamma_j'), each Gamma_j divided by n."""
    d = np.asarray(d, float)
    if d.ndim == 1:
        d = d[:, None]
    e = d - (d.mean(axis=0) if centre is None else np.asarray(centre, float))
    n = len(e)
    omega = e.T @ e / n
    for j in range(1, int(lags) + 1):
        g = e[j:].T @ e[:-j] / n
        omega = omega + (1 - j / (lags + 1)) * (g + g.T)
    return omega


def pit_histogram(pit: Any, bins: int = 10, coverage: float = 0.9, horizon: int = 1, lags: int | None = None) -> pd.DataFrame:
    """The PITs in ``bins`` equal bins: each bin's count, share and height as a density (1 for every bin when the
    densities are calibrated), and a band for the height that a calibrated forecast's falls inside with probability
    ``coverage`` (pointwise: about one bin in ten falls outside a 90% band by chance). One step ahead the band is from
    the binomial distribution of a bin's count (n, 1 / bins); for ``horizon`` h > 1, from the normal with the long-run
    variance of the bin's indicator about 1 / bins (Bartlett kernel, ``lags`` as ``default_lags``), since h-step PITs
    are correlated."""
    from .._api import check_coverage

    check_coverage(coverage)
    k = int(bins)
    if k < 2:
        raise SpecificationError("give at least two bins")
    h = _horizon(horizon)
    u = _pits(pit, 2, "a PIT histogram")
    n = len(u)
    edges = np.linspace(0, 1, k + 1)
    which = np.minimum((u * k).astype(int), k - 1)
    counts = np.bincount(which, minlength=k)
    p0 = 1 / k
    tail = (1 - coverage) / 2
    if h == 1:
        lo = np.full(k, sps.binom.ppf(tail, n, p0) / n * k)
        hi = np.full(k, sps.binom.ppf(1 - tail, n, p0) / n * k)
        how = "binomial"
    else:
        L = default_lags(n, h) if lags is None else int(lags)
        ind = (which[:, None] == np.arange(k)[None, :]).astype(float)
        var = np.diag(long_run_covariance(ind, L, centre=np.full(k, p0)))
        half = sps.norm.ppf(1 - tail) * np.sqrt(var / n) * k
        lo, hi = np.maximum(1 - half, 0.0), 1 + half
        how = f"long-run variance, {L} lags"
    frame = pd.DataFrame({"from": edges[:-1], "to": edges[1:], "count": counts, "share": counts / n,
                          "height": counts / n * k, "band low": lo, "band high": hi})
    frame.index = pd.Index(np.round((edges[:-1] + edges[1:]) / 2, 6), name="bin")
    frame.attrs.update({"n": n, "coverage": float(coverage), "band": how, "horizon": h})
    return frame


def pit_uniformity(pit: Any, bins: int = 10) -> Any:
    """Tests that the PITs are uniform, as independent draws (one-step forecasts): Pearson's chi-squared on ``bins``
    equal bins (bins - 1 degrees of freedom), Kolmogorov-Smirnov (exact p-value) and Cramér-von Mises (SciPy's
    ``chisquare``, ``kstest`` and ``cramervonmises``). A ``Table`` of statistic, degrees of freedom and p-value."""
    from scipy import stats as st

    from ..output import Table

    k = int(bins)
    if k < 2:
        raise SpecificationError("give at least two bins")
    u = _pits(pit, 5, "a test of uniformity")
    counts = np.bincount(np.minimum((u * k).astype(int), k - 1), minlength=k)
    chi = st.chisquare(counts)
    ks = st.kstest(u, "uniform")
    cvm = st.cramervonmises(u, "uniform")
    rows = [["chi-squared", float(chi.statistic), k - 1, float(chi.pvalue)],
            ["Kolmogorov-Smirnov", float(ks.statistic), None, float(ks.pvalue)],
            ["Cramér-von Mises", float(cvm.statistic), None, float(cvm.pvalue)]]
    return Table(["test", "statistic", "df", "p-value"], rows, title=f"Uniformity of the PITs ({len(u)} forecasts)",
                 notes=("Null: the PITs are uniform on (0, 1). Each test takes them as independent, which they are for one-step "
                        "forecasts only; beyond one step use Knüppel's or Rossi and Sekhposyan's test.",
                        f"Chi-squared on {k} equal bins; Kolmogorov-Smirnov D with its exact p-value; Cramér-von Mises "
                        "n int (F_n - u)^2 du (SciPy)."))


_KNUPPEL_NULL = {"normal": (0.0, 1.0, 0.0, 3.0, 0.0, 15.0), "uniform": (0.0, 1.0, 0.0, 9.0 / 5.0, 0.0, 27.0 / 7.0)}


def knuppel(pit: Any, moments: Sequence[int] = (1, 2, 3, 4), transform: str = "uniform", horizon: int = 1,
            lags: int | None = None) -> Any:
    """Knüppel's (2015) raw-moments test of calibration: the first ``moments`` of the standardised PITs against their
    values under the null, with a long-run covariance, so that it holds for h-step forecasts.

    The PITs are standardised by ``transform``: ``"normal"``, z = Phi^-1(PIT) (raw moments 0, 1, 0, 3 under the
    null), or ``"uniform"``, z = sqrt(12) (PIT - 1/2) (0, 1, 0, 9/5). With d_t the deviations of z_t^j from those
    values, the statistic is n d' Omega^-1 d, chi-squared with as many degrees of freedom as moments, where d is the
    mean of d_t and Omega the long-run covariance of d_t about zero (the null imposed) with Bartlett weights over
    ``lags`` lags (default: none one step ahead, 2h for h-step forecasts). PITs of exactly 0 or 1 are taken as 1e-10
    from the edge.

    In pymetrix's Monte Carlo (MA(h - 1) PITs, 5% tests: ``tests/test_density_calibration.py``) four moments reject
    about 11% of calibrated one-step forecasts at n = 52 and 8% at n = 100; at h = 4, 0-5% at n = 52 to 100 and 9% at
    n = 200. Moments (1, 2) are steadier in short samples."""
    from .base import TestResult

    if transform not in _KNUPPEL_NULL:
        raise SpecificationError("transform must be 'normal' or 'uniform'")
    js = sorted({int(j) for j in moments})
    if not js or js[0] < 1 or js[-1] > 6:
        raise SpecificationError("moments are powers from 1 to 6, such as (1, 2) or (1, 2, 3, 4)")
    h = _horizon(horizon)
    u = _pits(pit, max(10, 2 * len(js) + 2), "Knüppel's test")
    n = len(u)
    if transform == "normal":
        z = sps.norm.ppf(np.clip(u, 1e-10, 1 - 1e-10))
    else:
        z = np.sqrt(12) * (u - 0.5)
    null = np.array([_KNUPPEL_NULL[transform][j - 1] for j in js])
    d = np.column_stack([z**j for j in js]) - null
    L = (0 if h == 1 else 2 * h) if lags is None else int(lags)
    omega = long_run_covariance(d, L, centre=np.zeros(len(js)))  # about the null's moments: imposing it steadies the size
    dbar = d.mean(axis=0)
    try:
        stat = float(n * dbar @ np.linalg.solve(omega, dbar))
    except np.linalg.LinAlgError as exc:
        raise SpecificationError("Knüppel's test: the moments' covariance is singular (too few distinct PITs)") from exc
    df = len(js)
    return TestResult("Knüppel raw moments", f"the PITs are calibrated: the first raw moments of the {transform}-standardised "
                      "PITs equal their values under uniformity", stat, df, float(sps.chi2.sf(stat, df)), "chi2",
                      details={"moments": ", ".join(str(j) for j in js), "transform": transform,
                               **{f"moment {j}": float(np.mean(z**j)) for j in js},
                               **{f"moment {j} under the null": float(v) for j, v in zip(js, null, strict=True)},
                               "horizon": h, "lags": L, "observations": n})


def _rs_grid(u: np.ndarray, a: float, b: float) -> np.ndarray:
    """Where the empirical CDF's steps start inside [a, b]: a, and each PIT in (a, b]."""
    inside = np.sort(u[(u > a) & (u <= b)])
    return np.concatenate([[a], inside])


def _rs_statistics(u: np.ndarray, a: float, b: float) -> tuple[float, float]:
    """Rossi and Sekhposyan's K = sup_(a<=r<=b) |Psi(r)| and C = int_a^b Psi(r)^2 dr, Psi(r) = n^-1/2 sum (1{u <= r} - r),
    exactly: F_n is constant between its steps, so the sup is at a piece's ends and the integral is of a quadratic."""
    n = len(u)
    s = np.sort(u)
    starts = _rs_grid(u, a, b)
    ends = np.concatenate([starts[1:], [b]])
    level = np.searchsorted(s, starts, side="right") / n  # F_n on each piece [start, end)
    ks = float(np.sqrt(n) * np.max(np.maximum(np.abs(level - starts), np.abs(level - ends))))
    cvm = float(n * np.sum(((ends - level) ** 3 - (starts - level) ** 3) / 3))
    return ks, cvm


def _cvm_sf(x: float) -> float:
    """P(int B^2 > x) for a Brownian bridge B: SciPy's limit of the Cramér-von Mises statistic (its private
    ``_cdf_cvm_inf``), or, where SciPy lacks it, its finite-n helper at n = 10^9."""
    try:
        from scipy.stats._hypotests import _cdf_cvm_inf

        return float(np.clip(1 - _cdf_cvm_inf(x), 0.0, 1.0))
    except ImportError:  # pragma: no cover - SciPy versions without the helper
        from scipy.stats import _hypotests

        return float(np.clip(1 - _hypotests._cdf_cvm(x, 10**9), 0.0, 1.0))


def rossi_sekhposyan(pit: Any, horizon: int = 1, statistic: str = "ks", interval: tuple[float, float] = (0.0, 1.0),
                     critical_values: str = "auto", draws: int = 999, block: int | None = None, seed: int = 0) -> Any:
    """Rossi and Sekhposyan's (2019) test of correct calibration: is the empirical distribution of the PITs that of a
    uniform, over the unit interval or the part of it in ``interval`` (such as (0, 0.25), the lower tail)?

    With Psi(r) = n^-1/2 sum_t (1{PIT_t <= r} - r), ``statistic`` ``"ks"`` is Kolmogorov-Smirnov's sup |Psi(r)| and
    ``"cvm"`` Cramér-von Mises' int Psi(r)^2 dr, over r in ``interval``; both are computed exactly from the steps of the
    empirical CDF (over the whole interval they are sqrt(n) times SciPy's ``kstest`` D and SciPy's ``cramervonmises``
    statistic). ``critical_values``: ``"asymptotic"``, those of a Brownian bridge on the whole interval (Kolmogorov's
    distribution and Anderson and Darling's), valid for one-step forecasts over (0, 1); ``"bootstrap"``, a block
    multiplier bootstrap: Psi*(r) = n^-1/2 sum_j eta_j l^-1/2 sum_(t=j..j+l-1) (1{PIT_t <= r} - F_n(r)) with
    eta_j ~ N(0, 1) over the n - l + 1 overlapping blocks of length l (``block``; default 1 one step ahead, else the
    larger of h and n^(1/3)), ``draws`` times from ``seed``, which allows for the correlation of h-step PITs and for a
    part of the interval; ``"auto"`` the first for one-step forecasts over (0, 1), else the second. The p-value is the
    statistic's under the same distribution. In pymetrix's Monte Carlo the bootstrap rejects 10-16% of calibrated
    4-step forecasts at 5% with 52 to 200 PITs (about right one step ahead): read a p-value near 0.05 beyond one step as
    weak evidence."""
    from .base import TestResult

    if statistic not in ("ks", "cvm"):
        raise SpecificationError("statistic must be 'ks' (Kolmogorov-Smirnov) or 'cvm' (Cramér-von Mises)")
    if critical_values not in ("auto", "asymptotic", "bootstrap"):
        raise SpecificationError("critical_values must be 'auto', 'asymptotic' or 'bootstrap'")
    a, b = (float(x) for x in interval)
    if not 0 <= a < b <= 1:
        raise SpecificationError("the interval must be (a, b) with 0 <= a < b <= 1")
    h = _horizon(horizon)
    u = _pits(pit, 10, "Rossi and Sekhposyan's test")
    n = len(u)
    whole = a == 0 and b == 1
    how = critical_values if critical_values != "auto" else ("asymptotic" if h == 1 and whole else "bootstrap")
    if how == "asymptotic" and not whole:
        raise SpecificationError("asymptotic critical values are for the whole unit interval: use the bootstrap for a part of it")
    ks, cvm = _rs_statistics(u, a, b)
    stat = ks if statistic == "ks" else cvm
    details: dict[str, Any] = {"interval": f"[{a:g}, {b:g}]", "horizon": h, "observations": n}
    if how == "asymptotic":
        crit = dict(_KS_CRITICAL if statistic == "ks" else _CVM_CRITICAL)
        if statistic == "ks":
            p = float(sps.kstwobign.sf(stat))
        else:
            p = _cvm_sf(stat)
        details["critical values from"] = "the asymptotic distribution (one step ahead, whole interval)"
    else:
        l_ = (1 if h == 1 else max(h, int(round(n ** (1 / 3))))) if block is None else int(block)
        if not 1 <= l_ <= n // 2:
            raise SpecificationError(f"the block length must be between 1 and {n // 2}")
        grid = _rs_grid(u, a, b)
        ends = np.concatenate([grid[1:], [b]])
        ind = (u[:, None] <= grid[None, :]).astype(float)
        centred = ind - ind.mean(axis=0)
        csum = np.vstack([np.zeros(len(grid)), np.cumsum(centred, axis=0)])
        blocks = (csum[l_:] - csum[:-l_]) / np.sqrt(l_)  # (n - l + 1) x grid
        rng = make_rng(seed)
        boot = np.empty(int(draws))
        for start in range(0, int(draws), 200):
            eta = rng.standard_normal((min(200, int(draws) - start), len(blocks)))
            psi = eta @ blocks / np.sqrt(n)
            boot[start:start + len(psi)] = np.max(np.abs(psi), axis=1) if statistic == "ks" else (psi**2) @ (ends - grid)
        crit = {f"{100 - q:g}%": float(np.quantile(boot, q / 100)) for q in (90, 95, 99)}
        p = float((1 + np.sum(boot >= stat)) / (1 + len(boot)))
        details.update({"critical values from": f"a block multiplier bootstrap ({int(draws)} draws, blocks of {l_}, seed {seed})",
                        "block length": l_, "draws": int(draws)})
    name = "Kolmogorov-Smirnov" if statistic == "ks" else "Cramér-von Mises"
    return TestResult(f"Rossi-Sekhposyan ({name})", f"the PITs are uniform over [{a:g}, {b:g}] (correct calibration)", stat, None, p,
                      name, critical_values=crit, details=details)
