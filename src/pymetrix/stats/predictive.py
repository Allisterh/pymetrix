"""Predictive distributions fitted to quantiles: Azzalini and Capitanio's skewed t, the skew normal, the normal, and the
quantiles joined by a monotone spline with location-scale tails; and ``Predictive``, the value that holds one.

    p = Predictive.fit((0.05, 0.25, 0.75, 0.95), [-1.2, 0.9, 2.6, 3.4])     # the skewed t through four quantiles
    p.quantile(0.05); p.shortfall(0.05); p.longrise(0.05)                   # tail measures
    p.cdf(0.0); p.pdf(1.0); p.moments()                                      # P(y < 0), the density, mean to kurtosis
    p.crps(2.1); p.log_score(2.1); p.pit(2.1)                                # scored against an outturn

**The skewed t** (Azzalini and Capitanio 2003) has location xi, scale omega, shape alpha and degrees of freedom nu, and
density 2 / omega t_nu(z) T_(nu+1)(alpha z sqrt((nu + 1) / (nu + z^2))), z = (x - xi) / omega. Its distribution and
quantile functions are computed on a fixed grid of 1,201 standardised points, uniform in arctan(z) over the whole line
(Simpson's rule), with Gauss-Legendre quadrature from the nearest node and a Newton step for the quantiles (within
1e-6 of the scale of sn's qst at the 1% to 99% levels); its expected shortfall by adaptive quadrature of x f(x) below
the quantile. Fitted to quantiles as Adrian, Boyarchenko and
Giannone (2019) fit it: least squares on the quantiles, with location and scale solved linearly for each (alpha, nu)
and only those two searched (nu kept between 2 and 60).

**The skew normal** is the skewed t with nu infinite (three parameters, Azzalini 1985); **the normal** its symmetric
case. **Interpolated**: the quantile function through the fitted quantiles is a monotone cubic (PCHIP), and beyond the
outermost ones on each side a normal matched to the two outermost quantiles of that side, the construction of R's
distfromq; it imposes no one shape, so a bimodal predictive distribution is not hidden.

**Measures.** Expected shortfall at level p is the mean below the p quantile, (1/p) int_0^p Q(t) dt; expected longrise
its upper-tail twin, the mean above the 1 - p quantile, (1/p) int_(1-p)^1 Q(t) dt. The CRPS is twice the pinball loss
averaged over 2,000 levels (Gneiting and Ranjan 2011) for every kind but the normal, whose closed form is used.

**Mixtures.** ``Mixture`` pools several predictive distributions with weights (equal by default), as an at-risk
scenario with correlated shocks pools the distribution of each draw of the shocks: its distribution function and
density are the weighted sums of the components'; the distribution function is tabulated once, as a cubic Hermite
spline through its values at up to 4,001 points spread as the components' quantiles are, with the density as slopes, and its quantiles are the spline inverted (with
Newton steps), its expected shortfall the partial mean c F(c) - int F below the quantile c by the spline's
antiderivative, and its moments from the components' raw moments. It has the same methods as ``Predictive``.

**Empirical.** ``Empirical`` is the predictive distribution of a simulation (a Bayesian VAR's predictive draws, a GARCH
model's simulated paths): the empirical distribution of the draws, with the same methods. Its quantiles are the
order statistics joined linearly (numpy's default); its expected shortfall the mean of the lowest share p of the
draws, the boundary draw counted in part (Acerbi and Tasche 2002), its longrise the same in the upper tail; its
distribution function and PIT the share of draws below (ties counted as half); its CRPS the sample formula, mean |x -
y| - mean |x - x'| / 2; its density, log score and mode from a Gaussian kernel density (Silverman's bandwidth).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import integrate, optimize
from scipy.special import expit, gammaln, stdtr

from ..errors import SpecificationError

__all__ = ["KINDS", "Empirical", "Mixture", "Predictive", "fit_skewnormal", "fit_skewt", "skewnormal_pdf", "skewt_cdf", "skewt_longrise", "skewt_moments",
           "skewt_pdf", "skewt_quantiles", "skewt_shortfall"]

KINDS = ("skewt", "skewnormal", "normal", "interpolated")
_N = 1201  # the standardised grid, uniform in arctan(z) from -pi/2 to pi/2 (z from -inf to inf)
_TH = np.linspace(-np.pi / 2, np.pi / 2, _N)
_ZIN = np.tan(_TH[1:-1])
_SEC2 = 1.0 / np.cos(_TH[1:-1]) ** 2
_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)
_TAUS = (np.arange(2000) + 0.5) / 2000  # the quantile grid for the CRPS
MATCHED = (0.05, 0.25, 0.75, 0.95)  # Adrian, Boyarchenko and Giannone's four quantiles


# ---------------------------------------------------------------------------------------------
# the skewed t


def skewt_pdf(x: Any, xi: float, omega: float, alpha: float, nu: float) -> np.ndarray:
    """Azzalini and Capitanio's skewed t density."""
    z = (np.asarray(x, float) - xi) / omega
    log_t = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) - (nu + 1) / 2 * np.log1p(z**2 / nu)
    return 2 / omega * np.exp(log_t) * stdtr(nu + 1, alpha * z * np.sqrt((nu + 1) / (nu + z**2)))


def _std_pdf(z: np.ndarray, alpha: float, nu: float) -> np.ndarray:
    return skewnormal_pdf(z, 0.0, 1.0, alpha) if np.isinf(nu) else skewt_pdf(z, 0.0, 1.0, alpha, nu)


_H = float(_TH[1] - _TH[0])


def _theta_density(alpha: float, nu: float) -> np.ndarray:
    """The standardised density in theta = arctan(z) at the grid's nodes (zero at both ends when nu > 1)."""
    return np.concatenate([[0.0], _std_pdf(_ZIN, alpha, nu) * _SEC2, [0.0]])


def _standard_grid(alpha: float, nu: float, g: np.ndarray | None = None) -> np.ndarray:
    """The standardised distribution function at the grid's nodes: the density in theta integrated by Simpson's rule
    from z = 0, where P(Z <= 0) = 1/2 - arctan(alpha)/pi exactly (a skewed t is a scale mixture of skew normals with the
    same shape), so the far tails' integration error stays in the far tails."""
    g = _theta_density(alpha, nu) if g is None else g
    # Simpson's rule over each pair of intervals, with the midpoint's value from the quadratic through the three nodes
    pairs = _H / 3 * (g[:-2:2] + 4 * g[1:-1:2] + g[2::2])
    halves = _H / 12 * (5 * g[:-2:2] + 8 * g[1:-1:2] - g[2::2])
    c = np.empty(_N)
    c[0] = 0.0
    c[2::2] = np.cumsum(pairs)
    c[1::2] = c[:-2:2] + halves
    return np.clip(c - c[_N // 2] + 0.5 - np.arctan(alpha) / np.pi, 0.0, 1.0)


def _standard_cdf_at(theta: np.ndarray, alpha: float, nu: float, grid: np.ndarray) -> np.ndarray:
    """The standardised distribution function at angles ``theta``: the grid's value at the node below, plus eight-point
    Gauss-Legendre quadrature of the density from there."""
    theta = np.clip(theta, _TH[0] + 1e-15, _TH[-1] - 1e-15)
    j = np.clip(np.searchsorted(_TH, theta) - 1, 0, _N - 2)
    a = _TH[j]
    nodes = a[:, None] + (theta - a)[:, None] * (1 + _GL_X[None, :]) / 2
    vals = _std_pdf(np.tan(nodes), alpha, nu) / np.cos(nodes) ** 2
    return np.clip(grid[j] + (theta - a) / 2 * (vals @ _GL_W), 0.0, 1.0)


def _standard_quantiles(q: Any, alpha: float, nu: float) -> np.ndarray:
    """The standardised quantiles: cubic Hermite inverse interpolation of the grid (theta against its distribution
    function, with slopes 1 / density), refined by one Newton step whose distribution function is the node below's plus
    Gauss-Legendre quadrature."""
    p = np.atleast_1d(np.asarray(q, float))
    g = _theta_density(alpha, nu)
    grid = _standard_grid(alpha, nu, g)
    inside = (p > 0) & (p < 1)
    pin = p[inside]
    j = np.clip(np.searchsorted(grid, pin, side="right") - 1, 0, _N - 2)
    c0, c1 = grid[j], grid[j + 1]
    width = np.maximum(c1 - c0, 1e-300)
    u = np.clip((pin - c0) / width, 0.0, 1.0)
    m0 = width / np.maximum(g[j], 1e-300) / _H  # the slopes d theta / d c, in units of the interval
    m1 = width / np.maximum(g[j + 1], 1e-300) / _H
    m0, m1 = np.minimum(m0, 3.0), np.minimum(m1, 3.0)  # bounded, so the cubic stays monotone where the density vanishes
    h01 = u * u * (3 - 2 * u)
    theta = _TH[j] + _H * (h01 + m0 * u * (1 - u) ** 2 - m1 * u * u * (1 - u))
    # one Newton step: the density at theta and the quadrature's eight nodes in one evaluation
    theta = np.clip(theta, _TH[0] + 1e-12, _TH[-1] - 1e-12)
    jj = np.clip(np.searchsorted(_TH, theta) - 1, 0, _N - 2)
    a = _TH[jj]
    nodes = np.column_stack([a[:, None] + (theta - a)[:, None] * (1 + _GL_X[None, :]) / 2, theta])
    vals = _std_pdf(np.tan(nodes), alpha, nu) / np.cos(nodes) ** 2
    cdf = grid[jj] + (theta - a) / 2 * (vals[:, :-1] @ _GL_W)
    theta = np.clip(theta - (cdf - pin) / np.maximum(vals[:, -1], 1e-300), _TH[0] + 1e-12, _TH[-1] - 1e-12)
    out = np.empty_like(p)
    out[inside] = np.tan(theta)
    out[p <= 0], out[p >= 1] = -np.inf, np.inf
    return out


def skewt_quantiles(q: Any, xi: float, omega: float, alpha: float, nu: float) -> np.ndarray:
    """The skewed t's quantiles (numerically: a grid in arctan(z), refined by Newton's method)."""
    return xi + omega * _standard_quantiles(q, alpha, nu)


def skewt_cdf(x: Any, xi: float, omega: float, alpha: float, nu: float) -> np.ndarray:
    """The skewed t's distribution function (numerically: the grid ``skewt_quantiles`` uses, and quadrature from its
    nearest node)."""
    z = (np.asarray(x, float) - xi) / omega
    shape = z.shape
    flat = np.atleast_1d(z).ravel()
    return _standard_cdf_at(np.arctan(flat), alpha, nu, _standard_grid(alpha, nu)).reshape(shape)


def skewt_shortfall(p: float, xi: float, omega: float, alpha: float, nu: float) -> float:
    """The mean of the skewed t below its p quantile (adaptive quadrature)."""
    q = skewt_quantiles([p], xi, omega, alpha, nu)[0]
    mass = integrate.quad(lambda x: skewt_pdf(x, xi, omega, alpha, nu), -np.inf, q, limit=200)[0]
    return float(integrate.quad(lambda x: x * skewt_pdf(x, xi, omega, alpha, nu), -np.inf, q, limit=200)[0] / mass)


def skewt_longrise(p: float, xi: float, omega: float, alpha: float, nu: float) -> float:
    """The mean of the skewed t above its 1 - p quantile: minus the shortfall of its reflection (-y has location -xi and
    shape -alpha)."""
    return -skewt_shortfall(p, -xi, omega, -alpha, nu)


def skewt_moments(xi: float, omega: float, alpha: float, nu: float) -> dict[str, float]:
    """Mean, standard deviation, skewness and kurtosis (not excess) of the skewed t, in closed form (Azzalini and
    Capitanio 2003); a moment that does not exist (nu at or below its order) is nan. nu = inf gives the skew normal's."""
    delta = alpha / np.sqrt(1 + alpha**2)
    if np.isinf(nu):
        b = np.sqrt(2 / np.pi)
        mu = b * delta
        var = 1 - mu**2
        skew = (4 - np.pi) / 2 * mu**3 / var**1.5
        kurt = 2 * (np.pi - 3) * mu**4 / var**2 + 3
        return {"mean": xi + omega * mu, "sd": omega * np.sqrt(var), "skewness": float(skew), "kurtosis": float(kurt)}
    b = np.sqrt(nu / np.pi) * np.exp(gammaln((nu - 1) / 2) - gammaln(nu / 2)) if nu > 1 else np.nan
    mu = b * delta
    m2 = nu / (nu - 2) if nu > 2 else np.nan
    var = m2 - mu**2
    out = {"mean": xi + omega * mu if nu > 1 else np.nan, "sd": omega * np.sqrt(var) if nu > 2 else np.nan}
    m3 = mu * (nu * (3 - delta**2) / (nu - 3) - 3 * m2 + 2 * mu**2) if nu > 3 else np.nan
    out["skewness"] = float(m3 / var**1.5) if nu > 3 else np.nan
    if nu > 4:
        m4 = 3 * nu**2 / ((nu - 2) * (nu - 4)) - 4 * mu**2 * nu * (3 - delta**2) / (nu - 3) + 6 * mu**2 * m2 - 3 * mu**4
        out["kurtosis"] = float(m4 / var**2)
    else:
        out["kurtosis"] = np.nan
    return {k: float(v) for k, v in out.items()}


def _nu(p: float) -> float:
    return 2.0 + 58.0 * float(expit(p))  # (expit: no overflow warning far out) degrees of freedom kept between 2 (finite variance) and 60 (near normal)


def _standard_mode(alpha: float, nu: float) -> float:
    """The mode of the standardised skewed t (xi = 0, omega = 1)."""
    f = (lambda z: -float(skewnormal_pdf(z, 0.0, 1.0, alpha))) if np.isinf(nu) else (lambda z: -float(skewt_pdf(z, 0.0, 1.0, alpha, nu)))
    return float(optimize.minimize_scalar(f, bounds=(-2.0, 2.0), method="bounded", options={"xatol": 1e-10}).x)


def fit_skewt(levels: Sequence[float], values: Sequence[float], start: Any = None, mode: float | None = None) -> np.ndarray:
    """(xi, omega, alpha, nu) whose quantiles at ``levels`` are nearest ``values`` (least squares). The standardised
    quantiles depend on alpha and nu alone, and xi and omega enter linearly, so for each (alpha, nu) they are a
    regression of the values on those quantiles; only (alpha, nu) are searched. ``start``, a neighbouring period's
    answer, saves the search from three starting points. With ``mode``, the distribution's mode is held there: the
    location follows from the mode, alpha, nu and the scale, which alone is then solved linearly (the IMF's country
    tool's constraint)."""
    v = np.asarray(values, float)
    spread = max(float(v[-1] - v[0]), 1e-6)

    def location_scale(alpha: float, nu: float) -> tuple[float, float, float]:
        z = skewt_quantiles(levels, 0.0, 1.0, alpha, nu)
        if mode is not None:
            m = _standard_mode(alpha, nu)
            d = z - m
            omega = float(d @ (v - mode) / max(float(d @ d), 1e-300))
            xi = float(mode - omega * m)
            return xi, omega, float(np.sum((xi + omega * z - v) ** 2)) / spread**2
        Z = np.column_stack([np.ones_like(z), z])
        (xi, omega), *_ = np.linalg.lstsq(Z, v, rcond=None)
        return float(xi), float(omega), float(np.sum((Z @ [xi, omega] - v) ** 2)) / spread**2

    def loss(p: np.ndarray) -> float:
        alpha, nu_p = p
        if not np.all(np.isfinite(p)) or abs(alpha) > 50:
            return 1e6
        _, omega, err = location_scale(alpha, _nu(nu_p))
        return err if omega > 0 else 1e6

    if start is not None:
        # kept off the flat corners (nu near 60, |alpha| near 50), where Nelder-Mead cannot move: a previous period's fit
        # that ended there would otherwise hold the next one there, far from its quantiles
        nu0 = min(max(float(start[3]), 2.01), 30.0)
        starts = [np.array([float(np.clip(start[2], -10.0, 10.0)), np.log((nu0 - 2.0) / (60.0 - nu0))])]
    else:
        starts = [np.array([a0, np.log(2.0 / 56.0)]) for a0 in (-2.0, 0.0, 2.0)]  # nu = 4
    best = None
    for s0 in starts:
        found = optimize.minimize(loss, s0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-13, "maxiter": 1000})
        if best is None or found.fun < best.fun:
            best = found
    alpha, nu_p = best.x
    nu = _nu(nu_p)
    xi, omega, _ = location_scale(alpha, nu)
    return np.array([xi, omega, alpha, nu])


# ---------------------------------------------------------------------------------------------
# the skew normal and the normal


def skewnormal_pdf(x: Any, xi: float, omega: float, alpha: float) -> np.ndarray:
    """Azzalini's skew normal density, 2 / omega phi(z) Phi(alpha z)."""
    from scipy.special import ndtr

    z = (np.asarray(x, float) - xi) / omega
    return 2 / omega * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi) * ndtr(alpha * z)


def fit_skewnormal(levels: Sequence[float], values: Sequence[float], start: Any = None, mode: float | None = None) -> np.ndarray:
    """(xi, omega, alpha) of the skew normal whose quantiles at ``levels`` are nearest ``values`` (least squares, xi and
    omega solved linearly for each alpha); ``mode`` holds the mode there, as ``fit_skewt``."""
    v = np.asarray(values, float)
    spread = max(float(v[-1] - v[0]), 1e-6)

    def location_scale(alpha: float) -> tuple[float, float, float]:
        z = _standard_quantiles(levels, alpha, np.inf)
        if mode is not None:
            m = _standard_mode(alpha, np.inf)
            d = z - m
            omega = float(d @ (v - mode) / max(float(d @ d), 1e-300))
            xi = float(mode - omega * m)
            return xi, omega, float(np.sum((xi + omega * z - v) ** 2)) / spread**2
        Z = np.column_stack([np.ones_like(z), z])
        (xi, omega), *_ = np.linalg.lstsq(Z, v, rcond=None)
        return float(xi), float(omega), float(np.sum((Z @ [xi, omega] - v) ** 2)) / spread**2

    def loss(a: float) -> float:
        if not np.isfinite(a) or abs(a) > 50:
            return 1e6
        _, omega, err = location_scale(a)
        return err if omega > 0 else 1e6

    starts = [float(start[2])] if start is not None else [-2.0, 0.0, 2.0]
    best = None
    for a0 in starts:
        found = optimize.minimize(lambda p: loss(p[0]), [a0], method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-14, "maxiter": 500})
        if best is None or found.fun < best.fun:
            best = found
    alpha = float(best.x[0])
    xi, omega, _ = location_scale(alpha)
    return np.array([xi, omega, alpha])


def fit_normal(levels: Sequence[float], values: Sequence[float], mode: float | None = None) -> np.ndarray:
    """(mean, sd) of the normal whose quantiles at ``levels`` are nearest ``values`` (least squares, linear in both);
    ``mode`` fixes the mean."""
    from scipy.special import ndtri

    z = ndtri(np.asarray(levels, float))
    v = np.asarray(values, float)
    if mode is not None:
        return np.array([float(mode), float(z @ (v - mode) / (z @ z))])
    Z = np.column_stack([np.ones_like(z), z])
    (m, s), *_ = np.linalg.lstsq(Z, v, rcond=None)
    return np.array([float(m), float(s)])


# ---------------------------------------------------------------------------------------------
# the predictive distribution


@lru_cache(maxsize=1024)
def _pchip(levels: tuple[float, ...], values: tuple[float, ...]) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    """The interpolated fit's monotone spline through the quantiles, its derivative, and the spline on a grid of 4001
    levels (its inverse, the distribution function, by interpolation): made once for each set of quantiles, not at every
    evaluation (the relative entropies integrate the density at thousands of points)."""
    from scipy.interpolate import PchipInterpolator

    lv, qv = np.asarray(levels, float), np.asarray(values, float)
    qv = qv + np.arange(len(qv)) * 1e-12 * max(1.0, float(np.ptp(qv)))  # strictly increasing for the inverse
    spline = PchipInterpolator(lv, qv, extrapolate=False)
    grid = np.linspace(levels[0], levels[-1], 4001)
    return spline, spline.derivative(), grid, spline(grid)


@dataclass(frozen=True, eq=False)
class Predictive:
    """A predictive distribution: ``kind`` "skewt" (xi, omega, alpha, nu), "skewnormal" (xi, omega, alpha), "normal"
    (mean, sd) or "interpolated" (the quantiles ``values`` at ``levels``, joined by a monotone cubic with normal tails),
    with its distribution, density and quantile functions, tail measures, moments and scores against an outturn."""

    kind: str
    params: tuple[float, ...]
    levels: tuple[float, ...] = ()  # interpolated: the knots' levels
    values: tuple[float, ...] = ()  # interpolated: the knots' quantiles

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise SpecificationError(f"a predictive distribution is one of {', '.join(KINDS)}; got {self.kind!r}")
        object.__setattr__(self, "params", tuple(float(p) for p in self.params))
        object.__setattr__(self, "levels", tuple(float(p) for p in self.levels))
        object.__setattr__(self, "values", tuple(float(p) for p in self.values))
        if self.kind == "interpolated" and len(self.levels) < 4:
            raise SpecificationError("an interpolated distribution needs at least four quantiles (two for each tail)")

    # -- construction

    @classmethod
    def fit(cls, levels: Sequence[float], values: Sequence[float], kind: str = "skewt", start: Any = None,
            mode: float | None = None) -> Predictive:
        """The distribution of ``kind`` matched to the quantiles ``values`` at ``levels`` (sorted where they cross)."""
        order = np.argsort(np.asarray(levels, float), kind="stable")  # levels in any order, each value kept with its own
        levels = tuple(float(levels[i]) for i in order)
        values = np.sort(np.asarray(values, float)[order])
        if kind == "skewt":
            return cls("skewt", tuple(fit_skewt(levels, values, start if start is not None and len(start) == 4 else None, mode)))
        if kind == "skewnormal":
            return cls("skewnormal", tuple(fit_skewnormal(levels, values, start if start is not None and len(start) == 3 else None, mode)))
        if kind == "normal":
            return cls("normal", tuple(fit_normal(levels, values, mode)))
        if kind == "interpolated":
            if mode is not None:
                raise SpecificationError("a mode can be held for the skewed t, the skew normal and the normal, not the interpolated fit")
            return cls("interpolated", (), levels, tuple(values))
        raise SpecificationError(f"fit is one of {', '.join(KINDS)}; got {kind!r}")

    @property
    def names(self) -> tuple[str, ...]:
        """The parameters' names."""
        return {"skewt": ("xi", "omega", "alpha", "nu"), "skewnormal": ("xi", "omega", "alpha"), "normal": ("mean", "sd"),
                "interpolated": ()}[self.kind]

    # -- the interpolated quantile function

    def _tails(self) -> tuple[tuple[float, float], tuple[float, float]]:
        from scipy.special import ndtri

        lv, qv = np.asarray(self.levels), np.asarray(self.values)
        z = ndtri(lv)

        def normal(i: int, j: int) -> tuple[float, float]:
            s = (qv[j] - qv[i]) / (z[j] - z[i]) if z[j] != z[i] else 0.0
            s = max(float(s), 1e-12)
            return float(qv[i] - s * z[i]), s

        return normal(0, 1), normal(-2, -1)

    def _spline(self) -> Any:
        return _pchip(tuple(self.levels), tuple(self.values))[0]

    def _interp_quantile(self, tau: np.ndarray) -> np.ndarray:
        from scipy.special import ndtri

        (m0, s0), (m1, s1) = self._tails()
        out = np.empty_like(tau)
        lo, hi = tau < self.levels[0], tau > self.levels[-1]
        mid = ~lo & ~hi
        out[mid] = self._spline()(tau[mid])
        out[lo] = m0 + s0 * ndtri(tau[lo])
        out[hi] = m1 + s1 * ndtri(tau[hi])
        return out

    def _interp_cdf(self, x: np.ndarray) -> np.ndarray:
        from scipy.special import ndtr

        (m0, s0), (m1, s1) = self._tails()
        out = np.empty_like(x)
        q0, q1 = self.values[0], self.values[-1]
        lo, hi = x < q0, x > q1
        mid = ~lo & ~hi
        out[lo] = ndtr((x[lo] - m0) / s0)
        out[hi] = ndtr((x[hi] - m1) / s1)
        if mid.any():
            _, _, grid, at = _pchip(tuple(self.levels), tuple(self.values))
            out[mid] = np.interp(x[mid], at, grid)
        return out

    # -- the distribution

    def quantile(self, level: Any) -> Any:
        """The quantile at ``level`` (a number or an array of them)."""
        tau = np.asarray(level, float)
        scalar = tau.ndim == 0
        tau = np.atleast_1d(tau)
        if self.kind == "skewt":
            out = skewt_quantiles(tau, *self.params)
        elif self.kind == "skewnormal":
            xi, omega, alpha = self.params
            out = xi + omega * _standard_quantiles(tau, alpha, np.inf)
        elif self.kind == "normal":
            from scipy.special import ndtri

            out = self.params[0] + self.params[1] * ndtri(tau)
        else:
            out = self._interp_quantile(tau)
        return float(out[0]) if scalar else out

    def cdf(self, x: Any) -> Any:
        """P(Y <= x)."""
        v = np.asarray(x, float)
        scalar = v.ndim == 0
        v = np.atleast_1d(v)
        if self.kind == "skewt":
            out = skewt_cdf(v, *self.params)
        elif self.kind == "skewnormal":
            xi, omega, alpha = self.params
            out = _standard_cdf_at(np.arctan((v - xi) / omega), alpha, np.inf, _standard_grid(alpha, np.inf))
        elif self.kind == "normal":
            from scipy.special import ndtr

            out = ndtr((v - self.params[0]) / self.params[1])
        else:
            out = self._interp_cdf(v)
        return float(out[0]) if scalar else out

    def pdf(self, x: Any) -> Any:
        """The density at ``x``."""
        v = np.asarray(x, float)
        scalar = v.ndim == 0
        v = np.atleast_1d(v)
        if self.kind == "skewt":
            out = skewt_pdf(v, *self.params)
        elif self.kind == "skewnormal":
            out = skewnormal_pdf(v, *self.params)
        elif self.kind == "normal":
            m, s = self.params
            out = np.exp(-0.5 * ((v - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
        else:
            (m0, s0), (m1, s1) = self._tails()
            out = np.empty_like(v)
            q0, q1 = self.values[0], self.values[-1]
            lo, hi = v < q0, v > q1
            mid = ~lo & ~hi
            out[lo] = np.exp(-0.5 * ((v[lo] - m0) / s0) ** 2) / (s0 * np.sqrt(2 * np.pi))
            out[hi] = np.exp(-0.5 * ((v[hi] - m1) / s1) ** 2) / (s1 * np.sqrt(2 * np.pi))
            if mid.any():
                tau = self._interp_cdf(v[mid])
                out[mid] = 1.0 / np.maximum(_pchip(tuple(self.levels), tuple(self.values))[1](tau), 1e-300)
        return float(out[0]) if scalar else out

    def _tail_mean(self, lo: float, hi: float) -> float:
        """(1 / (hi - lo)) int_lo^hi Q(t) dt, by quadrature of the quantile function."""
        f = lambda t: float(self.quantile(t))  # noqa: E731
        inner = [p for p in self.levels if lo < p < hi]
        return float(integrate.quad(f, lo, hi, limit=200, points=inner or None)[0] / (hi - lo))

    def shortfall(self, level: float = 0.05) -> float:
        """Expected shortfall: the mean below the ``level`` quantile."""
        if self.kind == "skewt":
            return skewt_shortfall(level, *self.params)
        if self.kind == "normal":
            from scipy.special import ndtri

            m, s = self.params
            z = float(ndtri(level))
            return float(m - s * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi) / level)
        if self.kind == "skewnormal":
            xi, omega, alpha = self.params
            q = self.quantile(level)
            mass = integrate.quad(lambda x: float(skewnormal_pdf(x, xi, omega, alpha)), -np.inf, q, limit=200)[0]
            return float(integrate.quad(lambda x: x * float(skewnormal_pdf(x, xi, omega, alpha)), -np.inf, q, limit=200)[0] / mass)
        return self._tail_mean(0.0, level)

    def longrise(self, level: float = 0.05) -> float:
        """Expected longrise: the mean above the 1 - ``level`` quantile, the upper tail's shortfall."""
        if self.kind == "skewt":
            return skewt_longrise(level, *self.params)
        if self.kind == "normal":
            m, s = self.params
            return -Predictive("normal", (-m, s)).shortfall(level)
        if self.kind == "skewnormal":
            xi, omega, alpha = self.params
            return -Predictive("skewnormal", (-xi, omega, -alpha)).shortfall(level)
        return self._tail_mean(1.0 - level, 1.0)

    def moments(self) -> dict[str, float]:
        """Mean, standard deviation, skewness and kurtosis (3 for a normal): closed forms for the skewed t (nan where nu
        is at or below the moment's order), the skew normal and the normal; quadrature of the quantile function for the
        interpolated fit."""
        if self.kind == "skewt":
            return skewt_moments(*self.params)
        if self.kind == "skewnormal":
            return skewt_moments(*self.params, np.inf)
        if self.kind == "normal":
            return {"mean": self.params[0], "sd": self.params[1], "skewness": 0.0, "kurtosis": 3.0}
        pts = list(self.levels)
        raw = [integrate.quad(lambda t, k=k: float(self.quantile(t)) ** k, 0, 1, limit=400, points=pts)[0] for k in (1, 2, 3, 4)]
        m = raw[0]
        var = raw[1] - m**2
        c3 = raw[2] - 3 * m * raw[1] + 2 * m**3
        c4 = raw[3] - 4 * m * raw[2] + 6 * m**2 * raw[1] - 3 * m**4
        return {"mean": float(m), "sd": float(np.sqrt(var)), "skewness": float(c3 / var**1.5), "kurtosis": float(c4 / var**2)}

    def mode(self) -> float:
        """The mode (the density's highest point)."""
        if self.kind == "skewt":
            xi, omega, alpha, nu = self.params
            return float(xi + omega * _standard_mode(alpha, nu))
        if self.kind == "skewnormal":
            xi, omega, alpha = self.params
            return float(xi + omega * _standard_mode(alpha, np.inf))
        if self.kind == "normal":
            return self.params[0]
        grid = np.linspace(self.quantile(0.001), self.quantile(0.999), 4001)
        return float(grid[int(np.argmax(self.pdf(grid)))])

    # -- scores

    def crps(self, y: float) -> float:
        """The continuous ranked probability score at the outturn ``y`` (lower is better): the normal's closed form, else
        twice the pinball loss averaged over 2,000 quantile levels (Gneiting and Ranjan 2011)."""
        if self.kind == "normal":
            from .density import crps_normal

            return float(crps_normal(y, *self.params))
        q = self.quantile(_TAUS)
        e = float(y) - q
        return float(2 * np.mean(np.where(e >= 0, _TAUS * e, (_TAUS - 1) * e)))

    def log_score(self, y: float) -> float:
        """The log of the predictive density at the outturn ``y`` (higher is better)."""
        return float(np.log(max(float(self.pdf(y)), 1e-300)))

    def pit(self, y: float) -> float:
        """The probability integral transform: the predictive probability of a value at or below ``y``."""
        return float(self.cdf(y))

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        """``n`` draws, by the quantile function at uniform draws."""
        from .._random import generator

        return np.asarray(self.quantile(generator(seed).random(int(n))), float)

    def describe(self) -> str:
        """One line: the kind and its parameters."""
        if self.kind == "interpolated":
            return "interpolated: " + ", ".join(f"q{a:g} = {b:.4g}" for a, b in zip(self.levels, self.values))
        label = {"skewt": "skewed t", "skewnormal": "skew normal", "normal": "normal"}[self.kind]
        return f"{label}: " + ", ".join(f"{n} = {p:.4g}" for n, p in zip(self.names, self.params))

    def __repr__(self) -> str:
        return f"<Predictive {self.describe()}>"


@dataclass(frozen=True, eq=False)
class Mixture:
    """A weighted mixture of predictive distributions (``Predictive``), with ``Predictive``'s methods: see the module
    docstring."""

    components: tuple[Predictive, ...]
    weights: tuple[float, ...] = ()
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    kind = "mixture"
    params: tuple[float, ...] = ()
    names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        comps = tuple(self.components)
        if not comps:
            raise SpecificationError("a mixture needs at least one component")
        w = np.full(len(comps), 1.0 / len(comps)) if not self.weights else np.asarray(self.weights, float)
        if len(w) != len(comps) or (w < 0).any() or not np.isfinite(w).all() or w.sum() <= 0:
            raise SpecificationError("a mixture's weights are one non-negative number per component, not all zero")
        object.__setattr__(self, "components", comps)
        object.__setattr__(self, "weights", tuple(float(v) for v in w / w.sum()))

    def _exact_cdf(self, v: np.ndarray) -> np.ndarray:
        return np.asarray(sum(w * np.asarray(c.cdf(v), float) for w, c in zip(self.weights, self.components)), float)

    def _exact_pdf(self, v: np.ndarray) -> np.ndarray:
        return np.asarray(sum(w * np.asarray(c.pdf(v), float) for w, c in zip(self.weights, self.components)), float)

    def _table(self) -> Any:
        """The distribution function tabulated once over the body: a cubic Hermite spline through its values at up to
        4,001 points spread as the components' quantiles from 1e-6 to 1 - 1e-6 are (dense where the mass is), the
        density giving the slopes; and the tails beyond, their mass and partial means, by Gauss-Legendre quadrature of
        the density (closed form) after x = end -+ s((1 - t)^-4 - 1), which keeps even a skewed t with 2 degrees of
        freedom smooth."""
        if "spline" not in self._cache:
            from scipy.interpolate import CubicHermiteSpline
            from scipy.special import ndtr

            per = int(np.clip(4001 // len(self.components), 241, 2001))  # levels per component: about 4,001 points in all
            levels = ndtr(np.linspace(-4.75, 4.75, per))  # 1e-6 to 1 - 1e-6, dense in the body
            pts = np.sort(np.concatenate([np.asarray(c.quantile(levels), float) for c in self.components]))
            x = np.unique(pts[np.linspace(0, len(pts) - 1, min(len(pts), 4001)).round().astype(int)])
            s = max(float(x[-1] - x[0]) / 10, 1e-12)
            t, wt = np.polynomial.legendre.leggauss(96)
            t, wt = (t + 1) / 2, wt / 2
            u = s * ((1 - t) ** -4 - 1)
            du = 4 * s * (1 - t) ** -5 * wt
            below_x, above_x = x[0] - u, x[-1] + u
            f_lo, f_hi = self._exact_pdf(below_x) * du, self._exact_pdf(above_x) * du
            mass_lo, mass_hi = float(f_lo.sum()), float(f_hi.sum())
            F = np.maximum.accumulate(np.clip(self._exact_cdf(x), 0.0, 1.0))
            spline = CubicHermiteSpline(x, F, np.maximum(self._exact_pdf(x), 0.0))
            self._cache.update(spline=spline, x=x, F=F, integral=spline.antiderivative(),
                               tail_below=float((below_x * f_lo).sum()), tail_above=float((above_x * f_hi).sum()),
                               mass_below=mass_lo, mass_above=mass_hi)
        return self._cache["spline"]

    def cdf(self, x: Any) -> Any:
        """P(Y <= x): the weighted sum of the components' (from the tabulated spline within its range)."""
        v = np.asarray(x, float)
        scalar = v.ndim == 0
        v = np.atleast_1d(v)
        spline = self._table()
        lo, hi = self._cache["x"][0], self._cache["x"][-1]
        inside = (v >= lo) & (v <= hi)
        out = np.empty_like(v)
        out[inside] = np.clip(spline(v[inside]), 0.0, 1.0)
        if (~inside).any():
            out[~inside] = self._exact_cdf(v[~inside])
        return float(out[0]) if scalar else out

    def pdf(self, x: Any) -> Any:
        """The density: the weighted sum of the components'."""
        v = np.asarray(x, float)
        out = self._exact_pdf(np.atleast_1d(v))
        return float(out[0]) if v.ndim == 0 else out

    def quantile(self, level: Any) -> Any:
        """The quantile at ``level``: the tabulated distribution function inverted, then three Newton steps on the
        spline (exact components' quantiles for one component)."""
        tau = np.asarray(level, float)
        scalar = tau.ndim == 0
        tau = np.atleast_1d(tau)
        if len(self.components) == 1:
            out = np.asarray(self.components[0].quantile(tau), float)
            return float(out[0]) if scalar else out
        spline = self._table()
        x, F = self._cache["x"], self._cache["F"]
        q = np.interp(tau, F, x)
        slope = spline.derivative()
        for _ in range(3):
            f = np.maximum(slope(q), 1e-300)
            q = np.clip(q - (spline(q) - tau) / f, x[0], x[-1])
        return float(q[0]) if scalar else q

    def _partial_below(self, c: float) -> float:
        """E[Y; Y <= c]: the tail below the table, then x F - int F over the table up to c (the spline's antiderivative)."""
        self._table()
        cache = self._cache
        x0 = float(cache["x"][0])
        c = min(max(float(c), x0), float(cache["x"][-1]))
        integral = cache["integral"]
        return float(cache["tail_below"] + c * float(cache["spline"](c)) - x0 * float(cache["F"][0]) - (integral(c) - integral(x0)))

    def _partial_above(self, c: float) -> float:
        """E[Y; Y > c]: x F - int F over the table from c, then the tail above it."""
        self._table()
        cache = self._cache
        x1 = float(cache["x"][-1])
        c = min(max(float(c), float(cache["x"][0])), x1)
        integral = cache["integral"]
        return float(x1 * float(cache["F"][-1]) - c * float(cache["spline"](c)) - (integral(x1) - integral(c)) + cache["tail_above"])

    def shortfall(self, level: float = 0.05) -> float:
        """Expected shortfall: the mean below the ``level`` quantile."""
        return float(self._partial_below(self.quantile(level)) / level)

    def longrise(self, level: float = 0.05) -> float:
        """Expected longrise: the mean above the 1 - ``level`` quantile."""
        return float(self._partial_above(self.quantile(1 - level)) / level)

    def moments(self) -> dict[str, float]:
        """Mean, standard deviation, skewness and kurtosis, from the components' raw moments (closed forms); for
        interpolated components, whose moments are slow quadratures, from the mixture's quantile function at 20,000
        levels instead (the midpoint rule over 0 to 1)."""
        if any(c.kind == "interpolated" for c in self.components):
            q = np.asarray(self.quantile((np.arange(20000) + 0.5) / 20000), float)
            m = float(q.mean())
            dev = q - m
            var = float(np.mean(dev**2))
            return {"mean": m, "sd": float(np.sqrt(var)), "skewness": float(np.mean(dev**3) / var**1.5),
                    "kurtosis": float(np.mean(dev**4) / var**2)}
        raw = np.zeros(4)
        for w, comp in zip(self.weights, self.components):
            m = comp.moments()
            mu, sd, sk, ku = m["mean"], m["sd"], m["skewness"], m["kurtosis"]
            c2, c3, c4 = sd**2, sk * sd**3, ku * sd**4
            raw += w * np.array([mu, c2 + mu**2, c3 + 3 * mu * c2 + mu**3, c4 + 4 * mu * c3 + 6 * mu**2 * c2 + mu**4])
        m = raw[0]
        var = raw[1] - m**2
        c3 = raw[2] - 3 * m * raw[1] + 2 * m**3
        c4 = raw[3] - 4 * m * raw[2] + 6 * m**2 * raw[1] - 3 * m**4
        return {"mean": float(m), "sd": float(np.sqrt(var)), "skewness": float(c3 / var**1.5), "kurtosis": float(c4 / var**2)}

    def mode(self) -> float:
        """The density's highest point, on a grid of 4,001 points."""
        grid = np.linspace(self.quantile(0.001), self.quantile(0.999), 4001)
        return float(grid[int(np.argmax(self.pdf(grid)))])

    def crps(self, y: float) -> float:
        """The continuous ranked probability score: twice the pinball loss averaged over 2,000 levels."""
        q = self.quantile(_TAUS)
        e = float(y) - q
        return float(2 * np.mean(np.where(e >= 0, _TAUS * e, (_TAUS - 1) * e)))

    def log_score(self, y: float) -> float:
        return float(np.log(max(float(self.pdf(y)), 1e-300)))

    def pit(self, y: float) -> float:
        return float(self.cdf(y))

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        """``n`` draws: a component drawn by its weight, then a draw from it."""
        from .._random import generator

        rng = generator(seed)
        which = rng.choice(len(self.components), size=int(n), p=np.asarray(self.weights))
        u = rng.random(int(n))
        out = np.empty(int(n))
        for i, comp in enumerate(self.components):
            sel = which == i
            if sel.any():
                out[sel] = np.asarray(comp.quantile(u[sel]), float)
        return out

    def describe(self) -> str:
        kinds = sorted({c.kind for c in self.components})
        return f"mixture of {len(self.components)} {'/'.join(kinds)} distributions"

    def __repr__(self) -> str:
        return f"<Mixture {self.describe()}>"


@dataclass(frozen=True, eq=False)
class Empirical:
    """A predictive distribution given by simulated draws: their empirical distribution, with the methods of
    ``Predictive`` (the density, log score and mode from a Gaussian kernel density)."""

    values: np.ndarray = field(repr=False)
    _cache: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    kind = "draws"
    params: tuple[float, ...] = ()
    names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        x = np.asarray(self.values, float).ravel()
        x = np.sort(x[np.isfinite(x)])
        if len(x) < 2:
            raise SpecificationError("a predictive distribution from draws needs at least two finite draws")
        object.__setattr__(self, "values", x)

    @property
    def n(self) -> int:
        return len(self.values)

    def _kde(self) -> Any:
        if "kde" not in self._cache:
            from scipy import stats as sps

            x = self.values
            if np.ptp(x) == 0:
                raise SpecificationError("the draws are all equal: they have no density")
            self._cache["kde"] = sps.gaussian_kde(x, bw_method="silverman")
        return self._cache["kde"]

    def quantile(self, level: Any) -> Any:
        """The draws' quantiles (order statistics joined linearly)."""
        q = np.quantile(self.values, np.asarray(level, float))
        return float(q) if np.ndim(level) == 0 else q

    def cdf(self, x: Any) -> Any:
        """The share of draws below x, ties counted as half."""
        v = np.asarray(x, float)
        out = (np.searchsorted(self.values, v, "left") + np.searchsorted(self.values, v, "right")) / (2 * self.n)
        return float(out) if np.ndim(x) == 0 else out

    def pdf(self, x: Any) -> Any:
        """A Gaussian kernel density of the draws (Silverman's bandwidth)."""
        out = self._kde()(np.atleast_1d(np.asarray(x, float)))
        return float(out[0]) if np.ndim(x) == 0 else out

    def _tail(self, p: float, upper: bool) -> float:
        if not 0 < p < 1:
            raise SpecificationError(f"a tail level is between 0 and 1; got {p}")
        x = self.values[::-1] if upper else self.values
        n = self.n
        k = int(np.floor(n * p))
        total = x[:k].sum() + (n * p - k) * (x[k] if k < n else 0.0)
        return float(total / (n * p))

    def shortfall(self, level: float = 0.05) -> float:
        """The mean of the lowest ``level`` share of the draws (the boundary draw counted in part)."""
        return self._tail(float(level), False)

    def longrise(self, level: float = 0.05) -> float:
        """The mean of the highest ``level`` share of the draws."""
        return self._tail(float(level), True)

    def moments(self) -> dict[str, float]:
        """The draws' mean, standard deviation, skewness and kurtosis (as moments of their empirical distribution)."""
        x = self.values
        m = float(x.mean())
        dev = x - m
        var = float(np.mean(dev**2))
        return {"mean": m, "sd": float(np.sqrt(var)), "skewness": float(np.mean(dev**3) / var**1.5) if var > 0 else float("nan"),
                "kurtosis": float(np.mean(dev**4) / var**2) if var > 0 else float("nan")}

    def mode(self) -> float:
        """The kernel density's highest point, on a grid of 4,001 points."""
        grid = np.linspace(self.values[0], self.values[-1], 4001)
        return float(grid[int(np.argmax(self.pdf(grid)))])

    def crps(self, y: float) -> float:
        """The sample CRPS: mean |x - y| - mean |x - x'| / 2."""
        from .density import crps_sample

        return crps_sample(float(y), self.values)

    def log_score(self, y: float) -> float:
        return float(np.log(max(float(self.pdf(y)), 1e-300)))

    def pit(self, y: float) -> float:
        return float(self.cdf(y))

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        """``n`` draws, with replacement, from these."""
        from .._random import generator

        return generator(seed).choice(self.values, size=int(n), replace=True)

    def describe(self) -> str:
        m = self.moments()
        return f"{self.n} draws: mean {m['mean']:.4g}, sd {m['sd']:.4g}"

    def __repr__(self) -> str:
        return f"<Empirical {self.describe()}>"
