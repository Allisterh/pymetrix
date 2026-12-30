"""Error processes for single equations: ARMA errors and GARCH variance.

Both are part of the specification::

    Equation("y ~ x", errors=ARMA(ar=1, ma=1))
    Equation("r ~ 1", variance=GARCH(arch=1, garch=1, asym=1, dist="t"))

and are estimated by ``ML()``.

* ARMA errors: exact Gaussian likelihood from the Kalman filter, with the
  error process started at its stationary distribution. With consecutive lags
  (``ar=2``), stationarity and invertibility are enforced by the same
  transformation statsmodels uses; subset lags (``ar=[1, 4]``) are only
  checked.
* GARCH: conditional likelihood with the pre-sample variance set by
  exponential backcasting, as in the ``arch`` package (``start="backcast"``),
  or by the mean of the squared errors at the current parameters
  (``start="sample"``), as in rugarch and fGarch and in Fiorentini, Calzolari
  and Panattoni's (1996) benchmark.
* Both (``errors=ARMA(...)`` with ``variance=GARCH(...)``): conditional likelihood,
  as fGarch and rugarch: the first p periods are conditioned on, errors before the
  sample are zero, and the innovations of the ARMA filter have the GARCH variance
  (normal, t, skewed t or GED). Starting values are conditional least squares; the pre-sample
  variance is backcast from their innovations. With AR terms alone this is the
  model ``arch``'s AR mean estimates.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize
from scipy.special import gammaln

from pymetrix._lazy import signal
from pymetrix._lazy import stats as sps

from ..errors import SpecificationError
from ..forms import Widget
from ..plugins import register
from .design import LinearDesign, linear_design, provenance
from .fitted import FittedEquation
from .numdiff import ml_covariance
from .params import point
from .._positional import positional

if TYPE_CHECKING:
    from ..data import Dataset
    from .equation import Equation

_LOG2PI = np.log(2 * np.pi)


def _lags(spec: int | Sequence[int], what: str) -> tuple[int, ...]:
    lags = tuple(range(1, spec + 1)) if isinstance(spec, int) else tuple(sorted(set(spec)))
    if any(lag < 1 for lag in lags):
        raise SpecificationError(f"{what} lags must be positive")
    return lags


@positional(2)
@dataclass(frozen=True)
class ARMA:
    """ARMA errors: ``ar`` and ``ma`` are orders, or lists of lags such as ``[1, 4]``."""
    maturity: ClassVar[str] = "stable"

    ar: Annotated[int | Sequence[int], Widget("text", help="AR order, or a list of lags such as [1, 4]")] = 0
    ma: Annotated[int | Sequence[int], Widget("text", help="MA order, or a list of lags")] = 0

    @property
    def ar_lags(self) -> tuple[int, ...]:
        return _lags(self.ar, "AR")

    @property
    def ma_lags(self) -> tuple[int, ...]:
        return _lags(self.ma, "MA")


Dist = Literal["normal", "t", "skewt", "ged"]


@positional(2)
@dataclass(frozen=True)
class GARCH:
    """Conditional variance: ``arch`` lags of squared errors, ``garch`` lags of the variance,
    ``asym`` GJR terms (extra weight on negative errors).

    Errors are normal, t, Hansen's (1994) skewed t (``eta``, ``lambda``) or the
    generalised error distribution (``nu``), each of variance 1, estimated natively
    (cross-checked against the arch package); ``backend="arch"`` uses arch.

    The variance before the sample is backcast (an exponentially weighted mean of the early squared errors, as
    arch does) or, with ``start="sample"``, the mean of all the squared errors at the parameters being tried (as
    R's rugarch and fGarch, and Bollerslev and Ghysels's (1996) benchmark as Fiorentini, Calzolari and Panattoni
    computed it). The two give the same estimates in long samples and differ in the third digit or so in short
    ones."""

    maturity: ClassVar[str] = "stable"
    example: ClassVar[str] = """
        import numpy as np
        import pandas as pd
        from pymetrix import GARCH, Dataset, Equation

        rng = np.random.default_rng(1)                           # simulated returns from a known GARCH(1, 1)
        r, h = np.zeros(1500), np.ones(1500)
        for t in range(1, 1500):                                 # omega 0.1, alpha 0.1, beta 0.85
            h[t] = 0.1 + 0.1 * r[t - 1] ** 2 + 0.85 * h[t - 1]
            r[t] = np.sqrt(h[t]) * rng.standard_normal()
        data = Dataset.from_frame(pd.DataFrame({"r": r}, index=pd.period_range("2020-01-01", periods=1500, freq="D", name="time")))
        fit = Equation("r ~ 1", variance=GARCH(1, 1)).fit(data)
        print(fit.summary())                                     # omega, alpha[1], beta[1] near the true values; their sum near 1: persistent volatility
        gjr = Equation("r ~ 1", variance=GARCH(1, 1, asym=1, dist="t")).fit(data)
        print(gjr.summary())                                     # gamma[1], the extra response to negative shocks, near 0: these shocks are symmetric
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("omega, alpha[i], beta[j]", ("the variance equation: a constant, the response to past squared shocks and the "
                                      "weight on past variance; const and others are the mean equation")),
        ("gamma[i], nu", ("gamma: the extra response to negative shocks (GJR); nu: the degrees of freedom of t "
                          "errors, small for fat tails (with GED errors its shape: 2 is normal, below 2 fat tails)")),
        ("eta, lambda", ("skewed-t errors: the degrees of freedom and the skewness, negative for a longer left "
                         "tail (0 is the t)")),
        ("std err", ("from the inverse Hessian; with method=ML(cov='white') the sandwich, robust to a wrong error "
                     "distribution")),
        ("fit.stats['persistence']", ("alpha + beta + gamma / 2: near 1, volatility shocks die out slowly; the fit "
                                      "keeps it at most 1")),
        ("fit.extra['volatility'], fit.extra['std_resid']", ("the conditional standard deviation and the standardised "
                                                             "residuals, on which the arch and ljung_box tests are "
                                                             "run")),
    )

    label: ClassVar[str] = "GARCH"
    topics: ClassVar[tuple[str, ...]] = ('garch',)
    references: ClassVar[tuple[str, ...]] = (
        ("Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. Econometrica 50(4), 987-1007. doi:10.2307/1912773"),
        "Hansen, B. E. (1994). Autoregressive conditional density estimation. International Economic Review 35(3), 705-730. doi:10.2307/2527081",
        ("Fiorentini, G., Calzolari, G. and Panattoni, L. (1996). Analytic derivatives and the computation of GARCH estimates. Journal of Applied Econometrics 11(4), 399-417."),
        "Nelson, D. B. (1991). Conditional heteroskedasticity in asset returns: a new approach. Econometrica 59(2), 347-370. doi:10.2307/2938260",
        "Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. Journal of Econometrics 31(3), 307-327. doi:10.1016/0304-4076(86)90063-1",
        ("Glosten, L. R., Jagannathan, R. and Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. Journal of Finance 48(5), 1779-1801. doi:10.1111/j.1540-6261.1993.tb05128.x"),
    )

    arch: Annotated[int, Widget("number", min=0, max=10, help="lags of the squared shocks (ARCH terms)")] = 1
    garch: Annotated[int, Widget("number", min=0, max=10, help="lags of the conditional variance (GARCH terms)")] = 1
    asym: Annotated[int, Widget("number", min=0, max=10, help="GJR terms: extra response to negative shocks")] = 0
    dist: Dist = "normal"
    backend: Annotated[Literal["native", "arch"], Widget("choice", advanced=True,
                       help="our implementation or the arch package")] = "native"
    start: Annotated[Literal["backcast", "sample"], Widget("choice", advanced=True,
                     help="the variance before the sample: backcast (as arch) or the mean squared error (as rugarch)")] = "backcast"

    @property
    def native(self) -> bool:
        return self.backend == "native"

    @property
    def libraries(self) -> tuple[str, ...]:
        """Libraries this configuration needs (the arch backend needs arch)."""
        return () if self.native else ("arch",)

    def fit(self, method: Any, eq: Equation, data: Dataset, design: LinearDesign) -> FittedEquation:
        if self.start not in ("backcast", "sample"):
            raise SpecificationError(f"start must be 'backcast' or 'sample', not {self.start!r}")
        if self.native:
            return _fit_garch(method, eq, data, design)
        if self.start != "backcast":
            raise SpecificationError("start='sample' is native only: the arch package backcasts the pre-sample variance")
        from ..ext.arch import fit_volatility

        return fit_volatility(method, eq, data, design)

    def forecast(self, fit: FittedEquation, data: Dataset, span: tuple[Any, Any], dynamic: bool, alpha: float) -> Any:
        backend = (getattr(fit.provenance, "backend", None) or {}).get("name")
        if backend != "arch":  # estimated natively: the native recursion below (the record says which, also once saved)
            return NotImplemented
        from ..ext.arch import forecast

        return forecast(fit, data, span, dynamic, alpha)




def estimate(method: Any, eq: Equation, data: Dataset, span: Any, where: Any, weights: Any, missing: str) -> FittedEquation:
    if weights:
        raise SpecificationError("ARMA errors and GARCH variances are estimated without weights: leave weights= empty")
    if data.kind != "time_series":
        raise SpecificationError("ARMA errors and GARCH variance need a single time series")
    d = linear_design(eq, data, span, where, None, missing, allow_empty=True)
    periods = d.index
    if len(pd.period_range(periods.min(), periods.max(), freq=periods.freq)) != len(periods):
        raise SpecificationError("ARMA and GARCH models need consecutive periods; the sample has gaps (missing values inside the span)")
    if eq.errors is not None and eq.variance is not None:
        return _fit_arma_garch(method, eq, data, d)
    if eq.errors is not None:
        return _fit_arma(method, eq, data, d)
    return eq.variance.fit(method, eq, data, d)


def _stats(n: int, k: int, loglike: float, **more: float) -> dict[str, float]:
    from . import criteria

    return {"nobs": float(n), "k": float(k), "loglike": float(loglike), "aic": criteria.aic(loglike, k), "bic": criteria.bic(loglike, k, n),
            "hq": criteria.hq(loglike, k, n), **more}


# ARMA errors


def constrain_stationary(x: np.ndarray) -> np.ndarray:
    """Map unconstrained values to the coefficients of a stationary AR polynomial
    (Monahan's transformation, as in statsmodels)."""
    r = x / np.sqrt(1 + x**2)
    n = len(r)
    y = np.zeros((n, n))
    for k in range(n):
        for i in range(k):
            y[k, i] = y[k - 1, i] + r[k] * y[k - 1, k - i - 1]
        y[k, k] = r[k]
    return -y[n - 1, :] if n else r


def _stationary(phi: np.ndarray) -> bool:
    if not len(phi) or not np.any(phi):
        return True
    return bool(np.all(np.abs(np.roots(np.r_[1.0, -phi])) < 1))


# how close the ARMA errors' state variance must be to its steady state, RR' (in units of sigma2), before
# ``arma_predict`` hands over to the linear filter: the predictions then differ from the Kalman filter's by rounding
_STEADY = 1e-14


def arma_predict(u: np.ndarray, known: np.ndarray, phi: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kalman one-step predictions of the ARMA errors ``u`` and their variances (in units of sigma2).

    Where ``known`` is False the observation is skipped, so predictions run on
    as multi-step forecasts from the last known value. Once the state's variance has reached its steady state and the
    errors are known to the end, the rest is the ARMA inversion, run by ``lfilter``.
    """
    T, R = _arma_state(phi, theta)
    r = len(R)
    Q = np.outer(R, R)
    P = solve_discrete_lyapunov(T, Q)
    a = np.zeros(r)
    n = len(u)
    pred, F = np.empty(n), np.empty(n)
    p, q = len(phi), len(theta)
    lags = max(p, q)
    known_on = np.flip(np.cumprod(np.flip(np.asarray(known, bool)))).astype(bool)  # known from t to the end
    for t in range(n):
        pred[t], F[t] = a[0], P[0, 0]
        # once the state's variance is RR' to rounding, the past errors are known exactly and the filter is the ARMA
        # inversion e_t = u_t - phi(L) u_t - theta(L) e_t: run that as one linear filter from here to the end
        if t >= lags and known_on[t - lags] and abs(P[0, 0] - 1.0) <= _STEADY and np.max(np.abs(P - Q)) <= _STEADY:
            b, c = np.r_[1.0, -np.asarray(phi, float)], np.r_[1.0, np.asarray(theta, float)]
            past_e = (u[t - q:t] - pred[t - q:t])[::-1]
            zi = signal.lfiltic(b, c, past_e, u[t - p:t][::-1])
            pred[t:] = u[t:] - signal.lfilter(b, c, u[t:], zi=zi)[0]
            F[t:] = P[0, 0]
            break
        if known[t]:
            K = (T @ P[:, 0]) / F[t]
            a = T @ a + K * (u[t] - a[0])
            P = T @ P @ T.T + Q - np.outer(K, K) * F[t]
        else:
            a = T @ a
            P = T @ P @ T.T + Q
    return pred, F


def _arma_state(phi: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``T`` and ``R`` of the ARMA errors' state (Harvey's form, as ``arma_predict``): u_t is the state's first entry."""
    p, q = len(phi), len(theta)
    r = max(p, q + 1)
    T = np.zeros((r, r))
    T[:p, 0] = phi
    T[:-1, 1:] += np.eye(r - 1)
    R = np.zeros(r)
    R[0] = 1.0
    R[1 : q + 1] = theta
    return T, R


def joint_predict(y: np.ndarray, mu: np.ndarray, before: np.ndarray, own: np.ndarray, phi: np.ndarray, theta: np.ndarray,
                  observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kalman predictions of y_t = mu_t + own_1 y_{t-1} + ... + own_m y_{t-m} + u_t with ARMA errors u_t, and their
    variances (in units of sigma2), from a state that holds both the error process and the equation's own lags.

    ``before`` are y_{-1}, ..., y_{-m} (known: the values before the first period); ``observed`` says which y_t are
    seen. Where y_t is not seen (a gap in the past, or the forecast span) its prediction is carried forward, and when
    observations return the state, the mean and its variance, is updated by them: a gap followed by complete data
    affects a forecast only as far as the data leave the state unknown (for AR errors, not at all once enough
    observations have returned)."""
    m = len(own)
    T, R = _arma_state(phi, theta)
    r = len(R)
    D = r + m
    A = np.zeros((D, D))
    A[:r, :r] = T
    A[r, :r] = T[0]  # y_t = mu_t + own . (y_{t-1}, ...) + u_t, u_t = T[0] alpha_{t-1} + e_t
    A[r, r:] = own
    for i in range(1, m):
        A[r + i, r + i - 1] = 1.0
    Rx = np.zeros(D)
    Rx[:r] = R
    Rx[r] = 1.0
    Q = np.outer(Rx, Rx)
    a = np.zeros(D)
    a[r:] = before
    P = np.zeros((D, D))
    P[:r, :r] = solve_discrete_lyapunov(T, np.outer(R, R))
    n = len(y)
    pred, F = np.empty(n), np.empty(n)
    for t in range(n):
        a = A @ a
        a[r] += mu[t]
        P = A @ P @ A.T + Q
        pred[t], F[t] = a[r], P[r, r]
        if observed[t]:
            K = P[:, r] / F[t]
            a = a + K * (y[t] - a[r])
            P = P - np.outer(K, P[r])
            P = (P + P.T) / 2
    return pred, F


def arma_filter(u: np.ndarray, phi: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One-step prediction errors ``v`` and their variances ``F`` (in units of sigma2)."""
    pred, F = arma_predict(u, np.ones(len(u), dtype=bool), phi, theta)
    return u - pred, F


def _fit_arma(method: Any, eq: Equation, data: Dataset, d: LinearDesign) -> FittedEquation:
    spec: ARMA = eq.errors  # type: ignore[assignment]
    ar_lags, ma_lags = spec.ar_lags, spec.ma_lags
    if not ar_lags and not ma_lags:
        raise SpecificationError("ARMA errors need at least one AR or MA lag")
    p, q = max(ar_lags, default=0), max(ma_lags, default=0)
    contiguous_ar, contiguous_ma = ar_lags == tuple(range(1, p + 1)), ma_lags == tuple(range(1, q + 1))
    y, X = d.y, d.X
    n, k = X.shape
    na, nm = len(ar_lags), len(ma_lags)

    def place(coefs: np.ndarray, lags: tuple[int, ...], size: int) -> np.ndarray:
        out = np.zeros(size)
        out[[lag - 1 for lag in lags]] = coefs
        return out

    def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a, m = x[k : k + na], x[k + na :]
        ar = constrain_stationary(a) if contiguous_ar else a
        ma = -constrain_stationary(m) if contiguous_ma else m
        return x[:k], ar, ma

    def concentrated(x: np.ndarray) -> float:
        beta, ar, ma = unpack(x)
        phi, theta = place(ar, ar_lags, p), place(ma, ma_lags, q)
        if not (_stationary(phi) and _stationary(-theta)):
            return -1e10
        v, F = arma_filter(y - X @ beta, phi, theta)
        s2 = np.mean(v**2 / F)
        return -n / 2 * (_LOG2PI + np.log(s2) + 1) - 0.5 * np.sum(np.log(F))

    beta0 = np.linalg.lstsq(X, y, rcond=None)[0] if k else np.zeros(0)
    result = minimize(lambda x: -concentrated(x) / n, np.r_[beta0, np.zeros(na + nm)], method="BFGS", options={"gtol": 1e-9, "maxiter": 5000})
    beta, ar, ma = unpack(result.x)
    phi, theta = place(ar, ar_lags, p), place(ma, ma_lags, q)
    v, F = arma_filter(y - X @ beta, phi, theta)
    s2 = float(np.mean(v**2 / F))
    estimate_ = np.r_[beta, ar, ma, s2]

    def loglike(psi: np.ndarray) -> np.ndarray:
        b, a_, m_, sig2 = psi[:k], psi[k : k + na], psi[k + na : k + na + nm], psi[-1]
        vv, FF = arma_filter(y - X @ b, place(a_, ar_lags, p), place(m_, ma_lags, q))
        return -0.5 * (_LOG2PI + np.log(sig2 * FF) + vv**2 / (sig2 * FF))

    cov = ml_covariance(method.cov, loglike, estimate_)
    names = d.names + [f"ar[{lag}]" for lag in ar_lags] + [f"ma[{lag}]" for lag in ma_lags] + ["sigma2"]
    ll = float(np.sum(loglike(estimate_)))
    resid = pd.Series(v, index=d.index, name="resid")
    tss = float(np.sum((y - y.mean()) ** 2))
    return FittedEquation(
        equation=eq,
        params=point(names, estimate_, cov),
        method=method,
        resid=resid,
        fitted=pd.Series(y - v, index=d.index, name="fitted"),
        stats=_stats(n, len(names), ll, se_regression=float(np.sqrt(s2)), r2=float(1 - np.sum(v**2) / tss),
                     durbin_watson=float(np.sum(np.diff(v) ** 2) / np.sum(v**2))),
        provenance=provenance(eq, method, data, d.index, d.dropped),
        design=pd.DataFrame(X, index=d.index, columns=d.names),
        extra={
            "converged": _converged(result),
            "model_df": na + nm,
            "std_resid": pd.Series(v / np.sqrt(s2 * F), index=d.index, name="std_resid"),
            "structural_resid": pd.Series(y - X @ beta, index=d.index, name="u"),
        },
    )


# GARCH


def backcast(e: np.ndarray) -> float:
    """Pre-sample variance: exponentially weighted mean of early squared errors (as in ``arch``)."""
    tau = min(75, len(e))
    w = 0.94 ** np.arange(tau)
    return float(np.sum(e[:tau] ** 2 * w / w.sum()))


def garch_variance(e: np.ndarray, omega: float, alpha: np.ndarray, gamma: np.ndarray, beta: np.ndarray, bc: float) -> np.ndarray:
    n = len(e)
    m = max(len(alpha), len(gamma), 1)
    E2 = np.r_[np.full(m, bc), e**2]
    N = np.r_[np.full(m, 0.5 * bc), e**2 * (e < 0)]
    c = np.full(n, omega)
    for i, a in enumerate(alpha, start=1):
        c += a * E2[m - i : m - i + n]
    for i, g in enumerate(gamma, start=1):
        c += g * N[m - i : m - i + n]
    if not len(beta):
        return c
    den = np.r_[1.0, -beta]
    return signal.lfilter([1.0], den, c, zi=signal.lfiltic([1.0], den, np.full(len(beta), bc)))[0]


# the standardised error distributions: names, starting values and bounds of their shape parameters
_DIST_PARAMS: dict[str, tuple[tuple[str, float, tuple[float, float]], ...]] = {
    "normal": (),
    "t": (("nu", 8.0, (2.05, 500.0)),),
    "skewt": (("eta", 8.0, (2.05, 300.0)), ("lambda", 0.0, (-0.995, 0.995))),
    "ged": (("nu", 1.5, (1.01, 500.0)),),
}


def _skewt_constants(eta: float, lam: float) -> tuple[float, float, float]:
    """Hansen's (1994) a, b and c for the skewed t of mean 0 and variance 1."""
    c = np.exp(gammaln((eta + 1) / 2) - gammaln(eta / 2)) / np.sqrt(np.pi * (eta - 2))
    a = 4 * lam * c * (eta - 2) / (eta - 1)
    return a, np.sqrt(1 + 3 * lam**2 - a**2), c


def _ged_scale(nu: float) -> float:
    """The scale that gives the generalised error distribution of shape ``nu`` variance 1."""
    return float(np.exp(0.5 * (gammaln(1 / nu) - gammaln(3 / nu))))


def std_logpdf(z: np.ndarray, dist: str, shape: Sequence[float] = ()) -> np.ndarray:
    """The log density of standardised errors ``z`` (mean 0, variance 1): ``normal``, ``t`` (shape nu),
    ``skewt`` (Hansen's 1994 skewed t: eta, lambda) or ``ged`` (the generalised error distribution: nu)."""
    z = np.asarray(z, dtype=float)
    if dist == "normal":
        return -0.5 * (_LOG2PI + z**2)
    if dist == "t":
        nu = shape[0]
        c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
        return c - (nu + 1) / 2 * np.log1p(z**2 / (nu - 2))
    if dist == "skewt":
        eta, lam = shape
        a, b, c = _skewt_constants(eta, lam)
        side = np.where(z < -a / b, 1 - lam, 1 + lam)
        return np.log(b) + np.log(c) - (eta + 1) / 2 * np.log1p(((b * z + a) / side) ** 2 / (eta - 2))
    if dist == "ged":
        nu = shape[0]
        lam = _ged_scale(nu) * 2 ** (-1 / nu)  # exp(-|z / lam|^nu / 2), as Nelson (1991) writes it
        return np.log(nu) - 0.5 * np.abs(z / lam) ** nu - np.log(lam) - (1 + 1 / nu) * np.log(2) - gammaln(1 / nu)
    raise SpecificationError(f"unknown error distribution {dist!r}")


def std_ppf(q: Any, dist: str, shape: Sequence[float] = ()) -> np.ndarray:
    """Quantiles of the standardised errors (see ``std_logpdf``)."""
    q = np.asarray(q, dtype=float)
    if dist == "normal":
        return sps.norm.ppf(q)
    if dist == "t":
        nu = shape[0]
        return sps.t.ppf(q, nu) * np.sqrt((nu - 2) / nu)
    if dist == "skewt":
        eta, lam = shape
        a, b, _ = _skewt_constants(eta, lam)
        k = np.sqrt((eta - 2) / eta)
        lower = q < (1 - lam) / 2
        inner = np.where(lower, q / (1 - lam), 0.5 + (q - (1 - lam) / 2) / (1 + lam))
        return np.where(lower, 1 - lam, 1 + lam) / b * k * sps.t.ppf(inner, eta) - a / b
    if dist == "ged":
        nu = shape[0]
        return sps.gennorm.ppf(q, nu) * _ged_scale(nu)
    raise SpecificationError(f"unknown error distribution {dist!r}")


def negative_share(dist: str, shape: Sequence[float] = ()) -> float:
    """E[z^2 1(z < 0)] for standardised errors z: 1/2 when they are symmetric (the GJR term's expectation)."""
    if dist != "skewt" or not shape[1]:
        return 0.5
    from scipy.integrate import quad

    a, b, _ = _skewt_constants(*shape)
    f = lambda z: z**2 * np.exp(std_logpdf(np.array([z]), dist, shape)[0])  # noqa: E731
    return float(quad(f, -np.inf, -a / b)[0] + quad(f, -a / b, 0.0)[0]) if -a / b < 0 else float(quad(f, -np.inf, 0.0)[0])


class _ShapeScale:
    """The skewed t's eta is optimised as 1 / eta: the likelihood is nearly flat in eta itself when the tails are
    thin, and numerical gradients there are noise. Other parameters pass through."""

    def __init__(self, dist: str, at: int) -> None:
        self.at = at if dist == "skewt" else None

    def inner(self, x: np.ndarray) -> np.ndarray:
        x = np.array(x, dtype=float)
        if self.at is not None:
            x[self.at] = 1 / x[self.at]
        return x

    outer = inner  # 1 / (1 / eta)

    def bounds(self, bounds: list[Any]) -> list[Any]:
        if self.at is None:
            return bounds
        lo, hi = bounds[self.at]
        return [*bounds[: self.at], (1 / hi, 1 / lo), *bounds[self.at + 1 :]]


def _garch_loglike(e: np.ndarray, s2: np.ndarray, dist: str = "normal", shape: Sequence[float] = ()) -> np.ndarray:
    return std_logpdf(e / np.sqrt(s2), dist, shape) - 0.5 * np.log(s2)


def _fit_garch(method: Any, eq: Equation, data: Dataset, d: LinearDesign) -> FittedEquation:
    spec: GARCH = eq.variance  # type: ignore[assignment]
    if spec.arch < 1 and spec.asym < 1:
        raise SpecificationError("GARCH needs at least one arch or asym term")
    y, X = d.y, d.X
    n, k = X.shape
    qa, qg, qb = spec.arch, spec.asym, spec.garch
    shape_params = _DIST_PARAMS[spec.dist]
    nd = len(shape_params)
    beta0 = np.linalg.lstsq(X, y, rcond=None)[0] if k else np.zeros(0)
    e0 = y - X @ beta0
    v0 = float(np.var(e0))
    bc = backcast(e0)

    def unpack(x: np.ndarray):
        i = k
        omega = x[i]
        alpha = x[i + 1 : i + 1 + qa]
        gamma = x[i + 1 + qa : i + 1 + qa + qg]
        beta = x[i + 1 + qa + qg : i + 1 + qa + qg + qb]
        return x[:k], omega, alpha, gamma, beta, x[len(x) - nd :]

    def presample(e: np.ndarray) -> float:
        return float(np.mean(e ** 2)) if spec.start == "sample" else bc

    def loglike(x: np.ndarray) -> np.ndarray:
        b, omega, alpha, gamma, beta, shape = unpack(x)
        e = y - X @ b
        s2 = garch_variance(e, omega, alpha, gamma, beta, presample(e))
        if np.any(s2 <= 0) or not np.all(np.isfinite(s2)):
            return np.full(n, -1e10)
        return _garch_loglike(e, s2, spec.dist, shape)

    persistence0 = 0.9 if qb else 0.3
    x0 = np.r_[
        beta0,
        v0 * (1 - persistence0),
        np.full(qa, (0.1 if qb else 0.3) / max(qa, 1)),
        np.zeros(qg),
        np.full(qb, 0.8 / max(qb, 1)),
        [start for _, start, _ in shape_params],
    ]
    bounds = ([(None, None)] * k + [(1e-12 * v0, 10 * v0)] + [(0.0, 1.0)] * qa + [(-1.0, 2.0)] * qg
              + [(0.0, 1.0)] * qb + [bound for _, _, bound in shape_params])

    def persistence(x: np.ndarray) -> float:
        _, _, alpha, gamma, beta, _ = unpack(x)
        return float(np.sum(alpha) + 0.5 * np.sum(gamma) + np.sum(beta))

    constraints = [{"type": "ineq", "fun": lambda x: 1.0 - persistence(x)}]
    for i in range(min(qa, qg)):
        constraints.append({"type": "ineq", "fun": lambda x, i=i: unpack(x)[2][i] + unpack(x)[3][i]})
    inner = _ShapeScale(spec.dist, len(x0) - nd)
    result = minimize(lambda x: -np.sum(loglike(inner.outer(x))) / n, inner.inner(x0), method="SLSQP",
                      bounds=inner.bounds(bounds), constraints=constraints, options={"ftol": 1e-12, "maxiter": 2000})
    if not result.success:
        raise RuntimeError(f"GARCH estimation did not converge: {result.message}")
    x = inner.outer(result.x)
    cov = ml_covariance(method.cov, loglike, x)
    b, omega, alpha, gamma, beta, _ = unpack(x)
    e = y - X @ b
    bc = presample(e)
    s2 = garch_variance(e, omega, alpha, gamma, beta, bc)
    names = (d.names + ["omega"] + [f"alpha[{i}]" for i in range(1, qa + 1)] + [f"gamma[{i}]" for i in range(1, qg + 1)]
             + [f"beta[{i}]" for i in range(1, qb + 1)] + [name for name, _, _ in shape_params])
    ll = float(np.sum(loglike(x)))
    return FittedEquation(
        equation=eq,
        params=point(names, x, cov),
        method=method,
        resid=pd.Series(e, index=d.index, name="resid"),
        fitted=pd.Series(y - e, index=d.index, name="fitted"),
        stats=_stats(n, len(names), ll, persistence=persistence(x)),
        provenance=provenance(eq, method, data, d.index, d.dropped),
        design=pd.DataFrame(X, index=d.index, columns=d.names),
        extra={
            "converged": _converged(result),
            "volatility": pd.Series(np.sqrt(s2), index=d.index, name="volatility"),
            "std_resid": pd.Series(e / np.sqrt(s2), index=d.index, name="std_resid"),
            "backcast": bc,
        },
    )


# ARMA errors with GARCH variance


def _arma_polynomials(spec: ARMA, ar: np.ndarray, ma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    phi, theta = np.zeros(max(spec.ar_lags, default=0)), np.zeros(max(spec.ma_lags, default=0))
    phi[[lag - 1 for lag in spec.ar_lags]] = ar
    theta[[lag - 1 for lag in spec.ma_lags]] = ma
    return phi, theta


def arma_innovations(u: np.ndarray, phi: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """The innovations of ARMA errors ``u``, conditional on the first p values, with errors before them zero:
    ``e(t) = u(t) - sum phi(i) u(t-i) - sum theta(j) e(t-j)``, for t = p, ..., n - 1."""
    p = len(phi)
    w = u[p:] - sum(phi[i] * u[p - 1 - i : len(u) - 1 - i] for i in range(p)) if p else u.copy()
    return signal.lfilter([1.0], np.r_[1.0, theta], w) if len(theta) else np.asarray(w, dtype=float)


def _fit_arma_garch(method: Any, eq: Equation, data: Dataset, d: LinearDesign) -> FittedEquation:
    from scipy.optimize import least_squares

    arma: ARMA = eq.errors  # type: ignore[assignment]
    spec: GARCH = eq.variance  # type: ignore[assignment]
    if not spec.native:
        raise SpecificationError("ARMA errors with GARCH variance are estimated natively: the arch backend is for "
                                 "GARCH alone")
    if spec.arch < 1 and spec.asym < 1:
        raise SpecificationError("GARCH needs at least one arch or asym term")
    ar_lags, ma_lags = arma.ar_lags, arma.ma_lags
    if not ar_lags and not ma_lags:
        raise SpecificationError("ARMA errors need at least one AR or MA lag")
    y, X = d.y, d.X
    n, k = X.shape
    na, nm = len(ar_lags), len(ma_lags)
    p = max(ar_lags, default=0)
    if n - p < 30:
        raise SpecificationError(f"{n - p} observations after the first {p}: too few for ARMA errors with GARCH variance")
    qa, qg, qb = spec.arch, spec.asym, spec.garch
    shape_params = _DIST_PARAMS[spec.dist]
    nd = len(shape_params)

    def innovations(z: np.ndarray) -> np.ndarray:
        phi, theta = _arma_polynomials(arma, z[k : k + na], z[k + na : k + na + nm])
        return arma_innovations(y - X @ z[:k], phi, theta)

    beta0 = np.linalg.lstsq(X, y, rcond=None)[0] if k else np.zeros(0)
    css = least_squares(innovations, np.r_[beta0, np.zeros(na + nm)], method="lm", xtol=1e-12, ftol=1e-12)
    e0 = innovations(css.x)
    bc = backcast(e0)
    v0 = float(np.mean(e0 ** 2))
    m = k + na + nm

    def presample(e: np.ndarray) -> float:
        return float(np.mean(e ** 2)) if spec.start == "sample" else bc

    def unpack(x: np.ndarray):
        i = m
        return (x[:m], x[i], x[i + 1 : i + 1 + qa], x[i + 1 + qa : i + 1 + qa + qg],
                x[i + 1 + qa + qg : i + 1 + qa + qg + qb], x[len(x) - nd :])

    def admissible(z: np.ndarray) -> bool:
        phi, theta = _arma_polynomials(arma, z[k : k + na], z[k + na : k + na + nm])
        return _stationary(phi) and _stationary(-theta)

    def loglike(x: np.ndarray) -> np.ndarray:
        z, omega, alpha, gamma, beta, shape = unpack(x)
        if not admissible(z):
            return np.full(n - p, -1e10)
        e = innovations(z)
        s2 = garch_variance(e, omega, alpha, gamma, beta, presample(e))
        if np.any(s2 <= 0) or not np.all(np.isfinite(s2)):
            return np.full(n - p, -1e10)
        return _garch_loglike(e, s2, spec.dist, shape)

    persistence0 = 0.9 if qb else 0.3
    x0 = np.r_[css.x if admissible(css.x) else np.r_[beta0, np.zeros(na + nm)], v0 * (1 - persistence0),
               np.full(qa, (0.1 if qb else 0.3) / max(qa, 1)), np.zeros(qg), np.full(qb, 0.8 / max(qb, 1)), [start for _, start, _ in shape_params]]
    bounds = ([(None, None)] * m + [(1e-12 * v0, 10 * v0)] + [(0.0, 1.0)] * qa + [(-1.0, 2.0)] * qg
              + [(0.0, 1.0)] * qb + [bound for _, _, bound in shape_params])

    def persistence(x: np.ndarray) -> float:
        _, _, alpha, gamma, beta, _ = unpack(x)
        return float(np.sum(alpha) + 0.5 * np.sum(gamma) + np.sum(beta))

    constraints = [{"type": "ineq", "fun": lambda x: 1.0 - persistence(x)}]
    for i in range(min(qa, qg)):
        constraints.append({"type": "ineq", "fun": lambda x, i=i: unpack(x)[2][i] + unpack(x)[3][i]})
    inner = _ShapeScale(spec.dist, len(x0) - nd)
    result = minimize(lambda x: -np.sum(loglike(inner.outer(x))) / (n - p), inner.inner(x0), method="SLSQP",
                      bounds=inner.bounds(bounds), constraints=constraints, options={"ftol": 1e-12, "maxiter": 3000})
    if not result.success:
        raise RuntimeError(f"ARMA-GARCH estimation did not converge: {result.message}")
    x = inner.outer(result.x)
    cov = ml_covariance(method.cov, loglike, x)
    z, omega, alpha, gamma, beta, _ = unpack(x)
    e = innovations(z)
    bc = presample(e)
    s2 = garch_variance(e, omega, alpha, gamma, beta, bc)
    names = (d.names + [f"ar[{lag}]" for lag in ar_lags] + [f"ma[{lag}]" for lag in ma_lags] + ["omega"]
             + [f"alpha[{i}]" for i in range(1, qa + 1)] + [f"gamma[{i}]" for i in range(1, qg + 1)]
             + [f"beta[{i}]" for i in range(1, qb + 1)] + [name for name, _, _ in shape_params])
    ll = float(np.sum(loglike(x)))
    index = d.index[p:]
    u = y - X @ z[:k]
    tss = float(np.sum((y[p:] - y[p:].mean()) ** 2))
    return FittedEquation(
        equation=eq,
        params=point(names, x, cov),
        method=method,
        resid=pd.Series(e, index=index, name="resid"),
        fitted=pd.Series(y[p:] - e, index=index, name="fitted"),
        stats=_stats(n - p, len(names), ll, persistence=persistence(x), r2=float(1 - np.sum(e ** 2) / tss) if tss else float("nan")),
        provenance=provenance(eq, method, data, index, d.dropped, read=d.index),  # the conditioned-on periods' data too
        design=pd.DataFrame(X, index=d.index, columns=d.names),
        extra={
            "converged": _converged(result),
            "model_df": na + nm,
            "volatility": pd.Series(np.sqrt(s2), index=index, name="volatility"),
            "std_resid": pd.Series(e / np.sqrt(s2), index=index, name="std_resid"),
            "structural_resid": pd.Series(u, index=d.index, name="u"),
            "backcast": bc,
            "conditioning": p,  # the first p periods are conditioned on
        },
    )


def _forecast_arma_garch(fit: FittedEquation, u: np.ndarray, known: np.ndarray, values: dict[str, float], dynamic: bool,
                         own: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Forecasts of ARMA errors with GARCH variance: the predicted errors and their variances, from the first
    estimation period (the first p periods conditioned on, as in estimation). ``own`` are the coefficients on lags
    of the left-hand side among the regressors, whose dynamics the dynamic variances include."""
    arma: ARMA = fit.equation.errors  # type: ignore[assignment]
    phi, theta = _arma_polynomials(arma, np.array([values[f"ar[{lag}]"] for lag in arma.ar_lags]),
                                   np.array([values[f"ma[{lag}]"] for lag in arma.ma_lags]))
    p, q, n = len(phi), len(theta), len(u)
    u = u.copy()
    e, pred = np.zeros(n), np.zeros(n)
    for t in range(p, n):
        pred[t] = sum(phi[i] * u[t - 1 - i] for i in range(p)) + sum(theta[j] * e[t - 1 - j] for j in range(q) if t - 1 - j >= p)
        if known[t]:
            e[t] = u[t] - pred[t]
        else:
            u[t] = pred[t]
    h = np.full(n, np.nan)
    h[p:] = _garch_path(fit, e[p:], known[p:], values)
    var = h.copy()
    if dynamic and not known[p:].all():
        psi = _psi_weights(_ar_product(phi, own), theta, n)
        origin = p + int(np.argmin(known[p:]))  # the first unknown period: steps are counted from it
        for t in range(origin, n):
            j = np.arange(t - origin + 1)
            var[t] = float(np.sum(psi[j] ** 2 * h[t - j]))
    return pred, var


def _psi_weights(phi: np.ndarray, theta: np.ndarray, n: int) -> np.ndarray:
    """The MA(infinity) weights of an ARMA process: psi(0) = 1."""
    psi = np.zeros(n)
    psi[0] = 1.0
    for j in range(1, n):
        psi[j] = (theta[j - 1] if j - 1 < len(theta) else 0.0) + sum(phi[i] * psi[j - 1 - i] for i in range(min(len(phi), j)))
    return psi


def _ar_product(phi: np.ndarray, own: np.ndarray | None) -> np.ndarray:
    """The AR coefficients of (1 - phi(L)) (1 - own(L)): ARMA errors under an equation with lags of its left-hand side."""
    if own is None or not len(own):
        return phi
    return -np.convolve(np.r_[1.0, -phi], np.r_[1.0, -own])[1:]


def _variance_ahead(psi: np.ndarray, h: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Dynamic forecast variances, sum of psi(j)^2 h(t - j) over the steps from the first unknown period."""
    var = h.copy()
    if not known.all():
        origin = int(np.argmin(known))
        for t in range(origin, len(h)):
            j = np.arange(t - origin + 1)
            var[t] = float(np.sum(psi[j] ** 2 * h[t - j]))
    return var


def _lhs_lags(eq: Any, dependent: str) -> dict[str, int] | None:
    """The regressors that are lags of the left-hand side, {term label: lag}; None when the dependent variable
    enters a regressor in any other way."""
    found = {}
    for term in eq.terms:
        if dependent not in term.expr.variables():
            continue
        lags = [n.lag for n in term.expr.refs()]
        k = min(n.lag for n in eq.lhs.refs()) - min(lags)
        if k < 1 or term.expr != eq.lhs.shift(-k):
            return None
        found[term.label] = k
    return found


def _forecast_through_model(fit: FittedEquation, data: Dataset, span: tuple[Any, Any], index: pd.PeriodIndex) -> pd.DataFrame:
    """A dynamic forecast solved as a one-equation model, for regressors that are functions of the dependent
    variable other than lags of the left-hand side; without standard errors (stochastic simulation of the model
    gives its distribution)."""
    from ..expr import evaluate
    from ..models import Model

    eq = fit.equation
    dependent = eq.require_dependent()
    solved = Model([fit]).solve(data, span).solved().frame[dependent]
    frame = data.frame.copy()
    frame.loc[solved.index, dependent] = solved.to_numpy()
    full = type(data)(frame, data.axes, data.variables)
    lhs = pd.Series(np.broadcast_to(np.asarray(evaluate(eq.lhs, full.lagged), dtype=float), (len(frame),)), index=frame.index)
    actual = pd.Series(np.broadcast_to(np.asarray(evaluate(eq.lhs, data.lagged), dtype=float), (len(frame),)), index=frame.index)
    point = lhs.reindex(index).to_numpy()
    nan = np.full(len(index), np.nan)
    return pd.DataFrame({"forecast": point, "se": nan, "lower": nan, "upper": nan, "actual": actual.reindex(index).to_numpy()}, index=index)


# forecasting


def refuse_simulation_options(uncertainty: str = "auto", draws: Any = None, seed: Any = 0, errors: str = "normal") -> None:
    """An ARMA-error or GARCH forecast's intervals are analytic, for the shocks only: the options of a simulated
    forecast are refused, not ignored."""
    given = [name for name, value, default in (("uncertainty='simulation'", uncertainty, "auto"), ("draws", draws, None),
                                               ("seed", seed, 0), ("errors='bootstrap'", errors, "normal"))
             if value != default and not (name.startswith("uncertainty") and value == "analytic")]
    if given:
        raise SpecificationError(
            f"unsupported for an equation with ARMA errors or GARCH variance: {', '.join(given)}. Its forecast "
            "intervals are analytic and reflect shock uncertainty only, not coefficient uncertainty, and are not "
            "simulated: leave these options out")


def forecast(fit: FittedEquation, data: Dataset, span: tuple[Any, Any], dynamic: bool, alpha: float) -> Dataset:
    """Forecasts of the left-hand side for an equation with ARMA errors or GARCH variance.

    The recursions start at the first estimation period, so forecasts condition
    on all data before the span (static: one step ahead from actual data;
    dynamic: multi-step from the start of the span). Standard errors reflect
    shock uncertainty only, not parameter uncertainty.
    """
    from ..data import Dataset
    from ..expr import evaluate

    eq = fit.equation
    if data.kind != "time_series":
        raise SpecificationError("forecasting needs a single time series")
    hook = getattr(eq.variance, "forecast", None)
    if hook is not None:
        out = hook(fit, data, span, dynamic, alpha)
        if out is not NotImplemented:
            return out
    freq = data.frame.index.freq
    from ..data.sample import as_span
    span = as_span(span)  # '1990Q1:2019Q4' or a pair
    from .._calendar import span_end
    start, end = pd.Period(str(span[0]), freq=freq), span_end(span[1], freq)
    first = pd.Period(fit.provenance.sample[0], freq=freq)  # type: ignore[union-attr]
    if start <= first:
        raise SpecificationError(f"the forecast span must start after the first estimation period, {first}")
    dependent = eq.require_dependent()
    own_lags = _lhs_lags(eq, dependent) if dynamic else {}
    periods = pd.period_range(first, end, freq=freq, name=data.time_axis.name)  # type: ignore[union-attr]
    if own_lags is None:
        frame = _forecast_through_model(fit, data, span, periods)
        note = " Other regressors depend on the dependent variable than lags of the left-hand side: no standard errors."
        return _forecast_dataset(frame[np.asarray(periods >= start)], data, eq, dynamic, alpha, note, intervals="none")
    # evaluated with the data's earlier periods, so lags at the first estimation period are known
    lo = min(data.frame.index[0], first)
    ds = Dataset(data.frame.reindex(pd.period_range(lo, end, freq=freq, name=data.time_axis.name)), data.axes, data.variables)
    values = fit.params.as_dict()
    coefs = {k: values[k] for k in fit.design.columns}  # type: ignore[union-attr]

    def path(expr: Any, params: Any = None, whole: bool = False) -> np.ndarray:
        out = np.broadcast_to(np.asarray(evaluate(expr, ds.lagged, params), dtype=float), (len(ds.frame),)).copy()
        return out if whole else out[-len(periods):]

    y = path(eq.lhs)
    in_span = np.asarray(periods >= start)
    # regressors that are lags of the left-hand side are carried forward from its forecasts; the rest, mu, are given
    own = np.zeros(max(own_lags.values(), default=0))
    for label, k in own_lags.items():
        own[k - 1] += values[label]
    # the terms other than the left-hand side's own lags (left out, not multiplied by zero: a missing lag is not a
    # missing regressor)
    mu = (np.full(len(periods), coefs["const"]) if eq.intercept else np.zeros(len(periods))) + sum(
        (coefs[t.label] * path(t.expr) for t in eq.terms if t.label not in own_lags), np.zeros(len(periods)))
    if not np.all(np.isfinite(mu[in_span])):
        raise SpecificationError("regressors are missing for some forecast periods")
    lagged = sum((own[k - 1] * path(eq.lhs.shift(-k)) for k in range(1, len(own) + 1)), np.zeros(len(periods)))
    # an error is known where its structural residual is: the left-hand side, its lags and the regressors all there
    resid = y - mu - lagged
    known = np.isfinite(resid) & (~in_span if dynamic else True)
    u = np.where(known, resid, 0.0)
    gap = ~known & ~in_span  # errors unknown before the forecast span (missing data after the estimation start)
    joint = dynamic and bool(own_lags) and eq.errors is not None and eq.variance is None

    def refuse_gaps(what: str) -> None:
        if gap.any():
            shown = ", ".join(str(periods[i]) for i in np.flatnonzero(gap)[:5])
            raise SpecificationError(f"a dynamic forecast {what} needs complete data from the first estimation period to "
                                     f"the start of the forecast span: the equation's error is unknown in {shown}")

    if eq.errors is not None and eq.variance is not None:
        conditioning = int(fit.extra.get("conditioning", 0))
        if start < first + conditioning:
            raise SpecificationError(f"the forecast span must start after the first {conditioning} estimation periods, which are conditioned on")
        if dynamic:
            refuse_gaps("with ARMA errors and GARCH variance")
        pred, var = _forecast_arma_garch(fit, u, known, values, dynamic, own)
        lo, hi = _error_quantiles(eq.variance, values, alpha)
    elif eq.errors is not None:
        spec: ARMA = eq.errors
        phi = np.zeros(max(spec.ar_lags, default=0))
        theta = np.zeros(max(spec.ma_lags, default=0))
        for lag in spec.ar_lags:
            phi[lag - 1] = values[f"ar[{lag}]"]
        for lag in spec.ma_lags:
            theta[lag - 1] = values[f"ma[{lag}]"]
        if joint:  # the equation's own lags and the errors in one state: exact with gaps before the span
            z = path(eq.lhs, whole=True)
            offset = len(z) - len(periods)
            before = np.array([z[offset - k] if offset - k >= 0 else np.nan for k in range(1, len(own) + 1)])
            if not np.all(np.isfinite(before)):
                raise SpecificationError("the left-hand side's lags at the first estimation period are missing")
            if not np.all(np.isfinite(mu[~in_span])):
                shown = ", ".join(str(periods[i]) for i in np.flatnonzero(~np.isfinite(mu) & ~in_span)[:5])
                raise SpecificationError(f"a dynamic forecast with ARMA errors needs the regressors from the first estimation "
                                         f"period to the start of the forecast span: they are missing in {shown}")
            observed = np.isfinite(y) & ~in_span
            pred, F = joint_predict(np.where(observed, y, 0.0), mu, before, own, phi, theta, observed)
            var = values["sigma2"] * F
        else:
            pred, F = arma_predict(u, known, phi, theta)
            var = values["sigma2"] * F
        hi = sps.norm.ppf(1 - alpha / 2)
        lo = -hi
    else:
        var = _garch_path(fit, u, known, values)
        pred = np.zeros(len(u))
        if own_lags:
            refuse_gaps("of an equation with its own lags and GARCH variance")
            var = _variance_ahead(_psi_weights(own, np.zeros(0), len(u)), var, known)
        lo, hi = _error_quantiles(eq.variance, values, alpha)
    mean = pred if joint else mu + lagged + pred
    if own_lags and dynamic and not joint:  # each forecast of the left-hand side feeds the next period's lags
        z = path(eq.lhs, whole=True)
        offset = len(z) - len(periods)
        for t in np.flatnonzero(in_span):
            mean[t] = mu[t] + sum(own[k - 1] * z[offset + t - k] for k in range(1, len(own) + 1)) + pred[t]
            z[offset + t] = mean[t]

    se = np.sqrt(var)
    frame = pd.DataFrame(
        {"forecast": mean, "se": se, "lower": mean + lo * se, "upper": mean + hi * se,
         "actual": np.where(np.isfinite(y), y, np.nan)},
        index=periods,
    )
    if eq.variance is not None:
        frame.insert(2, "variance", var)
    # beyond one step ahead a GARCH forecast error is a mixture over the future variances: the bands approximate
    multi_step = eq.variance is not None and dynamic and int(in_span.sum()) > 1
    return _forecast_dataset(frame[in_span], data, eq, dynamic, alpha, approximate=multi_step)


def _error_quantiles(spec: GARCH, values: dict[str, float], alpha: float) -> tuple[float, float]:
    """The standardised errors' alpha / 2 and 1 - alpha / 2 quantiles (asymmetric for skewed-t errors). Beyond one
    step ahead the forecast errors are mixtures, so these bounds are approximate there, as for t errors."""
    shape = [values[name] for name, _, _ in _DIST_PARAMS[spec.dist]]
    lo, hi = std_ppf([alpha / 2, 1 - alpha / 2], spec.dist, shape)
    return float(lo), float(hi)


GARCH_BANDS_NOTE = ("Beyond one step ahead the GARCH bands are an approximation: the one-step error quantiles times the "
                    "forecast standard error, whereas the multi-step forecast error is a mixture over the future variances, "
                    "with fatter tails, so the bands' coverage under the fitted model differs from the nominal level.")


def _forecast_dataset(frame: pd.DataFrame, data: Dataset, eq: Any, dynamic: bool, alpha: float, note: str = "", *,
                      intervals: str = "analytic", approximate: bool = False) -> Dataset:
    """The forecast with what its intervals are in its metadata: ``meta.extra`` records the point (the forecast
    mean), the interval method (``"analytic"``; ``"analytic, approximate beyond one step"`` for multi-step GARCH
    bands, with ``interval_note`` saying why; ``"none"``), their coverage and the uncertainty they reflect (the
    shocks only)."""
    from .._lineage import SHOCKS_ONLY
    from .._lineage import intervals as coverage_of
    from ..data import Dataset
    from ..metadata import DatasetMeta

    kind = "Dynamic" if dynamic else "Static (one-step-ahead)"
    extra: dict[str, Any] = {**coverage_of(alpha, SHOCKS_ONLY), "point": "mean",
                             "intervals": "analytic, approximate beyond one step" if approximate else intervals}
    if approximate:
        extra["interval_note"] = GARCH_BANDS_NOTE
    meta = DatasetMeta(title=f"{kind} forecast: {eq.text}",
                       description="Intervals reflect shock uncertainty only, not parameter uncertainty." + note
                       + (" " + GARCH_BANDS_NOTE if approximate else ""), extra=extra)
    return Dataset(frame, data.axes, meta=meta)


def _garch_path(fit: FittedEquation, e: np.ndarray, known: np.ndarray, values: dict[str, float]) -> np.ndarray:
    """Conditional variances; where an error is unknown its square is replaced by its expectation."""
    spec: GARCH = fit.equation.variance
    omega = values["omega"]
    alpha = [values[f"alpha[{i}]"] for i in range(1, spec.arch + 1)]
    gamma = [values[f"gamma[{i}]"] for i in range(1, spec.asym + 1)]
    beta = [values[f"beta[{i}]"] for i in range(1, spec.garch + 1)]
    bc = fit.extra["backcast"]
    share = negative_share(spec.dist, [values[name] for name, _, _ in _DIST_PARAMS[spec.dist]]) if gamma else 0.5
    m = max(len(alpha), len(gamma), len(beta), 1)
    e2, neg, s2 = [bc] * m, [0.5 * bc] * m, [bc] * m
    out = np.empty(len(e))
    for t in range(len(e)):
        value = omega + sum(a * e2[-i] for i, a in enumerate(alpha, 1)) + sum(g * neg[-i] for i, g in enumerate(gamma, 1)) + sum(b * s2[-j] for j, b in enumerate(beta, 1))
        out[t] = value
        if known[t]:
            e2.append(e[t] ** 2)
            neg.append(e[t] ** 2 if e[t] < 0 else 0.0)
        else:  # E[e^2] = sigma2, E[e^2 1(e<0)] = sigma2 / 2 for symmetric shocks (skewed t: its own share)
            e2.append(value)
            neg.append(share * value)
        s2.append(value)
    return out


register("variances", GARCH)
register("variances", GARCH, name="gjr_garch", label="GJR-GARCH", preset={"asym": 1})


def _converged(result: Any, tol: float = 1e-5) -> bool:
    """Whether a SciPy optimisation reached an optimum: it says so, or it stopped for lack of precision (BFGS's
    "precision loss" at a strict tolerance) with the gradient essentially zero."""
    if result.success:
        return True
    jac = getattr(result, "jac", None)
    return jac is not None and bool(np.all(np.isfinite(jac))) and float(np.max(np.abs(jac))) < tol
