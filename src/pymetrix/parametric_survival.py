"""Parametric duration models: exponential, Weibull, log-normal and log-logistic regressions by maximum likelihood,
with right censoring and delayed entry (left truncation).

    fit = duration_model(data, "weeks", "arrest", ["fin", "age", "prio"], dist="weibull")             # AFT form
    fit.summary(); fit.ancillary()                       # coefficients; sigma and the shape 1/sigma
    duration_model(data, "weeks", "arrest", ["fin", "age"], dist="weibull", form="ph").hazard_ratios()
    fit.predict(what="median"); fit.curves(at={"fin": [0, 1]}).plot()

The accelerated failure time (AFT) form is log T = x'beta + sigma e, the error e standard extreme-value (minimum) for
the Weibull (sigma = 1: the exponential), normal for the log-normal and logistic for the log-logistic, so
S(t | x) = S_e((log t - x'beta) / sigma): exp(coefficient) multiplies the time to the event. The Weibull and the
exponential are also proportional-hazards models, h(t | x) = p t^(p-1) exp(x'b) with shape p = 1 / sigma and
b = -beta / sigma (form="ph", standard errors by the delta method): exp(coefficient) is then the hazard ratio. These
are Stata's streg parametrisations (ln_p for the Weibull's shape in PH form; sigma, gamma for the others in AFT form
as log sigma here).

Each subject adds log f(t) if the event happened and log S(t) if censored; with an entry time e > 0, minus log S(e)
(only those surviving to e are seen). Maximised by BFGS from scipy on the analytic gradient, the covariance the
inverse of the Hessian (central differences of that gradient). Written natively: statsmodels has no parametric
survival regression (the exponential is Poisson regression with log t as offset, which the tests check).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from pymetrix._lazy import stats as sps

from . import _micro
from ._api import api
from .errors import SpecificationError
from .output import Table
from .survival import profiles
from ._maturity import maturity
from ._positional import positional

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["DurationCurves", "FittedDurationModel", "duration_model"]

DISTS = ("exponential", "weibull", "lognormal", "loglogistic")
_NAMES = {"exponential": "Exponential", "weibull": "Weibull", "lognormal": "Log-normal", "loglogistic": "Log-logistic"}


# -- the error distributions: log S, log f and their derivatives in the standardised log time z ---------------------

def _log_s(dist: str, z: np.ndarray) -> np.ndarray:
    if dist in ("exponential", "weibull"):
        return -np.exp(z)
    if dist == "lognormal":
        return sps.norm.logsf(z)
    return -np.logaddexp(0.0, z)


def _log_f(dist: str, z: np.ndarray) -> np.ndarray:
    if dist in ("exponential", "weibull"):
        return z - np.exp(z)
    if dist == "lognormal":
        return sps.norm.logpdf(z)
    return z - 2 * np.logaddexp(0.0, z)


def _d_log_s(dist: str, z: np.ndarray) -> np.ndarray:
    if dist in ("exponential", "weibull"):
        return -np.exp(z)
    if dist == "lognormal":
        return -np.exp(sps.norm.logpdf(z) - sps.norm.logsf(z))
    return -sps.logistic.cdf(z)


def _d_log_f(dist: str, z: np.ndarray) -> np.ndarray:
    if dist in ("exponential", "weibull"):
        return 1 - np.exp(z)
    if dist == "lognormal":
        return -z
    return 1 - 2 * sps.logistic.cdf(z)


def _quantile_z(dist: str, p: float) -> float:
    """The standardised error's value below which a share p of durations end (S_e(z) = 1 - p)."""
    if dist in ("exponential", "weibull"):
        return float(np.log(-np.log(1 - p)))
    if dist == "lognormal":
        return float(sps.norm.ppf(p))
    return float(np.log(p / (1 - p)))


def _loglike(theta: np.ndarray, dist: str, X: np.ndarray, logt: np.ndarray, d: np.ndarray, loge: np.ndarray,
             entered: np.ndarray) -> tuple[float, np.ndarray]:
    """The log-likelihood and its gradient in theta = (beta, log sigma) (beta alone for the exponential)."""
    k = X.shape[1]
    beta = theta[:k]
    log_sigma = theta[k] if dist != "exponential" else 0.0
    sigma = np.exp(log_sigma)
    mu = X @ beta
    z = (logt - mu) / sigma
    ze = np.where(entered, (loge - mu) / sigma, 0.0)
    ll = d * (_log_f(dist, z) - log_sigma - logt) + (1 - d) * _log_s(dist, z) - np.where(entered, _log_s(dist, ze), 0.0)
    g = d * _d_log_f(dist, z) + (1 - d) * _d_log_s(dist, z)
    ge = np.where(entered, _d_log_s(dist, ze), 0.0)
    grad_mu = -(g - ge) / sigma
    out = X.T @ grad_mu
    if dist != "exponential":
        out = np.r_[out, np.sum(-d - z * g + ze * ge)]
    return float(ll.sum()), out


def _hessian(theta: np.ndarray, args: tuple[Any, ...]) -> np.ndarray:
    """The Hessian by central differences of the analytic gradient, symmetrised."""
    k = len(theta)
    H = np.empty((k, k))
    for j in range(k):
        h = 1e-5 * max(1.0, abs(theta[j]))
        up, down = theta.copy(), theta.copy()
        up[j] += h
        down[j] -= h
        H[:, j] = (_loglike(up, *args)[1] - _loglike(down, *args)[1]) / (2 * h)
    return (H + H.T) / 2


# -- results ----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class FittedDurationModel:
    """A parametric duration (survival) regression by maximum likelihood."""

    duration: str
    event: str
    dist: str
    form: str
    names: tuple[str, ...]               # "const", the regressors and the ancillary parameter, as reported (form)
    values: np.ndarray
    cov: np.ndarray = field(repr=False)
    theta: np.ndarray = field(repr=False)            # the AFT parameters (beta, log sigma) as estimated
    theta_cov: np.ndarray = field(repr=False)
    regressors: tuple[str, ...] = ()
    loglike: float = 0.0
    nobs: int = 0
    events: int = 0
    entry: str | None = None
    converged: bool = True
    alpha: float = 0.05
    X: np.ndarray | None = field(default=None, repr=False)          # the estimation sample's design (const first)
    provenance: Any = field(default=None, repr=False)

    stage = "estimate"

    # parameters ---------------------------------------------------------------------------------------------------
    @property
    def params(self) -> Any:
        from .estimation.params import PointEstimate

        return PointEstimate(self.names, np.asarray(self.values, float), np.asarray(self.cov, float))

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    @property
    def sigma(self) -> float:
        return 1.0 if self.dist == "exponential" else float(np.exp(self.theta[-1]))

    @property
    def stats(self) -> dict[str, float]:
        k = len(self.theta)
        return {"nobs": float(self.nobs), "events": float(self.events), "loglike": self.loglike, "parameters": float(k),
                "aic": -2 * self.loglike + 2 * k, "bic": -2 * self.loglike + k * np.log(self.nobs)}

    def ancillary(self) -> Table:
        """The scale sigma of log time and the shape 1/sigma (the Weibull's p; lifelines' rho or beta), with delta-method
        standard errors; for the exponential both are 1, fixed."""
        if self.dist == "exponential":
            rows = [[1.0, np.nan], [1.0, np.nan]]
        else:
            s, v = self.sigma, float(self.theta_cov[-1, -1])
            rows = [[s, s * np.sqrt(v)], [1 / s, np.sqrt(v) / s]]
        notes = ("sigma: the scale of log time's error in the AFT form (Stata's sigma; gamma for the log-logistic).",
                 "shape 1/sigma: the Weibull's p (the hazard rises with time if above 1); the log-logistic's shape (lifelines' beta).")
        return Table(["estimate", "std err"], rows, index=["sigma", "shape (1/sigma)"], index_name="parameter",
                     title=f"{_NAMES[self.dist]}: scale and shape", notes=notes)

    def hazard_ratios(self, alpha: float = 0.05) -> pd.DataFrame:
        """exp(coefficient) with its interval: hazard ratios in PH form, time ratios in AFT form (no constant or ancillary)."""
        k = len(self.regressors)
        b, s = np.asarray(self.values)[1:1 + k], self.se[1:1 + k]
        q = float(sps.norm.ppf(1 - alpha / 2))
        what = "hazard ratio" if self.form == "ph" else "time ratio"
        return pd.DataFrame({what: np.exp(b), "lower": np.exp(b - q * s), "upper": np.exp(b + q * s)},
                            index=pd.Index(self.regressors, name="parameter"))

    def summary(self) -> Table:
        st = self.stats
        form = ("proportional hazards: exp(coefficient) is the hazard ratio" if self.form == "ph"
                else "accelerated failure time: exp(coefficient) multiplies the time to the event")
        notes = [f"{_NAMES[self.dist]} regression of {self.duration} (event: {self.event}) by maximum likelihood, {form}; "
                 f"{self.nobs} subjects, {self.events} events" + (f"; entry at {self.entry} (left truncation)" if self.entry else "") + ".",
                 f"Log likelihood {self.loglike:.4f}; AIC {st['aic']:.4f}; BIC {st['bic']:.4f}.",
                 "Standard errors from the inverse Hessian" + (" (the PH coefficients by the delta method from the AFT fit)." if self.form == "ph" else ".")]
        if not self.converged:
            notes.append("The optimiser did not report convergence: check the estimates.")
        return _micro.coefficient_table(self.names, self.values, self.se, f"{_NAMES[self.dist]} duration model: {self.duration}", notes)

    # predictions ---------------------------------------------------------------------------------------------------
    def _design(self, data: Any) -> np.ndarray:
        if data is None:
            return self.X
        frame = data.frame if hasattr(data, "frame") else pd.DataFrame(data)
        missing = [r for r in self.regressors if r not in frame.columns]
        if missing:
            raise SpecificationError(f"predict: no {', '.join(map(repr, missing))} in the data")
        return np.column_stack([np.ones(len(frame)), frame[list(self.regressors)].to_numpy(float)]) if self.regressors else np.ones((len(frame), 1))

    def _mu(self, X: np.ndarray, theta: np.ndarray | None = None) -> np.ndarray:
        theta = self.theta if theta is None else theta
        return X @ theta[:X.shape[1]]

    def _sigma(self, theta: np.ndarray) -> float:
        return 1.0 if self.dist == "exponential" else float(np.exp(theta[-1]))

    def predict(self, data: Any = None, what: Literal["median", "mean", "survival", "hazard", "linear"] = "median",
                t: float | None = None, quantile: float = 0.5) -> pd.Series:
        """Predictions for each row of ``data`` (default: the estimation sample): "median" (or another ``quantile``)
        and "mean" duration, S(t) ("survival") or h(t) ("hazard") at time ``t``, or "linear" x'beta (AFT)."""
        X = self._design(data)
        mu, s = self._mu(X), self.sigma
        if what == "median":
            if not 0 < quantile < 1:
                raise SpecificationError("quantile is between 0 and 1")
            out = np.exp(mu + s * _quantile_z(self.dist, quantile))
        elif what == "mean":
            if self.dist in ("exponential", "weibull"):
                from scipy.special import gamma

                out = np.exp(mu) * gamma(1 + s)
            elif self.dist == "lognormal":
                out = np.exp(mu + s**2 / 2)
            else:
                out = np.exp(mu) * (np.pi * s / np.sin(np.pi * s)) if s < 1 else np.full(len(mu), np.inf)  # no mean if sigma >= 1
        elif what in ("survival", "hazard"):
            if t is None or t <= 0:
                raise SpecificationError(f"what={what!r} needs a time t > 0")
            z = (np.log(t) - mu) / s
            out = np.exp(_log_s(self.dist, z)) if what == "survival" else np.exp(_log_f(self.dist, z) - _log_s(self.dist, z)) / (s * t)
        elif what == "linear":
            out = mu
        else:
            raise SpecificationError(f"what is 'median', 'mean', 'survival', 'hazard' or 'linear', not {what!r}")
        name = {"median": "median" if quantile == 0.5 else f"quantile {quantile:g}"}.get(what, what)
        return pd.Series(np.asarray(out, float), name=name)

    def curves(self, at: Any = None, times: Sequence[float] | None = None, alpha: float = 0.05) -> DurationCurves:
        """Survival and hazard curves at covariate profiles (``at`` as for Cox's curves: {regressor: values}, every
        combination, others at their means; None: the means), on ``times`` (default 100 points up to the longest
        duration), with pointwise intervals by the delta method (survival on the log(-log) scale, the hazard on the
        log scale)."""
        if not 0 < alpha < 1:
            raise SpecificationError("alpha is between 0 and 1")
        means = self.X[:, 1:].mean(axis=0) if self.regressors else np.zeros(0)
        prof = profiles(at, self.regressors, means)
        if times is None:
            tmax = float(np.exp(self._tmax))
            times = np.linspace(tmax / 100, tmax, 100)
        times = np.asarray(times, float)
        if (times <= 0).any():
            raise SpecificationError("times must be positive")
        q = float(sps.norm.ppf(1 - alpha / 2))
        parts = []
        for label, x in zip(prof.index, prof.to_numpy(float)):
            xr = np.r_[1.0, x][None, :]

            def log_cum_hazard(theta: np.ndarray, xr: np.ndarray = xr) -> np.ndarray:
                z = (np.log(times) - self._mu(xr, theta)) / self._sigma(theta)
                return np.log(-_log_s(self.dist, z))

            def log_hazard(theta: np.ndarray, xr: np.ndarray = xr) -> np.ndarray:
                s = self._sigma(theta)
                z = (np.log(times) - self._mu(xr, theta)) / s
                return _log_f(self.dist, z) - _log_s(self.dist, z) - np.log(s * times)

            rows = {}
            for name, fn in (("survival", log_cum_hazard), ("hazard", log_hazard)):
                g0 = fn(self.theta)
                J = np.empty((len(times), len(self.theta)))
                for j in range(len(self.theta)):
                    h = 1e-6 * max(1.0, abs(self.theta[j]))
                    up, down = self.theta.copy(), self.theta.copy()
                    up[j] += h
                    down[j] -= h
                    J[:, j] = (fn(up) - fn(down)) / (2 * h)
                se = np.sqrt(np.einsum("ij,jk,ik->i", J, self.theta_cov, J))
                if name == "survival":
                    S = np.exp(-np.exp(g0))
                    rows.update({"survival": S, "lower": np.exp(-np.exp(g0 + q * se)), "upper": np.exp(-np.exp(g0 - q * se))})
                else:
                    rows.update({"hazard": np.exp(g0), "hazard lower": np.exp(g0 - q * se), "hazard upper": np.exp(g0 + q * se)})
            parts.append(pd.DataFrame(rows, index=pd.MultiIndex.from_arrays([[label] * len(times), times], names=["profile", "time"])))
        from ._capture import derived_provenance

        prov = derived_provenance(self.provenance, curves={"type": "survival and hazard curves at covariate profiles",
                                  "profiles": len(prof), "times": [float(times[0]), float(times[-1]), len(times)],
                                  "intervals": "pointwise, delta method (survival on the log(-log) scale, hazard on the log scale)",
                                  "coverage": 1 - float(alpha)})
        return DurationCurves(self.duration, self.dist, prof, pd.concat(parts), alpha, prov)

    @property
    def _tmax(self) -> float:
        return float(self.provenance.resolved.get("log max duration", 0.0)) if self.provenance is not None else 0.0

    def plot(self) -> Any:
        return self.curves().plot()

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.summary().to_frame()

    def __repr__(self) -> str:
        return f"<FittedDurationModel {self.dist} {self.form} {self.duration}: {dict(zip(self.names, np.round(self.values, 4)))}>"


@dataclass(frozen=True, eq=False)
class DurationCurves:
    """Survival and hazard curves of a parametric duration model at covariate profiles, with pointwise intervals."""

    duration: str
    dist: str
    profiles: pd.DataFrame
    table: pd.DataFrame                  # profile, time: survival, lower, upper, hazard, hazard lower, hazard upper
    alpha: float = 0.05
    provenance: Any = field(default=None, repr=False)  # the model's, with the curves' profiles and intervals under its method (pymetrix.metadata.Provenance)

    def summary(self) -> Table:
        frame = self.table.reset_index()
        rows = frame.drop(columns=["profile"]).to_numpy(float).tolist()
        return Table(list(frame.columns[1:]), rows, index=frame["profile"].astype(str).tolist(), index_name="profile",
                     title=f"{_NAMES[self.dist]} survival and hazard: {self.duration}",
                     notes=(f"Pointwise {100 * (1 - self.alpha):g}% intervals by the delta method: survival on the log(-log) scale, "
                            "the hazard on the log scale.",))

    def plot(self) -> Any:
        from .figures import PALETTE, Band, Figure, Line, Panel

        surv, haz = [], []
        for i, (p, part) in enumerate(self.table.groupby(level="profile", sort=False)):
            t = pd.Index(part.index.get_level_values("time"), name="time")
            color = PALETTE[i % len(PALETTE)]

            def series(col: str, part: pd.DataFrame = part, t: pd.Index = t) -> pd.Series:
                return pd.Series(part[col].to_numpy(float), index=t)

            surv += [Band(series("lower"), series("upper"), color=color), Line(series("survival"), label=str(p), color=color)]
            haz += [Band(series("hazard lower"), series("hazard upper"), color=color), Line(series("hazard"), label=str(p), color=color)]
        level = f"{100 * (1 - self.alpha):g}%"
        return Figure((Panel(tuple(surv), title=f"Survival ({level} intervals)", ylabel="survival", xlabel=self.duration),
                       Panel(tuple(haz), title="Hazard", ylabel="hazard", xlabel=self.duration, legend=False)), columns=2)

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.table

    def __repr__(self) -> str:
        return f"<DurationCurves {self.dist} {self.duration}: {len(self.profiles)} profile(s)>"


@maturity("beta")
@positional(4)
@api("pymetrix:duration_model")
def duration_model(data: Dataset, duration: str, event: str, regressors: Sequence[str] = (),
                   dist: Literal["exponential", "weibull", "lognormal", "loglogistic"] = "weibull",
                   form: Literal["aft", "ph"] = "aft", entry: str | None = None) -> FittedDurationModel:
    """A parametric duration (survival) regression of ``duration`` (``event`` 1 for the event, 0 censored) on
    ``regressors`` and a constant, by maximum likelihood: ``dist`` "exponential", "weibull", "lognormal" or
    "loglogistic"; ``form`` "aft" (accelerated failure time, log T = x'beta + sigma e) or, for the exponential and
    Weibull, "ph" (proportional hazards, h(t | x) = p t^(p-1) exp(x'b)); ``entry`` for delayed entry (left
    truncation). See the module docstring for the parametrisations."""
    from scipy.optimize import minimize

    from ._capture import capture

    regressors = _micro.names(regressors)
    if dist not in DISTS:
        raise SpecificationError(f"dist is 'exponential', 'weibull', 'lognormal' or 'loglogistic', not {dist!r}")
    if form not in ("aft", "ph"):
        raise SpecificationError(f"form is 'aft' or 'ph', not {form!r}")
    if form == "ph" and dist not in ("exponential", "weibull"):
        raise SpecificationError(f"the {dist} model is not a proportional-hazards model: form='ph' is for the exponential and Weibull")
    if "const" in regressors:
        raise SpecificationError("the model has a constant of its own: leave 'const' out of the regressors")
    frame = _micro.columns(data, [duration, event, *regressors, *([entry] if entry else [])], "Duration model")
    if not len(frame):
        raise SpecificationError(f"Duration model: no rows with {duration} and {event}")
    t = _micro.numeric(frame, [duration], "Duration model")[:, 0]
    d = _micro.numeric(frame, [event], "Duration model")[:, 0]
    if not np.isin(d, (0.0, 1.0)).all():
        raise SpecificationError(f"{event} must be 1 (the event happened) or 0 (censored)")
    if (t <= 0).any():
        raise SpecificationError(f"{duration} must be positive (a parametric model has no mass at time 0)")
    if d.sum() == 0:
        raise SpecificationError(f"no events: {event} is 0 for every subject")
    e = _micro.numeric(frame, [entry], "Duration model")[:, 0] if entry else np.zeros(len(t))
    if (e < 0).any() or (e > t).any():
        raise SpecificationError(f"{entry} must be between 0 and {duration}")
    X = np.column_stack([np.ones(len(t)), _micro.numeric(frame, regressors, "Duration model")]) if regressors else np.ones((len(t), 1))
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise SpecificationError("the regressors are collinear, or one is constant (the model has a constant of its own)")
    logt = np.log(t)
    entered = e > 0
    loge = np.log(np.where(entered, e, 1.0))
    args = (dist, X, logt, d, loge, entered)
    # start: least squares of log t on x (events), sigma from its residuals
    ev = d == 1
    b0 = np.linalg.lstsq(X[ev] if ev.sum() > X.shape[1] else X, logt[ev] if ev.sum() > X.shape[1] else logt, rcond=None)[0]
    resid_sd = float(np.std(logt[ev] - X[ev] @ b0)) if ev.sum() > X.shape[1] else 1.0
    start = b0 if dist == "exponential" else np.r_[b0, np.log(max(resid_sd, 0.1))]

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        ll, g = _loglike(theta, *args)
        return (-ll, -g) if np.isfinite(ll) else (np.inf, np.zeros_like(g))

    with capture() as caught:
        res = minimize(objective, start, jac=True, method="BFGS", options={"gtol": 1e-8, "maxiter": 2000})
        theta = np.asarray(res.x, float)
        H = _hessian(theta, args)
        try:
            V = np.linalg.inv(-H)
        except np.linalg.LinAlgError:
            raise SpecificationError("the Hessian is singular at the estimates: the model is not identified on these data") from None
        ll = _loglike(theta, *args)[0]
    converged = bool(res.success) or float(np.max(np.abs(_loglike(theta, *args)[1]))) < 1e-4
    k = X.shape[1]
    names = ["const", *regressors]
    if form == "ph":
        sigma = 1.0 if dist == "exponential" else float(np.exp(theta[-1]))
        values = -theta[:k] / sigma
        J = np.zeros((len(theta), len(theta)))
        J[:k, :k] = -np.eye(k) / sigma
        if dist == "weibull":
            J[:k, k] = theta[:k] / sigma        # d(-beta e^{-ls})/d ls
            J[k, k] = -1.0                      # log p = -log sigma
            values = np.r_[values, -theta[-1]]
            names.append("log p")
        cov = J @ V @ J.T
    else:
        values, cov = theta.copy(), V
        if dist != "exponential":
            names.append("log sigma")
    spec = {"duration": duration, "event": event, "regressors": regressors, "dist": dist, "form": form, "entry": entry}
    prov = _micro.provenance(spec, data, frame, [duration, event, *regressors], caught,
                             {"type": f"{_NAMES[dist]} duration model", "estimation": "maximum likelihood", "form": form},
                             converged=converged, resolved={"iterations": int(res.nit), "log max duration": float(logt.max())})
    return FittedDurationModel(duration, event, dist, form, tuple(names), np.asarray(values, float), np.asarray(cov, float), theta,
                               np.asarray(V, float), tuple(regressors), float(ll), len(t), int(d.sum()), entry, converged, 0.05, X, prov)
