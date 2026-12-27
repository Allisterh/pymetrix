"""Joint multivariate temporal disaggregation: several components estimated together, with correlated residuals,
their own low-frequency values and a high-frequency accounting identity among them (Di Fonzo, 1990; Proietti, 2011).

    joint = JointDisaggregation(["cons ~ retail", "inv ~ capgoods", "gov ~ 1"], identity="gdp = cons + inv + gov",
                                method="fernandez")
    fit = joint.fit(annual, quarterly)          # quarterly has gdp (the identity's total) and the indicators
    fit.series; fit.sigma; fit.check; fit.covariance(); fit.draws(500); fit.to_dataset(quarterly)

Each component ``i`` is ``y_i = X_i b_i + u_i`` over the high-frequency periods; the residuals are stacked and
``Cov(u) = Sigma (x) V``: ``Sigma`` (k by k) the components' contemporaneous covariance, ``V`` the common time
process (``fernandez``: a random walk, Proietti's seemingly unrelated random walks; ``chow-lin``: AR(1) with a
common rho; ``white-noise``: Di Fonzo's 1990 case). Observed are each component's low-frequency values (``C y_i =
Y_i``) and, where it is given, the identity's total each high-frequency period (``sum_i a_i y_i = z``): rows of one
observation matrix ``O``, so the data are ``O y``, exactly. Rows the others imply (the total's low-frequency values
when every component has its own) are dropped, after checking they agree; a contradiction is an error, not spread.

``Sigma`` (by its Cholesky factor), rho and the coefficients are estimated by maximum likelihood on the observed
``O y ~ N(O X b, O (Sigma (x) V) O')``, the coefficients by GLS given the others; the series is the conditional mean
of ``y`` given the data (the BLUE given ``Sigma`` and rho), its error covariance the conditional one. With
``covariance="diagonal"`` and no identity the likelihood separates and the fit is each component's own Chow-Lin or
Fernandez fit (with rho common); with the identity, the total's high-frequency values inform every component's
coefficients and path. The sequential alternative (``reconcile`` with each fit's covariance) conditions on the same
identity, but its coefficients and variances were estimated without it, and its components are uncorrelated.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from scipy import linalg, optimize

from .aggregation import conversion_matrix
from .errors import DataError, NotFoundError, SpecificationError
from .output import Table
from typing import ClassVar
from ._positional import positional

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["FittedJointDisaggregation", "JointDisaggregation", "JOINT_METHODS"]

JointMethod = Literal["fernandez", "chow-lin", "white-noise"]
JOINT_METHODS = ("fernandez", "chow-lin", "white-noise")


def _time_cov(method: str, n: int, rho: float) -> np.ndarray:
    from .disaggregation import _ar1_cov, _rw_cov

    if method == "fernandez":
        return _rw_cov(n)
    if method == "white-noise":
        return np.eye(n)
    return _ar1_cov(n, rho)


def _sigma_from(theta: np.ndarray, k: int, diagonal: bool) -> np.ndarray:
    """Sigma from its log-Cholesky parameters (k log standard deviations, then the factor's lower triangle by rows)."""
    if diagonal:
        return np.diag(np.exp(2 * theta[:k]))
    L = np.diag(np.exp(theta[:k]))
    L[np.tril_indices(k, -1)] = theta[k:]
    return L @ L.T


def _theta_from(S: np.ndarray, diagonal: bool) -> np.ndarray:
    k = S.shape[0]
    if diagonal:
        return 0.5 * np.log(np.maximum(np.diag(S), 1e-300))
    L = np.linalg.cholesky(S + 1e-12 * np.trace(S) / k * np.eye(k))
    return np.concatenate([np.log(np.diag(L)), L[np.tril_indices(k, -1)]])


@dataclass(frozen=True)
class _Joint:
    beta: np.ndarray
    cov_beta: np.ndarray
    y: np.ndarray
    loglike: float
    gain: np.ndarray  # W O' Omega^-1
    W: np.ndarray  # Sigma (x) V


def _gls(Yo: np.ndarray, O: np.ndarray, X: np.ndarray, W: np.ndarray) -> _Joint | None:
    Om = O @ W @ O.T
    try:
        cf = linalg.cho_factor(Om)
    except linalg.LinAlgError:
        return None
    OX = O @ X
    Oi_X = linalg.cho_solve(cf, OX)
    A = OX.T @ Oi_X
    try:
        beta = np.linalg.solve(A, Oi_X.T @ Yo) if X.shape[1] else np.zeros(0)
    except np.linalg.LinAlgError:
        return None
    r = Yo - OX @ beta
    Oi_r = linalg.cho_solve(cf, r)
    logdet = 2 * np.sum(np.log(np.diag(cf[0])))
    ll = -0.5 * (len(Yo) * np.log(2 * np.pi) + logdet + float(r @ Oi_r))
    WO = W @ O.T
    gain = linalg.cho_solve(cf, WO.T).T
    y = X @ beta + WO @ Oi_r
    cov_beta = np.linalg.inv(A) if X.shape[1] else np.zeros((0, 0))
    return _Joint(beta, cov_beta, y, float(ll), gain, W)


@positional()
@dataclass(frozen=True)
class JointDisaggregation:
    """``formulas``: one per component (``cons ~ retail``; ``gov ~ 1`` for none), each component a low-frequency
    series. ``identity``: an accounting identity among the components and a total observed at the high frequency
    (``gdp = cons + inv + gov - imports``; linear, components times numbers; the total must be in the high-frequency
    data, and may be missing in some periods), or None. ``method``: the common residual process, ``fernandez`` (a
    random walk: Proietti's 2011 seemingly unrelated random walks), ``chow-lin`` (AR(1), one rho for all) or
    ``white-noise`` (Di Fonzo 1990). ``covariance``: ``full`` (the components' residuals correlated, Sigma estimated
    unrestricted) or ``diagonal``. ``rho``: hold Chow-Lin's rho at this value instead of estimating it. ``sigma``:
    hold Sigma (k by k, in the formulas' order) instead of estimating it. ``conversion``: as ``TemporalDisaggregation``
    (None: from each low-frequency series' measure). Chain-linked volumes are refused in an identity: they do not add
    up. With ``covariance="diagonal"`` and no identity the result is each component's own fit."""
    maturity: ClassVar[str] = "experimental"

    formulas: Sequence[str]
    identity: str | None = None
    method: JointMethod = "fernandez"
    covariance: Literal["full", "diagonal"] = "full"
    rho: float | None = None
    sigma: Any = None
    conversion: str | None = None
    rho_bounds: tuple[float, float] = (0.0, 0.999)

    def __post_init__(self) -> None:
        formulas = [self.formulas] if isinstance(self.formulas, str) else list(self.formulas)
        object.__setattr__(self, "formulas", tuple(formulas))
        if len(formulas) < 2:
            raise SpecificationError("joint disaggregation needs two components or more (one formula each)")
        if self.method not in JOINT_METHODS:
            raise SpecificationError(f"method is one of {', '.join(JOINT_METHODS)}, not {self.method!r}")
        if self.covariance not in ("full", "diagonal"):
            raise SpecificationError(f"covariance is 'full' or 'diagonal', not {self.covariance!r}")
        if self.rho is not None and self.method != "chow-lin":
            raise SpecificationError("rho is Chow-Lin's AR(1) parameter: fernandez and white-noise have none")
        if self.rho is not None and not -1 < float(self.rho) < 1:
            raise SpecificationError(f"rho is between -1 and 1, not {self.rho!r}")

    def fit(self, low: Dataset, high: Dataset, span: Any = None) -> FittedJointDisaggregation:
        """Estimate the components jointly from ``low`` (each component's low-frequency values) and ``high`` (the
        indicators and the identity's total), over the high-frequency periods every component's indicators cover
        (or ``span``, as ``TemporalDisaggregation.fit``)."""
        from .constraints import _identity
        from .disaggregation import TemporalDisaggregation
        from .estimation.equation import Equation
        from .reconciliation import _refuse_chained

        targets = [Equation(f).require_dependent() for f in self.formulas]
        if len(set(targets)) != len(targets):
            raise SpecificationError("each formula disaggregates a different series")
        k = len(targets)
        coefs: dict[str, float] = {}
        total = None
        if self.identity is not None:
            parsed, const = _identity(self.identity)
            outside = [n for n in parsed if n not in targets]
            if len(outside) != 1:
                raise SpecificationError(f"the identity {self.identity!r} links the components to one total observed at the high "
                                         f"frequency; it names {', '.join(outside) or 'no other series'} besides them")
            total = outside[0]
            if total not in high.names:
                raise NotFoundError(f"the identity's total {total!r} is not in the high-frequency data")
            scale = -parsed[total]
            coefs = {n: parsed.get(n, 0.0) / scale for n in targets}  # total = sum_i a_i y_i + c
            const = const / scale
            if not any(coefs.values()):
                raise SpecificationError(f"the identity {self.identity!r} has no component in it")
            _refuse_chained(high, [total], self.identity)
            _refuse_chained(low, [t for t in targets if t in low.names and coefs[t]], self.identity)
        # each component on its own first: its design, aggregation and periods, and starting values
        uni = "fernandez" if self.method == "fernandez" else "chow-lin"
        rho_uni = 0.0 if self.method == "white-noise" else self.rho
        fits = [TemporalDisaggregation(f, method=uni, rho=rho_uni, conversion=self.conversion, rho_bounds=self.rho_bounds)
                .fit(low, high, span=span) for f in self.formulas]
        starts = [f.series.index[0] for f in fits]
        ends = [f.series.index[-1] for f in fits]
        first, last = max(starts), min(ends)
        if first > last:
            raise DataError("the components' indicators have no high-frequency periods in common")
        hi = pd.period_range(first, last, freq=fits[0].series.index.freq)
        n = len(hi)
        Xs, Cs, Ys, lows, names = [], [], [], [], []
        for f in fits:
            at = f.series.index.get_indexer(hi)
            X = np.asarray(f.info["indicators"], dtype=float)[at]
            lo = pd.PeriodIndex([p for p in f.low_index if p.start_time >= hi[0].start_time and p.end_time <= hi[-1].end_time])
            if len(lo) < 2:
                raise DataError(f"{f.series.name!r} has fewer than two low-frequency values within the common periods ({hi[0]} to {hi[-1]})")
            values = pd.Series(f.low_values, index=f.low_index).loc[lo].to_numpy(float)
            Xs.append(X)
            Cs.append(conversion_matrix(lo, hi, f.conversion))
            Ys.append(values)
            lows.append(pd.Series(values, index=lo, name=str(f.series.name)))
            names.append([f"{f.series.name}: {nm}" for nm in f.names])
        X = linalg.block_diag(*Xs)
        rows = [linalg.block_diag(*Cs)]
        obs = [np.concatenate(Ys)]
        labels = [f"{t} [{p}]" for t, lo in zip(targets, lows, strict=True) for p in lo.index]
        z_used = None
        if total is not None:
            z = high.frame[total].astype(float).reindex(hi)
            keep = np.isfinite(z.to_numpy())
            if keep.any():
                a = np.array([coefs[t] for t in targets])
                T = np.kron(a, np.eye(n))[keep]
                rows.append(T)
                obs.append(z.to_numpy()[keep] - const)
                labels += [f"{self.identity} [{p}]" for p in hi[keep]]
                z_used = z[keep]
        O = np.vstack(rows)
        Yo = np.concatenate(obs)
        from ._conditional import independent_rows

        keep_rows, redundant = independent_rows(O)
        if redundant:
            x = linalg.lstsq(O[keep_rows], Yo[keep_rows])[0]
            gap = np.abs(O @ x - Yo)
            scale_y = max(1.0, float(np.max(np.abs(Yo))))
            if float(gap.max()) > 1e-8 * scale_y:
                worst = int(np.argmax(gap))
                raise SpecificationError(f"the components' low-frequency values and the identity's total contradict each other "
                                         f"(by up to {gap.max():.4g}, at {labels[worst]}): the total's high-frequency values "
                                         "must aggregate to the components' low-frequency values combined")
            O, Yo = O[keep_rows], Yo[keep_rows]
            labels = [labels[i] for i in keep_rows]
        diagonal = self.covariance == "diagonal"
        sigma0 = np.diag([max(f.info["sigma2"], 1e-12) for f in fits])
        fixed_sigma = None
        if self.sigma is not None:
            fixed_sigma = np.asarray(self.sigma, dtype=float)
            if fixed_sigma.shape != (k, k) or not np.allclose(fixed_sigma, fixed_sigma.T):
                raise SpecificationError(f"sigma is a symmetric {k} by {k} matrix (the components in the formulas' order)")
            if np.linalg.eigvalsh(fixed_sigma).min() <= 0:
                raise SpecificationError("sigma must be positive definite")

        def at_rho(r: float, theta0: np.ndarray | None) -> tuple[_Joint, np.ndarray, np.ndarray]:
            V = _time_cov(self.method, n, r)
            if fixed_sigma is not None:
                res = _gls(Yo, O, X, np.kron(fixed_sigma, V))
                if res is None:
                    raise SpecificationError("the observations' covariance given sigma is singular")
                return res, fixed_sigma, np.zeros(0)

            # Omega = O (Sigma (x) V) O' = sum_ij Sigma_ij B_ij, B_ij = O_i V O_j' (O_i: component i's columns of O)
            OV = [O[:, i * n : (i + 1) * n] @ V for i in range(k)]
            B = [[OV[i] @ O[:, j * n : (j + 1) * n].T for j in range(k)] for i in range(k)]
            OX = O @ X

            def negll(theta: np.ndarray) -> tuple[float, np.ndarray]:
                S = _sigma_from(theta, k, diagonal)
                Om = sum(S[i, j] * B[i][j] for i in range(k) for j in range(k))
                try:
                    cf = linalg.cho_factor((Om + Om.T) / 2)
                except linalg.LinAlgError:
                    return 1e300, np.zeros_like(theta)
                Oi_X = linalg.cho_solve(cf, OX)
                beta = np.linalg.solve(OX.T @ Oi_X, Oi_X.T @ Yo) if X.shape[1] else np.zeros(0)
                r = Yo - OX @ beta
                a = linalg.cho_solve(cf, r)
                logdet = 2 * np.sum(np.log(np.diag(cf[0])))
                ll = -0.5 * (len(Yo) * np.log(2 * np.pi) + logdet + float(r @ a))
                # d ll / d Sigma_ij = -1/2 tr(M B_ji), M = Omega^-1 - a a' (beta profiled out: the envelope theorem)
                M = linalg.cho_solve(cf, np.eye(len(Yo))) - np.outer(a, a)
                G = np.array([[-0.5 * float(np.sum(M * B[j][i].T)) for j in range(k)] for i in range(k)])
                if diagonal:
                    grad = G.diagonal() * 2 * S.diagonal()
                else:
                    Lf = np.diag(np.exp(theta[:k]))
                    Lf[np.tril_indices(k, -1)] = theta[k:]
                    dL = (G + G.T) @ Lf  # d ll / d L
                    grad = np.concatenate([np.diag(dL) * np.diag(Lf), dL[np.tril_indices(k, -1)]])
                return -ll, -grad

            start = _theta_from(sigma0, diagonal) if theta0 is None else theta0
            found = optimize.minimize(negll, start, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "ftol": 1e-14, "gtol": 1e-10})
            theta = found.x
            S = _sigma_from(theta, k, diagonal)
            res = _gls(Yo, O, X, np.kron(S, V))
            if res is None:
                raise SpecificationError("the likelihood could not be evaluated at its maximum (a singular covariance)")
            return res, S, theta

        rho = float("nan")
        note = None
        if self.method == "chow-lin" and self.rho is None:
            lo_b, hi_b = self.rho_bounds
            grid = np.linspace(lo_b, hi_b, 11)
            theta = None
            scores = []
            for r in grid:
                res, _, theta = at_rho(float(r), theta)
                scores.append(res.loglike)
            best = float(grid[int(np.argmax(scores))])
            step = (hi_b - lo_b) / 10
            cache: dict[float, Any] = {}

            def objective(r: float) -> float:
                cache[r] = at_rho(r, None)
                return -cache[r][0].loglike

            found = optimize.minimize_scalar(objective, bounds=(max(lo_b, best - step), min(hi_b, best + step)), method="bounded",
                                             options={"xatol": 1e-5})
            rho = float(found.x)
            res, S, _ = cache.get(rho) or at_rho(rho, None)
            for end, bound in (("lower", lo_b), ("upper", hi_b)):
                if abs(rho - bound) < 1e-4:
                    note = f"rho is at the {end} end of its search range [{lo_b:g}, {hi_b:g}]"
        else:
            rho = float(self.rho) if self.method == "chow-lin" else (0.0 if self.method == "white-noise" else 1.0)
            res, S, _ = at_rho(rho, None)
        Y = res.y.reshape(k, n).T
        series = pd.DataFrame(Y, index=hi, columns=targets)
        sigma = pd.DataFrame(S, index=targets, columns=targets)
        params = {}
        at = 0
        for t, nm in zip(targets, names, strict=True):
            params[t] = pd.Series(res.beta[at : at + len(nm)], index=[s.split(": ", 1)[1] for s in nm])
            at += len(nm)
        flat = [s for nm in names for s in nm]
        cov_beta = pd.DataFrame(res.cov_beta, index=flat, columns=flat)
        n_par = X.shape[1] + (0 if fixed_sigma is not None else (k if diagonal else k * (k + 1) // 2)) + (
            1 if self.method == "chow-lin" and self.rho is None else 0)
        info = {"X": X, "O": O, "Yo": Yo, "labels": labels, "W": res.W, "gain": res.gain, "n_params": n_par, "rho_note": note,
                "coefs": coefs, "total": total, "z": z_used, "fits": fits, "names": names}
        from ._capture import data_fingerprint
        from ._version import __version__
        from .metadata import Provenance

        indicators = sorted({s for f in fits for s in f.indicator_record()["indicators"]})
        spec: dict[str, Any] = {"formulas": list(self.formulas), "method": self.method, "covariance": self.covariance}
        if self.identity:
            spec["identity"] = self.identity
        if self.rho is not None:
            spec["rho"] = float(self.rho)
        if self.sigma is not None:
            spec["sigma"] = "given"
        prov = Provenance(
            data_vintages={**{t: low.variables[t].vintage for t in targets if t in low.variables},
                           **{s: high.variables[s].vintage for s in [*indicators, *([total] if total else [])] if s in high.variables}},
            spec=spec, method={"type": "joint temporal disaggregation", "method": self.method},
            sample=(str(hi[0]), str(hi[-1])), nobs=len(Yo), dropped=0, package_version=__version__,
            data_fingerprint=f"{data_fingerprint(low, targets)}:{data_fingerprint(high, [*indicators, *([total] if total else [])], hi)}",
            warnings=(f"DisaggregationWarning: {note}",) if note else ())
        return FittedJointDisaggregation(self, series, sigma, params, cov_beta, rho, res.loglike, lows, info, prov)


@dataclass(frozen=True, eq=False)
class FittedJointDisaggregation:
    """The components disaggregated jointly: ``series`` (a column each, over the common high-frequency periods),
    ``sigma`` (their residuals' contemporaneous covariance), ``params`` ({component: coefficients}), ``cov_params``
    (the coefficients' covariance, given Sigma and rho), ``rho``, ``loglike``, ``low_values`` (each component's
    low-frequency values used). ``check``: the largest gap from the data (low-frequency values and identity);
    ``covariance()``, ``intervals()``, ``draws()``: the error given the data; ``correlation()``: Sigma as
    correlations; ``univariate()``: each component's own fit, for comparison; ``to_dataset(high)``."""

    spec: JointDisaggregation
    series: pd.DataFrame
    sigma: pd.DataFrame
    params: dict[str, pd.Series]
    cov_params: pd.DataFrame
    rho: float
    loglike: float
    low_values: list[pd.Series]
    info: dict[str, Any] = field(default_factory=dict, repr=False)
    provenance: Any = None

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(str(c) for c in self.series.columns)

    def _stacked(self) -> np.ndarray:
        return self.series.to_numpy().T.ravel()

    @property
    def check(self) -> float:
        """The largest gap between the data (each component's low-frequency values, the identity's total) and the
        series (zero to rounding)."""
        O, Yo = self.info["O"], self.info["Yo"]
        return float(np.max(np.abs(O @ self._stacked() - Yo)))

    def gaps(self) -> pd.Series:
        """Each observation's gap (its value minus the series' combination), labelled."""
        O, Yo = self.info["O"], self.info["Yo"]
        return pd.Series(Yo - O @ self._stacked(), index=self.info["labels"], name="gap")

    def correlation(self) -> pd.DataFrame:
        """Sigma as correlations between the components' residuals."""
        sd = np.sqrt(np.diag(self.sigma.to_numpy()))
        return self.sigma / np.outer(sd, sd)

    def _error_covariance(self, parameters: bool) -> np.ndarray:
        W, K, O, X = self.info["W"], self.info["gain"], self.info["O"], self.info["X"]
        cov = W - K @ O @ W
        if parameters and X.shape[1]:
            G = X - K @ (O @ X)
            cov = cov + G @ self.cov_params.to_numpy() @ G.T
        return (cov + cov.T) / 2

    def covariance(self, parameters: bool = False) -> pd.DataFrame:
        """The stacked series' error covariance given the data, by (component, period): zero in the directions the
        data pin down (each component's low-frequency values, the identity's total). ``parameters``: add the
        coefficients' estimation error (Sigma and rho taken as known)."""
        index = pd.MultiIndex.from_product([list(self.names), [str(p) for p in self.series.index]], names=["series", "period"])
        return pd.DataFrame(self._error_covariance(parameters), index=index, columns=index)

    def intervals(self, coverage: float = 0.9, parameters: bool = False) -> pd.DataFrame:
        """Each component's series with normal ``lower`` and ``upper`` bounds (two-sided, ``coverage``) and its error's
        standard deviation, by (series, period). Sigma and rho are taken as known."""
        from scipy import stats

        if not 0 < coverage < 1:
            raise SpecificationError(f"coverage is between 0 and 1, not {coverage!r}")
        sd = np.sqrt(np.clip(np.diag(self._error_covariance(parameters)), 0.0, None))
        z = float(stats.norm.ppf(0.5 + coverage / 2))
        y = self._stacked()
        index = pd.MultiIndex.from_product([list(self.names), list(self.series.index)], names=["series", "period"])
        out = pd.DataFrame({"value": y, "lower": y - z * sd, "upper": y + z * sd, "sd": sd}, index=index)
        out.attrs.update(coverage=coverage, parameters=parameters, distribution="normal")
        return out

    def draws(self, draws: int = 1000, parameters: bool = False, seed: int | None = 0) -> Any:
        """``draws`` simulated paths of all the components given the data, as a ``Paths``: each meets every
        component's low-frequency values and the identity exactly. ``parameters``: the coefficients drawn too."""
        from ._capture import replace_seed
        from ._conditional import _factor, onto
        from ._random import generator
        from .paths import Paths

        if int(draws) < 1:
            raise SpecificationError(f"draws is a positive number, not {draws!r}")
        cov = self._error_covariance(parameters)
        y = self._stacked()
        O = self.info["O"]
        dev = onto(generator(seed).standard_normal((int(draws), len(y))) @ _factor(cov).T, O)
        indicators = tuple(sorted({s for f in self.info["fits"] for s in f.indicator_record()["indicators"]}))
        return Paths(y + dev, self.names, pd.PeriodIndex(self.series.index), y, seed, ("coefficients",) if parameters else (),
                     f"JointDisaggregation ({self.spec.method})", O, self.info["Yo"],
                     ("Sigma and rho held at their estimates",), replace_seed(self.provenance, seed), indicators)

    def univariate(self) -> dict[str, Any]:
        """Each component's own fit (``TemporalDisaggregation`` with the same process), as fitted before the joint
        estimation: the sequential alternative's first step."""
        return {str(f.series.name): f for f in self.info["fits"]}

    def diagnostics(self) -> Table:
        """By component: its residual standard deviation, the largest gap from its low-frequency values, and the
        largest and mean absolute difference from its own univariate fit (what the joint estimation changed);
        the identity's gap last."""
        rows, index = [], []
        uni = self.univariate()
        O, Yo, labels = self.info["O"], self.info["Yo"], self.info["labels"]
        gaps = np.abs(Yo - O @ self._stacked())
        for name in self.names:
            own = [i for i, lab in enumerate(labels) if lab.startswith(f"{name} [")]
            diff = (self.series[name] - uni[name].series.reindex(self.series.index)).abs()
            rows.append([float(np.sqrt(self.sigma.loc[name, name])), float(gaps[own].max()) if own else np.nan,
                         float(diff.max()), float(diff.mean())])
            index.append(name)
        if self.spec.identity:
            ident = [i for i, lab in enumerate(labels) if lab.startswith(f"{self.spec.identity} [")]
            rows.append([np.nan, float(gaps[ident].max()) if ident else np.nan, np.nan, np.nan])
            index.append(self.spec.identity)
        return Table(["residual sd", "largest gap", "largest difference from own fit", "mean absolute difference from own fit"],
                     rows, index=index, title="Joint disaggregation: fit and change from the univariate fits")

    def summary(self) -> Table:
        rows, index = [], []
        se = np.sqrt(np.clip(np.diag(self.cov_params.to_numpy()), 0.0, None))
        at = 0
        for name in self.names:
            for term, value in self.params[name].items():
                rows.append([float(value), float(se[at]), float(value / se[at]) if se[at] > 0 else np.nan])
                index.append(f"{name}: {term}")
                at += 1
        labels = {"fernandez": "random walk (Fernandez; Proietti's seemingly unrelated random walks)",
                  "chow-lin": "AR(1) with a common rho (Chow-Lin)", "white-noise": "white noise (Di Fonzo, 1990)"}
        corr = self.correlation().to_numpy()
        off = corr[np.triu_indices(len(self.names), 1)]
        notes = [f"Process: {labels[self.spec.method]}" + (f", rho {self.rho:.4f}" if self.spec.method == "chow-lin" else ""),
                 f"Sigma: {self.spec.covariance}" + (f"; residual correlations from {off.min():.2f} to {off.max():.2f}"
                                                     if self.spec.covariance == "full" and off.size else ""),
                 f"{len(self.info['Yo'])} observations ({sum(len(v) for v in self.low_values)} low-frequency values"
                 + (f", the identity in {len(self.info['z'])} periods" if self.info["z"] is not None else "") + f"); "
                 f"log likelihood {self.loglike:.4f}",
                 f"The series meet the data to within {self.check:.2e}",
                 "Standard errors take Sigma and rho as known"]
        if self.info.get("rho_note"):
            notes.append(self.info["rho_note"])
        return Table(["estimate", "std. error", "t"], rows, index=index,
                     title=f"Joint disaggregation of {', '.join(self.names)}" + (f" with {self.spec.identity}" if self.spec.identity else ""),
                     notes=notes)

    def to_dataset(self, high: Dataset, *, flags: bool = True) -> Dataset:
        """``high`` with the components written over the fitted periods (flagged ``estimated``), each with its
        ``extra["disaggregation"]`` record (its univariate fit's, the method marked joint) and, with an identity,
        ``extra["reconciliation"]`` naming the series it is tied to."""
        from dataclasses import replace

        from .data import Dataset
        from .metadata import Status

        span = (self.series.index[0], self.series.index[-1])
        out = high.with_series(within=span, **{c: self.series[c] for c in self.names})
        variables = dict(out.variables)
        uni = self.univariate()
        others = [n for n, a in self.info["coefs"].items() if a] + ([self.info["total"]] if self.info["total"] else [])
        for c in self.names:
            record = dict(uni[c].indicator_record())
            record["method"] = f"joint {self.spec.method}"
            extra = {**dict(variables[c].extra or {}), "disaggregation": record}
            if self.spec.identity and c in others:
                extra["reconciliation"] = {"method": "joint disaggregation", "constraints": [self.spec.identity],
                                           "linked": sorted(n for n in others if n != c), "fixed": False}
            variables[c] = replace(variables[c], extra=extra, derived_from=f"joint disaggregation ({self.spec.method}) of "
                                   f"{', '.join(self.names)}" + (f" with {self.spec.identity}" if self.spec.identity else ""))
        frame_flags = out.flags
        if flags:
            frame_flags = out.flags.copy() if out.flags is not None else pd.DataFrame(index=out.frame.index)
            for c in self.names:
                if c not in frame_flags.columns:
                    frame_flags[c] = pd.Series(None, index=out.frame.index, dtype=object)
                frame_flags.loc[frame_flags.index.intersection(self.series.index), c] = Status.ESTIMATED.value
        return Dataset(out.frame, out.axes, variables, frame_flags, out.meta)

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The components by period, or a table ``view`` (summary, diagnostics) as a frame."""
        if view is None:
            return self.series.copy()
        from .views import _views_to_frame

        return _views_to_frame(self, view)

    def plot(self) -> Any:
        """Each component's series."""
        from .figures import Figure, Line, Panel

        return Figure((Panel(tuple(Line(self.series[c], c) for c in self.names), title="Jointly disaggregated components"),))

    def __repr__(self) -> str:
        return (f"<FittedJointDisaggregation {', '.join(self.names)} ({self.spec.method}, {self.spec.covariance}): "
                f"{len(self.series)} periods>")

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()
