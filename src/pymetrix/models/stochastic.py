"""Stochastic simulation: a model solved many times with random errors, for the distribution of its paths.

    sol = model.solve(data, ("2025Q1", "2027Q4"), draws=1000, seed=1)     # errors drawn for each fitted equation
    sol.quantiles([0.05, 0.5, 0.95]); sol.mean(); sol.sd(); sol.fan()

**Backward-looking models** (fitted equations and identities, solved period by period). Each draw adds an error to
each fitted equation in every period of the span, as an add factor (the equation as estimated, ``lhs = rhs + e``),
and solves the model again, nonlinear equations and all. The errors are

- ``errors="normal"``: normal, with each equation's standard error of regression (SSR / (n - k)) and the correlations
  of the equations' residuals over the periods they share (EViews' default). A weighted least-squares equation's
  error sd in a period is s / sqrt(w_t), in the target's units, with that period's weight (which must be in the data,
  positive, for every simulated period, else the simulation is refused, as its forecast is), and its residuals are
  standardised as sqrt(w_t) u_t / s for the correlations and the bootstrap;
- ``errors="bootstrap"``: the residuals themselves, a whole period of them at a time (so their correlations and
  shapes are kept), drawn with replacement from the periods every equation has a residual;
- ``errors=<a DataFrame>``: a sample of residuals given (periods by equation, columns named by equation, as
  ``Model.add_factors`` returns them for a historical span), resampled the same way, a whole period of them at a time:
  the equations shocked are the frame's columns, fitted or not. This is how the Federal Reserve's ``stochsim.prg``
  draws FRB/US's shocks, from the historical errors of its stochastic equations (de-meaned first: the frame is used as
  given).

``error_scale`` multiplies the errors drawn in some periods (``{"2026Q2": 0.5}``: the first quarter's shocks halved, as
``stochsim.prg`` does when that quarter is already partly known). Each draw's errors are kept with the draws
(``Simulations.errors``, draws by periods by equation, in the order of ``Simulations.error_names``). ``workers=n``
solves the draws in ``n`` processes, each a share of them; the errors are drawn first, in this process, so the draws
are the same for any number of workers (not with GARCH errors, whose draws are solved here).

``shock_sd`` gives an equation (by name) another standard deviation (correlations kept), or one to an equation that
was not estimated (calibrated equations have no errors otherwise). ``coefficients=True`` also draws each fitted
equation's coefficients, once per draw, from the normal with their estimated covariance (equations independently,
except those of a system estimated together, SUR, 3SLS or FIML: drawn jointly, from the system's covariance with its
cross-equation blocks). An equation with no covariance (a shrinkage fit: Lasso, Ridge, ElasticNet) keeps its
estimated coefficients in every draw, its parameter uncertainty left out; ``info["coefficients not drawn"]`` names
such equations and ``info["coefficients"]`` says so.
The draws are solved together, period by period, by Newton's method; a draw that does not converge is dropped (its
paths are missing) and counted. Fixed variables and targets hold in every draw. The equations are compiled once
(``pymetrix.models.fast``) and evaluated for all the draws at once, so a large model (FRB/US's 284 equations) takes
seconds a period for hundreds of draws.

**First-order solutions** of models with expectations (``solver=FirstOrder()``, or ``LinearSolution.solve``). The
decision rules are linear, so each draw is the deterministic solution plus the response to shocks drawn in every
period of the span, unanticipated, with standard deviations ``shock_sd`` (by shock): exact, and fast.

The result is the deterministic ``Solution`` with its draws (``Solution.simulation``): ``quantiles``, ``mean``,
``sd``, ``bands`` and ``fan`` summarise them. The draws are reproducible with ``seed``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from ..errors import SpecificationError
from ..expr import Name, Num, evaluate
from ..expr.diff import diff
from ._layer import layer
from .solvers import ModelError
from .._random import generator as make_rng

__all__ = ["Simulations"]


@dataclass(frozen=True, eq=False)
class Simulations:
    """The draws of a stochastic simulation: ``values[draw, period, variable]`` over ``periods``, and how they were
    made (``info``: draws, seed, errors, failures, each equation's or shock's standard deviation)."""

    values: np.ndarray
    names: tuple[str, ...]
    periods: pd.PeriodIndex
    info: Mapping[str, Any] = field(default_factory=dict)
    errors: np.ndarray | None = None  # the innovations added: draws x periods x equations (or a first-order solution's shocks)
    error_names: tuple[str, ...] = ()  # the equations (or shocks) of ``errors``' last axis
    draw_ids: tuple[str, ...] = field(default=(), kw_only=True)  # each draw's ID: given with the innovations, or from the seed
    status: tuple[str, ...] = field(default=(), kw_only=True)  # each draw's: "ok", or "failed" (kept in place, values missing)
    units: Mapping[str, str] = field(default_factory=dict, kw_only=True)  # {variable, equation or shock: units}
    centre: np.ndarray | None = field(default=None, kw_only=True)  # the deterministic solution (periods x variables)
    weights: np.ndarray | None = field(default=None, kw_only=True)  # each draw's weight, summing to one (None: equal)

    def __post_init__(self) -> None:
        d = int(np.shape(self.values)[0])
        if not self.draw_ids:
            object.__setattr__(self, "draw_ids", draw_ids(self.info.get("seed") if self.info else None, d))
        if not self.status:
            failed = np.all(~np.isfinite(np.asarray(self.values, dtype=float).reshape(d, -1)), axis=1) if d else []
            object.__setattr__(self, "status", tuple("failed" if f else "ok" for f in failed))
        if self.weights is not None:
            from .._weighted import checked_weights

            object.__setattr__(self, "weights", checked_weights(self.weights, d))

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Draws pickled before they had IDs get IDs from their seed, and a status from their values."""
        self.__dict__.update({"draw_ids": (), "status": (), "units": {}, "centre": None, "weights": None, **state})
        self.__post_init__()

    @property
    def failed(self) -> tuple[str, ...]:
        """The IDs of the draws that could not be solved (kept in place, their values missing)."""
        return tuple(d for d, v in zip(_ids(self), _status(self)) if v == "failed")

    def to_paths(self, of: str = "innovations") -> Any:
        """The draws as a ``Paths``, each keeping its ID and status. ``of="innovations"`` (default): the innovations
        each draw added (an equation's add factor, in its left-hand side's units, or a first-order solution's shocks),
        ``kind="innovations"``, to replay in this or another model with ``Model.solve(..., innovations=...)``.
        ``of="variables"``: the simulated variables, around the deterministic solution, to compare with another
        scenario's draws by ID (``Paths.difference``)."""
        from ..paths import Paths

        info = dict(self.info or {})
        ids, status, units = _ids(self), _status(self), dict(getattr(self, "units", None) or {})
        if of == "innovations":
            if self.errors is None or not self.error_names:
                raise SpecificationError("this simulation kept no innovations (a posterior or Occbin draw): solve with "
                                         "draws=... or innovations=... for them")
            E = np.asarray(self.errors, dtype=float)
            values = np.concatenate([E[:, :, j] for j in range(E.shape[2])], axis=1)
            names = tuple(self.error_names)
            return Paths(values, names, self.periods, np.zeros(values.shape[1]), info.get("seed"), (),
                         "stochastic simulation (innovations)", draw_ids=ids, status=status, kind="innovations",
                         units={k: v for k, v in units.items() if k in names}, weights=_weights(self))
        if of != "variables":
            raise SpecificationError(f"of is 'innovations' or 'variables', not {of!r}")
        V = np.asarray(self.values, dtype=float)
        values = np.concatenate([V[:, :, j] for j in range(V.shape[2])], axis=1)
        centre = getattr(self, "centre", None)
        if centre is None:
            from .._weighted import weighted_mean

            ok = np.array([v == "ok" for v in status], dtype=bool)
            w = _weights(self)
            point = weighted_mean(values[ok], None if w is None else w[ok]) if ok.any() else np.full(values.shape[1], np.nan)
        else:
            point = np.concatenate([np.asarray(centre, dtype=float)[:, j] for j in range(V.shape[2])])
        names = tuple(self.names)
        return Paths(values, names, self.periods, point, info.get("seed"), (), "stochastic simulation", draw_ids=ids,
                     status=status, kind="values", units={k: v for k, v in units.items() if k in names},
                     weights=_weights(self))

    def __getitem__(self, name: str) -> pd.DataFrame:
        """One variable's draws: periods by draws."""
        j = self.names.index(name)
        return pd.DataFrame(self.values[:, :, j].T, index=self.periods, columns=pd.RangeIndex(self.values.shape[0], name="draw"))

    def quantile(self, q: float) -> pd.DataFrame:
        return pd.DataFrame(np.nanquantile(self.values, q, axis=0), index=self.periods, columns=list(self.names))

    def error(self, equation: str) -> pd.DataFrame:
        """One equation's errors as drawn: periods by draws."""
        if self.errors is None or equation not in self.error_names:
            raise SpecificationError(f"no errors drawn for {equation!r}" + (f"; drawn for {', '.join(self.error_names)}" if self.error_names else ""))
        j = self.error_names.index(equation)
        return pd.DataFrame(self.errors[:, :, j].T, index=self.periods, columns=pd.RangeIndex(self.errors.shape[0], name="draw"))


def draw_ids(seed: Any, draws: int) -> tuple[str, ...]:
    """IDs for ``draws`` new draws, made from the seed.

    They read ``s<seed>.<n>`` (``s1.17``: draw 17 with seed 1), so two simulations with other seeds cannot be paired by
    mistake; without a seed, a random tag stands in for it."""
    if seed is None:
        import secrets

        tag = "r" + secrets.token_hex(3)
    else:
        tag = "s" + "_".join(str(seed).replace(" ", "").strip("[]()").split(","))
    return tuple(f"{tag}.{i + 1}" for i in range(int(draws)))


def _ids(sims: Any) -> tuple[str, ...]:
    """A simulation's draw IDs (made from its seed for one saved before they were kept)."""
    got = tuple(getattr(sims, "draw_ids", ()) or ())
    return got or draw_ids((sims.info or {}).get("seed"), np.shape(sims.values)[0])


def _weights(sims: Any) -> np.ndarray | None:
    """A simulation's draw weights (None: equal, and for one saved before weights were kept)."""
    return getattr(sims, "weights", None)


def _status(sims: Any) -> tuple[str, ...]:
    got = tuple(getattr(sims, "status", ()) or ())
    if got:
        return got
    d = np.shape(sims.values)[0]
    return tuple("failed" if f else "ok" for f in np.all(~np.isfinite(np.reshape(sims.values, (d, -1))), axis=1))


# public as pymetrix.extension.stochastic_rng (provisional: may change in a minor version)
def _rng(seed: int | None) -> np.random.Generator:
    """The random generator a stochastic simulation draws with, from its seed."""
    return make_rng(seed)


# ---------------------------------------------------------------------------------------------
# first-order solutions: the deterministic path plus simulated deviations


def first_order(sol: Any, base: Any, draws: int, shock_sd: Mapping[str, float] | None, seed: int | None,
                rules: Any = None, shock_corr: Mapping[Any, float] | None = None, *, innovations: Any = None) -> Simulations:
    """Draws around ``base`` (``sol.solve``'s deterministic Solution): shocks unanticipated in each period of its span,
    normal with standard deviations ``shock_sd`` and correlations ``shock_corr`` (``{(a, b): r}``), or the shocks
    ``innovations`` gives (a ``Paths`` of kind ``"innovations"``, by shock; shocks it leaves out are zero); ``rules``:
    each period's ``(P, Q)`` when they change with known-date regimes."""
    from .covariance import normalise, shock_factor
    shocks = list(sol.shocks)
    if base.scenario is not None and (base.scenario.hold or base.scenario.ranges):
        raise SpecificationError("targets (exogenize and endogenize) with a stochastic simulation are not supported for "
                                 "first-order solutions: simulate without targets, or use a backward-looking model")
    first, last = base.span
    periods = pd.period_range(first, last, freq=base.frame.index.freq)
    observed = list(sol.model.observed)
    variables = list(sol.variables)
    where = [variables.index(v) for v in observed]
    factor = sd = None
    if innovations is None:
        unknown = sorted(set(shock_sd or {}) - set(shocks))
        if unknown:
            raise SpecificationError(f"shock_sd names {', '.join(unknown)}, which are not shocks of this solution ({', '.join(shocks)})")
        sd = np.array([float((shock_sd or {}).get(s, 0.0)) for s in shocks])
        if not np.any(sd > 0):
            raise SpecificationError("a stochastic simulation of a first-order solution needs the shocks' standard deviations: "
                                     f"shock_sd={{{', '.join(repr(s) + ': ...' for s in shocks[:3])}}}")
        factor = shock_factor(shocks, sd, shock_corr)  # None: independent shocks, drawn as they always were
        rng = _rng(seed)
        E = np.empty((draws, len(periods), len(shocks)))
    else:
        from .innovations import supplied

        E = supplied(innovations, shocks, periods, "shocks of this solution")
        draws = E.shape[0]
    x = np.zeros((draws, len(variables)))
    dev = np.empty((draws, len(periods), len(observed)))
    for t in range(len(periods)):
        P, Q = (sol.P, sol.Q) if rules is None else rules[t]
        if innovations is None:
            z = rng.standard_normal((draws, len(shocks)))
            E[:, t] = z * sd if factor is None else z @ factor.T
        x = x @ P.T + E[:, t] @ Q.T
        dev[:, t] = x[:, where]
    levels = base.frame.loc[periods, observed].to_numpy(float)
    units = _units(getattr(base, "variables", None), {**{v: v for v in observed}, **{s: s for s in shocks}})
    if innovations is None:
        info = {"method": "first-order solution: unanticipated shocks in each period", "draws": int(draws), "seed": seed,
                "shock_sd": {s: float(v) for s, v in zip(shocks, sd) if v > 0}, "failed": 0}
        if factor is not None:
            info["shock_corr"] = {f"{a},{b}": r for (a, b), r in normalise(shocks, shock_corr).items() if r != 0}
        ids: tuple[str, ...] = ()
    else:
        from .innovations import described

        info = {"method": "first-order solution: the shocks supplied, unanticipated in each period", "draws": int(draws),
                "seed": None, "failed": 0, **described(innovations, periods)}
        ids = innovations.draw_ids
        units.update(innovations.units)
    values = levels[None, :, :] + dev
    status = ("ok",) * int(draws)
    if innovations is not None:
        from .innovations import failed_before

        before = failed_before(innovations)
        if before.all():
            raise ModelError("every draw of the innovations failed before: there is nothing to solve",
                             code="draws_failed", details={"draws": int(draws), "failed": int(draws),
                                                           "draw_ids": list(ids[:20]), "innovations": True})
        values[before] = np.nan
        status = tuple("failed" if b else "ok" for b in before)
        info["failed"] = int(before.sum())
    return Simulations(values, tuple(observed), periods, info, E, tuple(shocks), draw_ids=ids,
                       status=status, units=units, weights=None if innovations is None else innovations.weights)


def _units(variables: Any, names: Mapping[str, str]) -> dict[str, str]:
    """``{name: units}`` for each name (an equation or shock) from its variable's units in the data, where it has some."""
    out = {}
    for name, var in names.items():
        found = (variables or {}).get(var) if isinstance(variables, Mapping) else None
        units = str(getattr(found, "units", "") or "")
        if units:
            out[name] = units
    return out


# ---------------------------------------------------------------------------------------------
# backward-looking models: errors as add factors, all draws solved together


# public as pymetrix.extension.stochastic_fitted (provisional: may change in a minor version)
def _fitted(model: Any) -> dict[str, Any]:
    """The model's fitted equations, by equation name."""
    from ..estimation import FittedEquation

    return {item.equation.label: item for item in model.equations if isinstance(item, FittedEquation)}


# public as pymetrix.extension.stochastic_garch (provisional: may change in a minor version)
def _garch(fit: Any) -> bool:
    """Whether a fitted equation has a GARCH variance."""
    return getattr(fit.equation, "variance", None) is not None


def _weighted(fit: Any, frame: pd.DataFrame | None, periods: pd.PeriodIndex | None,
              constant: bool) -> tuple[np.ndarray, np.ndarray | None] | None:
    """A weighted least-squares fit's weights: over its residuals' periods (to standardise them: sqrt(w_t) u_t / s),
    and over the simulation ``periods`` (each period's error sd is s / sqrt(w_t), in the target's units), or None
    unweighted. ``constant``: a ``shock_sd`` replaces the sd, so the simulation periods' weights are not needed.

    The convention of ``FittedEquation.forecast`` (``forecast_weights``): weights are relative inverse variances, and
    a period without a positive weight has no defined shock variance, so the simulation is refused, naming it."""
    name = getattr(fit, "weights", None)
    if not name or frame is None:
        return None
    label = fit.equation.label
    if name not in frame.columns:
        raise SpecificationError(f"equation {label!r} is weighted by {name!r}, which is not in the data: its errors' "
                                 f"variance is s^2 / {name} in each period, so the stochastic simulation needs {name}")
    from ..estimation.fitted import weight_values

    w = frame[name].astype(float)
    kept = weight_values(fit)  # the estimation's own weights (else the data's), NaN where zero: no information on the scale
    est = (kept if kept is not None else w.reindex(fit.resid.index).where(lambda v: v > 0)).to_numpy(float)
    if constant or periods is None:
        return est, None
    sim = w.reindex(periods).to_numpy(float)
    bad = ~np.isfinite(sim) | (sim <= 0)
    if bad.any():
        shown = periods[bad]
        listed = ", ".join(map(str, shown[:5])) + (", ..." if len(shown) > 5 else "")
        raise SpecificationError(f"equation {label!r} is weighted by {name!r}: its errors' variance in a simulated period "
                                 f"is s^2 / {name}, so the stochastic simulation needs a positive {name} in every period "
                                 f"of the span; it is missing or not positive in {listed} (or give shock_sd for it)")
    return est, sim


# public as pymetrix.extension.stochastic_errors (provisional: may change in a minor version)
def _errors(model: Any, names: list[str], periods: int, draws: int, kind: str, shock_sd: Mapping[str, float] | None,
            rng: np.random.Generator, frame: pd.DataFrame | None = None,
            span: pd.PeriodIndex | None = None) -> tuple[np.ndarray, dict[str, Any], list[str]]:
    """Errors for the stochastic equations ``names`` (draws x periods x equations), how they were made, and the
    equations with GARCH variance, whose columns are standardised draws, scaled period by period in ``backward``.

    A weighted least-squares equation (weights relative inverse variances, ``se_regression`` s in weighted units) has
    the error sd s / sqrt(w_t) in the target's units in each period: its residuals are standardised as
    sqrt(w_t) u_t / s (for the correlations, and for the bootstrap), and its draws scaled by s / sqrt(w_t) with the
    simulated period's weight (``frame``, the data on the calendar; ``span``, the simulated periods), so the
    covariance between two equations in a period is rho s_i s_j / sqrt(w_it w_jt), in the target's units. A
    ``shock_sd`` for it replaces that with a constant sd."""
    from scipy import stats

    if kind not in ("normal", "bootstrap"):
        raise SpecificationError("errors is 'normal' or 'bootstrap'")
    fitted = _fitted(model)
    override = dict(shock_sd or {})
    unknown = sorted(set(override) - set(names))
    if unknown:
        raise SpecificationError(f"shock_sd names {', '.join(unknown)}, which are not stochastic equations solved here "
                                 f"({', '.join(names) or 'none'})")
    with_fit = [n for n in names if n in fitted]
    garch = [n for n in with_fit if _garch(fitted[n])]
    fixed = sorted(set(garch) & set(override))
    if fixed:
        raise SpecificationError(f"{', '.join(fixed)} have GARCH variance, which sets the size of their errors: leave them out of shock_sd")
    sd = {n: float(fitted[n].stats["se_regression"]) for n in with_fit if n not in garch}
    weighted = {n: w for n in sd if (w := _weighted(fitted[n], frame, span, n in override)) is not None}
    standard = {n: (fitted[n].extra["std_resid"] if n in garch else
                    fitted[n].resid * np.sqrt(weighted[n][0]) / sd[n] if n in weighted else fitted[n].resid / sd[n]).astype(float)
                for n in with_fit}
    common = pd.concat(standard, axis=1).dropna() if with_fit else pd.DataFrame()
    scale = {n: (override[n] / sd[n] if sd[n] > 0 else 0.0) if n in override else 1.0 for n in sd}
    out = np.zeros((draws, periods, len(names)))
    info: dict[str, Any] = {"errors": kind, "sd": {}, "not drawn": [n for n in names if n not in fitted and n not in override]}
    if with_fit:
        cols = [names.index(n) for n in with_fit]
        if kind == "bootstrap":
            if len(common) < 10:
                raise ModelError(f"the fitted equations share {len(common)} periods of residuals: too few to bootstrap "
                                 "(use errors='normal')")
            values = common.to_numpy(float)[rng.integers(0, len(common), size=(draws, periods))]  # standardised, a period at a time
            info["periods resampled"] = len(common)
        else:
            if len(with_fit) > 1 and len(common) < len(with_fit) + 2:
                raise ModelError(f"the fitted equations share {len(common)} periods of residuals: too few for their "
                                 "correlations (give shock_sd and simulate them one at a time, or fit them on a common sample)")
            corr = common.corr().to_numpy(float) if len(with_fit) > 1 else np.ones((1, 1))
            values = rng.standard_normal((draws, periods, len(with_fit))) @ np.linalg.cholesky(corr + 1e-12 * np.eye(len(with_fit))).T
            for j, n in enumerate(with_fit):  # t errors: t margins, the normal draws' correlations kept (a Gaussian copula)
                nu = fitted[n].params.as_dict().get("nu") if n in garch else None
                if nu:
                    values[:, :, j] = stats.t.ppf(stats.norm.cdf(values[:, :, j]), nu) * np.sqrt((nu - 2) / nu)
            if len(with_fit) > 1:
                info["correlations from"] = len(common)
        per_period: dict[str, np.ndarray] = {}
        for j, n in enumerate(with_fit):
            if n in garch:
                continue
            sim = weighted[n][1] if n in weighted else None
            if sim is not None:  # weighted: s / sqrt(w_t) in each simulated period, the target's units
                per_period[n] = sd[n] / np.sqrt(sim)
                values[:, :, j] *= per_period[n][None, :]
            else:
                values[:, :, j] *= sd[n] * scale[n]
        out[:, :, cols] = values
        info["sd"].update({n: (float(np.sqrt(np.mean(per_period[n] ** 2))) if n in per_period else sd[n] * scale[n]) for n in sd})
        if per_period:  # the sd reported for a weighted equation is the root mean square of its periods' sds
            info["weighted"] = {n: {"weights": fitted[n].weights, "se_regression": sd[n],
                                    "sd by period": dict(zip(map(str, span), map(float, per_period[n])))}
                                for n in per_period}
        if garch:
            info["GARCH"] = garch
    for n in names:
        if n not in fitted and n in override:
            out[:, :, names.index(n)] = rng.standard_normal((draws, periods)) * float(override[n])
            info["sd"][n] = float(override[n])
    return out, info, garch


def _resampled(sample: pd.DataFrame, equations: list[str], periods: int, draws: int,
               rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any], list[str]]:
    """Errors resampled from a sample of residuals given (periods by equation), a whole period at a time."""
    names = [str(c) for c in sample.columns]
    unknown = [n for n in names if n not in equations]
    if unknown:
        raise SpecificationError(f"the residual sample has columns {', '.join(unknown[:5])}, which are not equations solved "
                                 "here: name its columns by equation (as Model.add_factors does)")
    if len(set(names)) != len(names):
        raise SpecificationError("the residual sample names an equation twice")
    values = sample.to_numpy(float)
    if len(values) < 2:
        raise SpecificationError("the residual sample needs at least 2 periods to resample")
    gaps = [n for j, n in enumerate(names) if not np.all(np.isfinite(values[:, j]))]
    if gaps:
        raise SpecificationError(f"the residual sample has missing values for {', '.join(gaps[:5])}: give complete periods")
    drawn = values[rng.integers(0, len(values), size=(draws, periods))]  # whole periods: draws x periods x equations
    info: dict[str, Any] = {"errors": "resampled from the residuals given, a period at a time", "periods resampled": len(values)}
    if isinstance(sample.index, pd.PeriodIndex):
        info["residuals from"] = f"{sample.index[0]} to {sample.index[-1]}"
    return drawn, info, names


def _scales(error_scale: Mapping[Any, float] | None, periods: pd.PeriodIndex) -> np.ndarray:
    """Each period's multiplier of the errors drawn."""
    out = np.ones(len(periods))
    for key, value in (error_scale or {}).items():
        p = pd.Period(str(key), freq=periods.freq)
        if p not in periods:
            raise SpecificationError(f"error_scale names {p}, which is not in the simulation span ({periods[0]} to {periods[-1]})")
        if not np.isfinite(float(value)) or float(value) < 0:
            raise SpecificationError(f"error_scale for {p} is a multiplier of 0 or more, not {value!r}")
        out[periods.get_loc(p)] = float(value)
    return out


class _Batch:
    """One period's equations for the draws (each draw a row): residuals and the Jacobian in this period's unknowns,
    for all the draws or some (``rows``, their indices), compiled (``pymetrix.models.fast``) or, where an equation
    cannot be compiled, interpreted."""

    def __init__(self, model: Any, eqs: list[Any], unknowns: list[str], residuals: list[Any], arrays: dict[str, np.ndarray],
                 params: dict[str, Any], draws: int):
        from .fast import functions

        self.unknowns, self.arrays, self.params, self.D = unknowns, arrays, params, draws
        self.uidx = {u: j for j, u in enumerate(unknowns)}
        self.residual_exprs = residuals
        fns = functions(model, eqs)
        self.compiled = None
        if fns is not None:
            from ..expr.compile import compile_exprs

            wanted = [(i, self.uidx[name], d) for (i, name, lag), d in fns._derivatives if lag == 0 and name in self.uidx]
            jacobian = compile_exprs(tuple(d for _, _, d in wanted), fns.coefs)
            self.rows = np.array([i for i, _, _ in wanted], dtype=int)
            self.cols = np.array([j for _, j, _ in wanted], dtype=int)
            self.compiled = (fns.residuals, jacobian, [params[c] for c in fns.coefs])
        else:
            self.jac = [(i, j, d) for i, r in enumerate(residuals) for j, u in enumerate(unknowns)
                        if (d := diff(r, Name(u, 0))) != Num(0.0)]
        self.pos = 0

    def at(self, pos: int) -> None:
        self.pos = pos
        if self.compiled is not None:
            self._fixed = [self._gather(f.refs) for f in self.compiled[:2]]

    def _value(self, name: str, lag: int) -> Any:
        p = self.pos + lag
        values = self.arrays[name]
        if not 0 <= p < values.shape[-1]:
            return np.nan
        return values[:, p] if values.ndim == 2 else values[p]

    def _gather(self, refs: Any) -> list[Any]:
        """Each slot's value: None for this period's unknowns (filled per call), the data otherwise."""
        return [None if lag == 0 and name in self.uidx else self._value(name, lag) for name, lag in refs]

    @staticmethod
    def _take(value: Any, rows: np.ndarray | None) -> Any:
        return value[rows] if rows is not None and isinstance(value, np.ndarray) and value.ndim == 1 else value

    def _slots(self, part: int, x: np.ndarray, rows: np.ndarray | None) -> list[Any]:
        refs = self.compiled[part].refs
        xs = x if rows is None else x[rows]
        return [xs[:, self.uidx[name]] if v is None else self._take(v, rows) for (name, _), v in zip(refs, self._fixed[part])]

    def _resolve(self, x: np.ndarray, rows: np.ndarray | None) -> Any:
        xs = x if rows is None else x[rows]

        def resolve(name: str, lag: int) -> Any:
            if lag == 0 and name in self.uidx:
                return xs[:, self.uidx[name]]
            return self._take(self._value(name, lag), rows)
        return resolve

    def _params(self, rows: np.ndarray | None) -> Any:
        if self.compiled is not None:
            return [self._take(v, rows) for v in self.compiled[2]]
        return {k: self._take(v, rows) for k, v in self.params.items()}

    def residuals(self, x: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
        n = self.D if rows is None else len(rows)
        if self.compiled is not None:
            values = self.compiled[0](self._slots(0, x, rows), self._params(rows))
        else:
            resolve, params = self._resolve(x, rows), self._params(rows)
            values = [evaluate(r, resolve, params) for r in self.residual_exprs]
        return np.stack([np.broadcast_to(np.asarray(v, dtype=float), (n,)) for v in values], axis=1)

    def jacobian(self, x: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
        n = self.D if rows is None else len(rows)
        J = np.zeros((n, len(self.residual_exprs), len(self.unknowns)))
        if self.compiled is not None:
            values = self.compiled[1](self._slots(1, x, rows), self._params(rows))
            if len(values):
                J[:, self.rows, self.cols] = np.stack([np.broadcast_to(np.asarray(v, dtype=float), (n,)) for v in values], axis=1)
            return J
        resolve, params = self._resolve(x, rows), self._params(rows)
        for i, j, d in self.jac:
            J[:, i, j] = np.broadcast_to(evaluate(d, resolve, params), (n,))
        return J


def _chord(batch: _Batch, residual: Any, x: np.ndarray, F: np.ndarray, live: np.ndarray, tol: float,
           iterations: int = 40) -> None:
    """Newton's method with one Jacobian for all the draws (their mean, factored once): each step is then a
    triangular solve, cheap for a large model. The first step may raise the residuals (the draws' own Jacobians differ
    from the mean); after it, a draw whose residuals stop shrinking is put back where it started, for Newton's method
    with its own Jacobian, as are those not settled after ``iterations`` steps (from where they got to). ``x`` and
    ``F`` are updated in place."""
    from scipy.linalg import lu_factor, lu_solve

    norm = np.max(np.abs(F), axis=1, initial=0.0)
    rows = live & np.isfinite(norm) & (norm >= tol)
    if rows.sum() < 2:
        return
    J = batch.jacobian(x, np.flatnonzero(rows)).mean(axis=0)
    if not np.all(np.isfinite(J)):
        return
    try:
        lu = lu_factor(J, check_finite=False)
    except (ValueError, np.linalg.LinAlgError):
        return
    if not np.all(np.isfinite(lu[0])) or np.min(np.abs(np.diag(lu[0]))) == 0.0:
        return
    x0, F0, norm0 = x.copy(), F.copy(), norm.copy()
    grew = np.zeros(len(x), dtype=int)
    for it in range(iterations):
        active = np.flatnonzero(rows & (norm >= tol))
        if not len(active):
            break
        x[active] -= lu_solve(lu, F[active].T, check_finite=False).T
        F[active] = residual(x, active)
        new = np.max(np.abs(F[active]), axis=1, initial=0.0)
        grew[active] = np.where(~(new < norm[active]), grew[active] + (it > 0), 0)
        stalled = active[~np.isfinite(new) | (grew[active] >= 2)]  # for Newton: from here, or from the start if worse
        norm[active] = new
        back = stalled[~(norm[stalled] < norm0[stalled])]
        x[back], F[back], norm[back] = x0[back], F0[back], norm0[back]
        rows[stalled] = False


class _GarchPath:
    """One equation's GARCH variance, draw by draw: started from its fit's last innovations and variances, carried over
    any periods between the estimation sample and the simulation with the innovations the data imply."""

    def __init__(self, fit: Any, residual: Any, arrays: dict[str, np.ndarray], full: pd.PeriodIndex, first: int):
        v = fit.params.as_dict()
        spec = fit.equation.variance
        self.omega = v["omega"]
        self.alpha = [v[f"alpha[{i}]"] for i in range(1, spec.arch + 1)]
        self.gamma = [v[f"gamma[{i}]"] for i in range(1, spec.asym + 1)]
        self.beta = [v[f"beta[{i}]"] for i in range(1, spec.garch + 1)]
        m = max(len(self.alpha), len(self.gamma), 1)
        e = fit.resid.to_numpy(float)
        h = fit.extra["volatility"].to_numpy(float) ** 2
        self.e = list(e[-m:])
        self.h = list(h[-max(len(self.beta), 1):])
        last = full.get_loc(fit.resid.index[-1]) if fit.resid.index[-1] in full else first - 1
        for pos in range(last + 1, first):  # the gap: innovations from the data, the variance carried forward
            def resolve(name: str, lag: int, pos: int = pos) -> float:
                p = pos + lag
                values = arrays.get(name)
                return float(values[p]) if values is not None and values.ndim == 1 and 0 <= p < len(values) else np.nan

            innovation = float(evaluate(residual, resolve))  # the equation's residual is its innovation
            if not np.isfinite(innovation):
                raise ModelError(f"{fit.equation.label}: the data before the simulation do not give its innovations, which "
                                 "its GARCH variance needs")
            self.h.append(self.variance())
            self.e.append(innovation)

    def variance(self) -> Any:
        h = self.omega + sum(a * self.e[-i] ** 2 for i, a in enumerate(self.alpha, 1))
        h = h + sum(g * self.e[-i] ** 2 * (np.asarray(self.e[-i]) < 0) for i, g in enumerate(self.gamma, 1))
        return h + sum(b * self.h[-j] for j, b in enumerate(self.beta, 1))

    def step(self, z: np.ndarray) -> np.ndarray:
        """This period's innovations, draw by draw: the standardised draws ``z`` scaled by each draw's variance."""
        h = self.variance()
        e = np.sqrt(h) * z
        self.e.append(e)
        self.h.append(h)
        return e


def _without_covariance(model: Any) -> list[str]:
    """The model's fitted equations that have no coefficient covariance to draw from (``params.cov`` None, as for a
    shrinkage fit: it has no standard errors), outside any system estimated together, by equation name."""
    return [label for label, fit in _fitted(model).items()
            if fit.extra.get("system_params") is None and fit.params.cov is None]


def _normal_draws(mean: np.ndarray, cov: Any, draws: int, rng: np.random.Generator) -> np.ndarray | None:
    """Draws from the normal with ``cov``, the parameters it leaves out as not identified (``_held``) held at ``mean``
    and the rest drawn from their block; None when ``cov`` has other missing values."""
    from .._identification import held as _held

    cov = np.asarray(cov, dtype=float)
    out = _held(cov)
    if out is None:
        return None
    if not out:
        return rng.multivariate_normal(mean, cov, size=draws, method="eigh")
    keep = np.setdiff1d(np.arange(len(mean)), out)
    values = np.tile(mean, (draws, 1))
    values[:, keep] = rng.multivariate_normal(mean[keep], cov[np.ix_(keep, keep)], size=draws, method="eigh")
    return values


def _not_identified(model: Any) -> list[str]:
    """The coefficients, as ``equation.coefficient``, that coefficient draws hold at their estimates: those the fit
    could not identify (no standard error: a regressor that is 0 over the sample, say), whose variance is missing."""
    from .._identification import held as _held

    out: list[str] = []
    for label, fit in _fitted(model).items():
        joint = fit.extra.get("system_params")
        if joint is not None:
            held = _held(joint.cov) if joint.cov is not None else None
            names = set(joint.names[i] for i in held or [])
            out += [f"{label}.{n}" for n, full in zip(fit.params.names, fit.extra["system_param_names"]) if full in names]
        elif fit.params.cov is not None:
            out += [f"{label}.{fit.params.names[i]}" for i in _held(fit.params.cov) or []]
    return out


def _coefficient_draws(model: Any, draws: int, rng: np.random.Generator) -> tuple[dict[str, np.ndarray], bool]:
    """Each fitted equation's coefficients, drawn from the normal with their estimated covariance; the equations of a
    system estimated together (SUR, 3SLS, FIML: ``FittedSystem``) jointly, from the system's covariance, cross-equation
    blocks included, once for the system where its first equation comes. Whether any system was drawn jointly. An
    equation with no covariance at all (a shrinkage fit's: Lasso, Ridge, ElasticNet; ``_without_covariance``) keeps its
    estimated coefficients in every draw and takes nothing from ``rng``, so the others' draws are as without it. A
    coefficient the fit could not identify (``_not_identified``: its variance missing) is held at its estimate too, as
    the pseudo-inverse covariance held it, and the rest of its equation or system drawn from their block."""
    out: dict[str, np.ndarray] = {}
    systems: dict[int, dict[str, np.ndarray]] = {}  # each system's draws, by its parameter names
    skip = set(_without_covariance(model))
    for label, fit in _fitted(model).items():
        if label in skip:
            continue
        names = list(fit.params.names)
        joint = fit.extra.get("system_params")
        if joint is not None:
            if id(joint) not in systems:
                values = _normal_draws(np.asarray(joint.values, dtype=float), joint.cov, draws, rng)
                if values is None:
                    raise ModelError(f"the system of equation {label!r} has no coefficient covariance to draw from")
                systems[id(joint)] = {n: values[:, j] for j, n in enumerate(joint.names)}
            full = fit.extra["system_param_names"]
            out.update({f"{label}.{n}": systems[id(joint)][f] for n, f in zip(names, full)})
            continue
        mean = np.array([fit.params.as_dict()[n] for n in names])
        values = _normal_draws(mean, fit.params.cov, draws, rng)
        if values is None:
            raise ModelError(f"equation {label!r} has no coefficient covariance to draw from")
        out.update({f"{label}.{n}": values[:, j] for j, n in enumerate(names)})
    return out, bool(systems)


def backward(model: Any, data: Any, span: Any, scenario: Any, solver: Any, base: Any, draws: int, seed: int | None,
             errors: Any, shock_sd: Mapping[str, float] | None, coefficients: bool,
             error_scale: Mapping[Any, float] | None = None, workers: int | None = None,
             innovations: Any = None) -> Simulations:
    """Draws of a backward-looking model around ``base`` (its deterministic Solution); see the module docstring.
    ``innovations``: a ``Paths`` of kind ``"innovations"``, by equation, added as they are in place of drawn errors."""
    from .model import _prepare

    prep = _prepare(model, data, span, scenario)
    rng = _rng(seed)
    positions = np.flatnonzero(prep.rows)
    T, D = len(positions), int(draws)
    scales = _scales(error_scale, prep.full[positions])
    eqs = prep.eqs
    if innovations is not None:
        from .innovations import described, kept_in_every_period, supplied

        stochastic = list(innovations.names)
        E = supplied(innovations, [e.name for e in model.model_equations], prep.full[positions], "equations of the model",
                     fill=False)
        kept_in_every_period(stochastic, prep, positions)
        D = E.shape[0]
        info = {"errors": "supplied innovations", **described(innovations, prep.full[positions])}
        garch = []
    elif isinstance(errors, pd.DataFrame):
        if shock_sd:
            raise SpecificationError("shock_sd rescales errors drawn from fitted equations: with a residual sample given, "
                                     "scale its columns before passing it")
        E, info, stochastic = _resampled(errors, [e.name for e in eqs], T, D, rng)
        garch: list[str] = []
    else:
        stochastic = [e.name for e in eqs if e.stochastic]
        E, info, garch = _errors(model, stochastic, T, D, errors, shock_sd, rng,
                                 data.frame.reindex(prep.full), prep.full[positions])
    if error_scale:
        info["error_scale"] = {str(p): float(v) for p, v in zip(prep.full[positions], scales) if v != 1.0}
    drawn: dict[str, np.ndarray] = {}
    if coefficients:
        drawn, joint = _coefficient_draws(model, D, rng)
        fixed = _without_covariance(model)
        parts = []
        if drawn:
            parts.append("drawn from their estimated covariance, each system estimated together jointly (across its "
                         "equations), other equations separately" if joint else
                         "drawn from their estimated covariance, each equation separately")
        if fixed:  # a shrinkage fit's: kept as estimated, said rather than refused (only these, or with others drawn)
            its = "its" if len(fixed) == 1 else "their"
            parts.append(f"not drawn for {', '.join(repr(n) for n in fixed)}, with no coefficient covariance (a shrinkage "
                         f"fit such as Lasso, Ridge or ElasticNet has no standard errors): {its} estimated coefficients in "
                         f"every draw, so {its} parameter uncertainty is left out")
            info["coefficients not drawn"] = fixed
        held = _not_identified(model)
        if held:  # a fit's coefficients it could not identify: no variance to draw from, so held, and said
            parts.append(f"{', '.join(held)} held at their estimates: the fit could not identify them (no standard "
                         "error), so their uncertainty is left out")
            info["coefficients not identified"] = held
        info["coefficients"] = "; ".join(parts) or "no fitted equation's coefficients to draw"
    E = E * scales[None, :, None]
    frame = base.frame
    chunks = [c for c in np.array_split(np.arange(D), min(int(workers or 1), D)) if len(c)]
    results = None
    if len(chunks) > 1 and not garch:  # the draws split between processes, each solving its own (the errors drawn here)
        from .._processes import run_in_processes

        jobs = [(_solve_draws, (model, data, span, scenario, solver, frame, E[c], stochastic, {k: v[c] for k, v in drawn.items()}))
                for c in chunks]
        results = run_in_processes(jobs, len(chunks), what="draws")
        if results is not None:
            values = np.concatenate([r[0] for r in results])
            failed = np.concatenate([r[1] for r in results])
            names = results[0][2]
            info["workers"] = len(chunks)
    if results is None:
        values, failed, names = _solve_draws(model, data, span, scenario, solver, frame, E, stochastic, drawn, garch)
    if innovations is not None:  # a draw the innovations mark failed stays failed, its values missing
        from .innovations import failed_before

        before = failed_before(innovations)
        failed = failed | before
        values[before] = np.nan
    if failed.all():
        tried = innovations.draw_ids if innovations is not None else draw_ids(seed, D)
        raise ModelError("no draw of the stochastic simulation could be solved: check the deterministic solution, and "
                         "the size of the errors (shock_sd, or the innovations given)", code="draws_failed",
                         details={"draws": D, "failed": int(failed.sum()), "draw_ids": list(tried[:20]),
                                  "innovations": innovations is not None})
    info.update({"method": "backward-looking model: errors as add factors, each draw solved by Newton's method",
                 "draws": D, "seed": None if innovations is not None else seed, "failed": int(failed.sum())})
    dependent = {e.name: e.dependent for e in model.model_equations}
    units = _units(getattr(data, "variables", None), {**{n: n for n in names},
                                                      **{n: dependent.get(n, n) for n in stochastic}})
    if innovations is not None:  # the units the innovations were given in, over the data's
        units.update(innovations.units)
    ids = innovations.draw_ids if innovations is not None else draw_ids(seed, D)
    return Simulations(values, names, prep.full[positions], info, E, tuple(stochastic), draw_ids=ids,
                       status=tuple("failed" if f else "ok" for f in failed), units=units,
                       weights=None if innovations is None else innovations.weights)


def _solve_draws(model: Any, data: Any, span: Any, scenario: Any, solver: Any, frame: pd.DataFrame, E: np.ndarray,
                 stochastic: list[str], drawn: Mapping[str, np.ndarray], garch: Sequence[str] = ()) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Each draw solved, period by period, with its errors ``E`` (draws x periods x the ``stochastic`` equations) as
    add factors and its coefficients (``drawn``), from the deterministic solution (``frame``): the draws' values
    (draws x periods x variables), which failed, and the variables' names. ``E`` is filled in for GARCH equations."""
    from ..threads import blas_threads
    from .model import _prepare

    prep = _prepare(model, data, span, scenario)
    positions = np.flatnonzero(prep.rows)
    T, D = len(positions), E.shape[0]
    system = model.compile()
    symbolic = {e.name: e.residual for e in system.equations}
    eqs = prep.eqs
    index = {n: k for k, n in enumerate(stochastic)}
    fitted = _fitted(model)
    substituted = {e.name: e.residual for e in model.model_equations}
    paths = {n: _GarchPath(fitted[n], substituted[n], prep.arrays, prep.full, int(positions[0])) for n in garch}
    params: dict[str, Any] = {**dict(system.parameters.values()), **drawn}
    layouts = prep.layouts or [(eqs, prep.unknowns, prep.adjust)]  # partial fixes and holds: the equations by period
    arrays: dict[str, np.ndarray] = dict(prep.arrays)
    for u in dict.fromkeys(u for _, own, _ in layouts for u in own):  # each draw its own path, from the deterministic solution
        start = frame[u].reindex(prep.full).to_numpy(float) if u in frame else arrays[u]
        arrays[u] = np.tile(start, (D, 1))
    batches: dict[int, _Batch] = {}
    failed = np.zeros(D, dtype=bool)
    tol, max_iter = float(getattr(solver, "tol", 1e-10)), max(int(getattr(solver, "max_iter", 50)), 50)
    with blas_threads():  # many small systems: BLAS's threads cost more than they save (pymetrix.threads)
        for t, pos in enumerate(positions):
            for n, path in paths.items():  # GARCH: this period's variance from each draw's own past innovations
                E[:, t, index[n]] = path.step(E[:, t, index[n]])
            k = 0 if prep.layout is None else int(prep.layout[pos])
            eqs, unknowns, adjust = layouts[k]
            if k not in batches:
                batches[k] = _Batch(model, eqs, unknowns, [symbolic[e.name] for e in eqs], arrays, params, D)
            batch = batches[k]
            batch.at(int(pos))
            x = np.nan_to_num(np.stack([arrays[u][:, pos] for u in unknowns], axis=1), nan=1.0)  # the deterministic solution
            add = np.stack([np.full(D, adjust[i][pos]) + (E[:, t, index[e.name]] if e.name in index else 0.0)
                            for i, e in enumerate(eqs)], axis=1)

            def residual(x: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
                return batch.residuals(x, rows) - (add if rows is None else add[rows])  # noqa: B023 (called in this iteration)

            live = ~failed
            F = residual(x)
            _chord(batch, residual, x, F, live, tol)  # most draws settle here; the rest by Newton's method, each its own
            for _ in range(max_iter + 1):
                bad = ~np.all(np.isfinite(F), axis=1)
                failed |= bad & live
                live &= ~bad
                todo = np.flatnonzero(live & (np.max(np.abs(F), axis=1, initial=0.0) >= tol))
                if not len(todo):
                    break
                J = batch.jacobian(x, todo)
                Ft = F[todo]
                nonfinite = ~np.isfinite(J)
                for j in np.flatnonzero(nonfinite.any(axis=(0, 1))):  # an overflowing derivative: a forward difference
                    h = 1e-7 * np.maximum(1.0, np.abs(x[todo, j]))
                    shifted = x.copy()
                    shifted[todo, j] += h
                    column = (residual(shifted, todo) - Ft) / h[:, None]
                    J[:, :, j] = np.where(nonfinite[:, :, j], column, J[:, :, j])
                step = np.zeros((len(todo), x.shape[1]))
                ok = np.ones(len(todo), dtype=bool)
                try:
                    step = np.linalg.solve(J, -Ft[..., None])[..., 0]
                except np.linalg.LinAlgError:  # some draw's Jacobian is singular: solve them one by one, dropping those
                    for r in range(len(todo)):
                        try:
                            step[r] = np.linalg.solve(J[r], -Ft[r])
                        except np.linalg.LinAlgError:
                            ok[r] = False
                    failed[todo[~ok]], live[todo[~ok]] = True, False
                    todo, step = todo[ok], step[ok]
                before = x[todo].copy()
                x[todo] = before + step
                F[todo] = residual(x, todo)
                for _ in range(40):  # a step to where the equations are undefined (the log of a negative level) is halved
                    undefined = ~np.all(np.isfinite(F[todo]), axis=1)
                    if not undefined.any():
                        break
                    rows = todo[undefined]
                    step[undefined] *= 0.5
                    x[rows] = before[undefined] + step[undefined]
                    F[rows] = residual(x, rows)
            else:
                done = np.max(np.abs(F), axis=1) < tol
                failed |= live & ~done
            for j, u in enumerate(unknowns):
                arrays[u][:, pos] = np.where(failed, np.nan, x[:, j])
    names = tuple(dict.fromkeys([*model.endogenous, *scenario.free]))
    values = np.empty((D, T, len(names)))
    for j, n in enumerate(names):
        a = arrays[n]
        values[:, :, j] = a[:, positions] if a.ndim == 2 else np.broadcast_to(a[positions], (D, T))
    values[failed] = np.nan
    return values, failed, names


def observables(measurement: Any, solution: Any, sims: Simulations, data: Any = None, noise: np.ndarray | None = None) -> Simulations:
    """``sims`` with the observed series each draw implies, through ``measurement`` (evaluated exactly, every draw at
    once; lags reach into the solution's history), and the reported ones; with ``data`` and the measurement's
    transforms, the raw series rebuilt in each draw too. ``noise`` (draws x periods x observed series, in the map's
    order): measurement errors added to the observed series, before any raw series is rebuilt from them."""
    frame = solution.frame
    rows = frame.index.get_indexer(sims.periods)
    D = sims.values.shape[0]
    columns: dict[str, np.ndarray] = {}

    def column(name: str) -> np.ndarray:
        if name not in columns:
            base = frame[name].to_numpy(float) if name in frame else np.full(len(frame), np.nan)
            values = np.tile(base, (D, 1))
            if name in sims.names:
                values[:, rows] = sims.values[:, :, sims.names.index(name)]
            columns[name] = values
        return columns[name]

    def resolve(name: str, lag: int) -> np.ndarray:
        values = column(name)
        out = np.full((D, len(rows)), np.nan)
        src = rows + lag
        ok = (src >= 0) & (src < values.shape[1])
        out[:, ok] = values[:, src[ok]]
        return out

    params = dict(measurement.params)
    equations = (*measurement.measurements, *getattr(measurement, "reports", ()))
    extra = [np.broadcast_to(np.asarray(evaluate(m.rhs, resolve, params), float), (D, len(rows))) for m in equations]
    names = [m.observable for m in equations]
    if measurement.trend_exprs:
        trend = measurement.trend_values(sims.periods)
        observed = [m.observable for m in measurement.measurements]
        extra = [e + trend[:, observed.index(n)] if n in measurement.trend_exprs else e for e, n in zip(extra, names)]
    if noise is not None:
        observed = list(measurement.observables)
        extra = [e + noise[:, :, observed.index(n)] if n in observed else e for e, n in zip(extra, names)]
        shared = [n for n in observed if n in sims.names]  # observed as a model variable's own name: that column
        if shared:
            values = sims.values.copy()
            for n in shared:
                values[:, :, sims.names.index(n)] = extra[names.index(n)]
            sims = replace(sims, values=values)
    if data is not None and getattr(measurement, "transform_exprs", None):
        observed = list(measurement.observables)
        _, raw = measurement._reverse(observed, sims.periods, np.stack([extra[names.index(o)] for o in observed], axis=2), data)
        rebuilt = [measurement.transform_exprs[o][1] for o in observed if o in measurement.transform_exprs]
        extra += [raw[:, :, j] for j in range(len(rebuilt))]
        names += rebuilt
    keep = [n for n in names if n not in sims.names]
    values = np.concatenate([sims.values, np.stack([extra[names.index(n)] for n in keep], axis=2)], axis=2) if keep else sims.values
    return replace(sims, values=values, names=(*sims.names, *keep), centre=None)  # a centre is the model variables' only


def _occbin_draw(fit: Any, model: Any, solution: Any, system: Any, span: Any, scenario: Any, data: Any, shocks: bool,
                 seed: int, regimes: tuple[Any, ...] = (), extra: tuple[Any, ...] = ()) -> tuple[Any, Simulations]:
    """One posterior draw's OccBin forecast: the OccBin filter and smoother at the draw's parameters for the state,
    then OccBin's path from there (one path of shocks drawn, as surprises, with ``shocks``); its observed series.
    ``regimes``: the model's known-date regimes at the draw's values (filtered through); ``extra``: those after the
    sample, for the forecast."""
    from ..data import Dataset
    occbin_solution = layer("estimation", "occbin_solution")
    occbin_filter = layer("occbin_filter", "occbin_filter")

    method = fit.provenance.method if fit.provenance else {}
    history = fit.data if data is None else data
    names = list(fit.shock_sd)
    result = occbin_filter(model, history, measurement=system.measurement, shock_sd=dict(system.shock_sd),
                           span=fit.span if data is None else None, start=method.get("filter_start", "auto"), presample=int(method.get("presample", 0) or 0), shocks=names,
                           regimes=regimes or None, shock_corr=getattr(system, "shock_corr", None) or None)
    smoothed = Dataset.from_frame(result.smoothed.frame.drop(columns=names))
    path = occbin_solution(model, solution, system.measurement, dict(system.shock_sd), smoothed, span, scenario,
                           1 if shocks else None, seed, history, (*regimes, *extra), getattr(system, "shock_corr", None) or None)
    if shocks:
        if path.simulation is None or not len(path.simulation.values):
            raise ModelError("the draw's OccBin path does not settle")
        return path, path.simulation
    observed = list(solution.model.observed)
    periods = pd.period_range(*path.span, freq=path.frame.index.freq)
    sims = Simulations(path.frame.loc[periods, observed].to_numpy(float)[None], tuple(observed), periods)
    return path, observables(system.measurement, path, sims, history)


def _measurement_noise(measurement: Any, periods: int, rng: np.random.Generator) -> np.ndarray:
    """One path of measurement errors (1 x periods x observed series) from the map's error covariance."""
    H = np.asarray(measurement.error_covariance(), dtype=float)
    k = H.shape[0]
    if k == 0 or not np.any(H):
        return np.zeros((1, periods, k))
    return rng.multivariate_normal(np.zeros(k), H, size=(1, periods), method="eigh")


def posterior(post: Any, span: Any, scenario: Any, data: Any, tunes: Any, draws: int, shocks: bool, seed: int | None,
              occbin: bool | None = None, regimes: Any = None, measurement_errors: bool = False) -> Any:
    """Forecasts with parameter uncertainty: at ``draws`` posterior draws, spread evenly over the chains, the model is
    solved again, its variables filtered again from the data for their starting values, and (``shocks``) one path of
    its shocks drawn; the observed series through the measurement equations. The deterministic Solution at the
    posterior mode, with these draws.

    ``occbin`` (default: when the model was estimated with the OccBin filter, as ``FittedModel.forecast``): the
    model's occasionally binding constraints respected at every draw, its state from the OccBin filter and smoother
    at that draw's parameters and its path OccBin's forecast from there (``estimation.occbin_solution``), with the
    shocks drawn as surprises in each period.

    Known-date regimes (a model estimated with them): at each draw, the regimes take the draw's values
    (``<parameter>@<regime>``), the state is filtered through their time-varying rules (``regimes.smooth``), and the
    forecast follows them, the fit's regimes after the sample (``ahead``) and ``regimes`` after them.

    ``measurement_errors``: each draw's observed series also get measurement errors, drawn in every period from the
    normal with that draw's measurement-error covariance (``MeasurementMap.error_covariance``: the estimated or given
    ``errors`` and ``error_corr``), so their bands are those of the data rather than of the model's variables; raw
    series rebuilt from observed ones carry them too. Not with OccBin."""
    from .._lineage import unrecorded
    from ..progress import report
    from .model import with_simulation
    from .plans import _solve_plan
    as_regimes, with_values = layer("regimes", "as_regimes", "with_values")

    fit = post.fit
    if occbin is None:
        occbin = str(fit.provenance.method.get("filter", "") if fit.provenance else "").startswith("OccBin")
    if occbin and tunes:
        raise SpecificationError("tunes are for the linear filter: forecast with occbin=False to use them")
    if tunes and data is None:
        raise SpecificationError("give the data to filter again with the tunes: forecast(span, data=..., tunes=...)")
    if int(draws) < 2:
        raise SpecificationError("draws is the number of posterior draws: at least 2")
    if measurement_errors and occbin:
        raise SpecificationError("measurement errors are not drawn with OccBin: forecast with occbin=False to draw them")
    if shocks and scenario is not None and (scenario.hold or scenario.ranges):
        raise SpecificationError("targets with shocks drawn are not supported: forecast with shocks=False to hold targets "
                                 "at each parameter draw")
    own = tuple(getattr(fit, "regimes", ()))
    extra = (*getattr(fit, "ahead", ()), *as_regimes(regimes))
    if tunes and own:
        raise SpecificationError("tunes are not available with regimes")
    base = fit.forecast(span, scenario=scenario, data=data, tunes=tunes, occbin=bool(occbin), regimes=as_regimes(regimes) or None)  # at the posterior mode
    rng = _rng(seed)
    samples = post._subsample(int(draws))
    paths: list[np.ndarray] = []
    names: tuple[str, ...] = ()
    failed = 0
    with unrecorded():  # each draw keeps only its numbers: the data's record is the forecast's own, made once
        for k, values in enumerate(samples):
            report(None, f"forecast at posterior draw {k + 1} of {len(samples)}")  # the app's progress bar; Cancel stops here
            try:
                model, solution, system = fit.evaluate(values)
                drawn = with_values(own, values) if own else ()  # the regimes at this draw's values
                if occbin:
                    path, sims = _occbin_draw(fit, model, solution, system, span, scenario, data, shocks, int(rng.integers(2**63)),
                                              drawn, extra)
                    names = names or sims.names
                    paths.append(sims.values[0][:, [sims.names.index(n) for n in names]])
                    continue
                if drawn:
                    smooth = layer("regimes", "smooth")

                    history = fit.data if data is None else data
                    smoothed = smooth(solution, system, drawn, history, fit.span if data is None else None, shocks=False).smoothed
                    path, used, plan = _solve_plan(solution, smoothed, span, scenario, (*drawn, *extra))
                else:
                    smoothed = system.filter(fit.data, fit.span, tunes=tunes) if data is None else system.filter(data, tunes=tunes)
                    path, used, plan = _solve_plan(solution, smoothed, span, scenario, extra or None)
                if shocks:
                    rules = None if plan is None else [(P, Q) for P, _, Q in plan.period_rules(len(plan.periods))]
                    sims = first_order(used, path, 1, system.shock_sd, int(rng.integers(2**63)), rules=rules,
                                       shock_corr=getattr(system, "shock_corr", None))
                else:
                    observed = list(solution.model.observed)
                    periods = pd.period_range(*path.span, freq=path.frame.index.freq)
                    sims = Simulations(path.frame.loc[periods, observed].to_numpy(float)[None], tuple(observed), periods)
                noise = _measurement_noise(system.measurement, len(sims.periods), rng) if measurement_errors else None
                sims = observables(system.measurement, path, sims, fit.data if data is None else data, noise)
            except (ModelError, ValueError, np.linalg.LinAlgError):  # a draw the model cannot be solved at
                failed += 1
                continue
            names = names or sims.names
            paths.append(sims.values[0][:, [sims.names.index(n) for n in names]])
    if len(paths) < 2:
        raise ModelError(f"the model could be solved at {len(paths)} of {len(samples)} posterior draws: too few to forecast")
    info = {"method": "posterior draws (spread evenly over the chains), each solved and filtered again"
                      + (" with OccBin (the constraints respected)" if occbin else "")
                      + (", with one path of shocks" if shocks else ", without shocks (parameter uncertainty alone)")
                      + (" and of measurement errors" if measurement_errors else ""),
            "draws": len(paths), "parameter draws": len(samples), "seed": seed, "failed": failed, "shocks": bool(shocks),
            "shock_sd": "at each draw" if shocks else {}}
    first, last = base.span
    return with_simulation(base, Simulations(np.stack(paths), names, pd.period_range(first, last, freq=base.frame.index.freq), info))
