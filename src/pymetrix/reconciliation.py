"""Two-way reconciliation: components that add up to a high-frequency total and meet their own low-frequency totals.

    rec = reconcile(quarterly, ["cons", "inv", "gov"], "gdp", low=annual, fixed=["gov"])
    quarterly = quarterly.with_series(**{c: rec.series[c] for c in rec.components})

Each component (often a disaggregated series) is moved as little as possible so that, every high-frequency period,
the components add up to the total, and each component with a series in ``low`` still aggregates to it (sums,
averages, first or last values). Components in ``fixed`` are not moved. The criterion is Di Fonzo and Marini's
(2011) multivariate Denton: the first differences of each component's proportional (``denton``, the default) or
additive (``denton-additive``) adjustment, least-squares balancing (``least-squares``), where each value's
adjustment has a variance proportional to its size, as in Stone, Champernowne and Meade (1942), relative least
squares (``relative``), where each value's adjustment has a standard deviation proportional to its size (the IMF QNA
Manual's balancing step, 2017, equation 22, applied after univariate Denton in its two-step reconciliation), or
weighted least squares (``weighted``), where each component's adjustments have a constant variance, its weight, whatever its level
and sign. ``weights`` scales how much each component moves (larger moves more).

The problem is a quadratic criterion under linear constraints, solved exactly: a particular solution of the
constraints, then the criterion's minimum over their null space; the constraints then hold to rounding error.
Constraints that contradict each other (components' low-frequency totals that do not add up to the total's) are
reported, not spread.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from scipy import linalg

from ._api import api
from .aggregation import conversion_matrix
from .errors import DataError, NotFoundError, SpecificationError
from .output import Table
from ._maturity import maturity
from ._positional import positional

if TYPE_CHECKING:
    from .constraints import Constraints
    from .data import Dataset

__all__ = ["BALANCING_CRITERIA", "Reconciliation", "reconcile", "reconcile_paths", "shrinkage_covariance", "solve_balancing"]

ReconcileMethod = Literal["denton", "denton-additive", "least-squares", "relative", "weighted"]
RECONCILE_METHODS = ("denton", "denton-additive", "least-squares", "relative", "weighted")


def _names(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        return [v for v in value.replace(",", " ").split() if v]
    return [str(v) for v in value]


@maturity("beta")
@positional(4)
@api("pymetrix:reconcile", positional=("components", "total"))
def reconcile(data: Dataset, components: str | Sequence[str] | None = None, total: str | None = None, low: Dataset | None = None, *,
              constraints: Constraints | None = None, covariance: Any = None, fixed: str | Sequence[str] = (),
              method: ReconcileMethod = "denton", conversion: str = "sum", weights: Mapping[str, float] | None = None,
              bounds: Any = None, smoothness: float | Mapping[str, float] | None = None) -> Reconciliation:
    """Reconcile ``components`` (series of ``data``) with their high-frequency ``total`` (a series of ``data``) and,
    where ``low`` has a series of the same name, with that component's low-frequency values; or reconcile the series
    of any linear ``constraints`` (a ``Constraints``: identities, low-frequency values, rows hard or soft).

    ``fixed``: series held as they are. ``method``: ``denton`` (proportional first differences, Di Fonzo and
    Marini's multivariate Denton), ``denton-additive``, ``least-squares`` (each adjustment's variance proportional
    to the value), ``relative`` (minimises sum_c sum_t ((y_ct - p_ct) / p_ct)^2 / w_c: each adjustment's standard
    deviation proportional to the value, so every value moves by about the same percentage; the second step of the
    IMF QNA Manual's two-step reconciliation, after benchmarking each component by univariate Denton), or ``weighted``
    (minimises sum_c sum_t e_ct^2 / w_c: each component's adjustments have a constant variance w_c, whatever its level
    and sign, so with equal weights it is the minimum-norm adjustment).
    ``covariance``: instead of a method's criterion, the covariance of the series' errors (the series stacked one after
    another, each over the reconciled periods: a matrix, or ``{series: ...}`` for series uncorrelated with each other,
    each a matrix, a variance, a DataFrame labelled by period, or the series' ``FittedDisaggregation`` itself, whose
    error covariance given its own low-frequency values is used). The result is then the conditional mean given the
    constraints (generalised least squares), with its conditional covariance (``covariance()``); the covariance may be
    singular, such as one from an exact fit. With fits, this is sequential multivariate disaggregation: each
    component disaggregated on its own, then reconciled with what its fit knows; their annual totals then hold
    without being imposed again (the fits' covariances have no variance there).
    ``conversion``: how the low-frequency values aggregate (sum, average, first, last). ``weights``:
    {series: relative weight}, larger moving more (default 1 each; positive: hold a series with ``fixed``).
    ``bounds``: ``{series: (lower, upper)}`` (each None, a number, or a Series by period; NaN for no bound in a
    period), or one ``(lower, upper)`` for every series: the reconciled values stay within them, such as
    ``{"imports": (0, None)}``. None by default: nothing is bounded, not even at zero (inventories, discrepancies and
    net flows can be negative). The problem is then a quadratic programme, solved exactly (an active-set method);
    bounds that cannot hold with the constraints are reported with the least relaxation that would let them.
    ``smoothness``: Ando's (2024) smooth reconciliation, ``{series: lambda}`` or one lambda for every series: the
    criterion gains ``lambda / v * sum_t (second difference of the reconciled series)^2``, the Hodrick-Prescott
    penalty on its level, where ``v`` is the smallest variance of one of its values (the covariance's diagonal, or
    the reciprocal of the criterion's largest diagonal entry), so lambda is on the Hodrick-Prescott scale (1600 for
    quarterly data smooths as the filter does). With a covariance, the penalty is a prior: the second differences
    near zero, with variance ``v / lambda``; ``covariance()`` then includes it.

    Each dataset is read over its active sample, the same as trimming it: periods outside ``data``'s are not
    reconciled, and ``low``'s values outside its own are not imposed. The provenance records the rule."""
    from .constraints import Constraints
    from .data.sample import blank_outside

    if method not in RECONCILE_METHODS:
        raise SpecificationError(f"method is one of {', '.join(RECONCILE_METHODS)}, not {method!r}")
    if data.kind != "time_series" or data.time_axis is None:
        raise SpecificationError("reconciliation needs a time series dataset")
    if covariance is not None and weights:
        raise SpecificationError("weights scale a method's criterion; a covariance already says how much each value moves")
    if constraints is not None:
        if components is not None or total is not None or low is not None:
            raise SpecificationError("give constraints, or components and a total (with low): not both")
        if not isinstance(constraints, Constraints):
            raise SpecificationError(f"constraints is a Constraints (Constraints.from_identities), not {type(constraints).__name__}")
        return _reconcile_constraints(data, constraints, fixed, method, weights, covariance, bounds, smoothness)
    if components is None or total is None:
        raise SpecificationError("give the components and their total, or constraints")
    names = _names(components)
    held = _names(fixed)
    if len(names) < 2 or len(set(names)) != len(names):
        raise SpecificationError("give two or more different components")
    if total in names:
        raise SpecificationError(f"the total {total!r} cannot also be a component")
    for n in [*names, total]:
        if n not in data.names:
            raise NotFoundError(f"no series {n!r} in the high-frequency data")
    for n in held:
        if n not in names:
            raise NotFoundError(f"the fixed series {n!r} is not one of the components")
    if not [n for n in names if n not in held]:
        raise SpecificationError("every component is fixed: nothing can move to meet the total")
    if low is not None and (low.kind != "time_series" or low.time_axis is None):
        raise SpecificationError("the low-frequency data must be a time series dataset")
    _refuse_chained(data, [*names, total], f"{total} = {' + '.join(names)}")

    rules = {k: d.sample.to_dict() for k, d in (("data", data), ("low", low)) if d is not None and d.meta.sample is not None}
    sample_source = "active sample of the dataset" if rules else "all observations"
    sample_definition = (next(iter(rules.values())) if len(rules) == 1 else rules) if rules else None
    original = data
    data = blank_outside(data)  # values outside each active sample blank: as if trimmed, with the calendar kept
    low = blank_outside(low) if low is not None else None
    w = _weights(weights, names)

    frame = data.frame[[*names, total]].astype(float)
    ok = np.isfinite(frame.to_numpy()).all(axis=1)
    if not ok.any():
        raise DataError("the components and the total have no period in common")
    first, last = np.flatnonzero(ok)[[0, -1]]
    if not ok[first : last + 1].all():
        raise DataError("the components or the total have gaps; reconciliation needs an unbroken sample")
    skipped_rows = [i for i in range(len(frame)) if not first <= i <= last and np.isfinite(frame.iloc[i].to_numpy()).any()]
    full_index = pd.PeriodIndex(frame.index)
    frame = frame.iloc[first : last + 1]
    hi = pd.PeriodIndex(frame.index)
    n = len(hi)
    P = frame[names]
    z = frame[total].to_numpy()

    low_used: dict[str, pd.Series] = {}
    C_of: dict[str, np.ndarray] = {}
    if low is not None:
        for name in names:
            if name in low.names:
                values = low[name].astype(float).dropna()
                covered = [p for p in values.index if p.start_time >= hi[0].start_time and p.end_time <= hi[-1].end_time]
                if covered:
                    lo = pd.PeriodIndex(covered)
                    C_of[name] = conversion_matrix(lo, hi, conversion)
                    low_used[name] = values.loc[lo]
    for name in held:  # a locked component cannot move to meet its benchmark: refuse rather than report success
        if name in C_of:
            _check_locked(data, name, P[name].to_numpy(), low_used[name], C_of[name], hi, conversion)
    skipped = _skipped(data, data.frame[[*names, total]].astype(float), full_index, skipped_rows, low, names, low_used)

    # the components stacked: y = (y_1', ..., y_k')'; the total's rows, then each component's low-frequency rows
    k = len(names)
    G_rows, g_parts = [np.hstack([np.eye(n)] * k)], [z]
    labels = [f"{total} = {' + '.join(names)} [{t}]" for t in hi]
    groups = [f"{total} = {' + '.join(names)}"] * n
    for j, c in enumerate(names):
        if c in C_of:
            row = np.zeros((C_of[c].shape[0], k * n))
            row[:, j * n : (j + 1) * n] = C_of[c]
            G_rows.append(row)
            g_parts.append(low_used[c].to_numpy())
            labels += [f"{c} [{t}, {conversion}]" for t in low_used[c].index]
            groups += [c] * len(low_used[c])
    rows = Constraints(np.vstack(G_rows), np.concatenate(g_parts), tuple(names), hi, tuple(labels), tuple(groups))
    y, cov, info = _solve(rows, P, held, method, w, covariance,
                          "the components' low-frequency totals do not add up to the total's, or a fixed component's do not fit",
                          bounds, smoothness)
    out = P.copy()
    for c in names:
        out[c] = y[rows.positions(c)]
    out.columns.name = None

    spec: dict[str, Any] = {"components": names, "total": total, "method": method}
    if held:
        spec["fixed"] = held
    if conversion != "sum":
        spec["conversion"] = conversion
    if weights:
        spec["weights"] = dict(w)
    if covariance is not None:
        spec["covariance"] = f"given ({rows.size} by {rows.size})"
    spec.update(info.spec)
    fingerprint_extra = None
    if low is not None and low_used:
        from ._capture import data_fingerprint

        fingerprint_extra = data_fingerprint(low, sorted(low_used))
    prov = _provenance(original, low, [*names, total], hi, spec, len(skipped_rows), skipped, sample_source, sample_definition,
                       "covariance" if covariance is not None else method, fingerprint_extra)
    return Reconciliation(out, P.copy(), pd.Series(z, index=hi, name=total), tuple(names), tuple(held),
                          "covariance" if covariance is not None else method, conversion,
                          low_used, C_of, dict(w), prov, skipped, rows, cov, info.lower, info.upper, info.active,
                          info.multipliers, info.smoothness, info.unbounded)


@maturity("beta")
@api("pymetrix:shrinkage_covariance")
def shrinkage_covariance(errors: Any, *, centred: bool = False, weights: Any = None) -> tuple[Any, float]:
    """The covariance of ``errors`` (observations by series: an array or DataFrame) shrunk towards its diagonal, as
    MinT(Shrink) forecast reconciliation uses it (Wickramasuriya, Athanasopoulos and Hyndman, 2019): the off-diagonal
    entries times ``1 - lambda``, the variances kept, with Schafer and Strimmer's (2005) estimate of lambda,

        lambda = sum_{i != j} Var(r_ij) / sum_{i != j} r_ij^2,   clipped to [0, 1],

    ``r_ij`` the sample correlations and ``Var(r_ij)`` their estimated sampling variance. ``centred``: False (the
    default, as forecast errors are) takes the errors' second moments about zero; True about their means. Returns the
    covariance (a DataFrame labelled by series for a DataFrame) and lambda. With more series than observations the
    sample covariance is singular and the shrunk one is not.

    ``weights``: one per observation, non-negative (scaled to sum to one over the complete observations), as a
    weighted set of simulated draws has them. The covariance is then the weighted second moment sum_k w_k x_k x_k',
    and Var(r_ij) the weighted variance of the products z_ki z_kj (with the reliability-weights correction, divided by
    1 - sum w_k^2) times sum w_k^2. With ``centred=True`` the errors are taken about their weighted mean, the
    covariance is the reliability-weighted one, sum_k w_k (x_k - m)(x_k - m)' / (1 - sum w_k^2) (``np.cov`` with
    ``aweights``), and Var(r_ij) = sum w_k^2 [sum_k w_k u_k^2 - (sum_k w_k u_k)^2] / (1 - sum w_k^2)^3 for the
    products u_k = z_ki z_kj: Schafer and Strimmer's n / (n - 1)^3 factor with n written as 1 / sum w_k^2, Kish's
    effective number of observations. Either way, equal weights give the unweighted estimate exactly."""
    frame = errors if isinstance(errors, pd.DataFrame) else None
    X = np.asarray(errors, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2:
        raise SpecificationError("errors are observations by series (two dimensions), with two observations or more")
    complete = np.all(np.isfinite(X), axis=1)
    if weights is not None:
        wt = np.asarray(weights, dtype=float).ravel()
        if wt.size != X.shape[0] or not np.all(np.isfinite(wt)) or np.any(wt < 0):
            raise SpecificationError(f"weights are {X.shape[0]} non-negative numbers, one per observation")
        return _weighted_shrinkage(X[complete], wt[complete], frame, centred)
    X = X[complete]
    n = X.shape[0]
    if n < 2:
        raise DataError("the errors have fewer than two complete observations")
    if centred:
        X = X - X.mean(axis=0)
    S = X.T @ X / (n - 1 if centred else n)
    sd = np.sqrt(np.diag(S))
    lam = 1.0
    if n > 3:
        Z = np.divide(X, sd, out=np.zeros_like(X), where=sd > 0)
        # Var(r_ij), Schafer and Strimmer's estimate, for the products w_kij = z_ki z_kj of standardised errors
        var_r = (Z**2).T @ (Z**2) - (Z.T @ Z) ** 2 / n
        # (scaled for the standard deviations used: the divisor n about zero, n - 1 about the means)
        var_r *= n / (n - 1) ** 3 if centred else 1.0 / (n * (n - 1))
        with np.errstate(invalid="ignore", divide="ignore"):
            R = S / np.outer(sd, sd)
        R = np.nan_to_num(R)
        off = ~np.eye(len(sd), dtype=bool)
        denom = float(np.sum(R[off] ** 2))
        lam = float(np.clip(np.sum(var_r[off]) / denom, 0.0, 1.0)) if denom > 0 else 1.0
    out = (1 - lam) * S
    np.fill_diagonal(out, np.diag(S))
    if frame is not None:
        return pd.DataFrame(out, index=frame.columns, columns=frame.columns), lam
    return out, lam


def _weighted_shrinkage(X: np.ndarray, w: np.ndarray, frame: pd.DataFrame | None,
                        centred: bool = False) -> tuple[Any, float]:
    """``shrinkage_covariance`` with observation weights ``w``, about zero or the weighted mean (see there)."""
    if len(X) < 2 or np.count_nonzero(w) < 2:
        raise DataError("the errors have fewer than two complete observations with weight")
    w = w / w.sum()
    sw2 = float(np.sum(w**2))  # 1 / n with equal weights
    if centred:
        X = X - w @ X
        S = X.T @ (w[:, None] * X) / (1.0 - sw2)  # the divisor n - 1 with equal weights
    else:
        S = X.T @ (w[:, None] * X)
    sd = np.sqrt(np.diag(S))
    lam = 1.0
    if np.count_nonzero(w) > 3 and sw2 < 1:
        Z = np.divide(X, sd, out=np.zeros_like(X), where=sd > 0)
        mean_u = Z.T @ (w[:, None] * Z)  # the weighted mean of the products z_ki z_kj
        second = (Z**2).T @ (w[:, None] * Z**2)
        if centred:  # n / (n - 1)^3 [sum u^2 - (sum u)^2 / n], with n = 1 / sum w^2
            var_r = sw2 * (second - mean_u**2) / (1.0 - sw2) ** 3
            R = mean_u / (1.0 - sw2)  # the correlations
        else:
            var_r = (second - mean_u**2) / (1.0 - sw2) * sw2
            R = mean_u
        off = ~np.eye(len(sd), dtype=bool)
        denom = float(np.sum(R[off] ** 2))
        lam = float(np.clip(np.sum(var_r[off]) / denom, 0.0, 1.0)) if denom > 0 else 1.0
    out = (1 - lam) * S
    np.fill_diagonal(out, np.diag(S))
    if frame is not None:
        return pd.DataFrame(out, index=frame.columns, columns=frame.columns), lam
    return out, lam


@maturity("beta")
@api("pymetrix:reconcile_paths", positional=("constraints",))
def reconcile_paths(paths: Any, constraints: Constraints, *, method: ReconcileMethod = "weighted", covariance: Any = None,
                    fixed: str | Sequence[str] = (), weights: Mapping[str, float] | None = None, bounds: Any = None,
                    smoothness: float | Mapping[str, float] | None = None, seed: int | None = None) -> Any:
    """Reconcile simulated paths (a ``Paths``: forecast draws, disaggregation draws, scenarios) to ``constraints`` (on
    the paths' series and periods): each draw moved as ``reconcile`` would move it, so every draw meets the hard rows
    (Panagiotelis et al., 2023; Girolimetto et al., 2024, reconcile sample paths this way). The point is reconciled
    too, and is the result's point.

    The criterion is the same for every draw: ``method`` (built from the paths' point, so proportional criteria do not
    change from draw to draw) or ``covariance``: a matrix, ``{series: ...}`` as for ``reconcile``, ``"sample"`` (the
    draws' own covariance about the point, weighted by the paths' ``weights`` when they have them) or ``"shrink"``
    (that covariance shrunk towards its diagonal, ``shrinkage_covariance``, weighted the same way: MinT(Shrink),
    Wickramasuriya, Athanasopoulos and Hyndman, 2019). With a covariance and
    draws from ``N(point, covariance)``, each reconciled draw is a draw from the distribution given the constraints
    (Matheron's rule), so their quantiles are the conditional ones. ``fixed`` series keep each draw's own values (a
    total forecast held, say); ``bounds`` and ``smoothness`` as for ``reconcile`` (with bounds, each draw is solved
    on its own: the draws are then projected, not drawn from a truncated distribution). With a covariance, soft rows
    and smoothness are observations with noise, so each draw is conditioned on its own noisy target, drawn with
    ``seed`` (default the paths' seed), as Matheron's rule needs. Each draw keeps its ID and status; a failed draw
    (its values missing) is left as it is."""
    from .constraints import Constraints
    from .paths import Paths

    if not isinstance(paths, Paths):
        raise SpecificationError(f"paths is a Paths (fit.draws, Paths.from_draws), not {type(paths).__name__}")
    if not isinstance(constraints, Constraints) or constraints.index is None:
        raise SpecificationError("constraints is a Constraints on series (Constraints.from_identities)")
    if method not in RECONCILE_METHODS:
        raise SpecificationError(f"method is one of {', '.join(RECONCILE_METHODS)}, not {method!r}")
    if covariance is not None and weights:
        raise SpecificationError("weights scale a method's criterion; a covariance already says how much each value moves")
    c = constraints
    missing = [n for n in c.names if n not in paths.names]
    if missing:
        raise NotFoundError(f"the paths have no series {missing[0]!r}")
    if len(c.index) != len(paths.index) or not bool((c.index == paths.index).all()):
        raise SpecificationError(f"the constraints are on {c.index[0]} to {c.index[-1]}; the paths on {paths.index[0]} to "
                                 f"{paths.index[-1]}: build them on the same periods")
    held = _names(fixed)
    for n in held:
        if n not in c.names:
            raise NotFoundError(f"the fixed series {n!r} is not one of the constrained series")
    m = len(paths.index)
    cols = np.concatenate([np.arange(paths.names.index(n) * m, (paths.names.index(n) + 1) * m) for n in c.names])
    ok = paths._ok()  # a failed draw keeps its ID and place, its values missing: not reconciled
    if not ok.any():
        raise SpecificationError("every draw of these paths failed: there is nothing to reconcile")
    V = paths.values[ok][:, cols]
    point = paths.point[cols]
    P = pd.DataFrame(point.reshape(len(c.names), m).T, index=c.index, columns=list(c.names))
    label = covariance if isinstance(covariance, str) else None
    if isinstance(covariance, str):
        if covariance not in ("sample", "shrink"):
            raise SpecificationError(f"covariance is a matrix, {{series: ...}}, 'sample' or 'shrink'; not {covariance!r}")
        if paths.draws < 2:
            raise SpecificationError("a covariance from the draws needs two draws or more")
        E = V - point
        wd = paths._ok_weights()  # the draws' weights (None: equal), over the draws that did not fail
        if wd is None:
            covariance = E.T @ E / len(E) if covariance == "sample" else shrinkage_covariance(E)[0]
        else:
            wd = wd / wd.sum()
            covariance = E.T @ (wd[:, None] * E) if covariance == "sample" else shrinkage_covariance(E, weights=wd)[0]
    w = _weights(weights, list(c.names))
    from ._random import generator

    rng = generator(paths.seed if seed is None else seed)
    y, _, info = _solve(c, P, held, method, w, covariance, "the constraints contradict each other", bounds, smoothness, V,
                        rng)
    values = paths.values.copy()
    values[np.ix_(ok, cols)] = info.draws
    new_point = paths.point.copy()
    new_point[cols] = y
    by = ", weighted by the draws' weights" if paths.weights is not None else ""
    used = f"covariance ({label}{by})" if label else ("covariance" if covariance is not None else method)
    notes = (*paths.notes, f"Reconciled to {len(set(c.groups))} constraint{'s' if len(set(c.groups)) != 1 else ''} by {used}"
             + (f"; {', '.join(held)} held at each draw's values" if held else ""))
    hard = c.hard
    Gh = np.zeros((int(hard.sum()), values.shape[1]))
    Gh[:, cols] = c.G[hard]
    return Paths(values, paths.names, paths.index, new_point, paths.seed, paths.parameters,
                 f"{paths.source} reconciled" if paths.source else "reconciled", Gh, c.g[hard], notes, paths.provenance,
                 paths.indicators, draw_ids=paths.draw_ids, status=paths.status, kind=paths.kind,
                 units=paths.units, weights=paths.weights)


def _weights(weights: Mapping[str, float] | None, names: Sequence[str]) -> dict[str, float]:
    w = {n: 1.0 for n in names}
    for k, v in (weights or {}).items():
        if k not in names:
            raise NotFoundError(f"weights names {k!r}, which is not one of the series")
        if not float(v) > 0:
            raise SpecificationError(f"weights are positive ({k!r} has {v!r}); to hold a series as it is, list it in fixed")
        w[k] = float(v)
    return w


def _refuse_chained(data: Dataset, names: Sequence[str], what: str) -> None:
    """Chain-linked volumes do not add up: an adding-up constraint among them is refused."""
    from .metadata import Prices

    chained = [n for n in names if getattr(data.variables.get(n), "prices", None) == Prices.CHAINED]
    if chained:
        raise SpecificationError(f"{what} adds chain-linked volumes ({', '.join(chained)}), which do not add up: reconcile at "
                                 "current or previous-year prices, then chain-link the result")


def _criterion(method: str, x: np.ndarray, w: float, scale: float, name: str) -> np.ndarray:
    """A series' block of the criterion matrix for ``method``."""
    n = len(x)
    D = (np.eye(n) - np.eye(n, k=-1))[1:]
    if method == "denton":
        if np.any(x == 0):
            raise SpecificationError(f"proportional Denton needs series without zeros ({name!r} has some); use denton-additive")
        Wc = D @ np.diag(1.0 / x)
        return Wc.T @ Wc / w
    if method == "denton-additive":
        return D.T @ D / w
    if method == "relative":  # sum ((y - p) / p)^2 / w_c: a standard deviation proportional to the value
        if np.any(x == 0):
            raise SpecificationError(f"relative least squares needs series without zeros ({name!r} has some): a zero "
                                     "cannot move by a percentage; use least-squares or weighted")
        return np.diag(1.0 / (w * x * x))
    if method == "weighted":  # e_c' e_c / w_c: a constant variance w_c, whatever the level and sign
        return np.eye(n) / w
    return np.diag(1.0 / (w * np.maximum(np.abs(x), 1e-12 * scale)))


def _block(value: Any, name: str, index: pd.PeriodIndex) -> np.ndarray:
    """One series' covariance over ``index``: a fit (``FittedDisaggregation``: its error covariance given its own
    low-frequency data), a DataFrame labelled by period (taken at ``index``'s periods), a matrix, or a variance."""
    if hasattr(value, "covariance") and hasattr(value, "series") and callable(value.covariance):
        value = value.covariance()
    m = len(index)
    if isinstance(value, pd.DataFrame):
        labels = [str(p) for p in index]
        frame = value.copy()
        frame.index = [str(i) for i in frame.index]
        frame.columns = [str(c) for c in frame.columns]
        missing = [lab for lab in labels if lab not in frame.index or lab not in frame.columns]
        if missing:
            raise DataError(f"{name!r}'s covariance has no row for {missing[0]}: it must cover the reconciled periods "
                            f"({labels[0]} to {labels[-1]})")
        return frame.loc[labels, labels].to_numpy(dtype=float)
    block = np.atleast_2d(np.asarray(value, dtype=float))
    if block.shape == (1, 1):
        return block[0, 0] * np.eye(m)
    if block.shape != (m, m):
        raise SpecificationError(f"{name!r}'s covariance is {m} by {m} (its periods), not {block.shape}")
    return block


def _covariance(covariance: Any, c: Constraints, held: Sequence[str]) -> np.ndarray:
    """The stacked series' covariance: a matrix (or a DataFrame labelled by series and period, as
    ``Reconciliation.covariance()`` gives), or {series: a fit, a matrix, a period-labelled DataFrame or a variance}
    (block diagonal; a fixed series may be left out)."""
    N = c.size
    if isinstance(covariance, Mapping):
        S = np.zeros((N, N))
        for k in covariance:
            if k not in c.names:
                raise NotFoundError(f"covariance names {k!r}, which is not one of the series")
        for name in c.names:
            at = c.positions(name)
            if name not in covariance:
                if name in held:
                    continue
                raise SpecificationError(f"covariance has no matrix for {name!r}; give one for each series that moves")
            S[at, at] = _block(covariance[name], name, c.index)
    elif isinstance(covariance, pd.DataFrame) and isinstance(covariance.index, pd.MultiIndex):
        keys = [(n, str(p)) for n in c.names for p in c.index]
        frame = covariance.copy()
        frame.index = pd.MultiIndex.from_tuples([(str(a), str(b)) for a, b in frame.index])
        frame.columns = pd.MultiIndex.from_tuples([(str(a), str(b)) for a, b in frame.columns])
        missing = [k for k in keys if k not in frame.index]
        if missing:
            raise DataError(f"the covariance has no row for {missing[0][0]} in {missing[0][1]}")
        S = frame.loc[keys, keys].to_numpy(dtype=float)
    else:
        S = np.asarray(covariance.to_numpy() if isinstance(covariance, pd.DataFrame) else covariance, dtype=float)
        if S.shape != (N, N):
            raise SpecificationError(f"the covariance is {N} by {N} (the series stacked, each over its {N // len(c.names)} periods), "
                                     f"not {S.shape}")
    if not np.all(np.isfinite(S)):
        raise DataError("the covariance has missing or infinite values")
    if not np.allclose(S, S.T, rtol=1e-10, atol=1e-12 * max(1.0, float(np.abs(S).max()))):
        raise SpecificationError("the covariance must be symmetric")
    w = np.linalg.eigvalsh((S + S.T) / 2)
    if w.size and w[0] < -1e-8 * max(1.0, float(w[-1])):
        raise SpecificationError("the covariance must be positive semi-definite (it has a negative eigenvalue)")
    return S


@dataclass(frozen=True)
class _Extras:
    """What bounds and smoothness added to a solve: the stacked bounds (None without), each value's state at the
    solution (-1 lower, +1 upper, 0 free), the bounds' multipliers, each series' smoothness, and the spec entries."""

    lower: np.ndarray | None = None
    upper: np.ndarray | None = None
    active: np.ndarray | None = None
    multipliers: np.ndarray | None = None
    smoothness: dict[str, float] = field(default_factory=dict)
    spec: dict[str, Any] = field(default_factory=dict)
    unbounded: np.ndarray | None = None  # with a covariance and bounds: the conditional mean before the bounds
    draws: np.ndarray | None = None  # with draws given: each reconciled the same way (draws by values)


def _bound_side(value: Any, name: str, index: pd.PeriodIndex, side: str) -> np.ndarray:
    m = len(index)
    if value is None:
        return np.full(m, np.nan)
    if isinstance(value, pd.Series):
        labels = {str(k): v for k, v in value.items()}
        return np.array([float(labels.get(str(t), np.nan)) for t in index])
    arr = np.atleast_1d(np.asarray(value, dtype=float))
    if arr.size == 1:
        return np.full(m, float(arr[0]))
    if arr.size != m:
        raise SpecificationError(f"{name!r}'s {side} bound has {arr.size} values; give one, or one per period ({m})")
    return arr.astype(float)


def _bound_vectors(bounds: Any, c: Constraints) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """``{series: (lower, upper)}`` or one ``(lower, upper)`` for all, as stacked vectors (NaN: unbounded)."""
    N = c.size
    lower, upper = np.full(N, np.nan), np.full(N, np.nan)
    if isinstance(bounds, Mapping):
        pairs = dict(bounds)
        for k in pairs:
            if k not in c.names:
                raise NotFoundError(f"bounds names {k!r}, which is not one of the series")
    elif isinstance(bounds, tuple | list) and len(bounds) == 2:
        pairs = {n: tuple(bounds) for n in c.names}
    else:
        raise SpecificationError("bounds is {series: (lower, upper)}, or one (lower, upper) for every series")
    spec: dict[str, Any] = {}
    for name, pair in pairs.items():
        if not isinstance(pair, tuple | list) or len(pair) != 2:
            raise SpecificationError(f"{name!r}'s bounds are a pair (lower, upper), each None, a number or a series")
        at = c.positions(name)
        lower[at] = _bound_side(pair[0], name, c.index, "lower")
        upper[at] = _bound_side(pair[1], name, c.index, "upper")
        spec[name] = [_describe_bound(pair[0]), _describe_bound(pair[1])]
    bad = np.flatnonzero(np.isfinite(lower) & np.isfinite(upper) & (lower > upper))
    if bad.size:
        raise SpecificationError(f"a lower bound is above its upper bound ({_value_label(c, int(bad[0]))})")
    return lower, upper, spec


def _describe_bound(value: Any) -> Any:
    if value is None:
        return None
    arr = np.atleast_1d(np.asarray(value, dtype=float)) if not isinstance(value, pd.Series) else value.to_numpy(dtype=float)
    return float(arr[0]) if arr.size == 1 else "by period"


def _value_label(c: Constraints, i: int) -> str:
    if c.index is None or not len(c.names):
        return f"value {i}"
    m = len(c.index)
    return f"{c.names[i // m]} [{c.index[i % m]}]"


def _infeasible_bounds(c: Constraints, A: np.ndarray, b: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                       label: Any = None) -> SpecificationError:
    """The error for bounds the constraints cannot meet: the least relaxation that would let them, largest first."""
    from ._conditional import relaxation

    label = label or (lambda i: _value_label(c, i))
    relaxed = relaxation(A, b, np.where(np.isnan(lower), -np.inf, lower), np.where(np.isnan(upper), np.inf, upper))
    if relaxed is None:
        return SpecificationError("the constraints contradict each other, whatever the bounds")
    down, up = relaxed
    tol = 1e-9 * max(1.0, float(np.max(np.abs(b))) if len(b) else 1.0)
    groups: dict[tuple[str, str, float], list[tuple[float, str]]] = {}
    for side, amount, bound in (("lower", down, lower), ("upper", up, upper)):
        for i in np.flatnonzero(amount > tol):
            text = label(i)
            who, _, when = text.partition(" [")
            groups.setdefault((who, side, float(bound[i])), []).append((float(amount[i]), when.rstrip("]")))
    parts = []
    for (who, side, bound), items in sorted(groups.items(), key=lambda kv: -sum(a for a, _ in kv[1])):
        big, when = max(items)
        move = "down" if side == "lower" else "up"
        if len(items) > 1:
            parts.append(f"{who}'s {side} bound {bound:g} {move} in {len(items)} periods (by up to {big:.4g}, in {when})")
        else:
            parts.append(f"{who}'s {side} bound {bound:g} {move} by {big:.4g}" + (f" ({when})" if when else ""))
    total = float(down.sum() + up.sum())
    shown = "; ".join(parts[:6]) + (f"; and {len(parts) - 6} more" if len(parts) > 6 else "")
    err = SpecificationError(f"the bounds cannot hold together with the constraints: the least relaxation that lets them "
                             f"(in total {total:.4g}) moves {shown}")
    err.code = "infeasible_bounds"  # type: ignore[attr-defined]
    err.details = {"bounds": [{"series": who, "side": side, "bound": bound, "periods": [w for _, w in items],  # type: ignore[attr-defined]
                               "relaxation": float(sum(a for a, _ in items))}
                              for (who, side, bound), items in sorted(groups.items(), key=lambda kv: -sum(a for a, _ in kv[1]))],
                   "relaxation": total}
    return err


def _contradiction(c: Constraints, A: np.ndarray, b: np.ndarray, fixed_at: np.ndarray, p: np.ndarray, held: Sequence[str],
                   miss: float, why: str, scale: float) -> SpecificationError:
    """The error for hard rows that no values of the free series can meet: the rows that cannot all hold (the least-squares
    gaps of the free values, largest first, by group) and the fixed series in them. ``code`` is
    ``"contradictory_constraints"``; ``details`` has ``rows`` ({label: gap}), ``groups`` and ``fixed`` (the fixed series
    in those rows)."""
    free = ~fixed_at
    target = b - A[:, fixed_at] @ p[fixed_at]
    x = linalg.lstsq(A[:, free], target)[0] if free.any() else np.zeros(0)
    gaps = target - A[:, free] @ x
    hard_labels = [lab for lab, h in zip(c.labels, c.hard, strict=True) if h]
    hard_groups = [grp for grp, h in zip(c.groups, c.hard, strict=True) if h]
    off = [i for i in np.argsort(-np.abs(gaps)) if abs(gaps[i]) > 1e-8 * scale]
    rows = {hard_labels[i]: float(gaps[i]) for i in off}
    groups = list(dict.fromkeys(hard_groups[i] for i in off))
    involved = [n for n in held if any(np.any(A[i, c.positions(n)]) for i in off)]
    shown = "; ".join(f"{hard_labels[i]} (by {abs(gaps[i]):.4g})" for i in off[:4]) + (f"; and {len(off) - 4} more" if len(off) > 4 else "")
    text = (f"the constraints contradict each other (by up to {miss:.4g}): {why}; the rows that cannot all hold: {shown}"
            + (f"; fixed series in them: {', '.join(involved)}" if involved else "") + "; correct the data or fix fewer series")
    err = SpecificationError(text)
    err.code = "contradictory_constraints"  # type: ignore[attr-defined]
    err.details = {"rows": rows, "groups": groups, "fixed": involved, "miss": float(miss)}  # type: ignore[attr-defined]
    return err


def _smoothness(smoothness: Any, c: Constraints, held: Sequence[str]) -> dict[str, float]:
    if smoothness is None:
        return {}
    if isinstance(smoothness, Mapping):
        for k in smoothness:
            if k not in c.names:
                raise NotFoundError(f"smoothness names {k!r}, which is not one of the series")
        lam = {str(k): float(v) for k, v in smoothness.items()}
    else:
        lam = {n: float(smoothness) for n in c.names if n not in held}
    for k, v in lam.items():
        if not np.isfinite(v) or v < 0:
            raise SpecificationError(f"smoothness is a lambda of zero or more ({k!r} has {v!r})")
        if k in held and v > 0:
            raise SpecificationError(f"{k!r} is fixed, so it cannot be smoothed")
    if c.index is None or len(c.index) < 3:
        raise SpecificationError("smoothness penalises second differences over time: it needs three periods or more")
    return {k: v for k, v in lam.items() if v > 0}


def _smoothing_rows(lam: Mapping[str, float], c: Constraints, scale_of: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Ando's penalty as soft rows: each smoothed series' second differences, observed as zero with variance
    ``v / lambda``."""
    m = len(c.index)
    D2 = (np.eye(m) - 2 * np.eye(m, k=1) + np.eye(m, k=2))[: m - 2]
    rows, var = [], []
    for name, value in lam.items():
        block = np.zeros((m - 2, c.size))
        block[:, c.positions(name)] = D2
        rows.append(block)
        var.append(np.full(m - 2, scale_of[name] / value))
    return np.vstack(rows), np.concatenate(var)


def _solve(c: Constraints, P: pd.DataFrame, held: Sequence[str], method: str, w: Mapping[str, float], covariance: Any,
           why: str, bounds: Any = None, smoothness: Any = None, draws: np.ndarray | None = None,
           rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray | None, _Extras]:
    """The reconciled stacked vector (fixed series included), with a covariance its conditional covariance, and what
    bounds and smoothness added; with ``draws`` (draws by stacked values), each reconciled by the same criterion (or
    covariance), a fixed series held at each draw's own values."""
    from dataclasses import replace

    from ._conditional import _factor, bounded, condition, condition_many, minimum, minimum_many
    from ._random import generator as _generator

    p = c.vector(P)
    N = c.size
    fixed_at = np.zeros(N, dtype=bool)
    for name in held:
        fixed_at[c.positions(name)] = True
    A, b, H, d, R = c.A, c.b, c.H, c.d, c.R
    scale = max(1.0, float(np.max(np.abs(b)))) if len(b) else 1.0
    lam = _smoothness(smoothness, c, held)
    spec: dict[str, Any] = {}
    lower = upper = None
    if bounds is not None:
        lower, upper, spec["bounds"] = _bound_vectors(bounds, c)
        out = np.flatnonzero(fixed_at & ((p < np.nan_to_num(lower, nan=-np.inf)) | (p > np.nan_to_num(upper, nan=np.inf))))
        if out.size:
            raise SpecificationError(f"a fixed series is outside its bounds ({_value_label(c, int(out[0]))} is {p[out[0]]:g}), "
                                     "and a fixed series does not move")
    if lam:
        spec["smoothness"] = dict(lam)
    if covariance is not None:
        S = _covariance(covariance, c, held)
        if lam:
            diag = np.diag(S)
            scale_of = {}
            for name in lam:
                v = diag[c.positions(name)]
                v = v[v > 0]
                if not v.size:
                    raise SpecificationError(f"{name!r} has no variance in the covariance, so smoothing cannot move it")
                scale_of[name] = float(v.min())
            Hs, vs = _smoothing_rows(lam, c, scale_of)
            H, d = np.vstack([H, Hs]), np.concatenate([d, np.zeros(len(vs))])
            R = linalg.block_diag(R, np.diag(vs)) if R.size else np.diag(vs)
        if fixed_at.any():  # a fixed series is known: conditioning on it moves nothing, but correlated series learn from it
            F = np.eye(N)[fixed_at]
            A, b = np.vstack([A, F]), np.concatenate([b, p[fixed_at]])
        result = condition(p, S, A, b, H, d, R)
        if result.miss > 1e-8 * scale:
            raise SpecificationError(f"the constraints cannot be met (by up to {result.miss:.4g}): {why}, or they need a value "
                                     "the covariance gives no variance to move (fits' covariances have none in their own "
                                     "low-frequency totals, so those must already add up)")
        y = result.mean
        y[fixed_at] = p[fixed_at]
        moved = None
        if draws is not None:
            V = np.asarray(draws, dtype=float)
            B = np.vstack([np.repeat(c.b.reshape(-1, 1), len(V), axis=1), V[:, fixed_at].T]) if fixed_at.any() else c.b
            Dv = d
            if len(d):  # Matheron's rule: each draw is conditioned on the soft rows' target plus its own noise from R
                gen = rng if rng is not None else _generator(0)
                Dv = d[:, None] + _factor(np.atleast_2d(R)) @ gen.standard_normal((len(d), len(V)))
            Y, gap = condition_many(V.T, S, A, B, H, Dv, R)
            if gap > 1e-8 * scale:
                raise SpecificationError(f"the draws cannot be reconciled (by up to {gap:.4g}): they need a value the covariance "
                                         "gives no variance to move")
            moved = Y.T
            moved[:, fixed_at] = V[:, fixed_at]
        if lower is None:
            return y, result.cov, _Extras(smoothness=lam, spec=spec, draws=moved)
        # the bounded conditional mean: the closest point to the mean, in the conditional covariance's metric, on the
        # values it can reach (the directions with variance) that meets the bounds: the truncated distribution's mode
        C = (result.cov + result.cov.T) / 2
        evals, U = np.linalg.eigh(C)
        keep = evals > 1e-10 * max(float(evals[-1]), 1e-300)
        Q = (U[:, keep] / evals[keep]) @ U[:, keep].T
        U0 = U[:, ~keep].T
        sol = bounded(Q, y, U0, U0 @ y, lower=lower, upper=upper)
        if not sol.feasible:
            raise _infeasible_bounds(c, U0, U0 @ y, lower, upper)  # the rows the values cannot leave: constraints, no variance
        if moved is not None:
            for i, v in enumerate(moved):
                one = bounded(Q, v, U0, U0 @ v, lower=lower, upper=upper)
                if not one.feasible:
                    raise _infeasible_bounds(c, U0, U0 @ v, lower, upper, lambda j, i=i: f"draw {i}, " + _value_label(c, j))
                moved[i] = one.y
        return sol.y, result.cov, _Extras(lower, upper, sol.active, sol.multipliers, lam, spec, y, moved)
    free = ~fixed_at
    big = float(np.abs(P.to_numpy()).max()) if P.size else 1.0
    blocks, scale_of = [], {}
    for name in c.names:
        if name not in held:
            at = c.positions(name)
            blocks.append(_criterion(method, p[at], w.get(name, 1.0), max(big, 1.0), name))
            scale_of[name] = 1.0 / float(np.max(np.diag(blocks[-1])))
    if lam:
        Hs, vs = _smoothing_rows(lam, c, scale_of)
        H, d = np.vstack([H, Hs]), np.concatenate([d, np.zeros(len(vs))])
        R = linalg.block_diag(R, np.diag(vs)) if R.size else np.diag(vs)
    from scipy import sparse

    from ._conditional import SPARSE_FROM

    if int(free.sum()) >= SPARSE_FROM:  # each block is banded (Denton) or diagonal: kept sparse, zeros dropped
        Q = sparse.block_diag([sparse.csr_matrix(block) for block in blocks], format="csr")
    else:
        Q = linalg.block_diag(*blocks)
    soft = len(d) > 0
    args = (Q, p[free], A[:, free], b - A[:, fixed_at] @ p[fixed_at], H[:, free] if soft else None,
            d - H[:, fixed_at] @ p[fixed_at] if soft else None, R if soft else None)
    extras = _Extras(smoothness=lam, spec=spec)
    if lower is None:
        solved, miss = minimum(*args)
    else:
        sol = bounded(*args, lower=lower[free], upper=upper[free])
        solved, miss = sol.y, sol.miss
        if miss <= 1e-8 * scale and not sol.feasible:
            raise _infeasible_bounds(c, A, b, np.where(fixed_at, p, lower), np.where(fixed_at, p, upper))
        active, mult = np.zeros(N, dtype=int), np.zeros(N)
        active[free], mult[free] = sol.active, sol.multipliers
        extras = _Extras(lower, upper, active, mult, lam, spec)
    if miss > 1e-8 * scale:
        raise _contradiction(c, A, b, fixed_at, p, held, miss, why, scale)
    y = p.copy()
    y[free] = solved
    if draws is not None:
        V = np.asarray(draws, dtype=float)
        Vf = V[:, fixed_at].T
        Bv = b.reshape(-1, 1) - A[:, fixed_at] @ Vf
        Dv = d.reshape(-1, 1) - H[:, fixed_at] @ Vf if soft else None
        moved = V.copy()
        if lower is None:
            Y, gap = minimum_many(Q, V[:, free].T, A[:, free], Bv, H[:, free] if soft else None, Dv, R if soft else None)
            if gap > 1e-8 * scale:
                raise SpecificationError(f"the draws cannot be reconciled (by up to {gap:.4g}): {why}")
            moved[:, free] = Y.T
        else:
            for i, v in enumerate(V):
                one = bounded(Q, v[free], A[:, free], Bv[:, i], H[:, free] if soft else None, Dv[:, i] if soft else None,
                              R if soft else None, lower=lower[free], upper=upper[free])
                if not one.feasible:
                    raise _infeasible_bounds(c, A, b, np.where(fixed_at, v, lower), np.where(fixed_at, v, upper),
                                             lambda j, i=i: f"draw {i}, " + _value_label(c, j))
                moved[i, free] = one.y
        extras = replace(extras, draws=moved)
    return y, None, extras


def _provenance(original: Dataset, low: Dataset | None, names: Sequence[str], hi: pd.PeriodIndex, spec: dict[str, Any], skipped_n: int,
                skipped: tuple[str, ...], sample_source: str, sample_definition: Any, method: str, extra: str | None) -> Any:
    from ._capture import data_fingerprint, is_confidential
    from ._version import __version__
    from .metadata import Provenance

    fingerprint = data_fingerprint(original, list(names), hi)
    if extra:
        fingerprint = f"{fingerprint}:{extra}"
    vintages = {c: original.variables[c].vintage for c in names if c in original.variables}
    return Provenance(vintages, spec, {"type": "reconciliation", "method": method}, (str(hi[0]), str(hi[-1])), len(hi),
                      skipped_n, package_version=__version__, data_fingerprint=fingerprint, warnings=skipped,
                      sample_source=sample_source, sample_definition=sample_definition,
                      confidential=is_confidential(original) or is_confidential(low))  # (a time series: no unit is named)


def _reconcile_constraints(data: Dataset, c: Constraints, fixed: Any, method: str, weights: Mapping[str, float] | None,
                           covariance: Any, bounds: Any = None, smoothness: Any = None) -> Reconciliation:
    from .data.sample import blank_outside

    if c.index is None:
        raise SpecificationError("these constraints are on a plain vector; reconcile series with Constraints.from_identities, "
                                 "or balance a vector with solve_balancing")
    names = list(c.names)
    held = _names(fixed)
    for n in names:
        if n not in data.names:
            raise NotFoundError(f"no series {n!r} in the data")
    for n in held:
        if n not in names:
            raise NotFoundError(f"the fixed series {n!r} is not one of the constrained series")
    if not [n for n in names if n not in held]:
        raise SpecificationError("every series is fixed: nothing can move to meet the constraints")
    rules = {"data": data.sample.to_dict()} if data.meta.sample is not None else {}
    original = data
    data = blank_outside(data)
    try:
        P = data.frame.loc[c.index, names].astype(float)
    except KeyError:
        raise DataError(f"the data do not cover the constraints' periods ({c.index[0]} to {c.index[-1]})") from None
    if not np.all(np.isfinite(P.to_numpy())):
        raise DataError("the series have missing values in the constraints' periods")
    w = _weights(weights, names)
    y, cov, info = _solve(c, P, held, method, w, covariance, "they ask for values no series can take together", bounds, smoothness)
    out = P.copy()
    for name in names:
        out[name] = y[c.positions(name)]
    out.columns.name = None
    out.index = c.index
    groups = list(dict.fromkeys(c.groups))
    spec: dict[str, Any] = {"series": names, "constraints": groups, "method": method}
    soft = {grp: sorted({float(s) for s, gg in zip(c.sd, c.groups, strict=True) if gg == grp and s > 0}) for grp in groups}
    soft = {k: v for k, v in soft.items() if v}
    if soft:
        spec["soft"] = soft
    if held:
        spec["fixed"] = held
    if weights:
        spec["weights"] = dict(w)
    if covariance is not None:
        spec["covariance"] = f"given ({c.size} by {c.size})"
    spec.update(info.spec)
    used = "covariance" if covariance is not None else method
    prov = _provenance(original, None, names, c.index, spec, 0, (), "active sample of the dataset" if rules else "all observations",
                       rules.get("data"), used, None)
    return Reconciliation(out, P.copy(), None, tuple(names), tuple(held), used, "", {}, {}, dict(w), prov, (), c, cov,
                          info.lower, info.upper, info.active, info.multipliers, info.smoothness, info.unbounded)


def _constrained_minimum(A: np.ndarray, G: np.ndarray, g: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, float]:
    """The ``y`` minimising ``(y - p)' A (y - p)`` subject to ``G y = g``, and the largest gap left (kept for callers
    of the earlier private name; the solver is ``_conditional.minimum``)."""
    from ._conditional import minimum

    return minimum(A, p, G, g)


BALANCING_CRITERIA = ("least-squares", "weighted")


def solve_balancing(criterion: str | np.ndarray | None, constraints: Mapping[str, Any] | Sequence[tuple[Any, Any]] | Constraints,
                    initial: Any, *, weights: Any = None, fixed: Any = None, tolerance: float = 1e-8, covariance: Any = None,
                    bounds: tuple[Any, Any] | None = None) -> Any:
    """Balance ``initial`` (a table: a 2-D array or DataFrame, or a vector) to linear ``constraints``, moving it as
    little as ``criterion`` measures: the quadratic balancing ``reconcile`` solves, for any linear constraints, such
    as a supply and use table's row and column totals (extension API 1.14).

    The balanced values ``y`` (the table flattened by rows) minimise ``(y - p)' A (y - p)`` subject to ``G y = g``,
    exactly: a particular solution of the constraints, then the criterion's minimum over their null space.

    - ``criterion``: ``"least-squares"`` (Stone, Champernowne and Meade: each cell's adjustment has a variance
      proportional to its size times its weight, ``A = diag(1 / (w |p|))``; empty cells stay empty), ``"weighted"``
      (a constant variance, its weight: ``A = diag(1 / w)``; with equal weights the minimum-norm adjustment), or the
      matrix ``A`` itself (n by n, symmetric, positive definite on the constraints' null space: a Denton criterion,
      or covariances between cells). None with ``covariance``.
    - ``constraints``: ``{"rows": totals, "columns": totals, "linear": [(G, g), ...]}`` (any of them): ``rows`` the
      sum of each row of a 2-D table, ``columns`` of each column (NaN: that total not imposed), ``linear`` further
      constraints on the table flattened by rows; or a sequence of ``(G, g)`` pairs alone; or a ``Constraints`` on the
      flattened table, whose soft rows are met to about their standard deviations.
    - ``weights``: each cell's reliability (positive; larger moves more), of ``initial``'s shape; 1 each by default.
      Not used with a criterion's matrix.
    - ``fixed``: cells held as they are (true or false, of ``initial``'s shape).
    - ``covariance``: the cells' error covariance (n by n, positive semi-definite, possibly singular), in place of a
      criterion: the result is the conditional mean given the constraints. A cell with no variance does not move.
    - ``bounds``: ``(lower, upper)``, each None, a number or an array of ``initial``'s shape (NaN: no bound for that
      cell): the balanced cells stay within them, such as ``(0, None)`` for a table that cannot go negative. The
      problem is then a quadratic programme, solved exactly; bounds the constraints cannot meet raise
      ``SpecificationError`` with the least relaxation that would let them.

    Returns the balanced table, of ``initial``'s shape (a DataFrame with its labels for a DataFrame). Constraints that
    contradict each other (row totals that do not add up to the column totals', or totals the fixed cells cannot
    meet) raise ``SpecificationError`` saying by how much, rather than being spread.

        balanced = solve_balancing("least-squares", {"rows": supply, "columns": uses}, table, weights=reliability)
    """
    from ._conditional import bounded, condition, minimum
    from .constraints import Constraints

    frame = initial if isinstance(initial, pd.DataFrame) else None
    table = np.asarray(initial, dtype=float)
    if table.ndim not in (1, 2):
        raise SpecificationError(f"initial is a vector or a table (one or two dimensions), not {table.ndim}")
    if not np.all(np.isfinite(table)):
        raise DataError("initial has missing or infinite values: balancing needs a value (0 for an empty cell) in each")
    shape, p = table.shape, table.ravel()
    n = p.size
    if isinstance(constraints, Constraints):
        if constraints.size != n:
            raise SpecificationError(f"the constraints are on {constraints.size} values; the table has {n} cells")
        G, g, H, d, R = constraints.A, constraints.b, constraints.H, constraints.d, constraints.R
    else:
        G_rows, g_parts = _balancing_constraints(constraints, shape)
        G = np.vstack(G_rows) if G_rows else np.zeros((0, n))
        g = np.concatenate(g_parts) if g_parts else np.zeros(0)
        H, d, R = np.zeros((0, n)), np.zeros(0), np.zeros((0, 0))
    held = np.zeros(n, dtype=bool) if fixed is None else _cells(fixed, shape, "fixed").astype(bool)
    scale = max(1.0, float(np.max(np.abs(g))) if len(g) else 1.0)

    def label(i: int) -> str:
        at = np.unravel_index(i, shape)
        if frame is not None:
            return f"cell ({frame.index[at[0]]}, {frame.columns[at[1]]})"
        return f"cell {tuple(int(a) for a in at) if len(shape) > 1 else int(at[0])}"

    lower = upper = None
    if bounds is not None:
        if not isinstance(bounds, tuple | list) or len(bounds) != 2:
            raise SpecificationError("bounds is (lower, upper), each None, a number or an array of the table's shape")
        lower, upper = (np.full(n, np.nan) if v is None else np.full(n, float(v)) if np.ndim(v) == 0
                        else _cells(v, shape, "bounds").astype(float) for v in bounds)
        if np.any(np.isfinite(lower) & np.isfinite(upper) & (lower > upper)):
            raise SpecificationError("a lower bound is above its upper bound")
        outside = held & ((p < np.nan_to_num(lower, nan=-np.inf)) | (p > np.nan_to_num(upper, nan=np.inf)))
        if outside.any():
            raise SpecificationError(f"a fixed cell is outside its bounds ({label(int(np.flatnonzero(outside)[0]))}), and a fixed "
                                     "cell does not move")
    if covariance is not None:
        if criterion is not None:
            raise SpecificationError("give a criterion or a covariance, not both (pass None as the criterion)")
        if weights is not None:
            raise SpecificationError("weights are for the named criteria; a covariance already holds them")
        S = np.asarray(covariance, dtype=float)
        if S.shape != (n, n):
            raise SpecificationError(f"the covariance is {n} by {n} (a row and a column per cell), not {S.shape}")
        if not np.allclose(S, S.T, rtol=1e-10, atol=1e-12 * max(1.0, float(np.abs(S).max()))):
            raise SpecificationError("the covariance must be symmetric")
        if held.any():
            G, g = np.vstack([G, np.eye(n)[held]]), np.concatenate([g, p[held]])
        result = condition(p, S, G, g, H, d, R)
        if result.miss > tolerance * scale:
            raise SpecificationError(f"the constraints cannot be met (by up to {result.miss:.4g}): they contradict each other, "
                                     "or need a cell the covariance gives no variance to move")
        y = result.mean
        y[held] = p[held]
        if lower is not None:
            C = (result.cov + result.cov.T) / 2
            evals, U = np.linalg.eigh(C)
            keep = evals > 1e-10 * max(float(evals[-1]), 1e-300)
            U0 = U[:, ~keep].T
            sol = bounded((U[:, keep] / evals[keep]) @ U[:, keep].T, y, U0, U0 @ y, lower=lower, upper=upper)
            if not sol.feasible:
                raise _infeasible_bounds(None, U0, U0 @ y, lower, upper, label)
            y = sol.y
        out = y.reshape(shape)
        return pd.DataFrame(out, index=frame.index, columns=frame.columns) if frame is not None else out
    if criterion is None:
        raise SpecificationError("give a criterion (least-squares, weighted, or its matrix), or a covariance")
    if isinstance(criterion, str):
        if criterion not in BALANCING_CRITERIA:
            raise SpecificationError(f"criterion is {' or '.join(map(repr, BALANCING_CRITERIA))}, or the criterion's matrix; not {criterion!r}")
        w = np.ones(n) if weights is None else _cells(weights, shape, "weights").astype(float)
        if not np.all(np.isfinite(w)) or np.any(w <= 0):
            raise SpecificationError("weights are positive (larger moves more); to hold a cell as it is, mark it in fixed")
        if criterion == "least-squares":
            held = held | (p == 0)  # an empty cell has no variance: it stays empty
            A = np.diag(1.0 / (w * np.where(p == 0, 1.0, np.abs(p))))
        else:
            A = np.diag(1.0 / w)
    else:
        if weights is not None:
            raise SpecificationError("weights are for the named criteria; a criterion's matrix already holds them")
        A = np.asarray(criterion, dtype=float)
        if A.shape != (n, n):
            raise SpecificationError(f"the criterion's matrix is {n} by {n} (a row and a column per cell), not {A.shape}")
        if not np.allclose(A, A.T, rtol=1e-10, atol=1e-12 * max(1.0, float(np.abs(A).max()))):
            raise SpecificationError("the criterion's matrix must be symmetric")
    free = ~held
    if not free.any():
        raise SpecificationError("every cell is fixed: nothing can move to meet the constraints")
    soft = len(d) > 0
    args = (A[np.ix_(free, free)], p[free], G[:, free], g - G[:, held] @ p[held], H[:, free] if soft else None,
            d - H[:, held] @ p[held] if soft else None, R if soft else None)
    if lower is None:
        solved, miss = minimum(*args)
    else:
        sol = bounded(*args, lower=lower[free], upper=upper[free])
        solved, miss = sol.y, sol.miss
        if miss <= tolerance * scale and not sol.feasible:
            raise _infeasible_bounds(None, G, g, np.where(held, p, lower), np.where(held, p, upper), label)
    if miss > tolerance * scale:
        raise SpecificationError(f"the constraints contradict each other (by up to {miss:.4g}): the row and column totals do not "
                                 "add up to the same, or the fixed (or empty) cells cannot meet them")
    y = p.copy()
    y[free] = solved
    out = y.reshape(shape)
    return pd.DataFrame(out, index=frame.index, columns=frame.columns) if frame is not None else out


def _cells(value: Any, shape: tuple[int, ...], what: str) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != shape:
        raise SpecificationError(f"{what} has the table's shape {shape}, not {array.shape}")
    return array.ravel()


def _balancing_constraints(constraints: Any, shape: tuple[int, ...]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The constraints as rows of G (on the table flattened by rows) and their values g."""
    n = int(np.prod(shape))
    if isinstance(constraints, Mapping):
        unknown = set(constraints) - {"rows", "columns", "linear"}
        if unknown:
            raise SpecificationError(f"constraints are 'rows', 'columns' and 'linear', not {sorted(unknown)}")
        pairs = list(constraints.get("linear") or ())
        totals = {k: constraints[k] for k in ("rows", "columns") if constraints.get(k) is not None}
    else:
        pairs, totals = list(constraints), {}
    if totals and len(shape) != 2:
        raise SpecificationError("row and column totals are for a table (two dimensions); give a vector's constraints as 'linear'")
    G_rows: list[np.ndarray] = []
    g_parts: list[np.ndarray] = []
    for key, values in totals.items():
        size = shape[0] if key == "rows" else shape[1]
        v = np.asarray(values, dtype=float).ravel()
        if v.size != size:
            raise SpecificationError(f"the {key[:-1]} totals are {size}, one per {key[:-1]}, not {v.size}")
        for i in np.flatnonzero(np.isfinite(v)):
            row = np.zeros(shape)
            if key == "rows":
                row[i, :] = 1.0
            else:
                row[:, i] = 1.0
            G_rows.append(row.ravel()[None, :])
            g_parts.append(v[i : i + 1])
    for pair in pairs:
        try:
            matrix, values = pair
        except (TypeError, ValueError):
            raise SpecificationError("each linear constraint is a pair (G, g), with G y = g") from None
        M = np.atleast_2d(np.asarray(matrix, dtype=float))
        v = np.atleast_1d(np.asarray(values, dtype=float)).ravel()
        if M.shape != (v.size, n):
            raise SpecificationError(f"a linear constraint's G is {v.size} by {n} (a row per value, a column per cell), not {M.shape}")
        G_rows.append(M)
        g_parts.append(v)
    return G_rows, g_parts


def _skipped(data: Dataset, frame: pd.DataFrame, index: pd.PeriodIndex, rows: list[int], low: Dataset | None,
             names: list[str], low_used: Mapping[str, pd.Series]) -> tuple[str, ...]:
    """What was left out: the periods with some data outside the reconciled sample, the series missing in each (runs
    of periods missing the same series together), and the low-frequency benchmarks of those periods not applied."""
    def label(n: str) -> str:
        v = data.variables.get(n)
        return v.label if v is not None and v.label else n

    notes: list[str] = []
    runs: list[tuple[list[pd.Period], tuple[str, ...]]] = []
    for i in rows:
        missing = tuple(label(n) for n in frame.columns if not np.isfinite(frame.iloc[i][n]))
        if runs and runs[-1][1] == missing and runs[-1][0][-1] + 1 == index[i]:
            runs[-1][0].append(index[i])
        else:
            runs.append(([index[i]], missing))
    for periods, missing in runs:
        when = str(periods[0]) if len(periods) == 1 else f"{periods[0]} to {periods[-1]}"
        what = " and ".join([", ".join(missing[:-1]), missing[-1]] if len(missing) > 1 else list(missing))
        notes.append(f"{when} skipped because {what} {'is' if len(missing) == 1 else 'are'} missing.")
    if low is not None and rows:
        dropped: dict[pd.Period, None] = {}
        for n in names:
            if n not in low.names:
                continue
            values = low[n].astype(float).dropna()
            used = set(low_used[n].index) if n in low_used else set()
            for p in values.index:
                if p not in used and any(p.start_time <= index[i].start_time and index[i].end_time <= p.end_time for i in rows):
                    dropped[p] = None
        if dropped:
            periods = sorted(dropped)
            freq = str(pd.PeriodIndex(periods).freqstr)[:1]
            kind = {"Y": "annual", "A": "annual", "Q": "quarterly", "M": "monthly"}.get(freq, "low-frequency")
            listed = [str(p) for p in periods]
            said = listed[0] if len(listed) == 1 else f"{', '.join(listed[:-1])} and {listed[-1]}"
            notes.append(f"The {said} {kind} benchmarks were not applied.")
    return tuple(notes)


def _number(x: float) -> str:
    return np.format_float_positional(round(float(x), 6), trim="-")


def _check_locked(data: Dataset, name: str, x: np.ndarray, benchmark: pd.Series, C: np.ndarray, hi: pd.PeriodIndex,
                  conversion: str) -> None:
    """A fixed component's values must already meet each of its low-frequency benchmarks the sample covers."""
    aggregated = C @ x
    target = benchmark.to_numpy(dtype=float)
    gaps = np.abs(target - aggregated)
    bad = np.flatnonzero(gaps > 1e-8 * np.maximum(1.0, np.abs(target)))
    if not len(bad):
        return
    i = bad[0]
    variable = data.variables.get(name)
    label = (variable.label if variable is not None and variable.label else name)
    label = label[:1].upper() + label[1:]
    unit = {"Q": "quarters", "M": "months", "W": "weeks", "D": "days"}.get(str(hi.freqstr)[:1], "periods")
    lo = pd.PeriodIndex(benchmark.index)
    kind = {"Y": "annual", "A": "annual", "Q": "quarterly", "M": "monthly"}.get(str(lo.freqstr)[:1], "low-frequency")
    value = _number(aggregated[i])
    how = {"sum": f"Its {unit} sum to {value}", "average": f"Its {unit} average {value}",
           "first": f"Its first value in the period is {value}", "last": f"Its last value in the period is {value}"}
    said = how.get(conversion, f"Its {unit} aggregate to {value}")
    more = f" ({len(bad) - 1} more {kind} benchmark{'s' if len(bad) > 2 else ''} also differ.)" if len(bad) > 1 else ""
    raise SpecificationError(f"{label} in {lo[i]} is locked. {said}, but the {kind} benchmark is {_number(target[i])}. "
                             f"Correct the benchmark or the {unit}, or let {name} be adjusted.{more}")


@dataclass(frozen=True, eq=False)
class Reconciliation:
    """Reconciled series: ``series`` (the components, fixed ones included), ``preliminary`` (as given),
    ``adjustments`` (series minus preliminary), ``total`` (None when reconciled to ``constraints``), ``check`` (the
    largest gap from any hard constraint), ``gaps()`` (by constraint row), ``diagnostics()`` (the size of each
    series' adjustment and the gaps before and after), ``covariance()`` (with a covariance given: the reconciled
    series' conditional covariance), ``skipped`` (periods with data left out of the sample, and the low-frequency
    benchmarks not applied because of them). With bounds, ``binding()`` lists the values held at one; with
    smoothness, ``smoothness`` has each series' lambda."""

    series: pd.DataFrame
    preliminary: pd.DataFrame
    total: pd.Series
    components: tuple[str, ...]
    fixed: tuple[str, ...]
    method: str
    conversion: str
    low_totals: dict[str, pd.Series] = field(default_factory=dict)  # each component's low-frequency values used
    C: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    weights: dict[str, float] = field(default_factory=dict)
    provenance: Any = None
    skipped: tuple[str, ...] = ()  # periods with data left out of the sample, and the benchmarks not applied
    constraints: Any = None  # the Constraints met (built from the components and total when given that way)
    cov: np.ndarray | None = field(default=None, repr=False)  # with a covariance: the stacked series' conditional covariance
    lower: np.ndarray | None = field(default=None, repr=False)  # with bounds: the stacked lower bounds (NaN: none)
    upper: np.ndarray | None = field(default=None, repr=False)
    active: np.ndarray | None = field(default=None, repr=False)  # -1 at the lower bound, +1 at the upper, 0 free
    multipliers: np.ndarray | None = field(default=None, repr=False)  # the bounds' Lagrange multipliers
    smoothness: dict[str, float] = field(default_factory=dict)  # Ando's lambda by series
    unbounded: np.ndarray | None = field(default=None, repr=False)  # covariance and bounds: the mean before the bounds

    @property
    def adjustments(self) -> pd.DataFrame:
        return self.series - self.preliminary

    @property
    def frame(self) -> pd.DataFrame:
        """The reconciled components and the total, by period."""
        return self.series.copy() if self.total is None else pd.concat([self.series, self.total], axis=1)

    def total_gaps(self, reconciled: bool = True) -> pd.Series:
        """The total minus the components' sum, by period (zero once reconciled)."""
        if self.total is None:
            raise NotFoundError("this reconciliation met constraints, not a total: see gaps()")
        source = self.series if reconciled else self.preliminary
        return (self.total - source.sum(axis=1)).rename("gap")

    def low_gaps(self, name: str, reconciled: bool = True) -> pd.Series:
        """A component's low-frequency values minus its high-frequency values aggregated."""
        if name not in self.low_totals:
            raise NotFoundError(f"{name!r} has no low-frequency values")
        source = self.series if reconciled else self.preliminary
        return self.low_totals[name] - self.C[name] @ source[name].to_numpy()

    def gaps(self, reconciled: bool = True) -> pd.Series:
        """Each constraint row's gap (its value minus the series' combination), soft rows included."""
        return self.constraints.gaps(self.series if reconciled else self.preliminary)

    def covariance(self) -> pd.DataFrame:
        """The reconciled series' conditional covariance given the constraints (a covariance was given), by series
        and period; zero for fixed series and in the directions the hard constraints pin down."""
        if self.cov is None:
            raise NotFoundError("a covariance was not given (covariance=), so the reconciled series have none")
        index = pd.MultiIndex.from_product([list(self.constraints.names), [str(p) for p in self.constraints.index]],
                                           names=["series", "period"])
        return pd.DataFrame(self.cov, index=index, columns=index)

    def draws(self, draws: int = 1000, seed: int | None = 0) -> Any:
        """``draws`` simulated paths of the reconciled series from their conditional distribution (a covariance was
        given), as a ``Paths``: each meets every hard constraint exactly, and fixed series do not move."""
        from ._capture import replace_seed
        from ._conditional import _factor, onto
        from ._random import generator
        from .paths import Paths

        if self.cov is None:
            raise NotFoundError("draws need the series' covariance: reconcile with covariance= (a method's criterion is not a "
                                "probability model)")
        if int(draws) < 1:
            raise SpecificationError(f"draws is a positive number, not {draws!r}")
        c = self.constraints
        y = c.vector(self.series)
        rng = generator(seed)
        L = _factor(self.cov)
        if self.lower is None:
            values = y + onto(rng.standard_normal((int(draws), len(y))) @ L.T, c.A)
            return Paths(values, c.names, c.index, y, seed, (), "Reconciliation (covariance)", c.A, c.b,
                         ("The covariance's parameters are taken as known",), replace_seed(self.provenance, seed))
        # bounded: the conditional distribution truncated to the bounds
        from ._conditional import truncated

        center = self.unbounded if self.unbounded is not None else y
        values, how = truncated(center, self.cov, y, self.lower, self.upper, int(draws), rng)
        values = center + onto(values - center, c.A)
        return Paths(values, c.names, c.index, y, seed, (), "Reconciliation (covariance, bounded)", c.A, c.b,
                     ("The covariance's parameters are taken as known",
                      f"Drawn from the conditional distribution truncated to the bounds, {how}; the point is the truncated "
                      "distribution's mode, not its mean"), replace_seed(self.provenance, seed))

    def binding(self) -> pd.DataFrame:
        """The values held at a bound: series, period, the bound (lower or upper), its value, the preliminary value,
        and the multiplier (how fast the criterion would fall per unit the bound were relaxed)."""
        if self.lower is None:
            raise NotFoundError("no bounds were given (bounds=)")
        c = self.constraints
        m = len(c.index)
        p = c.vector(self.preliminary)
        rows = []
        for i in np.flatnonzero(self.active != 0):
            side = "lower" if self.active[i] < 0 else "upper"
            rows.append({"series": c.names[i // m], "period": c.index[i % m], "bound": side,
                         "value": float(self.lower[i] if side == "lower" else self.upper[i]), "preliminary": float(p[i]),
                         "multiplier": float(self.multipliers[i])})
        return pd.DataFrame(rows, columns=["series", "period", "bound", "value", "preliminary", "multiplier"])

    def links(self) -> dict[str, list[str]]:
        """For each reconciled series, the other series it shares a constraint with (an identity or a total): the
        series whose data moved it, and so an indirect dependence of each on the others' indicators."""
        out: dict[str, set[str]] = {n: set() for n in self.series.columns}
        c = self.constraints
        if c is not None and len(c.names):
            used = np.column_stack([np.any(c.G[:, c.positions(n)] != 0, axis=1) for n in c.names])
            for row in used:
                names = [n for n, u in zip(c.names, row, strict=True) if u]
                for n in names:
                    out.setdefault(n, set()).update(m for m in names if m != n)
        if self.total is not None:
            total = str(self.total.name)
            out[total] = set(self.components)
            for n in self.components:
                out.setdefault(n, set()).update({total, *(m for m in self.components if m != n)})
        return {n: sorted(v) for n, v in out.items()}

    def to_dataset(self, high: Dataset, *, flags: bool = True) -> Dataset:
        """``high`` with the reconciled series (and the total) written over their periods, flagged ``estimated``
        where they moved. Each series' ``extra["reconciliation"]`` records the constraints it met and the series it
        is tied to through them (``links``), which ``indicator_overlap`` reads as an indirect dependence; a
        disaggregation record already on the series is kept."""
        from dataclasses import replace

        from .data import Dataset
        from .metadata import Status

        frame = self.frame
        span = (frame.index[0], frame.index[-1])
        out = high.with_series(within=span, **{str(c): frame[c] for c in frame.columns})
        variables = dict(out.variables)
        links = self.links()
        groups = sorted(set(self.constraints.groups)) if self.constraints is not None else []
        for c in frame.columns:
            name = str(c)
            v = variables[name]
            old = high.variables.get(name) if name in high.names else None
            extra = {**dict(old.extra or {}), **dict(v.extra or {})} if old is not None else dict(v.extra or {})
            extra["reconciliation"] = {"method": self.method, "constraints": groups, "linked": links.get(name, []),
                                       "fixed": name in self.fixed}
            variables[name] = replace(v, extra=extra, derived_from=(old.derived_from if old is not None else None) or v.derived_from)
        frame_flags = out.flags
        if flags:
            frame_flags = out.flags.copy() if out.flags is not None else pd.DataFrame(index=out.frame.index)
            moved = self.adjustments.abs() > 1e-9 * np.maximum(1.0, self.preliminary.abs())  # rounding is not a move
            for c in self.series.columns:
                if str(c) not in frame_flags.columns:
                    frame_flags[str(c)] = pd.Series(None, index=out.frame.index, dtype=object)
                rows = moved.index[moved[c].to_numpy()]
                frame_flags.loc[frame_flags.index.intersection(rows), str(c)] = Status.ESTIMATED.value
        return Dataset(out.frame, out.axes, variables, frame_flags, out.meta)

    @property
    def check(self) -> float:
        """The largest gap from the constraints the reconciled series must meet, or from their bounds (zero up to
        rounding)."""
        if self.total is None:
            hard = self.constraints.hard
            gaps = [float(np.max(np.abs(self.gaps().to_numpy()[hard]))) if hard.any() else 0.0]
        else:
            gaps = [float(np.max(np.abs(self.total_gaps())))]
            gaps += [float(np.max(np.abs(self.low_gaps(c)))) for c in self.low_totals]  # locked components' too
        if self.lower is not None:  # and how far any value is outside its bounds (zero)
            y = self.constraints.vector(self.series)
            gaps.append(float(np.max(np.maximum(np.nan_to_num(self.lower - y, nan=0.0), np.nan_to_num(y - self.upper, nan=0.0)), initial=0.0)))
        return max(gaps)

    def diagnostics(self) -> Table:
        """By component: held fixed or not, low-frequency values met, the largest and the mean absolute adjustment (and
        in percent), and the largest gap from its low-frequency values before and after; the total's gap last."""
        rows, index = [], []
        adj = self.adjustments
        for c in self.components:
            a = adj[c].to_numpy()
            base = self.preliminary[c].to_numpy()
            pct = 100 * np.abs(a) / np.where(base != 0, np.abs(base), np.nan)
            has_low = c in self.low_totals
            rows.append(["yes" if c in self.fixed else "no", len(self.low_totals[c]) if has_low else 0,
                         float(np.max(np.abs(a))), float(np.mean(np.abs(a))), float(np.nanmean(pct)) if np.isfinite(pct).any() else np.nan,
                         float(np.max(np.abs(self.low_gaps(c, False)))) if has_low else np.nan,
                         float(np.max(np.abs(self.low_gaps(c)))) if has_low else np.nan])
            index.append(c)
        if self.total is not None:
            before, after = self.total_gaps(False).abs().max(), self.total_gaps().abs().max()
            rows.append(["", "", np.nan, np.nan, np.nan, float(before), float(after)])
            index.append(f"{self.total.name} (sum of components)")
        else:
            c = self.constraints
            before, after = self.gaps(False).to_numpy(), self.gaps().to_numpy()
            for group in dict.fromkeys(c.groups):
                at = [i for i, grp in enumerate(c.groups) if grp == group]
                sd = {float(c.sd[i]) for i in at}
                rows.append(["", f"{len(at)} rows" + ("" if sd == {0.0} else " (soft)"), np.nan, np.nan, np.nan,
                             float(np.max(np.abs(before[at]))), float(np.max(np.abs(after[at])))])
                index.append(group)
        return Table(["fixed", "low-frequency values", "largest adjustment", "mean absolute adjustment", "mean absolute adjustment (%)",
                      "largest gap before", "largest gap after"], rows, index=index, title="Reconciliation: adjustments and gaps")

    def summary(self) -> Table:
        t = self.diagnostics()
        labels = {"denton": "proportional Denton (Di Fonzo-Marini)", "denton-additive": "additive Denton (Di Fonzo-Marini)",
                  "least-squares": "least-squares balancing", "weighted": "weighted least squares (constant variance per component)",
                  "relative": "relative least squares (IMF QNA Manual, equation 22)",
                  "covariance": "conditional mean given the covariance (generalised least squares)"}
        what = "components" if self.total is not None else "series"
        notes = [(f"Method: {labels[self.method]}; {len(self.components)} {what} ({len(self.fixed)} fixed), "
                  f"{len(self.series)} periods ({self.series.index[0]} to {self.series.index[-1]})"),
                 (f"The components add up to {self.total.name} and meet their low-frequency values to within {self.check:.2e}"
                  if self.total is not None else f"The series meet the hard constraints to within {self.check:.2e}")]
        if self.total is None and not self.constraints.hard.all():
            notes.append("Soft constraints are met to about their standard deviations: see gaps()")
        if self.lower is not None:
            n_at = int(np.count_nonzero(self.active))
            notes.append(f"Bounds: {n_at} value{'s' if n_at != 1 else ''} held at a bound (binding())" if n_at
                         else "Bounds: none binds; the result is the unbounded one")
        if self.smoothness:
            notes.append("Smoothed (Ando, 2024): lambda " + ", ".join(f"{k} {v:g}" for k, v in self.smoothness.items()))
        if self.skipped:
            notes.append(" ".join(self.skipped))
        title = (f"Reconciliation of {', '.join(self.components)} with {self.total.name}" if self.total is not None
                 else f"Reconciliation of {', '.join(self.components)} to {len(set(self.constraints.groups))} constraints")
        return Table(t.columns, t.rows, index=t.index, title=title, notes=notes)

    def plot(self) -> Any:
        """Each component's adjustment, in percent of its preliminary value."""
        from .figures import Figure, Line, Panel

        pct = 100 * self.adjustments / self.preliminary.where(self.preliminary != 0)
        layers = tuple(Line(pct[c], c) for c in self.components if c not in self.fixed)
        return Figure((Panel(layers, title="Adjustments (% of the preliminary values)"),))

    def __repr__(self) -> str:
        target = self.total.name if self.total is not None else "constraints"
        return f"<Reconciliation {', '.join(self.components)} with {target}, {self.method}: {len(self.series)} periods>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()
