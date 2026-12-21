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

if TYPE_CHECKING:
    from .constraints import Constraints
    from .data import Dataset

__all__ = ["BALANCING_CRITERIA", "Reconciliation", "reconcile", "solve_balancing"]

ReconcileMethod = Literal["denton", "denton-additive", "least-squares", "relative", "weighted"]
RECONCILE_METHODS = ("denton", "denton-additive", "least-squares", "relative", "weighted")


def _names(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        return [v for v in value.replace(",", " ").split() if v]
    return [str(v) for v in value]


@api("pymetrix:reconcile", positional=("components", "total"))
def reconcile(data: Dataset, components: str | Sequence[str] | None = None, total: str | None = None, low: Dataset | None = None, *,
              constraints: Constraints | None = None, covariance: Any = None, fixed: str | Sequence[str] = (),
              method: ReconcileMethod = "denton", conversion: str = "sum", weights: Mapping[str, float] | None = None) -> Reconciliation:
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
        return _reconcile_constraints(data, constraints, fixed, method, weights, covariance)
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
    y, cov = _solve(rows, P, held, method, w, covariance,
                    "the components' low-frequency totals do not add up to the total's, or a fixed component's do not fit")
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
    fingerprint_extra = None
    if low is not None and low_used:
        from ._capture import data_fingerprint

        fingerprint_extra = data_fingerprint(low, sorted(low_used))
    prov = _provenance(original, low, [*names, total], hi, spec, len(skipped_rows), skipped, sample_source, sample_definition,
                       "covariance" if covariance is not None else method, fingerprint_extra)
    return Reconciliation(out, P.copy(), pd.Series(z, index=hi, name=total), tuple(names), tuple(held),
                          "covariance" if covariance is not None else method, conversion,
                          low_used, C_of, dict(w), prov, skipped, rows, cov)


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


def _solve(c: Constraints, P: pd.DataFrame, held: Sequence[str], method: str, w: Mapping[str, float], covariance: Any,
           why: str) -> tuple[np.ndarray, np.ndarray | None]:
    """The reconciled stacked vector (fixed series included) and, with a covariance, its conditional covariance."""
    from ._conditional import condition, minimum

    p = c.vector(P)
    N = c.size
    fixed_at = np.zeros(N, dtype=bool)
    for name in held:
        fixed_at[c.positions(name)] = True
    A, b, H, d, R = c.A, c.b, c.H, c.d, c.R
    scale = max(1.0, float(np.max(np.abs(b)))) if len(b) else 1.0
    if covariance is not None:
        S = _covariance(covariance, c, held)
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
        return y, result.cov
    free = ~fixed_at
    big = float(np.abs(P.to_numpy()).max()) if P.size else 1.0
    blocks = []
    for name in c.names:
        if name not in held:
            at = c.positions(name)
            blocks.append(_criterion(method, p[at], w.get(name, 1.0), max(big, 1.0), name))
    from scipy import sparse

    from ._conditional import SPARSE_FROM

    if int(free.sum()) >= SPARSE_FROM:  # each block is banded (Denton) or diagonal: kept sparse, zeros dropped
        Q = sparse.block_diag([sparse.csr_matrix(block) for block in blocks], format="csr")
    else:
        Q = linalg.block_diag(*blocks)
    solved, miss = minimum(Q, p[free], A[:, free], b - A[:, fixed_at] @ p[fixed_at],
                           H[:, free] if len(d) else None, d - H[:, fixed_at] @ p[fixed_at] if len(d) else None, R if len(d) else None)
    if miss > 1e-8 * scale:
        raise SpecificationError(f"the constraints contradict each other (by up to {miss:.4g}): {why}; correct the data or fix fewer series")
    y = p.copy()
    y[free] = solved
    return y, None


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
                           covariance: Any) -> Reconciliation:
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
    y, cov = _solve(c, P, held, method, w, covariance, "they ask for values no series can take together")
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
    used = "covariance" if covariance is not None else method
    prov = _provenance(original, None, names, c.index, spec, 0, (), "active sample of the dataset" if rules else "all observations",
                       rules.get("data"), used, None)
    return Reconciliation(out, P.copy(), None, tuple(names), tuple(held), used, "", {}, {}, dict(w), prov, (), c, cov)


def _constrained_minimum(A: np.ndarray, G: np.ndarray, g: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, float]:
    """The ``y`` minimising ``(y - p)' A (y - p)`` subject to ``G y = g``, and the largest gap left (kept for callers
    of the earlier private name; the solver is ``_conditional.minimum``)."""
    from ._conditional import minimum

    return minimum(A, p, G, g)


BALANCING_CRITERIA = ("least-squares", "weighted")


def solve_balancing(criterion: str | np.ndarray | None, constraints: Mapping[str, Any] | Sequence[tuple[Any, Any]] | Constraints,
                    initial: Any, *, weights: Any = None, fixed: Any = None, tolerance: float = 1e-8, covariance: Any = None) -> Any:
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

    Returns the balanced table, of ``initial``'s shape (a DataFrame with its labels for a DataFrame). Constraints that
    contradict each other (row totals that do not add up to the column totals', or totals the fixed cells cannot
    meet) raise ``SpecificationError`` saying by how much, rather than being spread.

        balanced = solve_balancing("least-squares", {"rows": supply, "columns": uses}, table, weights=reliability)
    """
    from ._conditional import condition, minimum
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
    solved, miss = minimum(A[np.ix_(free, free)], p[free], G[:, free], g - G[:, held] @ p[held],
                           H[:, free] if soft else None, d - H[:, held] @ p[held] if soft else None, R if soft else None)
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
    benchmarks not applied because of them)."""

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
        values = y + onto(generator(seed).standard_normal((int(draws), len(y))) @ _factor(self.cov).T, c.A)
        return Paths(values, c.names, c.index, y, seed, (), "Reconciliation (covariance)", c.A, c.b,
                     ("The covariance's parameters are taken as known",), replace_seed(self.provenance, seed))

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
        """The largest gap from the constraints the reconciled series must meet (zero up to rounding)."""
        if self.total is None:
            hard = self.constraints.hard
            return float(np.max(np.abs(self.gaps().to_numpy()[hard]))) if hard.any() else 0.0
        gaps = [float(np.max(np.abs(self.total_gaps())))]
        gaps += [float(np.max(np.abs(self.low_gaps(c)))) for c in self.low_totals]  # locked components' too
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
