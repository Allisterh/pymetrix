"""Building estimation samples: shared by least squares, IV and maximum likelihood.

A design evaluates an equation's terms (and any instruments) over the whole
dataset, so that lags at the start of the span use earlier data, then applies
the sample selection, drops or rejects missing rows, and absorbs fixed effects.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..errors import SpecificationError
from .._serial import to_jsonable
from .._version import __version__
from ..expr import Expr, evaluate
from ..metadata import Provenance
from . import criteria
from .covariance import Cluster

if TYPE_CHECKING:
    from ..data import Dataset
    from .equation import Equation


@dataclass(frozen=True, eq=False)
class LinearDesign:
    """A linear-form equation's sample: y, regressors X, optional instruments Z."""

    y: np.ndarray
    X: np.ndarray
    names: list[str]
    index: pd.Index
    w: np.ndarray | None
    Z: np.ndarray | None
    z_names: list[str]
    dropped: int
    absorbed: int  # degrees of freedom used by fixed effects
    y_observed: np.ndarray  # before fixed-effect demeaning
    fe_codes: tuple[np.ndarray, ...] = ()  # the fe() terms' level codes over the sample (for leverages)


@dataclass(frozen=True, eq=False)
class ExplicitDesign:
    """An explicit-form equation's sample: arrays for each variable-at-lag, optional instruments."""

    arrays: dict[tuple[str, int], np.ndarray]
    index: pd.Index
    w: np.ndarray | None
    Z: np.ndarray | None
    z_names: list[str]
    dropped: int

    def resolve(self, name: str, lag: int) -> np.ndarray:
        return self.arrays[(name, lag)]

    @property
    def n(self) -> int:
        return len(self.index)


def sample(frame: pd.DataFrame, mask: np.ndarray, missing: str) -> tuple[pd.DataFrame, int]:
    if missing not in ("drop", "raise"):
        raise SpecificationError("missing must be 'drop' or 'raise'")
    frame = frame[mask]
    bad = ~np.isfinite(frame.to_numpy(dtype=float)).all(axis=1)
    if bad.any() and missing == "raise":
        raise SpecificationError(f"{int(bad.sum())} observations in the sample have missing values; use missing='drop'")
    used = frame[~bad]
    if used.empty:
        raise SpecificationError("no observations left in the sample")
    return used, int(bad.sum())


def finite_weights(weights: pd.Series, mask: np.ndarray, name: str) -> None:
    """Refuse an infinite weight (+inf or -inf) among the selected rows. Without this check the generic missing-value
    rule would drop such a row silently, as if the weight were missing: an infinite weight is not a missing value but
    an invalid one (a relative inverse variance of zero, or a row standing for infinitely many observations). A
    missing weight (NaN) is still dropped and counted like any missing value, and a zero weight still leaves the row
    out ("zero weight")."""
    values = weights.to_numpy(float)
    infinite = np.asarray(mask, dtype=bool) & np.isinf(values)
    if infinite.any():
        first = weights.index[infinite][0]
        raise SpecificationError(f"weight {name!r} must be finite: {int(infinite.sum())} selected observation(s) are "
                                 f"infinite (the first, {values[infinite][0]:+}, in "
                                 f"{'/'.join(map(str, first)) if isinstance(first, tuple) else first})")


def positive_weights(used: pd.DataFrame, column: str = "__w__") -> tuple[pd.DataFrame, int]:
    """The rows of the sample with a positive weight, and how many had a zero one. A weight is a relative inverse
    variance (or a frequency): a row with weight 0 carries no information, so it is left out of the estimation sample
    (its residual, the statistics' n and degrees of freedom, the likelihood and the covariance) exactly as if it were
    absent, the convention of statsmodels WLS on the rows with positive weights; ``provenance.dropped_rows`` gives
    it the reason "zero weight". A negative weight has no meaning and is refused."""
    if column not in used.columns:
        return used, 0
    w = used[column].to_numpy(float)
    negative = w < 0
    if negative.any():
        first = used.index[negative][0]
        raise SpecificationError(f"weights must be 0 or more: {int(negative.sum())} are negative (the first in "
                                 f"{'/'.join(map(str, first)) if isinstance(first, tuple) else first})")
    zero = w == 0
    if zero.all():
        raise SpecificationError("every weight in the sample is 0: no observations left to estimate on")
    return (used[~zero], int(zero.sum())) if zero.any() else (used, 0)


def cluster_columns(cov: Any, data: Dataset) -> dict[str, pd.Series]:
    """For a ``Cluster(...)`` covariance, one column per grouping that is 0 where the row's group label is known and
    NaN where it is missing, so the missing-data rule (drop listwise, or refuse) applies to cluster labels as to any
    variable of the fit: a row with no group cannot enter a clustered covariance."""
    if not isinstance(cov, Cluster):
        return {}
    index = data.frame.index
    return {f"__cl__{level}": pd.Series(np.where(pd.isna(data.values_of(level).reindex(index)).to_numpy(), np.nan, 0.0),
                                        index=index) for level in cov.levels}


def as_series(value: Any, index: pd.Index) -> pd.Series:
    if isinstance(value, pd.Series):
        return value.astype(float)
    return pd.Series(np.broadcast_to(np.asarray(value, dtype=float), (len(index),)), index=index)


def dummies(values: pd.Series, name: str, drop_first: bool, base: Any = None) -> dict[str, pd.Series]:
    """One 0/1 column per category (the first left out when ``drop_first``, or the reference level ``base`` when it
    is given: ``C(g, base="b")``), named ``C(name)[category]``; the seasons of ``seasonal()`` are named
    ``seasonal[Q2]`` or ``seasonal[M2]`` and ordered by period of the year."""
    if name == "seasonal()":
        cats = sorted(values.dropna().unique())
        prefix = "Q" if values.name == "seasonal(Q)" else "M"
        label = lambda c: f"seasonal[{prefix}{int(c)}]"  # noqa: E731
    else:
        cats = levels_in_order(values)
        label = lambda c: f"C({name})[{c}]"  # noqa: E731
    if drop_first and base is not None:
        at = reference_index(cats, base)
        if at is None:
            raise SpecificationError(f"C({name}, base={base!r}): {base!r} is not a level of {name} in the sample (its levels: "
                                     f"{', '.join(map(str, cats[:12]))}{', ...' if len(cats) > 12 else ''})")
        cats = cats[:at] + cats[at + 1:]
    elif drop_first:
        cats = cats[1:]
    return {label(c): (values == c).astype(float).where(values.notna()) for c in cats}


def levels_in_order(values: pd.Series) -> list[Any]:
    """A categorical's levels in the order its dummies take, the first the reference level: numbers by value (2, 9, 10),
    anything else by its text; a calendar's levels (``month()``, ``quarter()``) in calendar order."""
    levels = list(values.dropna().unique())
    if values.attrs.get("calendar"):
        return sorted(levels)
    if levels and all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
                      for v in levels):
        return sorted(levels, key=float)
    return sorted(levels, key=str)


def reference_index(levels: Sequence[Any], base: Any) -> int | None:
    """Where the reference level ``base`` (a name, or a number) is among a categorical's ``levels``: equal, equal as
    text (``"2"`` and the level 2), or equal as a number (``2`` and the level ``"2.0"``); None when it is not one."""
    for i, level in enumerate(levels):
        if level == base or str(level) == str(base):
            return i
    for i, level in enumerate(levels):
        try:
            if float(level) == float(base):
                return i
        except (TypeError, ValueError):
            continue
    return None


def absorb(M: np.ndarray, codes: Sequence[np.ndarray], tol: float = 1e-11, max_iter: int = 10_000) -> np.ndarray:
    """Remove group means for each fixed effect (alternating projections)."""
    M = M.copy()
    scale = 1.0 + np.abs(M).max()
    for _ in range(max_iter):
        largest = 0.0
        for c in codes:
            counts = np.bincount(c)
            means = np.column_stack([np.bincount(c, weights=M[:, j]) for j in range(M.shape[1])]) / counts[:, None]
            M -= means[c]
            largest = max(largest, float(np.abs(means).max()))
        if len(codes) == 1 or largest < tol * scale:
            return M
    raise RuntimeError("fixed-effect demeaning did not converge")


def _prefixed(series: Mapping[str, pd.Series], prefix: str) -> dict[str, pd.Series]:
    return {f"{prefix}{k}": v for k, v in series.items()}


def linear_design(
    eq: Equation,
    data: Dataset,
    span: Any,
    where: str | None,
    weights: str | None,
    missing: str,
    instruments: Mapping[str, pd.Series] | None = None,
    allow_empty: bool = False,
    cov: Any = None,
) -> LinearDesign:
    index = data.frame.index
    cols: dict[str, pd.Series] = {"__y__": as_series(evaluate(eq.lhs, data.lagged), index)}
    if eq.intercept:
        cols["const"] = pd.Series(1.0, index=index)
    for term in eq.terms:
        cols[term.label] = as_series(evaluate(term.expr, data.lagged), index)
    bases = dict(eq.reference_levels)
    for name in eq.categoricals:
        cols.update(dummies(data.values_of(name), name, drop_first=eq.intercept or bool(eq.fixed_effects), base=bases.get(name)))
    if weights:
        cols["__w__"] = data[weights].astype(float)
    cols.update(_prefixed(instruments or {}, "__z__"))
    cols.update(cluster_columns(cov, data))
    mask = data.sample_mask(span, where)
    if weights:  # before the missing-value rule, which would otherwise drop an infinite weight silently
        finite_weights(cols["__w__"], mask, weights)
    used, dropped = sample(pd.DataFrame(cols), mask, missing)
    used, zero = positive_weights(used)  # a zero weight: the row carries no information, so it is left out
    dropped += zero
    names = [c for c in used.columns if not c.startswith("__")]
    z_names = [c[5:] for c in used.columns if c.startswith("__z__")]
    if not names and not allow_empty:
        raise SpecificationError("the equation has no regressors")
    y = used["__y__"].to_numpy(float)
    X = used[names].to_numpy(float)
    Z = used[[f"__z__{z}" for z in z_names]].to_numpy(float) if z_names else None
    w = used["__w__"].to_numpy(float) if weights else None
    absorbed = 0
    codes: list[np.ndarray] = []
    if eq.fixed_effects:
        if w is not None:
            raise SpecificationError("weights with fe() terms are not taken: put the effects in as C() dummies to weight")
        codes = [pd.factorize(data.values_of(f).reindex(used.index))[0] for f in eq.fixed_effects]
        blocks = [y[:, None], X] + ([Z] if Z is not None else [])
        M = absorb(np.column_stack(blocks), codes)
        y, X = M[:, 0], M[:, 1 : 1 + X.shape[1]]
        Z = M[:, 1 + X.shape[1] :] if Z is not None else None
        absorbed = sum(int(c.max()) + 1 for c in codes) - (len(codes) - 1)
    return LinearDesign(y, X, names, used.index, w, Z, z_names, dropped, absorbed, used["__y__"].to_numpy(float),
                        tuple(codes))


def explicit_design(
    eq: Equation,
    data: Dataset,
    span: Any,
    where: str | None,
    weights: str | None,
    missing: str,
    instruments: Mapping[str, pd.Series] | None = None,
    cov: Any = None,
) -> ExplicitDesign:
    refs = sorted(eq.lhs.refs() | eq.rhs.refs(), key=str)
    cols = {str(r): data.lagged(r.id, r.lag).astype(float) for r in refs}
    if weights:
        cols["__w__"] = data[weights].astype(float)
    cols.update(_prefixed(instruments or {}, "__z__"))
    cols.update(cluster_columns(cov, data))
    mask = data.sample_mask(span, where)
    if weights:  # before the missing-value rule, which would otherwise drop an infinite weight silently
        finite_weights(cols["__w__"], mask, weights)
    used, dropped = sample(pd.DataFrame(cols, index=data.frame.index), mask, missing)
    used, zero = positive_weights(used)  # a zero weight: the row carries no information, so it is left out
    dropped += zero
    z_names = [c[5:] for c in used.columns if c.startswith("__z__")]
    return ExplicitDesign(
        arrays={(r.id, r.lag): used[str(r)].to_numpy(float) for r in refs},
        index=used.index,
        w=used["__w__"].to_numpy(float) if weights else None,
        Z=used[[f"__z__{z}" for z in z_names]].to_numpy(float) if z_names else None,
        z_names=z_names,
        dropped=dropped,
    )


def provenance(eq: Equation, method: Any, data: Dataset, used: pd.Index, dropped: int, extra_variables: Sequence[str] = (),
               read: pd.Index | None = None) -> Provenance:
    """A fit's provenance over the rows ``used``. Its data fingerprint covers the rows ``read`` when given: those used
    and those the fit only conditioned on (the first p periods of ARMA errors with a GARCH variance), whose values
    change the estimates as well."""
    t = data.time_axis
    span = None
    if t is not None:
        periods = used.get_level_values(t.name)
        span = (str(periods.min()), str(periods.max()))
    names = sorted(set(eq.variables()) | {v for v in extra_variables if v in data.variables})
    from .._capture import fingerprint
    from ..adapters import native

    used_frame = data.frame.loc[used if read is None else read, [n for n in names if n in data.frame.columns]]
    return Provenance(
        data_vintages={v: data.variables[v].vintage for v in names},
        spec=to_jsonable(eq),
        method=to_jsonable(method),
        sample=span,
        nobs=len(used),
        dropped=dropped,
        package_version=__version__,
        seed=getattr(method, "seed", None),
        data_fingerprint=fingerprint(used_frame),
        backend=native.backend_record(f"pymetrix.{type(method).__name__}"),  # a library adapter replaces it (with_backend)
    )


def ls_stats(y: np.ndarray, u: np.ndarray, w: np.ndarray | None, k: int, df_resid: int, centered: bool, time_series: bool, within: bool,
             index: Any = None) -> dict[str, float]:
    weighted = w is not None
    if weighted and np.any(np.asarray(w, dtype=float) == 0):  # rows with a zero weight carry nothing: left out (as gaps)
        keep = np.asarray(w, dtype=float) != 0
        y, u, w = np.asarray(y)[keep], np.asarray(u)[keep], np.asarray(w, dtype=float)[keep]
        if index is not None and len(index) == len(keep):
            index = index[keep]
    n = len(u)
    w = np.ones(n) if w is None else np.asarray(w, dtype=float)
    ssr = float(np.sum(w * u**2))
    if within:
        tss = float(np.sum(y**2))  # y is already demeaned
    elif centered:
        ybar = np.sum(w * y) / np.sum(w)
        tss = float(np.sum(w * (y - ybar) ** 2))
    else:
        tss = float(np.sum(w * y**2))
    r2 = criteria.r2(ssr, tss)
    loglike = criteria.gaussian_loglike(ssr, n)
    if weighted:  # relative inverse-variance weights: the likelihood of the observations in their own units
        loglike += criteria.weight_log_jacobian(w)
    if time_series:  # differences between consecutive calendar periods (``index``: the rows' periods, or positions), as HAC lags
        from .._calendar import calendar_positions

        # weighted: of the transformed model's residuals sqrt(w) u (statsmodels WLS), zero weights left out
        dw = criteria.durbin_watson(u, index if isinstance(index, np.ndarray) else calendar_positions(index),
                                    w if weighted else None)
    out = {  # the definitions are in estimation.criteria (and docs/design/definitions.md)
        "nobs": float(n),
        "k": float(k),
        "df_resid": float(df_resid),
        "ssr": ssr,
        "se_regression": criteria.se_regression(ssr, df_resid),
        "r2_within" if within else "r2": float(r2),
        "r2_adj": criteria.r2_adjusted(r2, n, df_resid, centered),
        "loglike": loglike,
        "aic": criteria.aic(loglike, k),
        "bic": criteria.bic(loglike, k, n),
        "hq": criteria.hq(loglike, k, n),
    }
    if time_series:
        out["durbin_watson"] = float(dw)
    return out


def cov_groups(cov: Any, data: Dataset, used: pd.Index) -> list[np.ndarray]:
    if not isinstance(cov, Cluster):
        return []
    out = [data.values_of(level).reindex(used).to_numpy() for level in cov.levels]
    for level, values in zip(cov.levels, out):
        if pd.isna(values).any():  # the design drops these rows when given cov=; a path that did not must not go on
            raise SpecificationError(f"cluster {level!r} has {int(pd.isna(values).sum())} missing label(s) among the "
                                     "rows used; a row with no group cannot enter a clustered covariance")
    return out


def check_hac(cov: Any, data: Dataset) -> None:
    if cov == "hac" and data.kind != "time_series":
        raise SpecificationError("HAC covariance needs a single time series; use Cluster(...) for panels")


def instrument_series(texts: Sequence[str], data: Dataset) -> dict[str, pd.Series]:
    """Evaluate instrument expressions such as ``"g"`` or ``"dlog(y)[-2]"``."""
    from ..expr import parse_expression

    out = {}
    for text in texts:
        node: Expr = parse_expression(text)
        unknown = sorted(node.variables() - set(data.names))
        if unknown:
            raise SpecificationError(f"instrument {text!r} uses names that are not series: {unknown}")
        out[str(node)] = as_series(evaluate(node, data.lagged), data.frame.index)
    return out
