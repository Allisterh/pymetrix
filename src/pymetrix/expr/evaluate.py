"""Evaluation of expression trees.

``evaluate`` works on whatever the resolver returns: pandas Series when
evaluating over a ``Dataset``, NumPy arrays during estimation, or floats
inside a model solver.

Model solvers use compiled versions of the same trees (``pymetrix.expr.compile``,
``pymetrix.models.fast``); this interpreter stays the reference they are tested
against, and handles what cannot be compiled (group-wise functions, pandas).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from . import functions, rows
from .nodes import (CALENDAR, EXPANDING, GROUPWISE, MARKERS, MOVING, NA, RANDOM, SERIES_OP_INPUTS, SERIES_OPS, BinOp, Call, Coef, Expr,
                    ExpressionError, Level, Name, Neg, Num, Text, is_intervention, missing_test)

Resolver = Callable[[str, int], Any]

_FUNCS: dict[str, Callable[[Any], Any]] = {
    "log": np.log,
    "exp": np.exp,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "sign": np.sign,
    "step": lambda x: np.heaviside(x, 1.0),  # 1 where x >= 0, else 0; missing stays missing
    "not": lambda x: _truth(np.equal(x, 0), x),
    "log10": np.log10,
    "floor": np.floor,
    "ceil": np.ceil,
    "isna": lambda x: _keep(np.isnan(np.asarray(x, dtype=float)) * 1.0, x),  # 1 where missing: never missing itself
}


def _keep(values: Any, *like: Any) -> Any:
    """``values`` as a Series on the index of the first Series among ``like``; a float when it is one number."""
    series = next((x for x in like if isinstance(x, pd.Series)), None)
    if series is not None:
        return pd.Series(np.broadcast_to(values, (len(series),)), index=series.index)
    return float(values) if np.ndim(values) == 0 else values


def _choice(fn: str, values: list[Any]) -> Any:
    """round, fillna and iif on numbers, arrays or Series."""
    if fn == "round":
        return rows.round_half_away(*values)
    if fn == "fillna":
        x, v = values
        return _keep(np.where(np.isnan(np.asarray(x, dtype=float)), v, x), x, v)
    c, a, b = values
    cond = np.asarray(c, dtype=float)
    return _keep(np.where(np.isnan(cond), np.nan, np.where(cond != 0, a, b)), c, a, b)

_COMPARE: dict[str, Callable[[Any, Any], Any]] = {"<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal, "==": np.equal, "!=": np.not_equal}


def _truth(result: Any, *operands: Any) -> Any:
    """``result`` (true or false) as 1.0 or 0.0, missing where any operand is missing; a Series stays a Series."""
    missing = np.zeros(np.shape(result), dtype=bool)
    for x in operands:
        missing = missing | np.isnan(np.asarray(x, dtype=float))
    values = np.where(missing, np.nan, np.asarray(result, dtype=float))
    series = next((x for x in operands if isinstance(x, pd.Series)), None)
    if series is not None:
        return pd.Series(values, index=series.index)
    return float(values) if np.ndim(values) == 0 else values


def _logic(op: str, a: Any, b: Any) -> Any:
    if op in _COMPARE:
        return _truth(_COMPARE[op](a, b), a, b)
    left, right = np.not_equal(a, 0), np.not_equal(b, 0)
    return _truth(np.logical_and(left, right) if op == "and" else np.logical_or(left, right), a, b)


def _check_na(resolve: Resolver) -> None:
    """``na`` is the missing value: on a dataset with a series named ``na`` it would be ambiguous, so it is refused."""
    data = rows.dataset_of(resolve)
    if data is not None and NA in data:
        raise ExpressionError("na in a formula is the missing value, and this dataset has a series named 'na': rename "
                              "the series (data.rename(na='na_')) to use it in formulas, or read it as data['na']")


def evaluate(node: Expr, resolve: Resolver, params: Mapping[str, float] | None = None) -> Any:
    """Evaluate ``node``; ``resolve(name, lag)`` supplies variable values."""
    with np.errstate(all="ignore"):
        return _eval(node, resolve, params or {})


def _eval(node: Expr, resolve: Resolver, params: Mapping[str, float]) -> Any:
    if isinstance(node, Num):
        return node.value
    if isinstance(node, Name):
        return resolve(node.id, node.lag)
    if isinstance(node, Coef):
        try:
            return params[node.id]
        except KeyError:
            raise ExpressionError(f"no value given for parameter {node.id!r}") from None
    if isinstance(node, Neg):
        return -_eval(node.operand, resolve, params)
    if isinstance(node, BinOp):
        missing = missing_test(node)
        if missing is not None:  # x == na, x != na: whether x is missing (EViews' x = na), never missing itself
            other, equal = missing
            _check_na(resolve)
            x = _eval(other, resolve, params)
            found = np.isnan(np.asarray(x, dtype=float))
            return _keep((found if equal else ~found) * 1.0, x)
        a = _eval(node.left, resolve, params)
        b = _eval(node.right, resolve, params)
        if node.op == "+":
            return a + b
        if node.op == "-":
            return a - b
        if node.op == "*":
            return a * b
        if node.op == "/":
            return np.divide(a, b)
        if node.op in _COMPARE or node.op in ("and", "or"):
            return _logic(node.op, a, b)
        return np.power(a, b)
    if isinstance(node, Call):
        if node.elementwise:
            a, b = _eval(node.args[0], resolve, params), _eval(node.args[1], resolve, params)
            return np.maximum(a, b) if node.fn == "max" else np.minimum(a, b)
        if node.fn == NA:
            _check_na(resolve)
            return np.nan
        if node.fn in CALENDAR:
            return rows.calendar(node.fn, rows.dataset_of(resolve))
        if is_intervention(node):
            return rows.intervention(node, rows.dataset_of(resolve))
        if node.fn in RANDOM:
            return rows.draws(node, [_eval(a, resolve, params) for a in node.args[:-1]], rows.dataset_of(resolve))
        if node.fn in ("round", "fillna", "iif"):
            return _choice(node.fn, [_eval(a, resolve, params) for a in node.args])
        if node.fn in MARKERS:
            raise ExpressionError(
                f"{node.fn}() can only appear as a term of a linear-form equation"
            )
        if node.fn in GROUPWISE:
            return _groupwise(node, resolve, params)
        if node.fn in MOVING:
            return functions.window(node.fn, [_eval(a, resolve, params) for a in node.args])
        if node.fn in EXPANDING:  # within each entity, along the dataset's time axis
            axis = getattr(getattr(resolve, "__self__", None), "time_axis", None)
            return functions.expanding(node.fn, [_eval(a, resolve, params) for a in node.args], getattr(axis, "name", None))
        if node.fn in SERIES_OPS:
            return _series_op(node, resolve, params)
        if node.fn in functions.FUNCTIONS:
            return functions.numeric(node.fn, [_eval(a, resolve, params) for a in node.args])
        return _FUNCS[node.fn](_eval(node.args[0], resolve, params))
    raise ExpressionError(f"cannot evaluate {node!r}")


def _series_op(node: Call, resolve: Resolver, params: Mapping[str, float]) -> pd.Series:
    """rebase, splice, deflate and implicit_deflator (pymetrix.indexnumbers) on whole series, within each entity of a
    panel."""
    from .. import indexnumbers

    k = SERIES_OP_INPUTS[node.fn]
    series = [_eval(a, resolve, params) for a in node.args[:k]]
    if not all(isinstance(s, pd.Series) for s in series):
        data = rows.dataset_of(resolve)
        if data is None or not any(isinstance(s, pd.Series) for s in series):
            raise ExpressionError(f"{node}: {node.fn}() works on series (data.eval, derived series), not inside estimation or "
                                  "model solvers; make it a derived series first")
        like = next(s for s in series if isinstance(s, pd.Series))
        series = [s if isinstance(s, pd.Series) else pd.Series(float(s), index=like.index) for s in series]
    constants = [a.id if isinstance(a, Text) else a.value if isinstance(a, Num) else _eval(a, resolve, params)
                 for a in node.args[k:]]
    axis = getattr(getattr(resolve, "__self__", None), "time_axis", None)
    try:
        return indexnumbers.series_call(node.fn, series, constants, getattr(axis, "name", None))
    except (ValueError, KeyError) as exc:
        if isinstance(exc, ExpressionError):
            raise
        raise ExpressionError(f"{node}: {exc}") from exc


def _kmeans_1d(values: pd.Series, k: int) -> pd.Series:
    """One group's k-means clusters of its values (``kmeans(x, k, group)``): 1 for the cluster with the lowest centre to
    k for the highest; missing where a value is, or for all when there are k or fewer values."""
    from ..clusters import _fit

    out = pd.Series(np.nan, index=values.index)
    known = values.dropna()
    if len(known) <= k:
        return out
    labels, centres, *_ = _fit(known.to_numpy(float).reshape(-1, 1), k, starts=10, seed=0, max_iter=300)
    order = np.argsort(np.argsort(centres[:, 0]))  # each cluster's place among the centres, lowest first
    out[known.index] = order[labels] + 1.0
    return out


def _groupwise(node: Call, resolve: Resolver, params: Mapping[str, float]) -> pd.Series:
    x = _eval(node.args[0], resolve, params)
    data = rows.dataset_of(resolve)
    if not isinstance(x, pd.Series) and np.ndim(x) == 0 and data is not None:  # sum(1, by=g): a number on every row
        x = pd.Series(float(x), index=data.frame.index)
    if not isinstance(x, pd.Series):
        raise ExpressionError(f"{node}: group-wise functions work on series (data.eval, derived series, "
                              "linear-form regressors); make it a derived series first")
    keys: Any = np.zeros(len(x))
    at = 2 if node.fn == "kmeans" else 1  # where the grouping argument is
    if len(node.args) == at + 1:
        level = node.args[at]
        assert isinstance(level, Level)
        if level.id in (x.index.names or []):
            keys = np.asarray(x.index.get_level_values(level.id))
        else:
            try:
                keys = np.asarray(pd.Series(resolve(level.id, 0)).reindex(x.index))
            except (KeyError, ExpressionError):
                raise ExpressionError(f"{node}: {level.id!r} is neither an axis nor a series") from None
    x = x.astype(float)
    g = x.groupby(keys)
    fn = node.fn
    if fn == "kmeans":
        k = node.args[1]
        assert isinstance(k, Num)
        return g.transform(lambda v: _kmeans_1d(v, int(k.value)))
    if fn == "rank":
        return g.rank(method="average")
    if fn == "count":
        return g.transform("count").astype(float)
    stat = {"mean": "mean", "demean": "mean", "sum": "sum", "share": "sum", "min": "min", "max": "max",
            "sd": "std", "median": "median"}[fn]
    value = g.transform(stat)
    if stat == "sum":  # a group with no observations has no total, not zero
        value = value.where(g.transform("count") > 0)
    if fn == "demean":
        return x - value
    if fn == "share":
        return x / value
    return value
