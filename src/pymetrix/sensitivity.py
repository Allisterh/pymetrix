"""Specification sensitivity: does a result survive other samples, lags, deterministic terms, ranks, identifications,
controls and estimators?

    from pymetrix import Cholesky, VAR, specification_grid
    from pymetrix.sensitivity import irf

    base = VAR(["y", "pi", "r"], lags=2).fit(data)
    grid = specification_grid(base, data, vary={
        "lags": [1, 2, 4, "bic"],
        "sample": [(None, None), ("1990Q1", None), (None, "2007Q4")],
        "identification": [["y", "pi", "r"], ["pi", "y", "r"]],     # Cholesky orderings
    }, quantity=irf("r", "y", horizon=8))                                 # the response of y to a shock to r, 8 periods on
    grid.table()              # every specification: its settings, the estimate, its interval, BIC, diagnostics
    grid.summary()            # the share with the base's sign, the share significant, median and range
    grid.by_dimension()       # which choice moves the estimate most: means by choice, and each dimension's variance share
    grid.curve()              # the specification curve (Simonsohn, Simmons and Nelson 2020)
    grid.fan()                # for a path quantity (irf without horizon): every specification's path, the base highlighted

``base`` is an ``Equation``, a ``VAR``, a ``VECM`` or a ``LocalProjection``, or one of them fitted (its sample, method
and identification are then the base's). ``vary`` maps a dimension to the choices to try:

- ``"lags"``: numbers, or ``"aic"`` / ``"bic"`` (``"hq"``, ``"fpe"`` for a VAR): the lags of a VAR, a VECM (lagged
  differences) or a local projection, or of the dependent variable of an equation (its lags as written are replaced);
- ``"sample"``: spans ``(first, last)`` (None for open), or ``Windows("rolling", 40, step=4)`` / ``Windows("recursive",
  40)``, windows over the base's own sample;
- ``"deterministic"``: an equation's ``"n"`` (none), ``"c"`` (constant), ``"ct"`` (and a trend), ``"cs"`` (and
  seasonal dummies), ``"cts"``; a VAR's ``"n"``, ``"c"``, ``"ct"`` (and ``"cs"``, ``"cts"`` with quarterly or monthly
  dummies); a VECM's cases ``"n"``, ``"ci"``, ``"co"``, ``"coli"``, ``"colo"``;
- ``"rank"``: a VECM's cointegration rank;
- ``"identification"``: Cholesky orderings (lists of names) or identification objects (``Cholesky``,
  ``SignRestrictions``, ``LongRun``...);
- ``"controls"``: sets of regressors added to the base (``[(), ("oil",), ("oil", "fx")]``): an equation's terms, a VAR's or
  VECM's exogenous terms, a local projection's controls;
- ``"method"``: estimators (``OLS()``, ``OLS(cov="hac")``, ``IV(...)``), or for short ``"ols"``, ``"white"``, ``"hac"``
  (a local projection's ``"hac"`` or ``"white"``);
- any other field of the specification by its name (``"horizons"``, ``"max_lags"``, ``"seasons"``...).

Every combination is run (``specifications=[{...}, ...]`` gives a list instead). ``quantity`` is what each fit is
reduced to: a coefficient by name (``"x"``, or ``coefficient("x")``), ``irf(shock, response, horizon=8)`` (or the whole path
without ``h``), ``long_run("x")`` (an equation's long-run multiplier; a VAR's or VECM's long-run response with
``shock=``), ``forecast_at("y", "2025Q4")``, or any function of the fit returning a number, a series (a path), a
``(value, se)`` pair or a dict with ``value``, ``se``, ``lower``, ``upper``. A run that fails keeps its error and does
not stop the others. ``workers=n`` runs the specifications in ``n`` processes (``pymetrix._processes``), as sweeps do.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any, Literal

import numpy as np
import pandas as pd

from .results import deprecated_alias
from ._api import api, renamed_arguments, renamed_call
from .errors import NotFoundError, SpecificationError
from .output import Table
from typing import ClassVar
from ._maturity import maturity
from ._positional import positional

__all__ = ["EstimateOf", "ForecastAt", "LongRunEffect", "ResponseAt", "SpecificationResults", "Windows", "coefficient",
           "forecast_at", "irf", "long_run", "specification_grid"]

DIMENSIONS = ("lags", "sample", "deterministic", "rank", "identification", "controls", "method")
_ALIASES = {"span": "sample", "samples": "sample", "lag": "lags", "orderings": "identification", "ordering": "identification",
            "regressors": "controls", "estimator": "method", "methods": "method", "cointegration_rank": "rank"}
_DETERMINISTIC = {"n": "none", "c": "constant", "ct": "constant and trend", "cs": "constant and seasonals",
                  "cts": "constant, trend and seasonals"}
_MAX_SPECIFICATIONS = 5000
_NAMES = {"equation": "equation", "var": "VAR", "vecm": "VECM", "lp": "local projection"}
_APPLIES = {"deterministic": ("equation", "var", "vecm"), "rank": ("vecm",), "identification": ("var", "vecm"),
            "method": ("equation", "var", "lp")}


# --- what each fit is reduced to --------------------------------------------------------------------------


@positional()
@dataclass(frozen=True)
class EstimateOf:
    """A coefficient of the fit, by the name its summary gives it (``"x"``; a VAR's ``"y: r[-1]"``)."""
    maturity: ClassVar[str] = "experimental"

    name: str

    @property
    def label(self) -> str:
        return f"coefficient on {self.name}"


@positional(2)
@dataclass(frozen=True)
class ResponseAt:
    """The impulse response of ``response`` to a shock to ``shock``: at ``horizon``, or the whole path to ``periods``
    (20 by default) without one. Shocks named differently under different identifications are given as alternatives,
    ``"r|monetary"``: the first the fit has is used. ``draws``: bootstrap draws for a VAR's or VECM's interval (0: none). A local
    projection's response and shock are its own (left empty, or as the projection names them)."""
    maturity: ClassVar[str] = "experimental"

    shock: str = ""
    response: str = ""
    horizon: int | None = None
    periods: int | None = None
    cumulative: bool = False
    draws: int = 0
    seed: int = 0

    @property
    def label(self) -> str:
        what = f"response of {self.response or 'the response'} to {self.shock or 'the shock'}"
        return f"{'cumulative ' if self.cumulative else ''}{what}" + (f" at h={self.horizon}" if self.horizon is not None else "")

    @property
    def is_path(self) -> bool:
        return self.horizon is None


@positional(2)
@dataclass(frozen=True)
class LongRunEffect:
    """A long-run multiplier: an equation's sum of the coefficients on ``variable`` and its lags over one less the sum
    on the dependent variable's lags (with a delta-method standard error); a VAR's or VECM's long-run (cumulated, for a
    VAR) response of ``variable`` to a shock to ``shock``."""
    maturity: ClassVar[str] = "experimental"

    variable: str
    shock: str = ""

    @property
    def label(self) -> str:
        return f"long-run effect of {self.variable}" if not self.shock else f"long-run response of {self.variable} to {self.shock}"


@positional()
@dataclass(frozen=True)
class ForecastAt:
    """The forecast of ``variable`` at the period ``at``, from ``start`` (the period after the fit's sample by default)."""
    maturity: ClassVar[str] = "experimental"

    variable: str
    at: str
    start: str | None = None
    dynamic: bool = True

    @property
    def label(self) -> str:
        return f"forecast of {self.variable} at {self.at}"


def coefficient(name: str) -> EstimateOf:
    """A coefficient by name: ``coefficient("x")`` (or just ``"x"``)."""
    return EstimateOf(str(name))


@renamed_arguments(h="horizon")
def irf(shock: str = "", response: str = "", horizon: int | None = None, periods: int | None = None, cumulative: bool = False,
        draws: int = 0, seed: int = 0) -> ResponseAt:
    """The response of ``response`` to a shock to ``shock``: ``irf("r", "y", horizon=8)`` at horizon 8, ``irf("r", "y")`` the
    path (to ``periods``, 20 by default)."""
    return ResponseAt(str(shock), str(response), horizon=None if horizon is None else int(horizon), periods=periods, cumulative=bool(cumulative), draws=int(draws), seed=int(seed))


def long_run(variable: str, shock: str = "") -> LongRunEffect:
    """A long-run multiplier: see ``LongRunEffect``."""
    return LongRunEffect(str(variable), str(shock))


def forecast_at(variable: str, at: str, start: str | None = None, dynamic: bool = True) -> ForecastAt:
    """The forecast of ``variable`` at ``at``: see ``ForecastAt``."""
    return ForecastAt(str(variable), str(at), start=start, dynamic=dynamic)


def _quantity(q: Any) -> Any:
    if q is None:
        raise SpecificationError("give the quantity to compare: a coefficient's name, irf(shock, response, horizon=...), long_run(...), "
                                 "forecast_at(...) or a function of the fit")
    if isinstance(q, str):
        return EstimateOf(q)
    if isinstance(q, (EstimateOf, ResponseAt, LongRunEffect, ForecastAt)) or callable(q):
        return q
    raise SpecificationError(f"the quantity is a name, irf(...), long_run(...), forecast_at(...) or a function, not {type(q).__name__}")


def _quantity_label(q: Any) -> str:
    return q.label if hasattr(q, "label") and not callable(getattr(q, "label")) else getattr(q, "__name__", "quantity")


# --- sample windows ---------------------------------------------------------------------------------------


@positional()
@dataclass(frozen=True)
class Windows:
    """Sample windows over the base's own sample: ``"rolling"`` windows of ``size`` periods, or ``"recursive"`` ones
    from its start, the first ``size`` periods long, each ``step`` periods after the last."""
    maturity: ClassVar[str] = "experimental"

    kind: Literal["rolling", "recursive"] = "rolling"
    size: int = 40
    step: int = 1

    def __post_init__(self) -> None:
        if self.kind not in ("rolling", "recursive"):
            raise SpecificationError(f"windows are 'rolling' or 'recursive', not {self.kind!r}")
        if int(self.size) < 2 or int(self.step) < 1:
            raise SpecificationError("a window needs a size of 2 or more periods and a step of 1 or more")

    def spans(self, sample: tuple[Any, Any]) -> list[tuple[str, str]]:
        periods = pd.period_range(pd.Period(sample[0]), pd.Period(sample[1]))
        n, size, step = len(periods), int(self.size), int(self.step)
        if size > n:
            raise SpecificationError(f"windows of {size} periods are longer than the base's sample ({n} periods)")
        if self.kind == "rolling":
            return [(str(periods[i]), str(periods[i + size - 1])) for i in range(0, n - size + 1, step)]
        return [(str(periods[0]), str(periods[i])) for i in range(size - 1, n, step)]


# --- the base specification and its variants -------------------------------------------------------------


@dataclass(frozen=True)
class _Base:
    kind: str  # "equation", "var", "vecm", "lp"
    spec: Any
    span: Any = None
    method: Any = None
    identification: Any = None
    max_lags: int = 8
    fit_spec: Any = None  # a fitted base's effective specification (FitSpecification): its row condition and weights


def _fitted(fit: Any) -> Any:
    """A fitted base's effective specification (``FitSpecification``), refusing a sample that combines samples."""
    from .estimation.specification import FitSpecification

    return FitSpecification.from_fit(fit).movable("a specification grid", "give the base unfitted, with span=")


def _span_of(fit: Any) -> Any:
    """The (first, last) periods a fitted base's sample requested (None: every period)."""
    spec = _fitted(fit)
    return (spec.start, spec.end) if spec.start is not None or spec.end is not None else None


def _base(obj: Any, span: Any, method: Any, max_lags: int) -> _Base:
    from .estimation import Equation, FittedEquation
    from .projections import FittedLocalProjection, LocalProjection
    from .var import VAR, FittedVAR
    from .vecm import VECM, FittedVECM

    if isinstance(obj, str):
        obj = Equation(obj)
    if isinstance(obj, Equation):
        if obj.form != "linear":
            raise SpecificationError("the base equation must be linear in its coefficients (no params=)")
        return _Base("equation", obj, span, method, None, max_lags)
    if isinstance(obj, FittedEquation):
        if obj.equation.form != "linear":
            raise SpecificationError("the base equation must be linear in its coefficients (no params=)")
        return _Base("equation", obj.equation, span if span is not None else _span_of(obj), method if method is not None else obj.method,
                     None, max_lags, _fitted(obj))
    if isinstance(obj, VAR):
        return _Base("var", obj, span, method, None, max_lags)
    if isinstance(obj, FittedVAR):
        from .var import Cholesky

        scheme = obj.identification if not (isinstance(obj.identification, Cholesky) and not obj.identification.order) else None
        fit_spec = _fitted(obj)  # its method: a Bayesian VAR's prior, or a restricted VAR's restrictions
        return _Base("var", obj.spec, span if span is not None else _span_of(obj), method if method is not None else fit_spec.method,
                     scheme, max_lags, fit_spec)
    if isinstance(obj, VECM):
        return _Base("vecm", obj, span, None, None, max_lags)
    if isinstance(obj, FittedVECM):
        from .var import Cholesky

        scheme = obj.identification if not (isinstance(obj.identification, Cholesky) and not obj.identification.order) else None
        return _Base("vecm", obj.spec, span if span is not None else _span_of(obj), None, scheme, max_lags)
    if isinstance(obj, LocalProjection):
        return _Base("lp", obj, span, None, None, max_lags)
    if isinstance(obj, FittedLocalProjection):
        return _Base("lp", obj.spec, span if span is not None else _span_of(obj), None, None, max_lags)
    raise SpecificationError(f"specification_grid takes an Equation, a VAR, a VECM or a LocalProjection (or one fitted), not {type(obj).__name__}")


@dataclass(frozen=True)
class _Parts:
    """A linear equation taken apart: the left-hand side, its terms as written, the constant and the markers."""

    lhs: str
    terms: tuple[str, ...]
    intercept: bool
    markers: tuple[str, ...]  # fe(x), C(x), seasonal()

    @classmethod
    def of(cls, eq: Any) -> _Parts:
        markers = [f"fe({x})" for x in eq.fixed_effects] + [c if c == "seasonal()" else f"C({c})" for c in eq.categoricals]
        return cls(eq.text.split("~", 1)[0].strip(), tuple(t.label for t in eq.terms), bool(eq.intercept), tuple(markers))

    def text(self) -> str:
        rhs = [*self.terms, *self.markers]
        if not self.intercept and not any(m.startswith("fe(") for m in self.markers):
            rhs.append("- 1")
        if not rhs or rhs == ["- 1"]:
            rhs = ["1"] if self.intercept else ["- 1"]
        return f"{self.lhs} ~ " + " + ".join(rhs).replace("+ - 1", "- 1")

    def lag_terms(self) -> dict[str, int]:
        """The terms that are lags of the left-hand side, with their lag."""
        from .estimation import Equation
        from .estimation.lag_search import _lag_text

        out = {}
        for k in range(1, 49):
            expr = Equation(f"{self.lhs} ~ {_lag_text(self.lhs, k)}").terms[0].label
            if expr in self.terms:
                out[expr] = k
        return out

    def with_lags(self, p: int) -> _Parts:
        from .estimation.lag_search import _lag_text

        own = self.lag_terms()
        kept = [t for t in self.terms if t not in own]
        added = [_lag_text(self.lhs, k) for k in range(1, int(p) + 1)]
        from .estimation import Equation

        added = [Equation(f"{self.lhs} ~ {a}").terms[0].label for a in added]
        return replace(self, terms=tuple(added + kept))

    def deterministic(self) -> str:
        trend = "obsnum()" in self.terms
        seasonal = "seasonal()" in self.markers
        if not self.intercept:
            return "n"
        return "c" + ("t" if trend else "") + ("s" if seasonal else "")

    def with_deterministic(self, code: str) -> _Parts:
        if code not in _DETERMINISTIC:
            raise SpecificationError(f"an equation's deterministic terms are {', '.join(_DETERMINISTIC)}, not {code!r}")
        terms = [t for t in self.terms if t != "obsnum()"] + (["obsnum()"] if "t" in code else [])
        markers = [m for m in self.markers if m != "seasonal()"] + (["seasonal()"] if "s" in code else [])
        return replace(self, terms=tuple(terms), markers=tuple(markers), intercept=code != "n")


def _controls(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        from .stats.equation_tests import _split_top_level

        return tuple(t.strip() for t in _split_top_level(value.replace("+", ",")) if t.strip())
    return tuple(str(v).strip() for v in value if str(v).strip())


def _scheme(value: Any) -> Any:
    from .var import Cholesky

    if value is None or value == "":
        return Cholesky()
    if isinstance(value, str):
        return Cholesky(tuple(v.strip() for v in re.split(r"[,\s]+", value) if v.strip()))
    if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        return Cholesky(tuple(value))
    return value


def _method(kind: str, value: Any) -> Any:
    from .estimation import OLS

    if isinstance(value, str):
        key = value.strip().lower()
        if kind == "lp":
            if key not in ("hac", "white"):
                raise SpecificationError(f"a local projection's standard errors are 'hac' or 'white', not {value!r}")
            return key
        if key in ("ols", "classic", ""):
            return OLS() if kind == "equation" else None
        if kind == "equation" and key in ("white", "hac", "hc0", "hc1", "hc2", "hc3", "hc4", "hc5"):
            return OLS(cov=key)
        raise SpecificationError(f"{value!r} is not an estimator: give OLS(...), IV(...), or 'ols', 'white' or 'hac'")
    return value


def _seasonal_dummies(data: Any) -> tuple[str, ...]:
    freq = getattr(getattr(data, "time_axis", None), "freq", None) or getattr(data.frame.index, "freqstr", "")
    code = str(freq).upper()
    if code.startswith("Q"):
        return tuple(f"quarter() == {k}" for k in (2, 3, 4))
    if code.startswith("M"):
        return tuple(f"month() == {k}" for k in range(2, 13))
    raise SpecificationError("seasonal dummies in a VAR need quarterly or monthly data")


@dataclass(frozen=True)
class _Variant:
    """One specification: what is fitted, and how."""

    kind: str
    spec: Any
    span: Any
    method: Any
    identification: Any
    lag_rule: str | None = None  # an equation's lags chosen by a criterion: "aic", "bic"
    max_lags: int = 8
    fit_spec: Any = None  # a fitted base's specification: its row condition and weights are kept in every variant


def _apply(base: _Base, settings: Sequence[tuple[str, Any]], data: Any) -> _Variant:
    v = _Variant(base.kind, base.spec, base.span, base.method, base.identification, None, base.max_lags, base.fit_spec)
    for dim, value in settings:
        v = _apply_one(v, dim, value, data)
    return v


def _apply_one(v: _Variant, dim: str, value: Any, data: Any) -> _Variant:
    kind, spec = v.kind, v.spec
    if dim == "sample":
        return replace(v, span=None if value is None else tuple(value))
    if dim == "lags":
        if kind == "equation":
            if isinstance(value, str):
                if value not in ("aic", "bic", "hq"):
                    raise SpecificationError(f"an equation's lags are a number or 'aic', 'bic', 'hq', not {value!r}")
                return replace(v, lag_rule=value)
            return replace(v, spec=replace(spec, text=_Parts.of(spec).with_lags(int(value)).text()), lag_rule=None)
        if kind == "lp" and isinstance(value, str):
            raise SpecificationError("a local projection's lags are a number")
        return replace(v, spec=replace(spec, lags=value if isinstance(value, str) else int(value)))
    if dim == "deterministic":
        if kind == "equation":
            return replace(v, spec=replace(spec, text=_Parts.of(spec).with_deterministic(str(value)).text()))
        if kind == "var":
            code = str(value)
            if code not in _DETERMINISTIC:
                raise SpecificationError(f"a VAR's deterministic terms are {', '.join(_DETERMINISTIC)}, not {code!r}")
            dummies = _seasonal_dummies(data) if "s" in code else ()
            exog = tuple(e for e in spec.exog if not re.fullmatch(r"(quarter|month)\(\) == \d+", e)) + dummies
            return replace(v, spec=replace(spec, trend=code.replace("s", "") or "c", exog=exog))
        if kind == "vecm":
            if isinstance(value, Mapping):
                return replace(v, spec=replace(spec, **dict(value)))
            return replace(v, spec=replace(spec, deterministic=str(value)))
        raise SpecificationError("a local projection's deterministic terms are its constant: vary its controls instead")
    if dim == "rank":
        if kind != "vecm":
            raise SpecificationError("the cointegration rank is a VECM's")
        return replace(v, spec=replace(spec, rank=value if isinstance(value, str) else int(value)))
    if dim == "identification":
        if kind not in ("var", "vecm"):
            raise SpecificationError("identification is a VAR's or VECM's")
        return replace(v, identification=_scheme(value))
    if dim == "controls":
        extra = _controls(value)
        if kind == "equation":
            parts = _Parts.of(spec)
            return replace(v, spec=replace(spec, text=replace(parts, terms=parts.terms + tuple(e for e in extra if e not in parts.terms)).text()))
        if kind == "lp":
            return replace(v, spec=replace(spec, controls=tuple(spec.controls) + extra))
        return replace(v, spec=replace(spec, exog=tuple(spec.exog) + extra))
    if dim == "method":
        method = _method(kind, value)
        if kind == "lp":
            return replace(v, spec=replace(spec, cov=method))
        if kind == "vecm":
            raise SpecificationError("a VECM is estimated by Johansen's maximum likelihood only")
        return replace(v, method=method)
    names = [f.name for f in fields(spec) if f.init]
    if dim not in names:
        raise SpecificationError(f"{dim!r} is not a dimension to vary: use {', '.join(DIMENSIONS)} or a field of the "
                                 f"{type(spec).__name__} ({', '.join(names)})")
    return replace(v, spec=replace(spec, **{dim: value}))


def _fit(v: _Variant, data: Any) -> Any:
    if v.kind == "equation":
        spec = v.spec
        if v.lag_rule:
            parts = _Parts.of(spec)
            stripped = replace(spec, text=replace(parts, terms=tuple(t for t in parts.terms if t not in parts.lag_terms())).text())
            keep = v.fit_spec  # a fitted base's row condition and weights choose the lags too, as they fit the variant
            spec = stripped.select_lags(data, max_lags=v.max_lags, span=v.span, method=v.method,
                                        where=getattr(keep, "where", None), weights=getattr(keep, "weights", None)).equation(v.lag_rule)
        if v.fit_spec is not None:  # the fitted base's row condition and weights, with this variant's changes
            return v.fit_spec.refit(data, span=v.span or (None, None), model=spec, method=v.method)
        return spec.fit(data, span=v.span, method=v.method)
    if v.kind == "var":
        if v.fit_spec is not None:
            fit = v.fit_spec.refit(data, span=v.span or (None, None), model=v.spec, method=v.method)
        else:
            fit = v.spec.fit(data, span=v.span, method=v.method)
        return fit.identify(v.identification) if v.identification is not None else fit
    if v.kind == "vecm":
        spec = v.spec
        if isinstance(spec.lags, str):
            spec = replace(spec, lags=int(spec.select_order(data, max_lags=v.max_lags, span=v.span).best[spec.lags]))
        fit = spec.fit(data, span=v.span)
        return fit.identify(v.identification) if v.identification is not None else fit
    return v.spec.fit(data, span=v.span)


# --- labels -----------------------------------------------------------------------------------------------


def _label(dim: str, value: Any, base: _Base) -> str:
    if dim == "sample":
        if value is None:
            return "all"
        a, b = (None if x is None or str(x) == "" else str(x) for x in tuple(value))
        return "all" if a is None and b is None else f"{a or 'start'}–{b or 'end'}"
    if dim == "identification":
        scheme = _scheme(value)
        from .var import Cholesky

        if isinstance(scheme, Cholesky):
            return "Cholesky: " + ", ".join(scheme.order or tuple(base.spec.variables))
        from .var import _scheme_label

        return _scheme_label(scheme)
    if dim == "controls":
        extra = _controls(value)
        return " + ".join(extra) if extra else "none"
    if dim == "method":
        m = _method(base.kind, value) if isinstance(value, str) else value
        if m is None:
            return "OLS"
        if isinstance(m, str):
            return m
        name = type(m).__name__
        cov = getattr(m, "cov", "classic")
        if name == "IV":
            return f"IV ({', '.join(m.endog)} by {', '.join(m.instruments)})" + (f", {cov}" if cov != "classic" else "")
        return name + (f" ({cov})" if cov not in ("classic", None) else "")
    if dim == "deterministic" and isinstance(value, Mapping):
        return ", ".join(f"{k}={v}" for k, v in value.items())
    return str(value)


def _base_value(dim: str, base: _Base) -> Any:
    spec = base.spec
    if dim == "sample":
        return base.span
    if dim == "lags":
        if base.kind == "equation":
            own = _Parts.of(spec).lag_terms()
            return max(own.values()) if own else 0
        return spec.lags
    if dim == "deterministic":
        return {"equation": lambda: _Parts.of(spec).deterministic(), "var": lambda: spec.trend + ("s" if any(
            re.fullmatch(r"(quarter|month)\(\) == \d+", e) for e in spec.exog) else ""),
            "vecm": lambda: spec.deterministic}.get(base.kind, lambda: "c")()
    if dim == "rank":
        return getattr(spec, "rank", None)
    if dim == "identification":
        return base.identification
    if dim == "controls":
        return ()
    if dim == "method":
        if base.kind == "lp":
            return spec.cov
        from .estimation import OLS

        return base.method if base.method is not None else (OLS() if base.kind == "equation" else None)
    return getattr(spec, dim, None)


# --- one specification ------------------------------------------------------------------------------------


def _z(alpha: float) -> float:
    from scipy import stats

    return float(stats.norm.ppf(1 - alpha / 2))


def _evaluate(q: Any, fit: Any, kind: str, data: Any) -> dict[str, Any]:
    """{"value", "se", "lower", "upper", "index"}: numbers, or arrays along ``index`` for a path."""
    nan = float("nan")
    if callable(q) and not isinstance(q, (EstimateOf, ResponseAt, LongRunEffect, ForecastAt)):
        out = q(fit)
        if isinstance(out, Mapping):
            return {"value": out.get("value", out.get("estimate")), "se": out.get("se", nan), "lower": out.get("lower", nan),
                    "upper": out.get("upper", nan), "index": out.get("index")}
        if isinstance(out, pd.Series):
            return {"value": out.to_numpy(float), "se": np.full(len(out), nan), "lower": np.full(len(out), nan),
                    "upper": np.full(len(out), nan), "index": list(out.index)}
        if isinstance(out, tuple):
            value, se, *bounds = (*out, nan, nan)[:4]
            return {"value": float(value), "se": float(se), "lower": float(bounds[0]), "upper": float(bounds[1]), "index": None}
        return {"value": float(out), "se": nan, "lower": nan, "upper": nan, "index": None}
    if isinstance(q, EstimateOf):
        if kind == "lp":
            raise SpecificationError("a local projection's quantity is its response: irf(horizon=...)")
        p = getattr(fit, "params", None)
        if p is None:
            raise SpecificationError(f"a {type(fit).__name__} has no coefficients by name: give a function of the fit")
        names = list(p.names)
        if q.name not in names:
            raise NotFoundError(f"no coefficient {q.name!r}; the coefficients are {', '.join(names[:20])}")
        i = names.index(q.name)
        return {"value": float(p.values[i]), "se": float(p.se[i]), "lower": nan, "upper": nan, "index": None}
    if isinstance(q, ResponseAt):
        return _response(q, fit, kind)
    if isinstance(q, LongRunEffect):
        return _long_run(q, fit, kind)
    if isinstance(q, ForecastAt):
        return _forecast(q, fit, kind, data)
    raise SpecificationError(f"unknown quantity {q!r}")


def _response(q: ResponseAt, fit: Any, kind: str) -> dict[str, Any]:
    if kind == "lp":
        spec = fit.spec
        if (q.shock and q.shock != spec.shock) or (q.response and q.response != spec.response):
            raise SpecificationError(f"this local projection is the response of {spec.response} to {spec.shock}")
        frame = fit.irf
        if "response" not in frame:
            raise SpecificationError("a state-dependent local projection has two responses: give a function of the fit")
        series = frame["response"].cumsum() if q.cumulative else frame["response"]
        se = frame["se"] if not q.cumulative else pd.Series(np.nan, index=frame.index)
        if q.horizon is not None:
            if q.horizon not in frame.index:
                raise NotFoundError(f"no horizon {q.horizon}: the projection runs to {int(frame.index[-1])}")
            return {"value": float(series.loc[q.horizon]), "se": float(se.loc[q.horizon]), "lower": float("nan"), "upper": float("nan"),
                    "index": None}
        return {"value": series.to_numpy(float), "se": se.to_numpy(float), "lower": np.full(len(frame), np.nan),
                "upper": np.full(len(frame), np.nan), "index": list(frame.index)}
    if not q.shock or not q.response:
        raise SpecificationError("name the shock and the response: irf('r', 'y', horizon=8) is the response of y to a shock to r")
    periods = int(q.horizon if q.horizon is not None else (q.periods or 20))
    resp = fit.irf(periods, cumulative=q.cumulative, draws=int(q.draws), seed=int(q.seed))
    if q.response not in list(resp.responses):
        raise NotFoundError(f"no response {q.response!r}; the variables are {', '.join(resp.responses)}")
    names = _shock_names(q.shock)
    shock = next((n for n in names if n in list(resp.shocks)), None)
    if shock is None:
        raise NotFoundError(f"no shock {' or '.join(map(repr, names))}; the shocks are {', '.join(resp.shocks)}")
    i, k = list(resp.responses).index(q.response), list(resp.shocks).index(shock)
    value = resp.values[:, i, k]
    lower = resp.lower[:, i, k] if resp.lower is not None else np.full(len(value), np.nan)
    upper = resp.upper[:, i, k] if resp.upper is not None else np.full(len(value), np.nan)
    se = np.full(len(value), np.nan)
    if q.horizon is not None:
        h = int(q.horizon)
        return {"value": float(value[h]), "se": float("nan"), "lower": float(lower[h]), "upper": float(upper[h]), "index": None,
                "coverage": resp.coverage}
    return {"value": np.asarray(value, float), "se": se, "lower": np.asarray(lower, float), "upper": np.asarray(upper, float),
            "index": list(range(len(value))), "coverage": resp.coverage}


def _shock_names(shock: Any) -> list[str]:
    """A shock's names: one, or several separated by "|" ("r|monetary"), the first the fit has being used, so that a
    Cholesky shock and a sign-restricted one can be compared."""
    return [n.strip() for n in str(shock).split("|") if n.strip()]


def _long_run(q: LongRunEffect, fit: Any, kind: str) -> dict[str, Any]:
    nan = float("nan")
    if kind == "equation":
        from .estimation import Equation
        from .estimation.lag_search import _lag_text

        p = fit.params
        names = list(p.names)
        parts = _Parts.of(fit.equation)
        own = [names.index(t) for t in parts.lag_terms() if t in names]
        lags = {q.variable} | {Equation(f"{parts.lhs} ~ {_lag_text(q.variable, k)}").terms[0].label for k in range(1, 49)}
        mine = [i for i, n in enumerate(names) if n in lags]
        if not mine:
            raise NotFoundError(f"no coefficient on {q.variable!r} or its lags among {', '.join(names)}")
        num, den = float(np.sum(p.values[mine])), 1.0 - float(np.sum(p.values[own])) if own else 1.0
        g = np.zeros(len(names))
        g[mine] = 1 / den
        g[own] = num / den**2
        se = float(np.sqrt(g @ np.asarray(p.cov) @ g)) if p.cov is not None else nan
        return {"value": num / den, "se": se, "lower": nan, "upper": nan, "index": None}
    if kind in ("var", "vecm"):
        if not q.shock:
            raise SpecificationError("a VAR's long-run effect is a response: long_run('y', shock='r')")
        resp = fit.irf(400, draws=0, cumulative=kind == "var") if kind == "vecm" else None
        variables = list(fit.variables)
        shocks = list(fit.shocks) if hasattr(fit, "shocks") else variables
        if q.variable not in variables or q.shock not in shocks:
            raise NotFoundError(f"the variables are {', '.join(variables)}; the shocks {', '.join(shocks)}")
        i, k = variables.index(q.variable), shocks.index(q.shock)
        if kind == "var":
            total = np.linalg.solve(np.eye(len(variables)) - fit.coefs.sum(axis=0), fit.impact())
            return {"value": float(total[i, k]), "se": nan, "lower": nan, "upper": nan, "index": None}
        return {"value": float(resp.values[-1, i, k]), "se": nan, "lower": nan, "upper": nan, "index": None}
    raise SpecificationError("a local projection's long-run effect: use irf(horizon=...) at a long horizon, or cumulative=True")


def _forecast(q: ForecastAt, fit: Any, kind: str, data: Any) -> dict[str, Any]:
    nan = float("nan")
    if kind == "lp":
        raise SpecificationError("local projections do not forecast")
    start = q.start
    if start is None:
        start = str(pd.Period(fit.provenance.sample[1]) + 1)
    at = pd.Period(q.at)
    if kind == "equation":
        if q.variable and q.variable not in (fit.dependent, fit.equation.text.split("~", 1)[0].strip()):
            raise SpecificationError(f"this equation forecasts {fit.dependent}, not {q.variable}")
        frame = fit.forecast(data, (start, q.at), dynamic=q.dynamic).frame
        if at not in frame.index:
            raise NotFoundError(f"no forecast at {q.at}: the data need the periods {start} to {q.at}")
        row = frame.loc[at]
        return {"value": float(row["forecast"]), "se": float(row.get("se", nan)), "lower": float(row.get("lower", nan)),
                "upper": float(row.get("upper", nan)), "index": None}
    frame = fit.forecast(data, (start, q.at)).frame
    if q.variable not in frame:
        raise NotFoundError(f"no forecast of {q.variable!r}")
    row = frame.loc[at]
    get = lambda suffix: float(row[f"{q.variable}_{suffix}"]) if f"{q.variable}_{suffix}" in frame else nan  # noqa: E731
    return {"value": float(row[q.variable]), "se": get("se"), "lower": get("lower"), "upper": get("upper"), "index": None}


def _ic(fit: Any, kind: str) -> dict[str, float]:
    stats = dict(getattr(fit, "stats", {}) or {})
    out = {k: float(stats[k]) for k in ("aic", "bic") if k in stats}
    if kind == "vecm" and "loglike" in stats:
        r = fit.results
        K, rank = len(fit.variables), int(fit.rank)
        k = K * rank + (K - rank) * rank + np.asarray(r.gamma).size
        for name in ("det_coef", "det_coef_coint"):
            try:
                k += np.asarray(getattr(r, name)).size
            except Exception:  # noqa: BLE001 - statsmodels leaves some out for some cases
                pass
        T = float(r.nobs)
        llf = float(np.real(r.llf))
        out = {"aic": (-2 * llf + 2 * k) / T, "bic": (-2 * llf + np.log(T) * k) / T}
    return out


def _diagnostics(fit: Any, kind: str, level: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        if kind == "equation":
            out["autocorrelation p"] = float(fit.test("breusch_godfrey").p_value)
        elif kind in ("var", "vecm"):
            out["autocorrelation p"] = float(fit.test("portmanteau").p_value)
    except Exception:  # noqa: BLE001 - a diagnostic that cannot run is left out
        pass
    if kind == "var":
        try:
            out["stable"] = bool(fit.is_stable)
        except Exception:  # noqa: BLE001
            pass
    if out:
        ok = all((v >= level) if k.endswith(" p") else bool(v) for k, v in out.items() if not (isinstance(v, float) and np.isnan(v)))
        out["diagnostics"] = "pass" if ok else "fail"
    return out


def _run_one(base: _Base, data: Any, settings: tuple[tuple[str, Any], ...], quantity: Any, level: float, keep: bool) -> dict[str, Any]:
    from ._capture import capture

    with capture():  # warnings of each fit stay with it, not on the console a hundred times
        variant = _apply(base, settings, data)
        fit = _fit(variant, data)
        value = _evaluate(quantity, fit, base.kind, data)
        out = {**value, "ic": _ic(fit, base.kind), "diagnostics": _diagnostics(fit, base.kind, level)}
    prov = getattr(fit, "provenance", None)
    out["nobs"] = int(getattr(prov, "nobs", 0) or 0) if prov is not None else 0
    out["sample used"] = "–".join(map(str, prov.sample)) if prov is not None and prov.sample else ""
    if keep:
        out["fit"] = fit
    return out


def _guarded(base: _Base, data: Any, settings: tuple, quantity: Any, level: float, keep: bool) -> tuple[Any, str | None]:
    try:
        return _run_one(base, data, settings, quantity, level, keep), None
    except Exception as exc:  # noqa: BLE001 - one failed specification must not stop the others
        return None, f"{type(exc).__name__}: {exc}"


def _run_all(args: list[tuple], workers: int | None) -> list[tuple[Any, str | None]]:
    if workers and workers > 1 and len(args) > 1:
        from ._processes import run_in_processes

        out = run_in_processes([(_guarded, a) for a in args], int(workers), what="specification")
        if out is not None:
            return out
    from .progress import report
    from .threads import blas_threads

    runs = []
    with blas_threads():
        for k, a in enumerate(args):
            report(k / len(args), f"specification {k + 1} of {len(args)}")
            runs.append(_guarded(*a))
    return runs


# --- the results ------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class SpecificationResults:
    """Every specification's estimate of one quantity, side by side: see the module docstring.

    ``settings`` holds each specification's choice in each dimension (as labels), ``estimates`` its estimate (a row per
    specification; a column per horizon for a path), with ``se``, ``lower`` and ``upper`` (NaN where the fit gives
    none), ``ic`` its information criteria and ``checks`` its diagnostics. ``base`` is the base specification's row,
    ``errors`` the error of each run that failed (None where it ran)."""

    kind: str
    quantity: str
    dimensions: tuple[str, ...]
    settings: pd.DataFrame
    estimates: np.ndarray
    se: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    ic: pd.DataFrame
    checks: pd.DataFrame
    errors: tuple[str | None, ...]
    base: int | None = None
    alpha: float = 0.05
    criterion: str = "bic"
    horizons: tuple[Any, ...] = ()  # for a path: the horizons (columns of estimates)
    nobs: tuple[int, ...] = ()
    samples: tuple[str, ...] = ()
    fits: tuple[Any, ...] = ()  # with keep_fits=True: each specification's fit (None where it failed)
    diagnostics_alpha: float = 0.05  # the diagnostics' level
    choices: Mapping[str, tuple[Any, ...]] = field(default_factory=dict)  # each dimension's choices as given
    provenance: Any = field(default=None, repr=False)  # the base specification's data and sample, with the grid under its method (pymetrix.metadata.Provenance)

    level = deprecated_alias("diagnostics_alpha", "level", since="0.1.0a23", why="level is its old name")

    def __setstate__(self, state: dict[str, Any]) -> None:  # pickled (in a project's cache) before the rename
        for old, new in {"level": "diagnostics_alpha"}.items():
            if old in state:
                state[new] = state.pop(old)
        self.__dict__.update(state)

    def __len__(self) -> int:
        return len(self.settings)

    @property
    def is_path(self) -> bool:
        return self.estimates.ndim == 2

    @property
    def ok(self) -> np.ndarray:
        """Which specifications ran."""
        return np.array([e is None for e in self.errors])

    @property
    def best(self) -> int | None:
        """The row of the specification with the smallest information criterion (``criterion``) among those that ran;
        marked in the tables and the curve, as one specification among the others, not as the answer."""
        if self.criterion not in self.ic or not self.ok.any():
            return None
        values = self.ic[self.criterion].to_numpy(float).copy()
        values[~self.ok] = np.nan
        return None if np.all(np.isnan(values)) else int(np.nanargmin(values))

    def _h(self, horizon: Any) -> int:
        if not self.is_path:
            if horizon is not None:
                raise SpecificationError("the quantity is a single number: no horizon to choose")
            return -1
        if horizon is None:
            row = self.base if self.base is not None and self.ok[self.base] else int(np.flatnonzero(self.ok)[0])
            return int(np.nanargmax(np.abs(self.estimates[row])))
        if horizon not in self.horizons:
            raise NotFoundError(f"no horizon {horizon!r}; the horizons are {self.horizons[0]} to {self.horizons[-1]}")
        return list(self.horizons).index(horizon)

    def values(self, horizon: Any = None) -> pd.DataFrame:
        """Each specification's estimate, standard error and interval (at ``horizon`` for a path: by default the
        horizon where the base's response is largest in size)."""
        if self.is_path:
            j = self._h(horizon)
            est, se, lo, hi = (a[:, j] for a in (self.estimates, self.se, self.lower, self.upper))
        else:
            est, se, lo, hi = self.estimates, self.se, self.lower, self.upper
        frame = pd.DataFrame({"estimate": est, "se": se, "lower": lo, "upper": hi}, index=self.settings.index)
        frame["significant"] = [bool(lo_ > 0 or hi_ < 0) if np.isfinite(lo_) and np.isfinite(hi_) else np.nan
                                for lo_, hi_ in zip(lo, hi)]
        return frame

    def frame(self, horizon: Any = None) -> pd.DataFrame:
        """The settings, the estimate, its standard error, interval and significance, the information criteria, the
        diagnostics, the observations, which row is the base and which has the smallest criterion, and any error."""
        out = pd.concat([self.settings, self.values(horizon), self.ic, self.checks], axis=1)
        out["nobs"] = list(self.nobs) if self.nobs else np.nan
        out["base"] = ["base" if i == self.base else "" for i in range(len(self))]
        best = self.best
        out[f"lowest {self.criterion.upper()}"] = ["yes" if i == best else "" for i in range(len(self))]
        out["error"] = [e or "" for e in self.errors]
        return out

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.frame()

    def _what(self, horizon: Any = None) -> str:
        return self.quantity + (f" (horizon {self.horizons[self._h(horizon)]})" if self.is_path else "")

    def table(self, horizon: Any = None) -> Table:
        """Every specification, a row each: see ``frame``."""
        level = f"{100 * (1 - self.alpha):g}%"
        notes = [f"{len(self)} specifications of the {self.kind if self.kind != 'lp' else 'local projection'}; "
                 f"{int((~self.ok).sum())} failed" if not self.ok.all() else f"{len(self)} specifications",
                 f"Intervals: {level}; significant: the interval excludes zero.",
                 f"Information criteria as each model reports them (a VAR's and VECM's per observation, an equation's in "
                 f"total); compare them only between specifications of the same variables on "
                 f"the same sample. The lowest {self.criterion.upper()} is marked, as one specification among the others.",
                 f"Diagnostics at the {self.diagnostics_alpha:g} level: autocorrelation (Breusch-Godfrey for an equation, the portmanteau "
                 f"test for a VAR or VECM) and, for a VAR, stability."]
        return Table.from_frame(self.frame(horizon), title=f"Specification sensitivity: {self._what(horizon)}", notes=notes)

    # robustness

    def robustness(self, horizon: Any = None) -> dict[str, Any]:
        """The numbers of ``summary``: the share of the specifications that ran with the base's sign (the median's,
        without a base), the share significant, the median, range, and the base's and lowest-criterion estimates."""
        v = self.values(horizon)[self.ok]
        est = v["estimate"].to_numpy(float)
        est = est[np.isfinite(est)]
        if not len(est):
            raise SpecificationError("no specification ran: see the errors in table()")
        base = float(self.values(horizon)["estimate"].iloc[self.base]) if self.base is not None and self.ok[self.base] else np.nan
        sign = np.sign(base) if np.isfinite(base) and base != 0 else np.sign(np.median(est))
        sig = v["significant"].dropna()
        best = self.best
        return {"specifications": int(len(self)), "ran": int(self.ok.sum()), "failed": int((~self.ok).sum()),
                "base": base, "same sign": float(np.mean(np.sign(est) == sign)),
                "significant": float(sig.astype(bool).mean()) if len(sig) else np.nan,
                "significant, same sign": float(np.mean([bool(s) and np.sign(e) == sign for s, e in
                                                         zip(v["significant"], v["estimate"]) if s == s])) if len(sig) else np.nan,
                "median": float(np.median(est)), "mean": float(np.mean(est)), "min": float(est.min()), "max": float(est.max()),
                "lowest criterion": float(self.values(horizon)["estimate"].iloc[best]) if best is not None else np.nan}

    def summary(self, horizon: Any = None) -> Table:
        """How robust the estimate is: the share of specifications with the base's sign, the share significant, the
        median and range, and the dimension that moves it most."""
        r = self.robustness(horizon)
        shares = self.dimension_shares(horizon)
        top = shares.index[0] if len(shares) else ""
        rows = [["specifications run", f"{r['ran']} of {r['specifications']}"],
                ["base estimate", r["base"]],
                ["share with the base's sign" if np.isfinite(r["base"]) else "share with the median's sign", r["same sign"]],
                [f"share significant at {self.alpha:g}", r["significant"]],
                ["share significant with that sign", r["significant, same sign"]],
                ["median", r["median"]], ["mean", r["mean"]], ["smallest", r["min"]], ["largest", r["max"]],
                [f"lowest {self.criterion.upper()} specification's estimate", r["lowest criterion"]]]
        if top:
            rows.append(["dimension that moves it most", f"{top} ({100 * shares.iloc[0]:.0f}% of the variance)"])
        notes = [f"{self._what(horizon)}, across {r['ran']} specifications that ran."]
        if r["failed"]:
            notes.append(f"{r['failed']} specifications failed: their errors are in table().")
        return Table(["value"], [[v] for _, v in rows], index=[k for k, _ in rows], title="Robustness of the estimate",
                     notes=notes, index_name="")

    def dimension_shares(self, horizon: Any = None) -> pd.Series:
        """Each dimension's share of the variance of the estimates: the variance of the means by its choices over the
        total (eta squared), largest first. In a full grid of main effects they add up to one; less, by the interactions."""
        v = self.values(horizon)["estimate"][self.ok]
        v = v[np.isfinite(v.to_numpy(float))]
        total = float(np.var(v.to_numpy(float)))
        out = {}
        for dim in self.dimensions:
            groups = self.settings.loc[v.index, dim]
            means = v.groupby(groups).transform("mean")
            out[dim] = float(np.var(means.to_numpy(float))) / total if total > 0 else 0.0
        return pd.Series(out, name="share of variance").sort_values(ascending=False)

    def by_dimension(self, horizon: Any = None) -> Table:
        """For each dimension and choice: the number of specifications, the mean, median and range of the estimate,
        the share significant; and each dimension's share of the variance of the estimates."""
        v = self.values(horizon)[self.ok]
        shares = self.dimension_shares(horizon)
        rows, index = [], []
        for dim in self.dimensions:
            groups = self.settings.loc[v.index, dim]
            for choice in dict.fromkeys(self.settings[dim]):
                part = v[groups == choice]
                est = part["estimate"].to_numpy(float)
                sig = part["significant"].dropna()
                rows.append([dim, choice, len(part), float(np.mean(est)) if len(est) else np.nan,
                             float(np.median(est)) if len(est) else np.nan, float(np.min(est)) if len(est) else np.nan,
                             float(np.max(est)) if len(est) else np.nan,
                             float(sig.astype(bool).mean()) if len(sig) else np.nan, shares.get(dim, np.nan)])
                index.append(f"{dim}: {choice}")
        return Table(["dimension", "choice", "specifications", "mean", "median", "smallest", "largest", "share significant",
                      "dimension's share of variance"], rows, index=index, index_name="",
                     title=f"The estimate by choice: {self._what(horizon)}",
                     notes=["The dimension's share of variance: the variance of the means by its choices over the variance of "
                            "all the estimates. The largest moves the estimate most."])

    # figures

    def curve(self, horizon: Any = None) -> Any:
        """The specification curve (Simonsohn, Simmons and Nelson 2020): the estimates sorted by size with their
        intervals, the base and the lowest-criterion specification marked; below, which choice each one uses."""
        from .figures import Band, Figure, Line, Panel, Rule

        v = self.values(horizon)
        keep = [i for i in range(len(self)) if self.ok[i] and np.isfinite(v["estimate"].iloc[i])]
        if not keep:
            raise SpecificationError("no specification ran: nothing to draw")
        order = sorted(keep, key=lambda i: float(v["estimate"].iloc[i]))
        rank = pd.Index(range(1, len(order) + 1), name="specification")
        est = pd.Series([float(v["estimate"].iloc[i]) for i in order], index=rank)
        lo = pd.Series([float(v["lower"].iloc[i]) for i in order], index=rank)
        hi = pd.Series([float(v["upper"].iloc[i]) for i in order], index=rank)
        level = f"{100 * (1 - self.alpha):g}% interval"
        layers: list[Any] = []
        if np.isfinite(lo).any():
            layers.append(Band(lo, hi, level, color="#0072B2"))
        layers += [Line(est, "estimate", color="#0072B2", style="o", width=1.0), Rule(0.0, style="--")]
        position = {i: k + 1 for k, i in enumerate(order)}
        if self.base is not None and self.base in position:
            layers.append(Line(est.loc[[position[self.base]]], "base", color="#D55E00", style="D", width=1.0))
        best = self.best
        if best is not None and best in position:
            layers.append(Line(est.loc[[position[best]]], f"lowest {self.criterion.upper()}", color="#009E73", style="*", width=1.0))
        top = Panel(tuple(layers), title=self._what(horizon), ylabel="estimate", xlabel="")
        marks, ticks, names, y = [], [], [], 0
        for dim in reversed(self.dimensions):
            for choice in reversed(list(dict.fromkeys(self.settings[dim]))):
                used = [position[i] for i in order if self.settings[dim].iloc[i] == choice]
                if used:
                    marks.append(Line(pd.Series(float(y), index=pd.Index(used, name="specification")), "", color="#333333",
                                      style="s", width=1.0))
                ticks.append(float(y))
                names.append(f"{dim}: {choice}")
                y += 1
        bottom = Panel(tuple(marks), title="choices", xlabel="specifications, by estimate", legend=False)
        fig = Figure((top, bottom), title="Specification curve", height=max(5.5, 3.5 + 0.22 * len(names)),
                     footnote=f"{len(order)} specifications that ran" + (f"; {len(self) - len(order)} failed" if len(order) < len(self) else ""))
        span = (0.5, len(order) + 0.5)
        return (fig.set(ax=0, xlim=span).set(ax=1, xlim=span, ylim=(-0.5, y - 0.5), yticks=ticks, yticklabels=names))

    def fan(self) -> Any:
        """For a path (an impulse response): every specification's path in grey, the base's highlighted, the
        lowest-criterion one dashed, and the range across the specifications shaded."""
        from .figures import Band, Figure, Line, Panel, Rule

        if not self.is_path:
            raise SpecificationError("fan() draws paths: give the quantity as a whole response, irf(shock, response) without horizon")
        index = pd.Index(list(self.horizons), name="horizon")
        rows = [i for i in range(len(self)) if self.ok[i]]
        if not rows:
            raise SpecificationError("no specification ran: nothing to draw")
        paths = self.estimates[rows]
        layers: list[Any] = [Band(pd.Series(np.nanmin(paths, axis=0), index=index), pd.Series(np.nanmax(paths, axis=0), index=index),
                                  "range across specifications", color="#999999", alpha=0.18)]
        layers += [Line(pd.Series(self.estimates[i], index=index), "", color="#BBBBBB", width=0.7) for i in rows]
        best = self.best
        if best is not None:
            layers.append(Line(pd.Series(self.estimates[best], index=index), f"lowest {self.criterion.upper()}", color="#009E73", style="--", width=1.8))
        if self.base is not None and self.ok[self.base]:
            layers.append(Line(pd.Series(self.estimates[self.base], index=index), "base", color="#D55E00", width=2.2))
        layers.append(Rule(0.0, style="--"))
        return Figure((Panel(tuple(layers), title=self.quantity, ylabel="response", xlabel="horizon"),),
                      title="Paths across specifications", footnote=f"{len(rows)} specifications")

    def plot(self, horizon: Any = None) -> Any:
        """The specification curve (at ``horizon`` for a path)."""
        return self.curve(horizon)

    def __repr__(self) -> str:
        return f"<SpecificationResults: {self.quantity}, {len(self)} specifications over {', '.join(self.dimensions)}>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


SpecificationResults.__init__ = renamed_arguments(level="diagnostics_alpha")(SpecificationResults.__init__)  # type: ignore[method-assign]


# --- the grid ---------------------------------------------------------------------------------------------


def _dimension(name: str) -> str:
    return _ALIASES.get(str(name), str(name))


def _expand(dim: str, values: Any, base: _Base, base_fit: Any) -> list[Any]:
    if dim == "sample" and isinstance(values, Windows):
        values = [values]
    if isinstance(values, (str, int, float)) or values is None or is_dataclass(values) and not isinstance(values, type):
        values = [values]
    out: list[Any] = []
    for v in values:
        if dim == "sample" and isinstance(v, Windows):
            prov = getattr(base_fit, "provenance", None)
            if prov is None or not prov.sample:
                raise SpecificationError("windows need the base's sample: fit the base first")
            out += v.spans(prov.sample)
        elif dim == "sample" and v is not None and isinstance(v, (list, tuple)) and len(v) == 2:
            out.append(tuple(None if x is None or str(x) == "" else str(x) for x in v))
        else:
            out.append(v)
    if not out:
        raise SpecificationError(f"no choices for {dim}")
    return out


@maturity("experimental")
@renamed_arguments(level="diagnostics_alpha")
@api("pymetrix:specification_grid", version=2)
def specification_grid(base: Any, data: Any, vary: Mapping[str, Any] | None = None, quantity: Any = None,
                       specifications: Sequence[Mapping[str, Any]] | None = None, span: Any = None, method: Any = None,
                       alpha: float = 0.05, criterion: Literal["bic", "aic"] = "bic", diagnostics_alpha: float = 0.05, max_lags: int = 8,
                       workers: int | None = None, keep_fits: bool = False) -> SpecificationResults:
    """Fit ``base`` again for every combination of the choices in ``vary`` (lags, samples, deterministic terms, ranks,
    identifications, controls, estimators) and compare one quantity across the fits: see ``pymetrix.sensitivity``.

    ``vary`` maps each dimension to its choices (every combination is run) or ``specifications`` lists them, each a
    dict of choices. ``span`` and ``method``: the base's sample and estimator, when ``base`` is not fitted. ``alpha``:
    the intervals' level (1 - alpha); ``criterion``: the information criterion marked; ``diagnostics_alpha``: the diagnostics'
    level; ``max_lags``: the largest lag a criterion searches. ``workers=n``: in ``n`` processes. ``keep_fits``: keep
    each fit (``fits``)."""
    q = _quantity(quantity)
    if not 0 < float(alpha) < 1:
        raise SpecificationError(f"alpha is between 0 and 1, e.g. 0.05 for 95% intervals; got {alpha!r}")
    if criterion not in ("bic", "aic"):
        raise SpecificationError(f"the criterion is 'bic' or 'aic', not {criterion!r}")
    b = _base(base, span, method, int(max_lags))
    if b.kind == "lp" and isinstance(q, ResponseAt):  # a local projection's response and shock are its own
        q = replace(q, shock=q.shock or b.spec.shock, response=q.response or b.spec.response)
    base_run, base_error = _guarded(b, data, (), q, float(diagnostics_alpha), True)
    if base_error:
        raise SpecificationError(f"the base specification does not run: {base_error}")
    base_fit = base_run.pop("fit")
    if specifications is not None and vary:
        raise SpecificationError("give the dimensions to vary (vary=) or a list of specifications (specifications=), not both")
    if specifications is not None:
        dims = list(dict.fromkeys(_dimension(k) for s in specifications for k in s))
        cells = []
        for s in specifications:
            given = {_dimension(k): v for k, v in s.items()}
            cells.append(tuple((d, _expand(d, [given[d]], b, base_fit)[0] if d in given else _base_value(d, b)) for d in dims))
        choices = {d: tuple(dict.fromkeys(c[i][1] if not isinstance(c[i][1], (list, dict)) else repr(c[i][1]) for c in cells))
                   for i, d in enumerate(dims)}
    else:
        if not vary:
            raise SpecificationError("give the dimensions to vary, e.g. vary={'lags': [1, 2, 4], 'sample': [...]}")
        dims = [_dimension(k) for k in vary]
        if len(set(dims)) != len(dims):
            raise SpecificationError("a dimension is given twice")
        lists = [_expand(d, vals, b, base_fit) for d, vals in zip(dims, vary.values())]
        cells = [tuple(zip(dims, combo)) for combo in itertools.product(*lists)]
        choices = {d: tuple(v if not isinstance(v, (list, dict)) else repr(v) for v in vals) for d, vals in zip(dims, lists)}
    if len(cells) > _MAX_SPECIFICATIONS:
        raise SpecificationError(f"{len(cells)} specifications: more than {_MAX_SPECIFICATIONS}; vary fewer dimensions or choices")
    for d in dims:  # a dimension the model does not have fails now, once, not in every specification
        allowed = _APPLIES.get(d)
        if allowed is not None and b.kind not in allowed:
            raise SpecificationError(f"{d} cannot be varied for a {_NAMES[b.kind]}: it applies to {', '.join(_NAMES[k] for k in allowed)}")
        if d not in DIMENSIONS and d not in [f.name for f in fields(b.spec) if f.init]:
            _apply_one(_Variant(b.kind, b.spec, None, None, None), d, None, data)
    labels = [tuple(_label(d, v, b) for d, v in cell) for cell in cells]
    base_labels = tuple(_label(d, _base_value(d, b), b) for d in dims)
    base_row = next((i for i, lab in enumerate(labels) if lab == base_labels), None)
    runs = _run_all([(b, data, cell, q, float(diagnostics_alpha), bool(keep_fits)) for cell in cells], workers)
    if base_row is None:  # the base is not in the grid: it is shown beside the others
        cells.append(tuple((d, _base_value(d, b)) for d in dims))
        labels.append(base_labels)
        runs.append((base_run if not keep_fits else {**base_run, "fit": base_fit}, None))
        base_row = len(cells) - 1
    out = _results(b, q, dims, labels, runs, base_row, float(alpha), criterion, float(diagnostics_alpha), choices)
    from ._capture import derived_provenance
    from ._serial import to_jsonable

    prov = derived_provenance(getattr(base_fit, "provenance", None), grid={
        "type": "specification grid (multiverse)", "quantity": out.quantity, "dimensions": list(dims),
        "choices": {d: [str(v) for v in vals] for d, vals in choices.items()}, "specifications": len(cells),
        "failed": sum(e is not None for e in out.errors), "criterion": criterion, "coverage": 1 - float(alpha),
        "note": "data, sample and method are the base specification's; each specification's sample is in the results"})
    if prov is not None:
        prov = replace(prov, spec={**dict(prov.spec), "grid": to_jsonable({"vary": {d: list(c) for d, c in choices.items()}})})
    return replace(out, provenance=prov)


def _results(b: _Base, q: Any, dims: list[str], labels: list[tuple[str, ...]], runs: list[tuple[Any, str | None]], base_row: int | None,
             alpha: float, criterion: str, level: float, choices: Mapping[str, Any]) -> SpecificationResults:
    n = len(runs)
    first = next((r for r, e in runs if e is None), None)
    path = first is not None and np.ndim(first["value"]) == 1
    horizons: tuple[Any, ...] = tuple(first["index"]) if path and first.get("index") is not None else ()
    width = len(horizons) if path else 0
    shape = (n, width) if path else (n,)
    est, se, lo, hi = (np.full(shape, np.nan) for _ in range(4))
    z = _z(alpha)
    ic_rows, check_rows, errors, nobs, samples, fits = [], [], [], [], [], []
    for i, (r, e) in enumerate(runs):
        if e is None and path and np.ndim(r["value"]) != 1:
            e = "the quantity is a number here but a path in the others"
        if e is None and path and len(r["value"]) != width:
            e = f"the path has {len(r['value'])} horizons, the others {width}"
        errors.append(e)
        if e is not None:
            ic_rows.append({})
            check_rows.append({})
            nobs.append(0)
            samples.append("")
            fits.append(None)
            continue
        v, s = np.asarray(r["value"], float), np.asarray(r["se"], float)
        low, up = np.asarray(r["lower"], float), np.asarray(r["upper"], float)
        given = np.isfinite(low) & np.isfinite(up)
        low = np.where(given, low, v - z * s)
        up = np.where(given, up, v + z * s)
        est[i], se[i], lo[i], hi[i] = v, s, low, up
        ic_rows.append(r["ic"])
        check_rows.append(r["diagnostics"])
        nobs.append(int(r["nobs"]))
        samples.append(r["sample used"])
        fits.append(r.get("fit"))
    index = pd.RangeIndex(1, n + 1, name="specification")
    settings = pd.DataFrame(labels, columns=dims, index=index) if dims else pd.DataFrame(index=index)
    ic = pd.DataFrame(ic_rows, index=index)
    checks = pd.DataFrame(check_rows, index=index)
    return SpecificationResults(b.kind, _quantity_label(q), tuple(dims), settings, est, se, lo, hi, ic, checks, tuple(errors), base_row,
                                alpha, criterion, horizons, tuple(nobs), tuple(samples), tuple(fits) if any(f is not None for f in fits) else (),
                                level, dict(choices))


renamed_call("pymetrix:specification_grid", 1, level="diagnostics_alpha")
