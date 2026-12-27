"""The ``Template`` class: a model with what it needs to be solved and taken to data (its shocks and their sizes,
measurement equations, a steady-state guess, regimes).

The templates themselves (``new_keynesian``, ``rbc``, ``gap_model``, ``qpm``, ``mvf``) are the ``pymetrix-macro``
plugin's (``pymetrix_macro.templates``, which still exports ``Template``); the class is here, in the core, because the
EViews and FRB/US readers (``pymetrix.models.eviews``) build one too (docs/design/plugin-split.md, "`pymetrix-macro`:
a staged plan", stage 1). Its methods solve and estimate through the DSGE layer, which the engine finds through the
``model_layer`` registry (``models._layer``): without the plugin they say how to install it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from .._api import api
from .._positional import positional
from ..errors import SpecificationError
from ._layer import layer
from .model import Model

if TYPE_CHECKING:
    from pymetrix_macro.measurement import MeasurementMap
else:  # the plugin's class: what the annotations below name, read as any value by the call catalogue and the codec
    MeasurementMap = Any

__all__ = ["Template"]


@dataclass(frozen=True, eq=False)
class Template:
    """A template model with what it needs to be solved and taken to data."""

    name: str
    model: Model
    shocks: tuple[str, ...]
    shock_sd: Mapping[str, float]
    measurement: MeasurementMap | None = None
    guess: Mapping[str, float] = field(default_factory=dict)
    description: str = ""
    labels: Mapping[str, str] = field(default_factory=dict)  # descriptions of variables, where given
    shock_corr: Mapping[Any, float] = field(default_factory=dict)  # correlations of the shocks, {(a, b): r}; none by default
    regimes: tuple[Any, ...] = ()  # known-date regimes (pymetrix.models.regimes), which solve, estimate and forecasts follow
    growth: bool = False  # a balanced growth path rather than a constant steady state (trending levels; pymetrix.models.growth)
    estimated: tuple[str, ...] = ()  # what estimate() frees when not told (empty: every calibrated parameter and shock size)
    sources: Mapping[str, str] = field(default_factory=dict)  # where values come from: parameter or sd_<shock> -> source

    def __post_init__(self) -> None:
        if self.labels and hasattr(self.model, "with_labels"):  # its descriptions on the model, for its solutions' charts
            object.__setattr__(self, "model", self.model.with_labels(self.labels))

    def check(self, data: Any = None, span: Any = None) -> Any:
        return self.model.check(data, span, shocks=self.shocks, steady=True, guess=dict(self.guess) or None, growth=self.growth)

    def steady_state(self) -> Any:
        """The steady state, or with ``growth`` the balanced growth path (levels in the reference period, growth rates)."""
        return self.model.steady_state(guess=dict(self.guess) or None, growth=self.growth)

    @api()
    def with_sources(self, sources: Mapping[str, str]) -> Template:
        """The template with where its values come from: a parameter's source by its name (``{"g_ss": "Bank of
        Canada, Monetary Policy Report"}``), a shock size's by ``sd_<shock>``, a measurement equation's constant by its
        name (``pi_ss``). Added to those it has; shown beside each
        value (the Parameters and Shocks views' Source column). A source says where a value comes from, not that it is
        right: the calibration is still the modeller's choice."""
        known = {*self.model.params, *(f"sd_{s}" for s in self.shocks), *(getattr(self.measurement, "params", None) or {})}
        unknown = [k for k in sources if k not in known]
        if unknown:
            raise SpecificationError(f"no parameter or shock size {', '.join(map(repr, unknown))} in {self.name}: give a "
                                     "parameter's name (or a measurement constant's), or sd_<shock> for a shock's size")
        empty = [k for k, v in sources.items() if not str(v).strip()]
        if empty:
            raise SpecificationError(f"give a source for {', '.join(empty)}")
        return replace(self, sources={**self.sources, **{k: str(v).strip() for k, v in sources.items()}})

    @api()
    def solve(self, order: int = 1) -> Any:
        """The rational-expectations solution: first order (a ``LinearSolution``), or second order with the
        template's shock sizes (a ``SecondOrderSolution``: risk corrections, quadratic terms). A first-order solution
        keeps the template's ``regimes``: its ``solve(data, span)`` follows them unless given others. ``order=3`` gives
        the third order (a ``ThirdOrderSolution``: cubic terms, risk corrections to the responses)."""
        if order == 2:
            second_order = layer("perturbation", "second_order")

            return second_order(self.model, self.shocks, self.shock_sd, steady=self.steady_state(), shock_corr=self.shock_corr or None)
        if order == 3:
            third_order = layer("third_order", "third_order")

            return third_order(self.model, self.shocks, self.shock_sd, steady=self.steady_state(), shock_corr=self.shock_corr or None)
        if order != 1:
            raise SpecificationError("order is 1, 2 or 3")
        sol = self.model.linearize(self.steady_state(), shocks=self.shocks).solve()
        return replace(sol, regimes=tuple(self.regimes)) if self.regimes else sol

    @positional(1)
    @api()
    def system(self, measurement: MeasurementMap | None = None, shock_sd: Mapping[str, float] | None = None,
               measurement_sd: Mapping[str, float] | None = None) -> Any:
        """The state-space form (a ``StateSpaceSystem``): the template's measurement equations and shock sizes unless
        others are given (``shock_sd`` overrides some or all of the template's), with its shocks' correlations."""
        m = measurement or self.measurement
        if m is None:
            raise SpecificationError(f"the {self.name} template has no measurement equations; give some")
        return self.solve().system(m, shock_sd={**self.shock_sd, **(shock_sd or {})}, measurement_sd=measurement_sd,
                                   shock_corr=self.shock_corr or None)

    @api()
    def identification(self, params: Any = None, lags: int = 4, at: Mapping[str, float] | None = None,
                       elasticity: bool = False, measurement: MeasurementMap | None = None, regimes: Any = None,
                       span: Any = None) -> Any:
        """Whether data on the template's observables could tell ``params`` apart, before any data exist: Iskrev's
        test at its calibration and shock sizes (or ``at``), as ``estimate(data, params).identification(lags, at)``
        gives at the same point. With a sample ``span``, through known-date ``regimes`` (default: the template's own)
        as ``Model.identification``. An ``Identification``."""
        if regimes is None and span is not None:
            regimes = self.regimes or None
        return self.model.identification(measurement or self.measurement, params=params, shocks=self.shocks,
                                         shock_sd=self.shock_sd, lags=lags, at=at, elasticity=elasticity, guess=dict(self.guess) or None, growth=self.growth, regimes=regimes, span=span)

    @positional(2)
    @api()
    def estimate(self, data: Any, estimate: Any = None, priors: Mapping[str, Any] | None = None, span: Any = None,
                 measurement: MeasurementMap | None = None, **kw: Any) -> Any:
        """Estimate the template's parameters and shock sizes from data (a ``FittedModel``), with its measurement
        equations and shocks; its shock sizes (and correlations, ``shock_corr``) are the starting values. Unless
        ``regimes`` are given, the template's own: those that start inside the sample are estimated with, those
        after it are kept for the fit's forecasts (``FittedModel.ahead``). Unless ``estimate`` names them, the
        parameters estimated are the template's ``estimated`` (a template that calibrates some, as ``mvf`` its
        shock sizes), or every calibrated parameter and shock size."""
        if estimate is None and self.estimated:
            estimate = list(self.estimated)
        kw.setdefault("shock_corr", dict(self.shock_corr) or None)
        kw.setdefault("growth", self.growth)
        ahead: tuple[Any, ...] = ()
        if "regimes" not in kw and self.regimes:
            kw["regimes"], ahead = _within(self.regimes, data, span)
        fit = self.model.estimate(data, measurement or self.measurement, self.shocks, self.shock_sd, estimate, priors,
                                  span=span, guess=dict(self.guess) or None, **kw)
        return replace(fit, ahead=ahead) if ahead else fit

    @api()
    def dsge_var(self, data: Any, lags: int = 4, lambda_: Any = 1.0, lambdas: Any = None, estimate: Any = None,
                 priors: Mapping[str, Any] | None = None, span: Any = None, measurement: MeasurementMap | None = None,
                 **kw: Any) -> Any:
        """A DSGE-VAR(lambda) with the template's measurement equations, shocks and shock sizes (a ``FittedDSGEVAR``):
        ``Model.dsge_var``; see ``pymetrix.models.dsge_var``."""
        kw.setdefault("shock_corr", dict(self.shock_corr) or None)
        return self.model.dsge_var(data, measurement or self.measurement, lags=lags, lambda_=lambda_, lambdas=lambdas, shocks=self.shocks, shock_sd=self.shock_sd,
                                   estimate=estimate, priors=priors, span=span, guess=dict(self.guess) or None, **kw)

    def __repr__(self) -> str:
        return f"<Template {self.name}: {len(self.model.endogenous)} equations, shocks {', '.join(self.shocks)}>"


# public as pymetrix.extension.regimes_within (provisional: may change in a minor version)
def _within(regimes: Any, data: Any, span: Any) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """The regimes that start by the sample's last period (estimated with), and those after it (for forecasts)."""
    import pandas as pd

    _period = layer("regimes", "_period")

    index = data.frame.index[data.sample_mask(span)]
    index = index if isinstance(index, pd.PeriodIndex) else pd.PeriodIndex(index)
    last = index[-1]
    inside = tuple(r for r in regimes if _period(r.start, index.freq, "the regime start") <= last)
    return inside, tuple(r for r in regimes if r not in inside)
