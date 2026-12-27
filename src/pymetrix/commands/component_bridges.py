"""Dialogs for component bridges (GDPNow style), in Estimate → Mixed frequency: the aggregate nowcast built from its
components' models (pymetrix.ComponentBridge) and its nowcast with each component's contribution
(FittedComponentBridge.nowcast_components)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from .nowcast import _datasets
from .nowcast_tools import _call, _quarter_errors, _Runs, _series_errors
from .registry import Command, Widget, command

if TYPE_CHECKING:
    from .session import Session

_TOPICS: tuple[str, ...] = ("component-bridges", "nowcasting-models", "nowcasting")
_MODEL_KINDS = "FittedBridge,FittedMIDAS,FittedDynamicFactor,FittedQuantileBridge,FittedTargetedPredictors"


def _pairs(text: str) -> dict[str, str]:
    """``"gc: c_bridge; gi: i_bridge"`` (or with = and commas) -> {"gc": "c_bridge", "gi": "i_bridge"}."""
    out = {}
    for part in [p for p in text.replace(",", ";").split(";") if p.strip()]:
        key, sep, value = part.replace("=", ":").partition(":")
        out[key.strip()] = value.strip() if sep else ""
    return out


def _pair_errors(text: str, what: str, example: str) -> list[str]:
    errors = []
    for part in [p for p in text.replace(",", ";").split(";") if p.strip()]:
        key, sep, value = (p.strip() for p in part.replace("=", ":").partition(":"))
        if not sep or not key or not value or " " in value:
            errors.append(f"write each {what} as component: name, e.g. {example}; not {part.strip()!r}")
    return errors


@command(menu="Estimate/Component bridge (GDPNow style)...")
@dataclass(frozen=True)
class FitComponentBridge(_Runs, Command):
    """Nowcast an aggregate such as GDP from its components, each with its own model on its own monthly indicators,
    aggregated as the national accounts do (the Atlanta Fed's GDPNow builds GDP this way).

    Fit a model for each component first (a bridge equation, MIDAS regression, dynamic factor model, quantile bridge
    or targeted predictors, each nowcasting the component's quarterly growth rate), then name them here as
    component: model, e.g. gc: c_bridge; gi: i_bridge; gg: g_bridge. Each model's specification is estimated again on
    the data given. Levels names each component's nominal level series (component: series), whose shares in the
    previous quarter weight the components.

    Aggregate by nominal shares (the shares times the components' growth, added up) or by chained contributions (the
    BEA's Fisher index and its contributions to growth, with each component's price index if Deflators are given);
    the contributions always add up to the aggregate. Growth says how the components' series are growth rates:
    log (400*dlog(c)) or percent (400*(c/c[-1]-1)), times the Scale. The band combines the components' standard
    errors with the correlation of their errors, estimated from the models' residuals or assumed. Next ▸ Component
    nowcast gives each component's nowcast, share and contribution; Next ▸ Nowcast backtest and Track a nowcast
    evaluate the aggregate and split each day's change by component.
    """

    maturity: ClassVar[str] = "beta"
    topics: ClassVar[tuple[str, ...]] = _TOPICS
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "each component's model, level series and error standard deviation"),
        ("Correlation", "the correlation of the components' errors"),
    )

    components: Annotated[str, Widget("text", help="each component's growth series and its fitted model, e.g. gc: c_bridge; gi: i_bridge; "
                                                   "gg: g_bridge")]
    levels: Annotated[str, Widget("text", help="each component's nominal level series in the quarterly data, e.g. gc: c; gi: i; gg: g")]
    low: Annotated[str, Widget("object", source="Dataset", help="the quarterly data: the components' growth series and levels")]
    high: Annotated[str, Widget("object", source="Dataset", help="the monthly indicators of every component's model")] = "data"
    aggregation: Annotated[Literal["shares", "chained"], Widget("choice", help="shares: the previous quarter's nominal shares times "
                                                                               "the components' growth; chained: the BEA's Fisher "
                                                                               "contributions")] = "shares"
    growth: Annotated[Literal["log", "percent"], Widget("choice", help="how the components' series are growth rates: log "
                                                                      "(400*dlog(c)) or percent (400*(c/c[-1]-1))")] = "log"
    name: str = "component_bridge"
    aggregate: Annotated[str, Widget("text", advanced=True, help="the aggregate's name in the results, e.g. gy; empty = aggregate")] = ""
    deflators: Annotated[str, Widget("text", advanced=True, show_if=("aggregation", ("chained",)),
                                     help="each component's price index series, e.g. gc: pc; gi: pi; gg: pg; empty = relative "
                                          "prices constant")] = ""
    scale: Annotated[float, Widget("number", min=1, max=1200, step=100, advanced=True,
                                   help="the growth rates' scale: 400 for annualised quarterly percentages, 100 for quarterly")] = 400.0
    correlation: Annotated[Literal["residuals", "assumed"], Widget("choice", advanced=True,
                                                                   help="the correlation of the components' errors, for the band: "
                                                                        "estimated from the models' residuals, or assumed")] = "residuals"
    common: Annotated[float, Widget("number", min=-0.99, max=0.99, step=0.1, advanced=True, show_if=("correlation", ("assumed",)),
                                    help="the correlation assumed between every pair of components' errors")] = 0.0

    def _spec(self) -> Any:
        from ..codec import Ref
        from ..nowcast_components import ComponentBridge

        more: dict[str, Any] = {}
        if self.aggregation != "shares":
            more["aggregation"] = self.aggregation
        if self.deflators.strip() and self.aggregation == "chained":
            more["deflators"] = _pairs(self.deflators)
        if self.growth != "log":
            more["growth"] = self.growth
        if float(self.scale) != 400.0:
            more["scale"] = float(self.scale)
        if self.correlation == "assumed":
            more["correlation"] = float(self.common)
        if self.aggregate.strip():
            more["name"] = self.aggregate.strip()
        models = {c: Ref(m) for c, m in _pairs(self.components).items()}
        return ComponentBridge(models, _pairs(self.levels), **more)

    def validate(self, session: Session) -> list[str]:
        from ..errors import SpecificationError
        from ..midas import FittedMIDAS
        from ..nowcast import Bridge, DynamicFactor, FittedBridge, FittedDynamicFactor
        from ..nowcast_quantile import FittedQuantileBridge, QuantileBridge
        from ..nowcast_targeted import FittedTargetedPredictors, TargetedPredictors

        errors = _datasets(session, self.low, self.high) if self.low else ["choose the quarterly data, with the components' series"]
        if not self.components.strip():
            return ["name each component and its model, e.g. gc: c_bridge; gi: i_bridge"]
        errors += _pair_errors(self.components, "component", "gc: c_bridge")
        errors += _pair_errors(self.levels, "level", "gc: c") if self.levels.strip() else ["name each component's level series, e.g. gc: c"]
        if self.aggregation == "chained" and self.deflators.strip():
            errors += _pair_errors(self.deflators, "deflator", "gc: pc")
        if errors:
            return errors
        kinds = (FittedBridge, FittedMIDAS, FittedDynamicFactor, FittedQuantileBridge, FittedTargetedPredictors, Bridge, DynamicFactor,
                 QuantileBridge, TargetedPredictors)
        models = _pairs(self.components)
        for c, m in models.items():
            obj = session.objects.get(m)
            if obj is None:
                errors.append(f"no model named {m!r}")
            elif not isinstance(obj, kinds):
                errors.append(f"{m} is not a nowcasting model (a bridge equation, MIDAS, dynamic factor model, quantile bridge or "
                              "targeted predictors)")
        levels = _pairs(self.levels)
        deflators = _pairs(self.deflators) if self.aggregation == "chained" and self.deflators.strip() else {}
        for what, given in (("levels", levels), ("deflators", deflators)):
            if given and set(given) != set(models):
                errors.append(f"give {what} for the same components as the models ({', '.join(models)})")
        errors += _series_errors(session, self.low, [*models, *levels.values(), *deflators.values()])
        if errors:
            return list(dict.fromkeys(errors))
        try:
            from ..nowcast_components import ComponentBridge

            ComponentBridge({c: session.objects[m] for c, m in models.items()}, levels, aggregation=self.aggregation,
                            deflators=deflators or None, growth=self.growth, scale=float(self.scale), correlation=float(self.common) if self.correlation == "assumed" else "residuals")
        except SpecificationError as exc:
            errors.append(str(exc))
        return errors

    def to_call(self) -> Any:
        from ..codec import Ref

        return _call("pymetrix:component_bridge.fit", self._spec(), output=self.name, recorded_by=self.command_id, low=Ref(self.low),
                     high=Ref(self.high))


@command(menu="Estimate/Component nowcast...")
@dataclass(frozen=True)
class NowcastComponents(_Runs, Command):
    """The aggregate's nowcast from a component bridge, with each component's nowcast, share and contribution to
    growth, and the aggregate's band.

    Give the data as known on the day (Data → Real-time data → Data as known on a day…): each component is
    nowcast by its own model for the quarters after its last figure, through the indicators' latest quarter (or
    Through); a component already published enters with its figure. A quarter whose previous quarter's levels are not
    yet out has its shares rolled forward by the components' nowcasts. The contributions add up to the aggregate; the
    Graph shows them as stacked bars with the aggregate as a line.
    """

    maturity: ClassVar[str] = "beta"
    topics: ClassVar[tuple[str, ...]] = _TOPICS
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "each quarter's components: growth, standard error, share and contribution; the aggregate and its interval"),
        ("Graph", "the contributions as stacked bars, the aggregate as a line"),
    )

    model: Annotated[str, Widget("object", source="FittedComponentBridge", help="a fitted component bridge")]
    low: Annotated[str, Widget("object", source="Dataset", help="the quarterly data, as known on the day")]
    high: Annotated[str, Widget("object", source="Dataset", help="the monthly indicators, as known on the day")] = "data"
    name: str = "component_nowcast"
    coverage: Annotated[float, Widget("number", min=0.5, max=0.99, step=0.05, help="the aggregate's interval, e.g. 0.9 for 90%")] = 0.9
    through: Annotated[str, Widget("period", advanced=True, help="nowcast through this quarter, e.g. 2025Q2; empty = the quarter of the "
                                                                 "latest month")] = ""

    def validate(self, session: Session) -> list[str]:
        from ..nowcast_components import FittedComponentBridge

        if not isinstance(session.objects.get(self.model), FittedComponentBridge):
            return [f"{self.model or 'the model'} is not a fitted component bridge (Estimate → Mixed frequency → Component bridge)"]
        errors = _datasets(session, self.low, self.high) + _quarter_errors(self.through, "through")
        if not 0 < float(self.coverage) < 1:
            errors.append("the interval's coverage is between 0 and 1, e.g. 0.9")
        return errors

    def to_call(self) -> Any:
        from ..codec import Ref

        extra: dict[str, Any] = {}
        if float(self.coverage) != 0.9:
            extra["coverage"] = float(self.coverage)
        return _call("pymetrix:fitted_component_bridge.nowcast_components", Ref(self.model), output=self.name, recorded_by=self.command_id,
                     low=Ref(self.low), high=Ref(self.high), through=self.through.strip() or None, **extra)
