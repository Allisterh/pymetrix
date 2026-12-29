"""Dialog for data contributions: Model > Analysis > Data contributions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

from pymetrix.extension import Command, Widget, command

from .model_dsge import _TUNE_SD_HELP, _TUNE_SOURCE_HELP, _TUNES_HELP, _tune_arguments, _tune_problems

if TYPE_CHECKING:
    from pymetrix.commands import Session


@command(menu="Model/Data contributions...", id="pymetrix:data_contributions")
@dataclass(frozen=True)
class DataContributions(Command):
    """Split a model's Kalman-smoothed variables into what each observed series contributed (and each tune, and the
    starting point), and, with a horizon, the forecast from the end of the data too: what moved the output gap, the
    GDP release or inflation? The parts add up exactly to the smoothed path and the forecast.

    The model is an estimated one (at its estimates, on the data it was estimated on unless Data names newer data),
    or one with its parameters as given: a model in state-space form (Model > Analysis > State-space form) or a
    template (its own state-space form), with the data to filter. Tunes are judgement on the model's variables, as in
    Model > Analysis > Kalman filter; each tuned variable's tunes are one part, named "<variable> (tune)".

    The smoothed estimates are linear in the data, so each observed series' contribution is well defined: it is how
    far the estimate moves when that series is observed rather than set to what the model expects with no news. A
    large contribution from one series means the model's reading of an unobserved variable such as the output gap
    leans on it, so revisions to that series, or doubts about its measurement, carry over directly. The split
    depends on the model and on which values are missing, and says nothing about causes in the economy: it
    attributes the estimate, not the variable itself. Pass newer data to see how a new release moved the estimate.

    A variable observed without measurement error is known exactly, so its smoothed value comes from its own series
    alone and the other series contribute nothing to it in the sample (they can to its forecast, through the other
    states). In the New Keynesian template, inflation and the policy rate are observed this way, so their smoothed
    values are all "infl" and all "rate", and output, observed through its growth, leans almost entirely on
    "growth". The other series share the work only when the measurement equations have errors.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("forward-looking-models", "state-space")

    source: Annotated[str, Widget("object", source="FittedModel,StateSpaceSystem,Template",
                                  help="an estimated model (Model > Estimate model), a model in state-space form or a "
                                       "template, with its parameters as given")]
    horizon: Annotated[int, Widget("number", min=0, max=200, help="periods of forecast from the end of the data to decompose too; 0 = the smoothed history only")] = 0
    name: str = "contributions"
    data: Annotated[str, Widget("object", source="Dataset", empty="empty: the data the model was estimated on",
                                help="the data to filter; empty = an estimated model's own (newer data are filtered with "
                                     "the estimated model)")] = ""
    tunes: Annotated[str, Widget("text", group="Tunes", help=_TUNES_HELP)] = ""
    tune_sd: Annotated[str, Widget("text", group="Tunes", help=_TUNE_SD_HELP)] = ""
    tune_source: Annotated[str, Widget("text", group="Tunes", help=_TUNE_SOURCE_HELP)] = ""

    def _kind(self, session: Session | None) -> str:
        """"fitted", "system" or "template": what the source is (a fitted model when it cannot be told)."""
        from pymetrix.statespace import StateSpaceSystem
        from pymetrix.extension import Template

        obj = (getattr(session, "objects", None) or {}).get(self.source)
        return "system" if isinstance(obj, StateSpaceSystem) else "template" if isinstance(obj, Template) else "fitted"

    def validate(self, session: Session) -> list[str]:
        if self.source not in session.objects:
            return [f"no model named {self.source!r}"]
        if self.data and self.data not in session.objects:
            return [f"no dataset named {self.data!r}"]
        if not self.data and self._kind(session) != "fitted":
            return [f"choose the data: {self.source} is not estimated, so it has no data of its own"]
        return _tune_problems(self.tunes, self.tune_sd, self.tune_source, session)

    def to_call(self, session: Session | None = None) -> Any:
        from pymetrix.extension import Ref, method_call
        from pymetrix.statespace import StateSpaceSystem

        record = {"output": self.name, "recorded_by": self.command_id}
        tunes = _tune_arguments(self.tunes, self.tune_sd, self.tune_source)
        kind = self._kind(session)
        if kind == "fitted":
            from ..estimation import FittedModel

            extra = {"data": Ref(self.data)} if self.data else {}
            return method_call(FittedModel, "contributions", Ref(self.source), **record, horizon=self.horizon, **extra, **tunes)
        receiver: Any = Ref(self.source)
        if kind == "template":  # qpm.system().contributions(...): the template's own state-space form
            receiver = method_call(type(session[self.source]), "system", receiver)
        return method_call(StateSpaceSystem, "contributions", receiver, **record, data=Ref(self.data), horizon=self.horizon,
                           **tunes)

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()
