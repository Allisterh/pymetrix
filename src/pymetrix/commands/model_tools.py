"""Dialogs for models: Model > Shock decomposition, Model > Import > FRB/US XML file and EViews state-space object and
Model > Add factors. (Export model and Optimal control are in the pymetrix-macro plugin.)"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from .registry import Command, Widget, command
from .._positional import positional

if TYPE_CHECKING:
    from .session import Session

# the objects a backward-looking model is built from: equations (fitted or not), or a model already built or read
MODEL_PARTS = "FittedEquation,Equation,Model,EViewsXmlModel"


def _names(text: str) -> list[str]:
    return [s.strip() for s in text.split(",") if s.strip()]


# public as pymetrix.extension.dialog_model (provisional: may change in a minor version)
def _model(equations: str, params: str) -> Any:
    """The model of the equations a dialog names, with parameter values typed in it (``Model([fc, fi], params=...)``)."""
    from .builtin import _model_fields

    return _model_fields(equations, params)


# public as pymetrix.extension.dialog_missing (provisional: may change in a minor version)
def _missing(session: Session, *names: str) -> list[str]:
    """A dialog's problems: "no object named ..." for each name given that the session does not have."""
    return [f"no object named {n!r}" for n in names if n and n not in session.objects]


@positional()
@command(menu="Model/Shock decomposition...")
@dataclass(frozen=True)
class ShockDecomposition(Command):
    """Split an estimated model's Kalman-smoothed history into the contributions of each shock and of the starting
    point: which shocks drove output, inflation or the policy rate in each period? The parts add up exactly to the
    smoothed path (in deviations from the steady state).

    Start (first period) counts the first period's state, its shocks included, as the starting point; Start
    (presample) takes the first period as the state before the sample and decomposes from the next, so that period's
    shocks go to the shocks. Early in the sample the starting point carries much of the movement, as in a VAR's
    historical decomposition; read the decomposition from a few years in.

    A model estimated with the OccBin filter (Model > Estimate model, Advanced, OccBin) is decomposed along its
    OccBin-smoothed path, with the regimes held at the smoothed ones: the binding constraints' constants (a rate held
    at its floor) are a part of their own, and the parts still add up. OccBin decompositions start from the first
    period. A model estimated with known-date regimes is decomposed through the regimes' time-varying rules, their
    constants a part of their own ("regimes"). With correlated shocks, the parts are of the shocks orthogonalised by
    Cholesky in the model's order, as impulse responses are.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("forward-looking-models", "state-space")

    source: Annotated[str, Widget("object", source="FittedModel", help="an estimated model (Model > Estimate model)")]
    start: Annotated[Literal["first", "presample"], Widget("choice", help="first: the first period's state is the starting point; "
                                                                           "presample: decompose from the second period, the first "
                                                                           "period's shocks going to the shocks")] = "first"
    name: str = "shock_decomposition"
    occbin: Annotated[bool | None, Widget("choice", advanced=True,
                                          help="decompose the OccBin-smoothed path, regimes held at the smoothed ones; "
                                               "empty = when the model was estimated with the OccBin filter")] = None

    def validate(self, session: Session) -> list[str]:
        if self.source not in session.objects:
            return [f"no estimated model named {self.source!r}"]
        fit = session[self.source]
        occbin = self.occbin
        if occbin is None:
            method = fit.provenance.method if getattr(fit, "provenance", None) else {}
            occbin = str(method.get("filter", "")).startswith("OccBin")
        if occbin and self.start != "first":
            return ["OccBin decompositions start from the first period's state: choose start first"]
        return []

    def to_call(self, session: Session) -> Any:
        from ..calls import method_call
        from ..codec import Ref

        return method_call(type(session[self.source]), "decompose", Ref(self.source), output=self.name, recorded_by=self.command_id,
                           start=self.start, occbin=self.occbin)

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        args = ([f"start={self.start!r}"] if self.start != "first" else []) + ([f"occbin={self.occbin!r}"] if self.occbin is not None else [])
        return f"{self.name} = {self.source}.decompose({', '.join(args)})"



@positional()
@command(menu="Model/Import FRB/US XML file...")
@dataclass(frozen=True)
class ImportFRBUS(Command):
    """Read an XML model file in the format of the Federal Reserve's FRB/US package (mods/model.xml): its equations,
    coefficients and each variable's kind, sector, definition and stochastic type, as a model ready to solve.

    The equations are EViews's, read by the EViews reader; coefficients such as y_x(1) become parameters y_x_1.
    Variables with model-consistent-expectations versions use the standard (VAR-expectations) equations unless MCE
    names their groups (e.g. mcap, mcwp) or is all. The result lists the variables; solve it with Model > Solution >
    Solve model (its name among the equations), make it track the data with Model > Solution > Add factors, and
    control it with Model > Policy > Optimal control. The package itself is the Fed's and is not shipped with pymetrix.
    """
    maturity: ClassVar[str] = "experimental"

    topics: ClassVar[tuple[str, ...]] = ("model-solution",)

    path: Annotated[str, Widget("file", source="XML model files (*.xml);;All files (*)", help="the model file, e.g. mods/model.xml of the FRB/US package")]
    mce: Annotated[str, Widget("text", help="model-consistent expectations: all, or the groups to use them for, e.g. mcap, mcwp; "
                                            "empty = VAR expectations throughout")] = ""
    name: str = "frbus"

    def _mce(self) -> bool | list[str]:
        text = self.mce.strip()
        if text.lower() in ("all", "true", "yes"):
            return True
        return _names(text) or False

    def to_call(self) -> Any:
        from ..calls import make_call

        return make_call("pymetrix:read_eviews_xml", output=self.name, recorded_by=self.command_id, path=self.path,
                         mce=self._mce(), name=None)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Model/Import EViews state-space object...", id="pymetrix:import_eviews_sspace")
@dataclass(frozen=True)
class ImportEViewsStateSpace(Command):
    """Read an EViews state-space object (sspace: @signal, @state, @ename, @evar; bare lines or after ss.append) as a
    state-space model ready to estimate with Estimate > Time series > State space.

    Signals become measurement equations (terms in data series moved to the left, the observed side), states
    transition equations, and an error's variance written as a coefficient squared (c(2)^2) the shock's standard
    deviation, the parameter c_2. Coefficients c(i) become parameters c_i, with starting values from c(i) = ... lines
    or given here. What does not map is refused with its line and column: covariances of errors, variances not of
    that form, terms mixing data and states, data in state equations, and EViews's programming language.
    """
    maturity: ClassVar[str] = "experimental"

    topics: ClassVar[tuple[str, ...]] = ("state-space",)

    path: Annotated[str, Widget("file", source="EViews programs (*.prg);;All files (*)", help="a .prg holding the sspace object's lines")]
    params: Annotated[str, Widget("text", help="starting values, e.g. c_1=0.3, c_2=0.8 (or c(1)=0.3), over the file's")] = ""
    name: str = "sspace"

    def _params(self) -> dict[str, float] | None:
        import re

        from .builtin import _calibration

        text = re.sub(r"\b([A-Za-z_]\w*)\(\s*(\d+)\s*\)", r"\1_\2", self.params)  # c(1)=0.3 -> c_1=0.3
        return _calibration(text) or None

    def validate(self, session: Session) -> list[str]:
        try:
            self._params()
        except ValueError as exc:
            return [str(exc)]
        return []

    def to_call(self) -> Any:
        from ..calls import make_call

        return make_call("pymetrix:read_eviews_sspace", output=self.name, recorded_by=self.command_id, source=self.path,
                         params=self._params())

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Model/Add factors...")
@dataclass(frozen=True)
class AddFactors(Command):
    """Tracking add factors: each equation's residual at the data in each period of a span, as EViews's addinit sets
    them. Solved with them (Model > Solution > Solve model, Scenario, Add factors) the model reproduces the data
    exactly, under any solver, so a scenario's other changes read as deviations from that baseline.

    Over a projection's span (a baseline such as the Fed's LONGBASE), the add factors make the model track it; over a
    historical span, they are the equations' historical errors, by period, which a stochastic simulation can resample
    (Model > Solution > Solve model, Advanced, Error draws: The data's residuals). Every variable of the model needs
    values in the span; an equation's add factor is missing where its lags reach before the data.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("model-solution",)

    equations: Annotated[str, Widget("object", source=MODEL_PARTS, multiple=True,
                                     help="the model: fitted equations and identities, or a model read (FRB/US XML)")]
    data: Annotated[str, Widget("object", source="Dataset", help="the data to track: every variable of the model")] = "data"
    start: Annotated[str, Widget("period", group="Span", help="the first period; empty = from where they can be computed")] = ""
    end: Annotated[str, Widget("period", group="Span", help="the last period; empty = to the end of the data")] = ""
    name: str = "add_factors"
    params: Annotated[str, Widget("text", advanced=True, help="values for the parameters of equations not estimated, e.g. b=0.99")] = ""

    def validate(self, session: Session) -> list[str]:
        if not _names(self.equations):
            return ["choose the model's equations"]
        return _missing(session, *_names(self.equations), self.data)

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        span = (self.start or None, self.end or None) if self.start or self.end else None
        return make_call("pymetrix:model.add_factors", _model(self.equations, self.params), output=self.name,
                         recorded_by=self.command_id, data=Ref(self.data), span=span)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


def __getattr__(name: str) -> Any:  # Export model and Optimal control moved to pymetrix-macro: the old path still works
    if name in ("ExportModel", "OptimalControlCommand"):
        from .. import _macro

        return _macro.name_in(_macro.DIALOG_NAMES, __name__, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
