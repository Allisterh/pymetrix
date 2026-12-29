"""Dialogs for forward-looking (DSGE) models in the Model menu: Calibrate model, Import Dynare and IRIS files, Rational
expectations, Template model, State-space form, Kalman filter, Estimate model, Estimate DSGE-VAR, Metropolis-Hastings,
Sequential Monte Carlo, Identification, Export model and Optimal control.

They were in ``commands.builtin`` and ``commands.model_tools`` until 0.1.0a25 and keep their command IDs, menus and
migrations; they are kept apart from the dialogs that serve the equation-system engine (Solve model, Forecast from
estimated model, Check model, Define equation), which stay there, so they can move to the ``pymetrix-macro`` plugin
(docs/design/plugin-split.md, stage 1, item 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, Literal

from pymetrix.errors import SpecificationError
from pymetrix.extension import (dialog_values as _calibration, dialog_assignments as _assignments,
                                dialog_model_fields as _model_fields, dialog_names as _names,
                                dialog_priors as _priors, dialog_prior_specs as _prior_specs,
                                dialog_regime_problems as _regime_problems, dialog_span as _span,
                                dialog_bounds as _bounds)
from pymetrix.extension import MODEL_PARTS, dialog_missing as _missing, dialog_model as _model
from pymetrix.extension import Command, Widget, command, migration
from pymetrix.commands import Session


@command(menu="Model/Calibrate model...", id="pymetrix:calibrate")
@dataclass(frozen=True)
class Calibrate(Command):
    """Choose parameters so that the model's steady state hits targets: levels, ratios or spreads of its variables.

    Give one target for each free parameter, e.g. targets "k/y = 10; c/y = 0.75" with free parameters "beta, delta".
    Tick growth for a trending model (the targets then apply on its balanced growth path). The result holds the model
    with the parameters found, its steady state, and each target with the value reached.

    Calibration makes the model match the chosen long-run facts exactly; it does not test them, and it says nothing
    about the model's dynamics. Pick targets that each free parameter clearly drives (the capital-output ratio for
    the depreciation rate, say): targets that depend on the same combination of parameters cannot be met
    separately, and the search fails. Only calibrated parameters can be free; estimated coefficients stay as they
    are.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("forward-looking-models", "model-solution")

    equations: Annotated[str, Widget("object", source="FittedEquation,Equation", multiple=True,
                                     help="the model's equations and identities; their calibrated parameters can be free")]
    targets: Annotated[str, Widget("text", help="expressions of the variables and their values, separated by ; e.g. k/y = 10; c/y = 0.75")]
    free: Annotated[str, Widget("text", help="one parameter for each target, e.g. beta, delta")]
    params: Annotated[str, Widget("text", help="values of the model's parameters, e.g. alpha=0.33, beta=0.99, delta=0.025")] = ""
    growth: Annotated[bool, Widget("checkbox", help="a trending model: targets on its balanced growth path")] = False
    name: str = "calibration"

    def _targets(self) -> dict[str, float]:
        out = {}
        for part in [p.strip() for p in self.targets.replace("\n", ";").split(";") if p.strip()]:
            expr, eq, value = part.rpartition("=")
            if not eq or not expr.strip():
                raise SpecificationError(f"write each target as expression = value, not {part!r}")
            out[expr.strip()] = float(value)
        return out

    def validate(self, session: Session) -> list[str]:
        try:
            targets = self._targets()
        except ValueError as exc:
            return [str(exc)]
        if len(targets) != len(_names(self.free)):
            return [f"{len(targets)} targets but {len(_names(self.free))} free parameters: give one parameter for each target"]
        return []

    def to_call(self) -> Any:
        from pymetrix.extension import make_call

        return make_call("pymetrix:model.calibrate", _model_fields(self.equations, self.params), output=self.name, recorded_by=self.command_id,
                         targets=self._targets(), free=_names(self.free), growth=self.growth)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Model/Import Dynare file...", id="pymetrix:import_dynare")
@dataclass(frozen=True)
class ImportDynare(Command):
    """Read a Dynare model file (.mod): its variables, parameters and values, model equations, steady-state guesses
    and shock standard deviations, as a PyMetrix model ready to solve.

    Commands in the file (steady, stoch_simul...) are listed, not run. Use Rational expectations to solve the model,
    or the imported object's solve() in code. Variables declared predetermined_variables have their timing shifted as
    Dynare does (k read as k(-1), k(+1) as k). Deterministic shocks (periods and values in the shocks block) are kept as
    the model's shock schedule: its scenario() in code, solved by its perfect_foresight(). What the import cannot carry
    over (mshocks, endval, learnt_in, a clause it cannot read) is listed with the commands as not imported, and in
    Problems.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("forward-looking-models",)

    path: Annotated[str, Widget("file", source="Dynare files (*.mod);;All files (*)", help="the Dynare .mod file; its commands (steady, stoch_simul...) are listed, not run")]
    name: str = "dynare"

    def to_call(self) -> Any:
        from pymetrix.extension import make_call

        return make_call("pymetrix:read_mod", output=self.name, recorded_by=self.command_id, source=self.path)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Model/Import IRIS file...", id="pymetrix:import_iris")
@dataclass(frozen=True)
class ImportIris(Command):
    """Read an IRIS model file (.model): transition and measurement variables, shocks, parameters and their
    values, transition and measurement equations, log variables and !for loops, as a template model.

    Parameter values missing from the file (IRIS usually sets them in code) are given here. Shock sizes come from
    the std_ parameters. Measurement shocks become measurement errors. Solve, check and take the result to data like
    any template: Model > Analysis > State-space form, Model > Analysis > Kalman filter.
    """
    maturity: ClassVar[str] = "experimental"

    topics: ClassVar[tuple[str, ...]] = ("forward-looking-models",)

    path: Annotated[str, Widget("file", source="IRIS model files (*.model);;All files (*)", help="the IRIS .model file; values IRIS sets in code go under Parameters")]
    params: Annotated[str, Widget("text", help="parameter values, e.g. rho=0.8, std_eps_y=0.5")] = ""
    name: str = "iris"
    trend_base: Annotated[str, Widget("text", advanced=True, help="the base period of !dtrends' ttrend, e.g. 2000Q1; empty = IRIS's")] = ""

    def to_call(self) -> Any:
        from pymetrix.extension import make_call

        return make_call("pymetrix:read_iris", output=self.name, recorded_by=self.command_id, source=self.path,
                         params=_calibration(self.params) or None, **({"trend_base": self.trend_base} if self.trend_base.strip() else {}))

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Model/Rational expectations...", id="pymetrix:solve_rational_expectations")
@dataclass(frozen=True)
class SolveRationalExpectations(Command):
    """Solve a forward-looking model under rational expectations, to first order.

    The model is linearised around its steady state and solved for its unique stable solution, the decision
    rules: each variable on the lagged variables and the current shocks. Shocks are exogenous variables of the
    model (zero in the steady state, usually). The Blanchard-Kahn conditions are checked: the dialog reports
    when there is no stable solution or more than one. The result gives impulse responses, stochastic
    simulations, and the Kalman filter for estimating unobserved variables from data.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("forward-looking-models",)

    equations: Annotated[str, Widget("object", source="FittedEquation,Equation,Template,DynareModel", multiple=True,
                                     help="fitted or calibrated equations and identities, or a template or Dynare model "
                                          "(solved with its own shocks and parameters)")]
    shocks: Annotated[str, Widget("text", help="exogenous variables that are shocks, e.g. ey, epi, ei (equations only: a "
                                               "template or Dynare model has its own)")] = ""
    params: Annotated[str, Widget("text", help="values for the parameters of equations not estimated, e.g. b=0.99, k=0.1")] = ""
    name: str = "re"
    steady_state: Annotated[str, Widget("text", advanced=True, help="values of other exogenous variables in the steady state, e.g. pistar=2")] = ""
    guess: Annotated[str, Widget("text", advanced=True, help="starting values for finding the steady state, e.g. y=1, c=0.8")] = ""

    def _whole_model(self, session: Session | None = None) -> tuple[str, str] | None:
        """(name, "template" or "dynare_model") when a template or Dynare model is chosen, as ``to_call`` needs."""
        objects = getattr(session, "objects", None) or {}
        for n in _names(self.equations):
            kind = type(objects.get(n)).__name__ if n in objects else ""
            if kind in ("Template", "DynareModel"):
                return n, "template" if kind == "Template" else "dynare_model"
        return None

    def validate(self, session: Session) -> list[str]:
        missing = [n for n in _names(self.equations) if n not in session.objects]
        if missing:
            return [f"no equation named {n!r}" for n in missing]
        whole = self._whole_model(session)
        if whole is not None:  # a template or Dynare model: solved as it is
            if len(_names(self.equations)) > 1:
                return [f"{whole[0]} is a whole model: solve it on its own, without other equations"]
            extra = [label for label, value in (("Shocks", self.shocks), ("Params", self.params),
                                                ("Steady state", self.steady_state), ("Guess", self.guess)) if value.strip()]
            return [f"{whole[0]} has its own {', '.join(extra).lower()}: leave {' and '.join(extra)} empty"] if extra else []
        if not _names(self.shocks):
            return ["give at least one shock"]
        try:
            _calibration(self.params), _calibration(self.steady_state), _calibration(self.guess)
        except (ValueError, TypeError) as exc:
            return [str(exc)]
        return []

    def to_call(self, session: Session | None = None) -> Any:
        from pymetrix.extension import make_call
        from pymetrix.extension import Ref

        whole = self._whole_model(session)
        if whole is not None:  # nk = Template(...): nk.solve()
            return make_call(f"pymetrix:{whole[1]}.solve", Ref(whole[0]), output=self.name, recorded_by=self.command_id)
        linear = make_call("pymetrix:model.linearize", _model_fields(self.equations, self.params), shocks=_names(self.shocks) or (),
                           exogenous=_calibration(self.steady_state) or None, guess=_calibration(self.guess) or None)
        return make_call("pymetrix:linear_model.solve", linear, output=self.name, recorded_by=self.command_id)

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


_TEMPLATES = ("new_keynesian", "rbc", "gap_model", "qpm", "mvf", "mvf_quarterly")


@command(menu="Model/Template model...", id="pymetrix:load_template")
@dataclass(frozen=True)
class LoadTemplate(Command):
    """Load a template model: a small standard model with calibrated parameters, shocks and measurement equations.

    new_keynesian is the three-equation New Keynesian model (in Parameters, rho_d and rho_u make the demand and
    cost-push shocks AR(1) with that persistence, and observe_gap=1 observes the output gap, gap = gap_ss + y, instead
    of GDP growth); rbc the stochastic growth model; gap_model a small
    semi-structural projection model with an unobserved output gap; qpm the quarterly projection model of Berg, Karam
    and Laxton (2006) for a small open economy, with trends and levels (GDP, the CPI and the exchange rate in 100*log),
    open=0 in Parameters for the closed economy and unemployment=1 for the multivariate filter's labour block (Okun's
    law and a NAIRU, with the unemployment rate observed); mvf the multivariate filter for potential output of
    Blagrave et al. (2015), annual: real GDP (100*log), CPI inflation and the unemployment rate, with g_ss and u_ss in Parameters for
    the country's potential growth and NAIRU (inflation=0 or unemployment=0 leaves a block out; consensus=1 adds
    consensus forecasts of growth and inflation as series you supply); mvf_quarterly the quarterly multivariate filter
    of Benes et al. (2010): real GDP, core inflation, unemployment and capacity utilisation, with their priors for the
    United States (capacity=0 leaves capacity utilisation out, expectations=1 observes long-term inflation expectations
    from a series you supply, ss_prior_sd the error of their steady-state prior on potential growth). Solve it, check it,
    take it to data with Model > Analysis > State-space form and Model > Analysis > Kalman filter, or copy its
    equations to start your own. Sources says where each value comes from (a parameter's, or sd_<shock> for a shock's
    size): the window's Parameters and Shocks show it beside each value, and the generated script keeps it.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("forward-looking-models", "qpm", "multivariate-filter")

    template: Annotated[Literal["new_keynesian", "rbc", "gap_model", "qpm", "mvf", "mvf_quarterly"],
                        Widget("choice", help="new_keynesian (three-equation NK), rbc (stochastic growth), gap_model "
                                              "(semi-structural, unobserved output gap), qpm (Berg, Karam and Laxton's "
                                              "quarterly projection model, small open economy), mvf (Blagrave et al.'s "
                                              "multivariate filter for potential output, annual) or mvf_quarterly "
                                              "(Benes et al.'s, quarterly)")] = "new_keynesian"
    params: Annotated[str, Widget("text", help="parameters to change, e.g. phi_pi=1.2")] = ""
    name: str = "template"
    shock_sd: Annotated[str, Widget("text", advanced=True, help="shock standard deviations, e.g. ey=0.5, ei=0.2; empty = the template's")] = ""
    sources: Annotated[str, Widget("multiline", help="where values come from, one per line: parameter: source (sd_<shock> for "
                                                     "a shock's size), e.g. g_ss: the central bank's estimate of potential "
                                                     "growth; shown beside each value")] = ""

    def _sources(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for line in [x.strip() for x in self.sources.splitlines() if x.strip()]:  # one a line: a source may have ; or ,
            name, colon, text = line.partition(":")
            if not colon or not name.strip() or not text.strip():
                raise SpecificationError(f"write each source as parameter: source, not {line!r}")
            out[name.strip()] = text.strip()
        return out

    def validate(self, session: Session) -> list[str]:
        try:
            _calibration(self.params), _calibration(self.shock_sd), self._sources()
        except (ValueError, SpecificationError) as exc:
            return [str(exc)]
        return []

    def to_call(self) -> Any:
        from pymetrix.extension import make_call

        sources = self._sources()
        record = {"output": self.name, "recorded_by": self.command_id}
        sd = _calibration(self.shock_sd)
        values: dict[str, Any] = dict(_calibration(self.params))
        name = self.template
        if name == "mvf_quarterly":  # the same call as mvf, its quarterly variant
            name, values = "mvf", {"variant": "quarterly", **values}
        for flag in ("inflation", "unemployment", "emerging", "capacity", "expectations"):
            if name == "mvf" and flag in values:  # switches typed as 0 or 1
                values[flag] = bool(values[flag])
        if name == "new_keynesian" and "observe_gap" in values:  # a switch typed as 0 or 1
            values["observe_gap"] = bool(values["observe_gap"])
        if name == "mvf" and "consensus" in values:  # consensus=1: both series
            values["consensus"] = "both" if values["consensus"] else None
        call = make_call(f"pymetrix:templates.{name}", **({} if sources else record), **values, **({"shock_sd": sd} if sd else {}))
        # with sources, the template is made, then where its values come from added (one call, nested)
        return make_call("pymetrix:template.with_sources", call, **record, sources=sources) if sources else call

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Model/State-space form...", id="pymetrix:state_space_form")
@dataclass(frozen=True)
class StateSpaceForm(Command):
    """Put a solved forward-looking model in state-space form, linked to data by measurement equations.

    Choose a template model (its measurement equations are used unless you write others) or a rational-expectations
    solution. Measurement equations give each observed series as an expression in the model's variables and their
    lags, one per line, e.g. infl = 2 + 4*pi or growth = 2 + 4*(y - y[-1]). Shock sizes and measurement errors are
    standard deviations.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("forward-looking-models", "state-space")

    source: Annotated[str, Widget("object", source="Template,LinearSolution", help="a template model or a rational-expectations solution")]
    measurement: Annotated[str, Widget("multiline", help="one per line: observed = expression in model variables; empty = the template's")] = ""
    measurement_params: Annotated[str, Widget("text", help="values for parameters in the measurement equations, e.g. pi_ss=2")] = ""
    shock_sd: Annotated[str, Widget("text", help="shock standard deviations, e.g. ey=0.5, ei=0.2; empty = the template's (or 1)")] = ""
    errors: Annotated[str, Widget("text", help="measurement-error standard deviations, e.g. growth=0.5")] = ""
    name: str = "system"
    transforms: Annotated[str, Widget("text", advanced=True, group="Raw data",
                                      help="observed series made from raw data, rebuilt into it in forecasts: "
                                           "growth = 400*dlog(gdp); infl = 400*dlog(cpi)")] = ""
    reported: Annotated[str, Widget("multiline", advanced=True, group="Reported series",
                                    help="one per line: name = expression in model variables, reported with the smoothed "
                                         "history and forecasts but not fitted (e.g. gap = 100*y)")] = ""

    def _measurement(self) -> Any:
        from ..measurement import MeasurementMap

        lines = [x.strip() for x in self.measurement.splitlines() if x.strip()]
        reported = [x.strip() for x in self.reported.splitlines() if x.strip()]
        if not lines:
            if reported or self.transforms.strip():
                raise SpecificationError("reported series and transforms go with measurement equations: write them too")
            return None
        return MeasurementMap(lines, params=_calibration(self.measurement_params), errors=_calibration(self.errors),
                              transforms=_assignments(self.transforms), reported=reported)

    def validate(self, session: Session) -> list[str]:
        try:
            m = self._measurement()
            _calibration(self.shock_sd), _calibration(self.errors)
        except Exception as exc:
            return [str(exc)]
        from ..templates import Template

        if m is None and not isinstance(session.objects.get(self.source), Template):  # a solution needs equations
            return ["write measurement equations (a solution has none of its own)"]
        return []

    def to_call(self, session: Session) -> Any:
        from pymetrix.extension import method_call
        from pymetrix.extension import Ref

        return method_call(type(session[self.source]), "system", Ref(self.source), output=self.name, recorded_by=self.command_id,
                           measurement=self._measurement(), shock_sd=_calibration(self.shock_sd) or None,
                           measurement_sd=_calibration(self.errors) or None)

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        m = self._measurement()
        code_m = "None"
        if m is not None:
            parts = [repr(list(m.equations))] + ([f"params={dict(m.params)!r}"] if m.params else []) + ([f"errors={dict(m.errors)!r}"] if m.errors else [])
            parts += ([f"transforms={dict(m.transforms)!r}"] if m.transforms else []) + ([f"reported={list(m.reported)!r}"] if m.reported else [])
            code_m = f"MeasurementMap({', '.join(parts)})"
        sd, errors = _calibration(self.shock_sd), _calibration(self.errors)
        args = [code_m, repr(sd) if sd else "None", repr(errors) if errors and m is None else "None"]
        while args and args[-1] == "None":
            args.pop()
        return f"{self.name} = {self.source}.system({', '.join(args)})"


def _tunes(text: str, what: str = "tunes", every: bool = False) -> dict[str, Any]:
    """Tunes typed in a dialog: ``g_bar[2024Q4]=3.1`` for one period, ``y_gap[2024Q1:2024Q4]=0`` for each period of a
    range, several separated by commas -> ``{"g_bar": {"2024Q4": 3.1}, ...}``. With ``every`` (their standard
    deviations), ``g_bar=0.3`` is one number for all of a variable's tunes too; a variable is given one way or the
    other, not both."""
    import re

    import pandas as pd

    out: dict[str, Any] = {}
    for part in [p.strip() for p in text.split(",") if p.strip()]:
        m = re.fullmatch(r"([^\W\d]\w*)\s*(?:\[\s*([^\]:]+?)\s*(?::\s*([^\]]+?)\s*)?\])?\s*=\s*(.+)", part)
        if not m:
            example = "g_bar=0.3 or g_bar[2024Q4]=0.3" if every else "g_bar[2024Q4]=3.1 or y_gap[2024Q1:2024Q4]=0"
            raise SpecificationError(f"{what}: write {example}, not {part!r}")
        name, first, last, text_value = m.groups()
        try:
            value = float(text_value)
        except ValueError:
            raise SpecificationError(f"{what}: {text_value.strip()!r} in {part!r} is not a number") from None
        if every and value < 0:
            raise SpecificationError(f"{what}: {part!r} is negative; a standard deviation is zero or positive")
        if first is None:
            if not every:
                raise SpecificationError(f"{what}: give the period of each tune, e.g. {name}[2024Q4]={text_value.strip()}")
            if name in out:
                raise SpecificationError(f"{what}: {name} is given twice")
            out[name] = value
            continue
        try:
            start = pd.Period(first)
            periods = pd.period_range(start, pd.Period(last, freq=start.freq) if last else start, freq=start.freq)
        except (ValueError, TypeError):
            raise SpecificationError(f"{what}: {part!r} does not name periods (e.g. 2024Q4, or 2024Q1:2024Q4)") from None
        if not len(periods):
            raise SpecificationError(f"{what}: {part!r}: the range is empty")
        if name in out and not isinstance(out[name], dict):
            raise SpecificationError(f"{what}: {name} has one value for all its tunes and others by period: give one or the other")
        out.setdefault(name, {}).update({str(q): value for q in periods})
    return out


def _tune_sources(text: str) -> dict[str, str]:
    """Tune sources typed in a dialog: ``g_bar=potential`` (the variable's tunes were taken from the session object
    ``potential``), several separated by commas -> ``{"g_bar": "potential"}``."""
    import re

    out: dict[str, str] = {}
    for part in [p.strip() for p in text.split(",") if p.strip()]:
        m = re.fullmatch(r"([^\W\d]\w*)\s*=\s*([^\W\d]\w*)", part)
        if not m:
            raise SpecificationError(f"tune sources: write g_bar=potential (a variable and the object its tunes came from), not {part!r}")
        if m.group(1) in out:
            raise SpecificationError(f"tune sources: {m.group(1)} is given twice")
        out[m.group(1)] = m.group(2)
    return out


def _tune_problems(tunes: str, tune_sd: str, tune_source: str = "", session: Session | None = None) -> list[str]:
    """What is wrong with the Tunes, Tune standard deviations and Tune sources a dialog was given."""
    try:
        given, sd = _tunes(tunes), _tunes(tune_sd, "tune standard deviations", every=True)
        sources = _tune_sources(tune_source)
    except SpecificationError as exc:
        return [str(exc)]
    stray = [v for v in sd if v not in given]
    if stray:
        return [f"tune standard deviations for {', '.join(stray)}, which have no tunes"]
    extra = [f"{v}[{p}]" for v, by in sd.items() if isinstance(by, dict) for p in by if p not in given[v]]
    if extra:
        return [f"tune standard deviations for {', '.join(extra[:3])}, which have no tune"]
    stray = [v for v in sources if v not in given]
    if stray:
        return [f"tune sources for {', '.join(stray)}, which have no tunes"]
    objects = getattr(session, "objects", None)
    missing = [o for o in sources.values() if objects is not None and o not in objects]
    return [f"tune sources: no object named {', '.join(map(repr, missing))}"] if missing else []


def _tune_arguments(tunes: str, tune_sd: str, tune_source: str = "") -> dict[str, Any]:
    """The ``tunes``, ``tune_sd`` and ``tune_source`` arguments of ``filter`` and ``contributions``, only when given; a
    source as its name and the object (``{"g_bar": ("potential", potential)}``), so the record names it."""
    from pymetrix.extension import Ref

    given, sd = _tunes(tunes), _tunes(tune_sd, "tune standard deviations", every=True)
    sources = {v: (o, Ref(o)) for v, o in _tune_sources(tune_source).items()}
    return {**({"tunes": given} if given else {}), **({"tune_sd": sd} if sd else {}), **({"tune_source": sources} if sources else {})}


_TUNES_HELP = ("judgement on the model's variables, each an observation of that variable in its period: "
               "g_bar[2024Q4]=3.1, y_gap[2024Q1:2024Q4]=0; several, separated by commas")
_TUNE_SD_HELP = ("standard deviations that make tunes soft: g_bar=0.3 for all of g_bar's, or g_bar[2024Q4]=0.3 by period; "
                 "empty (or 0) = exact")
_TUNE_SOURCE_HELP = ("where the tunes came from, recorded with them and carried to the forecast round: g_bar=potential "
                     "(a session object, such as the multivariate filter's estimates); several separated by commas")


@command(menu="Model/Kalman filter...", id="pymetrix:kalman_filter")
@dataclass(frozen=True)
class KalmanFilter(Command):
    """Estimate a model's variables from data with the Kalman smoother: e.g. the output gap behind observed inflation
    and interest rates. The result has every model variable in levels and each observed series as the model fits it.

    Choose a model in state-space form (Model > Analysis > State-space form), with its parameters as calibrated, or an
    estimated model, filtered at its estimates (on the data it was estimated on when Data is empty, over its estimation
    sample unless Start or End says otherwise). Nothing is
    estimated here. The smoother uses the whole sample, so estimates near its end rest on fewer later observations
    and are revised as new data arrive, as the output gap is in practice. Compare each ``<series>_fitted`` with the
    data: the gaps are the measurement errors, and large, persistent ones mean the model or its measurement equation
    fits that series poorly. The estimates depend on the shock and measurement-error sizes: bigger measurement errors
    let the filter follow the data less closely.

    Tunes are judgement on the model's variables, observed or not, as IRIS's filter tunes are: g_bar[2024Q4]=3.1 makes
    potential growth in 2024Q4 an observation, and the filter moves everything else to be consistent with it. A tune
    is exact unless Tune standard deviations gives it one (g_bar=0.3, or by period); it is then an observation with
    that error, so the data can disagree with it. Standard errors adds ``<variable>_se``, each smoothed variable's
    standard error at these parameter values (filter uncertainty, not parameter uncertainty).
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("state-space",)

    system: Annotated[str, Widget("object", source="StateSpaceSystem,FittedModel",
                                  help="a model in state-space form (Model > Analysis > State-space form), or an estimated "
                                       "model, filtered at its estimates")]
    data: Annotated[str, Widget("object", source="Dataset", empty="empty: the data the model was estimated on",
                                help="the data to filter; empty = an estimated model's own")] = "data"
    start: Annotated[str, Widget("period", group="Sample")] = ""
    end: Annotated[str, Widget("period", group="Sample")] = ""
    name: str = "filtered"
    tunes: Annotated[str, Widget("text", group="Tunes", help=_TUNES_HELP)] = ""
    tune_sd: Annotated[str, Widget("text", group="Tunes", help=_TUNE_SD_HELP)] = ""
    tune_source: Annotated[str, Widget("text", group="Tunes", help=_TUNE_SOURCE_HELP)] = ""
    se: Annotated[bool, Widget("checkbox", help="add each variable's standard error, <variable>_se (filter uncertainty)")] = False
    shocks: Annotated[bool, Widget("checkbox", advanced=True, help="add the smoothed shocks, named after the shocks")] = False

    def _span(self) -> tuple[str | None, str | None] | None:
        return (self.start or None, self.end or None) if self.start or self.end else None

    @staticmethod
    def _fitted(session: Session | None, name: str) -> bool:
        from ..estimation import FittedModel

        return isinstance((getattr(session, "objects", None) or {}).get(name), FittedModel)

    def validate(self, session: Session) -> list[str]:
        if self.system not in session.objects:
            return [f"no model named {self.system!r}"]
        if self.data and self.data not in session.objects:
            return [f"no dataset named {self.data!r}"]
        if not self.data and not self._fitted(session, self.system):
            return ["choose the data to filter (only an estimated model has data of its own)"]
        return _tune_problems(self.tunes, self.tune_sd, self.tune_source, session)

    def to_call(self, session: Session | None = None) -> Any:
        from pymetrix.extension import make_call, method_call
        from pymetrix.extension import Ref

        record = {"output": self.name, "recorded_by": self.command_id}
        extra = {**_tune_arguments(self.tunes, self.tune_sd, self.tune_source), **({"shocks": True} if self.shocks else {}),
                 **({"se": True} if self.se else {})}
        if self._fitted(session, self.system):  # fit.filter(...): at the estimates, on its own data unless given
            from ..estimation import FittedModel

            return method_call(FittedModel, "filter", Ref(self.system), **record,
                               **({"data": Ref(self.data)} if self.data else {}), **extra,
                               **({"span": self._span()} if self._span() is not None else {}))
        return make_call("pymetrix:state_space_system.filter", Ref(self.system), **record, data=Ref(self.data),
                         span=self._span(), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Model/Estimate model...", id="pymetrix:estimate_model")
@dataclass(frozen=True)
class EstimateModel(Command):
    """Estimate a model's parameters and shock sizes from data, by maximum likelihood with the Kalman filter: a template
    model, an IRIS model, or a Dynare file imported with Model > Import > Dynare file.

    The model is linearised and solved at each trial value and fitted to the observed series of its measurement
    equations. List the parameters to estimate (and shock sizes, ``sd_<shock>``), or leave the list empty for every
    calibrated parameter and shock size. With priors (e.g. kappa=Gamma(0.3, 0.1); rho=Beta(0.8, 0.1); sd_ei=InvGamma1(0.2, inf),
    each given by its mean and standard deviation, as in Dynare; also Normal and Uniform(low, high)) the estimate is the
    posterior mode; then Model > Metropolis-Hastings draws from the whole posterior.

    A Dynare file brings its own estimation: leave the data, parameters and priors empty to use its datafile,
    estimated_params and options (presample, lik_init...), as Dynare's estimation command would. Medium-sized models
    can have more than one mode: Starts (under Advanced) also optimises from draws from the priors, keeps the best, and
    says in the results where the others stopped.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        import pandas as pd

        from pymetrix import Dataset, priors, templates

        nk = templates.new_keynesian()             # a template: the model and its measurement equations
        sim = nk.solve().simulate(120, nk.shock_sd, seed=11)
        sim.index = pd.period_range("1995Q1", periods=120, freq="Q", name="time")
        data = nk.measurement.apply(Dataset.from_frame(sim))   # observed: inflation, the policy rate, GDP growth
        fit = nk.estimate(data, estimate=["kappa", "rho"])     # maximum likelihood, Kalman filter; the rest calibrated
        print(fit.summary())       # estimates, standard errors, bounds, log likelihood
        mode = nk.estimate(data, estimate=["kappa", "rho"],    # with priors (mean, sd): the posterior mode
                           priors={"kappa": priors.Gamma(0.15, 0.05), "rho": priors.Beta(0.7, 0.1)})
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", ("the estimates with standard errors, priors and bounds; the notes give the method, log likelihood "
                     "(and log posterior), AIC, BIC and convergence")),
        ("Parameters", "every parameter with its status: estimated, or calibrated (kept at its value)"),
        ("Shock sizes", "the shocks' standard deviations, estimated where listed as sd_{shock}"),
        ("Smoothed variables", ("the model's variables estimated from the data by the Kalman smoother, with the "
                                "observed series' fitted values")),
        ("Moments, Variance decomposition, Decision rules", ("what the estimated model implies: standard deviations and "
                                                             "autocorrelations, each shock's share, the solved rules")),
        ("Several starts", ("a note says how many starts reached the best value; starts that stop elsewhere point to "
                            "several modes")),
    )

    topics: ClassVar[tuple[str, ...]] = ("forward-looking-models", "state-space", "likelihood-gradient", "particle-smoother")

    source: Annotated[str, Widget("object", source="Template, DynareModel",
                                  help="a template, IRIS or Dynare model (Model > Template model, Import IRIS file, Import Dynare file)")]
    data: Annotated[str, Widget("object", source="Dataset", empty="empty: a Dynare file's own datafile",
                                help="data with the model's observed series; leave empty for a Dynare file's own datafile")] = "data"
    estimate: Annotated[str, Widget("text", help="parameters and shock sizes to estimate, e.g. kappa, rho, sd_ei; empty = all (a Dynare file: its estimated_params)")] = ""
    priors: Annotated[str, Widget("text", help="e.g. kappa=Gamma(0.3, 0.1); rho=Beta(0.8, 0.1): mean and standard deviation; empty = none (a Dynare file: its own)")] = ""
    start: Annotated[str, Widget("period", group="Sample")] = ""
    end: Annotated[str, Widget("period", group="Sample")] = ""
    starts: Annotated[int, Widget("number", min=1, max=64, advanced=True,
                                  help="optimise from this many points (the starting values, then draws from the priors) and keep the best")] = 1
    name: str = "estimated"
    schema_version: ClassVar[int] = 2  # 2: seed 0 by default (was 1)

    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, help="random seed of the draws from the priors (several starts)")] = 0
    workers: Annotated[int | None, Widget("number", min=1, max=64, advanced=True,
                                          help="starts run at once in other processes; empty = automatic")] = None
    initial: Annotated[Literal["default", "auto", "stationary", "diffuse", "scaled"], Widget("choice", advanced=True, group="Kalman filter",
                       help="the filter's start: stationary, diffuse, scaled (variance 10 I) or auto; default = auto (a Dynare file: its lik_init)")] = "default"
    presample: Annotated[int | None, Widget("number", min=0, max=400, advanced=True, group="Kalman filter",
                                            help="periods filtered but left out of the likelihood; empty = none (a Dynare file: its presample)")] = None
    max_iter: Annotated[int, Widget("number", min=10, max=100_000, step=100, advanced=True, help="the optimiser's iterations")] = 2000
    bounds: Annotated[str, Widget("text", advanced=True, help="parameter bounds, e.g. kappa=(0.01, 5); rho=(0, 0.99)")] = ""
    growth: Annotated[bool, Widget("checkbox", advanced=True, help="a balanced-growth steady state (variables trend at constant rates)")] = False
    occbin: Annotated[bool, Widget("checkbox", advanced=True, group="Kalman filter",
                                   help="the likelihood of the OccBin filter, for a model with occasionally binding constraints "
                                        "(its max or min, such as a lower bound on the policy rate); slower")] = False
    regimes: Annotated[str, Widget("text", advanced=True, group="Regimes",
                                   help="parameters that change at known dates in the sample, e.g. 2009Q1: phi_pi=1.2; each value "
                                        "is estimated as name@period (phi_pi@2009Q1), which estimate, priors and bounds can name")] = ""
    order: Annotated[Literal[1, 2], Widget("choice", advanced=True, group="Particle filter",
                                           help="the solution's order: 1 (linear, Kalman filter) or 2 (second order, pruned, "
                                                "estimated with the particle filter; every observed series needs a measurement error)")] = 1
    filter: Annotated[Literal["default", "kalman", "particle", "guided"], Widget("choice", advanced=True, group="Particle filter",
                      help="the likelihood's filter: Kalman, particle (bootstrap) or guided particle filter; default = Kalman at "
                           "order 1, particle at order 2")] = "default"
    particles: Annotated[int, Widget("number", min=10, max=1_000_000, step=500, advanced=True, group="Particle filter",
                                     help="particles of the particle filter (its seed: the seed above, with common random numbers)")] = 2000
    smooth_paths: Annotated[int, Widget("number", min=0, max=100_000, step=50, advanced=True, group="Particle filter",
                                        help="paths the particle smoother draws for the smoothed variables (backward simulation); "
                                             "0 = filtered means instead")] = 100
    gradient: Annotated[Literal["auto", "analytic", "numerical"], Widget("choice", advanced=True, group="Kalman filter",
                        help="the optimiser's gradient: analytic (the Kalman filter's score) where it applies with auto, "
                             "or central differences (numerical)")] = "auto"
    diffuse_terms: Annotated[Literal["include", "exclude"], Widget("choice", advanced=True, group="Kalman filter",
                             help="with diffuse states, the log likelihood's diffuse periods: included (the exact diffuse "
                                  "likelihood, Durbin and Koopman) or left out (as statsmodels reports it)")] = "include"

    def _span(self) -> tuple[str | None, str | None] | None:
        return (self.start or None, self.end or None) if self.start or self.end else None

    def to_call(self, session: Session) -> Any:
        from pymetrix.extension import method_call
        from pymetrix.extension import Ref

        from ..dynare import DynareModel

        model = session[self.source]
        if not self.data and not isinstance(model, DynareModel):
            raise SpecificationError("choose the data with the model's observed series")
        options: dict[str, Any] = {"estimate": _names(self.estimate) or None, "priors": _priors(self.priors) or None}
        if self._span():
            options["span"] = self._span()
        options.update(self._advanced())
        return method_call(type(model), "estimate", Ref(self.source), output=self.name, recorded_by=self.command_id,
                           data=Ref(self.data) if self.data else None, **options)

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        def number(v: float) -> str:
            return "float('inf')" if v == float("inf") else f"{v:g}"

        priors_code = ", ".join(f"{n!r}: priors.{kind}({', '.join(map(number, values))})"
                                for n, (kind, values) in _prior_specs(self.priors).items())
        args = (([self.data] if self.data else []) + ([f"estimate={_names(self.estimate)!r}"] if self.estimate else [])
                + ([f"priors={{{priors_code}}}"] if priors_code else []) + ([f"span={self._span()!r}"] if self._span() else [])
                + [f"{k}={v!r}" for k, v in self._advanced().items()])
        return f"{self.name} = {self.source}.estimate({', '.join(args)})"

    def _advanced(self) -> dict[str, Any]:
        options: dict[str, Any] = {"starts": int(self.starts), "seed": self.seed} if self.starts > 1 else {}
        particle = self.order == 2 or self.filter in ("particle", "guided")
        if self.order != 1:
            options["order"] = int(self.order)
        if self.filter != "default":
            options["filter"] = self.filter
        if particle:
            options["particles"] = int(self.particles)
            options["seed"] = self.seed
            if self.smooth_paths != 100:
                options["smooth_paths"] = int(self.smooth_paths)
        if self.gradient != "auto":
            options["gradient"] = self.gradient
        if self.diffuse_terms != "include":
            options["diffuse_terms"] = self.diffuse_terms
        if self.starts > 1 and self.workers is not None:
            options["workers"] = self.workers
        if self.initial != "default":
            options["start"] = self.initial
        for key, default in (("presample", None), ("max_iter", 2000), ("growth", False), ("occbin", False)):
            if getattr(self, key) != default:
                options[key] = getattr(self, key)
        if self.bounds.strip():
            options["bounds"] = _bounds(self.bounds)
        if self.regimes.strip():
            options["regimes"] = self.regimes.strip()
        return options

    def validate(self, session: Session) -> list[str]:
        try:
            _prior_specs(self.priors), _bounds(self.bounds)
        except (ValueError, SpecificationError) as exc:
            return [str(exc)]
        if self.order == 2 and self.filter == "kalman":
            return ["a second-order solution is estimated with the particle filter: choose particle or guided (or default)"]
        if (self.order == 2 or self.filter in ("particle", "guided")) and (self.occbin or self.regimes.strip()):
            return ["the particle filter does not take OccBin constraints or regimes"]
        return _regime_problems(self.regimes)


@command(menu="Model/Estimate DSGE-VAR...", id="pymetrix:estimate_dsge_var")
@dataclass(frozen=True)
class EstimateDSGEVAR(Command):
    """Estimate a DSGE-VAR(lambda) (Del Negro and Schorfheide 2004): a VAR in the model's observed series whose prior
    comes from the model, weighted as lambda times the sample's observations, with the model's parameters estimated by
    the VAR's marginal likelihood.

    Lambda measures how far the data trust the model: large values hold the VAR to the model's restrictions, small ones
    leave it close to the unrestricted VAR (least squares); it is at least (k + n) / T, the regressors and series per
    observation. Fix it, choose it on a grid by the marginal data density (lambda-hat: the top of the hump, "grid"), or
    estimate it with a prior (e.g. Gamma(1, 0.5)). A best lambda well inside the grid says the model's restrictions help
    but do not fit the data exactly; the largest lambda best says they fit; the smallest, that they do not.

    The model needs stationary observables (no unit roots), and its responses as many shocks as observables. Then
    Model > Metropolis-Hastings draws from the parameters' posterior; responses (identified by the model's rotation),
    variance decompositions and forecasts follow from the result.
    """

    maturity: ClassVar[str] = "experimental"
    example: ClassVar[str] = """
        import pandas as pd

        from pymetrix import Dataset, priors, templates

        nk = templates.new_keynesian()
        sim = nk.solve().simulate(160, nk.shock_sd, seed=11)
        sim.index = pd.period_range("1980Q1", periods=160, freq="Q", name="time")
        data = nk.measurement.apply(Dataset.from_frame(sim))
        dv = nk.dsge_var(data, lags=2, lambda_="grid", estimate=["kappa", "rho"],
                         priors={"kappa": priors.Gamma(0.15, 0.05), "rho": priors.Beta(0.7, 0.1)})
        print(dv.lambdas())        # the marginal data density at each lambda: lambda-hat at the top
        print(dv.irf(12).table())  # responses identified by the model's rotation
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "the mode of the model's parameters (and lambda), with priors and standard errors; lambda, the sample, "
                    "log p(Y | theta, lambda) and the marginal data density"),
        ("Marginal density by lambda", "with lambda chosen on a grid: the log marginal data density at each value (the hump)"),
        ("Responses", "impulse responses identified by the model's rotation, beside the model's own"),
        ("Variance decomposition", "each shock's share of the forecast-error variance"),
    )

    topics: ClassVar[tuple[str, ...]] = ("forward-looking-models", "bayesian-var")

    source: Annotated[str, Widget("object", source="Template, DynareModel",
                                  help="a template, IRIS or Dynare model (a Dynare file's estimation(dsge_var=..., dsge_varlag=...) is used)")]
    data: Annotated[str, Widget("object", source="Dataset", empty="empty: a Dynare file's own datafile",
                                help="data with the model's observed series; leave empty for a Dynare file's own datafile")] = "data"
    lags: Annotated[int, Widget("number", min=1, max=12, help="lags of the VAR")] = 4
    lambda_: Annotated[str, Widget("text", help="the prior's weight: a number, grid (lambda-hat) or a prior such as Gamma(1, 0.5); "
                                                "empty = a Dynare file's dsge_var, else 1")] = "grid"
    lambdas: Annotated[str, Widget("text", advanced=True, help="the grid of lambda for lambda-hat, e.g. 0.25, 0.5, 1, 2, 5; empty = the default")] = ""
    estimate: Annotated[str, Widget("text", help="parameters and shock sizes to estimate, e.g. kappa, rho, sd_ei; empty = all")] = ""
    priors: Annotated[str, Widget("text", help="e.g. kappa=Gamma(0.3, 0.1); rho=Beta(0.8, 0.1): mean and standard deviation")] = ""
    start: Annotated[str, Widget("period", group="Sample")] = ""
    end: Annotated[str, Widget("period", group="Sample")] = ""
    name: str = "dsge_var"
    max_iter: Annotated[int, Widget("number", min=10, max=100_000, step=100, advanced=True, help="the optimiser's iterations")] = 2000
    bounds: Annotated[str, Widget("text", advanced=True, help="parameter bounds, e.g. kappa=(0.01, 5); rho=(0, 0.99)")] = ""

    def _span(self) -> tuple[str | None, str | None] | None:
        return _span(self.start, self.end)

    def _lambda(self) -> Any:
        text = self.lambda_.strip()
        if not text:
            return None
        if text.lower() == "grid":
            return "grid"
        try:
            return float(text)
        except ValueError:
            return _priors(f"lambda={text}")["lambda"]

    def _options(self) -> dict[str, Any]:
        options: dict[str, Any] = {"lags": int(self.lags)}
        lam = self._lambda()
        if lam is not None:
            options["lambda_"] = lam
        if self.lambdas.strip() and lam == "grid":
            options["lambdas"] = [float(v) for v in _names(self.lambdas)]
        if self.estimate.strip():
            options["estimate"] = _names(self.estimate)
        if self.priors.strip():
            options["priors"] = _priors(self.priors)
        if self._span():
            options["span"] = self._span()
        if self.max_iter != 2000:
            options["max_iter"] = self.max_iter
        if self.bounds.strip():
            options["bounds"] = _bounds(self.bounds)
        return options

    def to_call(self, session: Session) -> Any:
        from pymetrix.extension import method_call
        from pymetrix.extension import Ref

        from ..dynare import DynareModel

        model = session[self.source]
        if not self.data and not isinstance(model, DynareModel):
            raise SpecificationError("choose the data with the model's observed series")
        options = self._options()
        if options.get("lambda_") is None and not isinstance(model, DynareModel):
            options["lambda_"] = 1.0
        return method_call(type(model), "dsge_var", Ref(self.source), output=self.name, recorded_by=self.command_id,
                           data=Ref(self.data) if self.data else None, **options)

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        def number(v: float) -> str:
            return "float('inf')" if v == float("inf") else f"{v:g}"

        def prior_code(text: str) -> str:
            return ", ".join(f"{n!r}: priors.{kind}({', '.join(map(number, values))})" for n, (kind, values) in _prior_specs(text).items())

        options = self._options()
        args = [self.data] if self.data else []
        for key, value in options.items():
            if key == "priors":
                args.append(f"priors={{{prior_code(self.priors)}}}")
            elif key == "lambda_" and not isinstance(value, (str, float)):
                args.append(f"lambda_={prior_code(f'lambda={self.lambda_.strip()}').split(': ', 1)[1]}")
            else:
                args.append(f"{key}={value!r}")
        return f"{self.name} = {self.source}.dsge_var({', '.join(args)})"

    def validate(self, session: Session) -> list[str]:
        try:
            _prior_specs(self.priors), _bounds(self.bounds), self._lambda()
            [float(v) for v in _names(self.lambdas)]
        except (ValueError, SpecificationError, KeyError) as exc:
            return [f"lambda: give a number, grid or a prior such as Gamma(1, 0.5) ({exc})" if "lambda" in str(exc) else str(exc)]
        return []


@command(menu="Model/Metropolis-Hastings...", id="pymetrix:run_mcmc")
@dataclass(frozen=True)
class RunMCMC(Command):
    """Draw from the posterior of an estimated model by random-walk Metropolis-Hastings, started around the posterior
    mode (Model > Estimate model, with a prior on every estimated parameter).

    Shows posterior means, medians and HPD intervals with convergence checks (R-hat, effective draws), the marginal
    data density for comparing models, prior and posterior densities, and the chains. More draws give steadier
    results; each draw solves the model once.

    Check convergence before reading the estimates: R-hat close to 1 for every parameter (above about 1.1 the
    chains disagree) and effective draws in the hundreds at least. If they fall short, run longer chains rather than
    reading the posterior. A posterior that looks like its prior means the data say little about that parameter
    (see Model > Identification). The marginal data density compares models estimated on the same data and
    observables; it is sensitive to the priors.

    Sampler NUTS (the No-U-Turn sampler) instead follows the posterior's gradient: analytic for linearised models
    filtered by the Kalman filter (the steady state, the solution and the filter differentiated exactly), by central
    differences otherwise (regimes, OccBin, diffuse starts; or Gradient numerical), when each leapfrog step costs two
    model solutions per parameter. Each draw costs many leapfrog steps but the draws are far less correlated, so a few
    hundred can do the work of many thousand Metropolis-Hastings draws; compare the effective draws. Its burn-in
    (warmup) adapts the step size and the mass matrix; divergent transitions are reported in the notes.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("forward-looking-models", "state-space", "likelihood-gradient")

    source: Annotated[str, Widget("object", source="FittedModel, FittedDSGEVAR", help="a model (or DSGE-VAR) estimated with priors")]
    draws: Annotated[int, Widget("number", help="draws kept per chain after the burn-in; more if R-hat or effective draws fall short",
                                 min=10, max=1000000)] = 5000
    chains: Annotated[int, Widget("number", help="independent chains, for the convergence checks", min=1, max=16)] = 2
    schema_version: ClassVar[int] = 2  # 2: seed 0 by default (was 1); workers empty = automatic (was 0)

    seed: Annotated[int, Widget("number", advanced=True, help="random seed, for reproducible draws", min=0, max=2147483647)] = 0
    burn: Annotated[int, Widget("number", min=0, max=1000000, advanced=True,
                                help="draws discarded first, while the proposal is tuned; 0 = as many as kept")] = 0
    workers: Annotated[int | None, Widget("number", min=1, max=64, advanced=True,
                                          help="chains run at once in other processes; empty = automatic (in parallel when it pays), 1 = here")] = None
    name: str = "posterior"
    scale: Annotated[float | None, Widget("number", min=0.01, max=10, step=0.05, advanced=True, group="Proposal",
                                          help="the proposal's scale; empty = 2.38 / sqrt(parameters), tuned during the burn-in")] = None
    adapt: Annotated[bool, Widget("checkbox", advanced=True, group="Proposal",
                                  help="tune the proposal's scale during the burn-in towards a quarter of draws accepted")] = True
    jump: Annotated[float, Widget("number", min=0.0, max=0.5, step=0.01, advanced=True, group="Proposal",
                                  help="share of steps that propose a jump to another mode the estimation found; 0 = none")] = 0.05
    sampler: Annotated[Literal["rwmh", "nuts"], Widget("choice", help="rwmh: random-walk Metropolis-Hastings; nuts: the No-U-Turn "
                                                       "sampler (follows the gradient: fewer, costlier, less correlated draws)")] = "rwmh"
    target_accept: Annotated[float, Widget("number", min=0.5, max=0.99, step=0.05, advanced=True, show_if=("sampler", ("nuts",)),
                                           help="NUTS: the acceptance statistic its step size is tuned towards; higher if divergences")] = 0.8
    gradient: Annotated[Literal["auto", "analytic", "numerical"], Widget("choice", advanced=True, show_if=("sampler", ("nuts",)),
                        help="NUTS: the gradient, analytic (Kalman-filter score) where it applies with auto, or central "
                             "differences (numerical)")] = "auto"
    metric: Annotated[Literal["dense", "diag", "mode"], Widget("choice", advanced=True, show_if=("sampler", ("nuts",)),
                      help="NUTS: the mass matrix, adapted in the burn-in; dense undoes correlations between parameters, "
                           "diag only scales them; mode keeps the inverse Hessian at the mode (a short burn-in)")] = "dense"

    def _options(self) -> dict[str, Any]:
        options: dict[str, Any] = {k: v for k, v in (("burn", self.burn), ("workers", self.workers)) if v}
        options.update({k: getattr(self, k) for k, d in (("scale", None), ("adapt", True), ("jump", 0.05), ("sampler", "rwmh"))
                        if getattr(self, k) != d})
        if self.sampler == "nuts" and self.target_accept != 0.8:
            options["target_accept"] = self.target_accept
        if self.sampler == "nuts" and self.gradient != "auto":
            options["gradient"] = self.gradient
        if self.sampler == "nuts" and self.metric != "dense":
            options["metric"] = self.metric
        return options

    def to_call(self, session: Session) -> Any:
        from pymetrix.extension import method_call
        from pymetrix.extension import Ref

        return method_call(type(session[self.source]), "mcmc", Ref(self.source), output=self.name, recorded_by=self.command_id,
                           draws=self.draws, chains=self.chains, seed=self.seed, **self._options())

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        extra = "".join(f", {k}={v!r}" for k, v in self._options().items())
        return f"{self.name} = {self.source}.mcmc(draws={self.draws}, chains={self.chains}, seed={self.seed}{extra})"


@command(menu="Model/Sequential Monte Carlo...", id="pymetrix:run_smc")
@dataclass(frozen=True)
class RunSMC(Command):
    """Draw from the posterior of an estimated model by sequential Monte Carlo (Herbst and Schorfheide), as Dynare 6
    does: particles drawn from the prior move to the posterior through the likelihood raised to rising powers, each
    stage reweighting, resampling and moving them by Metropolis-Hastings.

    It needs no starting point and finds posteriors with several modes or long ridges, where a Metropolis-Hastings chain
    can stay in one; it also gives the marginal data density from the same run. The result is a posterior like
    Metropolis-Hastings's (means, HPD intervals, densities, forecasts and responses with parameter uncertainty).
    More particles give steadier estimates; more steps a stage move them further, at a cost of one model solution each.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("forward-looking-models", "state-space")
    schema_version: ClassVar[int] = 3  # 2: target became ess_fraction; 3: seed 0 by default (was 1), workers empty = automatic (was 0)

    source: Annotated[str, Widget("object", source="FittedModel", help="a model estimated with priors")]
    particles: Annotated[int, Widget("number", min=50, max=1000000, step=500,
                                     help="particles drawn from the prior; more give steadier means and marginal density")] = 2000
    seed: Annotated[int, Widget("number", advanced=True, help="random seed, for reproducible draws", min=0, max=2147483647)] = 0
    name: str = "posterior"
    steps: Annotated[int, Widget("number", min=1, max=100, advanced=True,
                                 help="Metropolis-Hastings steps moving the particles at each stage")] = 2
    ess_fraction: Annotated[float, Widget("number", min=0.05, max=0.95, step=0.05, advanced=True,
                                          help="the particles' effective sample size kept at each tempering stage, as a share "
                                               "of the particles: higher means more, smaller stages")] = 0.5
    workers: Annotated[int | None, Widget("number", min=1, max=64, advanced=True,
                                          help="processes moving the particles at once; empty = automatic (when it pays), 1 = here")] = None

    def _options(self) -> dict[str, Any]:
        options: dict[str, Any] = {k: getattr(self, k) for k, d in (("steps", 2), ("ess_fraction", 0.5)) if getattr(self, k) != d}
        if self.workers:
            options["workers"] = self.workers
        return options

    def to_call(self, session: Session) -> Any:
        from pymetrix.extension import method_call
        from pymetrix.extension import Ref

        return method_call(type(session[self.source]), "smc", Ref(self.source), output=self.name, recorded_by=self.command_id,
                           particles=self.particles, seed=self.seed, **self._options())

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        extra = "".join(f", {k}={v!r}" for k, v in self._options().items())
        return f"{self.name} = {self.source}.smc(particles={self.particles}, seed={self.seed}{extra})"


@migration("pymetrix:run_smc", 1)
def _run_smc_ess_fraction(fields: dict[str, Any]) -> dict[str, Any]:  # schema 2: target became ess_fraction
    if "target" in fields:
        fields["ess_fraction"] = fields.pop("target")
    return fields


@command(menu="Model/Identification...", id="pymetrix:check_identification")
@dataclass(frozen=True)
class CheckIdentification(Command):
    """Check whether the data's means and autocovariances can tell an estimated model's parameters apart (Iskrev's
    test): the rank of their Jacobian, each parameter's sensitivity, and the parameters whose effects look alike.

    The check is local, at the estimates or at the values given under At. Full rank means the parameters can be
    told apart from these moments; a lower rank means some parameter, or combination of parameters, cannot. A
    parameter with low sensitivity barely moves the moments, so it is weakly identified and its posterior will
    largely repeat its prior. Collinearity near 1 means its effect can be reproduced by the others, mostly by the
    one named as closest: fix one of the pair, or add observables that separate them. More lags add moments, so a
    parameter that fails with few lags may pass with more.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("forward-looking-models",)

    source: Annotated[str, Widget("object", source="FittedModel",
                                  help="a model estimated with Model > Estimate model; checked at its estimates unless At parameter values are given")]
    lags: Annotated[int, Widget("number", help="autocovariances up to this lag enter the moments; more lags reveal persistence parameters",
                                min=0, max=40)] = 4
    name: str = "identification"
    at: Annotated[str, Widget("text", advanced=True, help="check at other parameter values, e.g. kappa=0.2, rho=0.5; empty = the estimates")] = ""
    elasticity: Annotated[bool, Widget("checkbox", advanced=True,
                                       help="measure each moment's change relative to its size, so the largest variances do not "
                                            "make every pair of parameters look alike (useful on large models)")] = False

    def validate(self, session: Session) -> list[str]:
        try:
            _calibration(self.at)
        except (ValueError, SpecificationError) as exc:
            return [str(exc)]
        return []

    def _options(self) -> dict[str, Any]:
        at = _calibration(self.at)
        return {"lags": self.lags, **({"at": at} if at else {}), **({"elasticity": True} if self.elasticity else {})}

    def to_call(self, session: Session) -> Any:
        from pymetrix.extension import method_call
        from pymetrix.extension import Ref

        return method_call(type(session[self.source]), "identification", Ref(self.source), output=self.name,
                           recorded_by=self.command_id, **self._options())

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        return f"{self.name} = {self.source}.identification({', '.join(f'{k}={v!r}' for k, v in self._options().items())})"


@migration("pymetrix:estimate_model", 1)
def _estimate_model_seed(fields: dict[str, Any]) -> dict[str, Any]:  # schema 2: seed 0 by default; older steps kept 1
    fields.setdefault("seed", 1)
    return fields


def _sampler_seed_and_workers(fields: dict[str, Any]) -> dict[str, Any]:
    """Steps saved before: their seed (1 by default then) and workers 0, which meant automatic (now empty)."""
    fields.setdefault("seed", 1)
    if fields.get("workers") == 0:
        fields["workers"] = None
    return fields


migration("pymetrix:run_mcmc", 1)(_sampler_seed_and_workers)
migration("pymetrix:run_smc", 2)(_sampler_seed_and_workers)


@command(menu="Model/Export model...", id="pymetrix:export_model")
@dataclass(frozen=True)
class ExportModel(Command):
    """Write a model in another syntax: pymetrix's, Dynare's (.mod), IRIS's (.model) or EViews's (a program, or the
    model's text). The result has the text, notes on what did not carry across (priors IRIS keeps elsewhere, regimes
    Dynare has no place for, names EViews would read differently) and a check: the text is read back in and solved,
    and its responses to each shock and its steady state compared with the original's.

    The text is generated from the model, not from any text it was read from: it means the same, but comments,
    layout, loops and model-local variables are not reproduced. Copy it from the Text tab, or open it in
    Model > Model editor to change it. The editor's Write as button does the same from the text being edited.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("forward-looking-models",)

    source: Annotated[str, Widget("object", source="Template,DynareModel,Model", help="a template, a Dynare model or a Model")]
    syntax: Annotated[Literal["pymetrix", "dynare", "iris", "eviews"], Widget("choice", help="the language to write it in")] = "dynare"
    form: Annotated[Literal["program", "text"], Widget("choice", show_if=("syntax", ("eviews",)),
                                                       help="program: a .prg (model m, m.append lines and the values); "
                                                            "text: the model's text alone, its values in a comment")] = "program"
    name: str = "translation"
    origin: Annotated[str, Widget("text", advanced=True, help="where the model came from, said in the first comment line")] = ""

    def validate(self, session: Session) -> list[str]:
        return [] if self.source in session.objects else [f"no model named {self.source!r}"]

    def to_call(self) -> Any:
        from pymetrix.extension import make_call
        from pymetrix.extension import Ref

        return make_call("pymetrix:export_model", output=self.name, recorded_by=self.command_id, obj=Ref(self.source),
                         syntax=self.syntax, origin=self.origin.strip(), form=self.form if self.syntax == "eviews" else "program")

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Model/Optimal control...", id="pymetrix:optimal_control")
@dataclass(frozen=True)
class OptimalControlCommand(Command):
    """The paths of some exogenous instruments that minimise a discounted quadratic loss over a span, with a
    backward-looking model solved as the constraint: the optimal-control simulation of the Federal Reserve's
    ocpolicy.prg on FRB/US, where the instrument is an add factor on the policy rule (rfftay_aerr).

    The loss is the sum, over the span's periods t (counted from 0) and the variables v named, of
    discount^t * weight_v * (v(t) - desired_v)^2; desired values are zero unless given. The instruments move in each
    period of the control span (the whole span by default), and the policymaker commits to the whole path at the
    start. Penalise the instrument's changes (e.g. delrff=1) or the path may be implausibly aggressive. The model is
    solved period by period (Newton or Gauss-Seidel); a model with leads (model-consistent expectations) is not
    controlled here. Add factors (Model > Add factors) make the baseline track the data first. The result shows the
    loss with and without the moves, the moves, and the paths of the loss's variables.
    """
    maturity: ClassVar[str] = "experimental"

    topics: ClassVar[tuple[str, ...]] = ("model-solution",)

    equations: Annotated[str, Widget("object", source=MODEL_PARTS, multiple=True,
                                     help="the model: fitted equations and identities, or a model read (FRB/US XML)")]
    start: Annotated[str, Widget("period", help="the first period of the loss and of the solution")]
    end: Annotated[str, Widget("period", help="the last period of the loss and of the solution")]
    instruments: Annotated[str, Widget("text", help="exogenous series moved optimally, e.g. rfftay_aerr")]
    loss: Annotated[str, Widget("text", help="weights of the loss, e.g. ugap=1, pic4=1, delrff=1 (penalise the instrument's moves too)")]
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    desired: Annotated[str, Widget("text", help="desired values, e.g. pic4=2; the others zero")] = ""
    discount: Annotated[float, Widget("number", advanced=True, min=0.0001, max=1.0, step=0.01, help="discount factor of the loss; 1 = none")] = 1.0
    name: str = "control"
    control_start: Annotated[str, Widget("period", advanced=True, group="Control",
                                         help="the first period the instruments move; empty = the span's")] = ""
    control_end: Annotated[str, Widget("period", advanced=True, group="Control",
                                       help="the last period the instruments move; empty = the span's")] = ""
    adjust: Annotated[str, Widget("object", source="dict", advanced=True, empty="empty: none",
                                  help="add factors (Model > Add factors) added to the equations, so the baseline tracks the data")] = ""
    solver: Annotated[Literal["Newton", "GaussSeidel"], Widget("choice", advanced=True,
                                                              help="how the model is solved each period")] = "Newton"
    params: Annotated[str, Widget("text", advanced=True, help="values for the parameters of equations not estimated, e.g. b=0.99")] = ""
    tol: Annotated[float, Widget("number", min=1e-12, max=0.1, advanced=True,
                                 help="stop when the gradient falls below this share of its size at the start")] = 1e-6
    max_iter: Annotated[int, Widget("number", min=1, max=1000, advanced=True, help="Gauss-Newton iterations at most")] = 20

    def _weights(self, text: str) -> dict[str, float]:
        from pymetrix.extension import dialog_values as _calibration

        return _calibration(text)

    def validate(self, session: Session) -> list[str]:
        if not _names(self.equations):
            return ["choose the model's equations"]
        problems = _missing(session, *_names(self.equations), self.data, self.adjust)
        if problems:
            return problems
        if not _names(self.instruments):
            return ["name at least one instrument: an exogenous series to move"]
        try:
            weights, desired = self._weights(self.loss), self._weights(self.desired)
        except ValueError as exc:
            return [str(exc)]
        if not weights:
            return ["give the loss weights, e.g. ugap=1, pic4=1"]
        extra = [v for v in desired if v not in weights]
        return [f"desired values for {', '.join(extra)}, which are not in the loss"] if extra else []

    def to_call(self) -> Any:
        from pymetrix.extension import make_call
        from pymetrix.extension import Fields, Ref
        from pymetrix import Scenario
        from pymetrix import GaussSeidel

        control = (self.control_start or self.start, self.control_end or self.end) if self.control_start or self.control_end else None
        extra: dict[str, Any] = {}
        if self.adjust:
            extra["scenario"] = Fields(Scenario, {"adjust": Ref(self.adjust)})
        if self.solver == "GaussSeidel":
            extra["solver"] = GaussSeidel()
        return make_call("pymetrix:optimal_control", output=self.name, recorded_by=self.command_id,
                         model=_model(self.equations, self.params), data=Ref(self.data), span=(self.start, self.end),
                         instruments=_names(self.instruments), loss=self._weights(self.loss),
                         desired=self._weights(self.desired) or None, control=control, discount=self.discount,
                         tol=self.tol, max_iter=self.max_iter,
                         **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()
