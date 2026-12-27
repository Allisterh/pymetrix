"""Dialogs for model selection and intervention analysis: general-to-specific selection (GETS), indicator saturation
(IIS and SIS), and transfer-function (intervention) models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from ..errors import SpecificationError
from ..forms import whole_number
from .registry import Command, Widget, command, migration
from .._positional import positional

if TYPE_CHECKING:
    from .session import Session

_TOPICS = ("general-to-specific",)


def _gum_problems(session: Session, fit: str, data: str) -> list[str]:
    from ..estimation import FittedEquation

    if fit not in session.objects:
        return [f"no object named {fit!r}"]
    obj = session.objects[fit]
    if not isinstance(obj, FittedEquation):
        return [f"{fit} is not a fitted equation: choose the general unrestricted model (GUM), estimated by least squares"]
    if obj.equation.form != "linear":
        return ["the GUM must be a linear-form equation"]
    if data not in session.objects:
        return [f"no object named {data!r}"]
    return []


def _list(text: str) -> list[str]:
    from ..stats.equation_tests import _split_top_level

    return _split_top_level(text.replace(";", ","))


class _Selection(Command):
    """The GUM is the fitted equation itself (``gets(fit, data)``): its equation, on its own sample."""

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)  # type: ignore[attr-defined]

    def to_code(self) -> str:
        return self.to_call().to_code()  # type: ignore[attr-defined]


@positional()
@command(menu="Estimate/General to specific (GETS)...")
@dataclass(frozen=True)
class GeneralToSpecific(_Selection):
    """General-to-specific model selection from a general unrestricted model (GUM), as Autometrics and R's gets.

    Start from a fitted equation with plenty of lags of the dependent variable and the regressors (the GUM). Each
    insignificant term starts a search path; along a path the least significant term is deleted, one at a time, while
    the smaller model still passes the encompassing test against the GUM and the diagnostic checks. A deletion that
    fails a check is undone (backtracking) and the term stays on that path. The terminal models of the paths are
    compared by an information criterion, and the best is the final model.

    The target size (t_pval) is the share of irrelevant terms expected to be kept by chance: 0.05 keeps about one in
    twenty, 0.01 one in a hundred. Diagnostics the GUM itself fails are left out of the search, with a warning. The
    record shows each path's deletions and the test that allowed or blocked each one.
    """

    maturity: ClassVar[str] = "experimental"
    example: ClassVar[str] = """
        from pymetrix import Dataset, gets

        data = Dataset.example("sample_macro").derive(dc="dlog(c)", dy="dlog(y)", di="dlog(i)")
        sel = gets("dc ~ dc[-1] + dc[-2] + dy + dy[-1] + dy[-2] + di + di[-1] + di[-2]", data, t_pval=0.05)
        print(sel.summary())                # the final model, each term with why it was kept
        sel.paths()                         # each path's deletions in order, with the test that allowed or blocked each
        sel.terminals()                     # the terminal models and their BIC
        sel.fit.test("breusch_godfrey")     # the final model is a fitted equation
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "the final model's coefficients and why each term was kept; the terms deleted"),
        ("Paths", "each path's deletions in order, with the test that allowed or blocked each one"),
        ("Terminal models", "the models where paths ended, with their information criteria; the one chosen"),
        ("Diagnostics", "the diagnostic tests on the GUM and on the final model"),
    )
    topics: ClassVar[tuple[str, ...]] = _TOPICS
    schema_version: ClassVar[int] = 2  # 2: max_paths automatic is None, as the API's default (was 0)

    fit: Annotated[str, Widget("object", source="FittedEquation", help="the general unrestricted model (GUM), fitted by least squares")]
    data: Annotated[str, Widget("object", source="Dataset", help="the data the GUM was fitted to")] = "data"
    t_pval: Annotated[float, Widget("number", min=0.0001, max=0.5, help="target size: the t-test level for deleting a term (0.05, 0.01...)")] = 0.05
    diagnostics: Annotated[str, Widget("text", help="checks each reduced model must pass: autocorrelation, arch, normality, white, "
                                                    "breusch_pagan, reset (empty: none)")] = "autocorrelation, arch"
    diag_pval: Annotated[float, Widget("number", min=0.0001, max=0.5, help="the level of the diagnostic checks")] = 0.025
    keep: Annotated[str, Widget("text", help="terms never deleted, separated by commas (const: the constant)")] = "const"
    ic: Annotated[Literal["bic", "aic", "hq"], Widget("choice", help="the criterion that chooses among the terminal models")] = "bic"
    max_paths: Annotated[int | None, Widget("number", min=1, max=1000, advanced=True, empty="Automatic (one per insignificant term)",
                                            help="most search paths; Automatic: one for each insignificant term of the GUM, "
                                                 "as the Python default (max_paths=None) does")] = None
    name: str = "selection"

    def __post_init__(self) -> None:
        # Older forms saved this field as text, and wrote 0 for automatic: the API has no 0 paths (max_paths is at least
        # 1), so a saved 0 or '0' can only have meant automatic, and is read as None; '12' is read as 12.
        try:
            paths = whole_number(self.max_paths, None)
        except SpecificationError:
            return  # left for validate to report
        object.__setattr__(self, "max_paths", None if paths == 0 else paths)

    def validate(self, session: Session) -> list[str]:
        problems = _gum_problems(session, self.fit, self.data)
        if self.max_paths is not None and (not isinstance(self.max_paths, int) or isinstance(self.max_paths, bool) or self.max_paths < 1):
            problems.append(f"most search paths is Automatic or a whole number of 1 or more, not {self.max_paths!r}")
        try:
            from ..gets import _diagnostic_names

            _diagnostic_names(self.diagnostics)
        except SpecificationError as exc:
            problems.append(str(exc))
        return problems

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra: dict[str, Any] = {}
        if self.max_paths is not None:  # written only when limited: Automatic is the API's default, None
            extra["max_paths"] = whole_number(self.max_paths, None, "most search paths")
        return make_call("pymetrix:gets", output=self.name, recorded_by=self.command_id, model=Ref(self.fit), data=Ref(self.data),
                         t_pval=float(self.t_pval), diagnostics=_list(self.diagnostics), diag_pval=float(self.diag_pval),
                         keep=_list(self.keep), ic=self.ic, **extra)


@migration("pymetrix:general_to_specific", 1)
def _gets_automatic_paths(fields: dict[str, Any]) -> dict[str, Any]:  # schema 2: automatic max_paths became None
    # schema 1's default and automatic value was 0 (left out of saved steps); the API takes no 0 paths, so 0 or '0' can
    # only have meant automatic
    paths = fields.get("max_paths", 0)
    fields["max_paths"] = None if paths in (0, "0", "", None) else paths
    return fields


@positional()
@command(menu="Estimate/Indicator saturation (outliers and breaks)...")
@dataclass(frozen=True)
class SaturateIndicators(_Selection):
    """Indicator saturation: find outliers and breaks by adding an indicator for every date and selecting by GETS.

    Impulse-indicator saturation (IIS) adds a dummy for every observation, step-indicator saturation (SIS) a step from
    every date on, more indicators than observations. They are searched in blocks (two: split-half), GETS selecting
    within each block with the equation's own terms kept, then across the indicators the blocks retained. Under no
    outliers or breaks about t_pval of the indicators are kept by chance (the gauge): choose t_pval near 1 / T.

    The result lists the retained indicators, the detected outliers (impulses) and breaks (steps) with their dates and
    sizes, and the final equation has them as terms, pulse("date") and step("date"), so it can be forecast and tested
    as any other.
    """

    maturity: ClassVar[str] = "experimental"
    example: ClassVar[str] = """
        from pymetrix import Dataset, isat

        data = Dataset.example("sample_macro").derive(dc="dlog(c)", dy="dlog(y)")
        sat = isat("dc ~ dc[-1] + dy", data, iis=True, sis=True, t_pval=0.01)
        print(sat.indicators())             # the outliers and breaks found, with dates and coefficients
        sat.plot()                          # the series, the fit and the breaks
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Indicators", "the retained impulse (outlier) and step (break) indicators: dates, coefficients, t and p-values"),
        ("Graph", "the series with the fitted values; breaks marked by vertical lines, outliers by points"),
        ("Blocks", "each block's indicators and those it retained"),
        ("Summary", "the final model with the indicators as terms"),
    )
    topics: ClassVar[tuple[str, ...]] = _TOPICS

    fit: Annotated[str, Widget("object", source="FittedEquation", help="the equation to saturate, fitted by least squares; its terms are kept")]
    data: Annotated[str, Widget("object", source="Dataset", help="the data the equation was fitted to")] = "data"
    iis: Annotated[bool, Widget("checkbox", help="impulse indicators: an outlier in one period")] = True
    sis: Annotated[bool, Widget("checkbox", help="step indicators: a shift in the level from a date on")] = False
    t_pval: Annotated[float, Widget("number", min=0.00001, max=0.2, help="target size: the share of indicators kept by chance; about 1/T")] = 0.001
    blocks: Annotated[int, Widget("number", min=1, max=20, help="blocks of indicators searched in turn (2: split-half)")] = 2
    name: str = "saturation"

    def __post_init__(self) -> None:
        try:  # older forms saved this field as text ('2'): the number
            object.__setattr__(self, "blocks", whole_number(self.blocks, 2))
        except SpecificationError:
            pass  # left for validate to report

    def validate(self, session: Session) -> list[str]:
        problems = _gum_problems(session, self.fit, self.data)
        if not (self.iis or self.sis):
            problems.append("tick impulse indicators, step indicators or both")
        if not isinstance(self.blocks, int) or isinstance(self.blocks, bool) or self.blocks < 1:
            problems.append(f"blocks is a whole number of 1 or more, not {self.blocks!r}")
        return problems

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:isat", output=self.name, recorded_by=self.command_id, model=Ref(self.fit), data=Ref(self.data),
                         iis=bool(self.iis), sis=bool(self.sis), t_pval=float(self.t_pval), blocks=int(self.blocks))


@positional()
@command(menu="Estimate/Transfer function (intervention model)...")
@dataclass(frozen=True)
class FitTransferFunction(Command):
    """The effect of an intervention or an input series with dynamics: rational transfer functions with ARIMA errors.

    Each input is an intervention, written from its date: step("2011Q1") from that period on, pulse("2011Q1") for one
    period, ramp, temporary(date, decay=d) or seasonal_pulse, or a series of the data. Its effect is
    omega / (1 - delta L) applied to it when it decays (Decay inputs), omega alone otherwise: a pulse that decays is a
    temporary effect, a step that decays builds up gradually to its long-run level omega / (1 - delta). The disturbance
    is an ARIMA(p, d, q)(P, D, Q). Everything is estimated by exact maximum likelihood.

    The result gives the effect path (permanent and temporary parts, cumulative), the counterfactual (the series
    without the interventions), and forecasts that carry the effects as they unwind.
    """

    maturity: ClassVar[str] = "experimental"
    example: ClassVar[str] = """
        from pymetrix import Dataset, Transfer, TransferFunction

        data = Dataset.example("sample_macro").derive(dc="100 * dlog(c)")
        tf = TransferFunction("dc", inputs=['step("2008Q3")', Transfer('pulse("2008Q3")', den=1)], order=(1, 0, 0)).fit(data)
        print(tf.summary())                 # omegas, the decay delta, ARIMA terms
        tf.effects(horizon=8)               # the effect path: permanent, temporary, cumulative
        tf.forecast(horizon=8)              # carries the effects as they unwind
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "the omegas and deltas of each input, the ARIMA terms and the variance"),
        ("Transfer functions", "each input's impact, decay and long-run gain"),
        ("Effects", "the effect path into the forecast periods: total, permanent and temporary parts, cumulative"),
        ("Graph", "the series, its counterfactual without the interventions, the forecast, and the effect"),
    )
    topics: ClassVar[tuple[str, ...]] = ("interventions",)

    series: Annotated[str, Widget("series", depends_on="data", help="the series whose response is modelled")]
    inputs: Annotated[str, Widget("text", help='interventions or input series, separated by commas, e.g. step("2011Q1"), pulse("2011Q1")')]
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    decay: Annotated[str, Widget("text", help="the inputs (as written above) whose effect decays: a first-order delta (den = 1)")] = ""
    order: Annotated[str, Widget("text", help="p, d, q of the disturbance")] = "1, 0, 0"
    seasonal_order: Annotated[str, Widget("text", advanced=True, help="P, D, Q of the disturbance")] = "0, 0, 0"
    trend: Annotated[Literal["auto", "n", "c", "t", "ct"], Widget("choice", help="auto: a constant without differencing, none with it")] = "auto"
    start: Annotated[str, Widget("period", group="Sample", help="first period of the sample (empty = the first available)")] = ""
    end: Annotated[str, Widget("period", group="Sample", help="last period of the sample (empty = the last available)")] = ""
    name: str = "tf"

    def _spec(self) -> Any:
        from ..interventions import Transfer, TransferFunction
        from .arima import _triple

        inputs = _list(self.inputs)
        decaying = {s.replace(" ", "") for s in _list(self.decay)}
        unknown = decaying - {i.replace(" ", "") for i in inputs}
        if unknown:
            raise SpecificationError(f"decay: {', '.join(sorted(unknown))} is not among the inputs")
        transfers = tuple(Transfer(i, den=1) if i.replace(" ", "") in decaying else i for i in inputs)
        return TransferFunction(self.series, inputs=transfers, order=_triple(self.order, "order"), seasonal_order=_triple(self.seasonal_order, "seasonal order"),
                                trend=self.trend)

    def validate(self, session: Session) -> list[str]:
        if not _list(self.inputs):
            return ["give at least one input: an intervention such as step(\"2011Q1\"), or a series"]
        try:
            self._spec()
        except SpecificationError as exc:
            return [str(exc)]
        return []

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref
        from .arima import _span

        return make_call("pymetrix:transfer_function.fit", self._spec(), output=self.name, recorded_by=self.command_id, data=Ref(self.data),
                         span=_span(self.start, self.end))

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()
