"""Dialogs for policy: Model > Policy > Optimal policy, Optimal simple rule and Policy rule benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from pymetrix.errors import SpecificationError
from pymetrix.extension import Command, Widget, command, migration

if TYPE_CHECKING:
    from pymetrix.commands import Session

_LOSS_HELP = "weights of the loss, e.g. pi=1, y=0.25 (the instrument too, to penalise its moves)"


def _weights(text: str) -> dict[str, float]:
    from pymetrix.extension import dialog_values as _calibration

    return _calibration(text)


def _names(text: str) -> list[str]:
    return [s.strip() for s in text.split(",") if s.strip()]


@command(menu="Model/Optimal policy...", id="pymetrix:solve_optimal_policy")
@dataclass(frozen=True)
class SolveOptimalPolicy(Command):
    """Set the policy instrument optimally, minimising a quadratic loss, under commitment (from the timeless
    perspective) or discretion, in place of the model's policy rule.

    The loss is the discounted sum of weighted squares of the variables named (e.g. pi=1, y=0.25). The equation that
    determines the instrument is dropped; name it if the instrument is not its target. The result shows the loss,
    the responses to shocks and the decision rules (under commitment with the Lagrange multipliers as states).
    """
    maturity: ClassVar[str] = "experimental"

    topics: ClassVar[tuple[str, ...]] = ("forward-looking-models",)

    source: Annotated[str, Widget("object", source="Template,DynareModel", help="a template, Dynare or IRIS model")]
    instrument: Annotated[str, Widget("text", help="the policy instrument, e.g. i")]
    loss: Annotated[str, Widget("text", help=_LOSS_HELP)]
    kind: Annotated[Literal["commitment", "discretion"], Widget("choice", help="commitment (timeless): policy honours promises about the future; discretion: re-optimised each period")] = "commitment"
    beta: Annotated[float, Widget("number", min=0.0001, max=0.9999, help="the policymaker's discount factor; usually the households' (0.99 for quarterly models)")] = 0.99
    rule: Annotated[str, Widget("text", advanced=True, help="the equation to replace, if the instrument is not its target")] = ""
    name: str = "optimal"

    def validate(self, session: Session) -> list[str]:
        if self.source not in session.objects:
            return [f"no model named {self.source!r}"]
        try:
            weights = _weights(self.loss)
        except ValueError as exc:
            return [str(exc)]
        return [] if weights else ["give the loss weights, e.g. pi=1, y=0.25"]

    def to_call(self) -> Any:
        from pymetrix.extension import make_call
        from pymetrix.extension import Ref

        return make_call("pymetrix:optimal_policy", output=self.name, recorded_by=self.command_id, obj=Ref(self.source),
                         instrument=self.instrument.strip(), loss=_weights(self.loss), kind=self.kind, beta=self.beta,
                         rule=self.rule.strip() or None)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Model/Optimal simple rule...", id="pymetrix:optimal_simple_rule")
@dataclass(frozen=True)
class OptimalSimpleRule(Command):
    """Choose the coefficients of the model's policy rule to minimise the weighted unconditional variances
    (Dynare's osr). Coefficients that leave no unique stable solution are ruled out; bounds keep the search in a
    sensible region (e.g. phi_pi above one).

    The loss is the weighted sum of the variables' unconditional variances, so it depends on the model's shock
    variances: the best rule is best for the shocks the model has, and changes if their relative sizes change.
    Unlike fully optimal policy, a simple rule responds only to the variables it names, which makes it easier to
    communicate and less dependent on the model being right. Penalise the instrument (give it a weight) or bound the
    coefficients, or the search may push them to implausibly large values that make policy very aggressive. The
    search is numerical (Nelder-Mead from the model's current coefficients, then a bounded refinement) and may find a
    local minimum, so check that the result is stable when the bounds or the model's coefficients change.
    """
    maturity: ClassVar[str] = "experimental"

    topics: ClassVar[tuple[str, ...]] = ("forward-looking-models",)

    source: Annotated[str, Widget("object", source="Template,DynareModel", help="a template, Dynare or IRIS model")]
    params: Annotated[str, Widget("text", help="parameters of the policy rule to choose, e.g. phi_pi, phi_y; the others keep their values")]
    loss: Annotated[str, Widget("text", help=_LOSS_HELP)]
    lower: Annotated[str, Widget("text", help="lower bounds, e.g. phi_pi=1.01 (the Taylor principle), phi_y=0", group="Bounds")] = ""
    upper: Annotated[str, Widget("text", help="upper bounds, e.g. phi_pi=10, phi_y=5", group="Bounds")] = ""
    name: str = "best_rule"

    def _bounds(self) -> dict[str, tuple[float, float]]:
        lo, hi = _weights(self.lower), _weights(self.upper)
        return {p: (lo.get(p, float("-inf")), hi.get(p, float("inf"))) for p in _names(self.params) if p in lo or p in hi}

    def validate(self, session: Session) -> list[str]:
        if self.source not in session.objects:
            return [f"no model named {self.source!r}"]
        if not _names(self.params):
            return ["name the coefficients to choose"]
        try:
            weights, _ = _weights(self.loss), self._bounds()
        except ValueError as exc:
            return [str(exc)]
        return [] if weights else ["give the loss weights, e.g. pi=1, y=0.25"]

    def to_call(self) -> Any:
        from pymetrix.extension import make_call
        from pymetrix.extension import Ref

        return make_call("pymetrix:osr", output=self.name, recorded_by=self.command_id, obj=Ref(self.source),
                         params=_names(self.params), loss=_weights(self.loss), bounds=self._bounds() or None)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


def _number_or_series(text: str) -> float | str:
    """A field that takes a number (2) or a series name (rr_bar)."""
    text = text.strip()
    try:
        return float(text)
    except ValueError:
        return text


_CUSTOM_COLUMNS = (("Name", "text"), ("Form", (("level", "Level"), ("difference", "First difference")), "level"),
                   ("Inflation response (a)", "number", "0.5"), ("Output-gap response (b)", "number", "0.5"),
                   ("Smoothing", "number", "0"))
_CUSTOM_HELP = ("rules of your own, a row each: in levels, R = rho R[-1] + (1 - rho)(r* + pi + a (pi - pi*) + b gap); in first "
                "differences, R = R[-1] + a (pi - pi*) + b (gap - gap a year earlier), with no smoothing. As text: "
                "name: level, a, b, rho; name: difference, a, b, 0")


def _custom_rules(text: str) -> dict[str, dict[str, Any]]:
    """The custom= rules of a table of them (``name: level or difference, a, b, rho; ...``), in the rows' order."""
    from pymetrix.extension import table_rows

    out: dict[str, dict[str, Any]] = {}
    for name, form, *numbers in table_rows(text, len(_CUSTOM_COLUMNS)):
        if not name:
            continue
        if form not in ("level", "difference", ""):
            raise SpecificationError(f"your rule {name!r}: the form is level or difference, not {form!r}")
        values = []
        for (label, *_), number, default in zip(_CUSTOM_COLUMNS[2:], numbers, ("0.5", "0.5", "0")):
            try:
                values.append(float(number or default))
            except ValueError:
                raise SpecificationError(f"your rule {name!r}: {label} must be a number, not {number!r}") from None
        if name in out:
            raise SpecificationError(f"two of your rules are named {name!r}: give each its own name")
        rule: dict[str, Any] = {"inflation": values[0], "gap": values[1], "smoothing": values[2]}
        if form == "difference":
            rule["difference"] = True
        out[name] = rule
    return out


@command(menu="Model/Policy rule benchmarks...", id="pymetrix:policy_rule_benchmarks")
@dataclass(frozen=True)
class PolicyRuleBenchmarks(Command):
    """The policy rate that simple monetary policy rules prescribe, period by period, beside the actual rate: the
    benchmarks the Federal Reserve's Monetary Policy Report publishes, and the range across them.

    Give the policy rate, four-quarter inflation (the Fed uses core PCE) and the slack: the output gap, or the
    unemployment rate with its longer-run level (turned into a gap by Okun's law, 2 x (u* - u)). The inflation target
    and the neutral real rate are numbers or series (a Laubach-Williams estimate, or a QPM's rr_bar). The rules: Taylor
    (1993) and the balanced approach (twice the response to the gap), the adjusted Taylor rule (held at the effective
    lower bound until the accommodation the bound denied is made up), the inertial rule (0.85 of last quarter's rate,
    0.15 of the balanced approach) and the first-difference rule (last quarter's rate moved by the inflation gap and the
    change in the gap over the year). Vintages make the prescriptions real time: each period's data as first published.
    The window shows the latest prescriptions, the chart of the actual rate with each rule and the range, the
    prescriptions and deviations by period, the inputs and each rule's formula.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, policy_rules, templates

        filtered = templates.qpm().system().filter(Dataset.example("sample_open_economy"))   # QPM's gaps and trends
        rules = policy_rules(filtered, rate="rs", inflation="pi4", gap="y_gap", inflation_target="pi_tar",
                             neutral_rate="rr_bar")
        rules.summary()          # the last quarter: each rule, the actual rate's deviation, the range
        rules.plot()             # the actual rate, each rule and the shaded range
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "the last period: each rule's prescription, the actual rate less it, and the lowest, median and highest rule"),
        ("Graph", "the actual rate, each rule's prescription and the range across the rules"),
        ("Prescriptions, Deviations", "by period: the actual rate, each rule, the range; the actual rate less each rule"),
        ("Inputs, Rules", "inflation, the target, the neutral rate and the gap used; each rule's formula, source and parameters"),
    )
    topics: ClassVar[tuple[str, ...]] = ("policy-rules", "qpm")
    schema_version: ClassVar[int] = 2  # 2: the one rule of your own (custom_name...) became a table of rules (custom_rules)

    rate: Annotated[str, Widget("series", depends_on="data", label="Policy rate", help="the actual policy rate, in percent")]
    inflation: Annotated[str, Widget("series", depends_on="data", help="four-quarter inflation, in percent (the Fed uses core PCE)")]
    data: Annotated[str, Widget("object", source="Dataset", help="the dataset holding them (a QPM's filtered gaps and trends will do)")] = "data"
    slack: Annotated[Literal["gap", "unemployment"], Widget("choice", help="the output gap, or the unemployment rate and its longer-run level")] = "gap"
    gap: Annotated[str, Widget("series", depends_on="data", show_if=("slack", ("gap",)), label="Output-gap series",
                               help="the output gap, percent of potential output")] = ""
    unemployment: Annotated[str, Widget("series", depends_on="data", show_if=("slack", ("unemployment",)),
                                        help="the unemployment rate, in percent")] = ""
    long_run_unemployment: Annotated[str, Widget("text", show_if=("slack", ("unemployment",)), label="Longer-run unemployment",
                                                 help="u*: a number (4.2) or a series name")] = ""
    inflation_target: Annotated[str, Widget("text", help="pi*: a number (2) or a series name (a QPM's pi_tar)")] = "2"
    neutral_rate: Annotated[str, Widget("text", help="r*, the neutral real rate: a number or a series (a Laubach-Williams "
                                                     "estimate, a QPM's rr_bar)")] = "2"
    taylor: Annotated[bool, Widget("checkbox", group="Rules", label="Taylor (1993)", help="0.5 on the inflation gap and 0.5 on the output gap")] = True
    balanced_approach: Annotated[bool, Widget("checkbox", group="Rules", label="Balanced approach",
                                              help="0.5 on the inflation gap and 1.0 on the output gap")] = True
    adjusted_taylor: Annotated[bool, Widget("checkbox", group="Rules", label="Adjusted Taylor (1993)",
                                            help="the Taylor rule, held at the lower bound until the shortfall it caused is made up")] = True
    inertial: Annotated[bool, Widget("checkbox", group="Rules", help="last period's rate, moved part of the way to the balanced approach")] = True
    first_difference: Annotated[bool, Widget("checkbox", group="Rules", label="First difference",
                                             help="last period's rate moved by the inflation gap and the change in the gap over the year")] = True
    name: str = "rules"
    smoothing: Annotated[float, Widget("number", min=0.0, max=0.99, step=0.05, advanced=True,
                                       help="the inertial rule's weight on last period's rate")] = 0.85
    elb: Annotated[float, Widget("number", min=-2.0, max=5.0, step=0.125, advanced=True, label="Effective lower bound",
                                 help="the adjusted Taylor rule's floor, in percent (0.125: 12.5 basis points)")] = 0.125
    okun: Annotated[float, Widget("number", min=0.5, max=5.0, step=0.5, advanced=True, show_if=("slack", ("unemployment",)),
                                  label="Okun coefficient", help="the output gap per point of unemployment gap")] = 2.0
    custom_rules: Annotated[str, Widget("table", advanced=True, label="Your own rules",
                                        columns=_CUSTOM_COLUMNS, help=_CUSTOM_HELP)] = ""
    vintages: Annotated[str, Widget("object", source="VintageTable,VintageArchive", multiple=True, advanced=True, group="Real time",
                                    help="tables of vintages, one per input series (Vintages from ALFRED...): real-time prescriptions")] = ""
    as_of: Annotated[Literal["first", "days"], Widget("choice", advanced=True, group="Real time", label="Data as of",
                                                      help="each period's figures as first published, or as they stood some days after "
                                                           "the period ended")] = "first"
    days: Annotated[int, Widget("number", min=0, max=3650, advanced=True, group="Real time", show_if=("as_of", ("days",)),
                                help="days after the period's end")] = 30

    def _rules(self) -> list[str]:
        from pymetrix.extension import POLICY_RULES as RULES

        return [r for r in RULES if getattr(self, r)]

    def validate(self, session: Session) -> list[str]:
        from pymetrix import VintageArchive
        from pymetrix import VintageTable

        data = session.objects.get(self.data)
        if data is None:
            return [f"no object named {self.data!r}"]
        names = set(getattr(data, "names", ()))
        problems = [f"{self.data} has no series {n!r}" for n in (self.rate, self.inflation, self.gap if self.slack == "gap" else self.unemployment)
                    if n and n not in names]
        problems += [f"choose the {w}" for n, w in ((self.rate, "policy rate"), (self.inflation, "inflation series")) if not n]
        if self.slack == "gap" and not self.gap:
            problems.append("choose the output gap")
        if self.slack == "unemployment" and not (self.unemployment and self.long_run_unemployment.strip()):
            problems.append("choose the unemployment rate and give its longer-run level")
        for text in (self.inflation_target, self.neutral_rate, self.long_run_unemployment if self.slack == "unemployment" else ""):
            value = _number_or_series(text) if text.strip() else None
            if isinstance(value, str) and value not in names:
                problems.append(f"{value!r} is neither a number nor a series of {self.data}")
        try:
            custom = _custom_rules(self.custom_rules)
        except SpecificationError as error:
            problems.append(str(error))
            custom = {}
        if not self._rules() and not custom:
            problems.append("choose at least one rule")
        for n in _names(self.vintages):
            if not isinstance(session.objects.get(n), (VintageTable, VintageArchive)):
                problems.append(f"{n} is not a table of vintages")
        return problems

    def to_call(self) -> Any:
        from pymetrix.extension import make_call
        from pymetrix.extension import Ref
        from pymetrix.extension import POLICY_RULES as RULES

        extra: dict[str, Any] = {}
        if self.slack == "gap":
            extra["gap"] = self.gap
        else:
            extra.update(unemployment=self.unemployment, long_run_unemployment=_number_or_series(self.long_run_unemployment))
            if self.okun != 2.0:
                extra["okun"] = self.okun
        chosen = self._rules()
        if chosen != list(RULES):
            extra["rules"] = chosen
        custom = _custom_rules(self.custom_rules)
        if custom:
            extra["custom"] = custom
        if self.smoothing != 0.85:
            extra["smoothing"] = self.smoothing
        if self.elb != 0.125:
            extra["elb"] = self.elb
        tables = _names(self.vintages)
        if tables:
            extra["vintages"] = Ref(tables[0]) if len(tables) == 1 else [Ref(n) for n in tables]
            if self.as_of == "days":
                extra["vintage_lag"] = self.days
        return make_call("pymetrix:policy_rules", output=self.name, recorded_by=self.command_id, data=Ref(self.data), rate=self.rate,
                         inflation=self.inflation, inflation_target=_number_or_series(self.inflation_target or "2"),
                         neutral_rate=_number_or_series(self.neutral_rate or "2"), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@migration("pymetrix:policy_rule_benchmarks", 1)
def _custom_rule_table(fields: dict[str, Any]) -> dict[str, Any]:
    """Schema 2: the one rule of your own (custom_name, custom_inflation, custom_gap, custom_smoothing) became the first
    row of a table of rules, in levels, with the same coefficients: a step saved before replays as it ran."""
    name = str(fields.pop("custom_name", "") or "").strip()
    a, b, rho = (fields.pop(k, d) for k, d in (("custom_inflation", 0.5), ("custom_gap", 0.5), ("custom_smoothing", 0.0)))
    if name:
        fields["custom_rules"] = f"{name}: level, {float(a)!r}, {float(b)!r}, {float(rho)!r}"
    return fields
