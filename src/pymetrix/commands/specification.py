"""The specification sensitivity dialog: one result across samples, lags, deterministic terms, ranks, orderings,
controls and estimators (``pymetrix.sensitivity``)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from ..errors import SpecificationError
from .registry import Command, Widget, command
from .._positional import positional

if TYPE_CHECKING:
    from .session import Session

_KINDS = {"FittedEquation": "equation", "FittedVAR": "var", "FittedVECM": "vecm", "FittedLocalProjection": "lp"}


def _items(text: str, sep: str = ",") -> list[str]:
    return [s.strip() for s in str(text or "").split(sep) if s.strip()]


def _number_or_word(text: str) -> int | str:
    return int(text) if re.fullmatch(r"-?\d+", text) else text.lower()


@positional()
@command(menu="Estimate/Specification sensitivity...")
@dataclass(frozen=True)
class SpecificationSensitivity(Command):
    """Does the result survive other specifications? Fit the model again for every combination of the choices given,
    and compare one number (or one response path) across them.

    Start from a fitted equation, VAR, VECM or local projection: it is the base specification, and each choice
    changes one thing about it. Lags: numbers, or aic or bic to let the criterion choose. Samples: spans such as
    2000Q1:2019Q4 or 2005Q1: (open at the end), separated by semicolons, or rolling or recursive windows over the
    base's sample. Deterministic terms: an equation's or VAR's n, c, ct, cs or cts (none, constant, trend,
    seasonals), a VECM's n, ci, co, coli or colo. Ranks: a VECM's cointegration ranks. Orderings: Cholesky orderings
    of a VAR or VECM, separated by semicolons. Controls: sets of extra regressors (a VAR's exogenous terms), separated by
    semicolons, none for the base's own. Estimators: ols, white or hac (a local projection's hac or white).

    The quantity is a coefficient, an impulse response at a horizon or its whole path, a long-run effect (an equation's
    long-run multiplier; a VAR's long-run response), or a forecast at a date. The result gives each specification's
    estimate with its interval, information criteria and diagnostics; the specification curve (the estimates sorted,
    with the choices each one makes below); the shares with the base's sign and significant; and which choice moves
    the estimate most. The lowest-criterion specification is marked as one among the others, not as the answer.
    """

    maturity: ClassVar[str] = "experimental"
    example: ClassVar[str] = """
        from pymetrix import VAR, Dataset, specification_grid
        from pymetrix.sensitivity import irf

        data = Dataset.example("sample_macro").derive(dy="100*dlog(y)", dc="100*dlog(c)", di="100*dlog(i)")
        var = VAR(["dy", "dc", "di"], lags=2).fit(data)
        grid = specification_grid(var, data, vary={"lags": [1, 2, 4, "bic"], "sample": [(None, None), ("2005Q1", None)],
                                                   "identification": [["dy", "dc", "di"], ["di", "dc", "dy"]]},
                                  quantity=irf("di", "dy", horizon=4))   # the response of dy to a shock to di, 4 quarters on
        print(grid.summary())       # the share with the base's sign, the share significant, median and range
        grid.by_dimension()         # the mean by each choice, and each dimension's share of the variance
        grid.curve()                # the specification curve
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "the share of specifications with the base's sign and significant, the median and range, the dimension that moves the estimate most"),
        ("Graph", "the specification curve: the estimates sorted with their intervals, the base and the lowest-criterion one marked; below, each one's choices"),
        ("Paths", "for a response path: every specification's response, the base's highlighted"),
        ("Specifications", "a row per specification: its choices, the estimate, se, interval, significance, criteria, diagnostics and any error"),
        ("By choice", "the estimate's mean, median and range by each choice, and each dimension's share of the variance"),
    )
    topics: ClassVar[tuple[str, ...]] = ("specification-sensitivity",)

    fit: Annotated[str, Widget("object", source="FittedEquation,FittedVAR,FittedVECM,FittedLocalProjection",
                               help="the base specification: a fitted equation, VAR, VECM or local projection")]
    data: Annotated[str, Widget("object", source="Dataset", help="the data it was fitted to")] = "data"
    quantity: Annotated[Literal["coefficient", "response at a horizon", "response path", "long-run effect", "forecast"],
                        Widget("choice", help="what each specification is reduced to")] = "coefficient"
    variable: Annotated[str, Widget("text", help="the coefficient, the responding variable, the variable whose long-run effect "
                                                 "(an equation's regressor) or forecast is compared")] = ""
    shock: Annotated[str, Widget("text", help="the shock (a VAR's or VECM's variable or shock; empty for a local projection's own)")] = ""
    horizon: Annotated[int, Widget("number", min=0, max=200, help="the response's horizon; for a path, the last horizon")] = 8
    at: Annotated[str, Widget("period", help="the forecast's date")] = ""
    lags: Annotated[str, Widget("text", group="Choices", help="lags to try, e.g. 1, 2, 4, bic")] = ""
    samples: Annotated[str, Widget("text", group="Choices", help="spans separated by semicolons, e.g. 2000Q1:2019Q4; 2005Q1:")] = ""
    windows: Annotated[Literal["none", "rolling", "recursive"], Widget("choice", group="Choices",
                                                                       help="windows over the base's sample, instead of spans")] = "none"
    window: Annotated[int, Widget("number", min=2, max=10_000, group="Choices", show_if=("windows", ("rolling", "recursive")),
                                  help="the window's length in periods (recursive: the first window's)")] = 40
    window_step: Annotated[int, Widget("number", min=1, max=1000, group="Choices", show_if=("windows", ("rolling", "recursive")),
                                       help="periods between one window and the next")] = 4
    deterministic: Annotated[str, Widget("text", group="Choices", help="e.g. c, ct (an equation's or VAR's n, c, ct, cs, cts; "
                                                                       "a VECM's n, ci, co, coli, colo)")] = ""
    ranks: Annotated[str, Widget("text", group="Choices", help="a VECM's cointegration ranks, e.g. 1, 2")] = ""
    orderings: Annotated[str, Widget("text", group="Choices", help="Cholesky orderings separated by semicolons, e.g. y, pi, r; pi, y, r")] = ""
    controls: Annotated[str, Widget("text", group="Choices", help="sets of extra regressors separated by semicolons, "
                                                                  "none for the base's own, e.g. none; oil; oil, fx")] = ""
    methods: Annotated[str, Widget("text", group="Choices", help="estimators, e.g. ols, hac (white; a local projection's hac, white)")] = ""
    draws: Annotated[int, Widget("number", min=0, max=10_000, advanced=True,
                                 help="bootstrap draws for a VAR's or VECM's response interval; 0 = none")] = 0
    alpha: Annotated[float, Widget("number", min=0.001, max=0.5, step=0.01, advanced=True,
                                   help="1 - the intervals' coverage, e.g. 0.05 for 95%")] = 0.05
    criterion: Annotated[Literal["bic", "aic"], Widget("choice", advanced=True, help="the information criterion marked")] = "bic"
    workers: Annotated[int, Widget("number", min=1, max=64, advanced=True,
                                   help="parallel processes; each starts by importing pymetrix, so more pays for slow fits")] = 1
    name: str = "sensitivity"

    def _kind(self, session: Session) -> str:
        return _KINDS.get(type(session.objects.get(self.fit)).__name__, "")

    def vary(self) -> dict[str, Any]:
        """The choices, as specification_grid takes them."""
        from ..sensitivity import Windows

        out: dict[str, Any] = {}
        if _items(self.lags):
            out["lags"] = [_number_or_word(v) for v in _items(self.lags)]
        if self.windows != "none":
            if self.samples.strip():
                raise SpecificationError("give spans or windows, not both")
            out["sample"] = Windows(kind=self.windows, size=int(self.window), step=int(self.window_step))
        elif _items(self.samples, ";"):
            spans = []
            for part in _items(self.samples, ";"):
                if ":" not in part:
                    raise SpecificationError(f"a span is first:last, e.g. 2000Q1:2019Q4 or 2005Q1: (open at the end), not {part!r}")
                a, b = (x.strip() or None for x in part.split(":", 1))
                spans.append((a, b))
            out["sample"] = spans
        if _items(self.deterministic):
            out["deterministic"] = _items(self.deterministic)
        if _items(self.ranks):
            out["rank"] = [_number_or_word(v) for v in _items(self.ranks)]
        if _items(self.orderings, ";"):
            out["identification"] = [_items(o) for o in _items(self.orderings, ";")]
        if _items(self.controls, ";"):
            out["controls"] = [() if part.lower() == "none" else tuple(_items(part)) for part in _items(self.controls, ";")]
        if _items(self.methods):
            out["method"] = [m.lower() for m in _items(self.methods)]
        return out

    def _quantity(self) -> Any:
        from ..sensitivity import EstimateOf, ForecastAt, LongRunEffect, ResponseAt

        if self.quantity == "coefficient":
            return EstimateOf(self.variable.strip())
        if self.quantity in ("response at a horizon", "response path"):
            path = self.quantity == "response path"
            return ResponseAt(self.shock.strip(), self.variable.strip(), horizon=None if path else int(self.horizon),
                              periods=int(self.horizon) if path else None, cumulative=False, draws=int(self.draws), seed=0)
        if self.quantity == "long-run effect":
            return LongRunEffect(self.variable.strip(), self.shock.strip())
        return ForecastAt(self.variable.strip(), self.at.strip(), start=None, dynamic=True)

    def validate(self, session: Session) -> list[str]:
        if self.fit not in session.objects:
            return [f"no object named {self.fit!r}"]
        kind = self._kind(session)
        if not kind:
            return [f"{self.fit} is not a fitted equation, VAR, VECM or local projection"]
        if self.data not in session.objects:
            return [f"no object named {self.data!r}"]
        problems = []
        try:
            if not self.vary():
                problems.append("give at least one set of choices: lags, samples or windows, deterministic terms, ranks, "
                                "orderings, controls or estimators")
        except SpecificationError as exc:
            problems.append(str(exc))
        if not self.variable.strip() and not (kind == "lp" and self.quantity.startswith("response")):
            problems.append("name the variable: the coefficient, the responding variable, or the variable forecast")
        if self.quantity.startswith("response") and kind != "lp" and not self.shock.strip():
            problems.append("name the shock: the response is to a shock to it")
        if self.quantity == "forecast" and not self.at.strip():
            problems.append("give the forecast's date")
        if self.quantity == "coefficient" and kind == "lp":
            problems.append("a local projection's quantity is its response: choose response at a horizon or response path")
        return problems

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra: dict[str, Any] = {}
        if self.alpha != 0.05:
            extra["alpha"] = float(self.alpha)
        if self.criterion != "bic":
            extra["criterion"] = self.criterion
        if self.workers > 1:
            extra["workers"] = int(self.workers)
        return make_call("pymetrix:specification_grid", output=self.name, recorded_by=self.command_id, base=Ref(self.fit),
                         data=Ref(self.data), vary=self.vary(), quantity=self._quantity(), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()
