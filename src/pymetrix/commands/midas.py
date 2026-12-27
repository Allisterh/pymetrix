"""The MIDAS dialog."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from .registry import Command, Widget, command
from .._positional import positional

if TYPE_CHECKING:
    from .session import Session


@positional()
@command(menu="Estimate/MIDAS (mixed frequency)...")
@dataclass(frozen=True)
class FitMIDAS(Command):
    """Regress a low-frequency series (quarterly GDP) on high-frequency indicators (monthly), through lag weights.

    Exponential Almon and Beta weights describe many monthly lags with two parameters each; unrestricted estimates
    every lag. Data short at the end lets you build a nowcast as the quarter's months arrive. The result's
    nowcast() gives the series for every quarter the indicators cover.

    The weighting scheme is the main modelling choice. Exponential Almon and Beta weights let many lags enter with few
    parameters, which keeps the model parsimonious when the low-frequency sample is short, but impose a smooth lag
    shape; unrestricted MIDAS estimates every lag freely and suits a small frequency gap (monthly to quarterly) and
    few lags. Inspect the estimated lag weights: they show which months carry the information. Series should be
    stationary (growth rates). Evaluate nowcasts out of sample with the high-frequency lag set to mimic the data
    available at the time.

    Masked periods (under Advanced) leave those quarters out of the estimation sample, e.g. 2020-03 to 2021-06 for
    the pandemic (a quarter is masked when any of its months is): ranges and single periods separated by semicolons.
    Their values are still used as lags.

    The estimation sample is the low-frequency data's active sample, the same as trimming the data to it, as for other
    estimators; Estimation start and Estimation end replace it. The result's provenance records the periods used.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("midas", "temporal-disaggregation")

    formula: Annotated[str, Widget("formula", help="e.g. gdp ~ ip + sales (high-frequency series names)")]
    low: Annotated[str, Widget("object", source="Dataset", help="the low-frequency data (e.g. quarterly)")]
    high: Annotated[str, Widget("object", source="Dataset", help="the high-frequency data (e.g. monthly)")] = "data"
    lags: Annotated[int, Widget("number", min=2, max=60, help="high-frequency lags of each indicator, e.g. 12 months; with unrestricted weights each costs a parameter")] = 12
    weights: Annotated[Literal["exp_almon", "beta", "unrestricted"], Widget("choice", help="lag weights: exp_almon or beta (two parameters each, smooth) or unrestricted (one per lag)")] = "exp_almon"
    ar: Annotated[int, Widget("number", min=0, max=8, help="lags of the low-frequency dependent variable, for persistence; 0 = none")] = 0
    high_lag: Annotated[int, Widget("number", min=0, max=24, advanced=True, help="high-frequency periods missing at the end (nowcasting)")] = 0
    start: Annotated[str, Widget("period", group="Sample",
                                 help="first period of the estimation sample (empty = from the low-frequency data's active sample)")] = ""
    end: Annotated[str, Widget("period", group="Sample",
                               help="last period of the estimation sample (empty = to the end of the low-frequency data's active sample)")] = ""
    name: str = "midas"
    mask: Annotated[str, Widget("text", advanced=True, help="periods left out of the estimation sample, e.g. 2020-03 to 2021-06; "
                                                            "ranges and periods separated by semicolons; empty = none")] = ""

    def _spec(self) -> Any:
        from ..midas import MIDAS
        from .nowcast import _mask

        if _mask(self.mask):
            return MIDAS(self.formula, lags=self.lags, weights=self.weights, ar=self.ar, high_lag=self.high_lag, mask=_mask(self.mask))
        return MIDAS(self.formula, lags=self.lags, weights=self.weights, ar=self.ar, high_lag=self.high_lag)

    def validate(self, session: Session) -> list[str]:
        from .nowcast import _mask_errors

        missing = [n for n in (self.low, self.high) if n not in session.objects]
        return [f"no dataset named {n!r}" for n in missing] + _mask_errors(self.mask)

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref
        from .nowcast import _span

        span = _span(self.start, self.end)  # written only when set: older steps replay unchanged
        return make_call("pymetrix:midas.fit", self._spec(), output=self.name, recorded_by=self.command_id,
                         low=Ref(self.low), high=Ref(self.high), **({"span": span} if span else {}))

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()
