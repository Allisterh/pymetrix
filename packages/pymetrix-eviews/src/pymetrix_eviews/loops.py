"""EViews's numeric ``for`` loops in translated programs (``import pymetrix_eviews.loops as eviews_loops``).

EViews's Command and Programming Reference ("Control of Execution", the FOR loop) says how such a loop steps: the
body runs first with the start value, unless that is already past the end; then the control variable is incremented
by the step and compared with the end, and the loop stops once the end is exceeded. So after a loop that ran to its
end, the control variable holds the first value past the end (the last value plus the step); after a loop that ran
zero times, the start value; and after ``exitloop``, the value it had when the loop was left. Bounds and steps need
not be whole numbers (``for !x = 0.5 to 2`` runs 0.5 and 1.5).

``Steps`` counts such a loop: ``start + k * step`` for k = 0, 1, ..., so no rounding error builds up over the passes
(EViews adds the step each time, and its reference warns that a step such as 0.1 can then stop a loop one pass early;
here ``for !x = 0 to 0.3 step 0.1`` runs 0, 0.1, 0.2, 0.3). ``Steps.after`` is the value EViews leaves in the control
variable, as the translated script sets it after the loop. ``whole`` is the check that scripts translated by earlier versions
of this plugin use; it is kept so that they still run.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

from pymetrix.errors import SpecificationError

__all__ = ["Steps", "whole"]

_TOLERANCE = 1e-9  # of a step: an end reached up to rounding is reached (0.3 / 0.1 is 2.9999999999999996)


def _number(value: Any, what: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise SpecificationError(f"a for loop's {what} is {value!r}, not a number") from None
    if not math.isfinite(number):
        raise SpecificationError(f"a for loop's {what} is {value!r}: it must be a number (not NA)")
    return number


class Steps:
    """The values of EViews's ``for !x = start to end step step``: iterate over it, then read ``after``.

    >>> loop = Steps(0.5, 2)
    >>> list(loop), loop.after
    ([0.5, 1.5], 2.5)
    """

    def __init__(self, start: Any, end: Any, step: Any = 1) -> None:
        self.start, self.end, self.step = _number(start, "start"), _number(end, "end"), _number(step, "step")
        if self.step == 0:
            raise SpecificationError("a for loop's step is 0: it would never end")
        self.whole = self.start.is_integer() and self.step.is_integer()  # values are whole: give ints (x{!i} is x1, not x1.0)
        self.passes = max(0, math.floor((self.end - self.start) / self.step + _TOLERANCE) + 1)
        self.after: float | int = self.value(0)  # a loop that runs zero times leaves the start value

    def value(self, k: int) -> float | int:
        """The k-th value (from 0): start + k * step, as an int when whole, else without rounding noise (0.3, not
        0.30000000000000004)."""
        v = self.start + k * self.step
        return int(v) if self.whole else float(f"{v:.15g}")

    def __iter__(self) -> Iterator[float | int]:
        for k in range(self.passes):
            self.after = self.value(k)  # where exitloop leaves it
            yield self.after
        self.after = self.value(self.passes)  # ran to the end: one step past the last value

    def __eq__(self, other: object) -> bool:  # the same loop, stopped at the same place (a script and its steps agree)
        if not isinstance(other, Steps):
            return NotImplemented
        return (self.start, self.end, self.step, self.after) == (other.start, other.end, other.step, other.after)

    __hash__ = None  # type: ignore[assignment]  # it changes as it is iterated

    def __repr__(self) -> str:
        return f"Steps({self.start:g}, {self.end:g}, {self.step:g})"


def whole(value: Any, what: str = "bound") -> int:
    """``value``, a ``for`` loop's start, end or step, as a whole number; a ``SpecificationError`` when it is not one
    (or is missing). Used by scripts translated before ``Steps``."""
    number = float(value)
    if number != number or not number.is_integer():
        raise SpecificationError(f"a for loop's {what} is {value!r}, not a whole number: the translated loop counts with "
                                 "Python's range, which takes whole numbers (EViews would step through the numbers in "
                                 "between); round it in the program (@round) or loop over whole numbers")
    return int(number)
