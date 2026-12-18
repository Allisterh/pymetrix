"""The run-time check of translated ``for`` loops: a loop over numbers whose bounds are known only when the program
runs (``for !i = 1 to !n``, ``!n`` computed from data) counts with Python's ``range``, which takes whole numbers. The
translation (``translate_program``) leaves out a loop whose bounds it knows are not whole; one it cannot know runs
through ``whole``, which refuses a bound that turns out not to be whole, rather than letting ``int`` cut it (EViews
would step from 0.5 to 1.5; ``range(int(0.5), ...)`` would start at 0). The script imports it as
``import pymetrix_eviews.loops as eviews_loops``.
"""

from __future__ import annotations

from typing import Any

from pymetrix.errors import SpecificationError

__all__ = ["whole"]


def whole(value: Any, what: str = "bound") -> int:
    """``value``, a ``for`` loop's start, end or step, as a whole number; a ``SpecificationError`` when it is not one
    (or is missing)."""
    number = float(value)
    if number != number or not number.is_integer():
        raise SpecificationError(f"a for loop's {what} is {value!r}, not a whole number: the translated loop counts with "
                                 "Python's range, which takes whole numbers (EViews would step through the numbers in "
                                 "between); round it in the program (@round) or loop over whole numbers")
    return int(number)
