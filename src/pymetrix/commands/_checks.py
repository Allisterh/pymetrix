"""Checks a dialog runs before OK (a command's ``validate``): the datasets and series it names exist, a formula's
series are in its data, and periods are written at the data's frequency."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .session import Session

_WORDS = {"and", "or", "not", "na", "nan", "inf"}  # words of the formula language, not series
_SERIES = re.compile(r"(?<![\w.])([A-Za-z_][A-Za-z0-9_]*)(?![\w(]|\s*\()")


def formula_series(text: str) -> list[str]:
    """The series a formula or expression names, in order: each name not called as a function (``dlog(gdp)*400`` ->
    ``gdp``; ``c ~ y + y[-1]`` -> ``c, y``)."""
    return [n for n in dict.fromkeys(_SERIES.findall(str(text or ""))) if n.lower() not in _WORDS]


def dataset(session: Session, name: str, what: str = "data") -> tuple[Any, list[str]]:
    """The dataset named ``name``, or None and why not."""
    obj = session.objects.get(str(name or "").strip())
    if obj is None:
        return None, [f"no dataset named {name!r} for the {what}" if name else f"choose the {what}"]
    if not hasattr(obj, "names") or not hasattr(obj, "frame"):
        return None, [f"{name} is not a dataset"]
    return obj, []


def missing_series(data: Any, name: str, names: list[str]) -> list[str]:
    """``no series 'x' in data`` for each of ``names`` the dataset lacks."""
    known = set(getattr(data, "names", ()))
    return [f"no series {n!r} in {name}" for n in names if n not in known]


def frequency(data: Any) -> str | None:
    """A dataset's frequency as a letter (Y, Q, M, W, D), or None when its time is not periods."""
    import pandas as pd

    index = getattr(data, "frame", pd.DataFrame()).index
    if isinstance(index, pd.MultiIndex):
        index = index.get_level_values(-1)
    if not isinstance(index, pd.PeriodIndex):
        return None
    letter = index.freqstr[:1].upper()
    return "Y" if letter == "A" else "D" if letter == "B" else letter


def period_problems(data: Any, values: dict[str, str]) -> list[str]:
    """Each period (by its label) that cannot be read at the data's frequency, and a first after a last."""
    import pandas as pd

    freq = frequency(data)
    if freq is None:
        return []
    read: dict[str, Any] = {}
    problems = []
    for label, text in values.items():
        if not str(text or "").strip():
            continue
        try:
            read[label] = pd.Period(str(text).strip(), freq=freq)
        except (ValueError, TypeError):
            problems.append(f"{label} is a period of the data's frequency ({freq}), e.g. {_example(freq)}, not {text!r}")
    labels = list(values)
    if len(labels) == 2 and all(k in read for k in labels) and read[labels[0]] > read[labels[1]]:
        problems.append(f"{labels[0]} ({values[labels[0]]}) is after {labels[1]} ({values[labels[1]]})")
    return problems


def _example(freq: str) -> str:
    return {"Y": "2020", "Q": "2020Q1", "M": "2020-01", "W": "2020-01-06", "D": "2020-01-06"}.get(freq, "2020")
