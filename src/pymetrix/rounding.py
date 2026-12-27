"""Rounding (heaping) in survey answers: which answers are exact multiples of round numbers, how common that is, and
how much it moves the average answer.

    rd = rounding_diagnostics(data, "expected_inflation", bases=(5, 10))    # answers in percent: 5%, 10%, ...
    rd.summary()                         # heaping rate at each base; mean and median with and without the rounders
    rd.by["tenure"]                      # rates by survey tenure (tenure=True: each respondent's 1st, 2nd... answer)
    data = data.with_series(**rd.flags)  # the 0/1 flags, for a regression with any estimator

An answer is rounded at base x when it is an exact multiple of x (McMahon, Petersen and Rholes 2026, equation 1:
R = 1{value mod x = 0}), in the answer's own units: a forecast of 10 is rounded at 5 when answers are in percent, not
when they are in basis points. ``scale`` converts the answers first (``scale=100`` checks percent answers on
basis-point bases), and ``tolerance`` absorbs the representation error of decimals (0.3 is not exactly three times 0.1
in binary). Zero is a multiple of every base, so it inflates every rate: ``zeros="drop"`` leaves zero answers out.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from ._api import api
from .errors import SpecificationError
from .output import Table
from ._maturity import maturity

__all__ = ["RoundingDiagnostics", "rounded", "rounding_diagnostics"]


def rounded(values: Any, base: float, scale: float = 1.0, tolerance: float = 1e-9) -> np.ndarray:
    """1.0 where ``values * scale`` is a multiple of ``base`` (within ``tolerance`` of a multiple, as a share of the base),
    0.0 where not, NaN where missing."""
    if not base or not np.isfinite(base) or base <= 0:
        raise SpecificationError(f"a rounding base is a positive number; got {base}")
    x = np.asarray(values, float) * float(scale) / float(base)
    out = (np.abs(x - np.round(x)) <= tolerance).astype(float)
    out[~np.isfinite(x)] = np.nan
    return out


def _label(base: float) -> str:
    return f"{base:g}"


@dataclass(frozen=True, eq=False)
class RoundingDiagnostics:
    """Heaping in a survey answer: the 0/1 ``flags`` (one column per base), the heaping ``rates`` overall, by group
    (``by``: one table per grouping), and the mean and median with and without the rounders (``means``)."""

    series: str
    values: pd.Series = field(repr=False)  # the answers used (after dropping zeros, if asked)
    flags: Mapping[str, pd.Series] = field(repr=False)  # name -> 0/1 flag on the data's rows (NaN where not used)
    bases: tuple[float, ...] = ()
    rates: pd.DataFrame = field(default_factory=pd.DataFrame)  # by base: answers, rounded, rate
    means: pd.DataFrame = field(default_factory=pd.DataFrame)  # by base: mean and median of all, non-rounders, rounders, differences
    by: Mapping[str, pd.DataFrame] = field(default_factory=dict)  # grouping -> its table
    zeros: str = "count"
    scale: float = 1.0
    tolerance: float = 1e-9
    zero_answers: int = 0
    provenance: Any = field(default=None, repr=False)

    stage = "estimate"

    def summary(self) -> Table:
        rows, index = [], []
        for b in self.bases:
            k = _label(b)
            r, m = self.rates.loc[k], self.means.loc[k]
            rows.append([int(r["answers"]), int(r["rounded"]), float(r["rate"]), float(m["mean"]), float(m["mean, non-rounders"]),
                         float(m["mean, rounders"]), float(m["mean less non-rounders' mean"]), float(m["median"]),
                         float(m["median, non-rounders"])])
            index.append(f"multiple of {k}")
        cols = ["answers", "rounded", "rate", "mean", "mean, non-rounders", "mean, rounders", "mean less non-rounders'", "median",
                "median, non-rounders"]
        zeros = (f"{self.zero_answers} zero answers left out (zeros='drop')" if self.zeros == "drop" else
                 f"{self.zero_answers} zero answers counted as rounded (a multiple of every base; zeros='drop' leaves them out)")
        scale = "" if self.scale == 1 else f" after multiplying the answers by {self.scale:g}"
        notes = (f"An answer is rounded at base x when it is a multiple of x{scale} (within {self.tolerance:g} of the base); {zeros}.",
                 "mean less non-rounders': how far the rounders move the average answer (the mean of all less the mean without them).",
                 "Groupings: " + (", ".join(self.by) if self.by else "none") + " (see .by).")
        return Table(cols, rows, index=index, index_name="", title=f"Rounding in {self.series}", notes=notes)

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The answers with their flags, one row per answer used."""
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        frame = pd.DataFrame({self.series: self.values})
        for name, flag in self.flags.items():
            frame[name] = flag.reindex(self.values.index)
        return frame

    def plot(self) -> Any:
        from .figures import Bars, Figure, Histogram, Panel

        panels = [Panel((Histogram(self.values.rename(self.series), bins=60, normal=False, label=self.series),),
                        title=f"Answers to {self.series}", legend=False)]
        for name, table in self.by.items():
            if len(table) > 1 and len(table) <= 60:
                k = _label(self.bases[0])
                rate = table[f"rate ({k})"]
                panels.append(Panel((Bars(pd.Series(rate.to_numpy(), index=[str(i) for i in rate.index]), f"share rounded at {k}"),),
                                    title=f"Share rounded at {k}, by {name}", legend=False))
                break
        return Figure(tuple(panels), title=f"Rounding in {self.series}")

    def __repr__(self) -> str:
        rates = ", ".join(f"{_label(b)}: {self.rates.loc[_label(b), 'rate']:.1%}" for b in self.bases)
        return f"<RoundingDiagnostics {self.series}: {len(self.values)} answers; rounded at {rates}>"


def _moments(x: pd.Series, flag: pd.Series) -> dict[str, float]:
    rounders, others = x[flag == 1], x[flag == 0]
    mean, median = float(x.mean()), float(x.median())
    m_other = float(others.mean()) if len(others) else np.nan
    return {"mean": mean, "mean, non-rounders": m_other, "mean, rounders": float(rounders.mean()) if len(rounders) else np.nan,
            "mean less non-rounders' mean": mean - m_other, "rounders less non-rounders": (float(rounders.mean()) - m_other) if len(rounders) else np.nan,
            "median": median, "median, non-rounders": float(others.median()) if len(others) else np.nan,
            "median, rounders": float(rounders.median()) if len(rounders) else np.nan,
            "median less non-rounders' median": median - (float(others.median()) if len(others) else np.nan)}


def _group_table(x: pd.Series, flags: Mapping[float, pd.Series], key: pd.Series, bases: Sequence[float]) -> pd.DataFrame:
    rows = {}
    for level, idx in x.groupby(key, sort=True, observed=True).groups.items():
        xs = x.loc[idx]
        row: dict[str, float] = {"answers": float(len(xs)), "mean": float(xs.mean()), "median": float(xs.median())}
        for b in bases:
            f = flags[b].loc[idx]
            k = _label(b)
            row[f"rate ({k})"] = float(f.mean())
            row[f"mean, non-rounders ({k})"] = float(xs[f == 0].mean()) if (f == 0).any() else np.nan
            row[f"mean less non-rounders' ({k})"] = row["mean"] - row[f"mean, non-rounders ({k})"]
        rows[level] = row
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = str(key.name)
    return out


@maturity("beta")
@api("pymetrix:rounding_diagnostics")
def rounding_diagnostics(data: Any, series: str, bases: Sequence[float] = (5, 10), by: Sequence[str] = (), tenure: bool = False,
                         zeros: Literal["count", "drop"] = "count", scale: float = 1.0, tolerance: float = 1e-9) -> RoundingDiagnostics:
    """Rounding (heaping) diagnostics of a survey answer ``series``: which answers are exact multiples of each of
    ``bases`` (in the answer's units, after multiplying by ``scale``; within ``tolerance`` of a multiple, as a share of
    the base), the share rounded overall and by each of ``by`` (series or axes of the data, the time axis among them),
    and the mean and median with and without the rounders. ``tenure=True`` (panels) adds rates by each respondent's
    1st, 2nd, ... answer. ``zeros``: ``"count"`` (zero is a multiple of every base) or ``"drop"`` (zero answers left
    out). The active sample of the data is used."""
    from .data import Dataset

    if not isinstance(data, Dataset):
        raise SpecificationError(f"rounding diagnostics take a Dataset; got {type(data).__name__}")
    if series not in data.names:
        raise SpecificationError(f"the data have no series {series!r}")
    if isinstance(bases, (int, float)):
        bases = (bases,)
    bases = tuple(float(b) for b in bases)
    if not bases:
        raise SpecificationError("give one rounding base or more, e.g. bases=(5, 10)")
    for b in bases:
        if not np.isfinite(b) or b <= 0:
            raise SpecificationError(f"a rounding base is a positive number; got {b:g}")
    if not np.isfinite(scale) or scale <= 0:
        raise SpecificationError(f"scale is a positive number; got {scale}")
    if not 0 <= tolerance < 0.5:
        raise SpecificationError(f"tolerance is at least 0 and below 0.5 (a share of the base); got {tolerance}")
    if zeros not in ("count", "drop"):
        raise SpecificationError(f"zeros is 'count' or 'drop'; got {zeros!r}")
    if tenure and data.kind != "panel":
        raise SpecificationError("tenure counts each respondent's answers: it needs panel data (respondents by period)")
    mask = np.asarray(data.sample_mask(None))
    x = pd.to_numeric(data[series], errors="coerce")[mask].astype(float)
    x = x[np.isfinite(x)]
    answered = x  # every answer, zeros too: tenure counts them all
    zero = x * scale == 0
    n_zero = int(zero.sum())
    if zeros == "drop":
        x = x[~zero]
    if x.empty:
        raise SpecificationError(f"{series} has no answers to check in the sample")
    flags = {b: pd.Series(rounded(x.to_numpy(), b, scale, tolerance), index=x.index) for b in bases}
    rates = pd.DataFrame({"answers": [float(len(x))] * len(bases), "rounded": [float(flags[b].sum()) for b in bases],
                          "rate": [float(flags[b].mean()) for b in bases]}, index=pd.Index([_label(b) for b in bases], name="base"))
    means = pd.DataFrame([_moments(x, flags[b]) for b in bases], index=pd.Index([_label(b) for b in bases], name="base"))
    groups: dict[str, pd.DataFrame] = {}
    for name in by:
        try:
            key = data.values_of(str(name)).reindex(x.index)
        except Exception as exc:  # noqa: BLE001 - a missing name is the user's to fix: say which
            raise SpecificationError(f"cannot group by {name!r}: {exc}") from None
        groups[str(name)] = _group_table(x, flags, key.rename(str(name)), bases)
    if tenure:
        entity = data.entity_axes[0].name
        time = data.time_axis.name
        ordered = answered.sort_index(level=[entity, time])
        order = (ordered.groupby(level=entity, sort=False).cumcount() + 1).reindex(x.index)  # 1: the respondent's first answer
        groups["tenure"] = _group_table(x, flags, order.rename("tenure"), bases)
    out_flags = {f"{series}_round{_label(b).replace('.', '_').replace('-', 'm')}": flags[b].reindex(data.frame.index) for b in bases}
    from ._capture import fit_provenance

    names = [series] + [str(n) for n in by if str(n) in data.names]
    prov = fit_provenance({"type": "rounding diagnostics", "series": series}, data, names, x.index,
                          {"bases": list(bases), "scale": scale, "tolerance": tolerance, "zeros": zeros, "by": [str(n) for n in by],
                           "tenure": bool(tenure)}, wraps="pymetrix.rounding_diagnostics")
    return RoundingDiagnostics(series, x, out_flags, bases, rates, means, groups, zeros, float(scale), float(tolerance), n_zero, prov)
