"""``Assumptions``: the projected paths of the debt drivers, each with its source and a note (a specification)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from pymetrix.errors import DataError, SpecificationError

from . import layout


@dataclass(frozen=True, eq=False)
class Assumptions:
    """Projected paths by year, in the layout's columns and units (``pymetrix_fiscal.layout``): growth, inflation,
    the interest rates, the exchange rate (or its depreciation), the foreign-currency and short-term shares, the
    primary balance, other flows, amortisation and foreign inflation. ``sources`` says where each column came from
    and ``notes`` why; both are kept in every result's provenance, as a forecast round keeps its judgement."""

    frame: pd.DataFrame
    sources: dict[str, str] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)
    name: str = ""

    def __post_init__(self) -> None:
        frame = self.frame.copy()
        if not isinstance(frame.index, pd.PeriodIndex):
            frame.index = pd.PeriodIndex([str(i) for i in frame.index], freq="Y", name="year")
        frame = frame.sort_index()
        if "debt" in frame.columns:
            if frame["debt"].notna().any():
                raise DataError("assumptions are for projection years: leave debt blank there (it is projected)")
            frame = frame.drop(columns=["debt"])
        frame = frame.dropna(axis=1, how="all")
        unknown = [c for c in layout.unknown_columns(frame) if c != "average_to_end"]
        if unknown:
            raise DataError(f"columns not in the layout: {', '.join(unknown)} (see pymetrix_fiscal.layout.COLUMNS)")
        if not len(frame):
            raise DataError("the assumptions hold no projection years")
        gaps = pd.period_range(frame.index[0], frame.index[-1], freq="Y").difference(frame.index)
        if len(gaps):
            raise DataError(f"the projection years run without gaps; {', '.join(map(str, gaps))} are missing")
        layout.check_ranges(frame, "the assumptions")
        object.__setattr__(self, "frame", frame)

    @property
    def years(self) -> pd.PeriodIndex:
        return self.frame.index

    # construction ------------------------------------------------------------------------------------------------------

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, *, source: str = "user", notes: dict[str, str] | None = None,
                   name: str = "") -> Assumptions:
        """Assumptions from a frame indexed by year (or with a ``year`` column), in the layout's columns."""
        if "year" in frame.columns:
            frame = layout.to_annual(frame)
        return cls(frame, {c: source for c in frame.columns}, dict(notes or {}), name)

    @classmethod
    def from_data(cls, data: Any, *, after: str | None = None, span: Any = None, source: str = "",
                  **mapping: str) -> Assumptions:
        """The projection years of an annual ``Dataset``: its rows after ``after`` (the last year of history; by
        default the last year with ``debt``, when the data have a debt column) or in ``span``, with the layout's
        columns found by name, or as ``mapping`` names them (``growth="ngdp_rpch"``)."""
        frame = data.frame
        out = pd.DataFrame(index=frame.index.rename("year"))
        for column in [c for c in layout.SERIES if c != "debt"] + [c for c in frame.columns if str(c).startswith("creditor_")]:
            src = mapping.get(column, column)
            if src in frame.columns:
                out[column] = frame[src].astype(float)
        extra = [k for k in mapping if k not in out.columns]
        if extra:
            raise DataError(f"not in the data: {', '.join(mapping[k] for k in extra)}")
        if span is not None:
            out = out.loc[str(span[0]):str(span[1])]
        else:
            if after is None:
                debt = mapping.get("debt", "debt")
                if debt not in frame.columns or frame[debt].notna().sum() == 0:
                    raise SpecificationError("say where the projection starts: after= (the last year of history) or span=")
                after = str(frame[debt].last_valid_index())
            out = out.loc[out.index > pd.Period(str(after), freq="Y")]
        label = source or f"dataset{': ' + data.meta.title if getattr(data.meta, 'title', '') else ''}"
        sources = {c: source or _series_source(data, mapping.get(c, c), label) for c in out.columns}
        return cls(out, sources, {}, "")

    @classmethod
    def read(cls, path: str, *, sheet: Any = None) -> Assumptions:
        """The projection years of a CSV or Excel file in the documented layout: the rows after the last year with
        ``debt``."""
        frame = layout.to_annual(layout.read_table(path, sheet))
        if "debt" not in frame.columns or frame["debt"].notna().sum() == 0:
            raise DataError(f"{path}: no year has debt, so the projection years cannot be told from the history")
        last = frame["debt"].last_valid_index()
        rows = frame.loc[frame.index > last]
        return cls(rows, {c: f"file:{path}" for c in rows.columns if rows[c].notna().any()}, {}, "")

    @classmethod
    def from_round(cls, round: Any, *, span: Any = None, **mapping: str) -> Assumptions:
        """Assumptions from a ``ForecastRound``: its paths (annual) for the layout's columns, found by name or as
        ``mapping`` names them (``growth="dly"``); its judgemental adjustments' reasons become the notes."""
        paths = round.paths
        if not isinstance(paths.index, pd.PeriodIndex) or paths.index.freqstr[0] not in "YA":
            raise DataError(f"the round {round.name!r} is not annual; the DSA projects years")
        out = pd.DataFrame(index=paths.index.rename("year"))
        for column in [c for c in layout.SERIES if c != "debt"]:
            src = mapping.get(column, column)
            if src in paths.columns:
                out[column] = paths[src].astype(float)
        if not len(out.columns):
            raise DataError(f"the round {round.name!r} has none of the layout's columns; map them (growth='dly', ...)")
        if span is not None:
            out = out.loc[str(span[0]):str(span[1])]
        reverse = {mapping.get(c, c): c for c in out.columns}
        notes: dict[str, str] = {}
        for adj in getattr(round, "adjustments", ()) or ():
            column = reverse.get(adj.get("variable", ""))
            if column and adj.get("reason"):
                notes[column] = "; ".join(filter(None, [notes.get(column, ""), f"{adj.get('period')}: {adj['reason']}"]))
        return cls(out, {c: f"forecast round {round.name!r} ({round.made})" for c in out.columns}, notes, round.name)

    @classmethod
    def historical(cls, profile: Any, years: Any, *, window: int = 10) -> Assumptions:
        """Every driver at its average over the last ``window`` years of the profile's history, for the projection
        ``years`` (a span of years or a count after the last year of history): the Debt Dynamics Tool's historical
        scenario (section VI.A), here as a set of assumptions. The average residual is added to other flows."""
        means, _, _ = profile.history_moments(window)
        if isinstance(years, int):
            index = pd.period_range(profile.last + 1, periods=years, freq="Y")
        else:
            index = pd.period_range(str(years[0]), str(years[1]), freq="Y")
        last = profile.frame.iloc[-1]
        out = pd.DataFrame(index=index.rename("year"))
        for c in ("growth", "inflation", "interest", "interest_domestic", "interest_foreign", "primary_balance", "depreciation"):
            if c in means.index and pd.notna(means[c]):
                out[c] = float(means[c])
        out["other_flows"] = float(means.get("other_flows", 0.0) if pd.notna(means.get("other_flows", float("nan"))) else 0.0) + \
            (float(means["residual"]) if pd.notna(means.get("residual", float("nan"))) else 0.0)
        for c in ("fx_share", "short_term_share"):
            if c in last.index and pd.notna(last[c]):
                out[c] = float(last[c])
        source = f"historical averages, {profile.frame.index[-window:][0]} to {profile.last}"
        return cls(out, {c: source for c in out.columns}, {"other_flows": "with the identity's average residual"}, "historical")

    # changing them ------------------------------------------------------------------------------------------------------

    def with_paths(self, *, source: str = "user", note: str = "", **paths: Any) -> Assumptions:
        """New assumptions with some columns replaced: ``with_paths(primary_balance={"2027": 1.0, "2028": 1.5})``
        sets those years (a scalar sets every year)."""
        frame = self.frame.copy()
        sources, notes = dict(self.sources), dict(self.notes)
        for column, value in paths.items():
            if column not in layout.SERIES or column == "debt":
                raise SpecificationError(f"{column} is not an assumption (see pymetrix_fiscal.layout.COLUMNS)")
            if column not in frame.columns:
                frame[column] = float("nan")
            if isinstance(value, dict):
                for year, v in value.items():
                    p = pd.Period(str(year), freq="Y")
                    if p not in frame.index:
                        raise DataError(f"{year} is not a projection year ({frame.index[0]} to {frame.index[-1]})")
                    frame.loc[p, column] = float(v)
            else:
                frame[column] = float(value)
            sources[column] = source
            if note:
                notes[column] = note
        return Assumptions(frame, sources, notes, self.name)

    def table(self) -> Any:
        from pymetrix.extension import frame_table

        frame = self.frame.T
        frame.columns = [str(c) for c in frame.columns]
        frame.insert(0, "source", [self.sources.get(c, "") for c in frame.index])
        return frame_table(frame, "Assumptions (the layout's units)",
                           notes=tuple(f"{k}: {v}" for k, v in self.notes.items()))

    def record(self) -> dict[str, Any]:
        """What provenance keeps: each column's path by year, source and note."""
        return {"years": [str(p) for p in self.frame.index],
                "paths": {c: [None if pd.isna(v) else float(v) for v in self.frame[c]] for c in self.frame.columns},
                "sources": dict(self.sources), "notes": dict(self.notes), "name": self.name}


def _series_source(data: Any, name: str, label: str) -> str:
    """Where one series of ``data`` came from: its own source when its metadata give one (SeriesInfo, a connector),
    else ``label`` (the dataset), with the formula it was generated by."""
    var = getattr(data, "variables", {}).get(name)
    if var is None:
        return label
    if var.source:
        return var.source
    return f"{label} ({name} = {var.derived_from})" if var.derived_from else label
