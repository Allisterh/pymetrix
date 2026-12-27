"""The numbers behind a result's charts: unrounded, labelled, and with what each series is.

    pd_ = hm.plot_data()                      # a SurveillanceHeatmap's heat map: PlotData
    pd_.data                                  # the values as drawn, unrounded: rows the indicators, columns the dates
    pd_.series                                # one row per column of data: panel, layer, role, coverage, units, ...
    fan.plot_data().forecast_start            # where the forecast begins, as the chart marks it
    path.plot_data("decomposition")           # a debt path's contributions chart (pymetrix-fiscal)
    plot_data(result, "term_structure")       # the same for any result with plot methods
    load_result("round.pymxr").plot_data()    # from a saved result, without the live object

A chart's numbers come from the chart itself: ``plot_data(kind)`` calls the result's own plot method for ``kind``
(``plot``, ``plot_decomposition``...) and reads the series off the figure it returns, so they are the numbers the
renderer draws, with no second calculation that could drift from it. Nothing is drawn: no window, no matplotlib.
Formatting (a table's decimals, a heat map's annotation format, pandas' display precision) never touches them.

``PlotData`` holds:

- ``data``: every series drawn, side by side (``Figure.data()``): a line, a band's lower and upper bounds, a bar's
  heights, a heat map's columns. Missing values stay missing (``missing`` is the mask): a gap in a chart is a gap
  here, not a zero.
- ``series``: one row per column of ``data``: its ``panel``, ``layer`` ("line", "band", "bars", "heatmap"...),
  ``label`` (the legend's), ``role`` ("history", "central", "lower", "upper", "quantile", "at risk",
  "contribution", "total", "cell"...), ``coverage`` (a band's share of the distribution), ``quantile`` (the level a
  series is a quantile at), ``units`` and ``transformation`` (how the result's numbers were turned into what is
  drawn: "100 x log difference", "z-score (40-period window)").
- ``marks``: the reference lines: zero lines, thresholds, and where a forecast starts (``forecast_start``).
- ``rows``: for a table drawn as cells (a heat map), what each row is (a series, a group's average, the composite).
- ``provenance``: the result's provenance as JSON-ready data. For a result made from data marked confidential it
  records counts, never rows (``Dataset.mark_confidential``), and so does this copy.

Results say which charts they have in ``plot_kinds`` (kind -> method); any other result's are its ``plot`` and
``plot_*`` methods (``plot_kinds(result)``). A result may add units, roles and transformations the figure does not
carry with a ``_plot_meta(kind, **options)`` method returning a dictionary (keys as ``PlotData.from_figure``'s).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .errors import NotFoundError, SpecificationError
from typing import ClassVar
from ._maturity import maturity

if TYPE_CHECKING:
    from .figures import Figure

__all__ = ["PlotData", "plot_data", "plot_kinds"]

SERIES_COLUMNS = ("panel", "layer", "label", "role", "coverage", "quantile", "units", "transformation", "axis")
MARK_COLUMNS = ("panel", "orientation", "value", "style")
_NOT_KINDS = frozenset({"plot_data", "plot_kinds", "plot_meta"})
# provenance fields that name rows: never exported for a result made from confidential data
_ROW_FIELDS = ("rows", "presample")


@dataclass(frozen=True, eq=False)
class PlotData:
    """The numbers a chart draws, unrounded and labelled (see ``pymetrix.chart_data``)."""
    maturity: ClassVar[str] = "beta"

    kind: str
    data: pd.DataFrame
    series: pd.DataFrame
    marks: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=list(MARK_COLUMNS)))
    rows: pd.DataFrame | None = None
    forecast_start: str | None = None
    title: str = ""
    notes: tuple[str, ...] = ()
    source: str = ""  # the result's type, "SurveillanceHeatmap"
    provenance: Mapping[str, Any] = field(default_factory=dict)
    confidential: bool = False

    @property
    def missing(self) -> pd.DataFrame:
        """True where nothing is drawn (a gap in a line, a hatched cell)."""
        return self.data.isna()

    @property
    def units(self) -> dict[str, str]:
        """Each column's units, where known."""
        return {c: u for c, u in self.series["units"].items() if u}

    @property
    def transformations(self) -> dict[str, str]:
        """Each column's transformation, where it has one."""
        return {c: t for c, t in self.series["transformation"].items() if t}

    def columns(self, role: str | None = None, panel: str | None = None, label: str | None = None) -> list[str]:
        """The columns of ``data`` with that role, in that panel, with that legend label (any, where not given)."""
        s = self.series
        keep = pd.Series(True, index=s.index)
        for key, value in (("role", role), ("panel", panel), ("label", label)):
            if value is not None:
                keep &= s[key] == value
        return list(s.index[keep])

    def to_frame(self) -> pd.DataFrame:
        """Long form: one row per value drawn (missing ones included), with the column's description beside it, as
        a spreadsheet's chart data sheet would hold it."""
        frames = []
        for column in self.data.columns:
            values = self.data[column]
            part = pd.DataFrame({"column": column, "x": [str(i) for i in values.index], "value": values.to_numpy(float)})
            for key in SERIES_COLUMNS:
                part[key] = self.series.at[column, key]
            frames.append(part)
        if not frames:
            return pd.DataFrame(columns=["column", "x", "value", *SERIES_COLUMNS])
        return pd.concat(frames, ignore_index=True)[["column", *SERIES_COLUMNS, "x", "value"]]

    # -- to and from JSON (a saved result keeps its charts' data this way)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready: the values in full precision (missing as None), the descriptions, the provenance."""
        def records(frame: pd.DataFrame | None) -> Any:
            if frame is None:
                return None
            return {"index": [str(i) for i in frame.index], "columns": [str(c) for c in frame.columns],
                    "values": [[_plain(v) for v in row] for row in frame.to_numpy(object)]}

        return {"kind": self.kind, "title": self.title, "notes": list(self.notes), "source": self.source,
                "forecast_start": self.forecast_start, "confidential": self.confidential,
                "data": {"index": _index_json(self.data.index), "columns": _index_json(self.data.columns),
                         "values": [[None if pd.isna(v) else float(v) for v in row] for row in self.data.to_numpy(float)]},
                "series": records(self.series), "marks": records(self.marks), "rows": records(self.rows),
                "provenance": dict(self.provenance)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PlotData:
        def frame(r: Any, name: str | None = None) -> pd.DataFrame | None:
            if r is None:
                return None
            out = pd.DataFrame([[_unplain(v) for v in row] for row in r["values"]], index=pd.Index(r["index"], name=name),
                               columns=r["columns"])
            return out

        raw = d["data"]
        data = pd.DataFrame([[np.nan if v is None else v for v in row] for row in raw["values"]],
                            index=_index_from_json(raw["index"]), columns=_index_from_json(raw["columns"]), dtype=float)
        series = frame(d["series"], "column")
        if len(series) == data.shape[1]:
            series.index = pd.Index(data.columns, name="column")  # the columns described, as typed as data's
        for key in ("coverage", "quantile"):
            series[key] = pd.to_numeric(series[key])
        marks = frame(d.get("marks")) if d.get("marks") is not None else pd.DataFrame(columns=list(MARK_COLUMNS))
        return cls(kind=d["kind"], data=data, series=series, marks=marks.reset_index(drop=True), rows=frame(d.get("rows")),
                   forecast_start=d.get("forecast_start"), title=d.get("title", ""), notes=tuple(d.get("notes", ())),
                   source=d.get("source", ""), provenance=d.get("provenance") or {}, confidential=bool(d.get("confidential")))

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    # -- building one

    @classmethod
    def from_figure(cls, figure: Figure, kind: str = "", *, source: Any = None, units: str | Mapping[str, str] = "",
                    roles: Mapping[str, str] | None = None, quantiles: Mapping[str, float] | None = None,
                    transformations: str | Mapping[str, str] = "", forecast_start: Any = None,
                    rows: pd.DataFrame | None = None, notes: tuple[str, ...] | None = None) -> PlotData:
        """The data of ``figure`` (``Figure.columns_drawn``), described. ``units`` and ``transformations``: one for
        every series, or by legend label or panel title ({"growth": "per cent"}; "*" for the rest); ``roles`` by
        legend label ("*" for the rest; a band's bounds stay "lower" and "upper") and ``quantiles`` by legend label
        (a band's bounds: "<label> lower", "<label> upper"). Units not given are the panel's y-axis label, or a heat map's colour-bar label.
        ``forecast_start``: the first forecast period; by default the dashed vertical line the chart draws there.
        ``source``: the result, for its type and provenance."""
        from .figures import Contour, Heatmap, Rule, Surface

        drawn = figure.columns_drawn()
        data = pd.concat({name: s for name, s, _ in drawn}, axis=1) if drawn else pd.DataFrame()
        if isinstance(data.index, (pd.PeriodIndex, pd.DatetimeIndex)) or pd.api.types.is_numeric_dtype(data.index.dtype):
            data = data.sort_index()  # series over different dates side by side: in date order, not in order of joining
        tables = [layer for p in figure.panels for layer in p.layers if isinstance(layer, (Heatmap, Contour, Surface))]
        if len(drawn) and len(tables) == 1 and len(drawn) == tables[0].values.shape[1]:
            # one table drawn as cells (a heat map): its own columns, dates as periods, rather than their names as text
            data = tables[0].values.astype(float).copy()
            drawn = [(c, s, info) for c, (_, s, info) in zip(data.columns, drawn)]
        panels = {(p.title or f"panel {k + 1}"): p for k, p in enumerate(figure.panels)}
        roles, quantiles = dict(roles or {}), dict(quantiles or {})

        def pick(given: str | Mapping[str, str], label: str, panel: str) -> str:  # by legend label, panel, or "*"
            if isinstance(given, str):
                return given
            return str(given.get(label, given.get(panel, given.get("*", ""))))

        rows_ = []
        for name, _, info in drawn:
            label = info["label"]
            panel = panels.get(info["panel"])
            unit = pick(units, label, info["panel"])
            if not unit and panel is not None:
                heat = next((layer.label for layer in panel.layers if isinstance(layer, Heatmap)), "")
                unit = (panel.ylabel_right if info["axis"] == "right" else panel.ylabel) or heat
            # a band's bounds keep their sides (its label names the band); its quantiles are "<label> lower" and "upper"
            role = info["role"] if info["role"] in ("lower", "upper") else roles.get(label, roles.get("*", info["role"]))
            q = quantiles.get(f"{label} {info['role']}", quantiles.get(label, np.nan))
            rows_.append({"column": name, "panel": info["panel"], "layer": info["layer"], "label": label, "role": role,
                          "coverage": np.nan if info["coverage"] is None else float(info["coverage"]), "quantile": float(q),
                          "units": unit, "transformation": pick(transformations, label, info["panel"]), "axis": info["axis"]})
        series = pd.DataFrame(rows_, columns=["column", *SERIES_COLUMNS]).set_index("column")

        marks = []
        for k, p in enumerate(figure.panels):
            where = p.title or f"panel {k + 1}"
            for layer in p.drawn():
                if isinstance(layer, Rule):
                    marks.append({"panel": where, "orientation": "vertical" if layer.vertical else "horizontal",
                                  "value": str(layer.y) if layer.vertical else float(layer.y), "style": layer.style})
        for value, _label in figure.reference:
            marks.append({"panel": "", "orientation": "horizontal", "value": float(value), "style": ":"})
        marks_frame = pd.DataFrame(marks, columns=list(MARK_COLUMNS))
        if forecast_start is None:
            starts = [m["value"] for m in marks if m["orientation"] == "vertical" and m["style"] == "--"]
            forecast_start = starts[0] if starts else None
        prov, secret = _provenance(source)
        footnote = tuple(n for n in figure.footnote.split("\n") if n) if notes is None else tuple(notes)
        return cls(kind=kind, data=data, series=series, marks=marks_frame, rows=rows,
                   forecast_start=None if forecast_start is None else str(forecast_start), title=figure.title,
                   notes=footnote, source="" if source is None else type(source).__name__, provenance=prov, confidential=secret)

    def __repr__(self) -> str:
        roles = ", ".join(dict.fromkeys(self.series["role"]))
        start = f", forecast from {self.forecast_start}" if self.forecast_start else ""
        return (f"<PlotData {self.source + ' ' if self.source else ''}{self.kind!r}: {self.data.shape[1]} series over "
                f"{self.data.shape[0]} points ({roles}){start}>")


def _index_json(idx: pd.Index) -> dict[str, Any]:
    """An index as JSON: as a saved result's figures keep theirs, and one that mixes kinds (a panel of dates beside
    one of numbers) value by value, each period with its frequency."""
    from .saved import _encode_index

    if idx.dtype != object or isinstance(idx, pd.MultiIndex):
        return _encode_index(idx)
    values = [{"period": str(v), "freq": v.freqstr} if isinstance(v, pd.Period) else
              v.item() if isinstance(v, np.generic) else v if isinstance(v, (int, float)) else str(v) for v in idx]
    return {"kind": "mixed", "name": None if idx.name is None else str(idx.name), "values": values}


def _index_from_json(d: Any) -> pd.Index:
    from .saved import _decode_index

    if isinstance(d, list):
        return pd.Index(d)
    if d.get("kind") != "mixed":
        return _decode_index(d)
    return pd.Index([pd.Period(v["period"], freq=v["freq"]) if isinstance(v, Mapping) else v for v in d["values"]],
                    dtype=object, name=d.get("name"))


def _plain(v: Any) -> Any:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (bool, int, float, str)):
        return v
    return str(v)


def _unplain(v: Any) -> Any:
    return np.nan if v is None else v


def _provenance(source: Any) -> tuple[dict[str, Any], bool]:
    """The result's provenance as JSON-ready data, and whether it was made from confidential data. A confidential
    provenance never names rows; this copy keeps to that whatever the provenance holds: the rows used, the presample
    and the dropped rows' list are left out (the counts by reason stay)."""
    if source is None:
        return {}, False
    from ._capture import is_confidential
    from .saved import _provenance as saved_provenance

    prov = saved_provenance(source) if not isinstance(source, Mapping) else dict(source)
    secret = bool(prov.get("confidential")) or is_confidential(source)
    if secret:
        prov = {k: v for k, v in prov.items() if k not in _ROW_FIELDS}
        dropped = prov.get("dropped_rows")
        if isinstance(dropped, Mapping):
            prov["dropped_rows"] = {k: v for k, v in dropped.items() if k != "rows"}
        prov["confidential"] = True
    return prov, secret


def units_of(provenance: Any, name: str) -> str:
    """The units the data gave series ``name`` (``Provenance.labels``), or ""."""
    labels = getattr(provenance, "labels", None) or {}
    return str((labels.get(name) or {}).get("units", "")) if isinstance(labels, Mapping) else ""


@maturity("beta")
def plot_kinds(obj: Any) -> dict[str, str]:
    """The charts ``obj`` can give the data of: kind -> the method that draws it. The result's own ``plot_kinds``
    where it has them (the first is the default), else ``plot`` (kind "plot") and each ``plot_<kind>`` method."""
    own = getattr(type(obj), "plot_kinds", None)
    if isinstance(own, Mapping) and own:
        return dict(own)
    out: dict[str, str] = {}
    if callable(getattr(obj, "plot", None)):
        out["plot"] = "plot"
    for name in sorted(dir(type(obj))):
        if name.startswith("plot_") and name not in _NOT_KINDS and callable(getattr(obj, name, None)):
            out[name[len("plot_"):]] = name
    return out


@maturity("beta")
def plot_data(obj: Any, kind: str | None = None, **options: Any) -> PlotData:
    """The numbers behind ``obj``'s chart ``kind`` (its first, by default): ``PlotData``, read off the figure its
    plot method draws with ``options`` (``history=8``, ``group="prices"``, ``style="mac2013"``...). A saved result
    (``load_result``) gives the data saved with it."""
    from .saved import SavedResult

    if isinstance(obj, SavedResult):
        if options:  # the saved data are each chart as drawn with no options: refuse rather than ignore them
            raise SpecificationError("a saved result keeps each chart as drawn with no options; "
                                     f"{', '.join(sorted(options))} cannot be applied: draw it from the live result")
        return obj.plot_data(kind)
    kinds = plot_kinds(obj)
    if not kinds:
        raise NotFoundError(f"a {type(obj).__name__} has no charts")
    kind = next(iter(kinds)) if kind is None else str(kind)
    if kind not in kinds:
        raise NotFoundError(f"a {type(obj).__name__} has no chart {kind!r}; its charts: {', '.join(kinds)}")
    figure = getattr(obj, kinds[kind])(**options)
    from .figures import Figure

    if not isinstance(figure, Figure):
        raise SpecificationError(f"{type(obj).__name__}.{kinds[kind]} did not return a Figure")
    hook = getattr(obj, "_plot_meta", None)
    meta = dict(hook(kind, **options) or {}) if callable(hook) else {}
    return PlotData.from_figure(figure, kind, source=obj, **meta)


def saved_plot_data(obj: Any) -> dict[str, dict[str, Any]]:
    """The data of each chart in ``obj``'s ``plot_kinds`` that draws with no options, as JSON-ready dictionaries,
    for ``save_result``. A chart that cannot be drawn (a dendrogram of rows not clustered) is left out."""
    own = getattr(type(obj), "plot_kinds", None)
    if not isinstance(own, Mapping):
        return {}
    out = {}
    for kind in own:
        try:
            out[kind] = plot_data(obj, kind).to_dict()
        except Exception:  # noqa: BLE001 - a chart this result cannot draw is not saved; the others are
            continue
    return out


def plot_data_method(self: Any, kind: str | None = None, **options: Any) -> PlotData:
    """The numbers behind this result's chart ``kind`` (its first, by default), unrounded and labelled:
    ``pymetrix.plot_data``. ``plot_kinds`` lists the kinds."""
    return plot_data(self, kind, **options)
