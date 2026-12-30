"""pymetrix-timeseriesdesk: series from a TimeSeriesDesk database, read through its plug-in API (``timeseriesdesk`` 1.x).

The reader described in pymetrix's ``docs/design/plugins.md`` (Case 1), over TimeSeriesDesk's read-only host API
(``docs/plugin_api.md``). It is written against pymetrix's Extension API only, as an outside
package would be.

    data = Dataset.read("tsdesk://forecasts/NGDP_R.Q,NGDP.Q")              # alias "forecasts", two codes
    data = Dataset.read("tsdesk:///PCPI_LOC.M?start=2010-01-01")           # the user's default database
    data = Dataset.read("tsdesk://forecasts/PCPI_LOC.M?freq=Q&agg=avg")    # TimeSeriesDesk converts downward as it reads
    data = Dataset.read("tsdesk://forecasts/NGDP_R.Q", vintage="2020-03-29")   # as released by that date

What it adds to each series:

- its TimeSeriesDesk metadata, as pymetrix's ``Variable`` (label, units, adjustment, source, the release it came from);
- ``external_ref`` = ``tsdesk://<alias>/<code>@<vintage>``: TimeSeriesDesk's own record stays the authority;
- in ``extra``: frequency, coverage, dataset, sector, topic, geography, multiplier, what a canonical code is
  built from (``provenance``), and the publisher problems TimeSeriesDesk knows about (``issues``). Open issues are also
  raised as a ``TimeSeriesDeskIssueWarning`` when the data are read, where they would stop someone.

TimeSeriesDesk was called PSETS until December 2026. ``psets://`` addresses still read, ``import pymetrix_psets`` still
works, and the ``psets_`` keys of ``extra`` keep their names, since saved datasets and projects hold them.

Its catalogue (``TimeSeriesDeskCatalogue``) puts TimeSeriesDesk in pymetrix's *Data → Get data…*: a search by words
and facets, each series' metadata before it is read. Not here, by design: writing to TimeSeriesDesk (its API is
read-only; figures go in through its own tools).
"""

from __future__ import annotations

import importlib
import importlib.util
import re
import sys
import urllib.parse
import warnings
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from typing import Any

import pandas as pd

from pymetrix.data import Dataset
from pymetrix.errors import SpecificationError
from pymetrix.metadata import Adjustment, DatasetMeta, Variable, Vintage
from pymetrix.extension import PluginInfo

from ._version import __version__
from ._beta import positional

# the tier of this plugin's public names that state none of their own: a data store under Get data (docs/features.md)
__maturity__ = "beta"

__all__ = ["PLUGIN", "TimeSeriesDeskCatalogue", "TimeSeriesDeskIssueWarning", "__version__", "read_tsdesk", "register",
           "tsdesk_vintages"]


def _host_module() -> str:
    """The module TimeSeriesDesk is imported as: ``psets`` where only a version from before its rename is installed."""
    found = [m for m in ("timeseriesdesk", "psets") if m in sys.modules or importlib.util.find_spec(m) is not None]
    return found[0] if found else "timeseriesdesk"


PLUGIN = PluginInfo(
    name="pymetrix-timeseriesdesk",
    version=__version__,
    api="1.13",  # the oldest it works with: register_reader (1.13)
    requires={_host_module(): ""},  # its API version is checked on use (_open): timeseriesdesk.__version__ is the API's, not the project's
    license="BSD-3-Clause",
    maintainer="Geoffrey Heenan",
    description="Series from a TimeSeriesDesk database: metadata, vintages, provenance and known publisher issues",
    install='pip install "TimeSeriesDesk @ git+https://github.com/GeoffHeenan/timeseriesdesk#subdirectory=python"',
)

#: The scheme of the addresses, and the one they had while TimeSeriesDesk was called PSETS: saved projects use it.
SCHEMES = ("tsdesk", "psets")

API = "1"  # the TimeSeriesDesk plug-in API major version this plugin is written against

#: TimeSeriesDesk frequency codes as pandas period frequencies. FY needs the series' fiscal year end (Y-JUN).
_FREQ = {"D": "D", "W": "W", "M": "M", "Q": "Q", "A": "Y"}
_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
_OPTIONS = ("start", "end", "freq", "agg")  # what an address's query may carry, passed to db.frame


class TimeSeriesDeskIssueWarning(UserWarning):
    """A publisher problem TimeSeriesDesk knows about, in a series just read."""


# -- reading -----------------------------------------------------------------------------------------------------


@positional()
def read_tsdesk(source: str, vintage: str | None = None, **options: Any) -> Dataset:
    """``tsdesk://<alias>/<code>,<code>?start=&end=&freq=&agg=``: the series, as one dataset (one frequency).

    ``vintage`` (from ``Dataset.read(..., vintage=...)``) is TimeSeriesDesk's ``as_of``: the data as the publishers had
    released them by that date. Options in the address and keywords both reach ``db.frame``."""
    alias, codes, query = _parse(source)
    settings = {**query, **{k: str(v) for k, v in options.items() if k in _OPTIONS and v}}
    db = _open(alias)
    infos = {code: db.series(code) for code in codes}  # raises timeseriesdesk.UnknownSeries for a code it does not hold
    freqs = {_period_freq(info, settings.get("freq", "")) for info in infos.values()}
    if len(freqs) > 1:
        raise SpecificationError(f"the series have different frequencies ({', '.join(sorted(freqs))}): read them "
                                 "separately, or give freq= and agg= to convert downward")
    freq = freqs.pop()
    long = db.frame(codes, long=True, as_of=vintage or "", **{k: settings[k] for k in _OPTIONS if k in settings})
    names = _names(codes)
    columns, variables = {}, {}
    retrieved = datetime.now().isoformat(timespec="seconds")  # noqa: DTZ005 - local time, as pymetrix's own readers stamp it
    for code, info in infos.items():
        rows = long[long["series_id"] == code]
        index = pd.PeriodIndex(pd.to_datetime(rows["period"]), freq=freq)
        columns[names[code]] = pd.Series(rows["value"].astype(float).to_numpy(), index=index)
        released = _newest(rows["vintage"]) if "vintage" in rows else None  # a converted frame may not carry it
        variables[names[code]] = _variable(names[code], info, db, released, retrieved)
    frame = pd.DataFrame(columns).sort_index()
    frame.index.name = "time"
    label = db.alias or db.path
    meta = DatasetMeta(title=f"TimeSeriesDesk {label}: {', '.join(codes)}",
                       extra={"retrieved": retrieved, "psets_database": label, "psets_api": _api_version()})
    data = Dataset.from_frame(frame, variables=variables, meta=meta)
    _warn_issues(variables)
    return data


def _parse(source: str) -> tuple[str, list[str], dict[str, str]]:
    parts = urllib.parse.urlsplit(source)
    if parts.scheme.lower() not in SCHEMES:
        raise SpecificationError(f"{source!r} is not a tsdesk:// address")
    codes = [c.strip() for c in parts.path.strip("/").split(",") if c.strip()]
    if not codes:
        raise SpecificationError("give TimeSeriesDesk series codes, e.g. tsdesk://forecasts/NGDP_R.Q,PCPI_LOC.M")
    query = dict(urllib.parse.parse_qsl(parts.query))
    unknown = sorted(set(query) - set(_OPTIONS))
    if unknown:
        raise SpecificationError(f"tsdesk:// addresses take {', '.join(_OPTIONS)}, not {', '.join(unknown)}")
    return parts.netloc, codes, query


def _open(alias: str) -> Any:
    """The database by alias (or the user's default), refusing a TimeSeriesDesk API this plugin was not written for."""
    host = importlib.import_module(_host_module())
    found = str(getattr(host, "__version__", ""))
    if found.split(".")[0] != API:
        raise SpecificationError(f"pymetrix-timeseriesdesk needs TimeSeriesDesk plug-in API {API}.x; this TimeSeriesDesk "
                                 f"has {found or 'none'}")
    return host.open(alias)


def _api_version() -> str:
    return str(getattr(importlib.import_module(_host_module()), "__version__", ""))


def _period_freq(info: Any, target: str) -> str:
    """The pandas frequency of a series as read: its own, or ``freq=`` when TimeSeriesDesk converts it."""
    code = (target or info.freq).upper()
    if code == "FY":
        month = _fiscal_month(info.fiscal_year_end)
        return f"Y-{month}" if month else "Y"
    if code not in _FREQ:
        raise SpecificationError(f"{info.series_id} has frequency {code!r}, which pymetrix does not read")
    return _FREQ[code]


def _fiscal_month(text: str) -> str:
    """``"06"``, ``"6"``, ``"June"`` or ``"--06-30"`` as JUN; "" when it cannot be told."""
    text = str(text or "").strip()
    for number in re.findall(r"\d+", text):  # the first number that can be a month: 06 in --06-30, 6 in "6"
        if 1 <= int(number) <= 12:
            return _MONTHS[int(number) - 1]
    return next((m for m in _MONTHS if text.upper().startswith(m)), "")


def _names(codes: Iterable[str]) -> dict[str, str]:
    """pymetrix series names from TimeSeriesDesk codes: PCPI_LOC.M -> pcpi_loc_m."""
    out = {}
    for code in codes:
        name = re.sub(r"\W+", "_", code).strip("_").lower()
        out[code] = name if name and not name[0].isdigit() else f"s_{name}"
    return out


def _newest(vintages: Iterable[Any]) -> date | None:
    found = [str(v) for v in vintages if v not in (None, "") and not pd.isna(v)]
    return date.fromisoformat(max(found)[:10]) if found else None


def _variable(name: str, info: Any, db: Any, released: date | None, retrieved: str) -> Variable:
    """A TimeSeriesDesk series' metadata as pymetrix keeps it; the rest in ``extra``, and TimeSeriesDesk's record by reference."""
    adjustment = _adjustment(info.seasonal_adj)
    label = db.alias or db.path
    extra: dict[str, Any] = {
        "psets_freq": info.freq, "psets_span": list(info.span), "psets_dataset": info.dataset_name or info.dataset,
        "psets_sector": info.sector, "psets_topic": info.topic, "psets_geo": info.geo,
        "psets_multiplier": info.multiplier, "psets_last_loaded": info.last_loaded_at,
    }
    if adjustment is None and info.seasonal_adj:
        extra["psets_seasonal_adj"] = info.seasonal_adj
    provenance = db.provenance(info.series_id)
    if provenance.canonical:
        extra["psets_provenance"] = [{"series_id": s.series_id, "role": s.role, "rank": s.rank, "provider": s.provider,
                                      "provider_code": s.provider_code, "link_period": s.link_period,
                                      "link_factor": s.link_factor} for s in provenance.segments]
    issues = [i for i in db.issues(info.series_id) if i.open]
    if issues:
        extra["psets_issues"] = [{"id": i.issue_id, "publisher": i.publisher, "kind": i.kind, "summary": i.summary,
                                  "status": i.status} for i in issues]
    return Variable(
        name,
        label=info.title,
        description=info.notes,
        units=info.unit,
        adjustment=adjustment or Adjustment.NSA,
        source=f"TimeSeriesDesk {label}: {info.source_name or info.source} ({info.series_id})",
        source_key=info.series_id,
        vintage=Vintage(released, retrieved=datetime.fromisoformat(retrieved)) if released else None,
        retrieved=retrieved,
        external_ref=f"tsdesk://{db.alias}/{info.series_id}" + (f"@{released.isoformat()}" if released else ""),
        extra=extra,
    )


def _adjustment(text: str) -> Adjustment | None:
    value = str(text or "").strip().lower().replace(" ", "")
    mapping = {"sa": Adjustment.SA, "seasonallyadjusted": Adjustment.SA, "nsa": Adjustment.NSA,
               "notseasonallyadjusted": Adjustment.NSA, "swda": Adjustment.SWDA, "trend": Adjustment.TREND}
    return mapping.get(value)


def _warn_issues(variables: Mapping[str, Variable]) -> None:
    for name, var in variables.items():
        for issue in var.extra.get("psets_issues", ()):
            warnings.warn(f"{name} ({var.source_key}): {issue['publisher']} {issue['kind']}: {issue['summary']} "
                          f"(TimeSeriesDesk issue {issue['id']}, {issue['status']})", TimeSeriesDeskIssueWarning, stacklevel=3)


# -- real-time data for backtests -----------------------------------------------------------------------------


def tsdesk_vintages(source: str, origins: Iterable[Any]) -> dict[Any, Dataset]:
    """``{origin: the data as released by the end of that period}``, for ``backtest(..., vintages=...)``:

        vintages = tsdesk_vintages("tsdesk://forecasts/NGDP_R.Q", pd.period_range("2015Q1", "2019Q4", freq="Q"))
        result = backtest(fit, data, ("2015Q1", "2019Q4"), horizon=4, vintages=vintages)
    """
    out = {}
    for origin in origins:
        period = origin if isinstance(origin, pd.Period) else pd.Period(origin)
        out[period] = read_tsdesk(source, vintage=period.end_time.date().isoformat())
    return out


# -- browsing: the catalogue of Data → Get data… (pymetrix's catalogue hook, extension API 1.17) -------------------

try:  # pymetrix 1.17's base class; on an older pymetrix the catalogue is not registered (register() below)
    from pymetrix.extension import Catalogue as _CatalogueBase
except ImportError:  # pragma: no cover - an older pymetrix
    _CatalogueBase = object  # type: ignore[assignment,misc]


class TimeSeriesDeskCatalogue(_CatalogueBase):  # type: ignore[misc,valid-type]
    """What *Data → Get data…* asks a data plugin (``pymetrix.catalogues``). TimeSeriesDesk finds series by facets, as its own
    Find Series dialog does, so it offers ``search``, ``facets`` and ``describe`` and no tree; each is one TimeSeriesDesk call.
    A series' code is ``<alias>/<series_id>`` (``/PCPI_LOC.M`` in the user's default database), so its address is
    ``tsdesk://<alias>/<series_id>``."""

    scheme = "tsdesk"
    label = "TimeSeriesDesk database"
    note = "search a TimeSeriesDesk database by words and facets (frequency, source, dataset, sector, topic, geography)"

    def __init__(self, alias: str = "") -> None:
        self.alias = alias

    def _split(self, code: str) -> tuple[str, str]:
        alias, _, series_id = str(code).strip().rpartition("/")
        return (alias if "/" in str(code) else self.alias), series_id

    def search(self, text: str = "", facets: Mapping[str, Any] | None = None, page: int = 0, size: int = 50) -> Any:
        from pymetrix.extension import CataloguePage

        chosen = {k: v for k, v in dict(facets or {}).items() if v not in (None, "")}
        alias = str(chosen.pop("source", self.alias))
        db = _open(alias)
        codes = list(db.search(text, **chosen)["series_id"])
        found = [self._description(db, alias, code) for code in codes[page * size:(page + 1) * size]]
        return CataloguePage(tuple(found), page, size, len(codes))

    def facets(self, chosen: Mapping[str, Any] | None = None) -> Any:
        from pymetrix.extension import CatalogueFacet

        criteria = {k: v for k, v in dict(chosen or {}).items() if v not in (None, "") and k != "source"}
        alias = str(dict(chosen or {}).get("source") or self.alias)
        found = _open(alias).facets(**criteria)
        return tuple(CatalogueFacet(name, _FACET_LABELS.get(name, name.replace("_", " ").capitalize()),
                                    tuple((str(v), str(v), int(n) if n is not None else None) for v, n in values))
                     for name, values in found.items())

    def describe(self, code: str) -> Any:
        alias, series_id = self._split(code)
        return self._description(_open(alias), alias, series_id)

    def vintages(self, code: str) -> list[str]:
        alias, series_id = self._split(code)
        return list(_open(alias).vintages(series_id))

    def variable(self, code: str) -> Variable:
        """The ``Variable`` the series would arrive with (its metadata as ``read_tsdesk`` fills it)."""
        alias, series_id = self._split(code)
        db = _open(alias)
        vintages = db.vintages(series_id)
        released = date.fromisoformat(vintages[-1][:10]) if vintages else None
        return _variable(_names([series_id])[series_id], db.series(series_id), db, released,
                         datetime.now().isoformat(timespec="seconds"))  # noqa: DTZ005

    def address(self, keys: Iterable[str]) -> str:
        """The address that reads these series (codes of one database)."""
        keys = list(keys)
        alias = self._split(keys[0])[0] if keys else self.alias
        return f"tsdesk://{alias}/{','.join(self._split(k)[1] for k in keys)}"

    def addresses(self, items: Iterable[Any]) -> list[tuple[str, list[Any]]]:
        """One read for each database and frequency (``read_tsdesk`` reads one frequency at a time)."""
        groups: dict[tuple[str, str], list[Any]] = {}
        for item in items:
            groups.setdefault((self._split(item.code)[0], item.frequency), []).append(item)
        return [(self.address([i.code for i in group]), group) for group in groups.values()]

    def _description(self, db: Any, alias: str, series_id: str) -> Any:
        from pymetrix.extension import CatalogueDescription

        info = db.series(series_id)
        vintages = tuple(str(v)[:10] for v in db.vintages(series_id))
        first, last = info.span
        return CatalogueDescription(
            "tsdesk", f"{alias}/{series_id}", title=info.title, units=info.unit, frequency=info.freq,
            source=f"TimeSeriesDesk {db.alias or db.path}: {info.source_name or info.source} ({series_id})",
            licence=str(getattr(info, "terms", "") or getattr(info, "licence", "") or ""),
            last_updated=str(info.last_loaded_at or ""), start=str(first or ""), end=str(last or ""),
            seasonal_adjustment=str(info.seasonal_adj or ""), notes=str(info.notes or ""), vintages=vintages)


_FACET_LABELS = {"freq": "Frequency", "source": "Source", "dataset": "Dataset", "sector": "Sector", "topic": "Topic",
                 "geo": "Geography", "publisher": "Publisher", "concept": "Concept"}


# -- registration ---------------------------------------------------------------------------------------------


def register() -> None:
    """Called through the ``pymetrix.io`` entry point: ``tsdesk://`` addresses, and ``psets://`` ones
    from before the rename, read through this plugin."""
    from pymetrix.extension import plugin_context, register_reader

    with plugin_context(PLUGIN):  # the plugin is listed (Help -> Plugins) as the reader's
        for scheme in SCHEMES:
            register_reader(scheme, read_tsdesk)
        try:  # pymetrix 1.17's catalogue hook: TimeSeriesDesk in Data → Get data…
            from pymetrix.extension import register_catalogue
        except ImportError:  # an older pymetrix: reading works, browsing does not
            return
        register_catalogue("tsdesk", TimeSeriesDeskCatalogue())
