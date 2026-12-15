"""Canadian data: Statistics Canada's Web Data Service (statcan://) and the Bank of Canada's Valet (boc://).

    Dataset.read("statcan://v62305752,v41690914?start=2000-01")   # StatCan vectors: real GDP (quarterly), the CPI
    Dataset.read("statcan://v39079?start=2000-01-01")              # the Bank of Canada's target rate, business daily
    Dataset.read("boc://V39079,FXUSDCAD?start=2024-01-01")         # Valet series, by their names at the Bank

Both services are public and need no key. A StatCan series is a *vector* (``v`` and a number, shown on every table
of www150.statcan.gc.ca); one read takes vectors of one frequency, named ``v<number>``, each labelled with StatCan's
title, its unit of measure and its scale (``scalarFactorCode``: millions are scale 6). Its vintage is the latest
release among its values (StatCan's ``releaseTime``), never the download time. A Valet series is named as the Bank
names it (V39079, FXUSDCAD; ``www.bankofcanada.ca/valet/lists/series``), labelled with the Bank's label and unit.
``start`` and ``end`` are periods (2000Q1, 2000-01, 2000-01-03) or dates, kept as given by the services.

Statistics Canada's data are under the Statistics Canada Open Licence; the Bank of Canada's under its terms of use
(www.bankofcanada.ca/terms): both allow reuse with attribution, which each series' ``source`` gives.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

import pandas as pd

from ..errors import SpecificationError
from ..io.registry import Connector, register_reader
from ..metadata import Variable, Vintage

if TYPE_CHECKING:
    from ..data import Dataset

__all__ = ["read_boc", "read_statcan"]

WDS = "https://www150.statcan.gc.ca/t1/wds/rest"
VALET = "https://www.bankofcanada.ca/valet"
TIMEOUT = 60
_FREQ = {1: "D", 2: "W", 6: "M", 9: "Q", 12: "Y"}  # WDS frequencyCode -> pandas (others are refused)
_UOM: dict[int, str] = {}  # WDS memberUomCode -> its name, read once (getCodeSets)


def _fetch(url: str, body: Any = None) -> bytes:
    """GET a URL, or POST ``body`` as JSON (tests replace this to use recorded responses)."""
    from ..models.source_files import refuse_outside_read

    refuse_outside_read(urllib.parse.urlsplit(url).netloc or "a data service")  # opening a project that is not trusted
    data = json.dumps(body).encode() if body is not None else None
    from . import connectors as _connectors
    from .connectors import _web_only, read_limited, user_agent

    _web_only(url)
    headers = {"User-Agent": user_agent(), **({"Content-Type": "application/json"} if data else {})}
    request = urllib.request.Request(url, data=data, headers=headers)
    try:
        with _connectors.open_web(request, TIMEOUT) as response:  # looked up when called: tests replace it
            return read_limited(response, url)
    except urllib.error.HTTPError as exc:
        raise ConnectionError(f"HTTP {exc.code} {exc.reason} ({url})") from None
    except urllib.error.URLError as exc:
        raise ConnectionError(f"could not reach {urllib.parse.urlsplit(url).netloc}: {exc.reason}") from None


def _json(url: str, body: Any = None) -> Any:
    try:
        return json.loads(_fetch(url, body))
    except json.JSONDecodeError:
        raise ConnectionError(f"{urllib.parse.urlsplit(url).netloc} did not answer with JSON ({url})") from None


def _address(source: str, scheme: str) -> tuple[list[str], dict[str, str]]:
    parts = urllib.parse.urlsplit(source)
    if parts.scheme.lower() != scheme:
        raise SpecificationError(f"{source!r} is not a {scheme}:// address")
    codes = [c.strip() for c in (parts.netloc + parts.path).strip("/").split(",") if c.strip()]
    return codes, dict(urllib.parse.parse_qsl(parts.query))


def _day(text: Any, end: bool = False) -> str | None:
    """A period or date (2000Q1, 2000-01, 2000, 2000-01-03) as the first (or, ``end``, last) day it covers."""
    if text is None or not str(text).strip():
        return None
    try:
        period = pd.Period(str(text).strip())
    except ValueError:
        raise SpecificationError(f"{text!r} is not a period or a date (e.g. 2000Q1, 2000-01, 2000-01-03)") from None
    return str((period.end_time if end else period.start_time).date())


def _bounds(query: dict[str, str], kw: dict[str, Any]) -> tuple[str | None, str | None]:
    return _day(query.get("start") or kw.get("start")), _day(query.get("end") or kw.get("end"), end=True)


def _frame(columns: dict[str, pd.Series], variables: dict[str, Variable], title: str, licence: str) -> Dataset:
    from ..data import Dataset
    from ..metadata import DatasetMeta

    frame = pd.DataFrame(columns).sort_index()
    frame.index.name = "time"
    meta = DatasetMeta(title=title, license=licence, extra={"retrieved": datetime.now().isoformat(timespec="seconds")})
    return Dataset.from_frame(frame, variables=variables, meta=meta)


# ---------------------------------------------------------------------------------------------
# Statistics Canada


def _vector(code: str) -> int:
    text = code.lower().removeprefix("v")
    if not text.isdigit():
        raise SpecificationError(f"{code!r} is not a StatCan vector: give v and its number, e.g. v62305752")
    return int(text)


def _uom(code: int) -> str:
    if code and code not in _UOM:
        found = _json(f"{WDS}/getCodeSets")
        _UOM.update({int(u["memberUomCode"]): u.get("memberUomEn") or "" for u in found.get("object", {}).get("uom", [])})
    return _UOM.get(code, "")


def read_statcan(source: str, **kw: Any) -> Dataset:
    """``statcan://v1,v2?start=2000-01&end=2026-12``: Statistics Canada vectors of one frequency, by the Web Data
    Service (no key). Each is named ``v<number>`` and labelled with StatCan's title, unit and scale; its vintage is the
    latest ``releaseTime`` among its values."""
    codes, query = _address(source, "statcan")
    if not codes:
        raise SpecificationError("give StatCan vectors, e.g. statcan://v62305752,v41690914")
    vectors = [_vector(c) for c in codes]
    info = _json(f"{WDS}/getSeriesInfoFromVector", [{"vectorId": v} for v in vectors])
    unknown = [r.get("object") for r in info if r.get("status") != "SUCCESS"]
    if unknown:
        raise SpecificationError(f"StatCan has no such vector: {unknown[0]}")
    start, end = _bounds(query, kw)
    ids = ",".join(f'"{v}"' for v in vectors)
    url = (f"{WDS}/getDataFromVectorByReferencePeriodRange?vectorIds={urllib.parse.quote(ids, safe=',')}"
           f"&startRefPeriod={start or '1900-01-01'}&endReferencePeriod={end or date.today().isoformat()}")
    points = {int(r["object"]["vectorId"]): r["object"].get("vectorDataPoint", []) for r in _json(url) if r.get("status") == "SUCCESS"}
    columns: dict[str, pd.Series] = {}
    variables: dict[str, Variable] = {}
    freqs = set()
    for record in info:
        obj = record["object"]
        vector = int(obj["vectorId"])
        freq = _FREQ.get(int(obj["frequencyCode"]))
        if freq is None:
            raise SpecificationError(f"v{vector}: StatCan frequency code {obj['frequencyCode']} is not one pymetrix reads "
                                     "(daily, weekly, monthly, quarterly or annual)")
        freqs.add(freq)
        rows = points.get(vector, [])
        index = pd.PeriodIndex([p["refPer"] for p in rows], freq=freq) if rows else pd.PeriodIndex([], freq=freq)
        values = pd.Series([float(p["value"]) if p.get("value") is not None else float("nan") for p in rows], index=index)
        name = f"v{vector}"
        columns[name] = values[~values.index.duplicated(keep="last")]
        released = max((p["releaseTime"][:10] for p in rows if p.get("releaseTime")), default=None)
        title = str(obj.get("SeriesTitleEn") or name).replace(";", "; ")
        table = str(obj.get("productId", ""))
        table = f"{table[:2]}-{table[2:4]}-{table[4:8]}-01" if len(table) == 8 else table
        variables[name] = Variable(name, label=title, units=_uom(int(obj.get("memberUomCode") or 0)),
                                   scale=int(obj.get("scalarFactorCode") or 0),
                                   source=f"Statistics Canada, table {table}, vector v{vector}", source_key=name,
                                   vintage=Vintage(date.fromisoformat(released), retrieved=datetime.now()) if released else None,
                                   retrieved=datetime.now().isoformat(timespec="seconds"))
    if len(freqs) > 1:
        raise SpecificationError(f"the vectors have different frequencies ({', '.join(sorted(freqs))}); read them separately")
    return _frame(columns, variables, f"Statistics Canada: {', '.join(f'v{v}' for v in vectors)}",
                  "Statistics Canada Open Licence (www.statcan.gc.ca/en/terms-conditions/open-licence)")


# ---------------------------------------------------------------------------------------------
# Bank of Canada


def _valet_index(dates: list[str]) -> pd.PeriodIndex:
    sample = dates[0] if dates else "2000-01-01"
    freq = "D" if len(sample) == 10 else "M" if len(sample) == 7 else "Q" if "Q" in sample else "Y"
    return pd.PeriodIndex(dates, freq=freq)


def read_boc(source: str, **kw: Any) -> Dataset:
    """``boc://V39079,FXUSDCAD?start=2024-01-01``: Bank of Canada series by Valet (no key), named as the Bank names
    them (in lower case) and labelled with the Bank's label and unit."""
    codes, query = _address(source, "boc")
    if not codes:
        raise SpecificationError("give Bank of Canada series names, e.g. boc://V39079,FXUSDCAD")
    start, end = _bounds(query, kw)
    params = {k: v for k, v in (("start_date", start), ("end_date", end)) if v}
    url = f"{VALET}/observations/{','.join(urllib.parse.quote(c) for c in codes)}/json"
    found = _json(url + (f"?{urllib.parse.urlencode(params)}" if params else ""))
    if "observations" not in found:
        raise SpecificationError(f"the Bank of Canada did not return {', '.join(codes)}: {found.get('message', 'are the names right?')}")
    details = found.get("seriesDetail", {})
    rows = found["observations"]
    index = _valet_index([r["d"] for r in rows])
    columns: dict[str, pd.Series] = {}
    variables: dict[str, Variable] = {}
    for code in codes:
        if code not in details:
            raise SpecificationError(f"the Bank of Canada has no series {code!r}")
        detail = details[code]
        name = code.lower()
        values = [float(r[code]["v"]) if isinstance(r.get(code), dict) and r[code].get("v") not in (None, "") else float("nan") for r in rows]
        columns[name] = pd.Series(values, index=index)
        variables[name] = Variable(name, label=detail.get("label", code), description=detail.get("description", ""),
                                   units=detail.get("metadata", {}).get("unit", ""), source=f"Bank of Canada, Valet: {code}",
                                   source_key=code, retrieved=datetime.now().isoformat(timespec="seconds"))
    return _frame(columns, variables, f"Bank of Canada: {', '.join(codes)}", "Bank of Canada terms of use (www.bankofcanada.ca/terms)")


register_reader("statcan", read_statcan, Connector("Statistics Canada (Web Data Service)", "vectors of one frequency, e.g. "
                                                   "v62305752,v41690914", "start", "end"))
register_reader("boc", read_boc, Connector("Bank of Canada (Valet)", "series names, e.g. V39079,FXUSDCAD", "start", "end"))
