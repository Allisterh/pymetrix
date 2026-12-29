"""Reference plugin: data from FRED, the World Bank and SDMX providers (ECB, Eurostat, OECD, IMF, BIS, the Pacific
Data Hub, the ABS, the Bundesbank, the ILO and the UN Statistics Division); Statistics Canada and the Bank of Canada are in ``canada`` (statcan://, boc://), DBnomics in ``dbnomics``, the rates and markets sources in ``rates`` (treasury://, nyfed://, gsw://, ofr://, mof://, boj://), the emerging markets' central banks in ``emerging`` (bcb://, bcrp://, hkma://).

    Dataset.read("fred://GDPC1,UNRATE")                          # FRED series; ?vintage=2020-01-30 for ALFRED
    Dataset.read("fred://GDPC1?start=1990Q1&end=2019Q4")         # the periods between (kept after the download)
    Dataset.read("worldbank://NY.GDP.MKTP.CD?country=WSM;TON;FJI&date=2000:2023")   # a panel by country
    Dataset.read("sdmx://ECB/EXR/M.USD+GBP.EUR.SP00.A?startPeriod=2015-01")
    Dataset.read("sdmx://IMF/IMF.STA,CPI/USA+WSM.CPI.CP01.IX.M?entity=COUNTRY")  # a panel by a dimension
    Dataset.read("sdmx://SPC/DF_CPI/A.FJ.INF._T")                  # the Pacific Data Hub (SPC .Stat): Fiji's inflation
    Dataset.read("sdmx://ABS/CPI/1.10001.10.50.Q")                 # the Australian Bureau of Statistics: the CPI
    Dataset.read("sdmx://BBK/BBEX3/M.USD.EUR.BB.AC.A01")           # the Deutsche Bundesbank: US dollars per euro
    register_sdmx_provider("MYCB", "https://data.mycb.org/sdmx/data/{flow}/{key}?format=csvdata")

Written against the Extension API only (an ``io`` reader per URI scheme), so it could be a
separate package. It reads the providers' public web services with the standard library:
SDMX-CSV and SDMX-ML (structure-specific) data messages, FRED's web service (with an API key)
or its CSV download, and the World Bank's JSON API. Every series records where it came from; when a provider states when its
data were released or last updated, that date is the series' vintage (never the download
time). An institution's own SDMX service (a data warehouse) is one ``register_sdmx_provider``
call away, which is how institutional data stores are meant to connect to pymetrix.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import replace
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..errors import SpecificationError
from .._version import __version__
from ..io.registry import Connector, register_reader
from ..metadata import Adjustment, DatasetMeta, Variable, Vintage
from ..plugins import PluginInfo, add_plugin
from . import safe_xml
from .._maturity import maturity
from .._positional import positional

if TYPE_CHECKING:
    from ..data import Dataset

PLUGIN = PluginInfo(
    name="pymetrix-connectors",
    version=__version__,
    license="BSD-3-Clause",
    maintainer="Geoffrey Heenan",
    description="Data from FRED, the World Bank, SDMX providers (ECB, Eurostat, OECD, IMF, BIS, the Pacific Data Hub, the ABS, "
                "the Bundesbank, the ILO, the UN Statistics Division, or your own), "
                "DBnomics, Statistics Canada and the Bank of Canada, and rates and markets (the U.S. Treasury, the New York Fed, "
                "the Federal Reserve Board's GSW curves, the OFR, Japan's Ministry of Finance, the Bank of Japan), and emerging "
                "markets' central banks (Banco Central do Brasil, Banco Central de Reserva del Perú, Hong Kong Monetary Authority)",
    install="included with pymetrix",
)

__all__ = ["PLUGIN", "DownloadTooLarge", "download_limit", "read_fred", "read_sdmx", "read_worldbank", "register_sdmx_provider",
           "sdmx_providers", "set_download_limit"]

TIMEOUT = 60
# The most one download may be, in megabytes: a larger answer is refused (DownloadTooLarge) rather than read into
# memory. PYMETRIX_MAX_DOWNLOAD_MB, or set_download_limit(), sets another.
MAX_DOWNLOAD_MB = 200
_LIMIT: dict[str, float | None] = {"mb": None}  # set_download_limit's
_CHUNK = 1 << 16


class DownloadTooLarge(ConnectionError):
    """An answer larger than the download limit (``download_limit``): not read."""


def download_limit() -> int:
    """The most one download may be, in bytes: ``set_download_limit``'s, else ``PYMETRIX_MAX_DOWNLOAD_MB``'s, else
    ``MAX_DOWNLOAD_MB`` megabytes."""
    mb = _LIMIT["mb"]
    if mb is None:
        given = os.environ.get("PYMETRIX_MAX_DOWNLOAD_MB", "").strip()
        try:
            mb = float(given) if given else MAX_DOWNLOAD_MB
        except ValueError:
            raise SpecificationError(f"PYMETRIX_MAX_DOWNLOAD_MB is a number of megabytes, not {given!r}") from None
        if not mb > 0:
            raise SpecificationError(f"PYMETRIX_MAX_DOWNLOAD_MB is a positive number of megabytes, not {given!r}")
    return int(mb * 2**20)


def set_download_limit(mb: float | None) -> None:
    """Set the most one download may be, in megabytes, for this session (None: back to ``PYMETRIX_MAX_DOWNLOAD_MB``
    or the default, ``MAX_DOWNLOAD_MB``)."""
    if mb is not None and not float(mb) > 0:
        raise SpecificationError(f"the download limit is a positive number of megabytes, not {mb!r}")
    _LIMIT["mb"] = None if mb is None else float(mb)


def _web_only(url: str) -> None:
    """Refuse an address that is not https:// or http:// (a data service's; never a file)."""
    if urllib.parse.urlsplit(str(url)).scheme.lower() not in ("https", "http"):
        from ..connectors import redact

        raise SpecificationError(f"a data service's address is https:// (or http://), not {redact(str(url))!r}")


class _WebRedirects(urllib.request.HTTPRedirectHandler):
    """urllib's redirects, refused when they lead anywhere but https:// or http:// (urllib itself follows one to ftp://)."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        if urllib.parse.urlsplit(urllib.parse.urljoin(req.full_url, newurl)).scheme.lower() not in ("https", "http"):
            raise urllib.error.HTTPError(newurl, code, f"{msg} - Redirection to url '{newurl}' is not allowed", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_web(request: urllib.request.Request, timeout: float = TIMEOUT) -> Any:
    """Open a request to a data service, following its redirects only to https:// and http:// addresses."""
    return urllib.request.build_opener(_WebRedirects).open(request, timeout=timeout)


def _too_large(url: str, limit: int) -> DownloadTooLarge:
    from ..connectors import redact

    return DownloadTooLarge(f"the answer from {redact(url)} is larger than the download limit of {limit / 2**20:g} MB, so "
                            "it was not read (set_download_limit(mb) or PYMETRIX_MAX_DOWNLOAD_MB sets another)")


def read_limited(response: Any, url: str, limit: int | None = None) -> bytes:
    """A response's body, read in chunks, refused (``DownloadTooLarge``) once it is larger than ``limit`` bytes
    (``download_limit()`` by default) or says it will be."""
    limit = download_limit() if limit is None else int(limit)
    declared = str(getattr(response, "headers", {}).get("Content-Length") or "").strip()
    if declared.isdigit() and int(declared) > limit:
        raise _too_large(url, limit)
    chunks, total = [], 0
    while chunk := response.read(_CHUNK):
        total += len(chunk)
        if total > limit:
            raise _too_large(url, limit)
        chunks.append(chunk)
    return b"".join(chunks)


def user_agent() -> str:
    """The one User-Agent every pymetrix connector sends (this module's, the SDMX providers' and DBnomics' through
    ``_get``, and Statistics Canada's and the Bank of Canada's): its name and version with its site, the usual form for a client. FRED and ALFRED close the connection
    without a reply when it is the name and version alone."""
    return f"pymetrix/{__version__} (+https://pymetrix.org)"


def _get(url: str, headers: Mapping[str, str] | None = None) -> bytes:
    """Fetch a URL, with any ``headers`` besides the User-Agent (tests replace this to use recorded responses)."""
    from ..models.source_files import refuse_outside_read

    refuse_outside_read(urllib.parse.urlsplit(url).netloc or "a data service")  # opening a project that is not trusted
    _web_only(url)
    request = urllib.request.Request(url, headers={**(headers or {}), "User-Agent": user_agent()})
    try:
        with open_web(request) as response:
            return read_limited(response, url)
    except urllib.error.HTTPError as exc:
        body = exc.read(_CHUNK)  # an error's text: its start is enough
        if body[:2] == b"\x1f\x8b":  # gzipped although not asked for (the Bank of Japan's errors)
            import zlib

            try:
                body = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(body, _CHUNK)  # a cut-off body reads in part
            except zlib.error:
                pass
        said = body.decode("utf-8", "replace").strip() if len(body) < 200 and b"<" not in body else ""  # .Stat: NoRecordsFound
        try:  # DBnomics: {"message": "Dataset 'IMF/NOPE' not found"}
            found = json.loads(body)
            said = str(found.get("message") or found.get("MESSAGE") or said)
        except (ValueError, AttributeError):
            pass
        message = _sdmx_error(body) or f"HTTP {exc.code} {exc.reason}" + (f": {said}" if said else "")
        raise ConnectionError(f"{message} ({url})") from None
    except urllib.error.URLError as exc:
        raise ConnectionError(f"could not reach {urllib.parse.urlsplit(url).netloc}: {exc.reason}") from None
    except TimeoutError:  # the answer started but stopped coming (the OECD's category schemes): as any failed request
        raise ConnectionError(f"{urllib.parse.urlsplit(url).netloc} did not answer within {TIMEOUT} s ({url})") from None


def as_day(text: Any) -> pd.Timestamp:
    """A vintage asked for (``?vintage=2020-01-31``) as a day, or a SpecificationError that says it is not one."""
    try:
        return pd.Timestamp(str(text)).normalize()
    except (ValueError, TypeError):  # pandas' DateParseError is a ValueError
        raise SpecificationError(f"vintage={text!r} is not a day (e.g. 2024-03-31)") from None


def _ident(text: str) -> str:
    name = re.sub(r"\W+", "_", text).strip("_").lower()
    return name if name and not name[0].isdigit() else f"s_{name}"


def _parse_uri(source: str, scheme: str) -> tuple[str, dict[str, str]]:
    parts = urllib.parse.urlsplit(source)
    if parts.scheme.lower() != scheme:
        raise SpecificationError(f"{source!r} is not a {scheme}:// address")
    path = (parts.netloc + parts.path).strip("/")
    return path, dict(urllib.parse.parse_qsl(parts.query))


def _period_index(values: list[str]) -> pd.PeriodIndex:
    """Periods from SDMX, FRED and World Bank date strings: 2024, 2024-Q1, 2024Q1, 2024-01, 2024-M01, 2024-01-15."""
    sample = values[0]
    if re.fullmatch(r"\d{4}", sample):
        return pd.PeriodIndex(values, freq="Y")
    if re.fullmatch(r"\d{4}-?Q\d", sample):
        return pd.PeriodIndex([v.replace("-", "") for v in values], freq="Q")
    if re.fullmatch(r"\d{4}-M\d{2}", sample) or re.fullmatch(r"\d{4}M\d{2}", sample):
        return pd.PeriodIndex([re.sub(r"-?M", "-", v) for v in values], freq="M")
    if re.fullmatch(r"\d{4}-\d{2}", sample):
        return pd.PeriodIndex(values, freq="M")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", sample):
        return pd.PeriodIndex(values, freq="D")
    raise SpecificationError(f"unrecognised period format {sample!r}")


def _from_dates(dates: pd.DatetimeIndex) -> pd.PeriodIndex:
    """FRED gives the first day of each period: recover the frequency from the spacing."""
    if len(dates) < 3:
        return pd.PeriodIndex(dates, freq="D")
    gaps = np.median(np.diff(dates.values).astype("timedelta64[D]").astype(int))
    freq = "Y" if gaps > 300 else "Q" if gaps > 80 else "M" if gaps > 25 else "W" if gaps > 5 else "D"
    return pd.PeriodIndex(dates, freq=freq)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _vintage(released: date | None) -> Vintage | None:
    return Vintage(released, retrieved=datetime.now()) if released else None


def _dataset(frame: pd.DataFrame, variables: Mapping[str, Variable], title: str, entity: str | None = None,
             vintage: Mapping[str, Any] | None = None, license: str = "") -> Dataset:
    from ..data import Dataset

    meta = DatasetMeta(title=title, license=license, extra={"retrieved": datetime.now().isoformat(timespec="seconds")}, vintage=vintage)
    if entity:
        flat = frame.reset_index()
        return Dataset.from_frame(flat, time="time", entity=entity, variables=dict(variables), meta=meta)
    frame.index.name = "time"
    return Dataset.from_frame(frame.sort_index(), variables=dict(variables), meta=meta)


# ---------------------------------------------------------------------------------------------
# FRED


def _fred_vintage(in_address: str | None, keyword: Any) -> str | None:
    """The one ALFRED vintage of a read, as YYYY-MM-DD: given in the address (``?vintage=``), as ``vintage=``, or
    both when they agree; refused when they differ, so the request, the series and the dataset cannot disagree."""
    found = []
    for where, given in (("the address", in_address), ("vintage=", keyword)):
        if given in (None, "", "latest"):
            continue
        try:
            found.append((where, date.fromisoformat(str(given).strip()).isoformat()))
        except ValueError:
            raise SpecificationError(f"the FRED vintage in {where} is a date, YYYY-MM-DD; not {given!r}") from None
    if len({day for _, day in found}) > 1:
        raise SpecificationError(f"two different vintages asked for: {found[0][1]} in the address and {found[1][1]} "
                                 "as vintage=; give one of them")
    return found[0][1] if found else None


FRED_API = "https://api.stlouisfed.org/fred"
FRED_KEY_PAGE = "https://fredaccount.stlouisfed.org/apikeys"
_FRED_PAGE = 100000  # the most observations FRED's web service gives in one answer


class FredDownloadRefused(ConnectionError):
    """FRED (or ALFRED) refused the anonymous graph download (``fredgraph.csv``): an API key reads through FRED's web
    service instead."""


def fred_refused_message(sid: str, vintage: str | None = None) -> str:
    """What a user is told when FRED refuses the anonymous download: the one message of ``fred://`` and of Data →
    Get data…, saying how to get a key and where to give it."""
    what = f"{sid} as of {vintage} (ALFRED)" if vintage else sid
    return (f"FRED refused the anonymous download of {what} (HTTP 403, Access Denied): FRED's site no longer serves its "
            "graph download (fredgraph.csv) to programs. With a FRED API key pymetrix reads the series through FRED's "
            f"official web service instead. Get a free key at {FRED_KEY_PAGE}, then set FRED_API_KEY in the environment "
            "or enter it in Data → Get data… (or call pymetrix.connectors.set_api_key('fred', ...)): it is kept for this "
            "session only unless you choose to remember it in the system keychain, and never in a script, project, log "
            "or cache.")


def _refused(exc: ConnectionError | None, body: bytes = b"") -> bool:
    """Whether FRED's CDN refused the anonymous download: HTTP 403, or a page (Access Denied) where the CSV should be."""
    if exc is not None:
        return str(exc).startswith("HTTP 403")
    head = body[:2048].lstrip().lower()
    return head.startswith(b"<") or b"access denied" in head


def _fred_key() -> str:
    from ..connectors import api_key

    return api_key("fred")


def _fred_csv(sid: str, vintage: str | None) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """A series from FRED's (or, for a vintage, ALFRED's) public graph download, which needs no key."""
    # a vintage is ALFRED's download: FRED's own ignores vintage_date and gives the latest data
    url = (f"https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={urllib.parse.quote(sid)}"
           f"&vintage_date={urllib.parse.quote(str(vintage))}" if vintage else
           f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={urllib.parse.quote(sid)}")
    try:
        body = _get(url)
    except FredDownloadRefused:
        raise
    except ConnectionError as exc:
        if _refused(exc):
            raise FredDownloadRefused(fred_refused_message(sid, vintage)) from None
        raise
    if _refused(None, body):
        raise FredDownloadRefused(fred_refused_message(sid, vintage))
    table = pd.read_csv(io.BytesIO(body), na_values=["."])
    date_col = table.columns[0]
    # ALFRED names the column by the vintage's own day, GDPC1_20200130: the day asked for, or the last release
    # before it when the series was not released that day
    dated = [c for c in table.columns if vintage and re.fullmatch(rf"{re.escape(sid)}_\d{{8}}", str(c))]
    if len(dated) == 1 and sid not in table.columns:
        table = table.rename(columns={dated[0]: sid})
    if sid not in table.columns:
        raise SpecificationError(f"FRED did not return {sid}: is the ID right?")
    return pd.DatetimeIndex(pd.to_datetime(table[date_col])), table[sid].astype(float).to_numpy()


def _fred_api(path: str, params: Mapping[str, str], key: str, sid: str) -> dict[str, Any]:
    """One answer of FRED's web service (JSON). The key is in the request only: never in an error, a log or the
    dataset (every message is redacted, whatever FRED's answer echoes)."""
    from ..connectors import _redact_secrets

    url = f"{FRED_API}/{path}?" + urllib.parse.urlencode({**params, "api_key": key, "file_type": "json"})
    try:
        body = _get(url)
    except ConnectionError as exc:
        said = str(exc)
        found = re.search(r'"error_message"\s*:\s*"([^"]*)"', said)
        reason = found.group(1).strip() if found else ""
        if "does not exist" in reason.lower():
            raise SpecificationError(f"FRED did not return {sid}: is the ID right? (FRED: {reason})") from None
        if "api_key" in reason.lower() or said.startswith(("HTTP 401", "HTTP 403")):
            raise ConnectionError(_redact_secrets(
                f"FRED's web service refused the API key, reading {sid} ({reason or said.split(' (')[0]}): check the key set as "
                f"FRED_API_KEY or entered in Data → Get data… (a free key is at {FRED_KEY_PAGE})", values=[key])) from None
        raise ConnectionError(_redact_secrets(f"FRED's web service could not be read for {sid}: {said}", values=[key])) from None
    try:
        payload = json.loads(body)
    except ValueError:
        raise ConnectionError(f"FRED's web service did not answer with JSON for {sid}") from None
    if not isinstance(payload, dict):
        raise ConnectionError(f"FRED's web service gave an unexpected answer for {sid}")
    if "error_message" in payload:
        reason = str(payload["error_message"])
        if "does not exist" in reason.lower():
            raise SpecificationError(f"FRED did not return {sid}: is the ID right? (FRED: {reason})")
        raise ConnectionError(_redact_secrets(f"FRED's web service refused the request for {sid}: {reason}", values=[key]))
    return payload


def _fred_series_info(sid: str, key: str) -> dict[str, Any]:
    """The series' metadata from FRED's web service (fred/series): title, units, frequency, seasonal adjustment and
    when it was last updated."""
    found = _fred_api("series", {"series_id": sid}, key, sid).get("seriess") or []
    if not found:
        raise SpecificationError(f"FRED did not return {sid}: is the ID right?")
    return dict(found[0])


def _fred_observations(sid: str, vintage: str | None, key: str) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """A series' observations from FRED's web service (fred/series/observations), page by page; for a vintage, the
    data as they stood on that day (ALFRED's real-time period of one day: the last release on or before it, as
    ALFRED's download gives). FRED's missing value, ".", is NaN, as in the download."""
    params = {"series_id": sid, "limit": str(_FRED_PAGE)}
    if vintage:
        params.update(realtime_start=vintage, realtime_end=vintage)
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        payload = _fred_api("series/observations", {**params, "offset": str(offset)}, key, sid)
        page = list(payload.get("observations") or [])
        rows += page
        count = int(payload.get("count") or 0)
        offset += len(page)
        if not page or offset >= count:
            break
    if not rows:
        raise SpecificationError(f"FRED did not return {sid}: is the ID right?")
    dates = pd.DatetimeIndex(pd.to_datetime([r["date"] for r in rows]))
    values = np.array([np.nan if str(r.get("value", ".")).strip() in (".", "") else float(r["value"]) for r in rows])
    return dates, values


def _fred_extras(info: Mapping[str, Any]) -> dict[str, Any]:
    """What FRED's web service says of a series besides its data: kept with the series (never the key)."""
    names = {"frequency": "frequency", "seasonal_adjustment": "seasonal_adjustment", "last_updated": "last_updated",
             "observation_start": "observation_start", "observation_end": "observation_end"}
    return {"fred": {mine: str(info[theirs]) for mine, theirs in names.items() if info.get(theirs)}}


# FRED's seasonal_adjustment_short: SA, SAAR (annual rate) and SSA (smoothed) are seasonally adjusted, NSA is not;
# anything else (or a read without the key, which has no metadata) leaves the series' adjustment unset
_FRED_ADJUSTMENT = {"SA": "sa", "SAAR": "sa", "SSA": "sa", "NSA": "nsa"}  # Adjustment values


def read_fred(source: str, **kw: Any) -> Dataset:
    """``fred://ID1,ID2``; ``?vintage=YYYY-MM-DD`` gives the data as they were on that date (ALFRED); ``start=`` and
    ``end=`` (periods, e.g. 1990Q1) keep the periods between them: FRED's answer is the whole history, cut here.

    With a FRED API key (``set_api_key("fred", ...)``, ``FRED_API_KEY``, or one remembered in the keychain) the series
    are read through FRED's web service (api.stlouisfed.org), which also gives each series' title, units, frequency,
    seasonal adjustment and last update; the key is always preferred when there is one. Without a key, FRED's (or
    ALFRED's) public graph download is tried; when FRED refuses it, ``FredDownloadRefused`` says how to get a key.
    The data, the series' names, sources and vintages are the same either way; the key is never kept with them."""
    path, query = _parse_uri(source, "fred")
    ids = [i.strip().upper() for i in path.split(",") if i.strip()]
    if not ids:
        raise SpecificationError("give FRED series IDs, e.g. fred://GDPC1,UNRATE")
    vintage = _fred_vintage(query.get("vintage"), kw.get("vintage"))
    key = _fred_key()
    columns, variables = {}, {}
    freqs = set()
    for sid in ids:
        info: dict[str, Any] = {}
        if key:
            info = _fred_series_info(sid, key)
            dates, values = _fred_observations(sid, vintage, key)
        else:
            dates, values = _fred_csv(sid, vintage)
        index = _from_dates(dates)
        freqs.add(index.freqstr)
        name = _ident(sid)
        columns[name] = pd.Series(values, index=index)
        note = f" (ALFRED vintage as of {vintage})" if vintage else ""
        released = date.fromisoformat(vintage) if vintage else None  # ALFRED: the data as released by that date
        more: dict[str, Any] = {}
        if info:
            more = {"description": str(info.get("title") or ""), "units": str(info.get("units") or ""),
                    "extra": _fred_extras(info)}
            adjustment = _FRED_ADJUSTMENT.get(str(info.get("seasonal_adjustment_short") or "").upper())
            if adjustment:
                more["adjustment"] = Adjustment(adjustment)
        variables[name] = Variable(name, label=sid, source=f"FRED, Federal Reserve Bank of St. Louis: {sid}{note}", source_key=sid,
                                   vintage=_vintage(released), retrieved=_now(), **more)
    if len(freqs) > 1:
        raise SpecificationError(f"the series have different frequencies ({', '.join(sorted(freqs))}); read them separately")
    frame = pd.DataFrame(columns)
    # the one vintage asked for, in the address or as vintage=: Dataset.read keeps it as meta.vintage
    request = {"policy": "as_of", "date": vintage} if vintage else None
    data = _dataset(frame, variables, f"FRED: {', '.join(ids)}", vintage=request)
    start, end = query.get("start") or kw.get("start"), query.get("end") or kw.get("end")
    return data.select(span=(start or None, end or None)) if start or end else data


# ---------------------------------------------------------------------------------------------
# World Bank


def read_worldbank(source: str, **kw: Any) -> Dataset:
    """``worldbank://INDICATOR1,INDICATOR2?country=WSM;TON&date=2000:2023`` (default: all countries), as a
    panel by country (ISO3 codes); ``start=2000&end=2023`` is the same as ``date=2000:2023``. The World Bank's
    last-update date is the vintage. A year the World Bank lists without a value (null) is kept, as a missing value."""
    path, query = _parse_uri(source, "worldbank")
    start, end = query.pop("start", ""), query.pop("end", "")
    if (start or end) and "date" not in query:  # the API takes years: 2000:2023
        query["date"] = f"{str(start or 1960)[:4]}:{str(end or date.today().year)[:4]}"
    indicators = [i.strip() for i in path.split(",") if i.strip()]
    if not indicators:
        raise SpecificationError("give World Bank indicator codes, e.g. worldbank://NY.GDP.MKTP.CD")
    country = query.get("country", "all")
    rows: dict[tuple[str, str], dict[str, float]] = {}
    variables = {}
    for indicator in indicators:
        page, pages = 1, 1
        label, updated = indicator, None
        while page <= pages:
            params = {"format": "json", "per_page": query.get("per_page", "20000"), "page": str(page)}
            if "date" in query:
                params["date"] = query["date"]
            url = (f"https://api.worldbank.org/v2/country/{urllib.parse.quote(country, safe=';')}/indicator/"
                   f"{urllib.parse.quote(indicator)}?{urllib.parse.urlencode(params)}")
            payload = json.loads(_get(url))
            if not isinstance(payload, list) or len(payload) < 2 or payload[1] is None:
                message = payload[0].get("message", [{}])[0].get("value") if isinstance(payload, list) and payload else None
                raise SpecificationError(f"the World Bank returned no data for {indicator} ({message or 'check the codes'})")
            head, data = payload
            pages = int(head.get("pages", 1))
            updated = head.get("lastupdated", updated)
            for obs in data:
                label = obs["indicator"]["value"]
                code = obs.get("countryiso3code") or obs["country"]["id"]
                # a period published without a value is kept, missing: an unavailable observation, not an absent period
                value = obs.get("value")
                rows.setdefault((code, obs["date"]), {})[_ident(indicator)] = np.nan if value is None else float(value)
            page += 1
        released = date.fromisoformat(updated) if updated else None
        variables[_ident(indicator)] = Variable(_ident(indicator), label=label, source=f"World Bank: {indicator}", source_key=indicator,
                                                vintage=_vintage(released), retrieved=_now())
    if not rows:
        raise SpecificationError("the World Bank returned no observations")
    keys = sorted(rows)
    periods = _period_index([k[1] for k in keys])
    frame = pd.DataFrame([rows[k] for k in keys], columns=list(variables))
    frame.insert(0, "country", [k[0] for k in keys])
    frame.insert(1, "time", periods)
    return _dataset(frame.set_index(["country", "time"]), variables, f"World Bank: {', '.join(indicators)}", entity="country")


# ---------------------------------------------------------------------------------------------
# SDMX


_PROVIDERS: dict[str, str] = {
    "ECB": "https://data-api.ecb.europa.eu/service/data/{flow}/{key}?format=csvdata",
    "ESTAT": "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/{flow}/{key}?format=SDMX-CSV",
    "OECD": "https://sdmx.oecd.org/public/rest/data/{flow}/{key}?format=csvfile",
    "IMF": "https://api.imf.org/external/sdmx/2.1/data/{flow}/{key}",
    "BIS": "https://stats.bis.org/api/v1/data/{flow}/{key}?format=csv",
    # the Pacific Data Hub (SPC .Stat, the Pacific Community's NSI web service): SDMX 2.1 REST; csvfile is SDMX-CSV 1.0
    # (asked in the URL: with no format it answers SDMX-ML generic data, which is not read here)
    "SPC": "https://stats-sdmx-disseminate.pacificdata.org/rest/data/{flow}/{key}?format=csvfile",
    # the Australian Bureau of Statistics' Data API (a .Stat NSI web service, as SPC's): SDMX 2.1 REST, SDMX-CSV 1.0
    "ABS": "https://data.api.abs.gov.au/rest/data/{flow}/{key}?format=csvfile",
    # the Deutsche Bundesbank's SDMX web service, the ILO's (ILOSTAT) and the UN Statistics Division's (data.un.org/ws,
    # the SDG Global Database and UNdata): SDMX 2.1 REST, SDMX-CSV asked for by the Accept header (_HEADERS)
    "BBK": "https://api.statistiken.bundesbank.de/rest/data/{flow}/{key}",
    "ILO": "https://sdmx.ilo.org/rest/data/{flow}/{key}",
    "UNSD": "https://data.un.org/ws/rest/data/{flow}/{key}",
}
_ALIASES = {"EUROSTAT": "ESTAT", "PDH": "SPC", "PACIFICDATA": "SPC", "AUSSTATS": "ABS", "BUNDESBANK": "BBK",
            "ILOSTAT": "ILO", "UNDATA": "UNSD"}
# headers a provider's data request sends besides the User-Agent: SDMX-CSV 1.0 by content negotiation (the SDMX 2.1
# REST standard's media type), for the providers whose URL takes no format parameter
SDMX_CSV = "application/vnd.sdmx.data+csv;version=1.0.0"
# (the Bundesbank answers in German, separated by semicolons, unless asked for English: BBK_TITLE_ENG and commas)
_HEADERS: dict[str, dict[str, str]] = {"BBK": {"Accept": SDMX_CSV, "Accept-Language": "en"}, "ILO": {"Accept": SDMX_CSV},
                                       "UNSD": {"Accept": SDMX_CSV}}
# a provider's licence or terms of use, kept as the dataset's ``meta.license`` (providers not listed: their own sites')
SDMX_TERMS = {
    "SPC": "Pacific Data Hub terms of use (pacificdata.org/terms-of-use); attribute the Pacific Community (SPC) and the "
           "national source the dataflow names",
    "ABS": "Creative Commons Attribution 4.0 International (CC BY 4.0); attribute the Australian Bureau of Statistics "
           "(Source: Australian Bureau of Statistics)",
    "BBK": "Deutsche Bundesbank terms of use (bundesbank.de); attribute the source: Deutsche Bundesbank",
    "ILO": "ILOSTAT terms of use (ilostat.ilo.org); attribute the International Labour Organization (Source: ILOSTAT)",
    "UNSD": "UNdata terms of use (data.un.org): free of charge, may be copied and redistributed with UNdata cited as the "
            "reference; attribute the United Nations Statistics Division and the source the dataflow names",
}


@maturity("beta")
@positional()
def register_sdmx_provider(name: str, url: str, structure_url: str = "", agency: str = "all") -> None:
    """Add an SDMX web service, e.g. an institution's own: ``url`` has ``{flow}`` and ``{key}`` placeholders
    and returns SDMX-CSV or SDMX-ML structure-specific data. ``structure_url``, the service's REST root (where
    ``/dataflow/{agency}`` answers), makes its dataflows searchable in Data → Get data…; ``agency`` is the
    maintenance agency to list ("all" for every one)."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(name)):
        raise SpecificationError(f"an SDMX provider's name is letters, digits, '_', '-' and '.', as sdmx://NAME/FLOW/KEY "
                                 f"holds it, not {name!r}")
    if "{flow}" not in url or "{key}" not in url:
        raise SpecificationError("the URL template needs {flow} and {key}")
    _web_only(url)
    if structure_url:
        _web_only(structure_url)
    _PROVIDERS[name.upper()] = url
    if structure_url:
        from .connector_search import SDMX_STRUCTURES

        SDMX_STRUCTURES[name.upper()] = (structure_url.rstrip("/"), agency, "all")
    from .. import catalogues

    catalogues._forget("sdmx")  # Get data's providers and folders, remembered for the session, include it at once


def sdmx_providers() -> dict[str, str]:
    """The SDMX providers ``read_sdmx`` knows, by name (``"ECB"``, ``"IMF"``, ...), each with its data URL template: the built-in
    ones and those added with ``register_sdmx_provider``. A copy: changing it changes nothing."""
    return dict(_PROVIDERS)


_NOT_DIMENSIONS = {"DATAFLOW", "KEY", "LAST UPDATE", "TIME_PERIOD", "OBS_VALUE", "STRUCTURE", "STRUCTURE_ID", "ACTION"}


def _sdmx_error(body: bytes) -> str | None:
    text = body[:4000].decode("utf-8", "replace")
    if "Error" in text and "<" in text:
        found = re.search(r"<(?:\w+:)?Text[^>]*>(.*?)</(?:\w+:)?Text>", text, re.S)
        if found:
            return "SDMX: " + " ".join(found.group(1).split())
    return None


# Units and multipliers: UNIT_MEASURE (or UNIT, as the ECB names it) and UNIT_MULT, the power of ten the values are
# in. The most specific statement wins: an observation's own, else its series', else the dataset's (SDMX-ML; in
# SDMX-CSV every row carries its own). They become the variable's ``units`` and ``scale``; the values are kept as
# published (2.4 with UNIT_MULT 6 is 2.4 with scale 6, i.e. 2.4 million), as pymetrix keeps scale for every series.
# The Bundesbank names them BBK_UNIT and BBK_UNIT_MULT, and a series' English title BBK_TITLE_ENG.
_UNIT_ATTRIBUTES = ("UNIT_MEASURE", "UNIT", "BBK_UNIT")
_MULT_ATTRIBUTES = ("UNIT_MULT", "BBK_UNIT_MULT")
_TITLE_ATTRIBUTES = ("TITLE", "BBK_TITLE_ENG", "BBK_TITLE")  # BBK_TITLE: the Bundesbank's German answer


def _attribute(names: tuple[str, ...], *levels: Mapping[str, Any]) -> str:
    """The first non-empty attribute of ``names`` (any case), from the most specific level given first."""
    for attrs in levels:
        upper = {str(k).upper(): v for k, v in attrs.items()}
        for name in names:
            value = str(upper.get(name) or "").strip()
            if value:
                return value
    return ""


def _new_series(dims: Mapping[str, str], title: str) -> dict[str, Any]:
    return {"dims": dict(dims), "title": title, "obs": {}, "where": {}, "units": {}, "mults": {}, "notes": [], "group": {}}


# Fiscal years, as the IMF's World Economic Outlook states them: on each country and indicator's group (SDMX-ML
# <Group>), START_END_MONTHS_OF_REPORTING_YEAR ("April/March") and, in METHODOLOGY_NOTES, how a fiscal year is
# mapped to the calendar year it is published under: "FY(t/t+1) = CY(t)" (India: named by the year it starts) or
# "FY(t-1/t) = CY(t)" (Pakistan, Egypt: by the year it ends). REPORTING_PERIOD_TYPE is defined but left empty.
_MONTH_NAMES = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
_NAMED_BY_START = re.compile(r"FY\(\s*t\s*/\s*t\s*\+\s*1\s*\)\s*=\s*CY\(\s*t\s*\)", re.IGNORECASE)
_NAMED_BY_END = re.compile(r"FY\(\s*t\s*-\s*1\s*/\s*t\s*\)\s*=\s*CY\(\s*t\s*\)", re.IGNORECASE)


def _reporting_year(attrs: Mapping[str, str]) -> dict[str, str] | None:
    """A series' fiscal year from its attributes: ``{"months": "April/March", "freq": "Y-MAR", "named_by": "start"}``
    (``named_by`` "start", "end", or "" when the notes do not say); None for calendar years or no statement."""
    months = _attribute(("START_END_MONTHS_OF_REPORTING_YEAR",), attrs)
    found = re.fullmatch(r"\s*([A-Za-z]{3,})\s*/\s*([A-Za-z]{3,})\s*", months)
    if not found:
        return None
    first, last = (found.group(k)[:3].upper() for k in (1, 2))
    if first not in _MONTH_NAMES or last not in _MONTH_NAMES or last == "DEC":
        return None  # calendar years, or months pymetrix cannot place
    if _MONTH_NAMES.index(first) != (_MONTH_NAMES.index(last) + 1) % 12:
        return None  # not twelve months in a row: left as published
    notes = _attribute(("METHODOLOGY_NOTES",), attrs)
    named = "start" if _NAMED_BY_START.search(notes) else "end" if _NAMED_BY_END.search(notes) else ""
    return {"months": months.strip(), "freq": f"Y-{last}", "named_by": named}


def _fiscal_description(info: Mapping[str, str], moved: bool) -> str:
    """What the periods of a series of fiscal years mean, for its description."""
    freq, months = info["freq"], info["months"]
    if not info["named_by"]:
        return (f"Fiscal years ({months}); the source does not say which calendar year names each, so the periods are as "
                "published, under calendar-year labels.")
    rule = "FY(t/t+1) = CY(t)" if info["named_by"] == "start" else "FY(t-1/t) = CY(t)"
    shift = 1 if info["named_by"] == "start" else 0
    example = pd.Period(str(2023 + shift), freq=freq)
    span = f"{example.start_time:%B %Y} to {example.end_time:%B %Y}"
    said = f"Fiscal years ({months}), which the source names by the year they {info['named_by']} ({rule})"
    if moved:
        return f"{said}; read as {freq} periods (fiscal=1), each labelled by the year it ends: {example.year} is {span}."
    return (f"{said}: 2023 here is {span}. The periods are as published, under calendar-year labels; read with fiscal=1 "
            f"to put them on {freq}.")


def _groups_of(series: list[dict[str, Any]], groups: list[dict[str, str]]) -> None:
    """Give each series the attributes of the groups it belongs to (a group names some of the series' dimensions)."""
    for s in series:
        for g in groups:
            keys = [k for k in g if k in s["dims"]]
            if keys and all(g[k] == s["dims"][k] for k in keys):
                s["group"].update({k: v for k, v in g.items() if k not in s["dims"]})


def _on_fiscal_years(series: list[dict[str, Any]], columns: Mapping[Any, pd.Series], keys: Mapping[Any, str],
                     infos: Mapping[Any, dict[str, str] | None]) -> dict[Any, pd.Series]:
    """``fiscal=1``: the annual series put on their fiscal-year frequency, each labelled as pandas labels it (by the
    year it ends). A dataset has one frequency, so every series must have the same fiscal year (or none say one)."""
    if not any(_attribute(("START_END_MONTHS_OF_REPORTING_YEAR",), s["group"]) for s in series):
        raise SpecificationError("fiscal=1 reads the fiscal years the source states (the IMF's WEO states them for each "
                                 "country and indicator); this response states none")
    freqs: dict[str, list[str]] = {}
    for column, values in columns.items():
        info = infos[column]
        if not (isinstance(values.index, pd.PeriodIndex) and values.index.freqstr.startswith("Y")):
            raise SpecificationError(f"fiscal=1 is for annual series; {keys[column]} is {values.index.freqstr}")
        freqs.setdefault(info["freq"] if info else "Y (calendar years)", []).append(keys[column])
        if info and not info["named_by"]:
            raise SpecificationError(f"fiscal=1: the source says {keys[column]} is in fiscal years ({info['months']}) but not "
                                     "which calendar year names each; read it without fiscal=1 and check the source's notes")
    if len(freqs) > 1:
        listed = "; ".join(f"{f}: {', '.join(k)}" for f, k in freqs.items())
        raise SpecificationError(f"fiscal=1 puts the series on their fiscal years, but they have different ones ({listed}); "
                                 "a dataset has one frequency: read each group separately")
    out: dict[Any, pd.Series] = {}
    for column, values in columns.items():
        info = infos[column]
        if info is None:
            out[column] = values
            continue
        shift = 1 if info["named_by"] == "start" else 0
        index = pd.PeriodIndex([pd.Period(str(p.year + shift), freq=info["freq"]) for p in values.index], freq=info["freq"])
        out[column] = pd.Series(values.to_numpy(), index=index)
    return out


def _observe(s: dict[str, Any], period: str, value: float, where: int, noun: str, unit: str, mult: str) -> None:
    """Add one observation to a series; a period given twice is refused unless both values agree (kept once, noted)."""
    key = ".".join(s["dims"].values())
    if period in s["obs"]:
        first, before = s["obs"][period], s["where"][period]
        if not (first == value or (np.isnan(first) and np.isnan(value))):
            raise SpecificationError(f"SDMX: duplicate observations of series {key} for {period}, {noun}s {before} and {where}, "
                                     f"with different values ({first:g} and {value:g}); the response does not say which "
                                     "is right, so neither is read")
        s["notes"].append(f"{period}: {noun}s {before} and {where} of the response repeat the same observation ({value:g}); kept once")
        return
    s["obs"][period], s["where"][period] = value, where
    if unit:
        s["units"].setdefault(unit, where)
    if mult:
        s["mults"].setdefault(mult, where)


def _units(s: dict[str, Any], noun: str) -> tuple[str, int]:
    """A series' one unit and multiplier; mixed ones are refused (values in different units are not one series)."""
    key = ".".join(s["dims"].values())
    for what, found in (("units", s["units"]), ("unit multipliers (UNIT_MULT)", s["mults"])):
        if len(found) > 1:
            listed = " and ".join(f"{v} ({noun} {w})" for v, w in found.items())
            raise SpecificationError(f"SDMX: series {key} has mixed {what}: {listed}; read the parts separately")
    unit = next(iter(s["units"]), "")
    mult = next(iter(s["mults"]), "0")
    try:
        scale = int(float(mult))
    except ValueError:
        raise SpecificationError(f"SDMX: series {key} has a unit multiplier (UNIT_MULT) that is not a power of ten: {mult!r}") from None
    return unit, scale


def _series_from_csv(body: bytes, n_dims: int | None) -> tuple[list[dict[str, Any]], date | None]:
    text = body.decode("utf-8-sig")
    first = text.split("\n", 1)[0]
    delimiter = ";" if first.count(";") > first.count(",") else ","  # the Bundesbank's SDMX-CSV is separated by semicolons
    rows = list(csv.DictReader(io.StringIO(text), delimiter=delimiter))
    if not rows or "TIME_PERIOD" not in rows[0] or "OBS_VALUE" not in rows[0]:
        raise SpecificationError("the response is not SDMX-CSV data (no TIME_PERIOD and OBS_VALUE columns)")
    header = list(rows[0])
    dims = header[: header.index("TIME_PERIOD")]
    dims = [d for d in dims if d.upper() not in _NOT_DIMENSIONS][:n_dims]  # the key's positions; the rest are attributes
    released = None
    if "LAST UPDATE" in header and rows[0]["LAST UPDATE"]:
        released = datetime.strptime(rows[0]["LAST UPDATE"].split()[0], "%d/%m/%y").date()
    series: dict[tuple[str, ...], dict[str, Any]] = {}
    for row_number, r in enumerate(rows, start=2):  # the header is row 1
        key = tuple(r[d] for d in dims)
        s = series.setdefault(key, _new_series(dict(zip(dims, key)), _attribute(_TITLE_ATTRIBUTES, r)))
        value = r["OBS_VALUE"].strip()
        _observe(s, r["TIME_PERIOD"], float(value) if value not in ("", "NaN", "NA") else np.nan, row_number, "row",
                 _attribute(_UNIT_ATTRIBUTES, r), _attribute(_MULT_ATTRIBUTES, r))
    return list(series.values()), released


def _series_from_xml(body: bytes, n_dims: int | None) -> tuple[list[dict[str, Any]], date | None]:
    root = safe_xml.fromstring(body, "the SDMX answer")
    if root.tag.endswith("Error"):
        raise SpecificationError(_sdmx_error(body) or "the SDMX service returned an error")
    released = None
    dataset_attrs: Mapping[str, str] = {}
    series: dict[tuple[tuple[str, str], ...], dict[str, Any]] = {}
    groups: list[dict[str, str]] = []
    count = 0
    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag == "DataSet":
            dataset_attrs = element.attrib
            stamp = element.attrib.get("UPDATE_DATE") or element.attrib.get("PUBLICATION_DATE")
            if stamp:
                released = datetime.fromisoformat(stamp[:19]).date()
        elif tag == "Group":  # attributes of the series that share some dimensions (the IMF's WEO: country and indicator)
            groups.append({k: v for k, v in element.attrib.items() if not k.startswith("{")})
        elif tag == "Series":
            attrs = {k: v for k, v in element.attrib.items() if not k.startswith("{")}
            title = attrs.pop("TITLE", "")
            dims = dict(list(attrs.items())[:n_dims])  # dimensions come first, then attributes
            s = series.setdefault(tuple(dims.items()), _new_series(dims, title))
            for o in element:
                if o.tag.rsplit("}", 1)[-1] != "Obs" or "TIME_PERIOD" not in o.attrib:
                    continue
                count += 1
                _observe(s, o.attrib["TIME_PERIOD"], float(o.attrib.get("OBS_VALUE", "nan")), count, "observation",
                         _attribute(_UNIT_ATTRIBUTES, o.attrib, attrs, dataset_attrs),
                         _attribute(_MULT_ATTRIBUTES, o.attrib, attrs, dataset_attrs))
    if not series:
        raise SpecificationError("the SDMX message has no series")
    _groups_of(list(series.values()), groups)
    return list(series.values()), released


def read_sdmx(source: str, **kw: Any) -> Dataset:
    """``sdmx://PROVIDER/FLOW/KEY?startPeriod=...&endPeriod=...``. Several series (a key with ``+`` or a
    wildcard) become several columns, named by the dimensions that differ; ``entity=DIMENSION`` makes a
    panel by that dimension instead; ``name=...`` names a single series (one per entity in a panel), and is
    refused when the response has several. Two series whose names would be the same are refused, as are two
    different values for one series and period (an equal repeat is kept once, noted in the variable's
    ``extra["notes"]``). Each series' unit (UNIT_MEASURE) and multiplier (UNIT_MULT) are its ``units`` and
    ``scale``, the values kept as published; a series with mixed units or multipliers is refused.

    Fiscal years: where the source states a series' fiscal year (the IMF's WEO does, for each country and indicator:
    the months, and whether ``FY(t/t+1) = CY(t)``, named by the year it starts, or ``FY(t-1/t) = CY(t)``, by the
    year it ends), the variable's description says so and ``extra["fiscal_year"]`` holds it (``months``, ``freq``,
    ``named_by``). The periods are as published, under calendar-year labels, unless ``fiscal=1`` is given: the annual
    series are then put on their fiscal-year frequency (``Y-MAR`` for April-March), labelled as pandas labels fiscal
    years, by the year they end (India's 2023, April 2023 to March 2024, becomes 2024). A dataset has one frequency,
    so series with different fiscal years are refused with ``fiscal=1``: read them separately."""
    path, query = _parse_uri(source, "sdmx")
    parts = path.split("/", 2)
    if len(parts) != 3:
        raise SpecificationError("write sdmx://PROVIDER/FLOW/KEY, e.g. sdmx://ECB/EXR/M.USD.EUR.SP00.A")
    provider, flow, key = parts
    provider = _ALIASES.get(provider.upper(), provider.upper())
    if provider not in _PROVIDERS:
        raise SpecificationError(f"unknown SDMX provider {provider!r}; known: {', '.join(_PROVIDERS)} (add one with register_sdmx_provider)")
    entity = query.pop("entity", None) or kw.get("entity")
    single_name = query.pop("name", None) or kw.get("name")
    fiscal_option = query.pop("fiscal", None) or kw.get("fiscal")
    fiscal = str(fiscal_option).strip().lower() in ("1", "true", "yes") or fiscal_option is True
    if fiscal_option not in (None, "", False) and not fiscal and str(fiscal_option).strip().lower() not in ("0", "false", "no"):
        raise SpecificationError(f"fiscal= is 1 (put annual series on their fiscal years) or 0, not {fiscal_option!r}")
    url = _PROVIDERS[provider].format(flow=urllib.parse.quote(flow, safe=",@"), key=urllib.parse.quote(key, safe="+.*"))
    if query:
        url += ("&" if "?" in url else "?") + urllib.parse.urlencode(query)
    headers = _HEADERS.get(provider)
    body = _get(url, headers) if headers else _get(url)
    n_dims = None if key.lower() in ("", "all", "*") else len(key.split("."))
    xml = body.lstrip()[:1] == b"<"
    series, released = _series_from_xml(body, n_dims) if xml else _series_from_csv(body, n_dims)
    noun = "observation" if xml else "row"
    varying = [d for d in series[0]["dims"] if len({s["dims"].get(d) for s in series}) > 1]
    if entity and entity not in series[0]["dims"]:
        raise SpecificationError(f"no dimension {entity!r}; dimensions: {list(series[0]['dims'])}")
    name_dims = [d for d in varying if d != entity]
    if single_name and name_dims:
        per = f" for each {entity}" if entity else ""
        raise SpecificationError(f"name={single_name!r} names a single series, but the response has {len(series)} series "
                                 f"(differing in {', '.join(name_dims)}{per}); leave name= out to read each as its own "
                                 "column, or narrow the key to one series")
    vintage = _vintage(released)
    columns: dict[Any, pd.Series] = {}
    variables: dict[str, Variable] = {}
    named: dict[Any, str] = {}
    infos: dict[Any, dict[str, str] | None] = {}
    fiscal_of: dict[str, list[tuple[str, dict[str, str]]]] = {}
    base = single_name or (flow.split(",")[1] if "," in flow else flow)  # "IMF.STA,CPI" -> CPI
    for s in series:
        name = _ident("_".join(s["dims"][d] for d in name_dims)) if name_dims and not single_name else _ident(base)
        series_key = ".".join(s["dims"].values())
        column = (s["dims"][entity], name) if entity else name
        if column in named:  # e.g. U-S and U_S both become u_s
            raise SpecificationError(f"two series would both be named {name!r}: {named[column]} and {series_key}; "
                                     "read them separately")
        named[column] = series_key
        periods = list(s["obs"])
        values = pd.Series(list(s["obs"].values()), index=_period_index(periods) if periods else pd.PeriodIndex([], freq="M"))
        label = s["title"] or ".".join("*" if d == entity else v for d, v in s["dims"].items())
        units, scale = _units(s, noun)
        notes = list(variables[name].extra.get("notes", [])) if name in variables else []
        notes += [f"{series_key} {n}" for n in s["notes"]]
        annual = isinstance(values.index, pd.PeriodIndex) and values.index.freqstr.startswith("Y")
        info = infos[column] = _reporting_year(s["group"]) if annual else None
        if info:
            fiscal_of.setdefault(name, []).append((series_key, info))
        extra: dict[str, Any] = {"notes": notes} if notes else {}
        variables[name] = Variable(name, label=label.strip(), units=units, scale=scale, source=f"{provider} SDMX: {flow}/{key}",
                                   source_key=f"{flow}/{series_key}", vintage=vintage, retrieved=_now(), extra=extra)
        columns[column] = values
    if fiscal:
        columns = _on_fiscal_years(series, columns, named, infos)
    for name, found in fiscal_of.items():  # each variable's fiscal year: one, or one per entity of a panel
        described = {_fiscal_description(info, fiscal) for k, info in found}
        text = " ".join(sorted(described)) if len(described) == 1 else " ".join(
            f"{k}: {_fiscal_description(info, fiscal)}" for k, info in found)
        held = found[0][1] if len(found) == 1 else {k: info for k, info in found}
        v = variables[name]
        variables[name] = replace(v, description=text, extra={**dict(v.extra), "fiscal_year": held})
    title = f"{provider}: {flow}/{key}"
    if entity:
        pieces = [pd.DataFrame({entity: ent, "time": values.index, name: values.to_numpy()}) for (ent, name), values in columns.items()]
        long = pd.concat(pieces).groupby([entity, "time"], sort=True).first()  # one row per entity and period
        return _dataset(long[list(variables)], variables, title, entity=entity, license=SDMX_TERMS.get(provider, ""))
    return _dataset(pd.DataFrame(columns), variables, title, license=SDMX_TERMS.get(provider, ""))


add_plugin(PLUGIN)
register_reader("fred", read_fred, Connector("FRED (Federal Reserve Bank of St. Louis)", "series IDs, e.g. GDPC1,UNRATE",
                                          "start", "end", vintage=True, search=True,
                                          search_note="searching needs a FRED API key (FRED_API_KEY); reading the data does not"))
register_reader("worldbank", read_worldbank, Connector("World Bank", "indicator codes, e.g. NY.GDP.MKTP.CD; a panel by country "
                                                                     "(Options: country=WSM;TON)", "start", "end", search=True,
                                                       search_note="indicators of a source (the World Development Indicators by default), topics and countries"))
register_reader("sdmx", read_sdmx, Connector("SDMX (ECB, Eurostat, OECD, IMF, BIS, Pacific Data Hub, ABS, Bundesbank, ILO, UNSD or your own)",
                                             "PROVIDER/FLOW/KEY, e.g. ECB/EXR/M.USD.EUR.SP00.A", "startPeriod", "endPeriod", search=True,
                                             search_note="a provider's dataflows, then their dimensions' codes for the series key"))

from . import connector_search  # noqa: E402,F401  (the searchers of these three connectors)
from . import canada  # noqa: E402,F401  (statcan:// and boc://: Statistics Canada and the Bank of Canada)
from . import rates  # noqa: E402,F401  (treasury://, nyfed://, gsw://, ofr://, mof://, boj://: rates and markets)
from . import emerging  # noqa: E402,F401  (bcb://, bcrp://, hkma://: emerging markets' central banks)
from . import dbnomics  # noqa: E402,F401  (dbnomics://: DBnomics, which keeps each original provider's name and terms)
from . import philly  # noqa: E402,F401  (philly://: the Philadelphia Fed's Real-Time Data Set for Macroeconomists)
from . import ecb_rtd  # noqa: E402,F401  (ecb-rtd://: the ECB's Real-Time Database for the euro area)
from . import bbk_rt  # noqa: E402,F401  (bbk-rt://: the Bundesbank's real-time data for Germany)
from . import oecd_rev  # noqa: E402,F401  (oecd-rev://: the OECD's revisions database, monthly editions since 1999)
from . import ons_rt  # noqa: E402,F401  (ons-rt://: the ONS's revisions triangles)
from . import boc_rt  # noqa: E402,F401  (boc-rt://: the Bank of Canada's real-time data, its staff projections' history)
from . import statcan_rt  # noqa: E402,F401  (statcan-rt://: Statistics Canada's GDP vintages)
from . import catalogues  # noqa: E402,F401  (their catalogues, for Data → Get data…: pymetrix.catalogues)
