"""Emerging markets: keyless connectors to central banks' own statistics services, read by ``Dataset.read`` and
listed together in Data → Get data… (the ``emerging`` catalogue).

    Dataset.read("bcb://432,11?start=2020-01-01")             # Banco Central do Brasil, SGS: Selic target, Selic (daily)
    Dataset.read("bcb://433,4189?start=2000-01")              # SGS: IPCA (monthly change), Selic in the month annualised
    Dataset.read("bcrp://PD04637PD,PD04638PD?start=2024-01")  # Banco Central de Reserva del Perú: interbank USD/PEN, daily
    Dataset.read("bcrp://PN01273PM,PD04722MM")                # BCRPData: CPI inflation (12 months), the policy rate
    Dataset.read("hkma://hibor_overnight,hibor_3m,efb_91d")   # Hong Kong Monetary Authority: HIBOR fixings, EFB yields

None needs a key. Every read takes codes of one frequency (``start`` and ``end`` are periods or dates, as for
statcan://), names each series as ``pymetrix.catalogues.short_name`` makes it from its code (``432`` → ``s_432``,
``PD04637PD`` → ``pd04637pd``, ``hibor_3m``), and labels it with the source's title, its units where the source gives
them, and a source line that carries the source's terms. None of these services states when a value was released or
keeps earlier releases, so no vintage is made up and ``vintage=`` other than "latest" is refused.

Sources, their terms and what each scheme reads (each checked on 2026-12-21; the terms are in each series' source line
and the dataset's licence):

bcb://  Banco Central do Brasil, the SGS (Sistema Gerenciador de Séries Temporais), by series code: its JSON API
    (api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados), documented on the Bank's open-data portal
    (dadosabertos.bcb.gov.br, e.g. the dataset "432-taxa-de-juros---meta-selic-definida-pelo-copom"). Since 26 March
    2025 a daily series is served at most ten years a request: a longer span (or none) is read ten years at a time,
    from the end back to ``start`` (or, with no ``start``, until a span holds nothing). Titles and frequencies come
    from the SGS's OData service (www3.bcb.gov.br/sgspub/rest/odata/Series), units from the open-data portal's CKAN
    API where it lists the series. Licence: Open Data Commons Open Database License (ODbL), as the portal states for
    the SGS datasets (opendefinition.org/licenses/odc-odbl); cite the Banco Central do Brasil.
bcrp://  Banco Central de Reserva del Perú, BCRPData's API for developers (estadisticas.bcrp.gob.pe/estadisticas/series/
    api, documented at estadisticas.bcrp.gob.pe/estadisticas/series/ayuda/api), by series code (``PN01273PM``,
    ``PD04637PD``: the last letter is the frequency, D, M, Q or A). One series a request (the API returns a
    request's series sorted by code, not in the order asked, and drops those of another frequency). The titles are
    the Bank's, in Spanish. Terms of use (estadisticas.bcrp.gob.pe/estadisticas/series/ayuda/condiciones-de-uso): the
    content may be reproduced in whole or in part without express authorisation provided the source is cited.
    Searched by its metadata file (estadisticas.bcrp.gob.pe/estadisticas/series/metadata, 7 MB, kept in the cache).
hkma://  The Hong Kong Monetary Authority's open API (api.hkma.gov.hk/public/market-data-and-statistics, documented
    at apidocs.hkma.gov.hk): from the Monthly Statistical Bulletin's daily figures, HIBOR fixings (``hibor_overnight``
    ... ``hibor_12m``) and HONIA (``honia``), Exchange Fund Bills and Notes yields (``efb_91d``, ``efn_2y``...), the
    Monetary Base (``mb_total``, ``mb_aggregate_balance``...), the Base Rate and the Liquidity Adjustment Window
    offer rate (``base_rate``, ``law_offer_rate``), HKD exchange rates and the nominal effective exchange rate index
    (``fx_usd``, ``fx_cny``, ``neer``); ``hibor``, ``efbn`` and ``mb`` read a whole table. Read 1000 rows a request
    (the API's documented page). The Bulletin's daily tables are updated monthly, so the last weeks are missing. Terms
    and Conditions of Use (www.hkma.gov.hk/eng/other-information/terms-and-conditions-of-use/): access to the APIs is
    covered by them; the information may be used for non-commercial purposes only, reproduced accurately, with the
    HKMA identified as its source and its ownership of the intellectual property acknowledged. The HIBOR fixings are
    the Hong Kong Association of Banks' and HONIA the Treasury Markets Association's, as the HKMA's notes say.
"""

from __future__ import annotations

import csv
import io
import json
import re
import urllib.parse
from collections.abc import Mapping
from datetime import date, timedelta
from typing import TYPE_CHECKING, Any

import pandas as pd

from ..errors import SpecificationError
from ..io.registry import Connector, register_reader
from ..metadata import Variable
from .canada import _address, _bounds, _frame
from .rates import _cut, _need, _no_vintage, _number, _one_frequency, _short, _variable

if TYPE_CHECKING:
    from ..data import Dataset

__all__ = ["read_bcb", "read_bcrp", "read_hkma"]

BCB_SGS = "https://api.bcb.gov.br/dados/serie/bcdata.sgs"
BCB_ODATA = "https://www3.bcb.gov.br/sgspub/rest/odata"
BCB_CKAN = "https://dadosabertos.bcb.gov.br/api/3/action/package_search"
BCRP_API = "https://estadisticas.bcrp.gob.pe/estadisticas/series/api"
BCRP_META = "https://estadisticas.bcrp.gob.pe/estadisticas/series/metadata"
HKMA_API = "https://api.hkma.gov.hk/public/market-data-and-statistics"

BCB_TERMS = ("Banco Central do Brasil, SGS: Open Data Commons Open Database License (ODbL), as the Bank's open-data portal "
             "states (dadosabertos.bcb.gov.br; opendefinition.org/licenses/odc-odbl); cite the Banco Central do Brasil")
BCRP_TERMS = ("Banco Central de Reserva del Perú, BCRPData: may be reproduced in whole or in part without express authorisation "
              "provided the source is cited (estadisticas.bcrp.gob.pe/estadisticas/series/ayuda/condiciones-de-uso)")
HKMA_TERMS = ("Hong Kong Monetary Authority, Terms and Conditions of Use (www.hkma.gov.hk/eng/other-information/"
              "terms-and-conditions-of-use/): for non-commercial purposes only, reproduced accurately, with the HKMA identified "
              "as the source; the HKMA owns the intellectual property rights in the information")


def _fetch(url: str) -> bytes:
    """GET a URL through the connectors' ``_get`` (its User-Agent, download limit and errors); tests replace this to
    use recorded responses."""
    from . import connectors as _connectors

    return _connectors._get(url)


def _json(url: str) -> Any:
    try:
        return json.loads(_fetch(url))
    except json.JSONDecodeError:
        raise ConnectionError(f"{urllib.parse.urlsplit(url).netloc} did not answer with JSON ({url})") from None


BCB_PAUSE = 2.0  # seconds before asking the Banco Central do Brasil once more after a 403


def _fetch_again(url: str) -> bytes:
    """``_fetch``, asked once more after a pause where the Banco Central do Brasil's hosts refuse (HTTP 403: about one
    request in ten on 2026-12-21, whatever the User-Agent)."""
    try:
        return _fetch(url)
    except ConnectionError as exc:
        if "HTTP 403" not in str(exc) or not urllib.parse.urlsplit(url).netloc.endswith("bcb.gov.br"):
            raise
    import time

    time.sleep(BCB_PAUSE)
    return _fetch(url)


def _bcb_json(url: str) -> Any:
    try:
        return json.loads(_fetch_again(url))
    except json.JSONDecodeError:
        raise ConnectionError(f"{urllib.parse.urlsplit(url).netloc} did not answer with JSON ({url})") from None


def _query(params: Mapping[str, Any]) -> str:
    """A query string with spaces as %20 (the SGS's OData service takes ``+`` literally)."""
    return urllib.parse.urlencode(params, quote_via=urllib.parse.quote, safe="$(),'/:")


# ---------------------------------------------------------------------------------------------
# Banco Central do Brasil: the SGS

BCB_FREQUENCIES = {"diária": "D", "diaria": "D", "semanal": "W", "mensal": "M", "trimestral": "Q", "semestral": "2Q",
                   "anual": "Y"}
BCB_YEARS = 10  # the most a request for a daily series may span (since 26 March 2025)


def _bcb_code(code: str) -> str:
    text = str(code).strip()
    if not text.isdigit():
        raise SpecificationError(f"{code!r} is not an SGS series: give its number, e.g. bcb://432 (the Selic target)")
    return str(int(text))


def bcb_series(codes: list[str]) -> dict[str, dict[str, Any]]:
    """The SGS's own description of ``codes`` (its OData ``Series``: name, frequency, whether it is active, the date
    of its last value), by code; a code it does not know is left out."""
    if not codes:
        return {}
    wanted = ",".join(codes)
    found = _bcb_json(f"{BCB_ODATA}/Series?{_query({'$filter': f'Codigo in ({wanted})', '$format': 'json'})}")
    return {str(r.get("Codigo")): r for r in (found.get("value") or []) if isinstance(r, dict)}


def bcb_units(codes: list[str]) -> dict[str, str]:
    """Units of ``codes`` from the open-data portal (CKAN), where it lists them (about a fifth of the SGS's series)."""
    if not codes:
        return {}
    wanted = " OR ".join(codes)
    found = _bcb_json(f"{BCB_CKAN}?{_query({'q': f'codigo_sgs:({wanted})', 'rows': len(codes) + 10})}")
    results = ((found or {}).get("result") or {}).get("results") or []
    return {str(r.get("codigo_sgs")): str(r.get("unidade_medida") or "") for r in results if isinstance(r, dict) and r.get("codigo_sgs")}


def _bcb_day(d: date) -> str:
    return f"{d.day:02d}/{d.month:02d}/{d.year}"


def _years_before(d: date, years: int) -> date:
    try:
        return d.replace(year=d.year - years)
    except ValueError:  # 29 February
        return d.replace(year=d.year - years, day=28)


def _bcb_get(code: str, lo: date | None, hi: date | None, depth: int = 0) -> list[dict[str, Any]]:
    """The values of ``code`` from ``lo`` to ``hi`` (either open), in one request; [] if the span holds none. The SGS
    answers some spans with "304 Not Modified" and no body, whoever asks (seen on 2026-12-21 for series 1 and 432 from
    1 January 2000 to 31 December 2004, not a day either way): such a span is asked for again in two halves."""
    params = {"formato": "json"}
    if lo:
        params["dataInicial"] = _bcb_day(lo)
    if hi:
        params["dataFinal"] = _bcb_day(hi)
    url = f"{BCB_SGS}.{code}/dados?{urllib.parse.urlencode(params, safe='/')}"
    try:
        found = _bcb_json(url)
    except ConnectionError as exc:
        text = str(exc)
        if "HTTP 404" in text and "existe" in text:  # "A serie nao existe!"
            raise SpecificationError(f"the Banco Central do Brasil's SGS has no series {code}") from None
        if "HTTP 404" in text:  # "Value(s) not found": nothing in this span
            return []
        if "HTTP 304" in text and depth < 4:
            first, last = lo or date(1900, 1, 1), hi or date.today()
            if last > first:
                middle = first + (last - first) // 2
                return _bcb_get(code, first, middle, depth + 1) + _bcb_get(code, middle + timedelta(days=1), hi, depth + 1)
        raise
    if isinstance(found, dict):  # {"erro": ...} or {"error": ..., "message": ...}
        said = found.get("error") or found.get("erro") or found
        raise ConnectionError(f"the SGS refused series {code}: {said} ({url})")
    return [r for r in found if isinstance(r, dict)]


def _bcb_window_refused(exc: ConnectionError) -> bool:
    return "HTTP 406" in str(exc) or "10 anos" in str(exc)


def _bcb_values(code: str, start: str | None, end: str | None, last: str = "") -> list[dict[str, Any]]:
    """Every value of ``code`` between ``start`` and ``end``: one request, or (a daily series over more than ten years)
    ten years at a time from the end back: from ``end``, or the date of the series' last value (``last``, the SGS's
    ``DataUltimoValor``) where that is past, so that a series stopped long ago is found."""
    lo = date.fromisoformat(start) if start else None
    hi = date.fromisoformat(end) if end else None
    try:
        return _bcb_get(code, lo, hi)
    except ConnectionError as exc:
        if not _bcb_window_refused(exc):
            raise
    rows: list[dict[str, Any]] = []
    top = hi
    if top is None and re.fullmatch(r"\d{4}-\d\d-\d\d", last) and date.fromisoformat(last) < date.today():
        top = date.fromisoformat(last)
    while True:
        first = _years_before(top or date.today(), BCB_YEARS) + timedelta(days=1)
        if lo and first < lo:
            first = lo
        part = _bcb_get(code, first, top)  # the latest span asks for no end: the Selic target runs to the next meeting
        rows = part + rows
        if (lo and first <= lo) or (not lo and not part) or first.year < 1900:
            return rows
        top = first - timedelta(days=1)


def _bcb_frame(rows: list[dict[str, Any]], freq: str | None) -> pd.Series:
    dates = [pd.Timestamp(int(r["data"][6:10]), int(r["data"][3:5]), int(r["data"][:2])) for r in rows
             if re.fullmatch(r"\d\d/\d\d/\d{4}", str(r.get("data", "")))]
    values = [_number(r.get("valor")) for r in rows if re.fullmatch(r"\d\d/\d\d/\d{4}", str(r.get("data", "")))]
    if freq is None:
        from .connectors import _from_dates

        freq = _from_dates(pd.DatetimeIndex(dates)).freqstr if dates else "D"
    if freq == "2Q":  # a half year, as the Bank of Japan's: the quarter it starts
        index = pd.PeriodIndex([pd.Period(d, freq="Q") for d in dates], freq="Q") if dates else pd.PeriodIndex([], freq="Q")
    else:
        index = pd.PeriodIndex(dates, freq=freq) if dates else pd.PeriodIndex([], freq=freq)
    out = pd.Series(values, index=index, dtype=float)
    return out[~out.index.duplicated(keep="last")].sort_index()


def read_bcb(source: str, **kw: Any) -> Dataset:
    """``bcb://432,11?start=2020-01-01``: Banco Central do Brasil series by their SGS codes, of one frequency, named
    ``s_432``... (as ``short_name`` names a code); no key. A daily series is read ten years a request, as the SGS asks."""
    codes, query = _address(source, "bcb")
    _need(codes, "bcb", "432,11")
    _no_vintage("bcb", kw, query)
    start, end = _bounds(query, kw)
    wanted = list(dict.fromkeys(_bcb_code(c) for c in codes))
    described = bcb_series(wanted)
    units = bcb_units(wanted)
    freqs: dict[str, str] = {}
    columns: dict[str, pd.Series] = {}
    variables: dict[str, Variable] = {}
    for code in wanted:
        meta = described.get(code) or {}
        freq = BCB_FREQUENCIES.get(str(meta.get("Periodicidade") or "").strip().lower())
        values = _bcb_frame(_bcb_values(code, start, end, str(meta.get("DataUltimoValor") or "")), freq)
        freqs[code] = values.index.freqstr if freq is None else freq
        name = _short(code)
        columns[name] = _cut(values, start, end)
        title = str(meta.get("Nome") or f"SGS series {code}")
        variables[name] = _variable(name, title, units.get(code, ""), f"Banco Central do Brasil, SGS, series {code} ({title}). "
                                    f"{BCB_TERMS}", code, extra={"bcb": {"periodicidade": meta.get("Periodicidade", ""),
                                                                         "situacao": meta.get("Situacao", ""),
                                                                         "last_value": meta.get("DataUltimoValor", "")}})
    _one_frequency({c: "Q" if f == "2Q" else f for c, f in freqs.items()})
    return _frame(columns, variables, f"Banco Central do Brasil, SGS: {', '.join(wanted)}", BCB_TERMS)


# ---------------------------------------------------------------------------------------------
# Banco Central de Reserva del Perú: BCRPData

BCRP_FREQUENCIES = {"D": "D", "M": "M", "Q": "Q", "A": "Y"}
BCRP_FIRST = {"D": "1990-01-01", "M": "1900-1", "Q": "1900-1", "A": "1500"}  # the earliest daily series starts in 1991
MONTHS = {m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}
MONTHS.update({"ene": 1, "abr": 4, "ago": 8, "set": 9, "dic": 12})  # September is "Set" in its English answers too


def _bcrp_code(code: str) -> str:
    text = str(code).strip().upper()
    if not re.fullmatch(r"[A-Z]{2}\d{5}[A-Z]{2}", text):
        raise SpecificationError(f"{code!r} is not a BCRPData series: give its code, e.g. PN01273PM (two letters, five "
                                 "digits, two letters; the last is the frequency, D, M, Q or A)")
    return text


def _bcrp_period(day: str, kind: str) -> str:
    """A day as BCRPData's API takes a period of the series' frequency (2024-01-31, 2024-1, 2024-1 for Q1, 2024)."""
    d = date.fromisoformat(day)
    if kind == "D":
        return d.isoformat()
    if kind == "M":
        return f"{d.year}-{d.month}"
    if kind == "Q":
        return f"{d.year}-{(d.month - 1) // 3 + 1}"
    return str(d.year)


def _bcrp_answer(url: str, code: str) -> dict[str, Any]:
    text = _fetch(url).decode("utf-8", "replace").lstrip("\ufeff")
    at = text.find("{")
    if at < 0 or not text[:at].strip() == "":
        raise SpecificationError(f"BCRPData has no series {code}: its API answered with a web page, not data (an unknown code, or "
                                 f"its site asked for a browser's check) ({url})")
    try:
        found, _ = json.JSONDecoder().raw_decode(text, at)  # PHP's notices can follow the JSON
    except json.JSONDecodeError:
        raise ConnectionError(f"BCRPData did not answer with JSON for {code} ({url})") from None
    if not isinstance(found, dict) or "periods" not in found:
        raise ConnectionError(f"BCRPData's answer for {code} has no periods ({url})")
    return found


def _bcrp_dates(names: list[str], kind: str, first_year: int) -> list[pd.Period]:
    """BCRPData's English period names (``02.Dec.24``, ``Jan.2024``, ``Q1.23``, ``2018``) as periods; a two-digit year
    is the first at or after the one before it (the API answers from the period asked for, in order)."""
    out: list[pd.Period] = []
    year = first_year
    for name in names:
        parts = str(name).strip().split(".")
        if kind == "A":
            year = int(parts[0])
            out.append(pd.Period(year=year, freq="Y"))
            continue
        tail = parts[-1]
        if len(tail) == 2:
            yy = int(tail)
            year = year - year % 100 + yy if year % 100 <= yy else year - year % 100 + 100 + yy
        else:
            year = int(tail)
        if kind == "D":
            out.append(pd.Period(year=year, month=MONTHS[parts[1][:3].lower()], day=int(parts[0]), freq="D"))
        elif kind == "M":
            out.append(pd.Period(year=year, month=MONTHS[parts[0][:3].lower()], freq="M"))
        else:
            out.append(pd.Period(year=year, quarter=int(parts[0].upper().lstrip("QT")), freq="Q"))
    return out


def _units(name: str, title: str = "") -> str:
    """The units BCRPData puts in parentheses: in the dataset's title when it has them ("Índice de precios (índice
    Dic.2021 = 100)"), else the first in the series' name; a later one names a part ("... - IPC (IPC)")."""
    for text in (title, name):
        found = [u for u in re.findall(r"\(([^()]*)\)", text) if "descontinuada" not in u.lower()]
        if found:
            return found[0].strip()
    return ""


def read_bcrp(source: str, **kw: Any) -> Dataset:
    """``bcrp://PD04637PD,PD04638PD?start=2024-01``: Banco Central de Reserva del Perú series by their BCRPData codes, of
    one frequency, one request each; no key. Days, months or quarters with no value ("n.d.") are left out."""
    codes, query = _address(source, "bcrp")
    _need(codes, "bcrp", "PN01273PM")
    _no_vintage("bcrp", kw, query)
    start, end = _bounds(query, kw)
    wanted = list(dict.fromkeys(_bcrp_code(c) for c in codes))
    _one_frequency({c: BCRP_FREQUENCIES.get(c[-1], c[-1]) for c in wanted})
    columns: dict[str, pd.Series] = {}
    variables: dict[str, Variable] = {}
    today = date.today()
    for code in wanted:
        kind = code[-1]
        if kind not in BCRP_FREQUENCIES:
            raise SpecificationError(f"{code}: BCRPData's frequency {kind!r} is not one pymetrix reads (D, M, Q or A)")
        first = _bcrp_period(start, kind) if start else BCRP_FIRST[kind]
        last = _bcrp_period(end or today.isoformat(), kind)
        found = _bcrp_answer(f"{BCRP_API}/{code}/json/{first}/{last}/ing", code)
        periods = [p for p in found.get("periods") or [] if isinstance(p, dict)]
        # a two-digit year counts from the year asked for; with none asked (BCRP_FIRST), from a century ago: "Q1.12" is
        # 2012, not 1912
        index = pd.PeriodIndex(_bcrp_dates([str(p.get("name", "")) for p in periods], kind,
                                           int(first[:4]) if start else today.year - 99),
                               freq=BCRP_FREQUENCIES[kind])
        values = pd.Series([_number((p.get("values") or [None])[0]) for p in periods], index=index, dtype=float)
        values = values[~values.index.duplicated(keep="last")].dropna().sort_index()  # n.d.: days the API pads with
        config = found.get("config") or {}
        series = (config.get("series") or [{}])[0] or {}
        label = str(series.get("name") or config.get("title") or code)
        name = _short(code)
        columns[name] = _cut(values, start, end)
        variables[name] = _variable(name, label, _units(label, str(config.get("title") or "")), f"Banco Central de Reserva del Perú, BCRPData, {code} "
                                    f"({config.get('title') or label}). {BCRP_TERMS}", code,
                                    extra={"bcrp": {"title": config.get("title", ""), "decimals": series.get("dec", "")}})
    return _frame(columns, variables, f"Banco Central de Reserva del Perú: {', '.join(wanted)}", BCRP_TERMS)


def bcrp_metadata(text: str) -> list[dict[str, str]]:
    """BCRPData's metadata file (Latin-1, ``;``-separated: code, category, group, name, ..., frequency, ..., last
    update, first and last period) as one dict a series, by the file's own headings."""
    rows = list(csv.reader(io.StringIO(text), delimiter=";"))
    if not rows:
        return []
    heads = [h.strip() for h in rows[0]]
    return [dict(zip(heads, (v.strip() for v in r))) for r in rows[1:] if r and re.fullmatch(r"[A-Z]{2}\d{5}[A-Z]{2}", r[0].strip())]


# ---------------------------------------------------------------------------------------------
# The Hong Kong Monetary Authority's open API

MSB = "monthly-statistical-bulletin"
HKMA_TABLES = {  # table: (path, segment, title, owner's note)
    "hibor": (f"{MSB}/er-ir/hk-interbank-ir-daily", "hibor.fixing", "Hong Kong Interbank Interest Rates (HIBOR fixings), daily",
              "The HKD Interest Settlement Rates are the Hong Kong Association of Banks', as the HKMA's notes say."),
    "honia": (f"{MSB}/er-ir/hk-interbank-ir-daily", "honia", "HKD Overnight Index Average (HONIA), daily",
              "HONIA is the Treasury Markets Association's, as the HKMA's notes say."),
    "efbn": (f"{MSB}/efbn/efbn-yield-daily", "", "Yield of Exchange Fund Bills and Notes, daily", ""),
    "mb": (f"{MSB}/monetary-operation/monetary-base-daily", "", "Monetary Base, daily", ""),
    "rates": (f"{MSB}/monetary-operation/disc-win-liquid-adj-win-rates-daily", "",
              "Discount Window and Liquidity Adjustment Window rates, daily", ""),
    "fx": (f"{MSB}/er-ir/er-eeri-daily", "", "Exchange rates and the effective exchange rate index, daily", ""),
}
HKMA_PAGE = 1000  # rows a request (the API's documented most)


def hkma_codes() -> dict[str, tuple[str, str, str, str]]:
    """code -> (table, the API's field, title, units)."""
    pa = "percent per annum"
    out: dict[str, tuple[str, str, str, str]] = {}
    for field, tenor in (("ir_overnight", "overnight"), ("ir_1w", "1-week"), ("ir_1m", "1-month"), ("ir_3m", "3-month"),
                         ("ir_6m", "6-month"), ("ir_9m", "9-month"), ("ir_12m", "12-month")):
        out[f"hibor_{field[3:]}"] = ("hibor", field, f"HIBOR fixing, {tenor}", pa)
    out["honia"] = ("honia", "ir_overnight", "HKD Overnight Index Average (HONIA)", pa)
    for field, what in (("efb_7d", "Exchange Fund Bills, 7-day"), ("efb_30d", "Exchange Fund Bills, 30-day"),
                        ("efb_91d", "Exchange Fund Bills, 91-day"), ("efb_182d", "Exchange Fund Bills, 182-day"),
                        ("efb_273d", "Exchange Fund Bills, 273-day"), ("efb_364d", "Exchange Fund Bills, 364-day"),
                        ("efn_2y", "Exchange Fund Notes, 2-year"), ("efn_3y", "Exchange Fund Notes, 3-year"),
                        ("efn_4y", "Exchange Fund Notes, 4-year"), ("efn_5y", "Exchange Fund Notes, 5-year"),
                        ("efn_7y", "Exchange Fund Notes, 7-year"), ("efn_10y", "Exchange Fund Notes, 10-year"),
                        ("efn_15y", "Exchange Fund Notes, 15-year")):
        out[field] = ("efbn", field, f"Yield of {what}", pa)
    for code, field, what in (("mb_certificates", "cert_of_indebt", "Certificates of Indebtedness"),
                              ("mb_notes_coins", "gov_notes_coins_circulation", "Government notes and coins in circulation"),
                              ("mb_aggregate_balance", "aggr_balance_bf_disc_win", "Aggregate Balance (before Discount Window)"),
                              ("mb_efbn", "outstanding_efbn", "Outstanding Exchange Fund Bills and Notes"),
                              ("mb_efbn_banks", "ow_lb_bf_disc_win", "Exchange Fund Bills and Notes held by licensed banks "
                                                                    "(before Discount Window)"),
                              ("mb_total", "mb_bf_disc_win_total", "Monetary Base, total (before Discount Window)")):
        out[code] = ("mb", field, f"Monetary Base: {what}" if code != "mb_total" else what, "HK$ million")
    out["base_rate"] = ("rates", "disc_win_base_rate", "Discount Window Base Rate", pa)
    out["law_offer_rate"] = ("rates", "liquid_adj_win_offer_rate", "Liquidity Adjustment Window offer rate", pa)
    for field, name in (("usd", "U.S. dollar"), ("cny", "Chinese renminbi"), ("eur", "euro"), ("jpy", "Japanese yen"),
                        ("gbp", "pound sterling"), ("sgd", "Singapore dollar"), ("aud", "Australian dollar")):
        out[f"fx_{field}"] = ("fx", field, f"Exchange rate, HKD per {name}", f"HKD per {field.upper()}")
    out["neer"] = ("fx", "neeri_2020_trade_wgt", "Nominal effective exchange rate index, trade-weighted (January 2020 = 100)",
                   "index")
    return out


HKMA_GROUPS = {"hibor": "hibor", "efbn": "efbn", "mb": "mb"}


def _hkma_rows(table: str, fields: list[str], start: str | None, end: str | None) -> list[dict[str, Any]]:
    path, segment, _title, _note = HKMA_TABLES[table]
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        params: dict[str, Any] = {}
        if segment:
            params["segment"] = segment
        params.update({"pagesize": HKMA_PAGE, "offset": offset, "fields": ",".join(["end_of_day", *fields]),
                       "sortby": "end_of_day", "sortorder": "asc"})
        if start or end:
            params.update({"choose": "end_of_day", "from": start or "1900-01-01", "to": end or "2999-12-31"})
        url = f"{HKMA_API}/{path}?{urllib.parse.urlencode(params, safe=',')}"
        found = _json(url)
        header = (found or {}).get("header") or {}
        if not header.get("success"):
            raise ConnectionError(f"the HKMA's API refused {table}: {header.get('err_msg', '')} ({header.get('err_code', '')}) ({url})")
        page = ((found.get("result") or {}).get("records") or []) if header.get("err_code") != "1001" else []  # 1001: none found
        rows += [r for r in page if isinstance(r, dict)]
        if len(page) < HKMA_PAGE:
            return rows
        offset += HKMA_PAGE


def read_hkma(source: str, **kw: Any) -> Dataset:
    """``hkma://hibor_overnight,hibor_3m,efb_91d?start=2020-01-01``: the HKMA's daily figures by pymetrix's codes
    (``hibor``, ``efbn`` and ``mb`` read a whole table), 1000 rows a request; no key."""
    codes, query = _address(source, "hkma")
    _need(codes, "hkma", "hibor_overnight,hibor_3m")
    _no_vintage("hkma", kw, query)
    start, end = _bounds(query, kw)
    known = hkma_codes()
    wanted: list[str] = []
    for c in (c.lower() for c in codes):
        if c in HKMA_GROUPS:
            wanted += [k for k, v in known.items() if v[0] == HKMA_GROUPS[c]]
        elif c in known:
            wanted.append(c)
        else:
            raise SpecificationError(f"hkma:// has no series {c!r}; it reads {', '.join(known)} (and hibor, efbn, mb: a whole table)")
    wanted = list(dict.fromkeys(wanted))
    by_table: dict[str, list[str]] = {}
    for code in wanted:
        by_table.setdefault(known[code][0], []).append(code)
    columns: dict[str, pd.Series] = {}
    variables: dict[str, Variable] = {}
    for table, table_codes in by_table.items():
        fields = [known[c][1] for c in table_codes]
        rows = _hkma_rows(table, fields, start, end)
        days = [str(r.get("end_of_day", "")) for r in rows]
        keep = [i for i, d in enumerate(days) if re.fullmatch(r"\d{4}-\d\d-\d\d", d)]
        index = pd.PeriodIndex([days[i] for i in keep], freq="D") if keep else pd.PeriodIndex([], freq="D")
        path, _segment, title, note = HKMA_TABLES[table]
        for code in table_codes:
            field = known[code][1]
            values = pd.Series([_number(rows[i].get(field)) for i in keep], index=index, dtype=float)
            values = values[~values.index.duplicated(keep="last")].sort_index()
            columns[code] = _cut(values, start, end)
            variables[code] = _variable(code, known[code][2], known[code][3], f"Hong Kong Monetary Authority, Monthly Statistical "
                                        f"Bulletin: {title} ({field}). " + (f"{note} " if note else "") + HKMA_TERMS, code,
                                        extra={"hkma": {"api": path, "field": field}})
    data = _frame(columns, variables, f"Hong Kong Monetary Authority: {', '.join(wanted)}", HKMA_TERMS)
    frame = data.frame.dropna(how="all")  # the days of a table with no value in any series read
    if len(frame) != len(data.frame):
        data = _frame({c: frame[c] for c in frame.columns}, dict(data.variables), data.meta.title, HKMA_TERMS)
    return data


# ---------------------------------------------------------------------------------------------
# Ready-made entries of the Get data group (the codes checked against each service on 2026-12-21)

# (code, title, units, frequency)
BCB_ENTRIES = (
    ("432", "Selic target set by the Copom (Meta Selic)", "percent per year", "Daily"),
    ("11", "Selic rate, daily", "percent per day", "Daily"),
    ("1178", "Selic rate, annualised (252-day basis)", "percent per year", "Daily"),
    ("4189", "Selic rate accumulated in the month, annualised (252-day basis)", "percent per year", "Monthly"),
    ("4390", "Selic rate accumulated in the month", "percent per month", "Monthly"),
    ("433", "Broad consumer price index (IPCA), monthly change", "percent", "Monthly"),
    ("1", "Exchange rate, free market, US dollar (selling), daily", "reais per US dollar", "Daily"),
    ("10813", "Exchange rate, free market, US dollar (buying)", "reais per US dollar", "Daily"),
    ("13621", "International reserves, cash basis, total, daily", "US$ million", "Daily"),
    ("24363", "Central Bank Economic Activity Index (IBC-Br)", "index", "Monthly"),
    ("24364", "Central Bank Economic Activity Index (IBC-Br), seasonally adjusted", "index", "Monthly"),
    ("20542", "Outstanding credit with non-earmarked funds, total", "R$ million", "Monthly"),
    ("22707", "Trade balance (balance of payments), monthly", "US$ million", "Monthly"),
)
BCRP_ENTRIES = (
    ("PD12301MD", "Monetary policy reference rate", "percent", "Daily"),
    ("PD04722MM", "Monetary policy reference rate", "percent", "Monthly"),
    ("PD04692MD", "Interbank interest rate, soles", "percent", "Daily"),
    ("PN07807NM", "Average lending rate of banks in soles (TAMN)", "percent per year", "Monthly"),
    ("PD04637PD", "Interbank exchange rate, buying", "soles per US dollar", "Daily"),
    ("PD04638PD", "Interbank exchange rate, selling", "soles per US dollar", "Daily"),
    ("PN01207PM", "Interbank exchange rate, period average", "soles per US dollar", "Monthly"),
    ("PN38705PM", "Consumer price index, Lima Metropolitana (December 2021 = 100)", "index", "Monthly"),
    ("PN01271PM", "Consumer price index, Lima Metropolitana, monthly change", "percent", "Monthly"),
    ("PN01273PM", "Consumer price index, Lima Metropolitana, 12-month change", "percent", "Monthly"),
    ("PN01728AM", "Gross domestic product, year-on-year change", "percent", "Monthly"),
    ("PN01773AM", "Gross domestic product, seasonally adjusted (2007 = 100)", "index", "Monthly"),
    ("PN00027MM", "Net international reserves", "US$ million", "Monthly"),
    ("PD04701XD", "Copper price, London", "US cents per pound", "Daily"),
    ("PN01652XM", "Copper price, LME, period average", "US cents per pound", "Monthly"),
)


register_reader("bcb", read_bcb, Connector("Banco Central do Brasil (SGS)", "SGS codes of one frequency, e.g. 432,11",
                                           "start", "end"))
register_reader("bcrp", read_bcrp, Connector("Banco Central de Reserva del Perú (BCRPData)",
                                             "BCRPData codes of one frequency, e.g. PD04637PD,PD04638PD", "start", "end"))
register_reader("hkma", read_hkma, Connector("Hong Kong Monetary Authority (open API)",
                                             "pymetrix's codes, e.g. hibor_overnight,hibor_3m,efb_91d", "start", "end"))

from ..catalogues import _BY_CODE  # noqa: E402  (their series are named as short_name names them: Get data writes no names)

_BY_CODE.update({"bcb", "bcrp", "hkma"})
