"""Rates and markets: official, free sources of interest rates, yield curves and money-market data, read by
``Dataset.read`` and listed together in Data → Get data… (the ``rates`` catalogue).

    Dataset.read("treasury://par_2y,par_10y?start=2020-01-01")     # US Treasury par yield curve (home.treasury.gov)
    Dataset.read("treasury://avg_rate_notes,avg_rate_bills")        # Fiscal Data: average interest rates, monthly
    Dataset.read("nyfed://sofr,effr,sofr_volume?start=2024-01-01")  # New York Fed reference rates (Markets API)
    Dataset.read("gsw://SVENY02,SVENY10,TIPSY10?start=2010-01-01")  # Federal Reserve Board GSW curves (nominal, TIPS)
    Dataset.read("ofr://FSI,REPO-DVP_AR_OO-P?start=2024-01-01")     # Office of Financial Research: FSI and the STFM
    Dataset.read("mof://jgb_2y,jgb_10y?start=2000-01-01")           # Japan Ministry of Finance JGB benchmark yields
    Dataset.read("boj://FM01'STRDCLUCON?start=2020-01")             # Bank of Japan Time-Series Data Search (its API)

None needs a key. Every read takes codes of one frequency (``start`` and ``end`` are periods or dates, as for
statcan://), names each series as ``pymetrix.catalogues.short_name`` makes it from its code (``REPO-DVP_AR_OO-P`` →
``repo_dvp_ar_oo_p``), and labels it with the source's title, its units and a source line. A series' vintage is the
release time where the source states one (the OFR's ``last_update``, the Bank of Japan's ``LAST_UPDATE``, the time
of the last New York Fed operation's results); the other sources publish no release time with their data, so none is
made up. ``vintage=`` other than "latest" is refused: none of these services keeps earlier releases.

Sources, their terms and what each scheme reads (each checked on 2026-12-21; the terms are in each series' source line
and the dataset's licence):

treasury://  U.S. Department of the Treasury. (1) The daily interest-rate statistics of home.treasury.gov (par yield
    curve ``par_<tenor>``, real yield curve ``real_<tenor>``, bill rates ``bill_<weeks>w_discount`` and
    ``bill_<weeks>w_coupon``, long-term averages ``lt_composite``, ``lt_20y_cmt``, ``real_lt_average``; ``par``, ``real`` and
    ``bill`` read a whole curve); works of the U.S. Government, not subject to copyright (17 U.S.C. 105; Treasury's
    site policies, home.treasury.gov/subfooter/site-policies-and-notices). (2) Fiscal Data's API
    (api.fiscaldata.treasury.gov): Debt to the Penny (``debt_total``, ``debt_public``, ``debt_intragov``), average
    interest rates on Treasury securities (``avg_rate_bills``, ``avg_rate_notes``...), and auction results (the high
    rate of each auction: ``auction_13w_bill``, ``auction_10y_note``, ``auction_10y_tips``, ``auction_2y_frn``...).
    Terms: fiscaldata.treasury.gov/api-documentation ("offered free, without restriction, and available to copy,
    adapt, redistribute, or otherwise use for non-commercial or commercial purposes").
nyfed://  The Federal Reserve Bank of New York's Markets Data API (markets.newyorkfed.org): reference rates ``sofr``,
    ``effr``, ``obfr``, ``tgcr``, ``bgcr`` with their percentiles and volumes (``sofr_p25``, ``effr_volume``...),
    EFFR's target range (``effr_target_low``, ``effr_target_high``), SOFR averages and index (``sofr_30d``...
    ``sofr_index``), the amounts accepted at repo and reverse repo operations (``repo``, ``rrp``, daily), and the
    SOMA holdings by security type (``soma_total``, ``soma_bills``..., weekly). Terms of use:
    www.newyorkfed.org/privacy/termsofuse (use, copying and distribution allowed, by automated means too, with the
    notice the terms give for reference-rate data, which each series' source line carries).
gsw://  The Federal Reserve Board's Gürkaynak–Sack–Wright yield curves (federalreserve.gov feds200628, nominal:
    ``SVENY10``, ``SVENPY10``, ``SVENF10``, ``SVEN1F04``, ``BETA0``...; feds200805, TIPS: ``TIPSY10``, ``TIPSPY10``,
    ``BKEVEN10``...), by the Board's own mnemonics. A staff research product, not an official statistical release.
    Public domain unless otherwise indicated; the Board asks to be cited (www.federalreserve.gov/disclaimer.htm).
ofr://  The Office of Financial Research: the Financial Stress Index (``FSI`` and its parts ``FSI_CREDIT``,
    ``FSI_US``...; financialresearch.gov) and the Short-term Funding Monitor's API (data.financialresearch.gov, by
    the OFR's mnemonics: ``REPO-DVP_AR_OO-P``, ``MMF-MMF_TOT-M``, ``FNYR-SOFR-A``...). Works of the U.S. Government
    (no copyright; the OFR requests credit: www.financialresearch.gov/legal-notices); some STFM series carry their
    own terms (the New York Fed's reference rates), stated in their ``rights``, which the source line keeps.
mof://  Japan's Ministry of Finance: JGB benchmark yields, daily since 1974 (``jgb_1y``... ``jgb_40y``; ``jgb`` the
    whole curve), from its historical and current-month CSV files. Public Data License 1.0 (compatible with CC BY
    4.0): www.mof.go.jp/english/about_mof/notice/index.html; cite the Ministry of Finance.
boj://  The Bank of Japan's Time-Series Data Search API (www.stat-search.boj.or.jp/api/v1, since February 2026), by the
    Bank's ``DB'CODE`` notation (``FM01'STRDCLUCON``, ``FM08'FXERD01``, ``IR01'MADR1Z@D``). Terms: the Bank's "Notice
    Regarding the Use of the API Service" (www.stat-search.boj.or.jp/info/api_notice_en.pdf): anyone may use it, not
    excessively; a service built on it carries the Bank's credit line, which each series' source line gives.

The Get data group (``rates``) adds ready-made entries for the ECB (sdmx://ECB/...) and the Bank of Canada (boc://),
read by their own connectors.
"""

from __future__ import annotations

import csv
import io
import json
import re
import urllib.parse
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..errors import SpecificationError
from ..io.registry import Connector, register_reader
from ..metadata import Variable, Vintage
from .canada import _address, _bounds, _frame

if TYPE_CHECKING:
    from ..data import Dataset

__all__ = ["read_boj", "read_gsw", "read_mof", "read_nyfed", "read_ofr", "read_treasury"]

TREASURY_RATES = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/all/all"
FISCAL_DATA = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service"
NYFED = "https://markets.newyorkfed.org/api"
GSW = "https://www.federalreserve.gov/data/yield-curve-tables"
OFR_API = "https://data.financialresearch.gov/v1"
OFR_FSI = "https://www.financialresearch.gov/financial-stress-index/data/fsi.csv"
MOF = "https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate"
BOJ = "https://www.stat-search.boj.or.jp/api/v1"

TREASURY_TERMS = ("U.S. Department of the Treasury data: works of the U.S. Government, not subject to copyright "
                  "(home.treasury.gov/subfooter/site-policies-and-notices)")
FISCAL_TERMS = ("U.S. Treasury Fiscal Data: free, without restriction, to copy, adapt, redistribute or otherwise use "
                "(fiscaldata.treasury.gov/api-documentation)")
NYFED_TERMS = ("Federal Reserve Bank of New York, Terms of Use (www.newyorkfed.org/privacy/termsofuse). The reference rate "
               "data are subject to the Terms of Use posted at newyorkfed.org; the New York Fed is not responsible for "
               "their publication by pymetrix, does not sanction or endorse any particular republication, and has no "
               "liability for your use")
GSW_TERMS = ("Board of Governors of the Federal Reserve System: public domain unless otherwise indicated; cite the Board "
             "(www.federalreserve.gov/disclaimer.htm). A staff research product, not an official statistical release")
OFR_TERMS = ("Office of Financial Research: works of the U.S. Government, no copyright; credit requested "
             "(www.financialresearch.gov/legal-notices)")
MOF_TERMS = ("Ministry of Finance, Japan: Public Data License 1.0, compatible with CC BY 4.0 "
             "(www.mof.go.jp/english/about_mof/notice/index.html)")
BOJ_CREDIT = ('This service uses the API provided by the "Bank of Japan Time-Series Data Search." The Bank of Japan does '
              "not guarantee the content of the service.")
BOJ_TERMS = ("Bank of Japan, Notice Regarding the Use of the API Service (www.stat-search.boj.or.jp/info/api_notice_en.pdf). "
             + BOJ_CREDIT)


def _fetch(url: str) -> bytes:
    """GET a URL through the connectors' ``_get`` (its User-Agent, download limit and errors); tests replace this to
    use recorded responses."""
    from . import connectors as _connectors

    return _connectors._get(url)


def _text(url: str) -> str:
    return _fetch(url).decode("utf-8-sig", "replace")


def _json(url: str) -> Any:
    try:
        return json.loads(_fetch(url))
    except json.JSONDecodeError:
        raise ConnectionError(f"{urllib.parse.urlsplit(url).netloc} did not answer with JSON ({url})") from None


def _no_vintage(scheme: str, kw: Mapping[str, Any], query: Mapping[str, Any] | None = None) -> None:
    """Refuse an earlier release, asked for as an argument or in the address (``?vintage=``)."""
    for vintage in (kw.get("vintage"), (query or {}).get("vintage")):
        if vintage not in (None, "", "latest"):
            raise SpecificationError(f"{scheme}:// keeps no earlier releases: read the latest data (vintage={vintage!r} was asked)")


def _short(code: str) -> str:
    from ..catalogues import short_name

    return short_name(code)


def _cut(series: pd.Series, start: str | None, end: str | None) -> pd.Series:
    """The periods of ``series`` that overlap ``start`` to ``end`` (days, as ``canada._bounds`` gives them)."""
    if series.empty:
        return series
    keep = np.ones(len(series), dtype=bool)
    if start:
        keep &= np.asarray(series.index.end_time >= pd.Timestamp(start))
    if end:
        keep &= np.asarray(series.index.start_time <= pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(1))
    return series[keep]


def _daily(dates: Iterable[str], values: Iterable[float], freq: str = "D") -> pd.Series:
    dates = list(dates)
    index = pd.PeriodIndex(pd.to_datetime(dates), freq=freq) if dates else pd.PeriodIndex([], freq=freq)
    out = pd.Series(list(values), index=index, dtype=float)
    return out[~out.index.duplicated(keep="last")].sort_index()


def _number(text: Any) -> float:
    if text is None:
        return float("nan")
    s = str(text).strip().replace(",", "")
    if s in ("", "-", "NA", "N/A", "null", "None", "ND", "."):
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _vintage(released: date | None) -> Vintage | None:
    return Vintage(released, retrieved=datetime.now()) if released else None


def _variable(name: str, label: str, units: str, source: str, key: str, *, description: str = "", scale: int = 0,
              released: date | None = None, extra: Mapping[str, Any] | None = None) -> Variable:
    return Variable(name, label=label, description=description, units=units, scale=scale, source=source, source_key=key,
                    vintage=_vintage(released), retrieved=datetime.now().isoformat(timespec="seconds"), extra=dict(extra or {}))


def _one_frequency(freqs: Mapping[str, str]) -> None:
    found = sorted(set(freqs.values()))
    if len(found) > 1:
        by = ", ".join(f"{c}: {f}" for c, f in freqs.items())
        raise SpecificationError(f"the series have different frequencies ({by}); read them separately")


def _need(codes: list[str], scheme: str, example: str) -> None:
    if not codes:
        raise SpecificationError(f"give {scheme} codes, e.g. {scheme}://{example}")


# ---------------------------------------------------------------------------------------------
# U.S. Treasury: interest-rate statistics and Fiscal Data

# prefix -> (Treasury's table, its title)
TREASURY_CURVES = {
    "par": ("daily_treasury_yield_curve", "Daily Treasury par yield curve rate"),
    "real": ("daily_treasury_real_yield_curve", "Daily Treasury par real yield curve rate"),
    "bill": ("daily_treasury_bill_rates", "Daily Treasury bill rate"),
    "lt": ("daily_treasury_long_term_rate", "Daily Treasury long-term rate"),
    "real_lt": ("daily_treasury_real_long_term", "Daily Treasury real long-term rate average"),
}
PAR_TENORS = ("1m", "6w", "2m", "3m", "4m", "6m", "1y", "2y", "3y", "5y", "7y", "10y", "20y", "30y")
REAL_TENORS = ("5y", "7y", "10y", "20y", "30y")
BILL_WEEKS = (4, 6, 8, 13, 17, 26, 52)
_TENOR_WORDS = {"m": "month", "w": "week", "y": "year"}


def _tenor(text: str) -> str:
    """A Treasury column's tenor (``1 Mo`` → 1m, ``1.5 Month`` → 6w, ``10 YR`` → 10y, ``13 WEEKS`` → 13w), or ""."""
    found = re.match(r"\s*([\d.]+)\s*(mo|month|yr|year|week|wk)", text, re.IGNORECASE)
    if not found:
        return ""
    number, unit = float(found.group(1)), found.group(2).lower()
    if unit.startswith("mo") and number != int(number):
        return f"{round(number * 52 / 12)}w"  # the 1.5-month bill, which Treasury also calls the 6-week
    letter = "m" if unit.startswith("mo") else "y" if unit.startswith(("yr", "year")) else "w"
    return f"{int(number)}{letter}"


def _treasury_column(prefix: str, header: str) -> str:
    """The code of a column of a Treasury table (``par``, ``10 Yr`` → par_10y; ``bill``, ``13 WEEKS COUPON EQUIVALENT`` →
    bill_13w_coupon; ``lt``, ``LT COMPOSITE (>10 Yrs)`` → lt_composite)."""
    h = header.strip()
    if prefix == "bill":
        kind = "discount" if "DISCOUNT" in h.upper() else "coupon"
        return f"bill_{_tenor(h)}_{kind}"
    if prefix == "lt":
        return "lt_composite" if "COMPOSITE" in h.upper() else "lt_20y_cmt" if "20" in h else _short(f"lt_{h}")
    if prefix == "real_lt":
        return "real_lt_average"
    tenor = _tenor(h)
    return f"{prefix}_{tenor}" if tenor else _short(f"{prefix}_{h}")


def _treasury_label(code: str, header: str) -> str:
    prefix = next(p for p in sorted(TREASURY_CURVES, key=len, reverse=True) if code.startswith(p + "_") or code == p)
    title = TREASURY_CURVES[prefix][1]
    return f"{title}, {header.strip()}"


def treasury_codes() -> dict[str, tuple[str, str, str]]:
    """Every treasury:// code pymetrix lists: code → (title, units, frequency)."""
    out: dict[str, tuple[str, str, str]] = {}
    for t in PAR_TENORS:
        n, u = int(t[:-1]), _TENOR_WORDS[t[-1]]
        out[f"par_{t}"] = (f"Treasury par yield curve rate, {n}-{u}", "percent", "Daily")
    for t in REAL_TENORS:
        out[f"real_{t}"] = (f"Treasury par real yield curve rate, {t[:-1]}-year", "percent", "Daily")
    for w in BILL_WEEKS:
        out[f"bill_{w}w_discount"] = (f"Treasury bill rate, {w}-week, bank discount", "percent", "Daily")
        out[f"bill_{w}w_coupon"] = (f"Treasury bill rate, {w}-week, coupon equivalent", "percent", "Daily")
    out["lt_composite"] = ("Treasury long-term composite rate (over 10 years)", "percent", "Daily")
    out["lt_20y_cmt"] = ("Treasury 20-year constant maturity rate (long-term rates table)", "percent", "Daily")
    out["real_lt_average"] = ("Treasury real long-term rate average (over 10 years)", "percent", "Daily")
    for code, (_field, title) in FISCAL_DEBT.items():
        out[code] = (f"{title} (Debt to the Penny)", "dollars", "Daily")
    for code, (descs, title) in FISCAL_AVERAGE.items():
        out[code] = (f"Average interest rate on {title}", "percent", "Monthly")
    for code, spec in FISCAL_AUCTIONS.items():
        out[code] = (spec[5], "percent", "Auction dates")
    return out


FISCAL_DEBT = {"debt_total": ("tot_pub_debt_out_amt", "Total public debt outstanding"),
               "debt_public": ("debt_held_public_amt", "Debt held by the public"),
               "debt_intragov": ("intragov_hold_amt", "Intragovernmental holdings")}
FISCAL_AVERAGE = {
    "avg_rate_bills": (("Treasury Bills",), "Treasury bills"),
    "avg_rate_notes": (("Treasury Notes",), "Treasury notes"),
    "avg_rate_bonds": (("Treasury Bonds",), "Treasury bonds"),
    "avg_rate_tips": (("Treasury Inflation-Protected Securities (TIPS)",), "Treasury inflation-protected securities (TIPS)"),
    "avg_rate_frn": (("Treasury Floating Rate Notes (FRN)",), "Treasury floating rate notes"),
    "avg_rate_marketable": (("Total Marketable", "TotalMarketable"), "total marketable debt"),
    "avg_rate_nonmarketable": (("Total Non-marketable",), "total non-marketable debt"),
    "avg_rate_total": (("Total Interest-bearing Debt",), "total interest-bearing debt"),
}


def _auctions() -> dict[str, tuple[str, str, str, str, str, str]]:
    """code → (security type, original term, inflation-indexed, floating, the field read, title)."""
    out = {}
    for w in BILL_WEEKS:
        out[f"auction_{w}w_bill"] = ("Bill", f"{w}-Week", "No", "No", "high_investment_rate",
                                     f"Treasury auction, {w}-week bill: high rate (investment rate)")
    for y in (2, 3, 5, 7, 10):
        out[f"auction_{y}y_note"] = ("Note", f"{y}-Year", "No", "No", "high_yield", f"Treasury auction, {y}-year note: high yield")
    for y in (20, 30):
        out[f"auction_{y}y_bond"] = ("Bond", f"{y}-Year", "No", "No", "high_yield", f"Treasury auction, {y}-year bond: high yield")
    for y, kind in ((5, "Note"), (10, "Note"), (30, "Bond")):
        out[f"auction_{y}y_tips"] = (kind, f"{y}-Year", "Yes", "No", "high_yield", f"Treasury auction, {y}-year TIPS: high yield")
    out["auction_2y_frn"] = ("Note", "2-Year", "No", "Yes", "high_discnt_margin",
                             "Treasury auction, 2-year floating rate note: high discount margin")
    return out


FISCAL_AUCTIONS = _auctions()
SIX_WEEK_CMB_FROM = "2022-10-01"  # the regular six-week bill, first as a 42-day cash management bill


def _treasury_table(prefix: str) -> tuple[pd.DataFrame, list[str]]:
    """A Treasury interest-rate table, every year (``all``): the frame by date and the columns' headers."""
    table = TREASURY_CURVES[prefix][0]
    text = _text(f"{TREASURY_RATES}?type={table}&field_tdr_date_value=all&page&_format=csv")
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or not rows[0] or rows[0][0].strip().lower() != "date":
        raise ConnectionError(f"Treasury's {table} table did not come as expected (its first line: {rows[0][:3] if rows else 'none'})")
    headers = [h.strip() for h in rows[0][1:]]
    dates, values = [], []
    for row in rows[1:]:
        if not row or not row[0].strip():
            continue
        dates.append(datetime.strptime(row[0].strip(), "%m/%d/%Y").date().isoformat())
        values.append([_number(v) for v in row[1:len(headers) + 1]] + [float("nan")] * (len(headers) + 1 - len(row)))
    frame = pd.DataFrame(values, index=pd.PeriodIndex(pd.to_datetime(dates), freq="D") if dates else pd.PeriodIndex([], freq="D"),
                         columns=headers)
    return frame[~frame.index.duplicated(keep="last")].sort_index(), headers


def _fiscal_rows(endpoint: str, fields: str, filters: list[str], sort: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    page = 1
    while True:
        params = {"fields": fields, "sort": sort, "page[size]": "10000", "page[number]": str(page)}
        if filters:
            params["filter"] = ",".join(filters)
        found = _json(f"{FISCAL_DATA}/{endpoint}?{urllib.parse.urlencode(params, safe=':,()')}")
        if "data" not in found:
            raise ConnectionError(f"Fiscal Data did not answer for {endpoint}: {found.get('message') or found.get('error') or found}")
        rows.extend(found["data"])
        pages = int((found.get("meta") or {}).get("total-pages") or 1)
        if page >= pages or not found["data"]:
            return rows
        page += 1


def read_treasury(source: str, **kw: Any) -> Dataset:
    """``treasury://par_2y,par_10y?start=2020-01-01``: the U.S. Treasury's daily interest-rate statistics (par and
    real yield curves, bill rates, long-term rates) and, from its Fiscal Data API, Debt to the Penny, average interest
    rates and auction results; no key. ``par``, ``real`` and ``bill`` read a whole table."""
    codes, query = _address(source, "treasury")
    _need(codes, "treasury", "par_2y,par_10y")
    _no_vintage("treasury", kw, query)
    start, end = _bounds(query, kw)
    known = treasury_codes()
    wanted = [c.lower() for c in codes]
    freqs = {}
    for c in wanted:
        if c in TREASURY_CURVES:
            freqs[c] = "Daily"
        elif c in known:
            freqs[c] = known[c][2]
        elif any(c.startswith(p + "_") for p in TREASURY_CURVES):
            freqs[c] = "Daily"  # a column checked against the table once read
        else:
            raise SpecificationError(f"treasury:// has no series {c!r}; e.g. {', '.join(list(known)[:4])}, debt_total, "
                                     "avg_rate_notes, auction_10y_note (pymetrix.catalogues.catalogue('rates') lists them)")
    _one_frequency({c: "Daily" if f == "Auction dates" else f for c, f in freqs.items()})
    columns: dict[str, pd.Series] = {}
    variables: dict[str, Variable] = {}
    tables: dict[str, tuple[pd.DataFrame, list[str]]] = {}
    for code in wanted:
        prefix = code if code in TREASURY_CURVES else next((p for p in sorted(TREASURY_CURVES, key=len, reverse=True)
                                                            if code.startswith(p + "_")), "")
        if prefix and code not in FISCAL_DEBT and not code.startswith(("avg_rate_", "auction_")):
            if prefix not in tables:
                tables[prefix] = _treasury_table(prefix)
            frame, headers = tables[prefix]
            by_code = {_treasury_column(prefix, h): h for h in headers}
            chosen = list(by_code) if code == prefix else [code]
            for c in chosen:
                if c not in by_code:
                    raise SpecificationError(f"Treasury's {TREASURY_CURVES[prefix][0]} table has no {c!r}; it has "
                                             f"{', '.join(by_code)}")
                name = _short(c)
                columns[name] = _cut(frame[by_code[c]].astype(float), start, end)
                units = "factor" if "extrapolation" in c.lower() else "percent"  # the long-term table's extrapolation factor
                variables[name] = _variable(name, known[c][0] if c in known else _treasury_label(c, by_code[c]), units,
                                            f"U.S. Department of the Treasury, daily interest rate statistics "
                                            f"({TREASURY_CURVES[prefix][0]})", c)
        elif code in FISCAL_DEBT:
            field, title = FISCAL_DEBT[code]
            rows = _fiscal_rows("v2/accounting/od/debt_to_penny", f"record_date,{field}",
                                [f"record_date:gte:{start}"] if start else [], "record_date")
            name = _short(code)
            columns[name] = _cut(_daily([r["record_date"] for r in rows], [_number(r.get(field)) for r in rows]), start, end)
            variables[name] = _variable(name, f"{title} (Debt to the Penny)", "dollars",
                                        "U.S. Treasury, Bureau of the Fiscal Service, Fiscal Data: Debt to the Penny", code)
        elif code in FISCAL_AVERAGE:
            descs, title = FISCAL_AVERAGE[code]
            if "avg" not in tables:  # every security in one request: the API's filters cannot hold "(TIPS)"
                rows = _fiscal_rows("v2/accounting/od/avg_interest_rates", "record_date,security_desc,avg_interest_rate_amt",
                                    [f"record_date:gte:{start}"] if start else [], "record_date")
                tables["avg"] = (pd.DataFrame(rows), [])
            every = tables["avg"][0]
            rows = every[every["security_desc"].isin(descs)].to_dict("records") if len(every) else []
            series = _daily([r["record_date"] for r in rows], [_number(r.get("avg_interest_rate_amt")) for r in rows], "M")
            name = _short(code)
            columns[name] = _cut(series, start, end)
            variables[name] = _variable(name, f"Average interest rate on {title}", "percent",
                                        "U.S. Treasury, Bureau of the Fiscal Service, Fiscal Data: Average Interest Rates "
                                        "on U.S. Treasury Securities", code)
        elif code in FISCAL_AUCTIONS:
            kind, term, indexed, floating, field, title = FISCAL_AUCTIONS[code]
            by_term = "security_term" if kind == "Bill" else "original_security_term"  # bills are reopened as shorter ones
            since = [f"auction_date:gte:{start}"] if start else []
            filters = [f"security_type:eq:{kind}", f"{by_term}:eq:{term}", f"inflation_index_security:eq:{indexed}",
                       f"floating_rate:eq:{floating}"] + (["cash_management_bill_cmb:eq:No"] if kind == "Bill" else []) + since
            rows = _fiscal_rows("v1/accounting/od/auctions_query", f"auction_date,{field}", filters, "auction_date")
            if code == "auction_6w_bill":  # from October 2022 to 18 February 2025 the six-week bill was a 42-day cash
                # management bill; the irregular 42-day bills before then are not the series
                floor = max(str(start or SIX_WEEK_CMB_FROM)[:10], SIX_WEEK_CMB_FROM)
                rows += _fiscal_rows("v1/accounting/od/auctions_query", f"auction_date,{field}",
                                     ["security_type:eq:Bill", "security_term:eq:42-Day", "cash_management_bill_cmb:eq:Yes",
                                      f"auction_date:gte:{floor}"], "auction_date")
                rows.sort(key=lambda r: r["auction_date"])
            rows = [r for r in rows if not np.isnan(_number(r.get(field)))]  # announced, not yet held
            name = _short(code)
            columns[name] = _cut(_daily([r["auction_date"] for r in rows], [_number(r.get(field)) for r in rows]), start, end)
            variables[name] = _variable(name, title, "percent", "U.S. Treasury, Bureau of the Fiscal Service, Fiscal Data: "
                                        "Treasury Securities Auctions Data", code,
                                        description="One value on the date of each auction (reopenings included), the "
                                                    "series' original term; no value between auctions."
                                                    + (" From October 2022 to 18 February 2025, the 42-day cash management "
                                                       "bills that stood for it."
                                                       if code == "auction_6w_bill" else ""))
        else:  # a curve's column of a table that is not listed (an older tenor): checked above
            raise SpecificationError(f"treasury:// has no series {code!r}")
    fiscal = any(c in FISCAL_DEBT or c in FISCAL_AVERAGE or c in FISCAL_AUCTIONS for c in wanted)
    rates = any(c not in FISCAL_DEBT and c not in FISCAL_AVERAGE and c not in FISCAL_AUCTIONS for c in wanted)
    licence = "; ".join(t for t, used in ((TREASURY_TERMS, rates), (FISCAL_TERMS, fiscal)) if used)
    return _frame(columns, variables, f"U.S. Treasury: {', '.join(wanted)}", licence)


# ---------------------------------------------------------------------------------------------
# The New York Fed's Markets Data API

NYFED_RATES = {"sofr": ("secured", "Secured Overnight Financing Rate (SOFR)"),
               "bgcr": ("secured", "Broad General Collateral Rate (BGCR)"),
               "tgcr": ("secured", "Tri-Party General Collateral Rate (TGCR)"),
               "effr": ("unsecured", "Effective Federal Funds Rate (EFFR)"),
               "obfr": ("unsecured", "Overnight Bank Funding Rate (OBFR)")}
NYFED_FIELDS = {"": ("percentRate", "", "percent"), "_p1": ("percentPercentile1", ": 1st percentile", "percent"),
                "_p25": ("percentPercentile25", ": 25th percentile", "percent"),
                "_p75": ("percentPercentile75", ": 75th percentile", "percent"),
                "_p99": ("percentPercentile99", ": 99th percentile", "percent"),
                "_volume": ("volumeInBillions", ": volume", "billions of dollars")}
NYFED_TARGET = {"effr_target_low": ("targetRateFrom", "Federal funds target range: lower limit"),
                "effr_target_high": ("targetRateTo", "Federal funds target range: upper limit")}
NYFED_SOFRAI = {"sofr_30d": ("average30day", "SOFR 30-day average"), "sofr_90d": ("average90day", "SOFR 90-day average"),
                "sofr_180d": ("average180day", "SOFR 180-day average"), "sofr_index": ("index", "SOFR Index (April 2, 2018 = 1)")}
NYFED_RP = {"repo": ("Repo", "Repo operations: total amount accepted"),
            "rrp": ("Reverse Repo", "Reverse repo operations: total amount accepted")}
NYFED_SOMA = {"soma_total": ("total", "SOMA holdings: total"), "soma_bills": ("bills", "SOMA holdings: Treasury bills"),
              "soma_notesbonds": ("notesbonds", "SOMA holdings: Treasury notes and bonds"),
              "soma_tips": ("tips", "SOMA holdings: TIPS"),
              "soma_tips_inflation": ("tipsInflationCompensation", "SOMA holdings: TIPS inflation compensation"),
              "soma_frn": ("frn", "SOMA holdings: floating rate notes"),
              "soma_mbs": ("mbs", "SOMA holdings: agency mortgage-backed securities"),
              "soma_cmbs": ("cmbs", "SOMA holdings: agency commercial mortgage-backed securities"),
              "soma_agencies": ("agencies", "SOMA holdings: agency debt securities")}
NYFED_START = "2000-01-01"  # the earliest the reference rates' search is asked from when no start is given
RP_START = "2008-01-01"


def nyfed_codes() -> dict[str, tuple[str, str, str]]:
    """Every nyfed:// code: code → (title, units, frequency)."""
    out = {}
    for rate, (_kind, title) in NYFED_RATES.items():
        for suffix, (_field, words, units) in NYFED_FIELDS.items():
            out[f"{rate}{suffix}"] = (f"{title}{words}", units, "Daily")
    for code, (_f, title) in NYFED_TARGET.items():
        out[code] = (title, "percent", "Daily")
    for code, (field, title) in NYFED_SOFRAI.items():
        out[code] = (title, "index" if field == "index" else "percent", "Daily")
    for code, (_t, title) in NYFED_RP.items():
        out[code] = (title, "billions of dollars", "Daily")
    for code, (_f, title) in NYFED_SOMA.items():
        out[code] = (title, "billions of dollars", "Weekly")
    return out


def _nyfed_rate(code: str) -> tuple[str, str]:
    """(the rate, the field) of a reference-rate code."""
    if code in NYFED_TARGET:
        return "effr", NYFED_TARGET[code][0]
    if code in NYFED_SOFRAI:
        return "sofrai", NYFED_SOFRAI[code][0]
    rate, _, rest = code.partition("_")
    return rate, NYFED_FIELDS[f"_{rest}" if rest else ""][0]


def read_nyfed(source: str, **kw: Any) -> Dataset:
    """``nyfed://sofr,effr?start=2024-01-01``: the New York Fed's reference rates (with percentiles, volumes, SOFR's
    averages and index), the amounts accepted at its repo and reverse repo operations and the SOMA holdings, from its
    Markets Data API (no key)."""
    codes, query = _address(source, "nyfed")
    _need(codes, "nyfed", "sofr,effr")
    _no_vintage("nyfed", kw, query)
    start, end = _bounds(query, kw)
    known = nyfed_codes()
    wanted = [c.lower() for c in codes]
    for c in wanted:
        if c not in known:
            raise SpecificationError(f"nyfed:// has no series {c!r}; e.g. sofr, effr, sofr_volume, sofr_index, rrp, soma_total")
    _one_frequency({c: known[c][2] for c in wanted})
    columns: dict[str, pd.Series] = {}
    variables: dict[str, Variable] = {}
    answers: dict[str, Any] = {}
    until = end or date.today().isoformat()
    for code in wanted:
        name, (title, units, _freq) = _short(code), known[code]
        released = None
        if code in NYFED_SOMA:
            if "soma" not in answers:
                answers["soma"] = _json(f"{NYFED}/soma/summary.json")
            rows = (answers["soma"].get("soma") or {}).get("summary") or []
            field = NYFED_SOMA[code][0]
            series = _daily([r["asOfDate"] for r in rows], [_number(r.get(field)) / 1e9 for r in rows], "W-WED")
            what = "System Open Market Account holdings (summary)"
        elif code in NYFED_RP:
            if "rp" not in answers:
                params = urllib.parse.urlencode({"startDate": start or RP_START, "endDate": until})
                answers["rp"] = _json(f"{NYFED}/rp/results/search.json?{params}")
            ops = [o for o in ((answers["rp"].get("repo") or {}).get("operations") or [])
                   if o.get("operationType") == NYFED_RP[code][0] and str(o.get("auctionStatus", "Results")) == "Results"]
            totals: dict[str, float] = {}
            for o in ops:
                totals[o["operationDate"]] = totals.get(o["operationDate"], 0.0) + _number(o.get("totalAmtAccepted")) / 1e9
            series = _daily(list(totals), list(totals.values()))
            stamps = [str(o.get("lastUpdated") or "")[:10] for o in ops if o.get("lastUpdated")]
            released = date.fromisoformat(max(stamps)) if stamps else None
            what = "repo and reverse repo operations (results)"
        else:
            rate, field = _nyfed_rate(code)
            if rate not in answers:
                kind = "secured" if rate == "sofrai" else NYFED_RATES[rate][0]
                params = urllib.parse.urlencode({"startDate": start or NYFED_START, "endDate": until})
                answers[rate] = _json(f"{NYFED}/rates/{kind}/{rate}/search.json?{params}")
            rows = answers[rate].get("refRates") or []
            series = _daily([r["effectiveDate"] for r in rows], [_number(r.get(field)) for r in rows])
            what = "reference rates"
        columns[name] = _cut(series, start, end)
        variables[name] = _variable(name, title, units, f"Federal Reserve Bank of New York, Markets Data API, {what}. "
                                    f"{NYFED_TERMS}", code, released=released)
    return _frame(columns, variables, f"Federal Reserve Bank of New York: {', '.join(wanted)}", NYFED_TERMS)


# ---------------------------------------------------------------------------------------------
# The Federal Reserve Board's Gürkaynak–Sack–Wright yield curves

GSW_FILES = {"nominal": "feds200628.csv", "tips": "feds200805.csv"}
_GSW_PATTERNS = (
    (r"SVENY(\d+)", "Nominal zero-coupon yield, {n}-year (continuously compounded)", "percent"),
    (r"SVENPY(\d+)", "Nominal par yield, {n}-year (coupon-equivalent)", "percent"),
    (r"SVENF(\d+)", "Nominal instantaneous forward rate, {n} years ahead (continuously compounded)", "percent"),
    (r"SVEN1F(\d+)", "Nominal one-year forward rate, {n} years ahead (coupon-equivalent)", "percent"),
    (r"TIPSY(\d+)", "TIPS zero-coupon yield, {n}-year (continuously compounded)", "percent"),
    (r"TIPSPY(\d+)", "TIPS par yield, {n}-year (coupon-equivalent)", "percent"),
    (r"TIPSF(\d+)", "TIPS instantaneous forward rate, {n} years ahead (continuously compounded)", "percent"),
    (r"TIPS1F(\d+)", "TIPS one-year forward rate, {n} years ahead (coupon-equivalent)", "percent"),
    (r"TIPS5F5", "TIPS five-to-ten-year forward rate (coupon-equivalent)", "percent"),
    (r"BKEVEN(\d+)", "Inflation compensation (breakeven), zero-coupon, {n}-year (continuously compounded)", "percent"),
    (r"BKEVENPY(\d+)", "Inflation compensation (breakeven), par, {n}-year (coupon-equivalent)", "percent"),
    (r"BKEVENF(\d+)", "Inflation compensation (breakeven), instantaneous forward, {n} years ahead", "percent"),
    (r"BKEVEN1F(\d+)", "Inflation compensation (breakeven), one-year forward, {n} years ahead", "percent"),
    (r"BKEVEN5F5|BKEVEN5F05", "Inflation compensation (breakeven), five-to-ten-year forward", "percent"),
    (r"BETA(\d)", "Nominal curve parameter beta{n} (Svensson)", ""),
    (r"TAU(\d)", "Nominal curve parameter tau{n} (Svensson)", "years"),
)


def gsw_label(code: str) -> tuple[str, str]:
    """(title, units) of a GSW mnemonic."""
    for pattern, title, units in _GSW_PATTERNS:
        found = re.fullmatch(pattern, code.upper())
        if found:
            n = int(found.group(1)) if found.groups() else 0
            return title.format(n=n), units
    return f"GSW yield curve series {code.upper()}", ""


def gsw_codes() -> dict[str, tuple[str, str, str]]:
    """The GSW mnemonics pymetrix lists: code → (title, units, frequency)."""
    codes = [f"SVENY{n:02d}" for n in range(1, 31)] + [f"SVENPY{n:02d}" for n in range(1, 31)] + \
            [f"SVENF{n:02d}" for n in range(1, 31)] + ["SVEN1F01", "SVEN1F04", "SVEN1F09"] + \
            [f"BETA{n}" for n in range(4)] + ["TAU1", "TAU2"] + [f"TIPSY{n:02d}" for n in range(2, 21)] + \
            [f"TIPSPY{n:02d}" for n in range(2, 21)] + [f"TIPSF{n:02d}" for n in range(2, 21)] + ["TIPS1F04", "TIPS1F09", "TIPS5F5"] + \
            [f"BKEVEN{n:02d}" for n in range(2, 21)] + [f"BKEVENPY{n:02d}" for n in range(2, 21)] + \
            [f"BKEVENF{n:02d}" for n in range(2, 21)]
    return {c: (*gsw_label(c), "Daily") for c in codes}


def _gsw_file(code: str) -> str:
    return "tips" if code.upper().startswith(("TIPS", "BKEVEN")) else "nominal"


def _gsw_table(which: str) -> pd.DataFrame:
    text = _text(f"{GSW}/{GSW_FILES[which]}")
    lines = text.splitlines()
    at = next((i for i, line in enumerate(lines) if line.startswith("Date,")), None)
    if at is None:
        raise ConnectionError(f"the Board's {GSW_FILES[which]} has no table (no line starting Date,)")
    frame = pd.read_csv(io.StringIO("\n".join(lines[at:])), na_values=["NA", ""], dtype={"Date": str})
    frame = frame[frame["Date"].str.match(r"\d{4}-\d{2}-\d{2}", na=False)]
    frame.index = pd.PeriodIndex(pd.to_datetime(frame.pop("Date")), freq="D")
    frame.columns = [str(c).strip().upper() for c in frame.columns]
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def read_gsw(source: str, **kw: Any) -> Dataset:
    """``gsw://SVENY02,SVENY10,TIPSY10?start=2010-01-01``: the Federal Reserve Board's Gürkaynak–Sack–Wright nominal
    (feds200628) and TIPS (feds200805) yield curves, by the Board's mnemonics; daily, no key."""
    codes, query = _address(source, "gsw")
    _need(codes, "gsw", "SVENY02,SVENY10")
    _no_vintage("gsw", kw, query)
    start, end = _bounds(query, kw)
    wanted = [c.upper() for c in codes]
    tables = {w: _gsw_table(w) for w in sorted({_gsw_file(c) for c in wanted})}
    columns: dict[str, pd.Series] = {}
    variables: dict[str, Variable] = {}
    for code in wanted:
        frame = tables[_gsw_file(code)]
        if code not in frame.columns:
            raise SpecificationError(f"the Board's {GSW_FILES[_gsw_file(code)]} has no {code!r}; e.g. "
                                     f"{', '.join(c for c in frame.columns[4:10])}")
        name = _short(code)
        title, units = gsw_label(code)
        columns[name] = _cut(frame[code].astype(float), start, end)
        kind = "TIPS yield curve (Gürkaynak, Sack and Wright, 2010)" if _gsw_file(code) == "tips" else \
            "nominal yield curve (Gürkaynak, Sack and Wright, 2007)"
        variables[name] = _variable(name, title, units, f"Board of Governors of the Federal Reserve System, {kind}, "
                                    f"{GSW_FILES[_gsw_file(code)]}", code)
    data = _frame(columns, variables, f"Federal Reserve Board GSW yield curves: {', '.join(wanted)}", GSW_TERMS)
    frame = data.frame.dropna(how="all")  # the files' holidays: rows with no value in any series read, as boj:// and hkma://
    if len(frame) != len(data.frame):
        data = _frame({c: frame[c] for c in frame.columns}, dict(data.variables), data.meta.title, GSW_TERMS)
    return data


# ---------------------------------------------------------------------------------------------
# The Office of Financial Research

FSI_COLUMNS = {"FSI": "OFR FSI", "FSI_CREDIT": "Credit", "FSI_EQUITY": "Equity valuation", "FSI_SAFE_ASSETS": "Safe assets",
               "FSI_FUNDING": "Funding", "FSI_VOLATILITY": "Volatility", "FSI_US": "United States",
               "FSI_OTHER_ADVANCED": "Other advanced economies", "FSI_EMERGING": "Emerging markets"}
OFR_DATASETS = {"fnyr": "Federal Reserve Bank of New York Reference Rates", "mmf": "OFR U.S. Money Market Fund Data Release",
                "nypd": "Federal Reserve Bank of New York Primary Dealer Statistics", "repo": "OFR U.S. Repo Markets Data Release",
                "tyld": "Treasury Constant Maturity Rates"}
_OFR_FREQ = {"daily": "D", "weekly": "W", "monthly": "M", "quarterly": "Q", "annual": "Y", "yearly": "Y"}


def fsi_codes() -> dict[str, tuple[str, str, str]]:
    return {c: ("OFR Financial Stress Index" + ("" if c == "FSI" else f": {label} (contribution)"), "index", "Daily")
            for c, label in FSI_COLUMNS.items()}


def _ofr_freq(text: str, dates: list[str]) -> str:
    freq = _OFR_FREQ.get(str(text).strip().lower(), "D")
    if freq == "W" and dates:
        return f"W-{pd.Timestamp(dates[0]).day_name()[:3].upper()}"  # the week ending on the day the OFR dates it
    return freq


def read_ofr(source: str, **kw: Any) -> Dataset:
    """``ofr://FSI,FSI_CREDIT`` or ``ofr://REPO-DVP_AR_OO-P?start=2024-01-01``: the Office of Financial Research's
    Financial Stress Index (and its parts) and the Short-term Funding Monitor's series by mnemonic; no key."""
    codes, query = _address(source, "ofr")
    _need(codes, "ofr", "FSI,REPO-DVP_AR_OO-P")
    _no_vintage("ofr", kw, query)
    start, end = _bounds(query, kw)
    wanted = [c.upper() for c in codes]
    fsi = [c for c in wanted if c in FSI_COLUMNS]
    stfm = [c for c in wanted if c not in FSI_COLUMNS]
    columns: dict[str, pd.Series] = {}
    variables: dict[str, Variable] = {}
    freqs: dict[str, str] = {c: "D" for c in fsi}
    if fsi:
        text = _text(OFR_FSI)
        frame = pd.read_csv(io.StringIO(text), dtype={"Date": str})
        frame.columns = [str(c).strip() for c in frame.columns]
        for code in fsi:
            if FSI_COLUMNS[code] not in frame.columns:
                raise ConnectionError(f"the OFR's FSI file has no column {FSI_COLUMNS[code]!r} (its columns: {', '.join(frame.columns)})")
            name = _short(code)
            columns[name] = _cut(_daily(frame["Date"], frame[FSI_COLUMNS[code]].map(_number)), start, end)
            variables[name] = _variable(name, fsi_codes()[code][0], "index (0 = average stress)",
                                        f"Office of Financial Research, Financial Stress Index ({OFR_FSI})", code,
                                        description="Positive when stress is above average; the parts add up to the index.")
    if stfm:
        params = {"mnemonics": ",".join(stfm), **({"start_date": start} if start else {}), **({"end_date": end} if end else {})}
        try:
            found = _json(f"{OFR_API}/series/multifull?{urllib.parse.urlencode(params, safe=',')}")
        except ConnectionError as exc:  # an unknown mnemonic is a 400 ("Invalid mnemonic"), not a network fault
            if "HTTP 400" in str(exc):
                raise SpecificationError(f"the OFR has no series among {', '.join(stfm)} (its mnemonics: "
                                         f"data.financialresearch.gov/v1/metadata/mnemonics): {exc}") from None
            raise
        if not isinstance(found, dict):
            raise SpecificationError(f"the OFR did not return {', '.join(stfm)}: {found}")
        for code in stfm:
            entry = found.get(code)
            if not isinstance(entry, dict) or "timeseries" not in entry:
                raise SpecificationError(f"the OFR has no series {code!r} (its mnemonics: data.financialresearch.gov/v1/"
                                         "metadata/mnemonics); the FSI is FSI, FSI_CREDIT...")
            meta = entry.get("metadata") or {}
            points = (entry["timeseries"] or {}).get("aggregation") or []
            dates = [p[0] for p in points]
            freq = _ofr_freq((meta.get("schedule") or {}).get("observation_frequency", ""), dates)
            freqs[code] = freq
            name = _short(code)
            columns[name] = _cut(_daily(dates, [_number(p[1]) for p in points], freq), start, end)
            desc = meta.get("description") or {}
            unit = meta.get("unit") or {}
            stamp = str((meta.get("schedule") or {}).get("last_update") or "")[:10]
            rights = str((meta.get("rights") or {}).get("description") or "").strip()
            release = (meta.get("release") or {}).get("long_name") or ""
            scale = int(unit.get("magnitude") or 0) if str(unit.get("magnitude") or "0").lstrip("-").isdigit() else 0
            variables[name] = _variable(name, str(desc.get("name") or code), str(unit.get("name") or ""),
                                        f"Office of Financial Research, Short-term Funding Monitor ({release or code.split('-')[0]})"
                                        + (f". {rights}" if rights else ""), code, description=str(desc.get("description") or ""),
                                        scale=scale, released=date.fromisoformat(stamp) if re.fullmatch(r"\d{4}-\d\d-\d\d", stamp) else None,
                                        extra={"ofr": {"notes": re.sub(r"<[^>]+>", "", str(desc.get("notes") or "")),
                                                       "vintage_approach": desc.get("vintage_approach", "")}})
    _one_frequency({c: f[0] for c, f in freqs.items()})
    return _frame(columns, variables, f"Office of Financial Research: {', '.join(wanted)}", OFR_TERMS)


# ---------------------------------------------------------------------------------------------
# Japan's Ministry of Finance: JGB benchmark yields

JGB_TENORS = ("1y", "2y", "3y", "4y", "5y", "6y", "7y", "8y", "9y", "10y", "15y", "20y", "25y", "30y", "40y")


def mof_codes() -> dict[str, tuple[str, str, str]]:
    return {f"jgb_{t}": (f"JGB benchmark yield, {t[:-1]}-year", "percent", "Daily") for t in JGB_TENORS}


def _mof_table(url: str) -> pd.DataFrame:
    text = _fetch(url).decode("utf-8", "replace")  # the notes at the end are in Japanese
    rows = list(csv.reader(io.StringIO(text)))
    at = next((i for i, r in enumerate(rows) if r and r[0].strip() == "Date"), None)
    if at is None:
        raise ConnectionError(f"the Ministry of Finance's file has no table (no Date line): {url}")
    headers = [h.strip().lower() for h in rows[at][1:]]
    dates, values = [], []
    for row in rows[at + 1:]:
        if not row or not re.fullmatch(r"\d{4}/\d{1,2}/\d{1,2}", row[0].strip()):
            continue
        y, m, d = (int(p) for p in row[0].strip().split("/"))
        dates.append(date(y, m, d).isoformat())
        values.append([_number(v) for v in row[1:len(headers) + 1]] + [float("nan")] * (len(headers) + 1 - len(row)))
    index = pd.PeriodIndex(pd.to_datetime(dates), freq="D") if dates else pd.PeriodIndex([], freq="D")
    return pd.DataFrame(values, index=index, columns=[f"jgb_{h}" for h in headers])


def read_mof(source: str, **kw: Any) -> Dataset:
    """``mof://jgb_2y,jgb_10y?start=2000-01-01``: Japan's Ministry of Finance JGB benchmark yields, 1 to 40 years,
    daily since 1974 (the historical file and the current month's); ``jgb`` reads the whole curve; no key."""
    codes, query = _address(source, "mof")
    _need(codes, "mof", "jgb_2y,jgb_10y")
    _no_vintage("mof", kw, query)
    start, end = _bounds(query, kw)
    known = mof_codes()
    wanted: list[str] = []
    for c in (c.lower() for c in codes):
        if c == "jgb":
            wanted += list(known)
        elif c in known:
            wanted.append(c)
        else:
            raise SpecificationError(f"mof:// has no series {c!r}; the JGB yields are {', '.join(known)} (jgb: all of them)")
    history = _mof_table(f"{MOF}/historical/jgbcme_all.csv")
    current = _mof_table(f"{MOF}/jgbcme.csv")
    frame = pd.concat([history, current])
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    columns: dict[str, pd.Series] = {}
    variables: dict[str, Variable] = {}
    for code in wanted:
        if code not in frame.columns:
            raise ConnectionError(f"the Ministry of Finance's files have no {code[4:]} column (they have "
                                  f"{', '.join(c[4:] for c in frame.columns)})")
        columns[code] = _cut(frame[code].astype(float), start, end)
        variables[code] = _variable(code, known[code][0], "percent", "Ministry of Finance, Japan: Interest Rate "
                                    "(JGB benchmark yields), jgbcme_all.csv and jgbcme.csv", code)
    return _frame(columns, variables, f"Ministry of Finance, Japan: {', '.join(wanted)}", MOF_TERMS)


# ---------------------------------------------------------------------------------------------
# The Bank of Japan's Time-Series Data Search API

BOJ_DATABASES = {
    "IR01": "Basic discount rate and basic loan rate",
    "IR02": "Average interest rates posted at financial institutions by type of deposit",
    "IR03": "Average interest rates on time deposits by term",
    "IR04": "Average contract interest rates on loans and discounts",
    "FM01": "Uncollateralized overnight call rate (average)",
    "FM02": "Short-term money market rates",
    "FM03": "Amounts outstanding in short-term money market",
    "FM08": "Foreign exchange rates",
    "FM09": "Effective exchange rate",
    "MD01": "Monetary base",
    "MD02": "Money stock",
}
BOJ_PER_REQUEST = 250  # series codes in one request (the API's manual, II.4)


def _boj_code(code: str) -> tuple[str, str]:
    """(database, series) of ``FM01'STRDCLUCON`` (the Bank's notation; ``FM01/STRDCLUCON`` too)."""
    db, sep, series = code.replace("/", "'").partition("'")
    if not sep or not db.strip() or not series.strip():
        raise SpecificationError(f"{code!r} is not a Bank of Japan series: give the database and the code as the Bank writes "
                                 "them, e.g. FM01'STRDCLUCON")
    return db.strip().upper(), series.strip().upper()


def _boj_freq(text: str) -> str:
    t = str(text).strip().upper()
    if t == "DAILY":
        return "D"
    if t.startswith("WEEKLY"):
        day = re.search(r"\((\w+)\)", t)
        return f"W-{day.group(1)[:3]}" if day else "W"
    if t == "MONTHLY":
        return "M"
    if t == "QUARTERLY":
        return "Q"
    if t.startswith(("SEMIANNUAL", "SEMI-ANNUAL", "HALF")):
        return "2Q-SEP" if "(SEP)" in t else "2Q"
    if t.startswith("ANNUAL"):
        month = re.search(r"\((\w+)\)", t)
        return f"Y-{month.group(1)[:3]}" if month else "Y"
    raise SpecificationError(f"the Bank of Japan's frequency {text!r} is not one pymetrix reads")


def _boj_period(value: Any, freq: str) -> pd.Period:
    s = str(value)
    if freq == "D" or freq.startswith("W"):
        stamp = pd.Timestamp(f"{s[:4]}-{s[4:6]}-{s[6:8]}")
        if freq.startswith("W-"):  # dated by the week's first day (WEEKLY(MONDAY)): the week that starts then
            return pd.Period(stamp + pd.Timedelta(days=6), freq=_week_ending(freq))
        return pd.Period(stamp, freq=freq)
    if freq == "M":
        return pd.Period(f"{s[:4]}-{s[4:6]}", freq="M")
    if freq == "Q":
        return pd.Period(f"{s[:4]}Q{int(s[4:6])}", freq="Q")
    if freq.startswith("2Q"):  # halves: calendar (Jan-Jun, Jul-Dec), or fiscal (2Q-SEP: Apr-Sep, Oct-Mar), by first quarter
        return pd.Period(f"{s[:4]}Q{2 * int(s[4:6]) - (0 if freq == '2Q-SEP' else 1)}", freq="Q")
    return pd.Period(f"{s[:4]}-12-31", freq=freq)  # Y, or a fiscal year (Y-MAR: the BoJ's 2023 is April 2023 to March 2024)


def _boj_fiscal_note(freq: str) -> str:
    """What a fiscal year's label means: pandas names a year by its end, so the Bank's FY2023 is 2024."""
    if freq.startswith("Y-") and freq != "Y-DEC":
        return (f"Fiscal years ({freq}): each is labelled by the year it ends, as pandas labels them, so the Bank of "
                "Japan's FY2023 (April 2023 to March 2024) appears as 2024.")
    return ""


def _week_ending(freq: str) -> str:
    days = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]
    first = freq.split("-", 1)[1][:3]
    return f"W-{days[(days.index(first) + 6) % 7]}" if first in days else "W"


def _boj_error(found: Any) -> str:
    return f"{found.get('MESSAGE', '')} ({found.get('MESSAGEID', '')})" if isinstance(found, dict) else str(found)


def read_boj(source: str, **kw: Any) -> Dataset:
    """``boj://FM01'STRDCLUCON,FM08'FXERD01?start=2020-01``: Bank of Japan series by its Time-Series Data Search API
    (no key), named as ``short_name`` makes them from the Bank's ``DB'CODE`` (``fm01_strdclucon``), of one frequency.
    The API gives every calendar day of a daily series: days with no value in any series asked for are left out. A
    fiscal year (``ANNUAL(MAR)``) is labelled by the year it ends: the Bank's FY2023 (April 2023 to March 2024) is 2024."""
    codes, query = _address(source, "boj")
    _need(codes, "boj", "FM01'STRDCLUCON")
    _no_vintage("boj", kw, query)
    start, end = _bounds(query, kw)
    pairs = [_boj_code(c) for c in codes]
    by_db: dict[str, list[str]] = {}
    for db, series in pairs:
        by_db.setdefault(db, []).append(series)
    results: dict[tuple[str, str], dict[str, Any]] = {}
    for db, series in by_db.items():
        for i in range(0, len(series), BOJ_PER_REQUEST):
            chunk = series[i:i + BOJ_PER_REQUEST]
            position = ""
            while True:
                params = {"format": "json", "lang": "en", "db": db, "code": ",".join(chunk)}
                if position:
                    params["startPosition"] = position
                url = f"{BOJ}/getDataCode?{urllib.parse.urlencode(params, safe=',@')}"
                try:
                    found = _json(url)
                except ConnectionError as exc:
                    if "HTTP 400" in str(exc):
                        raise SpecificationError(f"the Bank of Japan refused {db}'{','.join(chunk)}: {exc}") from None
                    raise
                if not isinstance(found, dict) or int(found.get("STATUS", 0) or 0) != 200:
                    raise SpecificationError(f"the Bank of Japan did not return {db}'{','.join(chunk)}: {_boj_error(found)}")
                for r in found.get("RESULTSET") or []:
                    key = (db, str(r.get("SERIES_CODE", "")).upper())
                    kept = results.setdefault(key, {**r, "VALUES": {"SURVEY_DATES": [], "VALUES": []}})
                    values = r.get("VALUES") or {}
                    kept["VALUES"]["SURVEY_DATES"] += list(values.get("SURVEY_DATES") or [])
                    kept["VALUES"]["VALUES"] += list(values.get("VALUES") or [])
                position = str(found.get("NEXTPOSITION") or "")
                if not position:
                    break
    freqs: dict[str, str] = {}
    columns: dict[str, pd.Series] = {}
    variables: dict[str, Variable] = {}
    for db, series in pairs:
        r = results.get((db, series))
        if r is None:
            raise SpecificationError(f"the Bank of Japan has no series {db}'{series}")
        freq = _boj_freq(r.get("FREQUENCY", ""))
        freqs[f"{db}'{series}"] = freq
        dates = r["VALUES"]["SURVEY_DATES"]
        index = pd.PeriodIndex([_boj_period(d, freq) for d in dates], freq=_week_ending(freq) if freq.startswith("W-") else
                               "Q" if freq.startswith("2Q") else freq) if dates else pd.PeriodIndex([], freq="D")
        values = pd.Series([_number(v) for v in r["VALUES"]["VALUES"]], index=index, dtype=float)
        values = values[~values.index.duplicated(keep="last")].sort_index()
        code = f"{db}'{series}"
        name = _short(code)
        columns[name] = _cut(values, start, end)
        stamp = str(r.get("LAST_UPDATE") or "")
        released = date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:8])) if re.fullmatch(r"\d{8}", stamp) else None
        variables[name] = _variable(name, str(r.get("NAME_OF_TIME_SERIES") or code), str(r.get("UNIT") or ""),
                                    f"Bank of Japan, Time-Series Data Search, {db} ({BOJ_DATABASES.get(db, r.get('CATEGORY') or db)}), "
                                    f"{code}. {BOJ_CREDIT}", code, released=released, description=_boj_fiscal_note(freq),
                                    extra={"boj": {"category": r.get("CATEGORY", ""), "frequency": r.get("FREQUENCY", "")}})
    _one_frequency(freqs)
    data = _frame(columns, variables, f"Bank of Japan: {', '.join(f'{d}{chr(39)}{s}' for d, s in pairs)}", BOJ_TERMS)
    if next(iter(freqs.values())) == "D":  # every calendar day: the days nothing was published are left out
        frame = data.frame.dropna(how="all")
        if len(frame) != len(data.frame):
            data = _frame({c: frame[c] for c in frame.columns}, dict(data.variables), data.meta.title, BOJ_TERMS)
    return data


# ---------------------------------------------------------------------------------------------
# Ready-made entries of the Get data group for the ECB (sdmx://) and the Bank of Canada (boc://)

# (key, title, units, frequency); every one read by its own connector, under its own terms
ECB_ENTRIES = (
    ("ECB/EST/B.EU000A2X2A25.WT", "Euro short-term rate (€STR)", "percent", "Daily"),
    *((f"ECB/YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_{t}", f"Euro area AAA yield curve, {w} spot rate", "percent", "Daily")
      for t, w in (("3M", "3-month"), ("1Y", "1-year"), ("2Y", "2-year"), ("5Y", "5-year"), ("10Y", "10-year"), ("30Y", "30-year"))),
    *((f"ECB/YC/B.U2.EUR.4F.G_N_C.SV_C_YM.SR_{t}", f"Euro area all-issuer yield curve, {w} spot rate", "percent", "Daily")
      for t, w in (("2Y", "2-year"), ("5Y", "5-year"), ("10Y", "10-year"))),
    *((f"ECB/YC/B.U2.EUR.4F.G_N_A.SV_C_YM.IF_{t}", f"Euro area AAA yield curve, instantaneous forward rate {w} ahead", "percent",
       "Daily") for t, w in (("1Y", "1 year"), ("5Y", "5 years"), ("10Y", "10 years"))),
    ("ECB/YC/B.U2.EUR.4F.G_N_C.SV_C_YM.IF_10Y", "Euro area all-issuer yield curve, instantaneous forward rate 10 years ahead",
     "percent", "Daily"),
    ("ECB/MIR/M.U2.B.A2A.A.R.A.2240.EUR.N", "MFI interest rates: loans to corporations, new business", "percent", "Monthly"),
    ("ECB/MIR/M.U2.B.A2C.AM.R.A.2250.EUR.N", "MFI interest rates: cost of borrowing for households for house purchase",
     "percent", "Monthly"),
    ("ECB/MIR/M.U2.B.L22.F.R.A.2250.EUR.N", "MFI interest rates: household deposits with agreed maturity up to 1 year, new business",
     "percent", "Monthly"),
    ("ECB/BSI/M.U2.Y.V.M10.X.I.U2.2300.Z01.A", "Monetary aggregate M1, annual growth rate", "percent", "Monthly"),
    ("ECB/BSI/M.U2.Y.V.M20.X.I.U2.2300.Z01.A", "Monetary aggregate M2, annual growth rate", "percent", "Monthly"),
    ("ECB/BSI/M.U2.Y.V.M30.X.I.U2.2300.Z01.A", "Monetary aggregate M3, annual growth rate", "percent", "Monthly"),
    *((f"ECB/EXR/D.{c}.EUR.SP00.A", f"ECB reference exchange rate, {n} per euro", f"{c} per EUR", "Daily")
      for c, n in (("USD", "US dollars"), ("GBP", "pounds sterling"), ("JPY", "Japanese yen"), ("CHF", "Swiss francs"),
                   ("CNY", "Chinese yuan renminbi"))),
    ("ECB/CISS/D.U2.Z0Z.4F.EC.SS_CIN.IDX", "Composite Indicator of Systemic Stress (CISS), euro area", "index", "Daily"),
    ("ECB/CISS/D.US.Z0Z.4F.EC.SS_CIN.IDX", "Composite Indicator of Systemic Stress (CISS), United States", "index", "Daily"),
)
BOC_ENTRIES = (
    ("V39079", "Target for the overnight rate (policy rate)", "percent", "Daily"),
    ("AVG.INTWO", "Canadian Overnight Repo Rate Average (CORRA)", "percent", "Daily"),
    *((f"BD.CDN.{t}.DQ.YLD", f"Government of Canada benchmark bond yield, {w}", "percent", "Daily")
      for t, w in (("2YR", "2-year"), ("3YR", "3-year"), ("5YR", "5-year"), ("7YR", "7-year"), ("10YR", "10-year"),
                   ("LONG", "long-term"))),
    ("FXUSDCAD", "USD/CAD exchange rate (Canadian dollars per US dollar)", "CAD per USD", "Daily"),
)


register_reader("treasury", read_treasury, Connector("U.S. Treasury (interest rate statistics, Fiscal Data)",
                                                     "codes of one frequency, e.g. par_2y,par_10y or debt_total", "start", "end"))
register_reader("nyfed", read_nyfed, Connector("Federal Reserve Bank of New York (Markets Data API)",
                                               "codes of one frequency, e.g. sofr,effr,sofr_volume", "start", "end"))
register_reader("gsw", read_gsw, Connector("Federal Reserve Board: Gürkaynak-Sack-Wright yield curves",
                                           "the Board's mnemonics, e.g. SVENY02,SVENY10,TIPSY10", "start", "end"))
register_reader("ofr", read_ofr, Connector("Office of Financial Research (FSI, Short-term Funding Monitor)",
                                           "FSI codes or STFM mnemonics of one frequency, e.g. FSI,REPO-DVP_AR_OO-P", "start", "end"))
register_reader("mof", read_mof, Connector("Japan Ministry of Finance: JGB benchmark yields", "jgb_1y ... jgb_40y, e.g. jgb_2y,jgb_10y",
                                           "start", "end"))
register_reader("boj", read_boj, Connector("Bank of Japan (Time-Series Data Search API)",
                                           "DB'CODE of one frequency, e.g. FM01'STRDCLUCON", "start", "end"))

from ..catalogues import _BY_CODE  # noqa: E402  (their series are named as short_name names them: Get data writes no names)

_BY_CODE.update({"treasury", "nyfed", "gsw", "ofr", "mof", "boj"})
