"""The live checks: one or two small requests per provider through pymetrix's public API (``Dataset.read``, the
catalogues of Data → Get data…, ``read_vintages``), each asserting what a user relies on: the shape, the frequency, a
plausible range of values and the metadata; for a catalogue, a search that finds a known dataflow or series and a
structure with its dimensions.

Each check belongs to a group, one per job of .github/workflows/live-providers.yml (its matrix lists the same groups;
tests/test_live_checks.py checks that they agree, and that every bundled connector, SDMX provider and catalogue has a
check here). The spans are short and in the past, so the values asked for change only when a provider revises them;
the ranges are wide enough for revisions and rebasing, and narrow enough to catch a unit or scale that changed.

Nothing runs on import: ``run.py`` runs a group.
"""

from __future__ import annotations

from typing import Any

from livecheck import (
    Check,
    CheckSkipped,
    expect,
    expect_dimensions,
    expect_found,
    expect_panel,
    expect_series,
)

from bis_sweep import sweep as bis_sweep
from replications import abg_growth_at_risk, lsl_inflation_at_risk

FRED_KEY = ("FRED_API_KEY",)


def _read(address: str, **kw: Any) -> Any:
    from pymetrix import Dataset

    return Dataset.read(address, **kw)


def _catalogue(scheme: str) -> Any:
    from pymetrix import catalogues

    return catalogues.catalogue(scheme)


def _search(scheme: str, text: str, source: str = "", **facets: str) -> list[Any]:
    chosen = {**({"source": source} if source else {}), **facets}
    return list(_catalogue(scheme).search(text, chosen or None, size=100).items)


# -- FRED and ALFRED ------------------------------------------------------------------------------------------------------


def fred_read() -> str:
    """With FRED_API_KEY set (needs=): fred:// reads through FRED's web service, which also gives the metadata."""
    data = _read("fred://GDPC1?start=2015Q1&end=2019Q4")
    expect(len(data.frame) == 20, f"{len(data.frame)} quarters from 2015Q1 to 2019Q4, expected 20")
    var = data.variables["gdpc1"]
    expect("chained" in var.units.lower(), f"GDPC1's units from FRED's web service are {var.units!r}")
    expect(var.extra.get("fred", {}).get("frequency", "").lower() == "quarterly", "FRED's web service gave no frequency")
    return expect_series(data, names=["gdpc1"], freq="Q", low=10_000, high=40_000, min_obs=20)  # billions of chained dollars


def alfred_vintage() -> str:
    import pandas as pd

    data = _read("fred://GDPC1?vintage=2020-01-30")  # a past vintage: its values never change
    msg = expect_series(data, names=["gdpc1"], freq="Q", low=1_000, high=25_000, min_obs=200)
    last = str(data.frame["gdpc1"].dropna().index.max())
    expect(last == "2019Q4", f"the vintage of 2020-01-30 ends in {last}, expected 2019Q4")
    value = float(data.frame["gdpc1"][pd.Period("2019Q3", "Q")])
    expect(abs(value - 19121.112) < 0.01, f"2019Q3 in the vintage of 2020-01-30 is {value}, expected 19121.112")
    expect("ALFRED vintage as of 2020-01-30" in data.variables["gdpc1"].source, "the source does not name the ALFRED vintage")
    return f"{msg}; 2019Q3 = {value}"


def _anonymously(run: Any) -> str:
    """``run()`` with no FRED API key (none in the environment, none given): FRED's (or ALFRED's) public graph
    download. FRED's CDN has refused it to automated clients since December 2026: that refusal is reported as skipped,
    with its message, not as a failure (the keyed checks are the ones that must pass)."""
    import os

    from pymetrix import connectors
    from pymetrix.ext.connectors import FredDownloadRefused

    kept_env, kept_session = os.environ.pop("FRED_API_KEY", None), connectors._KEYS.pop("fred", None)
    real_keychain = connectors._keychain_get
    connectors._keychain_get = lambda provider: ""  # a key remembered on this machine is not used either
    try:
        return f"{run()} (anonymous download)"
    except FredDownloadRefused as exc:
        raise CheckSkipped(f"refused, as expected (FRED's CDN blocks automated clients): {exc}") from None
    finally:
        connectors._keychain_get = real_keychain
        if kept_env is not None:
            os.environ["FRED_API_KEY"] = kept_env
        if kept_session is not None:
            connectors._KEYS["fred"] = kept_session


def fred_read_anonymous() -> str:
    def run() -> str:
        data = _read("fred://GDPC1?start=2015Q1&end=2019Q4")
        expect(len(data.frame) == 20, f"{len(data.frame)} quarters from 2015Q1 to 2019Q4, expected 20")
        return expect_series(data, names=["gdpc1"], freq="Q", low=10_000, high=40_000, min_obs=20)

    return _anonymously(run)


def alfred_vintage_anonymous() -> str:
    return _anonymously(alfred_vintage)


def fred_search() -> str:
    found = _search("fred", "civilian unemployment rate", frequency="Monthly")
    item = expect_found(found, "UNRATE", "FRED's search for 'civilian unemployment rate' (Monthly)")
    expect("monthly" in item.frequency.lower(), f"UNRATE's frequency is {item.frequency!r}")
    return f"{len(found)} found, UNRATE among them"


def fred_describe() -> str:
    d = _catalogue("fred").describe("UNRATE")
    expect("unemployment" in d.title.lower(), f"UNRATE's title is {d.title!r}")
    expect("monthly" in d.frequency.lower(), f"UNRATE's frequency is {d.frequency!r}")
    expect(d.units and d.start, f"UNRATE's units ({d.units!r}) or start ({d.start!r}) are missing")
    expect(len(d.vintages) > 100, f"UNRATE has {len(d.vintages)} ALFRED vintages, expected hundreds")
    return f"{d.title}, {d.frequency}, {len(d.vintages)} vintages"


def alfred_vintages() -> str:
    from pymetrix.vintages import read_vintages

    table = read_vintages("GDPC1", vintages=["2020-01-30", "2021-07-29"], start="2015Q1", end="2019Q4", cache=False)
    dates = [str(d.date()) for d in table.vintage_dates]
    expect(dates == ["2020-01-30", "2021-07-29"], f"vintage dates {dates}, expected 2020-01-30 and 2021-07-29")
    expect(len(table.periods) == 20, f"{len(table.periods)} periods from 2015Q1 to 2019Q4, expected 20")
    first = float(table.values.iloc[-2, 0])  # 2019Q3 as of 2020-01-30
    expect(abs(first - 19121.112) < 0.01, f"2019Q3 as of 2020-01-30 is {first}, expected 19121.112")
    return f"2 vintages x {len(table.periods)} periods"


# -- the World Bank -------------------------------------------------------------------------------------------------------


def worldbank_read() -> str:
    data = _read("worldbank://NY.GDP.MKTP.CD?country=USA;JPN&date=2015:2020")
    return expect_panel(data, entities=["USA", "JPN"], freq="Y", low=1e12, high=1e14, min_obs=12)  # current US dollars


def worldbank_search() -> str:
    found = _search("worldbank", "GDP (current US$)")
    item = expect_found(found, "NY.GDP.MKTP.CD", "the World Bank's search for 'GDP (current US$)'")
    expect("gdp" in item.title.lower(), f"NY.GDP.MKTP.CD's title is {item.title!r}")
    return f"{len(found)} found, NY.GDP.MKTP.CD among them"


# -- SDMX: a read, a search of the dataflows and a structure per provider ---------------------------------------------


def _sdmx(provider: str, address: str, search: tuple[str, str], structure: tuple[str, tuple[str, ...]], *, freq: str,
          low: float, high: float, min_obs: int, names: list[str] | None = None, label: str = "",
          read_kw: dict[str, Any] | None = None, min_dims: int = 3,
          fields: tuple[str, ...] = ("label", "source", "units")) -> list[Check]:
    group = provider.lower()

    def read() -> str:
        data = _read(f"sdmx://{address}", **(read_kw or {}))
        msg = expect_series(data, freq=freq, low=low, high=high, min_obs=min_obs, names=names, fields=fields)
        if label:
            labels = " ".join(v.label for v in data.variables.values())
            expect(label.lower() in labels.lower(), f"the label {labels!r} does not mention {label!r}")
        from pymetrix.ext.connectors import SDMX_TERMS

        if provider in SDMX_TERMS:  # the providers pymetrix records terms for; the others' are on their own sites
            expect(data.meta.license, "no licence or terms in the dataset's metadata")
        return msg

    text, flow = search

    def find() -> str:
        found = _search("sdmx", text, source=provider)
        expect_found(found, flow, f"{provider}'s dataflows searched for {text!r}")
        return f"{len(found)} dataflows found, {flow} among them"

    code, dims = structure

    def struct() -> str:
        return expect_dimensions(_catalogue("sdmx").dimensions(code), dims, min_count=max(min_dims, len(dims)), what=code)

    return [Check(group, provider, f"read {address}", read),
            Check(group, provider, f"search {text!r} finds {flow}", find),
            Check(group, provider, f"structure of {code}", struct)]


SDMX_CHECKS = [
    *_sdmx("ECB", "ECB/EXR/M.USD.EUR.SP00.A?startPeriod=2024-01&endPeriod=2024-06",
           ("exchange rates", "ECB/EXR"), ("ECB/EXR", ("FREQ", "CURRENCY", "CURRENCY_DENOM", "EXR_TYPE")),
           freq="M", low=0.8, high=1.5, min_obs=6, label="US dollar"),
    *_sdmx("ESTAT", "EUROSTAT/prc_hicp_manr/M.RCH_A.CP00.EA?startPeriod=2024-01&endPeriod=2024-06",
           ("HICP monthly data annual rate of change", "ESTAT/PRC_HICP_MANR"),
           ("ESTAT/prc_hicp_manr", ("FREQ", "UNIT", "COICOP", "GEO")),
           freq="M", low=-5, high=20, min_obs=6, read_kw={"name": "hicp"}),
    *_sdmx("OECD", "OECD/OECD.SDD.STES,DSD_STES@DF_CLI,4.1/USA.M.LI...AA...H?startPeriod=2023-01&endPeriod=2023-12",
           ("composite leading indicators", "OECD/OECD.SDD.STES,DSD_STES@DF_CLI"),
           ("OECD/OECD.SDD.STES,DSD_STES@DF_CLI", ("REF_AREA", "FREQ", "MEASURE")),
           freq="M", low=80, high=120, min_obs=12),
    *_sdmx("IMF", "IMF/IMF.STA,CPI/USA.CPI.CP01.IX.M?startPeriod=2023-01&endPeriod=2023-12",
           ("consumer price index", "IMF/IMF.STA,CPI"), ("IMF/IMF.STA,CPI", ("COUNTRY", "INDEX_TYPE", "FREQUENCY")),
           freq="M", low=50, high=400, min_obs=12,
           fields=("label", "source")),  # no units: the IMF's CPI sends an empty UNIT for this series (its data, not a bug)
    *_sdmx("BIS", "BIS/WS_CBPOL/M.US?startPeriod=2023-01&endPeriod=2023-12",
           ("policy rates", "BIS/WS_CBPOL"), ("BIS/WS_CBPOL", ("FREQ", "REF_AREA")),
           freq="M", low=0, high=10, min_obs=12, min_dims=2),  # WS_CBPOL has two dimensions, FREQ and REF_AREA
    *_sdmx("SPC", "SPC/DF_CPI/A.PG.INF._T?startPeriod=2015&endPeriod=2023",
           ("consumer price index", "SPC/DF_CPI"), ("SPC/DF_CPI", ("FREQ", "GEO_PICT", "INDICATOR")),
           freq="Y", low=-10, high=20, min_obs=4),  # Papua New Guinea's annual inflation (%): Fiji has one value then
    *_sdmx("ABS", "ABS/CPI/1.10001.10.50.Q?startPeriod=2023-Q1&endPeriod=2023-Q4",
           ("consumer price index", "ABS/CPI"), ("ABS/CPI", ("MEASURE", "INDEX", "REGION", "FREQ")),
           freq="Q", low=50, high=300, min_obs=4),  # an index, 2011-12 = 100
    *_sdmx("BBK", "BBK/BBEX3/M.USD.EUR.BB.AC.A01?startPeriod=2024-01&endPeriod=2024-06",
           ("exchange rates", "BBK/BBEX3"),
           ("BBK/BBEX3", ("BBK_STD_FREQ", "BBK_STD_CURRENCY", "BBK_ERX_SUFFIX")),  # BBK_ERX, asked for after the dataflow
           freq="M", low=0.8, high=1.5, min_obs=6, label="EUR 1 = USD"),  # the English title (Accept-Language: en)
    *_sdmx("ILO", "ILO/DF_UNE_2EAP_SEX_AGE_RT/AUS+NZL.A.UNE_2EAP_RT.SEX_T.AGE_YTHADULT_YGE15?startPeriod=2018&endPeriod=2022",
           ("unemployment rate", "ILO/DF_UNE_2EAP_SEX_AGE_RT"), ("ILO/DF_UNE_2EAP_SEX_AGE_RT", ("REF_AREA", "SEX", "AGE")),
           freq="Y", low=0, high=30, min_obs=4, names=["aus", "nzl"]),  # the ILO's modelled estimates (%)
    # Fiji's under-five mortality (AGE Y0T4), per 1000 live births: the service wants all 15 dimensions in the key
    *_sdmx("UNSD", "UNSD/IAEG-SDGs,DF_SDG_GLH/A.G.SH_DYN_MORT.242._T.Y0T4.........?startPeriod=2015&endPeriod=2022",
           ("SDG", "UNSD/IAEG-SDGs,DF_SDG_GLH"),  # its name is "SDG Harmonized Global Dataflow"
           ("UNSD/IAEG-SDGs,DF_SDG_GLH", ("REF_AREA", "SERIES")),
           freq="Y", low=1, high=100, min_obs=4),
]


# -- DBnomics -------------------------------------------------------------------------------------------------------------


def dbnomics_read() -> str:
    data = _read("dbnomics://ECB/EXR/M.USD.EUR.SP00.A?start=2024-01&end=2024-06")
    msg = expect_series(data, freq="M", low=0.8, high=1.5, min_obs=6)
    var = next(iter(data.variables.values()))
    expect("DBnomics" in var.source, f"the source {var.source!r} does not say DBnomics")
    return msg


def dbnomics_search() -> str:
    found = _search("dbnomics", "US dollar", source="ECB/EXR")
    expect_found(found, "ECB/EXR/M.USD.EUR.SP00.A", "DBnomics' search of ECB/EXR for 'US dollar'")
    dims = _catalogue("dbnomics").dimensions("ECB/EXR")
    return f"{len(found)} series found; " + expect_dimensions(dims, ("FREQ", "CURRENCY"), what="ECB/EXR on DBnomics")


# -- Statistics Canada and the Bank of Canada ----------------------------------------------------------------------------


def statcan_read() -> str:
    data = _read("statcan://v41690973?start=2023-01&end=2023-12")  # the CPI, all items, 2002 = 100
    return expect_series(data, names=["v41690973"], freq="M", low=100, high=250, min_obs=12, fields=("label", "source", "units"))


def boc_read() -> str:
    data = _read("boc://FXUSDCAD?start=2024-01-02&end=2024-01-31")  # Canadian dollars per US dollar, business days
    return expect_series(data, names=["fxusdcad"], freq="D", low=1.0, high=1.8, min_obs=15)


# -- the Philadelphia Fed's Real-Time Data Set ----------------------------------------------------------------------------


def philly_read() -> str:
    data = _read("philly://ROUTPUT?vintage=2020Q1")  # one workbook: real output's quarterly vintages
    msg = expect_series(data, names=["routput"], freq="Q", low=1_000, high=25_000, min_obs=250, fields=("label", "source", "units"))
    expect(data.meta.vintage and data.meta.vintage.get("rtdsm_vintage") == "2020Q1",
           f"the dataset's vintage is {data.meta.vintage!r}, expected the RTDSM's 2020Q1")
    last = str(data.frame["routput"].dropna().index.max())
    expect(last == "2019Q4", f"the 2020Q1 vintage ends in {last}, expected 2019Q4")
    return msg


def ecb_rtd_read() -> str:
    data = _read("ecb-rtd://Q.S0.S.G_GDPM_TO_C.E?vintage=2020-01-31")  # euro area real GDP as it stood that day
    name = "q_s0_s_g_gdpm_to_c_e"
    msg = expect_series(data, names=[name], freq="Q", low=1_000_000, high=5_000_000, min_obs=90,
                        fields=("label", "source", "units"))
    released = str(data.variables[name].vintage.released)
    expect(released == "2020-01-22", f"the vintage in force on 2020-01-31 is of {released}, expected 2020-01-22")
    last = str(data.frame[name].dropna().index.max())
    expect(last == "2019Q3", f"the vintage of 2020-01-22 ends in {last}, expected 2019Q3")
    return msg


def bbk_rt_read() -> str:
    data = _read("bbk-rt://Q.DE.Y.A.AG1.CA010.A.I?vintage=2020-01-31")  # German real GDP as it stood that day
    name = "q_de_y_a_ag1_ca010_a_i"
    msg = expect_series(data, names=[name], freq="Q", low=50, high=150, min_obs=100, fields=("label", "source", "units"))
    var = data.variables[name]
    released = str(var.vintage.released)
    expect(released == "2019-11-14", f"the vintage in force on 2020-01-31 is of {released}, expected 2019-11-14")
    expect(var.units == "2015=100", f"the vintage of 2019-11-14 is in {var.units!r}, expected '2015=100'")
    last = str(data.frame[name].dropna().index.max())
    expect(last == "2019Q3", f"the vintage of 2019-11-14 ends in {last}, expected 2019Q3")
    return msg


def bbk_rt_vintages() -> str:
    from pymetrix import read_vintages

    table = read_vintages("bbk-rt://Q.DE.Y.A.AG1.CA010.A.I", vintages=["2020-01-31", "2024-01-31"], cache=False)
    late, early = table.values.iloc[:, 1], table.values.iloc[:, 0]
    expect(table.units.endswith("=100"), f"the vintages' units are {table.units!r}, expected an index (base=100)")
    expect(early.last_valid_index() is not None and str(early.last_valid_index()) == "2019Q3",
           f"the vintage in force on 2020-01-31 ends in {early.last_valid_index()}, expected 2019Q3")
    expect(late.count() > early.count(), "the vintage of January 2024 has no more quarters than that of January 2020")
    return f"two vintages, {early.count()} and {late.count()} quarters; units {table.units}"


def oecd_rev_read() -> str:
    data = _read("oecd-rev://USA.Q.B1GQ_Q?vintage=2009-03-31")  # US real GDP in the OECD's edition of March 2009
    name = "usa_q_b1gq_q"
    msg = expect_series(data, names=[name], freq="Q", low=1e12, high=2e13, min_obs=150, fields=("label", "source", "units"))
    edition = data.variables[name].extra.get("oecd_edition")
    expect(edition == "200903", f"the edition in force on 2009-03-31 is {edition}, expected 200903")
    last = str(data.frame[name].dropna().index.max())
    expect(last == "2008Q4", f"the edition of March 2009 ends in {last}, expected 2008Q4")
    return msg


def ons_rt_read() -> str:
    data = _read("ons-rt://ABMI?vintage=2009-01-31")  # UK GDP growth as published in January 2009 (the latest edition's triangle)
    msg = expect_series(data, names=["abmi"], freq="Q", low=-3, high=3, min_obs=60, fields=("label", "source", "units"))
    month = data.variables["abmi"].extra.get("ons_vintage")
    expect(month == "2009-01", f"the vintage in force on 2009-01-31 was published in {month}, expected 2009-01")
    last = str(data.frame["abmi"].dropna().index.max())
    expect(last == "2008Q4", f"the vintage of January 2009 ends in {last}, expected 2008Q4")
    return msg


def ons_rt_labour() -> str:
    data = _read("ons-rt://UNEMPLOYMENT_RATE?vintage=2020-06-30")  # a labour-market triangle: its own layout, monthly
    msg = expect_series(data, names=["unemployment_rate"], freq="M", low=2, high=10, min_obs=100, fields=("label", "source", "units"))
    month = data.variables["unemployment_rate"].extra.get("ons_vintage")
    expect(month == "2020-06", f"the vintage in force on 2020-06-30 was published in {month}, expected 2020-06")
    last = str(data.frame["unemployment_rate"].dropna().index.max())
    expect(last == "2020-04", f"the vintage of June 2020 ends in {last}, expected 2020-04")
    return msg


def boc_rt_read() -> str:
    data = _read("boc-rt://GDP?vintage=2009-06-30")  # Canada's real GDP as the Bank's staff had it in 2009Q2
    msg = expect_series(data, names=["gdp"], freq="Q", low=300_000, high=2_000_000, min_obs=100, fields=("label", "source", "units"))
    quarter = data.variables["gdp"].extra.get("boc_projection")
    expect(quarter == "2009Q2", f"the projection in force on 2009-06-30 is {quarter}, expected 2009Q2")
    last = str(data.frame["gdp"].dropna().index.max())
    expect(last == "2009Q1", f"the projection of 2009Q2 has history to {last}, expected 2009Q1 (its forecasts left out)")
    return msg


def statcan_rt_read() -> str:
    data = _read("statcan-rt://GDP?vintage=2020-06-30")  # Canada's real GDP as released on 29 May 2020
    msg = expect_series(data, names=["gdp"], freq="Q", low=200_000, high=3_000_000, min_obs=200, fields=("label", "source", "units"))
    day = data.variables["gdp"].extra.get("statcan_release")
    expect(day == "2020-05-29", f"the release in force on 2020-06-30 is of {day}, expected 2020-05-29")
    last = str(data.frame["gdp"].dropna().index.max())
    expect(last == "2020Q1", f"the release of 29 May 2020 ends in {last}, expected 2020Q1")
    return msg


def philly_catalogue() -> str:
    found = _search("philly", "real output")
    expect_found(found, "ROUTPUT", "the RTDSM catalogue's search for 'real output'")
    return f"{len(found)} found, ROUTPUT among them (no request: the list is pymetrix's own)"


# -- Rates and markets: the U.S. Treasury, the New York Fed, the Board's GSW curves, the OFR, Japan's MoF and the BoJ ----


def treasury_read() -> str:
    data = _read("treasury://par_2y,par_10y?start=2024-01-02&end=2024-01-31")  # percent, business days
    return expect_series(data, names=["par_2y", "par_10y"], freq="D", low=2, high=7, min_obs=15, fields=("label", "source", "units"))


def fiscaldata_read() -> str:
    data = _read("treasury://avg_rate_notes,avg_rate_bills?start=2024-01&end=2024-12")  # Fiscal Data, percent, monthly
    return expect_series(data, names=["avg_rate_notes", "avg_rate_bills"], freq="M", low=0.5, high=8, min_obs=12)


def nyfed_read() -> str:
    data = _read("nyfed://sofr,effr?start=2024-01-02&end=2024-01-31")  # percent, business days
    return expect_series(data, names=["sofr", "effr"], freq="D", low=4, high=6, min_obs=15, fields=("label", "source", "units"))


def gsw_read() -> str:
    data = _read("gsw://SVENY02,SVENY10?start=2024-01-02&end=2024-01-31")  # the nominal curve (16 MB file), percent
    return expect_series(data, names=["sveny02", "sveny10"], freq="D", low=2, high=7, min_obs=15)


def ofr_read() -> str:
    data = _read("ofr://FSI,FNYR-SOFR-A?start=2024-01-02&end=2024-01-31")  # the FSI (an index around 0) and an STFM series
    msg = expect_series(data, freq="D", low=-10, high=40, min_obs=15, names=["fsi", "fnyr_sofr_a"])
    var = data.variables["fnyr_sofr_a"]
    expect(var.units.lower() == "percent" and var.vintage is not None, f"the STFM's metadata: units {var.units!r}, vintage {var.vintage!r}")
    return msg


def mof_read() -> str:
    data = _read("mof://jgb_10y?start=2024-01-04&end=2024-01-31")  # percent, Tokyo business days
    return expect_series(data, names=["jgb_10y"], freq="D", low=-1, high=4, min_obs=15)


def boj_read() -> str:
    data = _read("boj://FM08'FXERD01?start=2024-01-04&end=2024-01-31")  # yen per US dollar, 9:00 in Tokyo
    msg = expect_series(data, names=["fm08_fxerd01"], freq="D", low=100, high=200, min_obs=15, fields=("label", "source", "units"))
    expect(data.variables["fm08_fxerd01"].vintage is not None, "the Bank of Japan gave no LAST_UPDATE")
    return msg


def rates_catalogue() -> str:
    found = _search("rates", "secured overnight financing")
    expect_found(found, "sofr", "the rates group's search for 'secured overnight financing'")
    stfm = [n.code for n in _catalogue("rates").children("ofr/repo")]
    expect("ofr://REPO-DVP_AR_OO-P" in stfm, f"the OFR's repo dataset lists {len(stfm)} series, without REPO-DVP_AR_OO-P")
    boj = [n.code for n in _catalogue("rates").children("boj/FM01")]
    expect("boj://FM01'STRDCLUCON" in boj, f"the Bank of Japan's FM01 lists {boj[:5]}")
    return f"{len(found)} found for SOFR, {len(stfm)} OFR repo series, {len(boj)} in the BoJ's FM01"


# -- Emerging markets: the Banco Central do Brasil, the Banco Central de Reserva del Perú, the HKMA -----------------------


def bcb_read() -> str:
    data = _read("bcb://432,11?start=2024-01-02&end=2024-01-31")  # the Selic target (percent a year), Selic (percent a day)
    msg = expect_series(data, names=["s_432", "s_11"], freq="D", low=0, high=20, min_obs=15, fields=("label", "source"))
    target = data.frame["s_432"].dropna()
    expect(target.between(10, 13).all(), f"the Selic target in January 2024 is {sorted(set(target))}, expected 11.25 or 11.75")
    return msg


def bcb_long_read() -> str:
    data = _read("bcb://1?start=2005-01-01&end=2024-12-31")  # BRL per USD, daily: twenty years, ten a request
    msg = expect_series(data, names=["s_1"], freq="D", low=1, high=8, min_obs=4500)
    s = data.frame["s_1"].dropna()
    expect(str(s.index.min())[:4] == "2005" and str(s.index.max())[:4] == "2024", f"the span read is {s.index.min()} to {s.index.max()}")
    return msg


def bcrp_read() -> str:
    data = _read("bcrp://PD04637PD,PD04638PD?start=2024-01-02&end=2024-01-31")  # soles per US dollar, buying and selling
    return expect_series(data, names=["pd04637pd", "pd04638pd"], freq="D", low=3, high=5, min_obs=15, fields=("label", "source", "units"))


def hkma_read() -> str:
    data = _read("hkma://hibor_overnight,hibor_3m,efb_91d?start=2024-01-02&end=2024-01-31")  # percent a year
    return expect_series(data, names=["hibor_overnight", "hibor_3m", "efb_91d"], freq="D", low=0, high=10, min_obs=15,
                         fields=("label", "source", "units"))


def emerging_catalogue() -> str:
    sgs = _search("emerging", "ipca", source="bcb")
    expect_found(sgs, "433", "the SGS's search for 'ipca'")
    peru = _search("emerging", "tipo de cambio interbancario compra", source="bcrp")
    expect_found(peru, "PD04637PD", "BCRPData's metadata searched for 'tipo de cambio interbancario compra'")
    d = _catalogue("emerging").describe("bcb://24369")  # not in pymetrix's list: the SGS's OData service describes it
    expect(d.title and d.frequency == "Monthly", f"bcb://24369 is described as {d.title!r}, {d.frequency!r}")
    return f"{len(sgs)} SGS series for IPCA, {len(peru)} BCRPData series, bcb://24369: {d.title}"


CHECKS: list[Check] = [
    Check("fred", "FRED", "read fred://GDPC1 (2015Q1 to 2019Q4) through FRED's web service", fred_read, needs=FRED_KEY),
    Check("fred", "ALFRED", "read the vintage of 2020-01-30 (fred://GDPC1?vintage=) through FRED's web service",
          alfred_vintage, needs=FRED_KEY),
    Check("fred", "FRED", "read fred://GDPC1 by the anonymous download (no key; refused: skipped)", fred_read_anonymous),
    Check("fred", "ALFRED", "read the vintage of 2020-01-30 by the anonymous download (no key; refused: skipped)",
          alfred_vintage_anonymous),
    Check("fred", "FRED", "catalogue search finds UNRATE", fred_search, needs=FRED_KEY),
    Check("fred", "FRED", "catalogue describes UNRATE with its vintages", fred_describe, needs=FRED_KEY),
    Check("fred", "ALFRED", "read_vintages of GDPC1 on two days", alfred_vintages, needs=FRED_KEY),
    Check("worldbank", "World Bank", "read NY.GDP.MKTP.CD for USA and JPN, 2015-2020", worldbank_read),
    Check("worldbank", "World Bank", "catalogue search finds NY.GDP.MKTP.CD", worldbank_search),
    *SDMX_CHECKS,
    Check("dbnomics", "DBnomics", "read ECB/EXR/M.USD.EUR.SP00.A", dbnomics_read),
    Check("dbnomics", "DBnomics", "catalogue search and dimensions of ECB/EXR", dbnomics_search),
    Check("canada", "Statistics Canada", "read statcan://v41690973 (CPI, 2023)", statcan_read),
    Check("canada", "Bank of Canada", "read boc://FXUSDCAD (January 2024)", boc_read),
    Check("canada", "Bank of Canada", "read boc-rt://GDP?vintage=2009-06-30", boc_rt_read),
    Check("canada", "Statistics Canada", "read statcan-rt://GDP?vintage=2020-06-30", statcan_rt_read),
    Check("ecb", "ECB", "read ecb-rtd://Q.S0.S.G_GDPM_TO_C.E?vintage=2020-01-31", ecb_rtd_read),
    Check("bbk", "Bundesbank", "read bbk-rt://Q.DE.Y.A.AG1.CA010.A.I?vintage=2020-01-31", bbk_rt_read),
    Check("bbk", "Bundesbank", "read_vintages of bbk-rt://Q.DE.Y.A.AG1.CA010.A.I on two days", bbk_rt_vintages),
    Check("oecd", "OECD", "read oecd-rev://USA.Q.B1GQ_Q?vintage=2009-03-31", oecd_rev_read),
    Check("philly", "Philadelphia Fed", "read philly://ROUTPUT?vintage=2020Q1", philly_read),
    Check("philly", "Philadelphia Fed", "catalogue search finds ROUTPUT", philly_catalogue),
    Check("ons", "ONS", "read ons-rt://ABMI?vintage=2009-01-31", ons_rt_read),
    Check("ons", "ONS", "read ons-rt://UNEMPLOYMENT_RATE?vintage=2020-06-30", ons_rt_labour),
    Check("rates", "U.S. Treasury", "read treasury://par_2y,par_10y (January 2024)", treasury_read),
    Check("rates", "U.S. Treasury Fiscal Data", "read treasury://avg_rate_notes,avg_rate_bills (2024)", fiscaldata_read),
    Check("rates", "New York Fed", "read nyfed://sofr,effr (January 2024)", nyfed_read),
    Check("rates", "Federal Reserve Board", "read gsw://SVENY02,SVENY10 (January 2024)", gsw_read),
    Check("rates", "OFR", "read ofr://FSI,FNYR-SOFR-A (January 2024)", ofr_read),
    Check("rates", "Japan Ministry of Finance", "read mof://jgb_10y (January 2024)", mof_read),
    Check("rates", "Bank of Japan", "read boj://FM08'FXERD01 (January 2024)", boj_read),
    Check("rates", "Rates and markets", "catalogue search finds SOFR; the OFR and BoJ lists", rates_catalogue),
    Check("emerging", "Banco Central do Brasil", "read bcb://432,11 (January 2024)", bcb_read),
    Check("emerging", "Banco Central do Brasil", "read bcb://1 (2005 to 2024, ten years a request)", bcb_long_read),
    Check("emerging", "BCRP Peru", "read bcrp://PD04637PD,PD04638PD (January 2024)", bcrp_read),
    Check("emerging", "HKMA", "read hkma://hibor_overnight,hibor_3m,efb_91d (January 2024)", hkma_read),
    Check("emerging", "Emerging markets", "catalogue search finds IPCA and BCRPData's exchange rate", emerging_catalogue),
    Check("bis-sweep", "BIS", "every dataflow: its structure, a series with data (found by availability), its last "
          "observations read (bis_sweep.py)", bis_sweep),
    Check("replications", "FRED", "growth at risk: Adrian, Boyarchenko and Giannone's findings on FRED's GDP and NFCI",
          abg_growth_at_risk, needs=FRED_KEY),
    Check("replications", "FRED, Federal Reserve Board", "inflation at risk: Lopez-Salido and Loria's figure 2, with "
          "FRED's series and the GZ spread", lsl_inflation_at_risk, needs=FRED_KEY),
]

# which group covers each bundled connector (URI scheme), SDMX provider and catalogue (tests/test_live_checks.py)
COVERS = {
    "schemes": {"fred": "fred", "worldbank": "worldbank", "sdmx": "ecb", "dbnomics": "dbnomics", "statcan": "canada",
                "boc": "canada", "philly": "philly", "treasury": "rates", "nyfed": "rates", "gsw": "rates", "ofr": "rates",
                "mof": "rates", "boj": "rates", "bcb": "emerging", "bcrp": "emerging", "hkma": "emerging", "ecb-rtd": "ecb",
                "bbk-rt": "bbk", "oecd-rev": "oecd", "ons-rt": "ons", "boc-rt": "canada", "statcan-rt": "canada"},
    "catalogues": {"fred": "fred", "worldbank": "worldbank", "sdmx": "ecb", "dbnomics": "dbnomics", "philly": "philly",
                   "rates": "rates", "emerging": "emerging"},
}
