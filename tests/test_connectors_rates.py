"""Rates and markets (pymetrix.ext.rates and the ``rates`` catalogue of Data → Get data…): treasury://, nyfed://, gsw://,
ofr://, mof:// and boj://, read from recorded responses (tests/fixtures/connectors/rates: each service's own answer,
recorded on 2026-12-21 and cut to a few days or series), and the group's tree, search, descriptions and reads.
Nothing here uses the network."""

from __future__ import annotations

import json
import re
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix import catalogues as K
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.ext import connectors, rates

FIX = Path(__file__).parent / "fixtures" / "connectors" / "rates"


def _fiscal(url: str) -> bytes:
    if "debt_to_penny" in url:
        return (FIX / "fiscal_debt.json").read_bytes()
    if "avg_interest_rates" in url:
        return (FIX / "fiscal_avg_rates.json").read_bytes()
    return (FIX / "fiscal_auctions.json").read_bytes()


def _ofr(url: str) -> bytes:
    query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
    if "/series/multifull" in url:
        wanted = query["mnemonics"].split(",")
        recorded = {**json.loads((FIX / "ofr_multifull.json").read_bytes()), **json.loads((FIX / "ofr_multifull_daily.json").read_bytes())}
        return json.dumps({m: recorded[m] for m in wanted if m in recorded}).encode()
    if "/metadata/mnemonics" in url:
        return (FIX / "ofr_mnemonics_repo.json").read_bytes() if query.get("dataset") == "repo" else b"[]"
    if "/metadata/query" in url:
        return (FIX / "ofr_query.json").read_bytes() if query.get("mnemonic") == "REPO-DVP_AR_OO-P" else b"{}"
    raise AssertionError(url)


def _boj(url: str) -> bytes:
    query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
    if "/getMetadata" in url:  # FM01's recorded; the other databases answered empty
        return (FIX / "boj_meta_fm01.json").read_bytes() if query["db"] == "FM01" else b'{"STATUS": 200, "RESULTSET": []}'
    if query["db"] == "MD02":
        return (FIX / "boj_md02.json").read_bytes()
    if "NOPE" in query["code"]:  # as connectors._get reports the Bank's 400
        raise ConnectionError(f"HTTP 400 Bad Request: {(FIX / 'boj_error.json').read_text(encoding='utf-8')} ({url})")
    recorded = json.loads((FIX / "boj_fm01.json").read_bytes())
    wanted = query["code"].split(",")
    recorded["RESULTSET"] = [r for r in recorded["RESULTSET"] if r["SERIES_CODE"] in wanted]
    return json.dumps(recorded).encode()


ROUTES = [  # (a pattern in the URL, the answer): the first that matches answers
    ("type=daily_treasury_yield_curve&", "treasury_par.csv"), ("type=daily_treasury_real_yield_curve&", "treasury_real.csv"),
    ("type=daily_treasury_bill_rates&", "treasury_bill.csv"), ("type=daily_treasury_long_term_rate&", "treasury_lt.csv"),
    ("type=daily_treasury_real_long_term&", "treasury_real_lt.csv"), ("api.fiscaldata.treasury.gov", _fiscal),
    ("/rates/secured/sofr/", "nyfed_sofr.json"), ("/rates/unsecured/effr/", "nyfed_effr.json"),
    ("/rp/results/search.json", "nyfed_rp.json"), ("/soma/summary.json", "nyfed_soma.json"),
    ("feds200628.csv", "gsw_nominal.csv"), ("feds200805.csv", "gsw_tips.csv"),
    ("financial-stress-index/data/fsi.csv", "ofr_fsi.csv"), ("data.financialresearch.gov", _ofr),
    ("historical/jgbcme_all.csv", "mof_all.csv"), ("interest_rate/jgbcme.csv", "mof_current.csv"),
    ("stat-search.boj.or.jp/api", _boj),
]


@pytest.fixture
def net(monkeypatch, tmp_path):
    """Every request answered from a recorded response, and listed; a fresh cache for the catalogue."""
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    asked: list[str] = []

    def fetch(url: str) -> bytes:
        asked.append(url)
        for pattern, answer in ROUTES:
            if pattern in url:
                return answer(url) if callable(answer) else (FIX / answer).read_bytes()
        raise AssertionError(f"no recorded response for {url}")

    monkeypatch.setattr(rates, "_fetch", fetch)
    K.clear_cache()
    yield asked
    K.clear_cache()


# -- treasury:// ----------------------------------------------------------------------------------------------------------


def test_treasury_reads_the_par_curve_by_tenor_with_its_titles(net):
    data = Dataset.read("treasury://par_2y,par_10y,par_6w?start=2026-12-15&end=2026-12-18")
    assert data.names == ["par_2y", "par_10y", "par_6w"]
    assert list(data.frame.index.astype(str)) == ["2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"]
    assert data.frame.loc["2026-12-18", "par_10y"] == 4.98 and data.frame.loc["2026-12-18", "par_6w"] == 4.35  # 1.5 Month
    var = data.variables["par_10y"]
    assert var.label == "Treasury par yield curve rate, 10-year" and var.units == "percent" and var.source_key == "par_10y"
    assert "daily_treasury_yield_curve" in var.source and var.vintage is None  # Treasury states no release time
    assert "not subject to copyright" in data.meta.license
    assert "field_tdr_date_value=all" in net[0] and len(net) == 1  # every year in one request, cut here


def test_treasury_reads_whole_tables_and_every_kind_of_column(net):
    par = Dataset.read("treasury://par")
    assert par.names == [f"par_{t}" for t in rates.PAR_TENORS] and str(par.frame.index[0]) == "1990-01-02"
    assert np.isnan(par.frame["par_1m"].iloc[0]) and par.frame["par_3m"].iloc[0] == 7.83  # no 1-month bill in 1990
    bills = Dataset.read("treasury://bill_13w_coupon,bill_13w_discount,lt_composite,real_lt_average,real_10y?start=2026-12-01")
    assert bills.frame["bill_13w_coupon"].notna().all() and bills.variables["bill_13w_discount"].label.endswith("bank discount")
    assert bills.variables["real_lt_average"].units == "percent" and len(net) == 5  # one request per table (par's first)
    with pytest.raises(SpecificationError, match="has no 'par_15y'"):
        Dataset.read("treasury://par_15y")
    with pytest.raises(SpecificationError, match="no series 'gdp'"):
        Dataset.read("treasury://gdp")


def test_treasury_reads_fiscal_data_debt_average_rates_and_auctions(net):
    debt = Dataset.read("treasury://debt_total,debt_public?start=2026-12-01")
    assert debt.frame["debt_total"].iloc[-1] == pytest.approx(40_859_375_553_777.73) and debt.variables["debt_total"].units == "dollars"
    assert "Fiscal Data" in debt.meta.license and "page%5Bsize%5D=10000" in net[0]
    avg = Dataset.read("treasury://avg_rate_tips,avg_rate_marketable,avg_rate_notes")
    assert avg.frame.index.freqstr.startswith("M") and avg.frame.loc["2026-11", "avg_rate_tips"] == 1.243  # "(TIPS)": matched here
    assert "filter=" not in net[-1]  # every security asked for at once: the API's filters cannot hold "(TIPS)"
    auctions = Dataset.read("treasury://auction_10y_note?start=2026-06-01")
    assert auctions.frame["auction_10y_note"].dropna().iloc[-1] == 5.3 and "auction" in auctions.variables["auction_10y_note"].description
    asked = urllib.parse.unquote(net[-1])
    assert "original_security_term:eq:10-Year" in asked and "auction_date:gte:2026-06-01" in asked
    Dataset.read("treasury://auction_13w_bill?start=2026-06-01")
    assert "security_term:eq:13-Week" in urllib.parse.unquote(net[-1]) and "original_security_term" not in net[-1]  # reopened bills
    with pytest.raises(SpecificationError, match="different frequencies"):
        Dataset.read("treasury://par_10y,avg_rate_notes")
    with pytest.raises(SpecificationError, match="keeps no earlier releases"):
        Dataset.read("treasury://par_10y", vintage="2024-01-02")
    with pytest.raises(SpecificationError, match="keeps no earlier releases"):  # in the address too (it was ignored)
        Dataset.read("treasury://par_10y?vintage=2024-01-02")


def test_fiscal_data_is_read_page_after_page(net, monkeypatch):
    first = json.loads((FIX / "fiscal_debt.json").read_bytes())
    second = json.loads(json.dumps(first))
    first["data"], second["data"] = first["data"][:3], first["data"][3:]
    first["meta"]["total-pages"] = second["meta"]["total-pages"] = 2
    asked = []

    def fetch(url):
        asked.append(url)
        return json.dumps(second if "page%5Bnumber%5D=2" in url else first).encode()

    monkeypatch.setattr(rates, "_fetch", fetch)
    data = Dataset.read("treasury://debt_total")
    assert len(asked) == 2 and len(data.frame) == len(first["data"]) + len(second["data"])


# -- nyfed:// -------------------------------------------------------------------------------------------------------------


def test_nyfed_reads_reference_rates_their_detail_and_target_range(net):
    data = Dataset.read("nyfed://sofr,sofr_volume,sofr_p99?start=2026-12-14&end=2026-12-18")
    assert data.names == ["sofr", "sofr_volume", "sofr_p99"] and data.frame.loc["2026-12-18", "sofr"] == 4.18
    assert data.frame.loc["2026-12-18", "sofr_volume"] == 3266 and data.variables["sofr_volume"].units == "billions of dollars"
    assert "startDate=2026-12-14" in net[0] and len(net) == 1  # one request for the rate and its detail
    var = data.variables["sofr"]
    assert var.label.startswith("Secured Overnight Financing Rate") and "subject to the Terms of Use posted at newyorkfed.org" in var.source
    effr = Dataset.read("nyfed://effr,effr_target_low,effr_target_high?start=2026-12-14")
    assert (effr.frame["effr_target_high"] - effr.frame["effr_target_low"]).eq(0.25).all()


def test_nyfed_sums_operations_and_reads_soma_holdings_weekly(net):
    ops = Dataset.read("nyfed://rrp,repo?start=2026-12-16")
    assert ops.frame.loc["2026-12-18", "rrp"] == pytest.approx(0.468) and ops.frame.loc["2026-12-18", "repo"] == pytest.approx(1.002)
    assert str(ops.variables["rrp"].vintage.released) == "2026-12-18"  # the last operation's results
    soma = Dataset.read("nyfed://soma_total,soma_bills")
    assert soma.frame.index.freqstr == "W-WED" and soma.variables["soma_total"].units == "billions of dollars"
    assert 5_000 < soma.frame["soma_total"].iloc[-1] < 8_000
    with pytest.raises(SpecificationError, match="different frequencies"):
        Dataset.read("nyfed://sofr,soma_total")
    with pytest.raises(SpecificationError, match="no series 'libor'"):
        Dataset.read("nyfed://libor")


# -- gsw:// ---------------------------------------------------------------------------------------------------------------


def test_gsw_reads_the_boards_nominal_and_tips_curves_by_mnemonic(net):
    data = Dataset.read("gsw://SVENY10,sveny02,TIPSY10,BKEVEN10")
    assert data.names == ["sveny10", "sveny02", "tipsy10", "bkeven10"] and len(net) == 2  # both files, once each
    assert data.variables["sveny10"].label == "Nominal zero-coupon yield, 10-year (continuously compounded)"
    assert data.variables["bkeven10"].label.startswith("Inflation compensation (breakeven)")
    assert "Gürkaynak, Sack and Wright, 2010" in data.variables["tipsy10"].source and "public domain" in data.meta.license
    assert data.frame["sveny10"].dropna().index.max() == data.frame.index.max()
    with pytest.raises(SpecificationError, match="has no 'SVENY99'"):
        Dataset.read("gsw://SVENY99")


def test_gsw_leaves_out_the_files_holidays(net, monkeypatch):
    """The Board's files have a row with no values on holidays (1 January): left out, as boj:// and hkma:// do."""
    real = rates._gsw_table

    def with_holiday(which):
        frame = real(which).copy()
        day = frame.index[-1] + 1
        frame.loc[day] = np.nan
        return frame.sort_index()

    monkeypatch.setattr(rates, "_gsw_table", with_holiday)
    data = Dataset.read("gsw://SVENY10,SVENY02")
    assert data.frame.notna().any(axis=1).all()
    assert len(data.frame) == len(real("nominal").dropna(subset=["SVENY10", "SVENY02"], how="all"))


# -- ofr:// ---------------------------------------------------------------------------------------------------------------


def test_ofr_reads_the_stress_index_and_stfm_series_with_their_metadata(net):
    data = Dataset.read("ofr://FSI,FSI_CREDIT,REPO-DVP_AR_OO-P,FNYR-SOFR-A?start=2026-12-10")
    assert data.names == ["fsi", "fsi_credit", "repo_dvp_ar_oo_p", "fnyr_sofr_a"]
    var = data.variables["repo_dvp_ar_oo_p"]
    assert var.label.startswith("DVP Service Average Rate") and var.units == "Percent" and var.vintage is not None
    assert "Repo Markets" in var.source and "newyorkfed.org" in data.variables["fnyr_sofr_a"].source  # the series' own rights
    assert data.variables["fsi"].label == "OFR Financial Stress Index" and "start_date=2026-12-10" in net[-1]
    monthly = Dataset.read("ofr://MMF-MMF_TOT-M")
    assert monthly.frame.index.freqstr.startswith("M")
    with pytest.raises(SpecificationError, match="no series 'NOPE-X'"):
        Dataset.read("ofr://NOPE-X")
    with pytest.raises(SpecificationError, match="different frequencies"):
        Dataset.read("ofr://FSI,MMF-MMF_TOT-M")


# -- mof:// ---------------------------------------------------------------------------------------------------------------


def test_mof_reads_jgb_yields_from_the_historical_and_current_files(net):
    data = Dataset.read("mof://jgb_2y,jgb_10y,jgb_40y")
    assert data.names == ["jgb_2y", "jgb_10y", "jgb_40y"] and len(net) == 2
    assert str(data.frame.index[0]) == "1974-09-24" and np.isnan(data.frame["jgb_40y"].iloc[0])  # "-": no 40-year then
    assert str(data.frame.index[-1]).startswith("2026-12") and data.frame.loc["2026-12-01", "jgb_10y"] == 2.724  # this month's file
    assert "Public Data License" in data.meta.license
    curve = Dataset.read("mof://jgb?start=2026-12-01")
    assert len(curve.names) == len(rates.JGB_TENORS)
    with pytest.raises(SpecificationError, match="no series 'jgb_12y'"):
        Dataset.read("mof://jgb_12y")


# -- boj:// ---------------------------------------------------------------------------------------------------------------


def test_boj_reads_the_banks_series_with_its_credit_and_release(net):
    data = Dataset.read("boj://FM01'STRDCLUCON,FM01/STRDCLUCV")  # the Bank's notation, or a slash
    assert data.names == ["fm01_strdclucon", "fm01_strdclucv"] and len(net) == 1  # one request per database
    assert "code=STRDCLUCON,STRDCLUCV" in net[0] and "db=FM01" in net[0]
    days = data.frame.index.dayofweek
    assert (days < 5).all()  # the calendar days with no value (weekends) are left out
    var = data.variables["fm01_strdclucon"]
    assert var.label.startswith("Call Rate, Uncollateralized Overnight") and var.units == "percent per annum"
    assert str(var.vintage.released) == "2026-12-21" and rates.BOJ_CREDIT in var.source and rates.BOJ_CREDIT in data.meta.license
    money = Dataset.read("boj://MD02'MAM1NAM2M2MO")
    assert money.frame.index.freqstr.startswith("M") and money.variables["md02_mam1nam2m2mo"].units == "100 million yen"
    with pytest.raises(SpecificationError, match="refused FM01'NOPE"):
        Dataset.read("boj://FM01'NOPE")
    with pytest.raises(SpecificationError, match="not a Bank of Japan series"):
        Dataset.read("boj://STRDCLUCON")
    with pytest.raises(SpecificationError, match="different frequencies"):
        Dataset.read("boj://FM01'STRDCLUCON,MD02'MAM1NAM2M2MO")


def test_boj_follows_nextposition(net, monkeypatch):
    whole = json.loads((FIX / "boj_fm01.json").read_bytes())
    one = whole["RESULTSET"][0]
    first = {**whole, "NEXTPOSITION": 2, "RESULTSET": [{**one, "VALUES": {k: v[:6] for k, v in one["VALUES"].items()}}]}
    second = {**whole, "NEXTPOSITION": None, "RESULTSET": [{**one, "VALUES": {k: v[6:] for k, v in one["VALUES"].items()}}]}
    asked = []

    def fetch(url):
        asked.append(url)
        return json.dumps(second if "startPosition=2" in url else first).encode()

    monkeypatch.setattr(rates, "_fetch", fetch)
    data = Dataset.read("boj://FM01'STRDCLUCON")
    assert len(asked) == 2 and data.frame["fm01_strdclucon"].notna().sum() == sum(v is not None for v in one["VALUES"]["VALUES"])


# -- the Rates and markets group in Get data ------------------------------------------------------------------------------


def test_the_six_week_bill_includes_the_42_day_cash_management_bills(net, monkeypatch):
    """Before February 2025 Fiscal Data files the six-week bill as a 42-day cash management bill: the history was missing."""
    def fetch(url: str) -> bytes:
        net.append(url)
        asked = urllib.parse.unquote(url)
        if "42-Day" in asked:
            assert "cash_management_bill_cmb:eq:Yes" in asked
            floors.append(re.search(r"auction_date:gte:([\d-]+)", asked).group(1))
            rows = [{"auction_date": "2024-12-17", "high_investment_rate": "4.301"}]
        else:
            assert "-Week" in asked and "cash_management_bill_cmb:eq:No" in asked
            rows = [{"auction_date": "2025-02-18", "high_investment_rate": "4.299"}]
        return json.dumps({"data": rows, "meta": {"total-pages": 1}}).encode()

    floors: list[str] = []
    monkeypatch.setattr(rates, "_fetch", fetch)
    data = Dataset.read("treasury://auction_6w_bill")
    assert floors == ["2022-10-01"]  # the irregular 42-day bills before the regular six-week bill are left out
    Dataset.read("treasury://auction_6w_bill?start=2024-01-01")
    assert floors[-1] == "2024-01-01"
    assert [str(p) for p in data.frame.index] == ["2024-12-17", "2025-02-18"]
    assert data.frame["auction_6w_bill"].tolist() == [4.301, 4.299]
    assert "From October 2022 to 18 February 2025, the 42-day cash management bills" in data.variables["auction_6w_bill"].description
    Dataset.read("treasury://auction_13w_bill")
    assert "42-Day" not in urllib.parse.unquote(net[-1])


def test_the_long_term_tables_extrapolation_factor_is_not_a_percentage(net):
    data = Dataset.read("treasury://lt")
    factor = [n for n in data.names if "extrapolation" in n]
    assert factor and data.variables[factor[0]].units == "factor"
    assert data.variables["lt_composite"].units == "percent"


def test_boj_dates_fiscal_years_and_fiscal_halves():
    """ANNUAL(MAR) (the Tankan's fiscal years) failed with pandas' IncompatibleFrequency; SEMIANNUAL(SEP) halves
    (April to September, October to March) were dated a quarter early, as calendar halves."""
    assert rates._boj_freq("ANNUAL(MAR)") == "Y-MAR" and rates._boj_freq("SEMIANNUAL(SEP)") == "2Q-SEP"
    year = rates._boj_period("2023", "Y-MAR")
    assert year.start_time == pd.Timestamp("2023-04-01") and year.end_time.date() == pd.Timestamp("2024-03-31").date()
    assert [str(rates._boj_period(p, "2Q-SEP")) for p in ("202401", "202402")] == ["2024Q2", "2024Q4"]
    assert [str(rates._boj_period(p, "2Q")) for p in ("202401", "202402")] == ["2024Q1", "2024Q3"]
    assert str(rates._boj_period("2023", "Y")) == "2023"


def test_a_boj_fiscal_year_series_says_how_its_years_are_labelled(net, monkeypatch):
    """The Tankan's ANNUAL(MAR) years are pandas' Y-MAR, labelled by the year they end: the note says FY2023 is 2024."""
    def fetch(url: str) -> bytes:
        net.append(url)
        return json.dumps({"STATUS": 200, "NEXTPOSITION": None, "RESULTSET": [{
            "SERIES_CODE": "TK99G0000102CFY00000", "NAME_OF_TIME_SERIES": "Tankan, fiscal year", "UNIT": "percent",
            "FREQUENCY": "ANNUAL(MAR)", "CATEGORY": "Tankan", "LAST_UPDATE": 20261215,
            "VALUES": {"SURVEY_DATES": [2022, 2023], "VALUES": [1.5, 2.0]}}]}).encode()

    monkeypatch.setattr(rates, "_fetch", fetch)
    data = Dataset.read("boj://CO'TK99G0000102CFY00000")
    assert [str(p) for p in data.frame.index] == ["2023", "2024"] and data.frame.index.freqstr == "Y-MAR"
    note = data.variables[data.names[0]].description
    assert "FY2023 (April 2023 to March 2024) appears as 2024" in note
    assert rates._boj_fiscal_note("Y") == rates._boj_fiscal_note("D") == ""  # calendar years and other series: none


def test_an_unknown_ofr_mnemonic_is_a_specification_error(net, monkeypatch):
    def refuse(url: str) -> bytes:
        raise ConnectionError(f"HTTP 400 Bad Request: Invalid mnemonic ({url})")

    monkeypatch.setattr(rates, "_fetch", refuse)
    with pytest.raises(SpecificationError, match="the OFR has no series among NOPE-NOPE"):
        Dataset.read("ofr://NOPE-NOPE")


def test_a_gzipped_error_body_is_read(monkeypatch):
    """The Bank of Japan gzips its error answers whatever it is asked: the message was raw gzip bytes."""
    import gzip
    import io
    import urllib.error

    body = gzip.compress(b'{"STATUS":400,"MESSAGE":"Nonexistent series code"}')

    def opener(request, *args, **kwargs):
        raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {"Content-Encoding": "gzip"}, io.BytesIO(body))

    monkeypatch.setattr(connectors, "open_web", opener)
    with pytest.raises(ConnectionError, match="HTTP 400 Bad Request: Nonexistent series code"):
        connectors._get("https://www.stat-search.boj.or.jp/api/v1/getDataCode?db=FM01&code=NOPE")


def test_the_group_lists_every_source_without_asking_the_network(net):
    cat = K.catalogue("rates")
    assert [n.key for n in cat.children()] == list(cat.SOURCES)
    par = cat.children("treasury/par")
    assert [n.code for n in par][:3] == ["treasury://par_1m", "treasury://par_6w", "treasury://par_2m"]
    assert all(n.kind == "series" and n.info.scheme == "treasury" for n in par)
    ecb = cat.children("ecb")
    assert ecb[0].code == "sdmx://ECB/EST/B.EU000A2X2A25.WT" and ecb[0].info.scheme == "sdmx"
    assert [n.code for n in cat.children("boc")][:2] == ["boc://V39079", "boc://AVG.INTWO"]
    assert {n.key for n in cat.children("gsw")} >= {"gsw/SVENY", "gsw/TIPSY", "gsw/BKEVEN"}
    found = cat.search("secured overnight financing")
    assert found.items[0].address == "nyfed://sofr" and not net  # pymetrix's own list: no request
    assert {d.scheme for d in cat.search("10-year").items} >= {"treasury", "gsw", "mof", "sdmx", "boc"}
    assert all(d.scheme == "mof" for d in cat.search("10-year", {"source": "mof"}).items)
    with pytest.raises(NotFoundError):
        cat.children("nowhere")


def test_the_group_lists_the_ofr_and_boj_series_from_their_apis(net):
    cat = K.catalogue("rates")
    repo = cat.children("ofr/repo")
    assert repo[0].code == "ofr://REPO-DVP_AR_G30-P" and repo[0].info.title.startswith("DVP Service Average Rate")
    fm01 = cat.children("boj/FM01")
    assert [n.code for n in fm01][:2] == ["boj://FM01'STRDCLUCON", "boj://FM01'STRDCLUCONH"]
    assert fm01[0].info.start == "1998-01-05" and fm01[0].info.frequency == "Daily"
    asked = len(net)
    cat.children("boj/FM01")
    assert len(net) == asked  # kept: not asked again
    assert cat.search("call rate", {"source": "boj"}).items[0].code == "FM01'STRDCLUCON"
    assert cat.search("overnight", {"source": "ofr"}).items
    d = cat.describe("ofr://REPO-DVP_AR_OO-P")
    assert d.frequency == "Daily" and d.start == "2018-05-07" and "no copyright" in d.licence
    assert cat.describe("boj://FM01'STRDCLUCON").units == "percent per annum"
    assert cat.describe("treasury://par_10y").licence == rates.TREASURY_TERMS
    assert cat.describe("sdmx://ECB/EST/B.EU000A2X2A25.WT").title.startswith("Euro short-term rate")
    with pytest.raises(SpecificationError, match="whole address"):
        cat.describe("par_10y")
    with pytest.raises(NotFoundError):
        cat.describe("treasury://nope")


def test_series_chosen_from_the_group_are_read_by_their_own_connectors(net):
    cat = K.catalogue("rates")
    chosen = [(cat.describe("treasury://par_10y"), "par_10y"), (cat.describe("treasury://par_2y"), "two"),
              (cat.describe("boc://AVG.INTWO"), "corra"), (cat.describe("sdmx://ECB/EST/B.EU000A2X2A25.WT"), "estr"),
              (cat.describe("nyfed://sofr"), "sofr")]
    plans = K.read_calls(chosen, "rates", catalogue_of=lambda s: K.catalogues()[s])  # as the dialog asks (a KeyError for treasury)
    codes = [p.code() for p in plans]
    assert codes[0] == "rates = Dataset.read('treasury://par_10y,par_2y', vintage='latest', names={'par_2y': 'two'})"
    assert codes[1] == "rates_2 = Dataset.read('boc://AVG.INTWO', vintage='latest', names={'AVG.INTWO': 'corra'})"  # Valet names it avg.intwo
    assert "sdmx://ECB/EST/B.EU000A2X2A25.WT" in codes[2] and "nyfed://sofr', vintage='latest')" in codes[3]
    data = Dataset.read(plans[0].address, names=dict(plans[0].names))
    assert data.names == ["par_10y", "two"]


# -- the recorded responses -----------------------------------------------------------------------------------------------


def test_the_recorded_responses_are_small_and_hold_no_contact_details():
    by_source: dict[str, int] = {}
    for path in FIX.iterdir():
        by_source[path.name.split("_")[0]] = by_source.get(path.name.split("_")[0], 0) + path.stat().st_size
        text = path.read_bytes().decode("utf-8", "replace")
        assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z.]{2,}", text), path.name
    assert all(size < 150_000 for size in by_source.values()), by_source
