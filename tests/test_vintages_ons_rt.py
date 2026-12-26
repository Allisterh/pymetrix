"""The ONS's revisions triangles (ons-rt://): the latest edition found from the dataset's page, its workbook's
triangle turned into vintages (a row per month published, dated the last day of that month) in each of the layouts the
ONS uses, read_vintages' table shaped as ALFRED's, the cache, and one vintage through Dataset.read. Never the network:
the answers are the ONS's, recorded on 21 December 2026 (the latest editions then: of 30 September 2026 for the
national accounts and the balance of payments, of 11 December for monthly GDP and production, of November and August
for business investment, migration and earnings), the workbooks cut to a few vintages and periods, the pages to the
fields read."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, connectors
from pymetrix.errors import SpecificationError
from pymetrix.ext import ons_rt
from pymetrix.vintages import VintageError, clear_vintage_cache, read_vintages, vintage_cache_info

pytest.importorskip("openpyxl")  # the workbooks are read with it (pymetrix[excel])

FIX = Path(__file__).parent / "fixtures" / "connectors"
ABMI_EDITION = "/economy/grossdomesticproductgdp/datasets/revisionstrianglesforukgdpabmi/quarter2aprtojune2026quarterlynationalaccounts"
MGDP_EDITION = "/economy/grossdomesticproductgdp/datasets/revisionstrianglesformonthlygdp/current"
ABMI_ZIP = (FIX / "ons_rt_abmi.zip").read_bytes()
MGDP_ZIP = (FIX / "ons_rt_mgdp.zip").read_bytes()
ABMI_FILE = f"{ons_rt.SITE}/file?uri={ABMI_EDITION}/abmi.zip"
IOP_EDITION = ons_rt.TRIANGLES["IOP"].dataset + "/current"
IOP_FILE = f"{ons_rt.SITE}/file?uri={IOP_EDITION}/iopiom2610.zip"
ANSWERS = {
    ons_rt.PAGE.format(dataset=ons_rt.TRIANGLES["ABMI"].dataset) + "/data": (FIX / "ons_rt_abmi_page.json").read_bytes(),
    ons_rt.SITE + ABMI_EDITION + "/data": (FIX / "ons_rt_abmi_edition.json").read_bytes(),
    ABMI_FILE: ABMI_ZIP,
    ons_rt.PAGE.format(dataset=ons_rt.TRIANGLES["MGDP"].dataset) + "/data": (FIX / "ons_rt_mgdp_page.json").read_bytes(),
    ons_rt.SITE + MGDP_EDITION + "/data": (FIX / "ons_rt_mgdp_edition.json").read_bytes(),
    f"{ons_rt.SITE}/file?uri={MGDP_EDITION}/mgdprevisiontriangles20261208.zip": MGDP_ZIP,
    ons_rt.PAGE.format(dataset=ons_rt.TRIANGLES["IOP"].dataset) + "/data": (FIX / "ons_rt_iop_page.json").read_bytes(),
    ons_rt.SITE + IOP_EDITION + "/data": (FIX / "ons_rt_iop_edition.json").read_bytes(),
    IOP_FILE: (FIX / "ons_rt_iop.zip").read_bytes(),
}


@pytest.fixture()
def ons(monkeypatch, tmp_path):
    """The ONS's answers from the recorded files; the URLs asked for."""
    from pymetrix.ext import connectors as ext

    asked: list[str] = []

    def fake(url: str, headers=None) -> bytes:
        asked.append(url)
        if url in ANSWERS:
            return ANSWERS[url]
        raise ConnectionError(f"HTTP 404 Not Found ({url})")

    monkeypatch.setattr(ext, "_get", fake)
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    ons_rt._RECENT.clear()  # no edition's file kept from another test
    yield asked
    connectors.configure_cache(enabled=True)


def _cell(frame, period, day):
    return frame.loc[pd.Period(period), pd.Timestamp(day)]


# -- the workbooks as vintages ------------------------------------------------------------------------------------------

def test_each_row_of_the_quarterly_triangle_is_a_vintage_dated_the_last_day_of_its_month():
    table = ons_rt.triangle_table(ons_rt.parse_triangle(ABMI_ZIP, "ABMI"), "ABMI", fetched="2027-01-15")
    assert list(table.index.astype(str)) == ["1992Q1", "2008Q3", "2008Q4", "2026Q2"]
    # the summary rows (Month 2 estimate, Value 3 years later, Latest Estimate) are not vintages; Apr-92 has no value
    assert list(table.columns.strftime("%Y-%m-%d")) == ["1992-05-31", "2008-12-31", "2009-01-31", "2009-02-28", "2009-03-31",
                                                         "2026-08-31", "2026-09-30"]
    assert _cell(table, "1992Q1", "1992-05-31") == -0.6 and np.isnan(_cell(table, "2008Q4", "2008-12-31"))
    # 2008Q4: first published in January 2009 (the preliminary estimate), -1.5%; -2.1% by 2026
    assert _cell(table, "2008Q4", "2009-01-31") == -1.5 and _cell(table, "2008Q4", "2009-03-31") == -1.6
    assert _cell(table, "2008Q4", "2026-09-30") == -2.1 and _cell(table, "2026Q2", "2026-08-31") == 0.4


def test_the_annual_and_monthly_triangles():
    annual = ons_rt.triangle_table(ons_rt.parse_triangle(ABMI_ZIP, "ABMI_ANNUAL"), "ABMI_ANNUAL")
    assert list(annual.index.astype(str)) == ["1993", "2008", "2025"] and _cell(annual, "1993", "1994-01-31") == 2.1
    assert _cell(annual, "2008", "2026-09-30") == 0.0 and _cell(annual, "2025", "2026-09-30") == 1.2
    monthly = ons_rt.triangle_table(ons_rt.parse_triangle(MGDP_ZIP, "MGDP"), "MGDP", fetched="2026-12-21")
    assert list(monthly.columns.strftime("%Y-%m-%d")) == ["2018-07-31", "2018-08-31", "2026-11-30", "2026-12-21"]
    assert _cell(monthly, "1997-02", "2018-07-31") == 1.2 and _cell(monthly, "1997-02", "2026-11-30") == 0.3
    assert np.isnan(_cell(monthly, "2026-10", "2026-11-30")) and _cell(monthly, "2026-10", "2026-12-21") == 0.0
    three = ons_rt.triangle_table(ons_rt.parse_triangle(MGDP_ZIP, "MGDP_3M"), "MGDP_3M")
    assert _cell(three, "2018-05", "2018-07-31") == 0.2 and _cell(three, "2018-05", "2018-08-31") == 0.1


@pytest.mark.parametrize("label, month", [("Sep-26", "2026-09"), ("Apr-92", "1992-04"), ("2018 Jul", "2018-07"),
                                          ("Jul 2018", "2018-07"), ("Latest Estimate", None), ("Month 2 estimate", None),
                                          ("First Estimate [note 1]", None)])
def test_a_vintage_is_named_by_the_month_it_was_published(label, month):
    found = ons_rt.vintage_label(label)
    assert (str(found) if found is not None else None) == month


def test_this_months_vintage_read_before_the_months_end_is_dated_the_day_it_was_read():
    assert ons_rt.vintage_date(pd.Period("2026-12"), fetched="2026-12-21") == pd.Timestamp("2026-12-21")
    assert ons_rt.vintage_date(pd.Period("2026-11"), fetched="2026-12-21") == pd.Timestamp("2026-11-30")


def test_a_workbook_given_directly_and_edition_files_that_are_not_read():
    with zipfile.ZipFile(io.BytesIO(ABMI_ZIP)) as z:
        book = z.read("ABMI - Quarterly GDP at Market Prices.xlsx")
    assert ons_rt.parse_triangle(book, "ABMI") == ons_rt.parse_triangle(ABMI_ZIP, "ABMI")
    with pytest.raises(SpecificationError, match="not a zip file or an xlsx workbook"):
        ons_rt.parse_triangle(b"\xd0\xcf\x11\xe0 an old .xls", "ABMI")
    with pytest.raises(SpecificationError, match="0 workbooks named with '\\(m on m\\)'"):
        ons_rt.parse_triangle(ABMI_ZIP, "MGDP")
    with pytest.raises(SpecificationError, match="no sheet 'estimate'"):
        ons_rt.parse_triangle(book, "MGDP")


@pytest.mark.parametrize("given, name", [("ons-rt://abmi", "ABMI"), ("ons-rt://ABMI/", "ABMI"),
                                         ("ons-rt://abmi-annual", "ABMI_ANNUAL"), ("ons-rt://MGDP_3M", "MGDP_3M")])
def test_an_address_names_a_triangle(given, name):
    assert ons_rt.address(given)[0] == name


@pytest.mark.parametrize("given", ["ons-rt://IHYQ", "ons-rt://", "ons-rt://CONSTRUCTION_ORDERS", "oecd-rev://USA.Q.B1GQ_Q"])
def test_an_address_that_is_not_a_triangle_is_refused(given):
    with pytest.raises(SpecificationError):
        ons_rt.address(given)


def _table(name, fixture, fetched="2026-12-21"):
    return ons_rt.triangle_table(ons_rt.parse_triangle((FIX / fixture).read_bytes(), name), name, fetched=fetched)


def test_the_expenditure_components_share_a_zip_and_inventories_are_a_level():
    abjr, cafu = _table("ABJR", "ons_rt_expenditure.zip"), _table("CAFU", "ons_rt_expenditure.zip")
    assert _cell(abjr, "2008Q4", "2009-02-28") == -0.7 and _cell(abjr, "2008Q4", "2026-09-30") == -2.5
    assert _cell(cafu, "2008Q4", "2009-02-28") == -2599.0 and _cell(cafu, "2026Q2", "2026-09-30") == -4103.0
    assert ons_rt.TRIANGLES["CAFU"].units.startswith("£ million") and ons_rt.TRIANGLES["ABJR"].units.startswith("percent")


def test_monthly_triangles_with_dates_for_names_and_a_column_before_them():
    iop = _table("IOP", "ons_rt_iop.zip")  # its labels are in the second column, its periods and vintages dates
    assert list(iop.index.astype(str)) == ["2008-11", "2008-12", "2026-10"]
    assert list(iop.columns.strftime("%Y-%m-%d")) == ["2009-01-31", "2009-02-28", "2026-12-21"]
    assert _cell(iop, "2008-11", "2009-01-31") == -2.3 and _cell(iop, "2008-12", "2009-02-28") == -1.7
    assert _cell(_table("IOP_3M", "ons_rt_iop.zip"), "2008-12", "2009-02-28") == -4.5


def test_earnings_one_sheet_a_measure():
    total, regular = _table("AWE_TOTAL", "ons_rt_awe.xlsx"), _table("AWE_REGULAR", "ons_rt_awe.xlsx")
    assert list(total.columns.strftime("%Y-%m-%d")) == ["2020-03-31", "2020-04-30", "2026-08-31"]
    assert round(_cell(total, "2020-01", "2020-03-31"), 6) == 3.090008 and round(_cell(regular, "2020-01", "2020-03-31"), 6) == 3.054147
    assert np.isnan(_cell(total, "2020-02", "2020-03-31")) and round(_cell(total, "2026-06", "2026-08-31"), 6) == 4.134101


def test_business_investment_reads_the_triangle_after_the_summary_and_skips_marks():
    bi = _table("KG7P", "ons_rt_bi.xlsx")  # Table 1 summarises; Table 2 is the triangle, its first row all "[x]"
    assert list(bi.columns.strftime("%Y-%m-%d")) == ["2009-03-31", "2026-11-30"]
    assert _cell(bi, "1998Q1", "2009-03-31") == 6.8 and _cell(bi, "2008Q4", "2009-03-31") == -1.5
    assert np.isnan(_cell(bi, "2026Q3", "2009-03-31")) and _cell(bi, "2026Q3", "2026-11-30") == 0.4


def test_the_balance_of_payments_by_quarter_published_and_the_workbook_named():
    balance, credits = _table("CA_BALANCE", "ons_rt_bop.zip"), _table("CA_CREDITS", "ons_rt_bop.zip")
    assert list(balance.columns.strftime("%Y-%m-%d")) == ["1996-06-30", "2008-12-31", "2026-09-30"]  # 1996 June, ...
    assert _cell(balance, "1996Q1", "1996-06-30") == -1068.0 and _cell(balance, "2026Q2", "2026-09-30") == -19932.0
    assert _cell(credits, "1996Q1", "1996-06-30") == 78603.0 and ons_rt.TRIANGLES["CA_BALANCE"].units == "£ million, current prices"


def test_migration_by_year_ending_with_its_marks():
    flows = _table("MIGRATION_IN", "ons_rt_migration.xlsx")  # YE Jun 21 is 2021Q2; YE Sep 25 P R is 2025Q3
    assert list(flows.columns.strftime("%Y-%m-%d")) == ["2022-05-31", "2025-11-30", "2026-11-30"]
    assert _cell(flows, "2021Q2", "2022-05-31") == 573000.0 and _cell(flows, "2021Q2", "2026-11-30") == 818000.0
    assert _cell(flows, "2025Q3", "2026-11-30") == 881000.0 and np.isnan(_cell(flows, "2025Q3", "2025-11-30"))
    assert _cell(_table("MIGRATION_NET", "ons_rt_migration.xlsx"), "2026Q2", "2026-11-30") == 77000.0


def test_every_triangle_names_a_dataset_a_sheet_and_units():
    assert len(ons_rt.TRIANGLES) == 57
    for name, tri in ons_rt.TRIANGLES.items():
        assert tri.dataset.startswith("/") and "/datasets/" in tri.dataset and tri.sheet and tri.units and tri.freq in "QYM", name


# -- read_vintages ------------------------------------------------------------------------------------------------------

def test_read_vintages_finds_the_latest_edition_and_gives_alfreds_table(ons):
    table = read_vintages("ons-rt://ABMI")
    assert ons[:3] == [ons_rt.PAGE.format(dataset=ons_rt.TRIANGLES["ABMI"].dataset) + "/data",
                       ons_rt.SITE + ABMI_EDITION + "/data", ABMI_FILE]
    pd.testing.assert_frame_equal(table.values, read_vintages("ons-rt://ABMI", cache=False).values)
    assert table.variable == "abmi" and table.units.startswith("percent change on the previous quarter")
    assert "Open Government Licence" in table.license and "edition Quarter 2 (Apr to June) 2026" in table.source
    assert "every vintage, published 1992-05 to 2026-09" in table.source
    assert table.first_release()[pd.Period("2008Q4")] == -1.5
    assert table.as_of("2009-01-30")[pd.Period("2008Q3")] == -0.6 and np.isnan(table.as_of("2009-01-30")[pd.Period("2008Q4")])


def test_chosen_days_and_periods(ons):
    table = read_vintages("ons-rt://ABMI", vintages=["2009-02-28", "1990-01-01"], start="2008Q3", end="2008Q4")
    assert list(table.values.columns) == [pd.Timestamp("1990-01-01"), pd.Timestamp("2009-02-28")]
    assert table.values.iloc[:, 0].isna().all()  # before the first vintage
    assert list(table.values.iloc[:, 1]) == [-0.7, -1.5] and "vintages in force on" in table.source


def test_read_vintages_takes_the_vintage_and_the_span_from_the_address(ons):
    """?vintage=, ?start= and ?end= were ignored by read_vintages (Dataset.read honours them); now they are the
    arguments of the same names, which must agree when given both ways."""
    given = read_vintages("ons-rt://ABMI?vintage=2009-02-28&start=2008Q3&end=2008Q4")
    same = read_vintages("ons-rt://ABMI", vintages=["2009-02-28"], start="2008Q3", end="2008Q4")
    pd.testing.assert_frame_equal(given.values, same.values)
    assert list(given.values.columns) == [pd.Timestamp("2009-02-28")]
    with pytest.raises(SpecificationError, match="differently"):
        read_vintages("ons-rt://ABMI?vintage=2009-02-28", vintages=["2010-01-31"])


def test_a_vintage_that_is_not_a_day_is_a_specification_error(ons):
    for read in (lambda: Dataset.read("ons-rt://ABMI?vintage=notadate"), lambda: read_vintages("ons-rt://ABMI?vintage=notadate"),
                 lambda: read_vintages("ons-rt://ABMI", vintages=["notadate"])):
        with pytest.raises(SpecificationError, match="'notadate' is not a day"):
            read()


def test_meta_vintage_records_the_day_asked_so_a_replay_asks_for_it_again(ons):
    """The edition found is "resolved"; "date" is the day asked, so reading again with it gives the same vintage
    after a later edition has been dated."""
    then = Dataset.read("ons-rt://ABMI?vintage=2009-02-15")
    assert then.meta.vintage == {"policy": "as_of", "date": "2009-02-15", "resolved": "2009-01-31"}
    again = Dataset.read("ons-rt://ABMI", vintage=then.meta.vintage["date"])
    pd.testing.assert_frame_equal(then.frame, again.frame)


def test_the_cache_keeps_the_vintages_and_the_edition_for_a_day(ons):
    read_vintages("ons-rt://MGDP")
    again = read_vintages("ons-rt://MGDP", vintages=["2018-08-31"])
    assert len(ons) == 3 and "cached copy of the ONS's workbook" in again.cached and "edition Current" in again.source
    info = vintage_cache_info()
    assert list(info["series"]) == ["ons-rt://MGDP"] and not info["final"].iloc[0]
    read_vintages("ons-rt://MGDP", refresh=True)
    assert len(ons) == 6
    assert clear_vintage_cache(series="ons-rt://MGDP") == 1


def test_triangles_of_one_dataset_fetch_its_edition_once(ons):
    tables = read_vintages(["ons-rt://IOP", "ons-rt://IOP_3M"])
    assert list(tables) == ["iop", "iop_3m"] and ons.count(IOP_FILE) == 1
    assert tables["iop_3m"].as_of("2009-02-28")[pd.Period("2008-12")] == -4.5
    read_vintages("ons-rt://IOP", refresh=True)  # asked afresh: the file too
    assert ons.count(IOP_FILE) == 2


def test_the_ons_not_answering_is_a_vintage_error(ons, monkeypatch):
    from pymetrix.ext import connectors as ext

    def refuse(url, headers=None):
        raise ConnectionError("HTTP 503 Service Unavailable")

    monkeypatch.setattr(ext, "_get", refuse)
    with pytest.raises(VintageError, match="503"):
        read_vintages("ons-rt://ABMI", cache=False)


def test_a_list_mixes_the_triangles_without_a_fred_key(ons):
    assert list(read_vintages(["ons-rt://ABMI", "ons-rt://ABMI_ANNUAL"])) == ["abmi", "abmi_annual"]


# -- Dataset.read ---------------------------------------------------------------------------------------------------------

def test_dataset_read_gives_the_latest_vintage_or_the_one_in_force_on_a_day(ons):
    latest = Dataset.read("ons-rt://ABMI")
    var = latest.variables["abmi"]
    assert var.label.startswith("UK GDP at market prices") and var.units.startswith("percent change")
    assert var.extra["ons_vintage"] == "2026-09" and "the latest" in var.source and "Open Government" in latest.meta.license
    assert var.source.endswith(latest.meta.license)  # the terms in the source line too
    assert str(var.vintage.released) == "2026-09-30"
    then = Dataset.read("ons-rt://ABMI?vintage=2009-01-31")
    assert then.variables["abmi"].extra["ons_vintage"] == "2009-01" and then.meta.vintage == {"policy": "as_of", "date": "2009-01-31", "resolved": "2009-01-31"}
    assert then.frame["abmi"].dropna().to_dict() == {pd.Period("1992Q1"): 0.1, pd.Period("2008Q3"): -0.6, pd.Period("2008Q4"): -1.5}
    same = Dataset.read("ons-rt://ABMI", vintage="2009-01-31")
    pd.testing.assert_frame_equal(then.frame, same.frame)


def test_a_day_before_the_first_vintage_or_two_days_are_refused(ons):
    with pytest.raises(SpecificationError, match="first vintage"):
        Dataset.read("ons-rt://MGDP?vintage=2018-01-01")
    with pytest.raises(SpecificationError, match="two different vintages"):
        Dataset.read("ons-rt://ABMI?vintage=2009-01-31", vintage="2010-01-01")


# -- a project that reads them, opened where the ONS cannot be reached ------------------------------------------------

def _uk_project(path):
    from pymetrix.commands import AnalyseRevisions, FitEquation, ReadVintages, Session, save_project

    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    s.run(ReadVintages("ons-rt://ABMI", name="v"))
    s.run(FitEquation("c ~ y", name="fit"))
    s.run(AnalyseRevisions("v", releases=2, name="rev"))
    return s, save_project(s, path)


def _offline(monkeypatch, tmp_path):
    """No ONS (every request refused) and a fresh PYMETRIX_HOME (no cached answer)."""
    from pymetrix.ext import connectors as ext

    def offline(url: str, headers=None) -> bytes:
        raise ConnectionError(f"could not reach www.ons.gov.uk: offline ({url})")

    monkeypatch.setattr(ext, "_get", offline)
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "fresh"))
    clear_vintage_cache()
    ons_rt._RECENT.clear()


def test_a_project_keeps_the_vintages_it_read_and_opens_them_offline(ons, monkeypatch, tmp_path):
    """A project keeps a copy of the vintages a step read (vintages/<sha>.json), so opening restores them, exactly,
    without the ONS: offline, with no cached answer, every result is there and nothing waits."""
    import json
    import zipfile

    from pymetrix.commands import load_project, save_project
    from pymetrix.testing import fingerprint

    s, path = _uk_project(tmp_path / "uk.pymx")
    with zipfile.ZipFile(path) as z:
        kept = json.loads(z.read("manifest.json"))["vintage_reads"]
        step = next(e for e in json.loads(z.read("commands.json")) if e.get("outputs") == ["v"])
    assert list(kept) == [step["vintages"]] and kept[step["vintages"]].startswith("vintages/")

    _offline(monkeypatch, tmp_path)
    opened = load_project(path, trust=True)
    assert opened.pending() == {}
    assert fingerprint(opened["v"]) == fingerprint(s["v"])
    pd.testing.assert_frame_equal(opened["v"].values, s["v"].values, check_exact=True)
    assert (opened["v"].source, opened["v"].retrieved) == (s["v"].source, s["v"].retrieved)
    assert fingerprint(opened["rev"]) == fingerprint(s["rev"])
    np.testing.assert_array_equal(opened["fit"].params.values, s["fit"].params.values)

    again = save_project(opened, tmp_path / "again.pymx")  # saved again, still offline: the copy is kept
    with zipfile.ZipFile(again) as z:
        assert json.loads(z.read("manifest.json"))["vintage_reads"] == kept
    assert fingerprint(load_project(again, trust=True)["v"]) == fingerprint(s["v"])


def test_a_project_opens_the_vintages_as_read_not_as_revised_since(ons, monkeypatch, tmp_path):
    """Whatever the ONS publishes after the project is saved, opening gives the vintages as the project read them (its
    results are reproduced): it does not ask the ONS at all."""
    from pymetrix.commands import load_project
    from pymetrix.ext import connectors as ext
    from pymetrix.testing import fingerprint

    s, path = _uk_project(tmp_path / "uk.pymx")

    def revised(url: str, headers=None) -> bytes:
        raise AssertionError(f"opening read the ONS again: {url}")

    monkeypatch.setattr(ext, "_get", revised)
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "fresh"))
    clear_vintage_cache()
    ons_rt._RECENT.clear()
    opened = load_project(path, trust=True)
    assert fingerprint(opened["v"]) == fingerprint(s["v"]) and fingerprint(opened["rev"]) == fingerprint(s["rev"])


def test_refresh_reads_the_vintages_a_project_kept_again(ons, monkeypatch, tmp_path):
    """File → Refresh data… lists a vintage read, and refreshing it asks the ONS again (a new step), recomputing what
    uses it."""
    from pymetrix.commands import load_project
    from pymetrix.ext import connectors as ext
    from pymetrix.testing import fingerprint

    s, path = _uk_project(tmp_path / "uk.pymx")
    asked: list[str] = []
    monkeypatch.setattr(ext, "_get", lambda url, headers=None: asked.append(url) or ANSWERS[url])
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "fresh"))
    clear_vintage_cache()
    ons_rt._RECENT.clear()
    opened = load_project(path, trust=True)
    assert asked == [] and "v" in opened.refreshable()
    steps = opened.refresh("v")
    assert asked and [r.outputs for r in steps] == [("v",)] and steps[0].ok
    assert fingerprint(opened["v"]) == fingerprint(s["v"]) and "rev" in opened.objects and opened.pending() == {}


def test_a_script_exported_with_its_inputs_reads_the_vintages_as_read(ons, monkeypatch, tmp_path):
    """File > Export > Script with its inputs... writes the vintages the project keeps beside the script
    (inputs/vintages/v.json, checked by its SHA-256) and the step reads that copy (VintageTable.read): run offline,
    the script gives the project's vintages and revision analysis."""
    import runpy

    from pymetrix.commands import load_project
    from pymetrix.commands.script_export import export_script
    from pymetrix.testing import fingerprint

    from pymetrix.commands import AnalyseRevisions, ReadVintages, Session, save_project

    s = Session()
    s.run(ReadVintages("ons-rt://ABMI", name="v"))
    s.run(AnalyseRevisions("v", releases=2, name="rev"))
    path = save_project(s, tmp_path / "uk.pymx")
    _offline(monkeypatch, tmp_path)
    script = export_script(load_project(path, trust=True), tmp_path / "bundle")
    text = script.read_text("utf-8")
    assert "v = VintageTable.read('inputs/vintages/v.json')  # the vintages as read from ons-rt://ABMI\n" in text
    assert "read_vintages(" not in text and "'inputs/vintages/v.json': '" in text  # checked before the first step
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYMETRIX_SKIP_INPUT_CHECK", raising=False)
    ns = runpy.run_path(str(script), run_name="__main__")
    assert fingerprint(ns["v"]) == fingerprint(s["v"]) and fingerprint(ns["rev"]) == fingerprint(s["rev"])
    pd.testing.assert_frame_equal(ns["v"].values, s["v"].values, check_exact=True)


def test_a_project_saved_without_a_copy_of_its_vintages_still_opens_offline(ons, monkeypatch, tmp_path):
    """A project saved before projects kept vintages (0.1.0a31) reads them again on opening: offline, the read is kept
    not run, with a note naming the host, the step that uses it waits with it, the other results are as they were,
    and Compute reads them once the ONS can be reached."""
    import json
    import warnings
    import zipfile

    from pymetrix.commands import load_project
    from pymetrix.commands.project import StepNotRun
    from pymetrix.ext import connectors as ext

    s, saved = _uk_project(tmp_path / "uk.pymx")
    path = tmp_path / "before.pymx"  # the same project as 0.1.0a31 saved it: no vintages/, no "vintages" on the step
    with zipfile.ZipFile(saved) as src, zipfile.ZipFile(path, "w") as dst:
        for item in src.infolist():
            blob = src.read(item)
            if item.filename.startswith("vintages/"):
                continue
            if item.filename == "manifest.json":
                manifest = json.loads(blob)
                manifest.pop("vintage_reads")
                blob = json.dumps(manifest).encode()
            elif item.filename == "commands.json":
                blob = json.dumps([{k: v for k, v in e.items() if k != "vintages"} for e in json.loads(blob)]).encode()
            dst.writestr(item, blob)

    _offline(monkeypatch, tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opened = load_project(path, trust=True)
    read = next(r for r in opened.history if r.outputs == ("v",))
    assert read.deferred and not read.ok and "www.ons.gov.uk could not be reached" in read.note
    assert "reopen online or press Compute" in read.note
    assert any(issubclass(w.category, StepNotRun) and "www.ons.gov.uk" in str(w.message) for w in caught)
    assert set(opened.pending()) >= {"v", "rev"} and "v" not in opened.objects and "rev" not in opened.objects
    np.testing.assert_array_equal(opened["fit"].params.values, s["fit"].params.values)

    monkeypatch.setattr(ext, "_get", lambda url, headers=None: ANSWERS[url])  # online again
    opened.compute()
    from pymetrix.testing import fingerprint

    assert fingerprint(opened["v"]) == fingerprint(s["v"])
    assert opened.pending() == {} and "rev" in opened.objects
