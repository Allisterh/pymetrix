"""The ONS's revisions triangles for UK GDP (ons-rt://): the latest edition found from the dataset's page, its
workbook's triangle turned into vintages (a row per month published, dated the last day of that month), read_vintages'
table shaped as ALFRED's, the cache, and one vintage through Dataset.read. Never the network: the answers are the
ONS's, recorded on 21 December 2026 (the edition of 30 September 2026 for quarterly and annual GDP, ABMI; that of
11 December 2026 for monthly GDP), the workbooks cut to a few vintages and periods, the pages to the fields read."""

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
ANSWERS = {
    ons_rt.PAGE.format(dataset="revisionstrianglesforukgdpabmi") + "/data": (FIX / "ons_rt_abmi_page.json").read_bytes(),
    ons_rt.SITE + ABMI_EDITION + "/data": (FIX / "ons_rt_abmi_edition.json").read_bytes(),
    ABMI_FILE: ABMI_ZIP,
    ons_rt.PAGE.format(dataset="revisionstrianglesformonthlygdp") + "/data": (FIX / "ons_rt_mgdp_page.json").read_bytes(),
    ons_rt.SITE + MGDP_EDITION + "/data": (FIX / "ons_rt_mgdp_edition.json").read_bytes(),
    f"{ons_rt.SITE}/file?uri={MGDP_EDITION}/mgdprevisiontriangles20261208.zip": MGDP_ZIP,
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


@pytest.mark.parametrize("given", ["ons-rt://IHYQ", "ons-rt://", "oecd-rev://USA.Q.B1GQ_Q"])
def test_an_address_that_is_not_a_triangle_is_refused(given):
    with pytest.raises(SpecificationError):
        ons_rt.address(given)


# -- read_vintages ------------------------------------------------------------------------------------------------------

def test_read_vintages_finds_the_latest_edition_and_gives_alfreds_table(ons):
    table = read_vintages("ons-rt://ABMI")
    assert ons[:3] == [ons_rt.PAGE.format(dataset="revisionstrianglesforukgdpabmi") + "/data",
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


def test_the_cache_keeps_the_vintages_and_the_edition_for_a_day(ons):
    read_vintages("ons-rt://MGDP")
    again = read_vintages("ons-rt://MGDP", vintages=["2018-08-31"])
    assert len(ons) == 3 and "cached copy of the ONS's workbook" in again.cached and "edition Current" in again.source
    info = vintage_cache_info()
    assert list(info["series"]) == ["ons-rt://MGDP"] and not info["final"].iloc[0]
    read_vintages("ons-rt://MGDP", refresh=True)
    assert len(ons) == 6
    assert clear_vintage_cache(series="ons-rt://MGDP") == 1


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
    assert str(var.vintage.released) == "2026-09-30"
    then = Dataset.read("ons-rt://ABMI?vintage=2009-01-31")
    assert then.variables["abmi"].extra["ons_vintage"] == "2009-01" and then.meta.vintage == {"policy": "as_of", "date": "2009-01-31"}
    assert then.frame["abmi"].dropna().to_dict() == {pd.Period("1992Q1"): 0.1, pd.Period("2008Q3"): -0.6, pd.Period("2008Q4"): -1.5}
    same = Dataset.read("ons-rt://ABMI", vintage="2009-01-31")
    pd.testing.assert_frame_equal(then.frame, same.frame)


def test_a_day_before_the_first_vintage_or_two_days_are_refused(ons):
    with pytest.raises(SpecificationError, match="first vintage"):
        Dataset.read("ons-rt://MGDP?vintage=2018-01-01")
    with pytest.raises(SpecificationError, match="two different vintages"):
        Dataset.read("ons-rt://ABMI?vintage=2009-01-31", vintage="2010-01-01")
