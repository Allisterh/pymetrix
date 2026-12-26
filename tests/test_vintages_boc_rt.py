"""The Bank of Canada's real-time data (boc-rt://): each staff projection's historical data as a vintage (dated its
quarter's last day, its forecasts left out), read_vintages' table shaped as ALFRED's, the cache, and one vintage
through Dataset.read. Never the network: the answer is the Bank's Valet group swp-gdp, recorded on 21 December 2026
(every projection from 1986Q4 to 2019Q4) and cut to four projections (1986Q4, 2009Q1, 2009Q2, 2019Q4) and seven
quarters (1986Q3, 2008Q3 to 2009Q1, 2019Q3, 2019Q4 and 2021Q4)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, connectors
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.ext import boc_rt
from pymetrix.vintages import VintageError, clear_vintage_cache, read_vintages, vintage_cache_info

FIX = Path(__file__).parent / "fixtures" / "connectors"
ANSWER = (FIX / "boc_rt_gdp.json").read_bytes()
URL = boc_rt.GROUP.format(code="gdp")
ANSWERS = {URL: ANSWER}


@pytest.fixture()
def boc(monkeypatch, tmp_path):
    """The Bank's answers from the recorded file; the URLs asked for."""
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


# -- the projections as vintages ---------------------------------------------------------------------------------------

def test_each_projections_history_is_a_vintage_dated_its_quarters_last_day():
    table = boc_rt.projections_table(boc_rt.parse_projections(ANSWER, "GDP"), "GDP")
    assert list(table.index.astype(str)) == ["1986Q3", "2008Q3", "2008Q4", "2009Q1", "2019Q3"]  # no forecasts
    assert list(table.columns.strftime("%Y-%m-%d")) == ["1986-12-31", "2009-03-31", "2009-06-30", "2019-12-31"]
    assert round(_cell(table, "1986Q3", "1986-12-31")) == 403064 and round(_cell(table, "1986Q3", "2009-03-31")) == 737068
    # 2008Q4: history in the projection of 2009Q1, revised in 2009Q2's; 2009Q1 a forecast in 2009Q1's, history after
    assert round(_cell(table, "2008Q4", "2009-03-31")) == 1319149 and round(_cell(table, "2008Q4", "2009-06-30")) == 1312880
    assert np.isnan(_cell(table, "2009Q1", "2009-03-31")) and round(_cell(table, "2009Q1", "2009-06-30")) == 1294805
    assert np.isnan(_cell(table, "2008Q3", "1986-12-31")) and round(_cell(table, "2019Q3", "2019-12-31")) == 2099200


def test_another_variables_series_and_an_answer_without_projections_are_not_read():
    other = json.dumps({"seriesDetail": {"SWP-GDPN2009Q1": {}, "SWP-GDP2009Q1": {}},
                        "observations": [{"d": "2008-12-31", "SWP-GDPN2009Q1": {"v": "1"}, "SWP-GDP2009Q1": {"v": "2"}}]})
    assert boc_rt.parse_projections(other.encode(), "GDP") == [{"vintage": "2009Q1", "period": "2008Q4", "value": 2.0}]
    with pytest.raises(NotFoundError, match="no projections of GDP: Series not found"):
        boc_rt.parse_projections(b'{"message": "Series not found"}', "GDP")
    with pytest.raises(NotFoundError, match="hold no historical data"):
        boc_rt.parse_projections(b'{"seriesDetail": {"SWP-GDP2009Q1": {}}, "observations": '
                                 b'[{"d": "2009-03-31", "SWP-GDP2009Q1": {"v": "1"}}]}', "GDP")
    with pytest.raises(SpecificationError, match="not JSON"):
        boc_rt.parse_projections(b"<html>", "GDP")


def test_a_projections_day_is_its_quarters_last():
    assert boc_rt.vintage_date("2009Q1") == pd.Timestamp("2009-03-31")
    assert boc_rt.vintage_date("2019q4") == pd.Timestamp("2019-12-31")
    with pytest.raises(SpecificationError, match="not a projection's quarter"):
        boc_rt.vintage_date("March 2009")


@pytest.mark.parametrize("given, code", [("boc-rt://gdp", "GDP"), ("boc-rt://PCPI/", "PCPI"),
                                         ("boc-rt://urate?vintage=2009-03-31", "URATE")])
def test_an_address_names_one_variable(given, code):
    assert boc_rt.address(given)[0] == code


@pytest.mark.parametrize("given", ["boc-rt://", "boc-rt://GDP,PCPI", "boc-rt://SWP-GDP2009Q1", "ons-rt://GDP"])
def test_an_address_that_is_not_one_variable_is_refused(given):
    with pytest.raises(SpecificationError):
        boc_rt.address(given)


def test_every_variable_has_a_label_and_units():
    assert len(boc_rt.VARIABLES) == 22 and all(v.label and v.units for v in boc_rt.VARIABLES.values())
    assert boc_rt.VARIABLES["URATE"].units.startswith("fraction")


# -- read_vintages ------------------------------------------------------------------------------------------------------

def test_read_vintages_gives_every_projection_as_alfreds_table(boc):
    table = read_vintages("boc-rt://GDP")
    pd.testing.assert_frame_equal(table.values, read_vintages("boc-rt://GDP", cache=False).values)
    assert table.variable == "gdp" and table.units.startswith("millions of chained") and "Bank of Canada" in table.license
    assert "every projection, 1986Q4 to 2019Q4" in table.source and "forecasts left out" in table.source
    assert round(table.first_release()[pd.Period("2008Q4")]) == 1319149
    assert round(table.as_of("2009-06-29")[pd.Period("2008Q4")]) == 1319149  # 2009Q2's projection: dated 30 June
    assert round(table.as_of("2009-06-30")[pd.Period("2008Q4")]) == 1312880


def test_chosen_days_and_periods(boc):
    table = read_vintages("boc-rt://GDP", vintages=["2009-06-30", "1980-06-30"], start="2008Q3", end="2008Q4")
    assert list(table.values.columns) == [pd.Timestamp("1980-06-30"), pd.Timestamp("2009-06-30")]
    assert table.values.iloc[:, 0].isna().all()  # before the first projection
    assert [round(v) for v in table.values.iloc[:, 1]] == [1325452, 1312880] and "in force on" in table.source


def test_the_cache_keeps_the_projections_for_a_day(boc):
    read_vintages("boc-rt://GDP")
    again = read_vintages("boc-rt://GDP", vintages=["2009-06-30"])
    assert boc.count(URL) == 1 and "cached copy of the Bank of Canada's answer" in again.cached
    info = vintage_cache_info()
    assert list(info["series"]) == ["boc-rt://GDP"] and not info["final"].iloc[0]
    read_vintages("boc-rt://GDP", refresh=True)
    assert boc.count(URL) == 2
    assert clear_vintage_cache(series="boc-rt://GDP") == 1


def test_the_bank_not_answering_is_a_vintage_error(boc):
    with pytest.raises(VintageError, match="could not be read for PCPI: HTTP 404"):
        read_vintages("boc-rt://PCPI", cache=False)


def test_a_list_mixes_the_banks_variables_without_a_fred_key(boc):
    assert list(read_vintages(["boc-rt://GDP"])) == ["gdp"]


# -- Dataset.read ---------------------------------------------------------------------------------------------------------

def test_dataset_read_gives_the_latest_vintage_or_the_one_in_force_on_a_day(boc):
    latest = Dataset.read("boc-rt://GDP")
    var = latest.variables["gdp"]
    assert var.label == "Real gross domestic product (Canada)" and var.units.startswith("millions of chained")
    assert var.extra["boc_projection"] == "2019Q4" and "the latest published" in var.source
    assert "Bank of Canada" in latest.meta.license and var.source_key == "SWP-GDP2019Q4"
    assert var.source.endswith(latest.meta.license) and "five-year lag" in var.source  # the terms in the source line too
    assert latest.frame["gdp"].dropna().index.astype(str).tolist() == ["1986Q3", "2008Q3", "2008Q4", "2009Q1", "2019Q3"]
    then = Dataset.read("boc-rt://GDP?vintage=2009-04-15")
    tvar = then.variables["gdp"]
    assert str(tvar.vintage.released) == "2009-03-31" and tvar.extra["boc_projection"] == "2009Q1"
    assert then.meta.vintage == {"policy": "as_of", "date": "2009-04-15", "resolved": "2009-03-31"}
    assert {str(k): round(v) for k, v in then.frame["gdp"].dropna().items()} == {
        "1986Q3": 737068, "2008Q3": 1330435, "2008Q4": 1319149}
    same = Dataset.read("boc-rt://GDP", vintage="2009-04-15")
    pd.testing.assert_frame_equal(then.frame, same.frame)


def test_a_day_before_the_first_projection_or_two_days_are_refused(boc):
    with pytest.raises(SpecificationError, match="first vintage of GDP is dated 1986-12-31"):
        Dataset.read("boc-rt://GDP?vintage=1986-01-01")
    with pytest.raises(SpecificationError, match="two different vintages"):
        Dataset.read("boc-rt://GDP?vintage=2009-03-31", vintage="2010-01-01")
