"""The ECB's Real-Time Database for the euro area (ecb-rtd://): the ECB's history answer turned into vintages (a period
deleted and published again, a publication of one period only, the rest carried forward), read_vintages' table
shaped as ALFRED's, the cache, and one vintage through Dataset.read. Never the network: the answers are the ECB's,
recorded on 21 December 2026 for euro area real GDP (RTD.Q.S0.S.G_GDPM_TO_C.E) and cut to four quarters, 1991Q1,
2018Q3, 2018Q4 and 2019Q1, with every version of each."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, connectors
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.ext import ecb_rtd
from pymetrix.vintages import VintageError, clear_vintage_cache, read_vintages, vintage_cache_info

FIX = Path(__file__).parent / "fixtures" / "connectors"
KEY = "Q.S0.S.G_GDPM_TO_C.E"
HISTORY = (FIX / "ecb_rtd_gdp_history.csv").read_bytes()
ANSWERS = {ecb_rtd.HISTORY.format(key=KEY): HISTORY,
           ecb_rtd.ATTRIBUTES.format(key=KEY): (FIX / "ecb_rtd_gdp_attributes.xml").read_bytes()}


@pytest.fixture()
def ecb(monkeypatch, tmp_path):
    """The ECB's answers from the recorded files; the URLs asked for."""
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


# -- the history as vintages --------------------------------------------------------------------------------------------

def test_each_vintage_is_the_last_version_published_by_then():
    table = ecb_rtd.parse_history(HISTORY, KEY)
    assert list(table.index.astype(str)) == ["1991Q1", "2018Q3", "2018Q4", "2019Q1"]
    assert (table.columns[0], table.columns[-1]) == (pd.Timestamp("2001-01-03"), pd.Timestamp("2026-10-28"))
    # 1991Q1: dropped on 30 November 2005, published again from 4 April 2006, dropped for good on 5 June 2007
    assert _cell(table, "1991Q1", "2005-11-02") == 1275570.66 and np.isnan(_cell(table, "1991Q1", "2005-11-30"))
    assert _cell(table, "1991Q1", "2006-04-04") == 1381139.47 and _cell(table, "1991Q1", "2007-04-11") == 1381887.86526
    assert table.loc[pd.Period("1991Q1"), table.columns >= pd.Timestamp("2007-06-05")].isna().all()
    # 6 March 2019 published 2018Q4 only (its first release): 2018Q3 kept the value of 23 January
    assert np.isnan(_cell(table, "2018Q4", "2019-01-23")) and _cell(table, "2018Q4", "2019-03-06") == 2651198.2278
    assert _cell(table, "2018Q3", "2019-03-06") == _cell(table, "2018Q3", "2019-01-23") == 2646085.89031
    assert _cell(table, "2019Q1", "2019-06-05") == 2664096.77204 and np.isnan(_cell(table, "2019Q1", "2019-04-09"))
    assert _cell(table, "2019Q1", "2026-10-28") == 3102159.30394298  # the latest, as the RTD gives it today


def test_a_period_deleted_and_published_again_the_same_day_has_the_new_value():
    head = "KEY,FREQ,REF_AREA,ADJUSTMENT,RT_ECON_CONCEPT,RT_DENOM,TIME_PERIOD,OBS_VALUE,ACTION,VALID_FROM,VALID_TO\n"
    rows = ["RTD.Q.S0.S.X.E,Q,S0,S,X,E,2020-Q1,2.0,Replace,2020-05-01T12:00:00Z,",
            "RTD.Q.S0.S.X.E,Q,S0,S,X,E,2020-Q1,1.0,Replace,2020-04-01T12:00:00Z,",
            "RTD.Q.S0.S.X.E,Q,S0,S,X,E,2020-Q1,,Delete,,2020-05-01T12:00:00Z"]
    table = ecb_rtd.parse_history((head + "\n".join(rows)).encode(), "Q.S0.S.X.E")
    assert list(table.loc[pd.Period("2020Q1")]) == [1.0, 2.0]


def test_an_answer_that_is_not_a_history_is_said_to_be_so():
    with pytest.raises(SpecificationError, match="not its history"):
        ecb_rtd.parse_history(b"KEY,TIME_PERIOD,OBS_VALUE\nRTD.Q,2020-Q1,1\n", KEY)


@pytest.mark.parametrize("given", ["ecb-rtd://q.s0.s.g_gdpm_to_c.e", "ecb-rtd://RTD.Q.S0.S.G_GDPM_TO_C.E", f"ecb-rtd://{KEY}/"])
def test_an_address_names_one_series_by_its_key(given):
    assert ecb_rtd.address(given)[0] == KEY


@pytest.mark.parametrize("given", ["ecb-rtd://GDP", "ecb-rtd://Q.S0.S.G_GDPM_TO_C", "philly://ROUTPUT"])
def test_an_address_that_is_not_one_rtd_series_is_refused(given):
    with pytest.raises(SpecificationError):
        ecb_rtd.address(given)


# -- read_vintages ------------------------------------------------------------------------------------------------------

def test_read_vintages_gives_every_vintage_as_alfreds_table(ecb):
    table = read_vintages(f"ecb-rtd://{KEY}")
    pd.testing.assert_frame_equal(table.values, read_vintages(f"ecb-rtd://{KEY}", cache=False).values)
    assert table.variable == "q_s0_s_g_gdpm_to_c_e" and table.units == "millions of EUR" and "Real-Time Database" in table.license
    assert "every vintage, 2001-01-03 to 2026-10-28" in table.source and "European Central Bank" in table.source
    assert table.first_release()[pd.Period("2018Q4")] == 2651198.2278  # 6 March 2019
    assert table.as_of("2019-04-01")[pd.Period("2018Q3")] == 2646085.89031


def test_chosen_days_and_periods(ecb):
    table = read_vintages(f"ecb-rtd://{KEY}", vintages=["2019-04-01", "2000-06-30"], start="2018Q3", end="2018Q4")
    assert list(table.values.columns) == [pd.Timestamp("2000-06-30"), pd.Timestamp("2019-04-01")]
    assert table.values.iloc[:, 0].isna().all()  # before the RTD's first vintage
    assert list(table.values.iloc[:, 1]) == [2646085.89031, 2651198.2278] and "vintages in force on" in table.source


def test_the_cache_keeps_the_history_and_the_units_for_a_day(ecb):
    first = read_vintages(f"ecb-rtd://{KEY}")
    again = read_vintages(f"ecb-rtd://{KEY}", vintages=["2019-04-01"])
    assert ecb.count(ecb_rtd.HISTORY.format(key=KEY)) == 1 and "cached copy of the ECB's answer" in again.cached
    assert again.units == first.units == "millions of EUR"
    info = vintage_cache_info()
    assert list(info["series"]) == [f"ecb-rtd://{KEY}"] and not info["final"].iloc[0]
    read_vintages(f"ecb-rtd://{KEY}", refresh=True)
    assert ecb.count(ecb_rtd.HISTORY.format(key=KEY)) == 2
    assert clear_vintage_cache(series=f"ecb-rtd://{KEY}") == 1


def test_units_that_could_not_be_read_are_asked_for_again_from_the_cache(ecb):
    """A failed lookup of the units was cached as no units for a day; a cached read now asks again."""
    attributes = ecb_rtd.ATTRIBUTES.format(key=KEY)
    saved = ANSWERS.pop(attributes)
    try:
        assert read_vintages(f"ecb-rtd://{KEY}").units == ""
    finally:
        ANSWERS[attributes] = saved
    again = read_vintages(f"ecb-rtd://{KEY}")
    assert "cached copy" in again.cached and again.units == "millions of EUR"
    assert ecb.count(ecb_rtd.HISTORY.format(key=KEY)) == 1


def test_a_series_the_ecb_does_not_have(ecb):
    """A 404 is an unknown series, as for bbk-rt:// (it was "could not be read ... HTTP 404")."""
    with pytest.raises(NotFoundError, match="has no series Q.S0.S.NOPE.E"):
        read_vintages("ecb-rtd://Q.S0.S.NOPE.E", cache=False)
    with pytest.raises(NotFoundError, match="has no series Q.S0.S.NOPE.E"):
        Dataset.read("ecb-rtd://Q.S0.S.NOPE.E")


def test_a_list_of_series_reads_the_ecbs_without_a_fred_key(ecb):
    tables = read_vintages([f"ecb-rtd://{KEY}"])
    assert list(tables) == ["q_s0_s_g_gdpm_to_c_e"]


# -- Dataset.read ---------------------------------------------------------------------------------------------------------

def test_dataset_read_gives_the_latest_vintage_or_the_one_in_force_on_a_day(ecb):
    latest = Dataset.read(f"ecb-rtd://{KEY}")
    var = latest.variables["q_s0_s_g_gdpm_to_c_e"]
    assert var.label == "Gross domestic product at market prices, volume" and var.units == "millions of EUR"
    assert str(var.vintage.released) == "2026-10-28" and "the latest" in var.source and "Real-Time Database" in latest.meta.license
    assert var.source.endswith(latest.meta.license)  # the terms in the source line too
    assert latest.frame["q_s0_s_g_gdpm_to_c_e"].dropna().index.astype(str).tolist() == ["2018Q3", "2018Q4", "2019Q1"]
    then = Dataset.read(f"ecb-rtd://{KEY}?vintage=2019-04-01")
    assert str(then.variables["q_s0_s_g_gdpm_to_c_e"].vintage.released) == "2019-03-06"
    assert then.frame["q_s0_s_g_gdpm_to_c_e"].dropna().to_dict() == {pd.Period("2018Q3"): 2646085.89031,
                                                                       pd.Period("2018Q4"): 2651198.2278}
    same = Dataset.read(f"ecb-rtd://{KEY}", vintage="2019-04-01")
    pd.testing.assert_frame_equal(then.frame, same.frame)


def test_a_day_before_the_first_vintage_or_two_days_are_refused(ecb):
    with pytest.raises(SpecificationError, match="first vintage"):
        Dataset.read(f"ecb-rtd://{KEY}?vintage=1999-01-01")
    with pytest.raises(SpecificationError, match="two different vintages"):
        Dataset.read(f"ecb-rtd://{KEY}?vintage=2019-04-01", vintage="2020-01-01")
