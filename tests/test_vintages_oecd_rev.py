"""The OECD's revisions database (oecd-rev://): its editions turned into vintages (each a whole snapshot, dated the
last day of its month), read_vintages' table shaped as ALFRED's, the cache, and one edition through Dataset.read.
Never the network: the answer is the OECD's, recorded on 21 December 2026 for US real GDP (USA.Q.B1GQ_Q.XDC._T,
every edition from February 1999 to December 2026) and cut to four quarters, 1993Q3, 2008Q3, 2008Q4 and 2026Q3."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, connectors
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.ext import oecd_rev
from pymetrix.vintages import VintageError, clear_vintage_cache, read_vintages, vintage_cache_info

FIX = Path(__file__).parent / "fixtures" / "connectors"
KEY = "USA.Q.B1GQ_Q.."
ANSWER = (FIX / "oecd_rev_usa_gdp.csv").read_bytes()
ANSWERS = {oecd_rev.DATA.format(key=KEY): ANSWER}
HEAD = "DATAFLOW,REF_AREA,FREQ,MEASURE,UNIT_MEASURE,ACTIVITY,EDITION,TIME_PERIOD,OBS_VALUE,OBS_STATUS,UNIT_MULT,DECIMALS,BASE_PER\n"


@pytest.fixture()
def oecd(monkeypatch, tmp_path):
    """The OECD's answers from the recorded file; the URLs asked for."""
    from pymetrix.ext import connectors as ext

    asked: list[str] = []

    def fake(url: str, headers=None) -> bytes:
        asked.append(url)
        if url in ANSWERS:
            return ANSWERS[url]
        raise ConnectionError(f"HTTP 404 Not Found: NoRecordsFound ({url})")

    monkeypatch.setattr(ext, "_get", fake)
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    yield asked
    connectors.configure_cache(enabled=True)


def _cell(frame, period, day):
    return frame.loc[pd.Period(period), pd.Timestamp(day)]


# -- the editions as vintages -------------------------------------------------------------------------------------------

def test_each_edition_is_a_whole_vintage_dated_the_last_day_of_its_month():
    rows, info = oecd_rev.parse_editions(ANSWER, KEY)
    table = oecd_rev.editions_table(rows, KEY, fetched="2027-01-15")
    assert info["key"] == "USA.Q.B1GQ_Q.XDC._T" and info["measure"] == "Gross domestic product, volume"
    assert list(table.index.astype(str)) == ["1993Q3", "2008Q3", "2008Q4", "2026Q3"] and table.shape[1] == 335
    assert (table.columns[0], table.columns[-1]) == (pd.Timestamp("1999-02-28"), pd.Timestamp("2026-12-31"))
    assert _cell(table, "1993Q3", "1999-02-28") == 6393500000000.0 and np.isnan(_cell(table, "2008Q3", "1999-02-28"))
    # 2008Q4: first in the February 2009 edition (the BEA's advance estimate), revised down in March's
    assert np.isnan(_cell(table, "2008Q4", "2009-01-31")) and _cell(table, "2008Q4", "2009-02-28") == 11599400000000.0
    assert _cell(table, "2008Q4", "2009-03-31") == 11525000000000.0
    assert _cell(table, "2026Q3", "2026-11-30") == 24611077000000.0 and _cell(table, "2026Q3", "2026-12-31") == 24665201000000.0


def test_this_months_edition_read_before_the_months_end_is_dated_the_day_it_was_read():
    assert oecd_rev.edition_date("202612", fetched="2026-12-21") == pd.Timestamp("2026-12-21")
    assert oecd_rev.edition_date("202611", fetched="2026-12-21") == pd.Timestamp("2026-11-30")
    assert oecd_rev.edition_date("200002") == pd.Timestamp("2000-02-29")
    with pytest.raises(SpecificationError, match="not an edition"):
        oecd_rev.edition_date("2009-02")


def test_a_key_naming_several_series_is_refused_naming_them():
    rows = ["X,DEU,M,CP,IX,_Z,202401,2023-12,117.4,A,0,1,2015", "X,DEU,M,CP,GR,_Z,202401,2023-12,3.7,A,0,1,"]
    with pytest.raises(SpecificationError, match=r"names 2 series .*DEU\.M\.CP\.GR\._Z, DEU\.M\.CP\.IX\._Z"):
        oecd_rev.parse_editions((HEAD + "\n".join(rows)).encode(), "DEU.M.CP..")


def test_units_say_the_base_and_scale_of_the_latest_edition():
    rows = ["X,DEU,M,CP,IX,_Z,202401,2023-12,117.4,A,0,1,2015", "X,DEU,M,CP,IX,_Z,200901,2008-12,106.8,A,0,1,2005"]
    _rows, info = oecd_rev.parse_editions((HEAD + "\n".join(rows)).encode(), "DEU.M.CP..")
    assert oecd_rev.units(info) == "index, 2015 = 100" and oecd_rev.label(info) == "Consumer prices (DEU)"
    assert oecd_rev.units({"unit": "PS", "multiplier": "3"}) == "thousands of persons"


def test_an_answer_that_is_not_editions_is_said_to_be_so():
    with pytest.raises(SpecificationError, match="not its editions"):
        oecd_rev.parse_editions(b"KEY,TIME_PERIOD,OBS_VALUE\nX,2020-Q1,1\n", KEY)


@pytest.mark.parametrize("given, key", [("oecd-rev://usa.q.b1gq_q", KEY), ("oecd-rev://USA.Q.B1GQ_Q/", KEY),
                                        ("oecd-rev://USA.Q.B1GQ_Q.XDC._T", "USA.Q.B1GQ_Q.XDC._T"),
                                        ("oecd-rev://DEU.M.CP.IX", "DEU.M.CP.IX.")])
def test_an_address_names_one_series_by_its_key(given, key):
    assert oecd_rev.address(given)[0] == key


@pytest.mark.parametrize("given", ["oecd-rev://USA", "oecd-rev://USA.Q", "oecd-rev://USA.Q.B1GQ_Q.XDC._T.200902",
                                   "ecb-rtd://Q.S0.S.G_GDPM_TO_C.E"])
def test_an_address_that_is_not_one_series_is_refused(given):
    with pytest.raises(SpecificationError):
        oecd_rev.address(given)


# -- read_vintages ------------------------------------------------------------------------------------------------------

def test_read_vintages_gives_every_edition_as_alfreds_table(oecd):
    table = read_vintages("oecd-rev://USA.Q.B1GQ_Q")
    pd.testing.assert_frame_equal(table.values, read_vintages("oecd-rev://USA.Q.B1GQ_Q", cache=False).values)
    assert table.variable == "usa_q_b1gq_q" and table.units == "national currency" and "OECD" in table.license
    assert "every edition, 199902 to 202612" in table.source and "USA.Q.B1GQ_Q.XDC._T" in table.source
    assert table.first_release()[pd.Period("2008Q4")] == 11599400000000.0
    assert table.as_of("2009-03-30")[pd.Period("2008Q4")] == 11599400000000.0  # March's edition: dated the 31st
    assert table.as_of("2009-03-31")[pd.Period("2008Q4")] == 11525000000000.0


def test_chosen_days_and_periods(oecd):
    table = read_vintages("oecd-rev://USA.Q.B1GQ_Q", vintages=["2009-03-31", "1998-06-30"], start="2008Q3", end="2008Q4")
    assert list(table.values.columns) == [pd.Timestamp("1998-06-30"), pd.Timestamp("2009-03-31")]
    assert table.values.iloc[:, 0].isna().all()  # before the first edition
    assert list(table.values.iloc[:, 1]) == [11712400000000.0, 11525000000000.0] and "editions in force on" in table.source


def test_the_cache_keeps_the_editions_and_the_series_description_for_a_day(oecd):
    first = read_vintages("oecd-rev://USA.Q.B1GQ_Q")
    again = read_vintages("oecd-rev://USA.Q.B1GQ_Q", vintages=["2009-03-31"])
    assert oecd.count(oecd_rev.DATA.format(key=KEY)) == 1 and "cached copy of the OECD's answer" in again.cached
    assert again.units == first.units == "national currency" and "USA.Q.B1GQ_Q.XDC._T" in again.source
    info = vintage_cache_info()
    assert list(info["series"]) == ["oecd-rev://USA.Q.B1GQ_Q"] and not info["final"].iloc[0]
    read_vintages("oecd-rev://USA.Q.B1GQ_Q", refresh=True)
    assert oecd.count(oecd_rev.DATA.format(key=KEY)) == 2
    assert clear_vintage_cache(series="oecd-rev://USA.Q.B1GQ_Q") == 1


def test_a_series_the_oecd_does_not_have(oecd):
    """A 404 (NoRecordsFound) is an unknown series, as for bbk-rt://."""
    with pytest.raises(NotFoundError, match="has no series USA.Q.NOPE"):
        read_vintages("oecd-rev://USA.Q.NOPE", cache=False)
    with pytest.raises(NotFoundError, match="has no series USA.Q.NOPE"):
        Dataset.read("oecd-rev://USA.Q.NOPE")


def test_a_list_mixes_the_oecds_series_without_a_fred_key(oecd):
    assert list(read_vintages(["oecd-rev://USA.Q.B1GQ_Q"])) == ["usa_q_b1gq_q"]


# -- Dataset.read ---------------------------------------------------------------------------------------------------------

def test_dataset_read_gives_the_latest_edition_or_the_one_in_force_on_a_day(oecd):
    latest = Dataset.read("oecd-rev://USA.Q.B1GQ_Q")
    var = latest.variables["usa_q_b1gq_q"]
    assert var.label == "Gross domestic product, volume (USA)" and var.units == "national currency"
    assert var.extra["oecd_edition"] == "202612" and "the latest" in var.source and "OECD" in latest.meta.license
    assert var.source.endswith(latest.meta.license)  # the terms in the source line too
    assert latest.frame["usa_q_b1gq_q"].dropna().index.astype(str).tolist() == ["1993Q3", "2008Q3", "2008Q4", "2026Q3"]
    then = Dataset.read("oecd-rev://USA.Q.B1GQ_Q?vintage=2009-03-31")
    tvar = then.variables["usa_q_b1gq_q"]
    assert str(tvar.vintage.released) == "2009-03-31" and tvar.extra["oecd_edition"] == "200903"
    assert then.meta.vintage == {"policy": "as_of", "date": "2009-03-31", "resolved": "2009-03-31"}
    assert then.frame["usa_q_b1gq_q"].dropna().to_dict() == {pd.Period("1993Q3"): 7536000000000.0,
                                                              pd.Period("2008Q3"): 11712400000000.0,
                                                              pd.Period("2008Q4"): 11525000000000.0}
    same = Dataset.read("oecd-rev://USA.Q.B1GQ_Q", vintage="2009-03-31")
    pd.testing.assert_frame_equal(then.frame, same.frame)


def test_a_day_before_the_first_edition_or_two_days_are_refused(oecd):
    with pytest.raises(SpecificationError, match="first edition"):
        Dataset.read("oecd-rev://USA.Q.B1GQ_Q?vintage=1999-01-01")
    with pytest.raises(SpecificationError, match="two different vintages"):
        Dataset.read("oecd-rev://USA.Q.B1GQ_Q?vintage=2009-03-31", vintage="2010-01-01")
