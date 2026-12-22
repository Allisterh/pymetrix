"""The Deutsche Bundesbank's real-time data for Germany (bbk-rt://): its answer (each vintage a series of its own,
named by the day it was published) turned into vintages, read_vintages' table shaped as ALFRED's, the cache, and one
vintage through Dataset.read. Never the network: the answers are the Bundesbank's (SDMX-CSV, in English), recorded on
21 December 2026 for German GDP, price-adjusted, not seasonally adjusted (BBKRT.Q.DE.N.A.AG1.CA010.A.I), and cut to
four quarters, 1992Q1, 1995Q2, 1995Q3 and 2019Q4, with every version of each (so the vintages holding none of them,
2000 to 2004, are not in them). This series has what the others have: revisions, periods added, early vintages that
cover a few recent years only (to 2005), releases whose day the Bundesbank did not record (day 40, to 1999), and the
index base changing with the vintages (1991=100 to 2020=100)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, connectors
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.ext import bbk_rt
from pymetrix.vintages import VintageError, clear_vintage_cache, read_vintages, vintage_cache_info

FIX = Path(__file__).parent / "fixtures" / "connectors"
KEY = "Q.DE.N.A.AG1.CA010.A.I"
NAME = "q_de_n_a_ag1_ca010_a_i"
HISTORY = (FIX / "bbk_rt_gdp_history.csv").read_bytes()
ANSWERS = {bbk_rt.HISTORY.format(key=KEY): HISTORY,
           bbk_rt.LATEST.format(key=KEY): (FIX / "bbk_rt_gdp_latest.csv").read_bytes(),
           bbk_rt.AS_OF.format(key=KEY, day="2020-01-31"): (FIX / "bbk_rt_gdp_2020-01-31.csv").read_bytes(),
           bbk_rt.AS_OF.format(key=KEY, day="1997-01-01"): (FIX / "bbk_rt_gdp_1997-01-01.csv").read_bytes(),
           bbk_rt.FIRST.format(key=KEY): (FIX / "bbk_rt_gdp_first.csv").read_bytes()}


@pytest.fixture()
def bbk(monkeypatch, tmp_path):
    """The Bundesbank's answers from the recorded files; the URLs asked for (HTTP 404 for any other, as it answers)."""
    from pymetrix.ext import connectors as ext

    asked: list[str] = []

    def fake(url: str, headers=None) -> bytes:
        asked.append(url)
        assert headers == bbk_rt.HEADERS  # SDMX-CSV, in English
        if url in ANSWERS:
            return ANSWERS[url]
        raise ConnectionError(f'HTTP 404 Not Found: {{"status":404}} ({url})')

    monkeypatch.setattr(ext, "_get", fake)
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    yield asked
    connectors.configure_cache(enabled=True)


def _cell(frame, period, day):
    return frame.loc[pd.Period(period), pd.Timestamp(day)]


# -- the answer as vintages ---------------------------------------------------------------------------------------------

def test_each_vintage_is_the_series_as_published_that_day():
    table = bbk_rt.parse_history(HISTORY, KEY)
    assert list(table.index.astype(str)) == ["1992Q1", "1995Q2", "1995Q3", "2019Q4"]
    assert (table.columns[0], table.columns[-1]) == (pd.Timestamp("1995-10-01"), pd.Timestamp("2026-11-25"))
    # a revision: 1995Q2 was 110 in the releases of September and December 1995, 111 from March 1996
    assert _cell(table, "1995Q2", "1996-01-01") == 110.0 and _cell(table, "1995Q2", "1996-04-01") == 111.0
    # a period added: 1995Q3 first in the release of December 1995; 2019Q4 first on 14 February 2020
    assert np.isnan(_cell(table, "1995Q3", "1995-10-01")) and _cell(table, "1995Q3", "1996-01-01") == 112.0
    assert np.isnan(_cell(table, "2019Q4", "2019-11-14")) and _cell(table, "2019Q4", "2020-02-14") == 107.97
    assert _cell(table, "2019Q4", "2026-11-25") == 105.35  # the latest, on the base 2020=100


def test_a_period_outside_an_early_vintages_window_is_missing_not_carried():
    table = bbk_rt.parse_history(HISTORY, KEY)
    # the releases to March 1996 cover 1992Q1 to the latest quarter; from June 1996 the window starts in 1993
    assert _cell(table, "1992Q1", "1996-04-01") == 102.0 and np.isnan(_cell(table, "1992Q1", "1996-07-01"))
    between = (table.columns >= pd.Timestamp("1996-07-01")) & (table.columns < pd.Timestamp("2005-05-12"))
    assert table.loc[pd.Period("1992Q1"), between].isna().all()
    assert _cell(table, "1992Q1", "2005-05-12") == 85.84  # back from May 2005, when the vintages run from 1991


def test_a_release_without_its_day_is_dated_the_first_of_the_next_month():
    releases = bbk_rt.history_releases(HISTORY, KEY)
    assert (releases[0]["release"], releases[0]["day"]) == ("1995-09-40", "1995-10-01")
    assert ("1999-06-08", "1999-06-08") in {(r["release"], r["day"]) for r in releases}  # the first known day
    assert bbk_rt.release_day("1996", "12", "40") == (pd.Timestamp("1997-01-01"), 1)
    assert bbk_rt.release_day("1996", "12", "41")[1] < bbk_rt.release_day("1996", "12", "40")[1]
    assert bbk_rt.release_day("1997", "01", "01") == (pd.Timestamp("1997-01-01"), 2)
    with pytest.raises(SpecificationError, match="not a day"):
        bbk_rt.release_day("1997", "02", "30")


def test_of_two_releases_dated_the_same_day_the_later_is_kept():
    head = HISTORY.decode().splitlines()[0]
    row = "BBK:BBKRT(1.0),Q,DE,N,A,AG1,CA010,A,I,{y},{m},{d},1996-Q3,{v},Q,2,X,1991=100,0,JQB000,M,1991,RTAAG1"
    rows = [row.format(y=1997, m="01", d="01", v=3.0), row.format(y=1996, m=12, d=40, v=2.0),
            row.format(y=1996, m=12, d=41, v=1.0)]
    table = bbk_rt.parse_history("\n".join([head, *rows]).encode(), KEY)
    assert list(table.columns) == [pd.Timestamp("1997-01-01")] and table.iloc[0, 0] == 3.0
    table = bbk_rt.parse_history("\n".join([head, *rows[1:]]).encode(), KEY)
    assert table.iloc[0, 0] == 2.0  # day 40 after 41, "the month's first release"


def test_a_zipped_answer_is_read_as_its_csv_files():
    import io
    import zipfile

    lines = HISTORY.decode().splitlines()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:  # the history in two files, each with its header
        archive.writestr("a.csv", "\n".join(lines[:200]))
        archive.writestr("b.csv", "\n".join([lines[0], *lines[200:]]))
    pd.testing.assert_frame_equal(bbk_rt.parse_history(buffer.getvalue(), KEY), bbk_rt.parse_history(HISTORY, KEY))
    with pytest.raises(SpecificationError, match="could not be unzipped"):
        bbk_rt.parse_history(b"PK\x03\x04 not a zip", KEY)


def test_the_units_change_with_the_vintages():
    changes = bbk_rt.unit_changes(bbk_rt.history_releases(HISTORY, KEY))
    assert [u for u, _ in changes] == ["1991=100", "1995=100", "2000=100", "2005=100", "2010=100", "2015=100", "2020=100"]
    assert changes[-1] == ("2020=100", "2024-07-30")


def test_an_answer_that_is_not_real_time_data_is_said_to_be_so():
    with pytest.raises(SpecificationError, match="not of its real-time data"):
        bbk_rt.parse_history(b"DATAFLOW,TIME_PERIOD,OBS_VALUE\nBBK:BBEX3(1.0),2020-01,1\n", KEY)


@pytest.mark.parametrize("given", ["bbk-rt://q.de.n.a.ag1.ca010.a.i", "bbk-rt://BBKRT.Q.DE.N.A.AG1.CA010.A.I",
                                   f"bbk-rt://{KEY}/"])
def test_an_address_names_one_series_by_its_key(given):
    assert bbk_rt.address(given)[0] == KEY


@pytest.mark.parametrize("given", ["bbk-rt://GDP", "bbk-rt://Q.DE.N.A.AG1.CA010.A", "ecb-rtd://Q.S0.S.G_GDPM_TO_C.E"])
def test_an_address_that_is_not_one_bbkrt_series_is_refused(given):
    with pytest.raises(SpecificationError):
        bbk_rt.address(given)


def test_an_address_of_one_release_says_to_give_the_day_as_vintage():
    with pytest.raises(SpecificationError, match=r"vintage=2026-09-30"):  # the release's own day
        bbk_rt.address(f"bbk-rt://BBKRT.{KEY}.2026.09.30")
    with pytest.raises(SpecificationError, match=r"vintage=2020-02-01"):  # day 40: dated the first of the next month
        bbk_rt.address(f"bbk-rt://BBKRT.{KEY}.2020.01.40")


# -- read_vintages ------------------------------------------------------------------------------------------------------

def test_read_vintages_gives_every_vintage_as_alfreds_table(bbk):
    table = read_vintages(f"bbk-rt://{KEY}")
    pd.testing.assert_frame_equal(table.values, read_vintages(f"bbk-rt://{KEY}", cache=False).values)
    assert table.variable == NAME and table.units == "2020=100" and "Deutsche Bundesbank" in table.license
    assert "every vintage, 1995-10-01 to 2026-11-25" in table.source and "Bundesbank" in table.source
    assert "units by vintage: 1991=100 from 1995-10-01" in table.source and "2020=100 from 2024-07-30" in table.source
    assert table.first_release()[pd.Period("1995Q3")] == 112.0  # December 1995
    assert table.first_release()[pd.Period("2019Q4")] == 107.97
    assert table.as_of("2020-01-31")[pd.Period("1995Q2")] == _cell(table.values, "1995Q2", "2019-11-14")


def test_chosen_days_and_periods(bbk):
    table = read_vintages(f"bbk-rt://{KEY}", vintages=["1996-06-30", "1990-01-01"], start="1995Q2", end="1995Q3")
    assert list(table.values.columns) == [pd.Timestamp("1990-01-01"), pd.Timestamp("1996-06-30")]
    assert table.values.iloc[:, 0].isna().all()  # before the first vintage
    assert list(table.values.iloc[:, 1]) == [111.0, 112.0] and "vintages in force on" in table.source


def test_the_cache_keeps_the_vintages_for_a_day(bbk):
    first = read_vintages(f"bbk-rt://{KEY}")
    again = read_vintages(f"bbk-rt://{KEY}", vintages=["2020-01-31"])
    assert bbk.count(bbk_rt.HISTORY.format(key=KEY)) == 1 and "cached copy of the Bundesbank's answer" in again.cached
    assert again.units == first.units == "2020=100" and "units by vintage" in again.source
    info = vintage_cache_info()
    assert list(info["series"]) == [f"bbk-rt://{KEY}"] and not info["final"].iloc[0]
    read_vintages(f"bbk-rt://{KEY}", refresh=True)
    assert bbk.count(bbk_rt.HISTORY.format(key=KEY)) == 2
    assert clear_vintage_cache(series=f"bbk-rt://{KEY}") == 1


def test_a_series_the_bundesbank_does_not_have(bbk):
    with pytest.raises(VintageError, match="404"):
        read_vintages("bbk-rt://Q.DE.N.A.AG1.NOPE.A.I", cache=False)


def test_a_list_of_series_reads_the_bundesbanks_without_a_fred_key(bbk):
    assert list(read_vintages([f"bbk-rt://{KEY}"])) == [NAME]


# -- Dataset.read ---------------------------------------------------------------------------------------------------------

def test_dataset_read_gives_the_latest_vintage_or_the_one_in_force_on_a_day(bbk):
    latest = Dataset.read(f"bbk-rt://{KEY}")
    var = latest.variables[NAME]
    assert var.units == "2020=100" and str(var.vintage.released) == "2026-11-25" and "the latest" in var.source
    assert "Deutsche Bundesbank" in latest.meta.license and var.extra["bbk_release"] == "2026-11-25"
    assert var.source.endswith(latest.meta.license)  # the terms in the source line too
    assert latest.frame[NAME].dropna().to_dict()[pd.Period("2019Q4")] == 105.35
    then = Dataset.read(f"bbk-rt://{KEY}?vintage=2020-01-31")
    assert bbk[-1] == bbk_rt.AS_OF.format(key=KEY, day="2020-01-31")  # one vintage asked for, not every one
    assert str(then.variables[NAME].vintage.released) == "2019-11-14" and then.variables[NAME].units == "2015=100"
    assert pd.Period("2019Q4") not in then.frame[NAME].dropna().index
    same = Dataset.read(f"bbk-rt://{KEY}", vintage="2020-01-31")
    pd.testing.assert_frame_equal(then.frame, same.frame)
    assert then.frame[NAME].dropna().to_dict() == read_vintages(f"bbk-rt://{KEY}").as_of("2020-01-31").dropna().to_dict()


def test_dataset_read_of_a_release_without_its_day(bbk):
    data = Dataset.read(f"bbk-rt://{KEY}?vintage=1997-01-01")
    var = data.variables[NAME]
    assert str(var.vintage.released) == "1997-01-01" and var.extra["bbk_release"] == "1996-12-40"
    assert "released 1996-12-40" in var.source and var.units == "1991=100"


def test_a_day_before_the_first_vintage_or_two_days_are_refused(bbk):
    with pytest.raises(SpecificationError, match=r"first vintage of .* is of 1995-10-01 \(released 1995-09-40\)"):
        Dataset.read(f"bbk-rt://{KEY}?vintage=1990-01-01")
    with pytest.raises(SpecificationError, match="two different vintages"):
        Dataset.read(f"bbk-rt://{KEY}?vintage=2020-01-31", vintage="2021-01-01")
    with pytest.raises(NotFoundError, match="no series"):
        Dataset.read("bbk-rt://Q.DE.N.A.AG1.NOPE.A.I")
