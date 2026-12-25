"""Statistics Canada's GDP vintages (statcan-rt://): a table's description read for its releases, one coordinate per
release asked for, each release a vintage dated the day it came out, read_vintages' table shaped as ALFRED's, the
cache, and one release through Dataset.read. Never the network: the answers are StatCan's Web Data Service's,
recorded on 21 December 2026 (tables 36-10-0431-01, releases of 30 November 2012 to 30 November 2026, and
36-10-0491-01, 3 March 2015 to 30 November 2026), the series cut to a few periods, the monthly table's industries to
its first three."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, connectors
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.ext import canada, statcan_rt
from pymetrix.vintages import VintageError, clear_vintage_cache, read_vintages, vintage_cache_info

FIX = Path(__file__).parent / "fixtures" / "connectors"
META = {36100431: json.loads((FIX / "statcan_rt_36100431_meta.json").read_text()),
        36100491: json.loads((FIX / "statcan_rt_36100491_meta.json").read_text())}
DATA = {(36100431, "1.1.1.30"): json.loads((FIX / "statcan_rt_gdp.json").read_text()),
        (36100491, "1.1.1.1"): json.loads((FIX / "statcan_rt_gdp_monthly.json").read_text())}


@pytest.fixture()
def statcan(monkeypatch, tmp_path):
    """StatCan's answers from the recorded files; the requests made (url, body)."""
    asked: list[tuple[str, object]] = []

    def fake(url, body):
        asked.append((url, body))
        if url == statcan_rt.METADATA:
            table = body[0]["productId"]
            return META.get(table, [{"status": "FAILED", "object": f"Cube {table} not found"}])
        table = body[0]["productId"]
        codes = body[0]["coordinate"].split(".")
        position = 4
        key = (table, ".".join(codes[:position]))
        if key not in DATA:
            return [{"status": "FAILED", "object": "no data"} for _ in body]
        return DATA[key]

    monkeypatch.setattr(statcan_rt, "post", fake)
    monkeypatch.setitem(canada._UOM, 81, "Dollars")
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    yield asked
    connectors.configure_cache(enabled=True)


def _cell(frame, period, day):
    return frame.loc[pd.Period(period), pd.Timestamp(day)]


def _gdp():
    info = statcan_rt.describe(36100431, "1.1.1.30", META[36100431])
    rows, scale = statcan_rt.parse_releases(DATA[(36100431, "1.1.1.30")], info)
    return statcan_rt.releases_table(rows, info["freq"]), info, scale


# -- the releases as vintages -------------------------------------------------------------------------------------------

def test_each_release_is_a_vintage_dated_the_day_it_came_out():
    table, info, scale = _gdp()
    assert info["freq"] == "Q" and info["position"] == 4 and len(info["releases"]) == 57 and scale == 6
    assert list(table.index.astype(str)) == ["2008Q4", "2012Q3", "2019Q4", "2020Q1", "2020Q2", "2026Q3"]
    assert table.shape[1] == 57 and (table.columns[0], table.columns[-1]) == (pd.Timestamp("2012-11-30"), pd.Timestamp("2026-11-30"))
    assert _cell(table, "2012Q3", "2012-11-30") == 1661699.0 and _cell(table, "2008Q4", "2012-11-30") == 1577284.0
    # 2019Q4 first released on 28 February 2020; 2020Q2, the pandemic's quarter, on 28 August 2020
    assert np.isnan(_cell(table, "2019Q4", "2019-11-29")) and _cell(table, "2019Q4", "2020-02-28") == 2100493.0
    assert _cell(table, "2020Q2", "2020-08-28") == 1820369.0 and _cell(table, "2026Q3", "2026-11-30") == 2547648.0
    assert _cell(table, "2008Q4", "2026-11-30") == 1840749.0  # on the 2017 base by then


def test_the_request_asks_for_every_release_of_the_coordinate():
    _table, info, _scale = _gdp()
    body = statcan_rt.requests(info)
    assert len(body) == 57 and body[0] == {"productId": 36100431, "coordinate": "1.1.1.30.1.0.0.0.0.0", "latestN": 263}
    assert body[-1]["coordinate"] == "1.1.1.30.57.0.0.0.0.0"


def test_monthly_gdp_by_industry():
    info = statcan_rt.describe(36100491, "1.1.1.1", META[36100491])
    assert info["members"] == ["Canada", "Seasonally adjusted at annual rates", "Chained (2017) dollars", "All industries"]
    rows, _scale = statcan_rt.parse_releases(DATA[(36100491, "1.1.1.1")], info)
    table = statcan_rt.releases_table(rows, "M")
    assert table.shape == (4, 142) and table.columns[0] == pd.Timestamp("2015-03-03")
    assert _cell(table, "2014-12", "2015-03-03") == 1655573.0
    assert np.isnan(_cell(table, "2020-04", "2020-05-29")) and _cell(table, "2020-04", "2020-06-30") == 1630921.0
    assert _cell(table, "2020-04", "2026-11-30") == 1747938.0


def test_a_coordinate_is_checked_against_the_tables_dimensions():
    with pytest.raises(SpecificationError, match=r"has 4 members, one for each of Geography, Prices, Seasonal "
                                                 r"adjustment, Estimates \(the release left out\); 1.1.30 has 3"):
        statcan_rt.describe(36100431, "1.1.30", META[36100431])
    with pytest.raises(SpecificationError, match="dimension Estimates has no member 99"):
        statcan_rt.describe(36100431, "1.1.1.99", META[36100431])
    plain = json.loads(json.dumps(META[36100431]))
    plain[0]["object"]["dimension"] = [d for d in plain[0]["object"]["dimension"] if d["dimensionNameEn"] != "Release"]
    with pytest.raises(SpecificationError, match="has no Release dimension: it holds no vintages"):
        statcan_rt.describe(36100431, "1.1.1.30", plain)
    with pytest.raises(NotFoundError, match="no table 12345678"):
        statcan_rt.describe(12345678, "1", [{"status": "FAILED", "object": "Cube 12345678 not found"}])


def test_a_release_is_a_day():
    assert statcan_rt.release_date("March 03, 2015") == pd.Timestamp("2015-03-03")
    with pytest.raises(SpecificationError, match="not a release"):
        statcan_rt.release_date("2015-03-03")


def test_a_release_is_read_in_english_whatever_the_locale():
    """The desktop app's Qt sets the system's locale, under which strptime's %B read only that language's months:
    every statcan-rt:// read failed on a German or French system."""
    import locale

    before = locale.setlocale(locale.LC_TIME)
    for name in ("de_DE.UTF-8", "fr_FR.UTF-8", "de_DE.utf8", "fr_FR.utf8"):
        try:
            locale.setlocale(locale.LC_TIME, name)
            break
        except locale.Error:
            continue
    try:
        days = [statcan_rt.release_date(f"{m} 3, 2015") for m in ("January", "March", "May", "December")]
    finally:
        locale.setlocale(locale.LC_TIME, before)
    assert [d.month for d in days] == [1, 3, 5, 12] and all(d.day == 3 for d in days)
    with pytest.raises(SpecificationError, match="not a release"):
        statcan_rt.release_date("Marz 3, 2015")


@pytest.mark.parametrize("given, table, coordinate, name", [
    ("statcan-rt://gdp", 36100431, "1.1.1.30", "GDP"), ("statcan-rt://GDP_MONTHLY/", 36100491, "1.1.1.1", "GDP_MONTHLY"),
    ("statcan-rt://36100431/1.1.1.10", 36100431, "1.1.1.10", "36100431/1.1.1.10"),
    ("statcan-rt://36-10-0431-01/1.1.1.10", 36100431, "1.1.1.10", "36100431/1.1.1.10"),
    ("statcan-rt://3610043101/1.1.1.10?vintage=2020-06-30", 36100431, "1.1.1.10", "36100431/1.1.1.10")])
def test_an_address_names_one_series(given, table, coordinate, name):
    assert statcan_rt.address(given)[:3] == (table, coordinate, name)
    assert statcan_rt.ident(name) in ("gdp", "gdp_monthly", "statcan_36100431_1_1_1_10")


@pytest.mark.parametrize("given", ["statcan-rt://", "statcan-rt://GDP,GDP_INCOME", "statcan-rt://36100431",
                                   "statcan-rt://v62305752", "statcan://GDP"])
def test_an_address_that_is_not_one_series_is_refused(given):
    with pytest.raises(SpecificationError):
        statcan_rt.address(given)


# -- read_vintages ------------------------------------------------------------------------------------------------------

def test_read_vintages_gives_every_release_as_alfreds_table(statcan):
    table = read_vintages("statcan-rt://GDP")
    pd.testing.assert_frame_equal(table.values, read_vintages("statcan-rt://GDP", cache=False).values)
    assert table.variable == "gdp" and table.units == "millions of dollars (chained, on each release's base year)"
    assert "every release, 2012-11-30 to 2026-11-30" in table.source and "Open Licence" in table.license
    assert table.first_release()[pd.Period("2020Q2")] == 1820369.0
    assert table.as_of("2020-02-27")[pd.Period("2019Q4")] != table.as_of("2020-02-28")[pd.Period("2019Q4")]


def test_chosen_days_and_periods(statcan):
    table = read_vintages("statcan-rt://GDP", vintages=["2020-06-30", "2010-01-01"], start="2019Q4", end="2020Q1")
    assert list(table.values.columns) == [pd.Timestamp("2010-01-01"), pd.Timestamp("2020-06-30")]
    assert table.values.iloc[:, 0].isna().all() and "releases in force on" in table.source
    assert list(table.values.iloc[:, 1]) == [2101480.0, 2057160.0]


def test_the_cache_keeps_the_releases_and_their_units_for_a_day(statcan):
    first = read_vintages("statcan-rt://GDP")
    again = read_vintages("statcan-rt://GDP", vintages=["2020-06-30"])
    assert len(statcan) == 2 and "cached copy of Statistics Canada's answer" in again.cached
    assert again.units == first.units and "Real GDP at market prices" in again.source
    info = vintage_cache_info()
    assert list(info["series"]) == ["statcan-rt://GDP"] and not info["final"].iloc[0]
    read_vintages("statcan-rt://GDP", refresh=True)
    assert len(statcan) == 4
    assert clear_vintage_cache(series="statcan-rt://GDP") == 1


def test_a_table_statcan_does_not_have_and_statcan_not_answering(statcan, monkeypatch):
    with pytest.raises(VintageError, match="no table 36100999"):
        read_vintages("statcan-rt://36100999/1.1", cache=False)

    def down(url, body):
        raise ConnectionError("could not reach www150.statcan.gc.ca")

    monkeypatch.setattr(statcan_rt, "post", down)
    with pytest.raises(VintageError, match="could not be read for GDP: could not reach"):
        read_vintages("statcan-rt://GDP", cache=False)


def test_a_list_mixes_statcans_series_without_a_fred_key(statcan):
    assert list(read_vintages(["statcan-rt://GDP", "statcan-rt://GDP_MONTHLY"])) == ["gdp", "gdp_monthly"]


# -- Dataset.read ---------------------------------------------------------------------------------------------------------

def test_dataset_read_gives_the_latest_release_or_the_one_in_force_on_a_day(statcan):
    latest = Dataset.read("statcan-rt://GDP")
    var = latest.variables["gdp"]
    assert var.label.startswith("Real GDP at market prices") and var.units.startswith("millions of dollars")
    assert var.extra["statcan_release"] == "2026-11-30" and "the latest" in var.source and "Open Licence" in latest.meta.license
    assert var.source.endswith(latest.meta.license)  # the terms in the source line too
    then = Dataset.read("statcan-rt://GDP?vintage=2020-06-30")
    tvar = then.variables["gdp"]
    assert str(tvar.vintage.released) == "2020-05-29" and tvar.extra["statcan_release"] == "2020-05-29"
    assert then.meta.vintage == {"policy": "as_of", "date": "2020-06-30", "resolved": "2020-05-29"}
    assert then.frame["gdp"].dropna().index.astype(str).tolist() == ["2008Q4", "2012Q3", "2019Q4", "2020Q1"]
    same = Dataset.read("statcan-rt://GDP", vintage="2020-06-30")
    pd.testing.assert_frame_equal(then.frame, same.frame)
    monthly = Dataset.read("statcan-rt://36100491/1.1.1.1?vintage=2020-06-30")
    assert list(monthly.variables) == ["statcan_36100491_1_1_1_1"] and monthly.variables["statcan_36100491_1_1_1_1"].label == (
        "Canada; Seasonally adjusted at annual rates; Chained (2017) dollars; All industries")


def test_a_day_before_the_first_release_or_two_days_are_refused(statcan):
    with pytest.raises(SpecificationError, match="first release of GDP in table 36100431 was on 2012-11-30"):
        Dataset.read("statcan-rt://GDP?vintage=2010-01-01")
    with pytest.raises(SpecificationError, match="two different vintages"):
        Dataset.read("statcan-rt://GDP?vintage=2020-06-30", vintage="2021-01-01")
