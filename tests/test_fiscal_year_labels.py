"""Fiscal years in a time column: labels naming both calendar years (``2022-23``, ``2022/23``, ``2022/2023``,
``FY2022/23``) are read as the years they name, at the fiscal frequency given (``Y-JUN``, ``Y-MAR``, ``Y-SEP``); a
plain year names the fiscal year ending in it, as pandas names them, or with ``fiscal_label="start"`` the one starting
in it, as the IMF's databases name a fiscal year that ends by June. Checked against the start and end dates written out
by hand, through Dataset.read, File → Load data… and its recorded call."""

import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.data.dataset import fiscal_year_label, to_periods
from pymetrix.errors import DataError

# each frequency's fiscal year that starts in 2022: its first and last month
SPANS = {"Y-JUN": ("2022-07", "2023-06"), "Y-MAR": ("2022-04", "2023-03"), "Y-SEP": ("2022-10", "2023-09")}


def _span(period):
    return f"{period.start_time:%Y-%m}", f"{period.end_time:%Y-%m}"


@pytest.mark.parametrize("freq", list(SPANS))
@pytest.mark.parametrize("label", ["2022-23", "2022/23", "2022/2023", "FY2022/23", " 2022 / 23 ", "2022\u201323"])
def test_labels_name_the_years_they_say(freq, label):
    periods = to_periods(pd.Series([label]), freq)
    assert periods.freqstr == freq and _span(periods[0]) == SPANS[freq]


def test_labels_across_a_century():
    periods = to_periods(pd.Series(["1998-99", "1999-00", "2000-01"]), "Y-JUN")
    assert [_span(p)[0] for p in periods] == ["1998-07", "1999-07", "2000-07"]


@pytest.mark.parametrize("freq", list(SPANS))
def test_plain_years_end_by_default_and_start_when_asked(freq):
    end = to_periods(pd.Series([2023, 2024]), freq)
    start = to_periods(pd.Series([2022, 2023]), freq, fiscal_label="start")
    named_end = to_periods(pd.Series(["2023", "2024"]), freq, fiscal_label="end")
    assert list(end) == list(start) == list(named_end)
    assert _span(end[0]) == SPANS[freq]
    # the same column read both ways: one year apart
    a, b = to_periods(pd.Series([2023]), freq)[0], to_periods(pd.Series([2023]), freq, fiscal_label="start")[0]
    assert b - a == 1 * b.freq


def test_labels_unaffected_by_fiscal_label():
    assert list(to_periods(pd.Series(["2022/23"]), "Y-MAR", fiscal_label="start")) == list(to_periods(pd.Series(["2022/23"]), "Y-MAR"))


def test_calendar_years_unchanged():
    assert [str(p) for p in to_periods(pd.Series([2022, 2023]), "Y")] == ["2022", "2023"]
    assert [str(p) for p in to_periods(pd.Series(["2000-01", "2001-02"]), "Y")] == ["2000", "2001"]  # months, as before


def test_refusals_name_the_problem():
    with pytest.raises(DataError, match=r"'2022-24'.*two consecutive years, e.g. 2022-23"):
        to_periods(pd.Series(["2022-24", "2023-24"], name="year"), "Y-JUN")
    with pytest.raises(DataError, match="holds fiscal years.*Y-MAR for April-March"):
        to_periods(pd.Series(["2022-23"], name="year"), "Y")
    with pytest.raises(DataError, match="fiscal_label='start' is for fiscal years"):
        to_periods(pd.Series([2023]), "Y", fiscal_label="start")
    with pytest.raises(DataError, match="fiscal_label='start' is for plain years"):
        to_periods(pd.Series(["2023Q1"]), "Q", fiscal_label="start")
    with pytest.raises(DataError, match="fiscal_label='begin'"):
        to_periods(pd.Series([2023]), "Y-JUN", fiscal_label="begin")


def test_fiscal_year_label():
    assert fiscal_year_label("2022/23") == (2022, 2023)
    assert fiscal_year_label("1999-00") == (1999, 2000)
    assert fiscal_year_label("2022-12") == (2022, 2112)  # a month as text: not consecutive, so not a fiscal year
    assert fiscal_year_label("2022") is None and fiscal_year_label("2022Q1") is None


def test_read_and_load_dialog_replay(tmp_path):
    from pymetrix.commands import LoadData, Session

    path = tmp_path / "imf.csv"
    path.write_text("year,gdp\n2022,1.0\n2023,2.0\n")
    data = Dataset.read(str(path), time="year", freq="Y-MAR", fiscal_label="start")
    assert _span(data.frame.index[0]) == SPANS["Y-MAR"]
    load = data.meta.extra["loads"][-1]
    assert load["options"]["fiscal_label"] == "start" and any("starting in them" in n for n in load["notes"])

    step = LoadData(str(path), time="year", freq="Y-MAR", fiscal_label="start", name="d")
    assert "fiscal_label='start'" in step.to_code()
    s = Session()
    s.run(step)
    pd.testing.assert_frame_equal(s["d"].frame, data.frame)
    # the default is left out of the recorded call: a load written before the option reads as it did
    assert "fiscal_label" not in LoadData(str(path), time="year", freq="Y-MAR", name="d").to_code()
    assert "fiscal_label" not in LoadData(str(path), time="year", freq="Y", fiscal_label="start", name="d").to_code()

    labels = tmp_path / "abs.csv"
    labels.write_text("year,gdp\n2022-23,1.0\n2023-24,2.0\n")
    assert list(Dataset.read(str(labels), time="year", freq="Y-JUN").frame.index) == list(
        Dataset.read(str(path), time="year", freq="Y-JUN", fiscal_label="start").frame.index)


def test_chain_linking_reference_reads_a_label():
    from pymetrix.indexnumbers import _year_of

    class Vol:
        start = 4

    assert _year_of(Vol(), "2020/21") == _year_of(Vol(), "FY2020/21") == 2021
    with pytest.raises(Exception, match="not a year"):
        _year_of(Vol(), "2020/22")


@pytest.mark.parametrize("bad", ["2022-24", "2022/21", "FY2022/2024"])
def test_a_bad_label_is_refused_at_its_own_row(tmp_path, bad):
    # the good label before it is not blamed: pandas cannot read it either, but it is not the problem
    path = tmp_path / "data.csv"
    path.write_text(f"year,y\n2021-22,1\n{bad},2\n")
    with pytest.raises(DataError, match=rf"'{bad}' in row 3 of data.csv.*two consecutive years, e.g. 2022-23"):
        Dataset.read(str(path), time="year", freq="Y-JUN")


def test_months_shaped_like_labels_are_still_months():
    assert [str(p) for p in to_periods(pd.Series(["2011-01", "2011-07", "2011-12"]), "Y-JUN")] == ["2011", "2012", "2012"]


def test_labels_without_a_frequency_say_what_to_give():
    with pytest.raises(DataError, match=r"'year' holds fiscal years \('2022-23'...\): give freq= .*Y-MAR"):
        to_periods(pd.Series(["2022-23", "2023-24"], name="year"), None)
    with pytest.raises(DataError, match="^freq= is required"):  # months, or anything else: as before
        to_periods(pd.Series(["2011-12", "2012-01"]), None)


@pytest.mark.parametrize("freq", list(SPANS))
def test_the_load_notes_say_how_plain_fiscal_years_were_read(tmp_path, freq):
    path = tmp_path / "plain.csv"
    path.write_text("year,y\n2023,1\n2024,2\n")
    notes = Dataset.read(str(path), time="year", freq=freq).meta.extra["loads"][-1]["notes"]
    start = pd.Period("2023", freq=freq).start_time
    assert any(f"ending in them (2023 is the {freq} year from {start:%B %Y})" in n and "fiscal_label='start'" in n
               for n in notes)
    calendar = Dataset.read(str(path), time="year", freq="Y").meta.extra["loads"][-1]
    assert not any("fiscal" in n for n in calendar.get("notes", []))  # calendar years: nothing to say


def test_chain_linking_reference_reads_a_dashed_label():
    from pymetrix.indexnumbers import _year_of

    class Vol:
        start = 4

    assert _year_of(Vol(), "2020-21") == _year_of(Vol(), "FY2020-21") == _year_of(Vol(), "2020/21") == 2021
    with pytest.raises(Exception, match="not a year"):
        _year_of(Vol(), "2020-22")
