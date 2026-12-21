"""Release calendars from providers: FRED's release dates (from synthetic responses in FRED's format, never the network
unless FRED_API_KEY is set) and weekday and holiday rules, against days worked out by hand."""

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.release_calendar import ReleaseCalendar, ReleaseCalendarError
from pymetrix.vintages import VintageError

FIXTURES = Path(__file__).parent / "fixtures" / "connectors" / "fred_releases"
KEY = "fakekey0123456789abcdef0123456789"


@pytest.fixture()
def fred(monkeypatch):
    """FRED's answers from the synthetic responses; the URLs asked for."""
    from pymetrix import connectors
    from pymetrix.ext import connectors as ext

    asked: list[str] = []

    def fake(url: str) -> bytes:
        asked.append(url)
        assert url.startswith("https://api.stlouisfed.org/fred/")
        path, _, query = url[len("https://api.stlouisfed.org/fred/"):].partition("?")
        args = dict(p.split("=", 1) for p in query.split("&"))
        name = {"series": f"series_{args.get('series_id')}.json", "series/release": f"release_{args.get('series_id')}.json",
                "release/dates": f"dates_{args.get('release_id')}.json"}[path]
        if not (FIXTURES / name).exists():
            return json.dumps({"error_code": 400, "error_message": f"Bad Request. The series does not exist. api_key={args['api_key']}"}).encode()
        return (FIXTURES / name).read_bytes()

    monkeypatch.setattr(ext, "_get", fake)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    connectors.set_api_key("fred", KEY)
    yield asked
    connectors.set_api_key("fred", None)


def test_a_calendar_from_freds_release_dates(fred):
    cal = ReleaseCalendar.from_fred({"emp": "PAYEMS", "unrate": "UNRATE", "gdp": "GDPC1", "jolts": "JTSJOL"})
    # each day publishes the latest period ended before it: the Employment Situation of 4 December, November's payrolls
    assert cal.release_date("emp", "2026-11") == pd.Timestamp("2026-12-04")
    assert cal.release_date("emp", "2025-12") == pd.Timestamp("2026-01-09") and cal.release_date("unrate", "2026-06") == pd.Timestamp("2026-07-02")
    # scheduled days to come: December's on 8 January 2027
    assert cal.release_date("emp", "2026-12") == pd.Timestamp("2027-01-08") and cal.release_date("emp", "2027-01") == pd.Timestamp("2027-02-05")
    # GDP: three estimates a quarter, the first kept (the advance estimate)
    assert cal.release_date("gdp", "2025Q4") == pd.Timestamp("2026-01-29") and cal.release_date("gdp", "2026Q3") == pd.Timestamp("2026-10-29")
    assert cal.release_date("gdp", "2026Q4") == pd.Timestamp("2027-01-28")
    assert (cal.table["series"] == "gdp").sum() == 5
    # job openings come out two months after the month: the series' latest figure (October, by 8 December) says so
    assert cal.release_date("jolts", "2026-10") == pd.Timestamp("2026-12-08") and cal.release_date("jolts", "2026-11") == pd.Timestamp("2027-01-05")
    # releases: payrolls and unemployment in one, each release's days read once
    assert cal.release_of("emp") == cal.release_of("unrate") == "Employment Situation"
    assert set(cal.releases["Employment Situation"]) == {"emp", "unrate"}
    dates = [u for u in fred if "/release/dates?" in u]
    assert len(dates) == 3 and all("include_release_dates_with_no_data=true" in u and "realtime_end=9999-12-31" in u for u in dates)
    # the key: in the requests only
    assert all(f"api_key={KEY}" in u for u in fred)
    assert KEY not in repr(cal) and KEY not in cal.source and KEY not in str(cal.summary()) and KEY not in cal.table.to_csv()
    # IDs alone are named as fred:// names them; a window of days narrows them
    narrow = ReleaseCalendar.from_fred(["PAYEMS"], start="2026-06-01", end="2026-12-31")
    assert narrow.series == ["payems"] and "realtime_start=2026-06-01" in fred[-1] and "realtime_end=2026-12-31" in fred[-1]


def test_freds_calendar_dates_the_data(fred):
    m = Dataset.example("sample_monthly")
    cal = ReleaseCalendar.from_fred({"emp": "PAYEMS"})
    frame = m.frame.reindex(pd.period_range("2025-01", "2026-12", freq="M"))
    later = Dataset.from_frame(frame.ffill(), variables=m.variables)
    known = later.as_of("2026-12-03", calendar=cal)
    assert known.frame["emp"].last_valid_index() == pd.Period("2026-10", "M")
    assert later.as_of("2026-12-04", calendar=cal).frame["emp"].last_valid_index() == pd.Period("2026-11", "M")


def test_freds_errors_never_show_the_key(fred, monkeypatch):
    from pymetrix import connectors

    with pytest.raises(VintageError) as info:
        ReleaseCalendar.from_fred(["NOPE"])
    assert "does not exist" in str(info.value) and KEY not in str(info.value)
    with pytest.raises(ReleaseCalendarError, match="monthly, quarterly and annual"):
        ReleaseCalendar.from_fred(["DFF"])
    connectors.set_api_key("fred", None)
    with pytest.raises(VintageError, match="a release calendar from FRED needs a FRED API key"):
        ReleaseCalendar.from_fred(["PAYEMS"])


_FRED_KEY = os.environ.get("FRED_API_KEY")  # read at import: tests/conftest.py takes it away from every test


@pytest.mark.network  # reads FRED itself: the network guard would refuse it whenever a key is set
@pytest.mark.skipif(not _FRED_KEY, reason="reads FRED: needs FRED_API_KEY")
def test_freds_live_release_calendar(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", _FRED_KEY)  # given back for this test only, as conftest's _no_fred_key asks
    cal = ReleaseCalendar.from_fred({"emp": "PAYEMS", "gdp": "GDPC1"}, start="2024-01-01")
    assert cal.release_of("emp") == "Employment Situation"
    assert cal.release_date("emp", "2024-06") == pd.Timestamp("2024-07-05")  # the Employment Situation for June 2024
    assert cal.release_date("gdp", "2024Q2") == pd.Timestamp("2024-07-25")  # the advance estimate
    assert os.environ["FRED_API_KEY"] not in repr(cal.table.to_dict())


@pytest.mark.parametrize(("rule", "period", "day"), [
    ("first Friday", "2025-01", "2025-02-07"),            # 1 February 2025 is a Saturday
    ("about the 28th", "2025-05", "2025-06-30"),          # 28 June 2025 is a Saturday: the next business day
    ("first business day", "2025-06", "2025-07-01"),
    ("first business day", "2025-12", "2026-01-02"),      # New Year's Day
    ("last Thursday", "2025Q1", "2025-04-24"),            # quarters: the month after the quarter
    ("third Wednesday", "2025-10", "2025-11-19"),
    ("day 4", "2025-06", "2025-07-07"),                   # Independence Day, a Friday: Monday
    ("10th business day", "2025-08", "2025-09-15"),       # Labor Day not counted
    ("last business day", "2025-11", "2025-12-31"),
    ("first Friday, 2 months after", "2025-01", "2025-03-07"),
    ("day 31", "2025-01", "2025-02-28"),                  # a short month: its last day
])
def test_release_rules_give_the_days_worked_out_by_hand(rule, period, day):
    freq = "Q" if "Q" in period else "M"
    cal = ReleaseCalendar.from_rules({"x": rule}, period, str(pd.Period(period, freq) + 1))
    assert cal.release_date("x", period) == pd.Timestamp(day)


def test_rules_holidays_releases_and_errors():
    cal = ReleaseCalendar.from_rules({"x": "day 4"}, "2025-06", "2025-06", holidays=None)
    assert cal.release_date("x", "2025-06") == pd.Timestamp("2025-07-04")
    own = ReleaseCalendar.from_rules({"x": "day 4"}, "2025-06", "2025-06", holidays=["2025-07-04", "2025-07-07"])
    assert own.release_date("x", "2025-06") == pd.Timestamp("2025-07-08")
    both = ReleaseCalendar.from_rules({"pmi": "first business day", "emp": "first Friday"}, "2024-01", "2025-03",
                                      releases={"surveys and jobs": ["pmi", "emp"]})
    assert both.release_of("pmi") == "surveys and jobs" and len(both.table) == 30
    assert "first business day" in both.source
    m = Dataset.example("sample_monthly")
    assert m.as_of("2025-02-02", calendar=both).frame["pmi"].last_valid_index() == pd.Period("2024-12", "M")
    assert m.as_of("2025-02-03", calendar=both).frame["pmi"].last_valid_index() == pd.Period("2025-01", "M")
    merged = both.merge(ReleaseCalendar.from_lags(m))  # rules for some series, lags for the rest
    assert merged.release_date("pmi", "2025-01") == pd.Timestamp("2025-02-01")  # the lags' (the later calendar wins)
    for bad in ("second to last Friday", "day 40", "sixth Monday"):
        with pytest.raises(ReleaseCalendarError, match="not a release rule"):
            ReleaseCalendar.from_rules({"x": bad}, "2025-01", "2025-02")
    with pytest.raises(ReleaseCalendarError, match="one frequency"):
        ReleaseCalendar.from_rules({"x": "first Friday"}, "2025-01", "2025Q4")
    with pytest.raises(ReleaseCalendarError, match="holidays"):
        ReleaseCalendar.from_rules({"x": "first Friday"}, "2025-01", "2025-02", holidays="Narnia")


# bank holidays in England and Wales (gov.uk's lists), and TARGET2's closing days (the ECB's), year by year
UK = {
    1995: ["01-02", "04-14", "04-17", "05-08", "05-29", "08-28", "12-25", "12-26"],          # VE Day for early May
    2002: ["01-01", "03-29", "04-01", "05-06", "06-03", "06-04", "08-26", "12-25", "12-26"],  # Golden Jubilee
    2012: ["01-02", "04-06", "04-09", "05-07", "06-04", "06-05", "08-27", "12-25", "12-26"],  # Diamond Jubilee
    2020: ["01-01", "04-10", "04-13", "05-08", "05-25", "08-31", "12-25", "12-28"],          # VE Day on a Friday
    2021: ["01-01", "04-02", "04-05", "05-03", "05-31", "08-30", "12-27", "12-28"],          # Christmas on a Saturday
    2022: ["01-03", "04-15", "04-18", "05-02", "06-02", "06-03", "08-29", "09-19", "12-26", "12-27"],
    2023: ["01-02", "04-07", "04-10", "05-01", "05-08", "05-29", "08-28", "12-25", "12-26"],  # the coronation
    2026: ["01-01", "04-03", "04-06", "05-04", "05-25", "08-31", "12-25", "12-28"],
}
TARGET = {2000: ["01-01", "04-21", "04-24", "05-01", "12-25", "12-26", "12-31"],
          2024: ["01-01", "03-29", "04-01", "05-01", "12-25", "12-26"],
          2026: ["01-01", "04-03", "04-06", "05-01", "12-25", "12-26"]}


@pytest.mark.reference("ReleaseCalendar", ref="gov.uk bank holidays; ECB TARGET2 closing days", what="from_rules' UK and TARGET "
                       "holidays, year by year, moved and one-off days included", tol="exact")
@pytest.mark.parametrize(("which", "year"), [("UK", y) for y in UK] + [("TARGET", y) for y in TARGET])
def test_uk_and_target_holidays_are_the_published_lists(which, year):
    from pymetrix.release_calendar import _holidays

    days = _holidays(which, pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31"))
    assert sorted(str(d.date()) for d in days) == [f"{year}-{d}" for d in (UK if which == "UK" else TARGET)[year]]


def test_rules_skip_uk_and_target_holidays():
    rules = {"x": "first business day", "y": "first Monday", "z": "day 26"}
    us = ReleaseCalendar.from_rules(rules, "2024-04", "2024-12")
    uk = ReleaseCalendar.from_rules(rules, "2024-04", "2024-12", holidays="UK")
    ea = ReleaseCalendar.from_rules(rules, "2024-04", "2024-12", holidays="target")
    assert [c.release_date("x", "2024-04") for c in (us, uk, ea)] == [pd.Timestamp("2024-05-01")] * 2 + [pd.Timestamp("2024-05-02")]
    assert uk.release_date("y", "2024-04") == pd.Timestamp("2024-05-07")  # the early May bank holiday
    assert us.release_date("y", "2024-04") == pd.Timestamp("2024-05-06")
    assert uk.release_date("z", "2024-07") == pd.Timestamp("2024-08-27")  # the summer bank holiday
    assert us.release_date("z", "2024-11") == pd.Timestamp("2024-12-26") and ea.release_date("z", "2024-11") == pd.Timestamp("2024-12-27")
