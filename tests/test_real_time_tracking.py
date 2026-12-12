"""Tracking a nowcast on vintages (nowcast_tracking(vintages=), Track a nowcast's Vintages), a release calendar from
vintages (Release calendar from vintages...), and the tracking's and backtest's chart labels, on the GDP nowcast demo's
bundled ALFRED archive."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Bridge, Dataset, nowcast_tracking
from pymetrix.commands import (
    BacktestNowcasts,
    FitBridge,
    GenerateSeries,
    ImportVintages,
    LoadData,
    ReleaseCalendarFromVintages,
    Session,
    TrackNowcast,
)
from pymetrix.datasets import path
from pymetrix.demos import us_vintages_file
from pymetrix.errors import SpecificationError
from pymetrix.release_calendar import ReleaseCalendar
from pymetrix.vintage_files import read_vintage_file


@pytest.fixture(scope="module")
def session():
    s = Session()
    s.run(LoadData(str(path("us_activity")), name="monthly"))
    s.run(LoadData(str(path("us_gdp")), name="quarterly"))
    s.run(ImportVintages(us_vintages_file(), name="vintages"))
    s.run(GenerateSeries("gy", "400*dlog(gdpc1)", data="quarterly", keep_updated=True))
    s.run(GenerateSeries("payrolls", "100*dlog(payems)", data="monthly", keep_updated=True))
    s.run(GenerateSeries("retail", "100*dlog(rsafs)", data="monthly", keep_updated=True))
    s.run(ReleaseCalendarFromVintages("vintages", releases="Employment Situation: payems", name="calendar"))
    s.run(FitBridge("gy ~ payrolls + retail", low="quarterly", high="monthly", mask="2020-03 to 2021-06", name="bridge"))
    return s


def test_the_calendar_dates_each_figure_by_its_first_vintage(session):
    calendar, archive = session["calendar"], read_vintage_file(us_vintages_file())
    assert calendar.release_date("payems", "2025-06") == pd.Timestamp("2025-07-03")  # before the holiday, not a rule's 7 July
    assert calendar.release_date("gdpc1", "2025Q2") == pd.Timestamp("2025-07-30")
    assert calendar.release_of("payems") == "Employment Situation" and calendar.release_of("rsafs") == "rsafs"
    for name in archive:  # every first release, and nothing else (a vintage that only revised dates nothing)
        firsts = archive[name].first_release_dates().dropna()
        assert [calendar.release_date(name, p) for p in firsts.index] == list(firsts)
    code = ReleaseCalendarFromVintages("vintages", releases="Employment Situation: payems").to_code()
    assert code == "calendar = ReleaseCalendar.from_vintages(vintages, releases={'Employment Situation': ['payems']})"
    assert ReleaseCalendar.from_vintages(list(archive.values())).release_days() == ReleaseCalendar.from_vintages(archive).release_days()


def test_the_calendar_dialog_checks_its_vintages(session):
    assert ReleaseCalendarFromVintages("").validate(session) == ["choose the vintages (Vintages from ALFRED…, or Import vintages…)"]
    assert ReleaseCalendarFromVintages("monthly").validate(session) == [
        "monthly is not a table of vintages (Vintages from ALFRED…, or Import vintages…)"]
    assert ReleaseCalendarFromVintages("vintages").validate(session) == []


def test_tracking_on_vintages_takes_each_figure_as_first_published(session):
    common = {"low": "quarterly", "high": "monthly", "before": 91, "after": 31, "step": 0, "calendar": "calendar"}
    plain = TrackNowcast("bridge", "gy", "2025Q2", name="plain", **common)
    real = TrackNowcast("bridge", "gy", "2025Q2", vintages="vintages", title="What moved it?", name="real", **common)
    assert real.validate(session) == []
    assert "vintages=vintages" in real.to_code() and "label='What moved it?'" in real.to_code()
    assert "vintages" not in plain.to_code() and "label" not in plain.to_code()
    session.run(plain)
    session.run(real)
    archive = read_vintage_file(us_vintages_file())
    for name, as_published in (("plain", "2025-07-30"), ("real", "2025-05-02")):
        news = session[name].news
        row = news[(news["series"] == "payrolls") & (news["period"].astype(str) == "2025-04")].iloc[0]
        levels = archive["payems"].as_of(as_published)
        april = pd.Period("2025-04", "M")
        assert row["observed"] == pytest.approx(100 * np.log(levels[april] / levels[april - 1]), abs=1e-9)
    tracking = session["real"]
    assert tracking.path[["news", "revisions"]].sum(axis=1).iloc[1:].to_numpy() == pytest.approx(
        tracking.path["change"].iloc[1:].to_numpy(), abs=1e-9)  # revisions are a part of each day's change
    assert tracking.provenance.spec["vintages"] == ["gdpc1", "houst", "indpro", "payems", "pcec96", "rsafs"]  # the archive's six
    assert tracking.plot_waterfall().title == "What moved it?" and session["plain"].plot_waterfall().title.startswith("gy 2025Q2")


def test_tracking_vintages_are_checked(session):
    bad = TrackNowcast("bridge", "gy", "2025Q2", low="quarterly", high="monthly", vintages="monthly")
    assert any("table of vintages" in e for e in bad.validate(session))
    other = Dataset.from_frame(session["monthly"].frame[["payems"]].rename(columns={"payems": "jobs"}))
    with pytest.raises(SpecificationError, match="neither dataset"):
        nowcast_tracking(Bridge("gy ~ jobs"), session["quarterly"], other, "gy", "2025Q2",
                         vintages=read_vintage_file(us_vintages_file())["houst"])


def test_the_tracking_line_holds_between_release_days(session):
    figure = session["real"].plot_news_flow()
    line = next(layer for layer in figure.panels[0].layers if getattr(layer, "label", "") == "nowcast")
    assert line.y.notna().all() and len(line.y) > len(session["real"].path)  # every day, each nowcast held to the next


def test_the_backtest_label_and_footnote(session):
    run = BacktestNowcasts("bridge", "gy", "2024Q1", "2024Q2", low="quarterly", high="monthly", before=12, after=24, step=12,
                           reestimate="once", calendar="calendar", vintages="vintages", outturn="first", label="exploratory",
                           name="bt")
    assert "label='exploratory'" in run.to_code()
    session.run(run)
    figure = session["bt"].plot()
    assert figure.footnote == ("2 quarters at each horizon, 2024Q1 to 2024Q2; the model and the benchmark nowcast on the "
                               "same days.")
    assert figure.panels[0].layers[0].label == "exploratory"
