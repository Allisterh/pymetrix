"""The real-time fields of the nowcast backtest and tracking dialogs (pymetrix.commands.nowcast_evaluation): a release
calendar, vintages, the outturn scored against and weekly data.

For each: the dialog's generated code, replayed in a fresh session, gives what nowcast_backtest or nowcast_tracking
called directly gives, on the crafted calendar, vintages and weekly data of test_nowcast_realtime and
test_nowcast_weekly; validation refuses a release outturn without vintages; the project round-trips; a dialog with
the fields left empty writes the call it wrote before."""

import numpy as np
import pandas as pd
import pytest
from test_nowcast_weekly import _weekly

from pymetrix import Bridge, Dataset, nowcast_backtest, nowcast_tracking
from pymetrix.commands import BacktestNowcasts, FitBridge, Session, TrackNowcast
from pymetrix.nowcast_weekly import join_monthly, weekly_to_monthly
from pymetrix.release_calendar import ReleaseCalendar
from pymetrix.testing import check_project, fingerprint
from pymetrix.vintages import VintageTable

pytestmark = pytest.mark.filterwarnings("ignore:EM reached maximum number of iterations")
SPEC = Bridge("gy ~ gr + pmi")
SHORT = dict(before=40, after=0, step=40, benchmark="none")  # few days: fast
API_SHORT = dict(days=(-40, 0), step=40, benchmark=None)


@pytest.fixture(scope="module")
def data():
    q = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    return q, m


@pytest.fixture(scope="module")
def calendar():
    """As in test_nowcast_realtime: the lags' calendar, with retail sales published a week later than its lag says."""
    cal = ReleaseCalendar.from_lags(Dataset.example("sample_monthly"), Dataset.example("sample_macro"),
                                    releases={"Employment situation": ["emp"]})
    late = cal.table.copy()
    late.loc[late["series"] == "retail", "date"] += pd.Timedelta(days=7)
    return ReleaseCalendar(late, cal.releases)


@pytest.fixture(scope="module")
def vintages(data):
    """As in test_nowcast_realtime: vintages of y (gy = 400*dlog(y) is recomputed in each), and of retail."""
    q, m = data
    y = q.frame["y"]
    v = pd.DataFrame({"2022-11-15": (y * 1.02).where(y.index <= pd.Period("2022Q3")), "2023-05-01": (y * 1.01).where(y.index <= pd.Period("2023Q1")),
                      "2023-08-01": (y * 0.99).where(y.index <= pd.Period("2023Q2")), "2023-11-01": y})
    r = m.frame["retail"]
    w = pd.DataFrame({"2022-12-20": (r * 0.98).where(r.index <= pd.Period("2022-11", "M")), "2023-09-15": r})
    return VintageTable("y", v), VintageTable("retail", w)


def _session(q, m, **objects):
    s = Session()
    s.objects.update(quarterly=q, monthly=m, **objects)
    s.run(FitBridge("gy ~ gr + pmi", "quarterly", high="monthly"))
    return s


def _replayed(s, command):
    """The dialog's generated code run in a fresh session holding the same objects: the object it makes."""
    fresh = Session()
    fresh.objects.update({k: v for k, v in s.objects.items() if k != command.name})
    fresh.run_code(command.to_code())
    return fresh[command.name]


def _same(dialog, replayed, direct):
    assert fingerprint(dialog) == fingerprint(replayed) == fingerprint(direct)


def test_the_fields_left_empty_write_the_call_as_before():
    bt = BacktestNowcasts("bridge", "gy", "2023Q3", "2023Q4", low="quarterly", high="monthly")
    assert bt.to_code() == "nowcast_bt = nowcast_backtest(bridge, quarterly, monthly, 'gy', ('2023Q3', '2023Q4'))"
    track = TrackNowcast("bridge", "gy", "2024Q4", low="quarterly", high="monthly")
    assert track.to_code() == "tracking = nowcast_tracking(bridge, quarterly, monthly, 'gy', '2024Q4')"


def test_backtest_with_a_release_calendar(data, calendar):
    q, m = data
    s = _session(q, m, cal=calendar)
    bt = BacktestNowcasts("bridge", "gy", "2023Q3", "2023Q4", low="quarterly", high="monthly", calendar="cal", **SHORT)
    assert bt.validate(s) == []
    assert bt.to_code().endswith("step=40, benchmark=None, calendar=cal)")
    direct = nowcast_backtest(SPEC, q, m, "gy", ("2023Q3", "2023Q4"), calendar=calendar, **API_SHORT)
    _same(s.run(bt), _replayed(s, bt), direct)
    plain = nowcast_backtest(SPEC, q, m, "gy", ("2023Q3", "2023Q4"), **API_SHORT)
    assert not np.allclose(plain.nowcasts["nowcast"], direct.nowcasts["nowcast"])  # the calendar matters here


def test_backtest_with_vintages_scored_against_the_first_release(data, vintages):
    q, m = data
    vy, _ = vintages
    s = _session(q, m, vy=vy)
    bt = BacktestNowcasts("bridge", "gy", "2023Q1", "2023Q2", low="quarterly", high="monthly", vintages="vy", outturn="first", **SHORT)
    assert bt.validate(s) == []
    assert bt.to_code().endswith("vintages=vy, outturn='first')")
    direct = nowcast_backtest(SPEC, q, m, "gy", ("2023Q1", "2023Q2"), vintages=vy, outturn="first", **API_SHORT)
    _same(s.run(bt), _replayed(s, bt), direct)
    assert "vintage" in direct.nowcasts.columns and direct.provenance.spec["outturn"].startswith("first release")


def test_backtest_with_several_vintage_tables_and_the_kth_release(data, vintages):
    q, m = data
    vy, vr = vintages
    s = _session(q, m, vy=vy, vr=vr)
    bt = BacktestNowcasts("bridge", "gy", "2023Q1", "2023Q2", low="quarterly", high="monthly", vintages="vy, vr", outturn="release",
                          release=2, **SHORT)
    assert bt.validate(s) == []
    assert bt.to_code().endswith("vintages=[vy, vr], outturn=2)")
    direct = nowcast_backtest(SPEC, q, m, "gy", ("2023Q1", "2023Q2"), vintages={"y": vy, "retail": vr}, outturn=2, **API_SHORT)
    _same(s.run(bt), _replayed(s, bt), direct)
    latest = BacktestNowcasts("bridge", "gy", "2023Q1", "2023Q2", low="quarterly", high="monthly", vintages="vy, vr", **SHORT)
    assert latest.to_code().endswith("vintages=[vy, vr])")  # the latest data: no outturn=


def test_backtest_with_weekly_data(data):
    q, m = data
    weekly = _weekly()
    joined = join_monthly(m, weekly_to_monthly(weekly))
    s = _session(q, m, weekly=weekly, joined=joined)
    s.run(FitBridge("gy ~ gr + claims", "quarterly", high="joined", name="wbridge"))
    bt = BacktestNowcasts("wbridge", "gy", "2024Q3", "2024Q4", low="quarterly", high="monthly", weekly="weekly", **SHORT)
    assert bt.validate(s) == []
    assert bt.to_code().endswith("weekly=weekly)")
    direct = nowcast_backtest(Bridge("gy ~ gr + claims"), q, m, "gy", ("2024Q3", "2024Q4"), weekly=weekly, **API_SHORT)
    _same(s.run(bt), _replayed(s, bt), direct)
    assert "weekly" in direct.provenance.spec


def test_tracking_with_a_release_calendar_and_weekly_data(data, calendar):
    q, m = data
    weekly = _weekly()
    s = _session(q, m, cal=calendar, weekly=weekly)
    track = TrackNowcast("bridge", "gy", "2024Q4", low="quarterly", high="monthly", before=60, after=20, step=20, calendar="cal")
    assert track.validate(s) == []
    assert track.to_code().endswith("step=20, calendar=cal)")
    direct = nowcast_tracking(SPEC, q, m, "gy", "2024Q4", days=(-60, 20), step=20, calendar=calendar)
    _same(s.run(track), _replayed(s, track), direct)
    weekly_track = TrackNowcast("bridge", "gy", "2024Q4", low="quarterly", high="monthly", before=60, after=20, step=20, weekly="weekly",
                                name="weekly_tracking")
    assert weekly_track.validate(s) == []
    assert weekly_track.to_code().endswith("step=20, weekly=weekly)")
    direct = nowcast_tracking(SPEC, q, m, "gy", "2024Q4", days=(-60, 20), step=20, weekly=weekly)
    _same(s.run(weekly_track), _replayed(s, weekly_track), direct)
    assert "weekly" in direct.provenance.spec


def test_tracking_on_the_calendars_release_days(data, calendar):
    """Every 0 days: on the calendar's release days, as the API's step=0; refused without a calendar. The field's
    default (7) and the steps saved before are unchanged."""
    from pymetrix.forms import form_spec

    q, m = data
    s = _session(q, m, cal=calendar)
    step = next(spec for spec in form_spec(TrackNowcast) if spec.name == "step")
    assert step.default == 7 and step.min == 0
    refused = TrackNowcast("bridge", "gy", "2024Q4", low="quarterly", high="monthly", before=60, after=20, step=0).validate(s)
    assert len(refused) == 1 and "release calendar" in refused[0]
    track = TrackNowcast("bridge", "gy", "2024Q4", low="quarterly", high="monthly", before=60, after=20, step=0, calendar="cal")
    assert track.validate(s) == []
    assert track.to_code().endswith("step=0, calendar=cal)")
    direct = nowcast_tracking(SPEC, q, m, "gy", "2024Q4", days=(-60, 20), step=0, calendar=calendar)
    _same(s.run(track), _replayed(s, track), direct)
    weekly = TrackNowcast("bridge", "gy", "2024Q4", low="quarterly", high="monthly", before=60, after=20)
    assert weekly.to_code().endswith("days=(-60, 20))")  # the default step (7) is left out, as before
    assert TrackNowcast("bridge", "gy", "2024Q4", low="quarterly", high="monthly", step=14).to_code().endswith("step=14)")


def test_validation(data, calendar, vintages):
    q, m = data
    vy, vr = vintages
    s = _session(q, m, cal=calendar, vy=vy, vr=vr, vy2=vy)
    base = dict(low="quarterly", high="monthly", **SHORT)
    for outturn in ("first", "release"):
        errors = BacktestNowcasts("bridge", "gy", "2023Q1", "2023Q2", outturn=outturn, **base).validate(s)
        assert len(errors) == 1 and "reads each quarter's releases from vintages" in errors[0]
    assert BacktestNowcasts("bridge", "gy", "2023Q1", "2023Q2", calendar="quarterly", **base).validate(s) == ["quarterly is not a release calendar"]
    assert BacktestNowcasts("bridge", "gy", "2023Q1", "2023Q2", weekly="cal", **base).validate(s) == ["cal is not a dataset"]
    assert BacktestNowcasts("bridge", "gy", "2023Q1", "2023Q2", vintages="cal", **base).validate(s)[0].startswith("cal is not a table of vintages")
    assert BacktestNowcasts("bridge", "gy", "2023Q1", "2023Q2", vintages="zz", **base).validate(s) == ["no object named 'zz'"]
    assert BacktestNowcasts("bridge", "gy", "2023Q1", "2023Q2", vintages="vy, vy2", **base).validate(s) == [
        "vy and vy2 are both vintages of y: choose one"]
    other = VintageTable("zz", vy.values)
    s.objects["vz"] = other
    assert BacktestNowcasts("bridge", "gy", "2023Q1", "2023Q2", vintages="vz", **base).validate(s) == [
        "vz holds the vintages of zz, which is in neither dataset"]
    assert TrackNowcast("bridge", "gy", "2024Q4", low="quarterly", high="monthly", calendar="vy").validate(s) == ["vy is not a release calendar"]


def _as_dataset(table):
    """A vintage table's values as a dataset (a column v<yyyymmdd> per vintage): saved with the project."""
    frame = table.values.copy()
    frame.columns = [f"v{d:%Y%m%d}" for d in frame.columns]
    frame.index.name = "time"
    return Dataset.from_frame(frame)


def test_the_project_round_trips(data, vintages, tmp_path):
    """The calendar and the vintage tables are made by recorded code from saved data, so the reopened project
    rebuilds them before the dialogs' steps."""
    q, m = data
    vy, vr = vintages
    s = _session(q, m, vydata=_as_dataset(vy), vrdata=_as_dataset(vr), weekly=_weekly())
    s.run_code("from pymetrix.release_calendar import ReleaseCalendar\n"
               "from pymetrix.vintages import VintageTable\n"
               "cal = ReleaseCalendar.from_lags(monthly, quarterly)\n"
               "vy = VintageTable('y', vydata.frame.rename(columns=lambda c: c[1:]))\n"
               "vr = VintageTable('retail', vrdata.frame.rename(columns=lambda c: c[1:]))")
    pd.testing.assert_frame_equal(s["vy"].values, vy.values)
    check_project(s, BacktestNowcasts("bridge", "gy", "2023Q1", "2023Q2", low="quarterly", high="monthly", calendar="cal", vintages="vy, vr",
                                      outturn="release", release=1, weekly="weekly", **SHORT), tmp_path)
    check_project(s, TrackNowcast("bridge", "gy", "2024Q4", low="quarterly", high="monthly", before=60, after=20, step=20, calendar="cal",
                                  weekly="weekly"), tmp_path)
