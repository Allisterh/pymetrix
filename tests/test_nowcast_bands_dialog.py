"""The Nowcast with bands dialog (pymetrix.commands.nowcast_evaluation.NowcastBands): a model's nowcast with a normal
band, or with a band from a backtest's past errors (NowcastDensity.with_past_errors).

The dialog's code is the API's call (``model.nowcast_density(...)``, then ``.with_past_errors(backtest, days=...)``)
and gives what calling it directly gives; a bridge equation takes the data as known on the day, a dynamic factor model
only the series; validation says what is missing, and refuses a coverage the backtest has too few errors for; the
project round-trips."""

import pytest

from pymetrix import Bridge, Dataset, nowcast_backtest
from pymetrix.commands import BacktestNowcasts, FitBridge, FitDynamicFactor, NowcastBands, Session
from pymetrix.testing import check_project, fingerprint

pytestmark = pytest.mark.filterwarnings("ignore:EM reached maximum number of iterations")
QUARTERS = ("2015Q1", "2024Q4")  # 40 quarters: enough errors for a 90% band (19)


@pytest.fixture(scope="module")
def session():
    q = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)")
    s = Session()
    s.objects.update(quarterly=q, monthly=m)
    s.run(FitBridge("gy ~ gr + gip", "quarterly", high="monthly", name="bridge"))
    s.run(BacktestNowcasts("bridge", "gy", *QUARTERS, low="quarterly", high="monthly", before=30, after=0, step=30,
                           reestimate="once", benchmark="none", name="bt"))
    return s


def test_the_band_from_past_errors_is_the_api_s(session):
    cmd = NowcastBands("bridge", low="quarterly", high="monthly", backtest="bt", days=0, coverage=0.9, name="bands")
    assert cmd.validate(session) == []
    assert cmd.to_code() == ("bands = bridge.nowcast_density(quarterly, monthly).with_past_errors(bt, days=0)")
    result = session.run(cmd)
    q, m = session["quarterly"], session["monthly"]
    bridge = Bridge("gy ~ gr + gip").fit(q, m)
    bt = nowcast_backtest(bridge, q, m, "gy", quarters=QUARTERS, days=(-30, 0), step=30, reestimate="once", benchmark=None)
    direct = bridge.nowcast_density(q, m).with_past_errors(bt, days=0)
    assert result.bands == "past errors" and fingerprint(result.to_frame()) == fingerprint(direct.to_frame())
    errors = sorted(bt.errors(0))
    lower, upper = result.interval().iloc[0]  # 40 errors at 90%: the 2nd and 39th smallest
    assert lower == pytest.approx(result.forecast.iloc[0] + errors[1]) and upper == pytest.approx(result.forecast.iloc[0] + errors[38])
    assert "band from past nowcast errors" in result.bands_text()


def test_a_normal_band_and_a_factor_model(session):
    normal = session.run(NowcastBands("bridge", low="quarterly", high="monthly", bands="normal", coverage=0.8, name="normal"))
    assert normal.bands == "normal"
    assert fingerprint(normal.to_frame()) == fingerprint(session["bridge"].nowcast_density(session["quarterly"], session["monthly"],
                                                                                           coverage=0.8).to_frame())
    session.run(FitDynamicFactor("gr, gip", high="monthly", quarterly="gy", low="quarterly", name="dfm"))
    cmd = NowcastBands("dfm", variable="gy", bands="normal", name="dfm_band")
    assert cmd.to_code() == "dfm_band = dfm.nowcast_density('gy')"
    assert fingerprint(session.run(cmd).to_frame()) == fingerprint(session["dfm"].nowcast_density("gy").to_frame())
    with_errors = session.run(NowcastBands("dfm", variable="gy", backtest="bt", days=0, coverage=0.5, name="dfm_errors"))
    assert with_errors.bands == "past errors"


def test_validation_says_what_is_missing(session):
    assert NowcastBands("", low="quarterly").validate(session) == ["choose the nowcasting model"]
    assert NowcastBands("monthly", low="quarterly").validate(session)[0].startswith("monthly is not a bridge equation")
    assert NowcastBands("bridge").validate(session) == ["choose the quarterly data, as known on the day"]
    assert NowcastBands("bridge", low="quarterly", high="monthly").validate(session)[0].startswith("choose the backtest")
    assert NowcastBands("bridge", low="quarterly", high="monthly", backtest="monthly").validate(session) == ["monthly is not a nowcast backtest"]
    assert NowcastBands("bridge", low="quarterly", high="monthly", backtest="bt", coverage=0.99).validate(session)[0].startswith(
        "a 99% band from past errors needs at least 199 errors")
    assert NowcastBands("bridge", low="quarterly", high="monthly", bands="normal", through="soon").validate(session)  # not a quarter
    if "dfm" in session.objects:
        assert NowcastBands("dfm", bands="normal").validate(session) == ["name the quarterly series to nowcast: one of gy"]


def test_the_project_round_trips(session, tmp_path):
    check_project(session, NowcastBands("bridge", low="quarterly", high="monthly", backtest="bt", coverage=0.8, name="round"), tmp_path)
