"""Dialogs for the newer nowcasting tools (pymetrix.commands.nowcast_tools): the quantile bridge and its growth-at-risk
nowcast, targeted predictors, the mixed-frequency BVAR, weekly data made monthly, ALFRED vintages and revision
analysis, a release calendar from a table and FRED-MD transformation codes.

For each: the dialog's generated code, replayed in a fresh session, gives what the API called directly gives (the
window's fingerprint, or the numbers); the project round-trips; the menus, Next steps and display names."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import (Dataset, MixedFrequencyBVAR, QuantileBridge, ReleaseCalendar, TargetedPredictors, apply_tcodes, read_vintages,
                      revision_analysis, weekly_to_monthly)
from pymetrix.commands import (AnalyseRevisions, ApplyTransformCodes, BacktestNowcasts, FitMixedFrequencyBVAR, FitQuantileBridge,
                               FitTargetedPredictors, NowcastQuantiles, ReadVintages, ReleaseCalendarFromFred, ReleaseCalendarFromRules,
                               ReleaseCalendarFromTable, Session, WeeklyToMonthly)
from pymetrix.metadata import Variable
from pymetrix.testing import check_project, fingerprint

pytestmark = pytest.mark.filterwarnings("ignore:EM reached maximum number of iterations")
FIXTURES = Path(__file__).parent / "fixtures" / "connectors"


@pytest.fixture(scope="module")
def data():
    q = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    return q, m


def _session(**objects):
    s = Session()
    s.objects.update(objects)
    return s


def _replayed(command, **objects):
    """The dialog's generated code run in a fresh session holding ``objects``: the object it makes."""
    s = _session(**objects)
    s.run_code(command.to_code())
    return s[command.name]


def _same(a, b):
    assert fingerprint(a) == fingerprint(b)


def test_quantile_bridge_and_its_growth_at_risk_nowcast(data, tmp_path):
    q, m = data
    known = m.as_of("2025-02-15")
    s = _session(quarterly=q, monthly=m, known=known)
    fit = FitQuantileBridge("gy ~ gr + pmi", "quarterly", "monthly", mask="2020-03 to 2021-06")
    assert fit.validate(s) == []
    check_project(s, fit, tmp_path)
    assert fit.to_code() == "qbridge = QuantileBridge(formula='gy ~ gr + pmi', mask={'2020-03': '2021-06'}).fit(quarterly, monthly)"
    direct = QuantileBridge("gy ~ gr + pmi", mask={"2020-03": "2021-06"}).fit(q, m)
    _same(_replayed(fit, quarterly=q, monthly=m), direct)
    np.testing.assert_allclose(s["qbridge"].params.to_numpy(), direct.params.to_numpy(), rtol=1e-12)
    now = NowcastQuantiles("qbridge", "quarterly", "known")
    assert now.validate(s) == []
    check_project(s, now, tmp_path)
    assert now.to_code() == "quantile_nowcast = qbridge.nowcast_quantiles(quarterly, known)"
    expected = direct.nowcast_quantiles(q, known)
    pd.testing.assert_frame_equal(s["quantile_nowcast"].at_risk(), expected.at_risk())
    _same(_replayed(now, qbridge=direct, quarterly=q, known=known), expected)
    umidas = FitQuantileBridge("gy ~ gr", "quarterly", "monthly", form="umidas", quantiles="0.05 0.25 0.75 0.95")
    assert "form='umidas'" in umidas.to_code() and "quantiles=[0.05, 0.25, 0.75, 0.95]" in umidas.to_code()
    assert FitQuantileBridge("gy ~ gr", "quarterly", "monthly", quantiles="0.1, 0.5, 0.9").validate(s)[0].startswith("the quantiles must include")
    assert FitQuantileBridge("gy ~ gr", "quarterly", "monthly", quantiles="a, b").validate(s)[0].startswith("write the quantiles")
    assert NowcastQuantiles("quarterly", "quarterly").validate(s)[0].startswith("quarterly is not a fitted quantile bridge")


def test_targeted_predictors(data, tmp_path):
    q, m = data
    s = _session(quarterly=q, monthly=m)
    run = FitTargetedPredictors("gy", "quarterly", "monthly", candidates="gr, gip, gemp, pmi", model="bridge", threshold=1.0)
    assert run.validate(s) == []
    check_project(s, run, tmp_path)
    direct = TargetedPredictors("gy", candidates=("gr", "gip", "gemp", "pmi"), threshold=1.0, model="bridge").fit(q, m)
    assert s["targeted"].kept == direct.kept
    _same(_replayed(run, quarterly=q, monthly=m), direct)
    lars = FitTargetedPredictors("gy", "quarterly", "monthly", candidates="gr, gip, gemp, pmi", rule="lars", keep=2, model="bridge")
    assert s.run(lars).kept == TargetedPredictors("gy", candidates=("gr", "gip", "gemp", "pmi"), rule="lars", keep=2, model="bridge").fit(q, m).kept
    assert FitTargetedPredictors("gdp", "quarterly", "monthly").validate(s) == ["no series 'gdp' in quarterly"]
    assert FitTargetedPredictors("gy", "quarterly", "monthly", candidates="zz").validate(s) == ["no series 'zz' in monthly"]


def test_mixed_frequency_bvar(data, tmp_path):
    q, m = data
    q2, m2 = q, m
    s = _session(quarterly=q2, monthly=m2)
    run = FitMixedFrequencyBVAR("gr, pmi", "gy", "monthly", "quarterly", lags=2, tightness=0.3, draws=40, burn=20, seed=3)
    assert run.validate(s) == []
    check_project(s, run, tmp_path)
    assert run.to_code() == ("mfbvar = MixedFrequencyBVAR(monthly=['gr', 'pmi'], quarterly=['gy'], lags=2, prior=Minnesota(tightness=0.3, own_mean=0.0), "
                             "draws=40, burn=20, seed=3).fit(quarterly, monthly)")
    from pymetrix import Minnesota

    direct = MixedFrequencyBVAR(("gr", "pmi"), quarterly=("gy",), lags=2, prior=Minnesota(tightness=0.3, own_mean=0.0), draws=40, burn=20, seed=3).fit(q2, m2)
    pd.testing.assert_series_equal(s["mfbvar"].nowcast(), direct.nowcast())
    _same(_replayed(run, quarterly=q2, monthly=m2), direct)
    assert FitMixedFrequencyBVAR("gr", "gy", "monthly").validate(s) == ["choose the quarterly data for the quarterly series"]
    assert "prior" not in FitMixedFrequencyBVAR("gr", "gy", "monthly", "quarterly").to_code()


def _weekly():
    index = pd.period_range("2023-01-07", "2025-03-29", freq="W-SAT")
    values = 300 + np.cumsum(np.random.default_rng(2).normal(0, 3, len(index)))
    frame = pd.DataFrame({"claims": values}, index=index)
    frame.index.name = "time"
    return Dataset.from_frame(frame, variables={"claims": Variable("claims", release_lag=5)})


def test_weekly_to_monthly(tmp_path):
    weekly = _weekly()
    s = _session(weekly=weekly)
    run = WeeklyToMonthly("weekly", when="2025-02-15", partial="fill")
    assert run.validate(s) == []
    check_project(s, run, tmp_path)
    assert run.to_code() == "weekly_monthly = weekly_to_monthly(weekly, when='2025-02-15', partial='fill')"
    direct = weekly_to_monthly(weekly, when="2025-02-15", partial="fill")
    pd.testing.assert_frame_equal(s["weekly_monthly"].frame, direct.frame)
    pd.testing.assert_frame_equal(_replayed(run, weekly=weekly).frame, direct.frame)
    lagged = WeeklyToMonthly("weekly", when="2025-02-15", release_lags="claims=12", suffix="_so_far")
    pd.testing.assert_frame_equal(s.run(lagged).frame, weekly_to_monthly(weekly, when="2025-02-15", lags={"claims": 12}, suffix="_so_far").frame)
    s.objects["monthly"] = Dataset.example("sample_monthly")
    assert WeeklyToMonthly("monthly").validate(s) == ["monthly is by M: choose weekly or daily data"]


@pytest.fixture()
def alfred(monkeypatch, tmp_path):
    from pymetrix import connectors
    from pymetrix.ext import connectors as ext

    def fake(url: str) -> bytes:
        if "api.stlouisfed.org/fred/series/observations?series_id=GDPC1" in url:
            return (FIXTURES / "alfred_gdpc1.json").read_bytes()
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(ext, "_get", fake)
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))  # ALFRED's cached answers: this test's own
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    connectors.set_api_key("fred", "abc123")
    yield
    connectors.set_api_key("fred", None)


def test_vintages_and_revision_analysis(alfred, tmp_path):
    s = _session()
    run = ReadVintages("GDPC1", vintages="2019-08-01, 2019-12-31")
    assert run.validate(s) == []
    check_project(s, run, tmp_path)
    assert run.to_code() == "vintages = read_vintages('GDPC1', vintages=['2019-08-01', '2019-12-31'])"
    assert "abc123" not in s.script()
    every = ReadVintages("GDPC1")
    table = s.run(every)
    direct = read_vintages("GDPC1")
    pd.testing.assert_frame_equal(table.values, direct.values)
    pd.testing.assert_frame_equal(_replayed(every).values, direct.values)
    rev = AnalyseRevisions("vintages", releases=3)
    assert rev.validate(s) == []
    check_project(s, rev, tmp_path)
    assert rev.to_code() == "revisions = revision_analysis(vintages, releases=3)"
    expected = revision_analysis(direct, releases=3)
    _same(s["revisions"], expected)
    _same(_replayed(rev, vintages=direct), expected)
    assert AnalyseRevisions("vintages", final="soon").validate(s) == ["the final value is latest or a release number, not 'soon'"]
    assert "final=2" in AnalyseRevisions("vintages", final="2").to_code()
    from pymetrix import connectors

    connectors.set_api_key("fred", None)
    assert ReadVintages("GDPC1").validate(s)[0].startswith("ALFRED needs a FRED API key")


def test_release_calendar_from_a_table(tmp_path):
    path = tmp_path / "releases.csv"
    pd.DataFrame({"release": ["employment", "employment", "gdp"], "series": ["", "", "gy"], "period": ["2025-01", "2025-02", "2024Q4"],
                  "date": ["2025-02-07", "2025-03-07", "2025-01-30"]}).to_csv(path, index=False)
    s = _session()
    run = ReleaseCalendarFromTable(str(path), releases="employment: payrolls, unemp")
    assert run.validate(s) == []
    check_project(s, run, tmp_path)
    direct = ReleaseCalendar.from_table(str(path), releases={"employment": ["payrolls", "unemp"]})
    pd.testing.assert_frame_equal(s["calendar"].table, direct.table)
    pd.testing.assert_frame_equal(_replayed(run).table, direct.table)
    assert s["calendar"].release_date("unemp", "2025-02") == pd.Timestamp("2025-03-07")
    assert ReleaseCalendarFromTable(str(path), releases="employment payrolls").validate(s)[0].startswith("write each release")
    assert ReleaseCalendarFromTable(str(tmp_path / "none.csv")).validate(s)[0].startswith("no file")


@pytest.fixture()
def fred_releases(monkeypatch):
    from pymetrix import connectors
    from pymetrix.ext import connectors as ext

    folder = FIXTURES / "fred_releases"

    def fake(url: str) -> bytes:
        path, _, query = url.split("/fred/", 1)[1].partition("?")
        args = dict(p.split("=", 1) for p in query.split("&"))
        return (folder / {"series": f"series_{args.get('series_id')}.json", "series/release": f"release_{args.get('series_id')}.json",
                          "release/dates": f"dates_{args.get('release_id')}.json"}[path]).read_bytes()

    monkeypatch.setattr(ext, "_get", fake)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    connectors.set_api_key("fred", "abc123fakekey")
    yield
    connectors.set_api_key("fred", None)


def test_release_calendars_from_fred_and_from_rules(fred_releases, tmp_path):
    s = _session()
    run = ReleaseCalendarFromFred("emp=PAYEMS, gdp=GDPC1", start="2026-01-01")
    assert run.validate(s) == []
    check_project(s, run, tmp_path)
    assert run.to_code() == "calendar = ReleaseCalendar.from_fred({'emp': 'PAYEMS', 'gdp': 'GDPC1'}, start='2026-01-01')"
    assert "abc123fakekey" not in s.script()
    direct = ReleaseCalendar.from_fred({"emp": "PAYEMS", "gdp": "GDPC1"}, start="2026-01-01")
    pd.testing.assert_frame_equal(s["calendar"].table, direct.table)
    pd.testing.assert_frame_equal(_replayed(run).table, direct.table)
    assert "ReleaseCalendar.from_fred(['PAYEMS'])" in ReleaseCalendarFromFred("PAYEMS").to_code()
    rules = ReleaseCalendarFromRules("pmi: first business day; emp: first Friday", "2024-01", "2025-03", holidays="none",
                                     releases="surveys: pmi", name="rules")
    assert rules.validate(s) == []
    check_project(s, rules, tmp_path)
    expected = ReleaseCalendar.from_rules({"pmi": "first business day", "emp": "first Friday"}, "2024-01", "2025-03", holidays=None,
                                          releases={"surveys": ["pmi"]})
    pd.testing.assert_frame_equal(s["rules"].table, expected.table)
    pd.testing.assert_frame_equal(_replayed(rules).table, expected.table)
    assert ReleaseCalendarFromRules("pmi first Friday", "2024-01", "2025-03").validate(s)[0].startswith("write each rule")
    assert "not a release rule" in ReleaseCalendarFromRules("pmi: soon", "2024-01", "2025-03").validate(s)[0]
    assert ReleaseCalendarFromRules("pmi: first Friday", "2024-01", "2025Q1").validate(s) == [
        "the first and last periods are of one frequency, e.g. 2024-01 and 2026-12"]
    from pymetrix import connectors

    connectors.set_api_key("fred", None)
    assert ReleaseCalendarFromFred("PAYEMS").validate(s)[0].startswith("FRED needs an API key")


def test_apply_transformation_codes(tmp_path):
    m = Dataset.example("sample_monthly")
    s = _session(monthly=m)
    run = ApplyTransformCodes("monthly", codes="ip=5, RETAIL=5, pmi=1", scale=1200)
    assert run.validate(s) == []
    check_project(s, run, tmp_path)
    assert run.to_code() == "transformed = apply_tcodes(monthly, {'ip': 5, 'RETAIL': 5, 'pmi': 1}, scale=1200.0)"
    direct = apply_tcodes(m, {"ip": 5, "RETAIL": 5, "pmi": 1}, scale=1200.0)
    pd.testing.assert_frame_equal(s["transformed"].frame, direct.frame)
    pd.testing.assert_frame_equal(_replayed(run, monthly=m).frame, direct.frame)
    fredmd = tmp_path / "fredmd.csv"
    fredmd.write_text("sasdate,ip,emp\nTransform:,5,2\n")
    from_file = ApplyTransformCodes("monthly", file=str(fredmd), drop=True)
    assert from_file.validate(s) == []
    pd.testing.assert_frame_equal(s.run(from_file).frame, apply_tcodes(m, str(fredmd), drop=True).frame)
    assert ApplyTransformCodes("monthly").validate(s) == ["give the codes (series=code) or a FRED-MD file"]
    assert ApplyTransformCodes("monthly", codes="ip=9").validate(s)[0].startswith("write each code")
    assert ApplyTransformCodes("monthly", codes="zz=5").validate(s) == ["no series 'zz' in monthly"]


def test_the_backtest_dialog_takes_a_quantile_bridge(data):
    q, m = data
    s = _session(quarterly=q, monthly=m)
    s.run(FitQuantileBridge("gy ~ gr + pmi", "quarterly", "monthly"))
    bt = BacktestNowcasts("qbridge", "gy", "2024Q3", "2024Q4", low="quarterly", high="monthly", before=30, after=0, step=30,
                          reestimate="once", benchmark="none")
    assert bt.validate(s) == []
    result = s.run(bt)
    assert result.densities is not None and len(result.quantile_scores())


def test_menus_next_steps_and_display_names(data, alfred):
    from pymetrix.commands import COMMANDS
    from pymetrix.commands.menus import menu_order
    from pymetrix.ui.next_steps import steps_for

    paths = {info.cls.__name__: path for info, path in menu_order(list(COMMANDS.values()))}
    for name, label in (("FitQuantileBridge", "Quantile bridge equation (growth at risk)…"),
                        ("NowcastQuantiles", "Quantile nowcast and growth at risk…"), ("FitTargetedPredictors", "Targeted predictors…"),
                        ("FitMixedFrequencyBVAR", "Mixed-frequency BVAR…"), ("WeeklyToMonthly", "Weekly to monthly…")):
        assert paths[name] == f"Estimate → Mixed frequency → {label}"
    for name, label in (("ReadVintages", "Vintages from ALFRED…"), ("AnalyseRevisions", "Revision analysis…"),
                        ("ReleaseCalendarFromTable", "Release calendar…")):  # in Estimate → Mixed frequency until 0.1.0a30
        assert paths[name] == f"Data → Real-time data → {label}"
    assert paths["ApplyTransformCodes"] == "Data → Transform → Apply transformation codes…"
    q, m = data
    fit = QuantileBridge("gy ~ gr + pmi").fit(q, m)
    assert [(label, cls.__name__, field) for label, cls, field, _ in steps_for(fit)] == [
        ("Quantile nowcast and growth at risk…", "NowcastQuantiles", "model"), ("Nowcast backtest by release day…", "BacktestNowcasts", "model")]
    assert [cls.__name__ for _, cls, _, _ in steps_for(read_vintages("GDPC1"))] == ["AnalyseRevisions"]
    pytest.importorskip("PySide6")
    from pymetrix.ui.qt import kind_of

    assert kind_of(fit) == "Quantile bridge equation" and kind_of(read_vintages("GDPC1")) == "Vintages"


def test_vintages_from_the_philadelphia_fed_need_no_fred_key(monkeypatch):
    from pymetrix import connectors

    monkeypatch.delenv("FRED_API_KEY", raising=False)
    connectors.set_api_key("fred", None)
    s = _session()
    assert ReadVintages("philly://ROUTPUT").validate(s) == []
    assert ReadVintages(" PHILLY://RUC?vintages=monthly").validate(s) == []
    assert ReadVintages("ecb-rtd://Q.S0.S.G_GDPM_TO_C.E").validate(s) == []
    assert ReadVintages("oecd-rev://USA.Q.B1GQ_Q").validate(s) == []
    assert ReadVintages("ons-rt://ABMI").validate(s) == []
    assert ReadVintages("boc-rt://GDP").validate(s) == []
    assert ReadVintages("statcan-rt://GDP").validate(s) == []
    assert ReadVintages("GDPC1").validate(s)[0].startswith("ALFRED needs a FRED API key")
