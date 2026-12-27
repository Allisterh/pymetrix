"""Mixed-frequency estimators use the active sample, from the independent desktop-dialog audit of 0.1.0a24.

The audit's fixture: quarterly data whose active sample ends in 2022Q4, monthly indicators through 2025. The bridge
equation built its combined quarterly data afresh, which lost the quarterly data's sample, so the desktop fit used
quarters through 2024Q4 (figures after the cut-off, in what was meant as a historical analysis) while the API with a
span stopped at 2022Q4. A bridge now uses the quarterly data's active sample, the same as trimming them, and records
it; its dialog (and MIDAS's) has Estimation start and Estimation end. The dynamic factor model, the mixed-frequency
BVAR and the targeted-predictor selection read whole frames too and now trim each dataset to its active sample.
"""

import os
import warnings

import numpy as np
import pandas as pd
import pytest

from pymetrix import Bridge, Dataset, DynamicFactor, MixedFrequencyBVAR, QuantileBridge, ReleaseCalendar, TargetedPredictors
from pymetrix.commands import Session, load_project, save_project
from pymetrix.commands.midas import FitMIDAS
from pymetrix.commands.nowcast import DataAsOf, FitBridge
from pymetrix.midas import MIDAS
from pymetrix.nowcast import active_frame
from pymetrix.nowcast_targeted import select_predictors

CUT = "2022Q4"


@pytest.fixture(scope="module")
def data():
    quarterly = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
    monthly = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gemp="1200*dlog(emp)")
    return quarterly, quarterly.with_sample(end=CUT), quarterly.select(span=(None, CUT)), monthly


@pytest.fixture()
def session(data):
    _, low, _, high = data
    s = Session()
    s.objects.update(low=low, high=high)
    return s


def _quarters(fit):
    return list(fit.equation.resid.index)


# -- the bridge equation ----------------------------------------------------------------------------------------------


def test_bridge_uses_the_quarterly_active_sample_as_trimming_would(data):
    full, low, trimmed, high = data
    fit = Bridge("gy ~ gr + pmi").fit(low, high)
    same = Bridge("gy ~ gr + pmi").fit(trimmed, high)
    assert str(_quarters(fit)[-1]) == CUT and _quarters(fit) == _quarters(same)
    np.testing.assert_allclose(fit.params.values, same.params.values)
    assert str(_quarters(Bridge("gy ~ gr + pmi").fit(full, high))[-1]) > CUT  # without a sample: every quarter


def test_bridge_records_the_sample_applied(data):
    _, low, _, high = data
    prov = Bridge("gy ~ gr + pmi").fit(low, high).provenance
    assert prov.sample[1] == CUT and prov.sample_source == "active sample of the dataset"
    assert prov.sample_definition == {"end": CUT}
    assert prov.nobs == len(Bridge("gy ~ gr + pmi").fit(low, high).equation.resid)


def test_bridge_span_overrides_the_active_sample(data):
    _, low, _, high = data
    fit = Bridge("gy ~ gr + pmi").fit(low, high, span=("2012Q1", "2023Q4"))
    assert [str(p) for p in (_quarters(fit)[0], _quarters(fit)[-1])] == ["2012Q1", "2023Q4"]
    assert fit.provenance.sample_source == "explicit"


def test_masked_bridge_keeps_the_active_sample(data):
    _, low, trimmed, high = data
    mask = {"2020Q1": "2020Q4"}
    fit = Bridge("gy ~ gr + pmi", mask=mask).fit(low, high)
    same = Bridge("gy ~ gr + pmi", mask=mask).fit(trimmed, high)
    assert str(_quarters(fit)[-1]) == CUT and _quarters(fit) == _quarters(same)
    np.testing.assert_allclose(fit.params.values, same.params.values)


def test_quantile_bridge_inherits_it(data):
    _, low, trimmed, high = data
    fit = QuantileBridge("gy ~ gr + pmi").fit(low, high)
    same = QuantileBridge("gy ~ gr + pmi").fit(trimmed, high)
    assert str(fit.fits[0.5].equation.resid.index[-1]) == CUT
    np.testing.assert_allclose(fit.params.to_numpy(), same.params.to_numpy())


# -- the bridge dialog ------------------------------------------------------------------------------------------------


def test_bridge_dialog_and_api_agree(session, data):
    _, low, _, high = data
    desktop = FitBridge("gy ~ gr + pmi", low="low", high="high").to_call().run(session)
    direct = Bridge("gy ~ gr + pmi").fit(low, high)
    assert _quarters(desktop) == _quarters(direct) and str(_quarters(desktop)[-1]) == CUT
    np.testing.assert_allclose(desktop.params.values, direct.params.values)


def test_bridge_dialog_estimation_dates(session, data):
    _, low, _, high = data
    step = FitBridge("gy ~ gr + pmi", low="low", high="high", start="2012Q1", end="2023Q4")
    call = step.to_call()
    assert "span=('2012Q1', '2023Q4')" in call.to_code()
    desktop = call.run(session)
    direct = Bridge("gy ~ gr + pmi").fit(low, high, span=("2012Q1", "2023Q4"))
    assert _quarters(desktop) == _quarters(direct)
    assert "span" not in FitBridge("gy ~ gr + pmi", low="low", high="high").to_code()  # older steps replay unchanged
    assert "span=(None, '2020Q4')" in FitBridge("gy ~ gr + pmi", low="low", high="high", end="2020Q4").to_code()


def test_bridge_dialog_shows_estimation_start_and_end(session):
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from pymetrix.ui.qt import command_dialog

    for cls, kw in ((FitBridge, {}), (FitMIDAS, {"formula": "gy ~ gr"})):
        initial = cls(**{"formula": "gy ~ gr + pmi", "low": "low", "high": "high", **kw})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dialog = command_dialog(cls, session, initial=initial)
        assert {"start", "end"} <= set(dialog.editors)
        assert dialog.row_visible("start") and dialog.row_visible("end")
        assert dialog.editors["start"].get() == "" and dialog.editors["end"].get() == ""
        dialog.editors["end"].set("2020Q4")
        assert "2020Q4" in dialog.code_text()
        dialog.close()
    app.processEvents()


def test_bridge_dialog_labels():
    from pymetrix.forms import form_spec

    for cls in (FitBridge, FitMIDAS):
        labels = {s.name: s.label for s in form_spec(cls)}
        assert labels["start"] == "Estimation start" and labels["end"] == "Estimation end"


def test_bridge_step_replays_from_a_project(session, data, tmp_path):
    session.run(FitBridge("gy ~ gr + pmi", low="low", high="high"))
    session.run(FitBridge("gy ~ gr + pmi", low="low", high="high", start="2012Q1", end="2023Q4", name="spanned"))
    reopened = load_project(save_project(session, tmp_path / "bridge.pymx"), trust=False)
    assert str(_quarters(reopened["bridge"])[-1]) == CUT
    assert [str(p) for p in _quarters(reopened["spanned"])[:: len(_quarters(reopened["spanned"])) - 1]] == ["2012Q1", "2023Q4"]


# -- MIDAS: already used the low-frequency sample; its dialog gains the dates ---------------------------------------


def test_midas_dialog_dates_match_the_api(session, data):
    _, low, trimmed, high = data
    default = FitMIDAS("gy ~ gr", low="low", high="high", lags=6).to_call().run(session)
    assert np.allclose(default.params.values, MIDAS("gy ~ gr", lags=6).fit(trimmed, high).params.values)
    step = FitMIDAS("gy ~ gr", low="low", high="high", lags=6, start="2012Q1", end="2020Q4")
    assert "span=('2012Q1', '2020Q4')" in step.to_code()
    got = step.to_call().run(session)
    direct = MIDAS("gy ~ gr", lags=6).fit(low, high, span=("2012Q1", "2020Q4"))
    np.testing.assert_allclose(got.params.values, direct.params.values)


# -- the other mixed-frequency estimators -------------------------------------------------------------------------------


def test_active_frame_is_the_trimmed_frame(data):
    full, low, trimmed, _ = data
    pd.testing.assert_frame_equal(active_frame(low, ["gy"]), trimmed.frame[["gy"]])
    pd.testing.assert_frame_equal(active_frame(full, ["gy"]), full.frame[["gy"]])
    gaps = full.with_sample(start="2001Q1", end="2010Q4", where="gy > 0")  # quarters left out inside the sample: blank
    frame = active_frame(gaps, ["gy"])
    inside = full.frame["gy"].loc["2001Q1":"2010Q4"]
    assert frame.index[0] >= pd.Period("2001Q1", "Q") and frame.index[-1] <= pd.Period("2010Q4", "Q")
    assert frame["gy"].notna().sum() == int((inside > 0).sum()) and (frame["gy"].dropna() > 0).all()
    assert len(frame) == len(pd.period_range(frame.index[0], frame.index[-1], freq="Q"))  # regular periods kept


def test_dynamic_factor_uses_the_active_samples(data):
    _, low, trimmed, high = data
    monthly_cut = high.with_sample(end="2022-09")
    spec = DynamicFactor(monthly=["gr", "gemp"], quarterly=["gy"], max_iter=20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = spec.fit(low, monthly_cut)
        same = spec.fit(trimmed, high.select(span=(None, "2022-09")))
    assert fit.provenance.sample[1] == "2022-09"
    np.testing.assert_allclose(fit.result.params, same.result.params)
    np.testing.assert_allclose(fit.result.llf, same.result.llf)


def test_mixed_frequency_bvar_uses_the_active_samples(data):
    _, low, trimmed, high = data
    spec = MixedFrequencyBVAR(monthly=("gr", "pmi"), quarterly=("gy",), lags=1, draws=20, burn=5, seed=3)
    fit = spec.fit(low.with_sample(start="2010Q1", end=CUT), high)
    same = spec.fit(trimmed.select(span=("2010Q1", None)), high.select(span=(None, "2023-03")))  # months through the quarter after the sample
    np.testing.assert_allclose(fit.draws_B, same.draws_B)
    assert fit.panel.targets.size == same.panel.targets.size


def test_targeted_predictor_selection_uses_the_active_sample(data):
    _, low, trimmed, high = data
    pd.testing.assert_frame_equal(select_predictors(low, high, "gy", ("gr", "gemp", "pmi")),
                                  select_predictors(trimmed, high, "gy", ("gr", "gemp", "pmi")))
    fit = TargetedPredictors("gy", candidates=("gr", "gemp", "pmi"), threshold=0.0, model="bridge").fit(low, high)
    assert str(fit.model.equation.resid.index[-1]) == CUT


# -- Data as known on a day: the release calendar (already on this branch's base) -------------------------------------


def test_as_of_dialog_masks_the_january_figure_until_the_calendar_date(tmp_path):
    month = pd.Period("2025-01", freq="M")
    data = Dataset.from_frame(pd.DataFrame({"x": [42.0]}, index=pd.PeriodIndex([month])))
    path = tmp_path / "calendar.csv"
    path.write_text("series,period,date\nx,2025-01,2025-03-10\n")
    session = Session()
    session.objects.update(data=data, calendar=ReleaseCalendar.from_table(path))
    session.run(DataAsOf("2025-02-15", calendar="calendar"))
    assert np.isnan(session["known"].frame.loc[month, "x"])
    session.run(DataAsOf("2025-03-10", calendar="calendar", name="released"))
    assert session["released"].frame.loc[month, "x"] == 42.0
