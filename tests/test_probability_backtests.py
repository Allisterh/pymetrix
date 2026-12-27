"""Probability backtests: a logit or probit backtest's forecasts of a 0/1 event scored by the Brier score and Murphy's
decomposition, the log score, the ROC curve and its area, the Kuipers score and Pesaran and Timmermann's test, each
against a small case computed by hand; the probabilities against the events and the ROC curve drawn offscreen;
Forecast > Evaluate > Evaluate probability forecasts... recorded, replayed and reopened in its dialog; and the guide's worked
example (recession probabilities from the Treasury spread) with the numbers it states."""

import os

import numpy as np
import pandas as pd
import pytest

from pymetrix import ML, Backtest, Dataset, Equation, Probit, backtest
from pymetrix.errors import SpecificationError
from pymetrix.forecasting import _probability_row


def _by_hand(p, y, horizon=1, start="2000Q1"):
    """A probability backtest made directly from forecasts and outcomes: one origin per forecast."""
    targets = pd.period_range(start, periods=len(p), freq="Q")
    rows = []
    for t, pi, yi in zip(targets, p, y):
        row = {"origin": str(t - horizon), "target": t, "horizon": horizon, "variable": "rec", "forecast": float(pi),
               "actual": float(yi), "error": float(yi - pi), "sd": np.nan}
        row.update(_probability_row(float(yi), float(pi)))
        rows.append(row)
    return Backtest(pd.DataFrame(rows), "by hand")


P4, Y4 = [0.9, 0.2, 0.6, 0.4], [1, 0, 0, 1]


@pytest.mark.reference("backtest", ref="hand calculation",
                       what="probability forecasts: Brier score, log score, ROC curve and area, Kuipers score of four forecasts", tol="1e-12")
def test_the_scores_of_four_forecasts_by_hand():
    bt = _by_hand(P4, Y4)
    scores = bt.probability_scores().loc[("rec", 1)]
    assert scores["Brier"] == pytest.approx((0.1**2 + 0.2**2 + 0.6**2 + 0.6**2) / 4, abs=1e-12)  # 0.1925
    assert scores["Brier"] == pytest.approx(0.1925, abs=1e-12)
    assert scores["log score"] == pytest.approx((np.log(0.9) + np.log(0.8) + np.log(0.4) + np.log(0.4)) / 4, abs=1e-12)
    assert scores["Brier (base rate)"] == pytest.approx(0.25, abs=1e-12) and scores["Brier skill"] == pytest.approx(1 - 0.1925 / 0.25)
    # ROC: events got 0.9 and 0.4, non-events 0.2 and 0.6: of the four pairs, three ranked right
    assert scores["ROC area"] == pytest.approx(0.75, abs=1e-12)
    curve = bt.roc("rec", 1)
    assert list(curve["false positive rate"]) == [0.0, 0.0, 0.5, 0.5, 1.0]
    assert list(curve["true positive rate"]) == [0.0, 0.5, 0.5, 1.0, 1.0]
    table = bt.event_forecasts(threshold=0.5).to_frame().iloc[0]  # forecast the event at 0.9 and 0.6
    assert (table["hits"], table["misses"], table["false alarms"], table["correct quiet"]) == (1, 1, 1, 1)
    assert table["hit rate"] == 0.5 and table["false-alarm rate"] == 0.5 and table["Kuipers"] == 0.0
    assert np.isnan(table["PT p-value"])  # fewer than ten forecasts: blank
    low = bt.event_forecasts(threshold=0.3).to_frame().iloc[0]  # at 0.3: 0.9, 0.6 and 0.4
    assert low["hit rate"] == 1.0 and low["false-alarm rate"] == 0.5 and low["Kuipers"] == 0.5


@pytest.mark.reference("backtest", ref="hand calculation",
                       what="Murphy's decomposition of the Brier score (murphy_decomposition, brier_decomposition): reliability, resolution and uncertainty of seven forecasts in two groups", tol="1e-12")
def test_murphys_decomposition_by_hand():
    from pymetrix.stats import murphy_decomposition

    p = [0.1, 0.1, 0.1, 0.1, 0.7, 0.7, 0.7]
    y = [0, 0, 0, 1, 1, 1, 0]
    d = murphy_decomposition(p, y)
    # two groups: 0.1 (four forecasts, one event: 1/4) and 0.7 (three, two events: 2/3); 3 events in 7
    reliability = (4 * (0.1 - 1 / 4) ** 2 + 3 * (0.7 - 2 / 3) ** 2) / 7
    resolution = (4 * (1 / 4 - 3 / 7) ** 2 + 3 * (2 / 3 - 3 / 7) ** 2) / 7
    assert d["reliability"] == pytest.approx(reliability, abs=1e-12)  # 0.0133...
    assert d["resolution"] == pytest.approx(resolution, abs=1e-12)
    assert d["uncertainty"] == pytest.approx(12 / 49, abs=1e-12)
    assert d["Brier"] == pytest.approx(reliability - resolution + 12 / 49, abs=1e-12) and abs(d["within"]) < 1e-12
    # in bins, each bin's forecasts spread: the identity holds up to the within-bin term
    q = [0.12, 0.18, 0.15, 0.11, 0.72, 0.68, 0.75]
    binned = murphy_decomposition(q, y, bins=10)
    assert binned["Brier"] == pytest.approx(binned["reliability"] - binned["resolution"] + binned["uncertainty"] + binned["within"])
    assert binned["uncertainty"] == pytest.approx(12 / 49)
    bt = _by_hand(q, y)
    row = bt.brier_decomposition(bins=10).to_frame().iloc[0]
    assert row["reliability"] == pytest.approx(binned["reliability"]) and row["within-bin"] == pytest.approx(binned["within"])
    with pytest.raises(SpecificationError):
        murphy_decomposition([0.5], [2])


@pytest.mark.reference("backtest", ref="hand calculation",
                       what="Pesaran-Timmermann statistic and p-value of twenty event forecasts (direction_test) from its formula", tol="1e-12")
def test_pesaran_timmermann_of_event_forecasts_against_its_formula():
    # six events, of which four forecast; fourteen quiet periods, two forecast as events (threshold 0.5)
    p = [0.8, 0.7, 0.9, 0.6, 0.3, 0.2] + [0.55, 0.65] + [0.1] * 12
    y = [1] * 6 + [0] * 14
    bt = _by_hand(p, y)
    result = bt.direction_test("rec", 1, threshold=0.5)
    # P = (4 + 12) / 20 = 0.8; Py = Pf = 0.3; P* = 0.3 x 0.3 + 0.7 x 0.7 = 0.58
    v_hat = 0.58 * 0.42 / 20
    v_star = 2 * (0.4**2 * 0.3 * 0.7 / 20) + 4 * 0.3 * 0.3 * 0.7 * 0.7 / 20**2
    assert v_hat - v_star == pytest.approx(0.008379, abs=1e-15)  # 0.01218 - (0.00336 + 0.000441)
    assert result.statistic == pytest.approx(0.22 / np.sqrt(0.008379), abs=1e-12)
    assert result.statistic == pytest.approx(2.4034029, abs=1e-6)
    assert result.p_value == pytest.approx(0.0081216, abs=1e-6)  # one-sided normal
    assert result.details["threshold"] == 0.5 and result.details["share of signs right"] == pytest.approx(0.8)
    table = bt.event_forecasts().to_frame().iloc[0]
    assert table["PT statistic"] == pytest.approx(result.statistic) and table["Kuipers"] == pytest.approx(4 / 6 - 2 / 14)
    evaluation = dict((r[0], r[1]) for r in bt.probability_evaluation("rec", horizon=1).rows)
    assert evaluation["Pesaran-Timmermann p-value"] == pytest.approx(result.p_value)
    assert evaluation["Kuipers score"] == pytest.approx(4 / 6 - 2 / 14)
    assert bt.evaluation().to_frame().iloc[0]["events at 0.5 (Pesaran-Timmermann)"] == pytest.approx(result.p_value)


@pytest.mark.reference("backtest", ref="hand calculation",
                       what="Pesaran-Timmermann test undefined when every event forecast is the same (a threshold no forecast crosses)", tol="exact")
def test_pesaran_timmermann_is_blank_when_every_forecast_is_the_same():
    from pymetrix.stats import pesaran_timmermann

    # three events in ten; at 0.95 no forecast crosses: Pf = 0, P = P* = 0.7 and the variance of P - P* is zero
    y = [1, 1, 1] + [0] * 7
    p = [0.8, 0.4, 0.2, 0.3, 0.1, 0.6, 0.2, 0.1, 0.3, 0.2]
    with pytest.raises(SpecificationError):
        pesaran_timmermann(y, [0.0] * 10)
    with pytest.raises(SpecificationError):
        pesaran_timmermann([0.0] * 10, y)
    with pytest.raises(SpecificationError):
        pesaran_timmermann(y, [1.0] * 10)
    bt = _by_hand(p, y)
    table = bt.event_forecasts(threshold=0.95).to_frame().iloc[0]
    assert (table["hits"], table["false alarms"]) == (0, 0) and table["Kuipers"] == 0.0
    assert np.isnan(table["PT statistic"]) and np.isnan(table["PT p-value"])
    rows = dict((r[0], r[1]) for r in bt.probability_evaluation("rec", horizon=1, threshold=0.95).rows)
    assert np.isnan(rows["Pesaran-Timmermann p-value"])


@pytest.mark.reference("backtest", ref="hand calculation",
                       what="probability bins: forecasts of exactly 0.3, 0.6 and 0.7 fall in the bins they begin (calibration, murphy_decomposition)", tol="1e-12")
def test_forecasts_on_a_bin_edge_fall_in_the_bin_they_begin():
    from pymetrix.stats import murphy_decomposition

    p = [0.3, 0.35, 0.6, 0.65, 0.7, 0.75, 0.25, 0.1]
    y = [0, 1, 1, 0, 1, 1, 0, 0]
    bt = _by_hand(p, y)
    table = bt.calibration("rec", 1, bins=10).set_index("from")
    assert list(table["n"]) == [0, 1, 1, 2, 0, 0, 2, 2, 0, 0]  # 0.1 | 0.25 | 0.3, 0.35 | 0.6, 0.65 | 0.7, 0.75
    assert table.loc[0.3, "mean forecast"] == pytest.approx(0.325) and table.loc[0.3, "share of events"] == 0.5
    assert table.loc[0.7, "mean forecast"] == pytest.approx(0.725) and table.loc[0.7, "share of events"] == 1.0
    d = murphy_decomposition(p, y, bins=10)
    # bins 0.1 (0.1: 0), 0.2 (0.25: 0), 0.3 (0.325: 1/2), 0.6 (0.625: 1/2), 0.7 (0.725: 1)
    reliability = (0.1**2 + 0.25**2 + 2 * 0.175**2 + 2 * 0.125**2 + 2 * 0.275**2) / 8
    resolution = (2 * 0.5**2 + 4 * 0 + 2 * 0.5**2) / 8
    assert d["reliability"] == pytest.approx(reliability, abs=1e-12) and d["resolution"] == pytest.approx(resolution, abs=1e-12)


def test_the_scores_agree_with_scikit_learn():
    metrics = pytest.importorskip("sklearn.metrics")
    from pymetrix.stats import binary_log_score, brier_score, murphy_decomposition, roc_auc, roc_curve

    rng = np.random.default_rng(7)
    for k in range(40):
        p = rng.uniform(0.01, 0.99, size=30 + k)
        if k % 2:
            p = np.clip(np.round(p, 1), 0.1, 0.9)  # ties
        y = (rng.uniform(size=len(p)) < p).astype(float)
        y[:2] = [0, 1]
        assert brier_score(p, y) == pytest.approx(metrics.brier_score_loss(y, p), abs=1e-12)
        assert -binary_log_score(p, y) == pytest.approx(metrics.log_loss(y, p), abs=1e-12)
        assert roc_auc(p, y) == pytest.approx(metrics.roc_auc_score(y, p), abs=1e-12)
        fpr, tpr, _ = metrics.roc_curve(y, p, drop_intermediate=False)
        curve = roc_curve(p, y)
        np.testing.assert_allclose(curve["false positive rate"], fpr, atol=1e-12)
        np.testing.assert_allclose(curve["true positive rate"], tpr, atol=1e-12)
        if k % 2:  # few distinct forecasts: Murphy's identity is exact
            d = murphy_decomposition(p, y)
            assert d["reliability"] - d["resolution"] + d["uncertainty"] == pytest.approx(metrics.brier_score_loss(y, p), abs=1e-12)


def _binary_data(seed=2, n=200):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-0.5 + 1.5 * np.r_[0, x[:-1]])))
    y = (rng.uniform(size=n) < p).astype(float)
    return Dataset.from_frame(pd.DataFrame({"rec": y, "x": x}, index=pd.period_range("1970Q1", periods=n, freq="Q")))


@pytest.fixture(scope="module")
def probit_bt():
    data = _binary_data()
    fit = Equation("rec ~ x[-1]", family=Probit()).fit(data, span=("1970Q2", "2005Q4"), method=ML())
    return backtest(fit, data, ("2006Q1", "2019Q3"), horizon=2, label="probit"), data


def test_a_real_backtest_agrees_with_the_stats_functions(probit_bt):
    from pymetrix.stats import kuipers_score, murphy_decomposition, pesaran_timmermann, roc_auc

    bt, _ = probit_bt
    one = bt.errors[bt.errors["horizon"] == 1]
    p, y = one["forecast"].to_numpy(float), one["actual"].to_numpy(float)
    rows = dict((r[0], r[1]) for r in bt.probability_evaluation("rec", horizon=1, threshold=0.4, bins=5).rows)
    assert rows["forecasts"] == len(one) == 55
    assert rows["ROC area"] == pytest.approx(roc_auc(p, y))
    assert rows["Kuipers score"] == pytest.approx(kuipers_score((p >= 0.4).astype(float), y))
    assert rows["Pesaran-Timmermann statistic"] == pytest.approx(pesaran_timmermann(y, (p >= 0.4).astype(float)).statistic)
    assert rows["reliability"] == pytest.approx(murphy_decomposition(p, y, bins=5)["reliability"])
    assert rows["Brier score"] == pytest.approx(np.mean((p - y) ** 2))
    with pytest.raises(SpecificationError):  # not probability forecasts
        backtest(Equation("x ~ x[-1]").fit(_binary_data()), _binary_data(), ("2006Q1", "2008Q4"), horizon=1).probability_evaluation()


def test_the_charts_and_the_window_offscreen(probit_bt):
    pytest.importorskip("matplotlib")
    from pymetrix.views import view_sections

    bt, _ = probit_bt
    sections = dict(view_sections(bt))
    for title in ("Forecasts and outturns", "Probability scores", "Brier decomposition", "Event forecasts", "ROC", "Reliability"):
        assert title in sections, title
    chart = sections["Forecasts and outturns"]
    assert chart.shade and chart.ylim == (0.0, 1.0)  # the probabilities, the events shaded
    assert chart.draw().axes
    roc = sections["ROC"]
    assert "area 0.8" in roc.panels[0].title and roc.draw().axes
    assert bt.plot_calibration("rec", 1).draw().axes


def test_the_dialog_records_replays_and_reopens(tmp_path):
    from pymetrix.commands import EvaluateProbabilityForecasts, FitEquation, RunBacktest, Session

    s = Session()
    s.objects["data"] = _binary_data()
    s.run(FitEquation("rec ~ x[-1]", family="probit", method="ML", start="1970Q2", end="2005Q4", name="probit"))
    s.run(FitEquation("x ~ x[-1]", start="1970Q2", end="2005Q4", name="ols"))
    s.run(RunBacktest("probit", "2006Q1", "2019Q3", horizon=2, name="bt"))
    s.run(RunBacktest("ols", "2006Q1", "2010Q4", horizon=1, name="bt_ols"))
    assert EvaluateProbabilityForecasts(backtest="bt_ols").validate(s)  # not a probability backtest: said in the dialog
    assert EvaluateProbabilityForecasts(backtest="nothing").validate(s)
    step = EvaluateProbabilityForecasts(backtest="bt", variable="rec", horizon=2, threshold=0.4, name="scores")
    assert step.validate(s) == []
    s.run(step)
    assert s.history[-1].ok
    rows = dict((r[0], r[1]) for r in s["scores"].rows)
    assert rows["forecasts"] == 54 and 0 < rows["ROC area"] <= 1
    code = step.to_code()
    assert code == "scores = bt.probability_evaluation('rec', horizon=2, threshold=0.4)"
    namespace = {"bt": s["bt"]}
    exec(code, namespace)  # noqa: S102 - the step's own code, replayed
    assert namespace["scores"].rows == s["scores"].rows and code in s.script()
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from pymetrix.ui.qt import command_dialog

    dialog = command_dialog(EvaluateProbabilityForecasts, s, initial=step)
    try:
        assert dialog.code_text() == code  # the dialog filled in from the step gives the step back
    finally:
        dialog.close()


def test_the_guides_recession_example():
    pytest.importorskip("pymetrix_finance")
    from pymetrix import recession_series

    yields = Dataset.example("treasury_yields")
    data = yields.derive(spread="y10 - m3").with_series(rec=recession_series(yields, "nber"))
    fit = Equation("rec ~ spread[-12]", family=Probit()).fit(data, span=("1983-01", "1999-12"), method=ML())
    bt = backtest(fit, data, ("1999-12", "2025-09"), horizon=12, label="spread")
    rows = dict((r[0], r[1]) for r in bt.probability_evaluation("rec", horizon=12, threshold=0.3).rows)
    assert rows["forecasts"] == 310 and round(rows["ROC area"], 2) == 0.69
    assert round(rows["Brier score"], 3) == 0.100 and round(rows["Brier score of the base rate"], 3) == 0.082
    assert round(rows["Brier skill score"], 2) == -0.22 and round(rows["Kuipers score"], 2) == 0.31
    assert round(rows["reliability"], 3) == 0.029 and round(rows["resolution"], 3) == 0.011
    assert round(rows["false-alarm rate"], 2) == 0.15 and rows["Pesaran-Timmermann p-value"] < 0.001
    events = bt.event_forecasts(threshold=0.3).to_frame().loc["rec, h=12"]
    assert (events["hits"], events["hits"] + events["misses"]) == (13, 28)
    e = bt.errors[bt.errors["horizon"] == 12].set_index("target")
    during = e[e["actual"] == 1]["forecast"]  # the recession months themselves
    assert round(during.loc["2001-04":"2001-11"].max(), 2) == 0.96 and round(during.loc["2008-01":"2009-06"].max(), 2) == 0.81
    assert round(during.loc["2020-03":"2020-04"].max(), 2) == 0.31
    assert round(e.loc["2023-01":"2025-12", "forecast"].max(), 2) == 0.80 and str(e.loc["2023-01":"2025-12", "forecast"].idxmax()) == "2024-05"
    early = e.loc[:"2021-12"]
    from pymetrix.stats import brier_score, roc_auc

    assert round(brier_score(early["forecast"], early["actual"]), 3) == 0.087 and round(roc_auc(early["forecast"], early["actual"]), 2) == 0.74
    assert round(float(((early["actual"].mean() - early["actual"]) ** 2).mean()), 3) == 0.098
