"""Forecast evaluation QA (0.1.0a26): what the results say about the outturns and samples behind them.

1. Compare many forecasts (the model confidence set) ranked backtests scored against different outturns (one against
   the first release, the other against the latest data). It now refuses them as the pairwise comparison does, naming
   the conflicting period, unless an Outturn dataset is chosen; every loss is then computed on it, and the generated
   Python and the result's notes say which outturn and how many common targets.
2. A backtest's Accuracy table did not say which outturn its errors were measured against, nor that its counts are
   its own forecasts scored. Its notes now say both, and they travel with the table to Excel.
3. A backtest's per-origin estimation samples (``Backtest.samples``) were not shown: an Estimation samples view now
   gives each origin's first and last period and rows used, with the row condition and the window in its notes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Equation, Report, backtest, forecast_confidence_set
from pymetrix.metadata import DatasetMeta
from pymetrix.errors import SpecificationError
from pymetrix.forecasting import Backtest
from pymetrix.views import sample_text, view_sections

REVISED = pd.Period("2012Q2", freq="Q")


def _workbook_text(path):
    from openpyxl import load_workbook

    return [c for ws in load_workbook(path).worksheets for r in ws.iter_rows(values_only=True) for c in r if isinstance(c, str)]


def _scored(targets, forecast, actual, horizon, label):
    return Backtest(pd.DataFrame({"origin": (targets - horizon).astype(str), "target": targets, "horizon": horizon, "variable": "gdp",
                                  "forecast": forecast, "actual": actual, "error": actual - forecast}), label=label)


@pytest.fixture(scope="module")
def releases():
    """An AR and an AR + indicator backtest at horizon 4: the indicator model starts later and misses three interior
    origins, and the two releases differ at one quarter only, where the AR happened to forecast the revised value."""
    rng = np.random.default_rng(11)
    targets = pd.period_range("2008Q1", periods=44, freq="Q")
    first = pd.Series(np.sin(np.arange(44) / 3.0) * 2 + rng.normal(0, 0.5, 44), index=targets, name="gdp")
    latest = first.copy()
    latest[REVISED] += 15.0
    ar_forecast = first.to_numpy() + rng.normal(0, 1.4, 44)
    ar_forecast[targets.get_loc(REVISED)] = latest[REVISED] - 0.4
    arx_forecast = first.to_numpy() + rng.normal(0, 0.3, 44)
    keep = np.r_[6:44]
    keep = np.delete(keep, [5, 12, 20])  # gaps in the indicator model's targets
    ar = _scored(targets, ar_forecast, first.to_numpy(), 4, "ar")
    arx = _scored(targets[keep], arx_forecast[keep], first.to_numpy()[keep], 4, "arx")
    first_data = Dataset.from_frame(first.to_frame(), meta=DatasetMeta(vintage={"policy": "first release"}))
    latest_data = Dataset.from_frame(latest.to_frame(), meta=DatasetMeta(vintage={"policy": "latest release"}))
    common = targets[keep]
    return {"ar_first": ar.with_outturn(first_data), "arx_latest": arx.with_outturn(latest_data), "first_release": first_data,
            "latest_release": latest_data, "common": common, "ar_forecast": pd.Series(ar_forecast, index=targets),
            "arx_forecast": pd.Series(arx_forecast[keep], index=common)}


def _reference(r, outturn):
    actual = r[outturn].frame["gdp"].reindex(r["common"])
    return {"ar_first": float(np.mean((actual - r["ar_forecast"].reindex(r["common"])) ** 2)),
            "arx_latest": float(np.mean((actual - r["arx_forecast"]) ** 2))}


def _session(r):
    from pymetrix.commands import Session

    session = Session()
    session.objects.update({k: r[k] for k in ("ar_first", "arx_latest", "first_release", "latest_release")})
    return session


def test_mixed_outturns_are_refused_without_a_chosen_outturn(releases):
    from pymetrix.commands import CompareManyForecasts

    with pytest.raises(SpecificationError, match="different outturns") as err:
        forecast_confidence_set({"ar_first": releases["ar_first"], "arx_latest": releases["arx_latest"]}, "gdp", horizon=4, draws=100)
    assert str(REVISED) in str(err.value)
    session = _session(releases)
    step = CompareManyForecasts("ar_first, arx_latest", "gdp", horizon=4, draws=200)
    with pytest.raises(Exception, match=str(REVISED)):
        session.run(step)
    assert "confidence_set" not in session.objects
    assert CompareManyForecasts("ar_first, arx_latest", "gdp", horizon=4, outturn="nope").validate(session) == ["outturn: no object named 'nope'"]


@pytest.mark.reference("forecast_confidence_set", ref="hand calculation on a chosen outturn",
                       what="each backtest's average loss on the common targets and their order", tol="1e-12")
@pytest.mark.parametrize("outturn, best", [("first_release", "arx_latest"), ("latest_release", "ar_first")])
def test_a_chosen_outturn_scores_every_backtest_on_it(releases, outturn, best, tmp_path):
    pytest.importorskip("arch")
    from pymetrix.commands import CompareManyForecasts

    session = _session(releases)
    step = CompareManyForecasts("ar_first, arx_latest", "gdp", horizon=4, draws=200, outturn=outturn)
    assert step.validate(session) == []
    session.run(step)
    table = session["confidence_set"]
    reference = _reference(releases, outturn)
    assert table.index[0] == best == min(reference, key=reference.get)  # the ranking reverses with the outturn
    for name, row in zip(table.index, table.rows):
        assert row[0] == pytest.approx(reference[name], rel=1e-12)
    n = len(releases["common"])
    policy = outturn.replace("_", " ")
    assert table.notes[0].startswith(f"Outturn: given (outturn=): a dataset, {policy}. Losses on the {n} targets all 2 backtests")
    code = step.to_code()
    assert code == (f"confidence_set = forecast_confidence_set({{'ar_first': ar_first, 'arx_latest': arx_latest}}, 'gdp', horizon=4, "
                    f"draws=200, outturn={outturn})")
    namespace = dict(session.namespace)
    exec(code, namespace)
    assert namespace["confidence_set"].rows == table.rows and namespace["confidence_set"].notes[0] == table.notes[0]
    if pytest.importorskip("openpyxl"):
        cells = _workbook_text(Report("Ranking", provenance=False).add(table).save(tmp_path / "mcs.xlsx"))
        assert any(policy in c and f"{n} targets" in c for c in cells)


def test_superior_predictive_ability_dialog_takes_an_outturn(releases):
    """Issue #88: the Superior predictive ability dialog had no Outturn field, though Backtest.spa takes outturn=."""
    pytest.importorskip("arch")
    from pymetrix.commands import SuperiorPredictiveAbility

    session = _session(releases)
    refused = SuperiorPredictiveAbility("ar_first", "arx_latest", "gdp", horizon=4, draws=200)
    with pytest.raises(Exception, match=str(REVISED)):
        session.run(refused)
    assert SuperiorPredictiveAbility("ar_first", "arx_latest", "gdp", horizon=4, outturn="nope").validate(session) == ["outturn: no object named 'nope'"]
    step = SuperiorPredictiveAbility("ar_first", "arx_latest", "gdp", horizon=4, draws=200, outturn="first_release")
    assert step.validate(session) == []
    session.run(step)
    result = session["spa_test"]
    assert result.details["outturn"] == "given (outturn=): a dataset, first release"
    assert result.provenance.spec["outturn"] == "given (outturn=): a dataset, first release"
    code = step.to_code()
    assert code == ("spa_test = ar_first.spa({'arx_latest': arx_latest}, 'gdp', horizon=4, draws=200, "
                    "outturn=first_release)")
    assert code in session.script()
    namespace = dict(session.namespace)
    exec(code, namespace)
    assert namespace["spa_test"].p_value == result.p_value
    assert namespace["spa_test"].provenance.spec["outturn"] == result.provenance.spec["outturn"]
    without = session["ar_first"].spa({"arx_latest": session["arx_latest"].with_outturn(releases["first_release"])},
                                      "gdp", horizon=4, draws=200)
    assert "outturn" not in without.details and "outturn" not in (without.provenance.spec or {})


def test_superior_predictive_ability_dialog_shows_the_outturn_field(releases):
    """The Outturn field is in the dialog's advanced section, offering the session's datasets and starting blank (each
    backtest's own outturns); choosing one carries it into the command and the session's script."""
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    pytest.importorskip("arch")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from pymetrix.commands import SuperiorPredictiveAbility
    from pymetrix.ui.qt import command_dialog

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    session = _session(releases)
    dialog = command_dialog(SuperiorPredictiveAbility, session)
    editor = dialog.editors["outturn"]
    assert editor.get() == ""
    offered = [editor.widget.itemText(i) for i in range(editor.widget.count())]
    assert "first_release" in offered and "latest_release" in offered and "ar_first" not in offered
    for name, value in (("benchmark", "ar_first"), ("models", "arx_latest"), ("variable", "gdp"), ("horizon", 4),
                        ("draws", 200), ("outturn", "first_release")):
        dialog.editors[name].set(value)
    dialog.findChild(QtWidgets.QDialogButtonBox).accepted.emit()
    assert dialog.command.outturn == "first_release"
    assert session.script().splitlines()[-1].endswith("outturn=first_release)")
    assert session["spa_test"].details["outturn"] == "given (outturn=): a dataset, first release"


def test_backtests_on_the_same_outturn_need_no_choice(releases):
    pytest.importorskip("arch")
    same = {"ar": releases["ar_first"], "arx": releases["arx_latest"].with_outturn(releases["first_release"])}
    table = forecast_confidence_set(same, "gdp", horizon=4, draws=100)
    assert table.notes[0].startswith("Outturn: given (outturn=): a dataset, first release, recorded by every backtest.")


def test_accuracy_says_which_outturn_and_that_counts_are_per_backtest(releases, tmp_path):
    table = releases["arx_latest"].accuracy()
    assert table.columns[0] == "n" and table.notes[1].startswith("n: the forecasts scored") and table.rows[0][0] == len(releases["common"])
    assert table.notes[0] == "Outturn: given (outturn=): a dataset, latest release."
    assert "per model" in table.notes[1]
    assert releases["ar_first"].accuracy().notes[0] == "Outturn: given (outturn=): a dataset, first release."
    if pytest.importorskip("openpyxl"):  # the notes go with the section, with no provenance appendix
        report = Report("Track record", provenance=False).add(releases["arx_latest"], sections=["Accuracy"])
        cells = _workbook_text(report.save(tmp_path / "accuracy.xlsx"))
        assert any("latest release" in c for c in cells) and any("per model" in c for c in cells)


# -- the estimation sample of each origin -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def conditional():
    rng = np.random.default_rng(8)
    idx = pd.period_range("2000Q1", periods=84, freq="Q")
    x = rng.normal(size=84)
    y = 0.5 + 1.2 * x + rng.normal(0, 0.3, 84)
    eligible = np.ones(84, int)
    eligible[[41, 55, 56, 61]] = 0  # excluded quarters: 2010Q2 is inside the first rolling window only
    x[50] = np.nan  # a missing input inside every window
    frame = pd.DataFrame({"y": y, "x": x, "eligible": eligible}, index=idx)
    return Dataset.from_frame(frame), idx


def test_a_rolling_backtest_on_a_conditional_sample_shows_its_estimation_samples(conditional, tmp_path):
    data, idx = conditional
    origins = idx[[64, 65, 66, 67]]
    active = data.with_sample(start=str(idx[8]), end=str(origins[0]), where="eligible == 1")
    fitted = Equation("y ~ x").fit(active)
    result = backtest(fitted, data, (str(origins[0]), str(origins[-1])), horizon=2, window=24)
    expected, firsts = [], []
    for o in origins:  # by hand: the last 24 quarters to the origin, eligible, with x observed
        window = data.frame.loc[o - 23:o]
        used = window.index[(window["eligible"] == 1) & window["x"].notna()]
        expected.append(len(used))
        firsts.append(str(used[0]))
    assert expected == [19, 20, 20, 20]
    table = dict(view_sections(result))["Estimation samples"]
    assert table.columns == ["first period", "last period", "rows used in the fit"] and table.index_name == "origin"
    assert list(table.index) == [str(o) for o in origins]
    assert [r[2] for r in table.rows] == expected == result.samples["nobs"].tolist()
    assert [r[1] for r in table.rows] == [str(o) for o in origins]
    assert [r[0] for r in table.rows] == firsts == [str(idx[42]), *[str(o - 23) for o in origins[1:]]]
    assert "not the number of forecasts scored" in table.notes[0]
    assert "Window: rolling, the last 24 periods to each origin" in table.notes[1]
    assert table.notes[2] == "Row condition: eligible == 1, inherited from the dataset's active sample, kept at every origin."
    assert result.accuracy().rows[0][0] == 4  # forecasts scored at h=1: a different count
    assert sample_text(result.provenance).endswith(", rows where eligible == 1")
    titles = [t for t, _ in view_sections(result)]
    assert titles.index("Estimation samples") == titles.index("Tests") + 1
    if pytest.importorskip("openpyxl"):  # selectable for a report, and its numbers and notes reach Excel
        report = Report("Samples").add(result, sections=["Estimation samples"])
        from openpyxl import load_workbook

        book = load_workbook(report.save(tmp_path / "samples.xlsx"))
        rows = [r for ws in book.worksheets for r in ws.iter_rows(values_only=True)]
        found = {r[0]: r[3] for r in rows if r and str(r[0]) in table.index and len(r) > 3}
        assert found == dict(zip(table.index, expected))
        cells = [c for r in rows for c in r if isinstance(c, str)]
        assert any("eligible == 1" in c and "inherited" in c for c in cells)
        assert any("rolling, the last 24 periods" in c for c in cells)


def test_an_explicit_fit_overrides_the_active_sample(conditional):
    data, idx = conditional
    origins = idx[[64, 67]]
    fitted = Equation("y ~ x").fit(data.with_sample(where="eligible == 1"), span=(str(idx[8]), str(origins[0])))
    result = backtest(fitted, data, (str(origins[0]), str(origins[-1])), horizon=1)
    notes = result.estimation_samples().notes
    assert notes[1] == f"Window: expanding: every refit starts at {idx[8]} and ends at its origin."
    assert notes[2].startswith("Row condition: none (the fit's own span overrides")
    assert result.samples["first"].tolist() == [str(idx[8])] * 4
