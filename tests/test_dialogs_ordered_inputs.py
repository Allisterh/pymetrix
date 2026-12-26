"""Inputs whose order means something keep it in the dialogs: a step reopened and accepted without edits gives the same
call. A tick list listed its picks in the dataset's order, so a VAR's recursive ordering, weights in the assets' order
or a table's paired rows changed when a saved step was reopened; fields marked ``ordered`` keep their order, and
"table" fields keep their rows and each row's cells together. Also Policy rule benchmarks' table of your own rules."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from pymetrix import Dataset, policy_rules  # noqa: E402
from pymetrix.commands import COMMANDS, FitVAR, Session  # noqa: E402
from _macro import missing  # noqa: E402 - stand-ins for the pymetrix-macro plugin's names (tests/_macro.py)
try:  # the DSGE layer, the pymetrix-macro plugin's (without it, the tests that use it skip: tests/_macro.py)
    from pymetrix.commands.policy import PolicyRuleBenchmarks
except (ImportError, LookupError):  # the plugin is not installed
    PolicyRuleBenchmarks = missing("PolicyRuleBenchmarks")
from pymetrix.commands.registry import from_json, to_json  # noqa: E402
from pymetrix.forms import form_spec, table_rows, table_text  # noqa: E402
from pymetrix.ui import ordered_fields  # noqa: E402
from pymetrix.ui.qt import _Editor, command_dialog  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def dialog(app):
    opened = []

    def open_form(command, session):
        form = command_dialog(type(command), session, initial=command)
        opened.append(form)
        return form

    yield open_form
    for form in opened:
        form.close()
        form.deleteLater()
    app.processEvents()


def _values(form):
    return {name: editor.get() for name, editor in form.editors.items()}


# ---------------------------------------------------------------------------------------------------- tick lists

ORDERED = {  # command: the fields whose order the analysis uses (a recursive ordering, pairing by position, layout)
    "FitVAR": {"variables"}, "FitPanelVAR": {"variables"}, "FitTVPVAR": {"variables"}, "FitFAVAR": {"observed"},
    "FitVECM": {"variables"}, "Johansen": {"variables"}, "FitBVARSV": {"variables"}, "FitMSVAR": {"variables"},
    "FitQuantileVAR": {"variables"}, "FitVARMA": {"variables"}, "FitThresholdVAR": {"variables"},
    "PlotSeries": {"series"}, "ExportReport": {"objects"}, "MatrixFrom": {"series"}, "MakeSurveillanceHeatmap": {"series"},
    "IndexNumbers": {"values", "prices", "quantities", "previous_year_prices"}, "ShiftShareIV": {"shares"},
    "PivotTable": {"rows", "columns"}, "AggregateEntities": {"by"},
}
ORDERED_FINANCE = {"DecomposeRisk": {"assets"}, "BlackLitterman": {"assets"}}


def _ordered_fields():
    out = {}
    for name, info in COMMANDS.items():
        for spec in form_spec(info.cls):
            if spec.ordered:
                out.setdefault(name, set()).add(spec.name)
    return out


def test_the_order_sensitive_fields_are_marked():
    from pymetrix.plugins import load

    load("commands")
    found = _ordered_fields()
    expected = {**ORDERED, **{n: f for n, f in ORDERED_FINANCE.items() if n in COMMANDS}}
    assert {n: f for n, f in found.items() if n in ORDERED or n in ORDERED_FINANCE} == expected
    assert all(s.multiple for info in COMMANDS.values() for s in form_spec(info.cls) if s.ordered)


@pytest.mark.parametrize("names", [["c", "a", "b"], ["b", "c", "a"], ["a", "b", "c"]])
def test_an_ordered_list_round_trips_its_order(app, names):
    from PySide6 import QtWidgets

    from pymetrix.forms import FieldSpec

    for kind in ("series", "level", "object"):
        spec = FieldSpec("x", "X", kind, "", True, multiple=True, ordered=True, depends_on="data", source="Dataset" if kind == "object" else None)
        editor = _Editor(QtWidgets, spec)
        editor.set(", ".join(names))
        editor.set_options(["a", "b", "c", "d"])
        assert editor.get() == ", ".join(names)
        editor.set_options(["a", "b", "c", "d"])  # a refresh keeps it
        assert editor.get() == ", ".join(names)
        editor.set(", ".join(reversed(names)))  # reopened with the list filled
        assert editor.get() == ", ".join(reversed(names))
        assert [editor.widget.item(i).text() for i in range(4)][:3] == list(reversed(names))  # the picks first


def test_an_unordered_list_still_follows_the_dataset(app):
    from PySide6 import QtWidgets

    from pymetrix.forms import FieldSpec

    editor = _Editor(QtWidgets, FieldSpec("x", "X", "series", "", True, multiple=True, depends_on="data"))
    editor.set("c, a")
    editor.set_options(["a", "b", "c"])
    assert editor.get() == "a, c"


def _macro():
    data = Dataset.example("sample_macro")
    session = Session()
    session.objects["data"] = data
    return session


def test_var_ordering_survives_reopening(dialog):
    session = _macro()
    step = FitVAR("y, i, c", lags="2")  # not the dataset's order: c, i, y ...
    session.run(step)
    form = dialog(session.history[-1].command, session)
    assert form.editors["variables"].get() == "y, i, c"
    again = FitVAR(**_values(form))
    assert again == step and again.to_call().to_code() == step.to_call().to_code()
    first = np.asarray(session["var"].irf(8).values)
    session.run(again)
    np.testing.assert_allclose(np.asarray(session["var"].irf(8).values), first)
    session.run(FitVAR("c, i, y", lags="2"))  # the dataset's order: other Cholesky responses, so the order matters
    assert not np.allclose(np.asarray(session["var"].irf(8).values), first)


def test_var_ordering_is_the_ticking_order_and_moves(dialog, app):
    from PySide6.QtCore import Qt as QtNS

    session = _macro()
    form = dialog(FitVAR(""), session)
    editor = form.editors["variables"]
    w = editor.widget

    def tick(name):
        item = next(w.item(i) for i in range(w.count()) if w.item(i).text() == name)
        item.setCheckState(QtNS.CheckState.Checked)
        app.processEvents()

    for name in ("y", "c", "i"):
        tick(name)
    assert editor.get() == "y, c, i"
    w.setCurrentRow(2)  # i up one: before c
    editor.move_up.click()
    assert editor.get() == "y, i, c"
    w.setCurrentRow(0)
    editor.move_down.click()
    assert editor.get() == "i, y, c"
    assert "['i', 'y', 'c']" in form.code_text()
    w.setCurrentRow(2)
    editor.move_down.click()  # the last ticked one stays last of the ticked
    assert editor.get() == "i, y, c"


def test_risk_weights_keep_their_assets_order(dialog):
    from pymetrix.plugins import load

    load("commands")
    if "DecomposeRisk" not in COMMANDS:
        pytest.skip("the finance plugin is not installed")
    cls = COMMANDS["DecomposeRisk"].cls
    rng = np.random.default_rng(3)
    index = pd.period_range("2020-01", periods=120, freq="M")
    data = Dataset.from_frame(pd.DataFrame(rng.normal(0, [0.01, 0.03, 0.05], (120, 3)), columns=["a", "b", "c"], index=index))
    session = Session()
    session.objects["data"] = data
    step = cls("c, a, b", "0.6, 0.3, 0.1")
    session.run(step)
    form = dialog(session.history[-1].command, session)
    assert form.editors["assets"].get() == "c, a, b"
    again = cls(**_values(form))
    assert again == step
    before = session["risk_parts"]
    session.run(again)
    pd.testing.assert_frame_equal(session["risk_parts"].to_frame(), before.to_frame())


# ---------------------------------------------------------------------------------------------------------- tables

def test_table_text_round_trips_in_order():
    rows = [["c", "20"], ["a", "0.25"], ["b", ""]]
    text = table_text(rows)
    assert text == "c: 20; a: 0.25; b: "
    assert table_rows(text, 2) == rows
    assert table_rows("x: level, 1, 2; ; y", 4) == [["x", "level", "1", "2"], ["y", "", "", ""]]


def test_a_tables_last_cell_keeps_its_commas():
    """A learner race reopened from History: its settings cell, alpha=[0.01, 0.1], comes back whole (it was cut at the
    comma, and OK then failed with "could not read the options 'alpha=[0.01'")."""
    rows = [["ols", "OLS", ""], ["en", "ElasticNet", "alpha=[0.01, 0.1], l1_ratio=0.5"]]
    assert table_rows(table_text(rows), 3) == rows
    assert table_rows("a: 1, 2", 2) == [["a", "1, 2"]]


# ---------------------------------------------------------------------------- Policy rule benchmarks: your own rules

def _policy_data():
    index = pd.period_range("2020Q1", periods=12, freq="Q")
    return Dataset.from_frame(pd.DataFrame({"rate": np.linspace(1.0, 3.0, 12), "inflation": np.linspace(2.0, 5.0, 12),
                                            "gap": np.sin(np.arange(12.0))}, index=index))


def test_custom_rules_from_the_dialog_equal_the_api(dialog):
    session = Session()
    session.objects["data"] = _policy_data()
    custom = {"Custom level": {"inflation": 0.8, "gap": 0.3, "smoothing": 0.5},
              "Custom change": {"inflation": 0.8, "gap": 0.3, "difference": True}}
    direct = policy_rules(session["data"], "rate", "inflation", gap="gap", custom=custom)
    step = PolicyRuleBenchmarks("rate", "inflation", gap="gap",
                                custom_rules="Custom level: level, 0.8, 0.3, 0.5; Custom change: difference, 0.8, 0.3, 0")
    form = dialog(step, session)
    assert form.in_advanced("custom_rules")
    editor = form.editors["custom_rules"]
    assert ordered_fields.rows(editor) == [["Custom level", "level", "0.8", "0.3", "0.5"],
                                           ["Custom change", "difference", "0.8", "0.3", "0"]]
    assert PolicyRuleBenchmarks(**_values(form)) == step  # open and accept: the same step
    code = form.code_text()
    assert "custom={'Custom level': {" in code and "'difference': True" in code
    session.run(PolicyRuleBenchmarks(**_values(form)))
    for name in custom:
        pd.testing.assert_series_equal(session["rules"].prescriptions[name], direct.prescriptions[name])


def test_custom_rules_are_added_moved_and_removed_in_the_dialog(dialog):
    session = Session()
    session.objects["data"] = _policy_data()
    form = dialog(PolicyRuleBenchmarks("rate", "inflation", gap="gap"), session)
    editor = form.editors["custom_rules"]
    editor.add_row.click()
    editor.widget.item(0, 0).setText("Hawk")
    editor.widget.cellWidget(0, 1).setCurrentIndex(1)  # first difference
    editor.widget.item(0, 2).setText("1.5")
    editor.add_row.click()
    editor.widget.item(1, 0).setText("Dove")
    assert editor.get() == "Hawk: difference, 1.5, 0.5, 0; Dove: level, 0.5, 0.5, 0"
    editor.widget.setCurrentCell(1, 0)
    editor.row_up.click()
    assert editor.get() == "Dove: level, 0.5, 0.5, 0; Hawk: difference, 1.5, 0.5, 0"
    step = PolicyRuleBenchmarks(**_values(form))
    assert list(step.to_call().arguments["custom"]) == ["Dove", "Hawk"]
    session.run(step)
    direct = policy_rules(session["data"], "rate", "inflation", gap="gap",
                          custom={"Dove": {"inflation": 0.5, "gap": 0.5}, "Hawk": {"inflation": 1.5, "gap": 0.5, "difference": True}})
    pd.testing.assert_frame_equal(session["rules"].prescriptions, direct.prescriptions)
    editor.widget.setCurrentCell(0, 0)
    editor.remove_row.click()
    assert editor.get() == "Hawk: difference, 1.5, 0.5, 0"


def test_custom_rule_problems_are_reported():
    session = Session()
    session.objects["data"] = _policy_data()
    assert any("form is level or difference" in p for p in
               PolicyRuleBenchmarks("rate", "inflation", gap="gap", custom_rules="x: sideways, 1, 1, 0").validate(session))
    assert any("must be a number" in p for p in
               PolicyRuleBenchmarks("rate", "inflation", gap="gap", custom_rules="x: level, lots, 1, 0").validate(session))
    assert any("two of your rules" in p for p in
               PolicyRuleBenchmarks("rate", "inflation", gap="gap", custom_rules="x: level; x: difference").validate(session))
    only_custom = dict(taylor=False, balanced_approach=False, adjusted_taylor=False, inertial=False, first_difference=False)
    assert not PolicyRuleBenchmarks("rate", "inflation", gap="gap", custom_rules="x: level, 1, 1, 0", **only_custom).validate(session)
    assert PolicyRuleBenchmarks("rate", "inflation", gap="gap", **only_custom).validate(session)


def test_a_saved_custom_rule_replays_as_it_ran():
    session = Session()
    session.objects["data"] = _policy_data()
    saved = to_json(PolicyRuleBenchmarks("rate", "inflation", gap="gap"))
    fields = dict(saved["fields"])
    del fields["custom_rules"]
    fields.update(custom_name="hawk", custom_inflation=1.0, custom_gap=0.25, custom_smoothing=0.5)
    step = from_json({**saved, "version": 1, "fields": fields})
    assert step.custom_rules == "hawk: level, 1.0, 0.25, 0.5"
    assert step.to_call().arguments["custom"] == {"hawk": {"inflation": 1.0, "gap": 0.25, "smoothing": 0.5}}  # as before
    unnamed = from_json({**saved, "version": 1, "fields": {**fields, "custom_name": ""}})
    assert unnamed.custom_rules == "" and unnamed.to_call().arguments.get("custom") is None
