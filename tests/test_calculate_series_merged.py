"""Data → Calculate series… is the one dialog that makes a series from a formula: Keep up to date (a derived series) is on
by default, and For each takes a named selection as Derived series for each selected series did. Create derived series
and Derived series for each stay registered, out of the menus, so steps saved with them replay."""

import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.commands import DeriveEach, DeriveSeries, GenerateSeries, SelectSeries, Session
from pymetrix.commands.menus import menu_order, search_terms
from pymetrix.commands.registry import COMMANDS, from_json, to_json, upgrade


@pytest.fixture
def session():
    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    return s


def test_keep_updated_is_on_and_old_steps_keep_fixed_values(session):
    assert GenerateSeries.schema_version == 4
    session.run(GenerateSeries("dly", "dlog(y)"))
    assert session.history[-1].code == "data = data.derive(dly='dlog(y)')"
    assert "dly" in session["data"].derived
    # a step saved at schema 3 that left Keep up to date out made fixed values: it still does
    assert upgrade("pymetrix:generate_series", 3, {"series": "z", "formula": "y"})["keep_updated"] is False
    assert from_json({"kind": "command", "id": "pymetrix:generate_series", "version": 3,
                      "fields": {"series": "z", "formula": "y"}}).to_code() == "data = data.with_series(z='y')"


def test_a_formula_using_the_series_itself_asks_to_untick_keep_updated(session):
    problems = GenerateSeries("y", "y * 1.01", replace=True).validate(session)
    assert problems and "untick Keep up to date" in problems[0]
    assert GenerateSeries("y", "y * 1.01", replace=True, keep_updated=False).validate(session) == []
    assert GenerateSeries("yy", "y * 1.01").validate(session) == []  # y inside another name is not y itself


def test_for_each_takes_a_named_selection(session):
    session.run(SelectSeries(series="c, i", name="sel"))
    cmd = GenerateSeries("d{s}", "dlog({s})", selection="sel")
    assert cmd.validate(session) == []
    rows = cmd.preview_rows(session)
    assert [r[0] for r in rows["rows"]] == ["dc", "di"] and rows["ok"]
    session.run(cmd)
    assert session.history[-1].code == "data = data.derive(dc='dlog(c)', di='dlog(i)')"  # written out
    want = Dataset.example("sample_macro").derive(dc="dlog(c)", di="dlog(i)")
    pd.testing.assert_frame_equal(session["data"].frame, want.frame)
    assert cmd.to_code() == "data = data.with_each(sel, 'd{s}', 'dlog({s})', derived=True)"
    assert GenerateSeries("d{s}", "dlog({s})", selection="sel", for_each="c").validate(session) == [
        "For each: list the series or choose a selection, not both"]
    assert GenerateSeries("d{s}", "dlog({s})", selection="nope").validate(session) == ["no selection named 'nope'"]
    assert from_json(to_json(cmd)) == cmd


def test_the_retired_dialogs_are_hidden_and_still_replay(session):
    assert COMMANDS["DeriveSeries"].menu is None and COMMANDS["DeriveEach"].menu is None
    paths = [path for _, path in menu_order(list(COMMANDS.values()))]
    assert "Data → Calculate series…" in paths
    assert not [p for p in paths if "derived series" in p.lower()]
    session.run(SelectSeries(series="c, i", name="sel"))
    session.run(DeriveSeries("dly", "dlog(y)"))
    session.run(DeriveEach("d{s}", "dlog({s})", selection="sel"))
    assert {"dly", "dc", "di"} <= set(session["data"].derived)
    for old in ("create derived series", "derived series for each", "calculate series (fixed values)"):
        assert old in search_terms("GenerateSeries")
