"""Dialogs merged in 0.1.0a30, one survivor each: the survivor does what the retired ones did, records the same calls,
and the retired dialogs stay registered (out of the menus) so projects and scripts that used them still run."""

import pandas as pd
import pytest

from pymetrix.commands import Session
from pymetrix.commands.menus import menu_order, search_terms
from pymetrix.commands.registry import COMMANDS, from_json, to_json


def _paths():
    return dict((i.cls.__name__, p) for i, p in menu_order([i for i in COMMANDS.values() if i.menu]))


# -- Release calendar…: one dialog with a Source ----------------------------------------------------------------------


def test_release_calendar_has_one_dialog_with_a_source(tmp_path):
    from pymetrix.commands.nowcast_tools import (ReleaseCalendarFromFred, ReleaseCalendarFromRules, ReleaseCalendarFromTable,
                                                 ReleaseCalendarFromVintages)

    paths = _paths()
    assert paths["ReleaseCalendarFromTable"].endswith("→ Release calendar…")
    for retired in (ReleaseCalendarFromFred, ReleaseCalendarFromRules, ReleaseCalendarFromVintages):
        assert COMMANDS[retired.__name__].menu is None and retired.__name__ not in paths
    assert "release calendar from rules" in search_terms("ReleaseCalendarFromTable")

    s = Session()
    merged = ReleaseCalendarFromTable(source="rules", rules="pmi: first business day", first="2024-01", last="2024-06",
                                      holidays="none")
    alone = ReleaseCalendarFromRules("pmi: first business day", "2024-01", "2024-06", holidays="none")
    assert merged.validate(s) == [] and merged.to_code() == alone.to_code()
    assert merged.to_call().source == ReleaseCalendarFromTable.command_id  # recorded by the dialog that made it
    s.run(merged)
    pd.testing.assert_frame_equal(s["calendar"].table, alone.to_call().run(Session()).table)
    assert from_json(to_json(merged)) == merged
    assert ReleaseCalendarFromTable(source="rules", rules="pmi first Friday", first="2024-01",
                                    last="2024-03").validate(s)[0].startswith("write each rule")
    fred = ReleaseCalendarFromTable(source="FRED", series="emp=PAYEMS", first_day="2026-01-01")
    assert fred.to_code() == ReleaseCalendarFromFred("emp=PAYEMS", start="2026-01-01").to_code()
    assert ReleaseCalendarFromTable(source="vintages", vintages="v").to_code() == ReleaseCalendarFromVintages("v").to_code()

    table = tmp_path / "cal.csv"
    table.write_text("series,period,date\npayrolls,2025-01,2025-02-07\n")
    old = to_json(ReleaseCalendarFromTable(str(table)))  # a step saved before has no source: it reads its table
    del old["fields"]["source"]
    step = from_json(old)
    assert step.source == "a table" and step.validate(s) == []
    s.run(step)
    assert "calendar" in s.objects
