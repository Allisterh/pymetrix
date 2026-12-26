"""A read from a file or a data service that fails is not kept in History: it made nothing and would only fail again
(docs/known-gaps.md; qa/a31/end-to-end.md, a connector read that FRED refused stayed as a failed step). Its error
says so; other failed steps are still recorded as failed, and a failed read leaves Undo and Redo as they were."""
from __future__ import annotations

import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.commands import FitEquation, LoadData, Session
from pymetrix.commands.session import READ_NOT_KEPT
from pymetrix.errors import SpecificationError


def test_a_failed_read_is_not_kept_in_history(tmp_path):
    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    s.run(FitEquation("c ~ y", name="fit"))
    s.undo()
    events: list[str] = []
    emit = s._emit
    s._emit = lambda kind, **fields: (events.append(kind), emit(kind, **fields))[1]
    steps = len(s.history)
    with pytest.raises(Exception) as info:
        s.run(LoadData(str(tmp_path / "missing.csv"), name="other"))
    assert READ_NOT_KEPT in getattr(info.value, "__notes__", ())
    assert len(s.history) == steps and "other" not in s.objects
    assert "failed" in events  # observers (usage counts) still hear of it
    assert s.redo_blocked() is None  # the step undone can still be redone
    assert "missing.csv" not in s.script()
    # a step that is not a read still stays in History as failed, for diagnosis
    with pytest.raises(SpecificationError):
        s.run(FitEquation("c ~ nothing_here", name="bad"))
    assert len(s.history) == steps + 1 and not s.history[-1].ok


def test_a_typed_read_that_fails_stays_as_typed_code_does(tmp_path):
    s = Session()
    from pymetrix.commands import RunCode

    with pytest.raises(Exception):
        s.run(RunCode(f"d = Dataset.read({str(tmp_path / 'missing.csv')!r})"))
    assert len(s.history) == 1 and not s.history[-1].ok


def test_a_read_dialog_box_says_nothing_was_added(tmp_path):
    pytest.importorskip("PySide6.QtWidgets")
    from _three_ways import qt_app

    from pymetrix.ui.dialog_checks import error_box

    qt_app()
    exc = FileNotFoundError("no such file: missing.csv")
    exc.add_note(READ_NOT_KEPT)
    box = error_box(None, "Load data", exc, show=False)
    assert READ_NOT_KEPT in box.informativeText()
    plain = error_box(None, "Load data", pd.errors.EmptyDataError("empty"), show=False)
    assert READ_NOT_KEPT not in plain.informativeText()
