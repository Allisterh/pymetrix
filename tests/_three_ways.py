"""Shared by the 0.1.0a31 end-to-end gates (tests/test_release_gates_a31_*.py): one journey run three ways.

(a) through the desktop's dialogs: each step opened in its generated dialog (``pymetrix.ui.qt.command_dialog``,
offscreen Qt) filled from the step, and accepted, so that the dialog builds the command and runs it as OK does;
(b) as the session's Python script (``Session.script()``), run in a fresh namespace;
(c) as the project saved and reopened (``load_project``), every step computed again.

Each path gives a summary (a function of the objects it leaves) which must agree with the others: numbers to 1e-9
(relative), everything else (labels, units, periods, sample, provenance) exactly.
"""

from __future__ import annotations

import dataclasses

import math
import os
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np


def floats(values) -> list:
    """Floats for comparison: NaN as None."""
    return [None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v) for v in np.asarray(values, float).ravel()]


def agree(a, b, where: str = "") -> None:
    """``a`` and ``b`` agree: numbers to 1e-9 (relative), everything else exactly; ``where`` names the first difference."""
    if isinstance(a, dict) and isinstance(b, dict):
        assert sorted(a) == sorted(b), f"{where}: keys {sorted(a)} != {sorted(b)}"
        for k in a:
            agree(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b), f"{where}: {len(a)} items != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            agree(x, y, f"{where}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert a is not None and b is not None and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12), f"{where}: {a!r} != {b!r}"
    else:
        assert a == b, f"{where}: {a!r} != {b!r}"


def qt_app():
    """The offscreen QApplication (skips when PySide6 is not installed)."""
    import pytest

    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def through_dialog(session, step) -> Any:
    """Run ``step`` as its dialog does: opened filled in from it, its code shown as the step's, accepted (OK).

    The dialog builds the command from its editors, so a field the dialog cannot hold, or one it changes, shows here
    as a difference from ``step``. Error boxes fail the test rather than wait for a click.

    Without PySide6 (the no-extras jobs) the step is run as the dialog runs it, ``session.run``: the script and the
    project are still checked against it."""
    try:
        from PySide6 import QtWidgets
    except ImportError:
        before = len(session.history)
        out = session.run(step)
        assert len(session.history) == before + 1 and session.history[-1].ok, f"{type(step).__name__} was not recorded"
        return out

    from pymetrix.commands.session import _dialog_code
    from pymetrix.ui.qt import command_dialog

    qt_app()
    dialog = command_dialog(type(step), session, initial=step)
    try:  # the code the session records for the step (a nowcast backtest's step, through nbt.as_backtest())
        assert dialog.code_text() == _dialog_code(step, session), f"{type(step).__name__}: the dialog's code differs from the step's"
        before = len(session.history)
        original = QtWidgets.QMessageBox.critical

        def no_box(*args, **kwargs):  # a message box would wait for a click
            raise AssertionError(f"{type(step).__name__}: a message box: {args[1:]}")

        QtWidgets.QMessageBox.critical = no_box
        try:
            box = dialog.findChild(QtWidgets.QDialogButtonBox)
            box.accepted.emit()  # OK, as a click on it
        finally:
            QtWidgets.QMessageBox.critical = original
        error = getattr(dialog, "last_error", None)
        assert error is None, f"{type(step).__name__}: the dialog showed an error"
        assert dialog.command == step, f"the dialog built {dialog.command!r}, not {step!r}"
        assert len(session.history) == before + 1 and session.history[-1].ok, f"{type(step).__name__} was not recorded"
        return dialog.result_value
    finally:
        dialog.close()


def run_script(script: str, **objects) -> dict:
    """A session's script run in a fresh namespace (``objects`` given to it, as inputs the script does not make)."""
    namespace: dict = {"__name__": "__main__", **objects}
    exec(compile(script, "<session script>", "exec"), namespace)  # noqa: S102 - the session's own script
    return namespace


def reopen(project: Path, trust: bool = True):
    """The project opened again (every step computed again), with the warnings opening gave."""
    from pymetrix.commands.project import load_project

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opened = load_project(project, trust=trust)
    return opened, [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


def three_ways(root: Path, steps: list, summary: Callable[[dict], dict], *, setup: Callable[[Any], None] | None = None,
               dialogs: bool = True, script_inputs: Callable[[Any], dict] | None = None) -> dict:
    """``steps`` run (a) through their dialogs (or, with ``dialogs=False``, through ``Session.run`` as the dialogs
    do, for a step without a generated dialog), (b) as the session's script and (c) as the saved project reopened.

    ``setup(session)`` prepares a fresh session (objects that are not steps); ``script_inputs(session)`` gives the
    names the script needs that it does not make. Returns each path's summary under "a", "b", "c", and the session,
    its script, the project and the reopened session's warnings."""
    from pymetrix.commands import Session
    from pymetrix.commands.project import save_project

    out: dict = {}
    session = Session()
    session.set_mode("manual")
    if setup is not None:
        setup(session)
    for step in steps:
        through_dialog(session, step) if dialogs else session.run(step)
    out["session"], out["a"] = session, summary(session.objects)
    out["script"] = session.script()
    out["b"] = summary(run_script(out["script"], **(script_inputs(session) if script_inputs else {})))
    # the steps as quick ones: timed as they ran, a slow runner's fit can take EXPENSIVE seconds, and the reopened
    # (Manual) project then defers it rather than computing it again, which path (c) is about
    session.history[:] = [dataclasses.replace(r, seconds=0.0) for r in session.history]
    out["project"] = save_project(session, root / "journey.pymx")
    out["opened"], out["c warnings"] = reopen(out["project"])
    out["c"] = summary(out["opened"].objects)
    return out
