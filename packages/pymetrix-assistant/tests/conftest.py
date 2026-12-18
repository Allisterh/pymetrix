"""The assistant's tests: skipped where the plugin is not installed (the core-only run)."""

import importlib.util

collect_ignore_glob = [] if importlib.util.find_spec("pymetrix_assistant") is not None else ["test_*.py"]


def pytest_configure(config):
    """The app's settings (Show the code, the local model's address) go to a folder of the test run, not the user's
    own, as pymetrix's tests do: QSettings' default format is set to INI files in that folder."""
    try:
        from PySide6.QtCore import QSettings
    except ImportError:
        return
    import tempfile

    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, tempfile.mkdtemp(prefix="pymetrix-settings-"))


# no test reaches the network (tests/network_guard.py, the core tests' guard): its autouse fixture, here too
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_CORE_TESTS = _Path(__file__).resolve().parents[3] / "tests"
if _CORE_TESTS.is_dir() and str(_CORE_TESTS) not in _sys.path:
    _sys.path.insert(0, str(_CORE_TESTS))
from network_guard import no_network  # noqa: E402, F401
