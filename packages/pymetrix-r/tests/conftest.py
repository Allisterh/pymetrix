"""The R plugin's tests: skipped where the plugin is not installed or on the path (the core-only run)."""

import importlib.util

collect_ignore_glob = [] if importlib.util.find_spec("pymetrix_r") is not None else ["test_*.py"]


# no test reaches the network (tests/network_guard.py, the core tests' guard): its autouse fixture, here too
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_CORE_TESTS = _Path(__file__).resolve().parents[3] / "tests"
if _CORE_TESTS.is_dir() and str(_CORE_TESTS) not in _sys.path:
    _sys.path.insert(0, str(_CORE_TESTS))
from network_guard import no_network  # noqa: E402, F401
