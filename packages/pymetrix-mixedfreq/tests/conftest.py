"""The mixed-frequency plugin's tests: skipped where it is not installed (the core-only run)."""

import importlib.util
import os
from pathlib import Path

import pytest

collect_ignore_glob = [] if importlib.util.find_spec("pymetrix_mixedfreq") is not None else ["test_*.py"]


def pytest_collection_modifyitems(config, items):
    """Tests marked slow are skipped unless --run-slow or PYMETRIX_SLOW=1, as in the core's tests: also when this
    folder is run on its own, without the core tests' conftest (then PYMETRIX_SLOW=1 runs them: --run-slow is that
    conftest's option)."""
    if config.getoption("--run-slow", default=False) or os.environ.get("PYMETRIX_SLOW", "") not in ("", "0"):
        return
    here = Path(__file__).parent
    skip = pytest.mark.skip(reason="slow: run with --run-slow or PYMETRIX_SLOW=1")
    for item in items:
        if item.get_closest_marker("slow") is not None and here in Path(str(item.fspath)).parents:
            item.add_marker(skip)


# no test reaches the network (tests/network_guard.py, the core tests' guard): its autouse fixture, here too
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_CORE_TESTS = _Path(__file__).resolve().parents[3] / "tests"
if _CORE_TESTS.is_dir() and str(_CORE_TESTS) not in _sys.path:
    _sys.path.insert(0, str(_CORE_TESTS))
from network_guard import no_network  # noqa: E402, F401
