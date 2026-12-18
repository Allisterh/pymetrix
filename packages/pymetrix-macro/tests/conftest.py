"""The DSGE plugin's tests: skipped where the plugin is not installed (the core-only run). They moved here from the
core's tests with the modules they test (docs/design/plugin-split.md, stage 2), and keep using the core tests' fixtures
(tests/fixtures: Dynare's and IRIS's reference files) and helpers, and the core conftest's fixtures."""

import importlib.util
import os
import sys
from pathlib import Path

CORE_TESTS = Path(__file__).resolve().parents[3] / "tests"
if str(CORE_TESTS) not in sys.path:
    sys.path.insert(0, str(CORE_TESTS))

collect_ignore_glob = [] if importlib.util.find_spec("pymetrix_macro") is not None else ["test_*.py"]

if not collect_ignore_glob:
    import pytest

    def _core_conftest():
        """The core tests' conftest, loaded under a name of its own (it is ``conftest`` in its own folder)."""
        spec = importlib.util.spec_from_file_location("pymetrix_core_tests_conftest", CORE_TESTS / "conftest.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    _core = _core_conftest()
    # its fixtures: the example datasets and the guards every core test runs with (a private trust store, the
    # working folder kept, the code notation reset, Qt and consoles cleaned up after each module)
    ts, panel, first_run = _core.ts, _core.panel, _core.first_run
    _private_trust_store, _working_folder_kept, _code_notation = (_core._private_trust_store, _core._working_folder_kept,
                                                                   _core._code_notation)
    _qt_garbage_collected_here, _consoles_shut_down_here = _core._qt_garbage_collected_here, _core._consoles_shut_down_here

    def pytest_collection_modifyitems(config, items):
        """Tests marked slow are skipped unless --run-slow or PYMETRIX_SLOW=1, as in the core's tests."""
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
