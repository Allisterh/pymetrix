"""The heterogeneous-agent plugin's tests: skipped where the plugin or sequence-jacobian (with numba) is not installed
(the core-only run, and any Python numba does not support yet)."""

import importlib.util

_ready = all(importlib.util.find_spec(m) is not None for m in ("pymetrix_ha", "sequence_jacobian", "numba"))
collect_ignore_glob = [] if _ready else ["test_*.py"]


# no test reaches the network (tests/network_guard.py, the core tests' guard): its autouse fixture, here too
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_CORE_TESTS = _Path(__file__).resolve().parents[3] / "tests"
if _CORE_TESTS.is_dir() and str(_CORE_TESTS) not in _sys.path:
    _sys.path.insert(0, str(_CORE_TESTS))
from network_guard import no_network  # noqa: E402, F401
