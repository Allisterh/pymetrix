"""Release gate for issue #21: the installed set, with and without the optional mixed-frequency plugin.

Gate COMPAT-1: one offline journey on synthetic data (tests/_compat_journey.py), run in a process of its own with the
installed pymetrix (in CI's installed-wheel job, the wheel; there the plugins are wheels too, pymetrix-mixedfreq among
them): a data vintage, the ragged edge filled, temporal disaggregation, an at-risk tail fit, a conditional scenario,
simulated paths from labelled frames in permuted orders, reconciled and aggregated draw by draw with the labels kept,
and saved as a result file; then a mixed-frequency step and a project holding one, inspected and opened.

With pymetrix-mixedfreq hidden (as if not installed), the mixed-frequency step is reported by name as a missing
capability, the project's inspection names the plugin for its step and opening it keeps that step unrun, and every
other step runs and gives the same numbers as with the plugin. Run them with ``pytest -m release_gate``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("statsmodels")

pytestmark = pytest.mark.release_gate
JOURNEY = Path(__file__).parent / "_compat_journey.py"
PLUGIN = "pymetrix-mixedfreq"


def _run(tmp_path_factory, without: bool) -> dict:
    work = tmp_path_factory.mktemp("without" if without else "with")
    out = work / "journey.json"
    env = dict(os.environ, PYMETRIX_HOME=str(work / "home"), PYTHONDONTWRITEBYTECODE="1")
    # the installed pymetrix, as a user's script finds it (not this checkout's src, which pytest's pythonpath adds)
    env.pop("PYTHONPATH", None)
    cmd = [sys.executable, str(JOURNEY), str(out), str(work)] + (["--without-mixedfreq"] if without else [])
    done = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0 and out.is_file(), done.stderr[-4000:]
    result = json.loads(out.read_text(encoding="utf-8"))
    assert "error" not in result, result.get("error")
    return result


@pytest.fixture(scope="module")
def without(tmp_path_factory):
    return _run(tmp_path_factory, without=True)


@pytest.fixture(scope="module")
def with_plugin(tmp_path_factory):
    if importlib.util.find_spec("pymetrix_mixedfreq") is None:
        pytest.skip("pymetrix-mixedfreq is not installed")
    return _run(tmp_path_factory, without=False)


def _the_journey_holds(result: dict) -> None:
    s = result["steps"]
    assert s["vintage"] == {"used": "2024-11-15", "last": "2024Q2", "value": pytest.approx(s["vintage"]["value"])}
    assert s["ragged edge"]["behind"] == {"ind": 2, "fci": 0} and s["ragged edge"]["missing after"] == 0 and s["ragged edge"]["kept"]
    assert s["temporal disaggregation"]["periods"] == 52 and s["temporal disaggregation"]["annual gap"] < 1e-8
    assert s["at risk"]["columns"][0] == "at risk" and s["at risk"]["fit"] == "skewt" and s["at risk"]["rows"] == 51
    assert s["scenario"]["median"] < s["scenario"]["baseline median"]  # tighter conditions: lower growth
    assert s["paths"]["count"] == 200 and s["paths"]["b aligned"] and s["paths"]["total aligned"]
    assert s["reconcile"]["check"] < 1e-9 and s["reconcile"]["gap"] < 1e-9 and s["reconcile"]["labels kept"]
    assert s["aggregate"]["periods"] == ["2025"] and s["aggregate"]["labels kept"]
    assert s["aggregate"]["sim-042"] == pytest.approx(s["aggregate"]["sim-042 by hand"], abs=1e-9)
    assert s["save result"]["kind"] == "PathAggregation" and s["save result"]["file"].endswith(".pymxr")
    assert result["project"]["unchanged"]  # inspecting and opening the project never writes it


def test_without_the_plugin_its_step_is_named_and_the_rest_runs(without):
    _the_journey_holds(without)
    assert PLUGIN not in without["plugins"] and not without["plugin_problems"]
    assert without["steps"]["mixed frequency"] == {"status": "missing capability", "capability": PLUGIN, "why": "not installed"}
    inspected = without["project"]["inspected"]
    assert not inspected["ok"] and inspected["plugins"][PLUGIN] == "missing"
    *rest, mixed = inspected["steps"]
    assert all(x["status"] == "ok" for x in rest)
    assert mixed["status"] == "missing plugin" and mixed["plugin"] == PLUGIN and PLUGIN in mixed["message"]
    assert len(inspected["problems"]) == 1 and inspected["problems"][0].count("pip install") == 1
    opened = without["project"]["opened"]
    *rest, mixed = opened["steps"]
    assert all(x["ok"] and not x["skipped"] for x in rest)
    assert mixed["skipped"] and not mixed["ok"] and PLUGIN in mixed["error"]
    assert list(opened["missing_plugins"]) == [PLUGIN]
    assert opened["objects"] == ["annual", "data", "fit", "td"]  # what does not need the plugin is there


def test_with_the_plugin_every_step_runs(with_plugin):
    _the_journey_holds(with_plugin)
    assert with_plugin["plugins"][PLUGIN] == "available"
    assert with_plugin["steps"]["mixed frequency"]["status"] == "ok"
    inspected = with_plugin["project"]["inspected"]
    assert inspected["ok"] and inspected["steps"][-1]["plugin"] == PLUGIN and inspected["plugins"][PLUGIN] == "installed"
    opened = with_plugin["project"]["opened"]
    assert all(x["ok"] for x in opened["steps"]) and "mf" in opened["objects"] and not opened["missing_plugins"]


def test_the_plugin_changes_nothing_else(without, with_plugin):
    """Unrelated steps give the same numbers with the plugin and without it."""
    a = {k: v for k, v in without["steps"].items() if k != "mixed frequency"}
    b = {k: v for k, v in with_plugin["steps"].items() if k != "mixed frequency"}
    assert a == b and without["pymetrix"] == with_plugin["pymetrix"]
