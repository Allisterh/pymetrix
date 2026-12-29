"""docs/compatibility.md: what it says this checkout has, it has, as named (issue #21); what it says older releases
lack was checked against their tags when written."""

from __future__ import annotations

import inspect
from pathlib import Path

import pymetrix

DOC = (Path(__file__).resolve().parents[1] / "docs" / "compatibility.md").read_text(encoding="utf-8")


def test_the_capabilities_the_table_names_are_here():
    from pymetrix import Paths, aggregate_paths, nowcast_refresh, reconcile_paths  # noqa: F401
    from pymetrix.forecasting import ForecastStore, backtest
    from pymetrix.heatmap import SurveillanceHeatmap
    from pymetrix.midas import FittedMIDAS
    from pymetrix.nowcast import FittedBridge, FittedDynamicFactor
    from pymetrix.quantile_risk import AtRisk, TailCalibration, tail_calibration  # noqa: F401

    assert callable(pymetrix.capabilities) and callable(pymetrix.inspect_project) and callable(pymetrix.plot_data)
    assert {"labels", "draw_labels", "aggregate", "from_draws"} <= set(dir(Paths))
    for method in ("scores", "accuracy"):
        assert {"rounds", "outcomes", "path"} <= set(inspect.signature(getattr(ForecastStore, method)).parameters)
    assert hasattr(ForecastStore, "errors") and "outcomes" in inspect.signature(backtest).parameters
    assert {"fitted", "update_policy"} <= set(inspect.signature(nowcast_refresh).parameters)
    for cls in (FittedBridge, FittedMIDAS, FittedDynamicFactor):
        assert {"as_of", "refit"} <= set(inspect.signature(cls.update).parameters), cls
    assert hasattr(SurveillanceHeatmap, "diagnostics") and hasattr(SurveillanceHeatmap, "coverage")
    assert hasattr(AtRisk, "calibration") and TailCalibration.plot_kinds == {"calibration": "plot"}
    from pymetrix import Provenance
    from pymetrix.extension import PROVISIONAL, SUPPORTED, maturity  # noqa: F401
    from pymetrix.plugins import API

    from packaging.version import Version

    assert Version(API) >= Version("1.24") and hasattr(Provenance, "maturity")


def test_the_table_covers_what_clients_asked_for():
    for words in ("Paths.from_draws", "capabilities()", "aggregate_paths", "Model.plan", "ModelError.code",
                  "ForecastStore.scores", "update_policy", "plot_data", "SurveillanceHeatmap.diagnostics",
                  "tail_calibration", "missing plugin", "DeprecationWarning", "Provenance.maturity", "PROVISIONAL", "AttributeError", "TypeError", "NotFoundError", "KeyError"):
        assert words in DOC, words
