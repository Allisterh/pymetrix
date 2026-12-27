"""How tests/fixtures/projects/release_<version>.pymx and .json are made: one project per release from the first beta on,
and per 0.1.x release, saved by that release from PyPI in a virtual environment of its own (docs/releasing.md):

    pip install pymetrix==<version>
    python tests/fixtures/projects/make_release.py tests/fixtures/projects

A core project on the bundled sample_macro data, with no plugin: dialogs (load, generate, filter, an equation, a VAR,
a test, a forecast), a recorded call (``gph``) and typed code (an impulse response, a unit-root test, an ARIMA). The JSON holds
the numbers it gave then; tests/test_release_projects.py opens every such project in this checkout and compares them
(docs/design/beta-plan.md, section 7 and item 12). ``numbers`` is shared with the test, so it uses only what every
release since 0.1.0a31 offers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

STEPS = ["LoadExample", "GenerateSeries", "GenerateSeries", "Filter", "FitEquation", "GenerateSeries", "FitVAR", "RunTest",
         "Forecast", "Call", "RunCode"]
CODE = """import pymetrix as pm
irf = var.irf(8)
adf = data.test("adf", "dly", lags=4)
arima = pm.SARIMA("dly", order=(1, 0, 1)).fit(data)
"""


def _floats(values: Any) -> list[Any]:
    return np.round(np.asarray(values, dtype=float), 12).tolist()


def numbers(session: Any) -> dict[str, Any]:
    """What the project gives: each result's numbers, rounded to 12 digits."""
    eq, var, arima = session["eq"], session["var"], session["arima"]
    data = session["data"]
    return {
        "steps": [type(r.command).__name__ for r in session.history],
        "hp_trend": _floats(data["ly_trend"].values[-8:]),
        "eq": dict(zip(eq.params.names, _floats(eq.params.values), strict=True)),
        "eq_se": _floats(np.sqrt(np.diag(eq.params.cov))),
        "var": dict(zip(var.params.names, _floats(var.params.values), strict=True)),
        "lm_test": _floats([session["test"].statistic, session["test"].p_value]),
        "forecast": _floats(session["forecast"]["dly"].values),
        "irf": _floats(np.asarray(session["irf"].values)[:, 0, 1]),
        "adf": _floats([session["adf"].statistic, session["adf"].p_value]),
        "gph": _floats([session["memory"].statistic, session["memory"].p_value]),
        "arima": dict(zip(arima.params.names, _floats(arima.params.values), strict=True)),
    }


def make(folder: Path) -> Path:
    import pymetrix
    from pymetrix.calls import make_call
    from pymetrix.codec import Ref
    from pymetrix.commands import Session, save_project
    from pymetrix.commands.registry import COMMAND_IDS

    def dialog(identifier: str, *args: Any, **fields: Any) -> Any:
        return COMMAND_IDS[f"pymetrix:{identifier}"].cls(*args, **fields)

    s = Session()
    s.run(dialog("load_example", "sample_macro"))
    s.run(dialog("generate_series", "dly", "400*dlog(y)", keep_updated=False))
    s.run(dialog("generate_series", "ly", "100*log(y)", keep_updated=False))
    s.run(dialog("filter", "ly", method="HP", keep_updated=False))
    s.run(dialog("fit_equation", "dly ~ dly[-1] + dly[-2]", name="eq"))
    s.run(dialog("generate_series", "dli", "400*dlog(i)", keep_updated=False))
    s.run(dialog("fit_var", "dly, dli", lags="2", name="var"))
    s.run(dialog("run_test", "eq", "breusch_godfrey", options="lags=4", name="test"))
    s.run(dialog("forecast", "var", "2019Q1", "2020Q4", name="forecast"))
    s.run(make_call("pymetrix:gph", output="memory", data=Ref("data"), variable="dly"))  # a recorded call
    s.run_code(CODE)
    assert [type(r.command).__name__ for r in s.history] == STEPS
    stem = f"release_{pymetrix.__version__}"
    save_project(s, folder / f"{stem}.pymx")
    (folder / f"{stem}.json").write_text(json.dumps({"version": pymetrix.__version__, "results": numbers(s)}, indent=1)
                                         + "\n", encoding="utf-8")
    print(s.script())
    return folder / f"{stem}.pymx"


if __name__ == "__main__":
    print(make(Path(sys.argv[1])))
