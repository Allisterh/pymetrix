"""Solve receipts: what a host records about each model solve, read from codes and fields, never from messages.

Four solves of small synthetic models, each turned into one step of an ordered receipt:

1. a solve that converges with the solver asked for (``Newton()``);
2. a ``Fallback`` whose first solver (Gauss-Seidel, given two iterations) fails, so Newton solves each period: the
   step records the solver asked for (``requested``), the one that solved (``actual``) and why it fell back
   (``reason``, the first failure's code);
3. a target its instrument cannot reach (``s = exp(u)`` held at -1): ``infeasible_hold``, at its period;
4. a solver given too few iterations: ``no_convergence``, with the period, iterations, residual and worst equation.

Each step is a dict: ``step``, ``requested``, ``actual``, ``versions`` (pymetrix's and, for a solve a plugin did, that
plugin's, from ``pymetrix.capabilities()`` and ``Provenance.backend``), ``status``, ``reason`` (a code of
``pymetrix.errors.MODEL_ERROR_CODES``, "" when nothing went wrong), ``span``, ``period`` (the period that failed, if
one did) and ``details``. A host adapts ``receipt_step`` to its own receipt format; choosing a closure and approving
the result stay with it. Only public names are used.

Run it from the repository folder:  python examples/model_solve_receipt.py
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

import pymetrix
from pymetrix import Dataset, Equation, Fallback, GaussSeidel, Model, ModelError, Newton, Scenario

SPAN = ("2021Q1", "2021Q4")


def _quarters() -> pd.PeriodIndex:
    return pd.period_range("2020Q1", periods=12, freq="Q", name="time")


def consumption_model() -> tuple[Model, Dataset]:
    """Consumption, income and wages: nonlinear (a log), so Gauss-Seidel needs more than two iterations."""
    model = Model([Equation("c = 0.5*y + 0.3*c[-1] + 0.1*log(w)", name="cons"), Equation("y = c + g", name="gdp"),
                   Equation("w = 0.9*w[-1] + 0.1*y", name="wage")])
    return model, Dataset.from_frame(pd.DataFrame({"c": 1.0, "y": 2.0, "w": 1.0, "g": 1.0}, index=_quarters()))


def supply_model() -> tuple[Model, Dataset]:
    """Supply is exp(u): no value of u gives negative supply."""
    model = Model([Equation("s = exp(u)", name="supply"), Equation("y = s + g", name="gdp")])
    return model, Dataset.from_frame(pd.DataFrame({"s": 1.0, "y": 2.0, "g": 1.0, "u": 0.0}, index=_quarters()))


def installed_versions() -> dict[str, str]:
    """pymetrix's version and each available plugin's, as ``pymetrix.capabilities()`` reports them."""
    caps = pymetrix.capabilities()
    return {"pymetrix": caps["pymetrix"],
            **{p["name"]: p["version"] for p in caps["plugins"] if p["status"] == "available"}}


def receipt_step(step: int, solve: Any, installed: dict[str, str]) -> dict[str, Any]:
    """One receipt step: ``solve()`` run, its outcome read from ``Solution.convergence`` and ``Provenance`` when it
    succeeds, from ``ModelError.code`` and ``details`` (and the error's convergence table) when it fails."""
    try:
        solution = solve()
    except ModelError as exc:
        table = getattr(exc, "convergence", None)  # absent when refused before any period was solved
        details = dict(exc.details)
        return {"step": step,
                "requested": str(table["requested"].iloc[-1]) if table is not None else details.get("solver", ""),
                "actual": details.get("solver", ""), "versions": {"pymetrix": installed["pymetrix"]},
                "status": "failed", "reason": exc.code, "span": SPAN, "period": details.get("period"),
                "details": details}
    table = solution.convergence
    prov = solution.provenance
    versions = {"pymetrix": prov.package_version}
    if prov.backend:  # a plugin did the solving: its name and version too
        versions[prov.backend["name"]] = prov.backend["version"]
    reasons = [r for r in table["reason"] if r]
    worst = int(np.nanargmax(table["residual"].to_numpy(float))) if table["residual"].notna().any() else None
    return {"step": step, "requested": str(table["requested"].iloc[0]), "actual": ", ".join(dict.fromkeys(table["solver"])),
            "versions": versions, "status": solution.status, "reason": reasons[0] if reasons else "", "span": SPAN,
            "period": None,
            "details": {"fallback": bool(table["fallback"].any()), "fallback_periods": [str(p) for p in table.index[table["fallback"]]],
                        "attempts": table.attrs.get("attempts", {}), "iterations": int(table["iterations"].sum()),
                        "residual": None if worst is None else float(table["residual"].iloc[worst]),
                        "equation": None if worst is None else str(table["equation"].iloc[worst])}}


def receipt() -> list[dict[str, Any]]:
    """The four solves' steps, in order."""
    installed = installed_versions()
    consumption, data = consumption_model()
    supply, supply_data = supply_model()
    unreachable = Scenario(hold={"s": {"2021Q2": -1.0}}, free=["u"], partial=True)
    solves = [
        lambda: consumption.solve(data, SPAN, solver=Newton()),
        lambda: consumption.solve(data, SPAN, solver=Fallback(GaussSeidel(max_iter=2), Newton())),
        lambda: supply.solve(supply_data, SPAN, scenario=unreachable, solver=Newton()),
        lambda: consumption.solve(data, SPAN, solver=Newton(max_iter=1)),
    ]
    return [receipt_step(i, solve, installed) for i, solve in enumerate(solves, start=1)]


if __name__ == "__main__":
    for s in receipt():
        print(f"{s['step']}. {s['status']:<9} requested {s['requested']:<24} actual {s['actual']:<20} "
              f"reason {s['reason'] or '-':<16} period {s['period'] or '-'}  versions {s['versions']}")
