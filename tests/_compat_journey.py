"""The installed-set journey of issue #21, run as a script in a process of its own (tests/test_release_gates_compat.py):

    python tests/_compat_journey.py OUT.json WORK_DIR [--without-mixedfreq]

On synthetic data, offline: a data vintage → the ragged edge filled → temporal disaggregation → an at-risk tail fit →
a conditional scenario → simulated paths from labelled frames whose rows and columns come in other orders
(``Paths.from_draws``) → ``reconcile_paths`` → ``aggregate_paths`` → ``save_result``; then a mixed-frequency step (the
optional pymetrix-mixedfreq plugin), and a project holding one, inspected (``inspect_project``) and opened
(``load_project``). Each step's outcome is written to OUT.json for the test to check.

``--without-mixedfreq`` runs it as if pymetrix-mixedfreq were not installed (the package cannot be imported and its
distribution, entry points and version are not found), so the plugin's absence is seen as a user without it sees it.
Nothing here reads the network or a file outside WORK_DIR.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

HIDDEN_DIST, HIDDEN_MODULE = "pymetrix-mixedfreq", "pymetrix_mixedfreq"


def hide_mixedfreq() -> None:
    """Make pymetrix-mixedfreq look uninstalled to this process (before pymetrix is imported)."""
    import importlib.metadata as md

    class Blocker:
        def find_spec(self, name, path=None, target=None):
            if name == HIDDEN_MODULE or name.startswith(HIDDEN_MODULE + "."):
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return None

    sys.meta_path.insert(0, Blocker())
    entry_points, version, packages = md.entry_points, md.version, md.packages_distributions

    def visible_entry_points(**kw):
        found = entry_points(**kw)
        kept = [ep for ep in found if not ep.value.startswith(HIDDEN_MODULE)]
        return md.EntryPoints(kept) if isinstance(found, md.EntryPoints) else kept

    def visible_version(name):
        if name.lower().replace("_", "-") == HIDDEN_DIST:
            raise md.PackageNotFoundError(name)
        return version(name)

    def visible_packages():
        return {k: v for k, v in packages().items() if k != HIDDEN_MODULE}

    md.entry_points, md.version, md.packages_distributions = visible_entry_points, visible_version, visible_packages


def journey(work: Path) -> dict:
    import numpy as np
    import pandas as pd

    import pymetrix
    from pymetrix import (Constraints, Dataset, Paths, TemporalDisaggregation, VintageTable, aggregate_paths, at_risk,
                          reconcile_paths, save_result)
    from pymetrix.saved import load_result

    out: dict = {"pymetrix": pymetrix.__version__, "pymetrix_file": pymetrix.__file__, "steps": {}}
    steps = out["steps"]
    caps = pymetrix.capabilities()
    out["plugins"] = {p["name"]: p["status"] for p in caps["plugins"]}
    out["plugin_problems"] = caps["plugin_problems"]

    rng = np.random.default_rng(21)
    q = pd.period_range("2012Q1", "2024Q4", freq="Q")
    n = len(q)
    fci = np.zeros(n)  # financial conditions: an AR(1)
    for t in range(1, n):
        fci[t] = 0.7 * fci[t - 1] + rng.normal()
    ind = 100 + np.cumsum(0.5 + 0.3 * rng.normal(size=n) - 0.2 * np.r_[0.0, fci[:-1]])
    gdp_q = 2 * ind + rng.normal(0, 0.5, n)  # the quarterly truth, seen only as annual sums

    # 1. a data vintage: the indicator as known on 1 January 2025 (the November vintage; February's is later)
    nov = pd.Series(ind, index=q)
    nov.iloc[-2:] = np.nan
    feb = pd.Series(ind + 0.1, index=q)
    feb.iloc[-1:] = np.nan
    vintages = VintageTable("ind", pd.DataFrame({"2024-11-15": nov, "2025-02-15": feb}))
    known = vintages.as_of("2025-01-01")
    steps["vintage"] = {"used": str(vintages.vintage_on("2025-01-01").date()), "last": str(known.last_valid_index()),
                        "value": float(known.dropna().iloc[-1])}

    # 2. the ragged edge (ind two quarters behind fci) filled
    data = Dataset.from_frame(pd.DataFrame({"ind": known, "fci": fci}, index=q))
    edge = data.ragged_edge()
    filled = data.fill_edge(lags=2)
    steps["ragged edge"] = {"behind": {str(k): int(v) for k, v in edge.to_frame()["periods behind"].items()},
                            "missing after": int(filled.frame["ind"].isna().sum()),
                            "kept": bool(np.allclose(filled.frame["ind"].iloc[:-2], known.iloc[:-2]))}

    # 3. temporal disaggregation of the annual totals on the filled indicator
    years = pd.period_range("2012", "2024", freq="Y")
    annual = Dataset.from_frame(pd.DataFrame({"gdp": gdp_q.reshape(-1, 4).sum(axis=1)}, index=years))
    td = TemporalDisaggregation("gdp ~ ind", method="chow-lin").fit(annual, filled)
    quarterly = td.series
    steps["temporal disaggregation"] = {
        "periods": len(quarterly), "annual gap": float(np.max(np.abs(quarterly.to_numpy().reshape(-1, 4).sum(axis=1)
                                                                       - annual.frame["gdp"].to_numpy())))}

    # 4. the at-risk tail fit: growth one quarter ahead on growth and financial conditions (a skewed t each period)
    frame = filled.frame.copy()
    frame["gdp"] = quarterly
    frame["growth"] = 400 * np.log(frame["gdp"]).diff()
    model_data = Dataset.from_frame(frame.dropna())
    risk = at_risk(model_data, "growth", ["growth", "fci"], horizons=[1])
    tail = risk.at_risk()
    steps["at risk"] = {"columns": [str(c) for c in tail.columns], "rows": len(tail), "fit": risk.fit,
                        "latest": float(tail["at risk"].iloc[-1])}

    # 5. a conditional scenario: financial conditions one standard deviation tighter
    scenario = risk.scenario(shift={"fci": float(np.std(fci))})
    base = risk.predictive(horizon=1)
    steps["scenario"] = {"median": float(scenario.quantiles.loc[1, 0.5]), "baseline median": float(base.quantile(0.5)),
                         "5%": float(scenario.quantiles.loc[1, 0.05])}

    # 6. simulated paths from labelled frames, each series' rows (draws) and columns (periods) in another order
    future = pd.period_range("2025Q1", periods=4, freq="Q")
    draws = 200
    labels = [f"sim-{i:03d}" for i in range(draws)]
    a = scenario.predictives[1].sample(draws * 4, seed=1).reshape(draws, 4)
    b = base.sample(draws * 4, seed=2).reshape(draws, 4)
    total = a + b + rng.normal(0, 0.3, (draws, 4))
    cols = [str(p) for p in future]
    frames = {"a": pd.DataFrame(a, index=labels, columns=cols),
              "b": pd.DataFrame(b, index=labels, columns=cols).iloc[rng.permutation(draws)],
              "total": pd.DataFrame(total, index=labels, columns=cols).iloc[rng.permutation(draws)][cols[::-1]]}
    paths = Paths.from_draws(frames, future)
    steps["paths"] = {"labels": list(paths.labels[:3]), "count": len(paths.labels),
                      "b aligned": bool(np.allclose(paths.frame("b")["sim-007"].to_numpy(), b[7])),
                      "total aligned": bool(np.allclose(paths.frame("total")["sim-123"].to_numpy(), total[123]))}

    # 7. reconciled draw by draw to total = a + b, labels kept
    constraints = Constraints.from_identities(Dataset.from_frame(pd.DataFrame(paths.mean(), index=future)), "total = a + b")
    coherent = reconcile_paths(paths, constraints)
    gap = (coherent.frame("total") - coherent.frame("a") - coherent.frame("b")).abs().to_numpy().max()
    steps["reconcile"] = {"check": float(coherent.check()), "gap": float(gap), "labels kept": list(coherent.labels) == list(paths.labels)}

    # 8. aggregated to the year, each draw before its quantiles, labels kept
    agg = aggregate_paths(coherent, "Y", "sum")
    year = agg.frame("total")
    steps["aggregate"] = {"periods": [str(p) for p in agg.paths.index], "labels kept": list(agg.labels) == list(paths.labels),
                          "sim-042": float(year["sim-042"].iloc[0]),
                          "sim-042 by hand": float(coherent.frame("total")["sim-042"].sum())}

    # 9. saved as a result file and read back
    saved = save_result(agg, work / "annual_paths")
    back = load_result(saved)
    steps["save result"] = {"file": saved.name, "kind": back.kind, "by": back.package_version}

    # 10. the mixed-frequency step: the quarterly regression estimated from the annual totals directly
    plugin = next((p for p in caps["plugins"] if p["name"] == HIDDEN_DIST), None)
    if plugin is None or plugin["status"] != "available":
        steps["mixed frequency"] = {"status": "missing capability", "capability": HIDDEN_DIST,
                                    "why": "not installed" if plugin is None else plugin["status"]}
    else:
        from pymetrix_mixedfreq import MixedFrequencyRegression

        fit = MixedFrequencyRegression("gdp ~ ind", lags=1).fit(annual, filled)
        steps["mixed frequency"] = {"status": "ok", "coefficients": len(fit.params.values)}

    out["project"] = project_journey(work)
    return out


def project_journey(work: Path) -> dict:
    """A project of steps on the bundled simulated economy, one of them a recorded mixed-frequency call: inspected,
    then opened."""
    import zipfile

    import pymetrix
    from pymetrix.commands import ConvertFrequency, Disaggregate, FitEquation, LoadExample, Session, load_project, save_project

    s = Session()
    s.run(LoadExample("sample_macro"))
    s.run(ConvertFrequency(data="data", freq="Y", how="sum", name="annual"))
    s.run(Disaggregate("y ~ c + i", low="annual", high="data", add_to_high=False, name="td"))
    s.run(FitEquation("c ~ y", name="fit"))
    path = save_project(s, work / "with_mixedfreq.pymx")
    # the step the Mixed frequency → Dynamic regression… dialog records: its recorded call
    step = {"id": "pymetrix:call", "version": 2, "command": "Call", "outputs": ["mf"],
            "fields": {"function": "mixedfreq:regression", "version": 1, "receiver": None, "output": "mf", "source": "",
                       "arguments": {"low": {"$ref": "annual"}, "high": {"$ref": "data"}, "formula": "y ~ c", "lags": 1}}}
    with zipfile.ZipFile(path) as z:
        items = {i.filename: z.read(i.filename) for i in z.infolist()}
    items["commands.json"] = json.dumps(json.loads(items["commands.json"]) + [step]).encode()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in items.items():
            z.writestr(name, data)
    before = path.read_bytes()
    report = pymetrix.inspect_project(path)
    opened = load_project(path)
    return {"unchanged": path.read_bytes() == before,
            "inspected": {"ok": report["ok"], "problems": report["problems"],
                          "steps": [{"status": x["status"], "message": x["message"], "plugin": x.get("plugin")} for x in report["steps"]],
                          "plugins": {p["name"]: p["status"] for p in report["plugins"]}},
            "opened": {"steps": [{"ok": r.ok, "skipped": r.skipped, "error": r.error or ""} for r in opened.history],
                       "missing_plugins": dict(opened.missing_plugins), "objects": sorted(opened.objects)}}


def main(argv: list[str]) -> int:
    out_path, work = Path(argv[0]), Path(argv[1])
    if "--without-mixedfreq" in argv:
        hide_mixedfreq()
    try:
        result = journey(work)
    except Exception:  # the test reads the traceback from the file
        result = {"error": traceback.format_exc()}
    out_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
