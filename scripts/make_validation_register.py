"""Build the validation register (docs/reference/validation-register.csv and .md) from the tests themselves.

    python scripts/make_validation_register.py              # into docs/reference
    python scripts/make_validation_register.py <folder>     # elsewhere

Each test that checks an estimator against something outside pymetrix carries a marker,

    @pytest.mark.reference("OLS", "Equation", ref="statsmodels OLS", what="coefficients, standard errors", tol="1e-10")

naming the estimators (the names in ``pymetrix.__all__``), the reference (a library, another program's recorded
output, a published table, a closed form, a hand calculation or recovery from simulation), what is compared and how
closely. The markers are read from the source with ``ast`` (nothing is imported or run), so the register is the same on
every machine. The extras a test needs are read from what it imports. Estimators with no such check are listed in
``NO_REFERENCE`` with the reason, and appear in the register as such.

tests/test_validation_register.py fails when the register differs from what this writes, and when a public estimator
(``public_estimators()``) has neither a marked test nor a ``NO_REFERENCE`` entry. docs/validation.md explains the
kinds of reference and the tolerances in prose.
"""

from __future__ import annotations

import ast
import csv
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST_FOLDERS = ("tests", *(f"packages/{p.name}/tests" for p in sorted((ROOT / "packages").glob("*")) if (p / "tests").is_dir()))
COLUMNS = ("estimator", "reference", "what", "tolerance", "test", "extras")

# a test's imports -> the pymetrix extra that installs them (core dependencies, such as statsmodels and SciPy, need none)
EXTRAS = {"linearmodels": "panel", "arch": "arch", "sklearn": "ml", "lightgbm": "lightgbm", "xgboost": "xgboost",
          "shap": "shap", "PySide6": "qt", "qtconsole": "qt", "qtpy": "qt", "openpyxl": "excel", "docx": "report",
          "numba": "fast", "mcp": "mcp", "ipywidgets": "jupyter", "pymetrix_finance": "finance",
          "pymetrix_seasonal": "seasonal", "pymetrix_eviews": "eviews", "pymetrix_ha": "ha",
          "pymetrix_fiscal": "fiscal", "pymetrix_official_stats": "official-stats", "pymetrix_text": "text",
          "pymetrix_mixedfreq": "mixedfreq"}
# libraries the tests use only as references: not extras of pymetrix, installed separately
TEST_ONLY = ("doubleml", "econml", "spreg", "libpysal", "mapie", "xlogit", "biogeme", "lifelines", "gensim", "textstat")

# The registry groups whose settings classes estimate something (Equation(...).fit(method=OLS()), VAR(...).fit(), ...),
# and the modules whose classes are an estimator's settings (Equation(family=Logit()), Equation(errors=ARMA(1, 0)),
# VAR(prior=Minnesota())).
ESTIMATOR_GROUPS = ("methods", "systems", "models", "variances", "filters", "seasonal", "solvers")
ESTIMATOR_MODULES = ("pymetrix.estimation.families", "pymetrix.estimation.timeseries", "pymetrix.bvar",
                     "pymetrix.bvar_hierarchical")

# Names in pymetrix.__all__ that the rule below would take for estimators but that estimate nothing: data, I/O,
# figures, settings of the session and plumbing. Each with the reason.
NOT_ESTIMATORS = {
    "Dataset": "data container", "Selection": "a list of series names", "Solution": "a model's solved paths (a Dataset)",
    "as_dataset": "data conversion", "dataset": "data conversion", "as_selection": "data conversion",
    "fit_each": "runs other estimators series by series", "test_each": "runs tests series by series",
    "figure_of": "figure", "coefficient_figure": "figure", "heatmap_figure": "figure", "surface_figure": "figure",
    "house_style": "figure settings", "set_house_style": "figure settings", "recessions": "published recession dates",
    "recession_series": "published recession dates", "load_result": "I/O", "save_result": "I/O", "show": "display",
    "plot_data": "a chart's numbers (figure data)", "plot_kinds": "a chart listing (figure data)",
    "plugin_table": "plugin listing", "registry": "plugin registry",
    "capabilities": "lists the installation (versions, plugins, families)", "inspect_project": "reads a project's manifest", "demo": "demo projects", "demos": "demo projects",
    "get_theme": "app settings", "set_theme": "app settings", "themes": "app settings",
    "get_blas_threads": "session settings", "set_blas_threads": "session settings",
    "get_random_generator": "session settings", "set_random_generator": "session settings",
    "random_generator": "session settings", "read_mod": "I/O (reads a Dynare file)", "read_iris": "I/O (reads an IRIS file)",
    "read_eviews": "I/O", "read_eviews_xml": "I/O", "read_eviews_sspace": "I/O", "eviews_series": "I/O",
    "export_model": "I/O (writes a model file)", "parse_regimes": "parses a model's regimes", "read_tcodes": "I/O",
    "read_vintages": "I/O", "read_vintage_file": "I/O", "register_sdmx_provider": "I/O settings", "report_templates": "report templates",
    "knn_weights": "builds a spatial weight matrix", "aggregation_matrix": "builds an aggregation matrix",
    "intervention": "builds an intervention regressor", "weekly_to_monthly": "data transformation",
    "apply_tcodes": "data transformation", "tcode_transform": "data transformation",
    "with_index": "adds price_index or quantity_index to a dataset (checked there)",
    "with_chain_linked": "adds chain_link's volumes to a dataset (checked there)",
    "with_contributions": "adds contributions_to_growth to a dataset (checked there)",
}

# Public estimators with no check against anything outside pymetrix in the test suite, and why. Shrink this list.
NO_REFERENCE: dict[str, str] = {
    "pseudo_disaggregation": "an evaluation harness: it runs the disaggregation methods (themselves matched to tempdisagg) on "
                             "withheld data; its statistics are tested on cases with known answers and by Monte Carlo",
    "disaggregation_metrics": "error statistics computed from their definitions; tested on cases with known answers",
    "average_disaggregations": "a weighted average of fits that are each checked against tempdisagg; the weights follow their "
                               "stated formulas, and the benchmarks hold by construction (tested)",
    "JointDisaggregation": "no outside implementation of joint multivariate disaggregation to compare with: checked against "
                           "GLS written out in the test for given Sigma and rho, against each component's own fit (matched to "
                           "tempdisagg) where the likelihood separates, and by Monte Carlo",
    "indicator_overlap": "a metadata check (which series were built from which), not an estimator: nothing to compare",
    "report_problem": "writes a problem report for the maintainers, not an estimator: nothing to compare",
    "usage_summary": "a read-out of the local usage counts, not an estimator: nothing to compare",
    "clear_usage": "forgets the local usage counts, not an estimator: nothing to compare",
    "count_usage": "switches local usage counting on or off, not an estimator: nothing to compare",
    "figure_defaults": "a settings read-out (the app-wide chart defaults), not an estimator: nothing to compare",
    "set_figure_defaults": "sets the app-wide chart defaults, not an estimator: nothing to compare",
    "block_bootstrap_splits": "index samples for cross-validation, not an estimate: the searches that use them are checked "
                              "against scikit-learn on the same samples (tests/test_block_bootstrap_cv.py)",
    "block_holdout_splits": "index samples for cross-validation, not an estimate: the searches that use them are checked "
                            "against scikit-learn on the same samples (tests/test_block_bootstrap_cv.py)",
    "default_learners": "a list of learner settings, not an estimate: each learner is checked in its own tests",
    "nowcast_refresh": "runs nowcasts and news day by day: checked only against those run directly "
                       "(tests/test_nowcast_refresh.py)",
}


def public_estimators() -> list[str]:
    """The names in ``pymetrix.__all__`` that estimate something: every function, and every settings class registered
    in an estimating group, defined in a settings module or with a ``fit`` method, less ``Fitted*`` results and
    ``NOT_ESTIMATORS``."""
    import inspect

    import pymetrix
    from pymetrix.plugins import load_all, registry

    load_all()
    registered = {e.obj for g in ESTIMATOR_GROUPS for e in registry(g).entries() if isinstance(e.obj, type)}
    out = []
    for name in pymetrix.__all__:
        obj = getattr(pymetrix, name)
        if name in NOT_ESTIMATORS or name.startswith(("Fitted", "_")):
            continue
        if inspect.isclass(obj):
            if obj in registered or obj.__module__ in ESTIMATOR_MODULES or callable(getattr(obj, "fit", None)):
                out.append(name)
        elif callable(obj):
            out.append(name)
    return sorted(out)


def _is_reference(node: ast.expr) -> bool:
    return isinstance(node, ast.Call) and ast.unparse(node.func) in ("pytest.mark.reference", "mark.reference")


def _modules(nodes) -> set[str]:
    """Top-level module names imported (or importorskip-ed) anywhere in these nodes."""
    found = set()
    for node in nodes:
        for n in ast.walk(node):
            if isinstance(n, ast.Import):
                found |= {a.name.split(".")[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
                found.add(n.module.split(".")[0])
            elif (isinstance(n, ast.Call) and ast.unparse(n.func).endswith("importorskip") and n.args
                  and isinstance(n.args[0], ast.Constant)):
                found.add(str(n.args[0].value).split(".")[0])
    return found


def _extras(modules: set[str]) -> str:
    extras = sorted({EXTRAS[m] for m in modules if m in EXTRAS})
    other = sorted(m for m in modules if m in TEST_ONLY)
    return "; ".join(filter(None, [", ".join(extras), f"test only: {', '.join(other)}" if other else ""]))


def markers(root: Path = ROOT) -> list[dict[str, str]]:
    """Every ``reference`` marker in the tests, one row per estimator it names."""
    rows = []
    for folder in TEST_FOLDERS:
        for path in sorted((root / folder).rglob("test_*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            module_level = _modules([n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.ClassDef))])
            tests = [(n.name, n) for n in tree.body if isinstance(n, ast.FunctionDef)]
            tests += [(f"{c.name}::{m.name}", m) for c in tree.body if isinstance(c, ast.ClassDef)
                      for m in c.body if isinstance(m, ast.FunctionDef)]
            for name, fn in tests:
                for deco in fn.decorator_list:
                    if not _is_reference(deco):
                        continue
                    kw = {k.arg: ast.literal_eval(k.value) for k in deco.keywords}
                    node_id = f"{path.relative_to(root).as_posix()}::{name}"
                    if set(kw) != {"ref", "what", "tol"} or not deco.args:
                        raise ValueError(f"{node_id}: reference(*estimators, ref=, what=, tol=) expected")
                    extras = _extras(module_level | _modules(fn.body))
                    for est in (ast.literal_eval(a) for a in deco.args):
                        rows.append({"estimator": est, "reference": kw["ref"], "what": kw["what"],
                                     "tolerance": kw["tol"], "test": node_id, "extras": extras})
    return rows


def register(root: Path = ROOT) -> list[dict[str, str]]:
    """The register's rows: the markers', and one row for each ``NO_REFERENCE`` entry, sorted by estimator."""
    rows = markers(root)
    rows += [{"estimator": name, "reference": "none", "what": reason, "tolerance": "", "test": "", "extras": ""}
             for name, reason in NO_REFERENCE.items()]
    return sorted(rows, key=lambda r: (r["estimator"].lower(), r["estimator"], r["test"]))


def as_csv(rows: list[dict[str, str]]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def as_markdown(rows: list[dict[str, str]]) -> str:
    covered = {r["estimator"] for r in rows if r["test"]}
    out = ["# Validation register", "",
           "<!-- Written by scripts/make_validation_register.py from the tests' reference markers: edit the tests, then "
           "rerun the script. -->", "",
           "Each row is one test that checks an estimator or function against something outside pymetrix: a library, "
           "another program's recorded output, a published table, a closed form, a hand calculation or recovery from "
           "simulation. [The validation page](../validation.md) describes the kinds of reference and the tolerances. "
           "\"Default\" tolerance is NumPy's `allclose` (relative 1e-5, absolute 1e-8). The extras are what the test needs "
           "beyond the core install (`pip install \"pymetrix[...]\"`); \"test only\" libraries are references, not "
           "dependencies.", "",
           f"{len(rows) - len(NO_REFERENCE)} checks of {len(covered)} estimators and functions; "
           f"{len(NO_REFERENCE)} public estimators have no outside reference yet (rows with reference \"none\").", "",
           "| Estimator or function | Reference | What is compared | Tolerance | Test | Extras |",
           "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        test = f"`{r['test']}`" if r["test"] else ""
        out.append(f"| `{r['estimator']}` | {_cell(r['reference'])} | {_cell(r['what'])} | {_cell(r['tolerance'])} | "
                   f"{test} | {_cell(r['extras'])} |")
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> None:
    target = Path(argv[1]) if len(argv) > 1 else ROOT / "docs" / "reference"
    target.mkdir(parents=True, exist_ok=True)
    rows = register()
    (target / "validation-register.csv").write_text(as_csv(rows), encoding="utf-8")
    (target / "validation-register.md").write_text(as_markdown(rows), encoding="utf-8")
    print(f"{len(rows)} rows -> {target / 'validation-register.csv'}, {target / 'validation-register.md'}")


if __name__ == "__main__":
    main(sys.argv)
