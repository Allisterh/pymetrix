"""The fence around the DSGE layer, now the ``pymetrix-macro`` plugin (docs/design/plugin-split.md, "`pymetrix-macro`:
a staged plan").

Stage 0 fenced the modules that were to move; stage 2 moved them to ``packages/pymetrix-macro`` (``pymetrix_macro``).
What is left at their old paths (``MOVED``, the table ``pymetrix._macro.MODULES``) are forwarding modules, so code
written for the core keeps working. The fence now keeps the core from depending on the plugin again: no core module
imports ``pymetrix_macro`` or a moved module's old path, eagerly or lazily (inside a function), or names one in a
string of its own, except those in ``ALLOWED``. The engine reaches the DSGE layer only through the ``model_layer``
registry (``pymetrix.models._layer``), which the plugin fills. A new importer fails
``test_no_new_core_module_imports_the_macro_stack``; an allowed module that no longer imports it fails
``test_the_allowed_list_only_shrinks``. Imports under ``TYPE_CHECKING`` are left out, as ``scripts/dependency_map.py``
(whose parse this uses) leaves them out.

Edit ``ALLOWED`` by removing a line.
"""

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "packages" / "pymetrix-macro" / "src" / "pymetrix_macro"

# --- what moved: group B less the engine (the note's table "Stays in the core" / "Moves to pymetrix-macro") ----------

MOVING_MODELS = ("linear", "perturbation", "third_order", "occbin", "occbin_filter", "regimes", "estimation", "kalman_score",
                 "particle", "bayes", "bayes_nuts", "dsge_var", "measurement", "moments", "calibrate", "growth", "links",
                 "policy", "control", "sensitivity", "dynare", "dynare_macros", "iris", "source", "writers", "templates",
                 "_views",  # register_model_views(): the DSGE results' views (stage 1 item 5)
                 "_real_time")  # how real_time runs templates and fitted models (the plugin registers it)
MOVING_OTHER = ("sweeps",  # sweep and SweepResult (ScenarioSet, scenarios and compare_solutions are in scenario_sets)
                # the DSGE dialog modules (commands.model_tools split: what stays serves the engine)
                "commands.occbin", "commands.perturbation", "commands.policy", "commands.sweeps", "commands.model_irf",
                "commands.model_source", "commands.sensitivity", "commands.contributions",
                "commands.model_dsge")  # stage 1 item 3: the DSGE dialogs, out of commands.builtin and commands.model_tools
MOVED = frozenset({f"pymetrix.models.{m}" for m in MOVING_MODELS} | {f"pymetrix.{m}" for m in MOVING_OTHER})
MOVING = MOVED  # the name stage 0 gave it

# the models modules that stay: the equation-system engine, and what the core shares with the plugin
ENGINE_MODELS = ("model", "system", "solvers", "solution", "scenario", "ordering", "fast", "stochastic", "perfect_foresight",
                 "plans", "model_plan", "decompose", "safe_eval", "covariance", "eviews", "_kalman_compiled", "_kalman_kernels",
                 "source_files",  # the model files a project keeps (also read by tcodes, disaggregation, saved, ...)
                 "source_check",  # Diagnostic, Symbol, SourceCheck, line_and_column (stage 1 item 6)
                 "template_base",  # the Template class (stage 1 item 6)
                 "innovations",  # labelled joint innovations (GitHub #24)
                 "_layer")  # stage 1 item 4: the registry the engine's DSGE methods go through

# --- the core modules allowed to import the plugin or a moved module's old path: remove a line when its imports go ---

ALLOWED = {
    "pymetrix._macro": "the table of what moved: the old module paths and the plugin's modules they forward to",
}


def _dependency_map():
    spec = importlib.util.spec_from_file_location("dependency_map", ROOT / "scripts" / "dependency_map.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_NAMED = re.compile(r"pymetrix(?:_macro)?(?:\.[A-Za-z_][A-Za-z0-9_]*)+|pymetrix_macro")


def _named(path: Path, known: dict[str, Path]) -> set[str]:
    """The moved modules a file names in a string of its own ("pymetrix.models.source", "pymetrix_macro.linear:..."),
    as their old paths, except the old type names that ``codec.TYPE_ALIASES`` maps to where a class is now (kept so old
    saves read)."""
    from pymetrix.codec import TYPE_ALIASES

    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value not in TYPE_ALIASES:
            m = _NAMED.fullmatch(node.value.split(":", 1)[0])
            if m:
                out.add(_old(m.group(0), known))
    return out - {None}


def _old(module: str, known: dict[str, Path]) -> str | None:
    """A module name as the fence counts it: a plugin module as its old path (or ``pymetrix_macro``), a core module
    as the module it is in."""
    if module.split(".")[0] == "pymetrix_macro":
        rest = module.removeprefix("pymetrix_macro").lstrip(".")
        for old in MOVED:
            if old.removeprefix("pymetrix.models.").removeprefix("pymetrix.") == rest:
                return old
        return "pymetrix_macro"
    while module not in known and "." in module:
        module = module.rsplit(".", 1)[0]
    return module if module in known else None


def _plugin_imports(path: Path, known: dict[str, Path]) -> set[str]:
    """The plugin's modules a file imports (``import pymetrix_macro``, ``from pymetrix_macro.linear import ...``),
    outside ``TYPE_CHECKING`` blocks, as their old paths."""
    out: set[str] = set()

    def visit(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.If) and "TYPE_CHECKING" in ast.unparse(child.test):
                continue
            if isinstance(child, ast.Import):
                out.update(_old(a.name, known) for a in child.names if a.name.split(".")[0] == "pymetrix_macro")
            elif isinstance(child, ast.ImportFrom) and child.level == 0 and (child.module or "").split(".")[0] == "pymetrix_macro":
                out.add(_old(child.module, known))
            visit(child)

    visit(ast.parse(path.read_text(encoding="utf-8")))
    return out - {None}


def importers() -> dict[str, set[str]]:
    """Each core module that imports or names the plugin, or a moved module's old path -> those modules."""
    dm = _dependency_map()
    known = dm.modules()
    targets = MOVED | {"pymetrix_macro"}
    out: dict[str, set[str]] = {}
    for name, path in sorted(known.items()):
        if name in MOVED:
            continue
        used = (set(dm.imports(name, path, known)["int"]) | _named(path, known) | _plugin_imports(path, known)) & targets
        if used:
            out[name] = used
    return out


def test_every_models_module_is_classified():
    known = _dependency_map().modules()
    engine = {f"pymetrix.models.{m}" for m in ENGINE_MODELS}
    loose = sorted(m for m in known if m.startswith("pymetrix.models.") and m not in MOVED and m not in engine)
    assert not loose, (f"{', '.join(loose)}: a new module of the engine goes in ENGINE_MODELS in tests/test_macro_fence.py; "
                       "the DSGE layer's modules are in the pymetrix-macro plugin (packages/pymetrix-macro)")


def test_the_old_paths_only_forward():
    """Each moved module's old path is a forwarding module (``pymetrix._macro.forward``) and nothing else, and the
    module it forwards to is in the plugin."""
    from pymetrix._macro import MODULES

    assert set(MODULES) == MOVED
    for old, new in MODULES.items():
        path = ROOT / "src" / (old.replace(".", "/") + ".py")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        body = [n for n in tree.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
        assert [ast.unparse(n) for n in body] == [f"from {'.' * old.count('.')}_macro import forward",
                                                  "__getattr__ = forward(__name__)"], old
        assert (PLUGIN.parent / (new.replace(".", "/") + ".py")).is_file(), new


def test_no_new_core_module_imports_the_macro_stack():
    found = importers()
    new = {k: sorted(v) for k, v in found.items() if k not in ALLOWED}
    assert not new, ("these core modules import the pymetrix-macro plugin, or a moved module's old path "
                     f"(docs/design/plugin-split.md): {new}. Use the engine's model_layer registry "
                     "(pymetrix.models._layer.layer), or the table in pymetrix._macro")


def test_the_allowed_list_only_shrinks():
    found = importers()
    gone = sorted(set(ALLOWED) - set(found))
    assert not gone, f"{', '.join(gone)} no longer import the macro stack: remove them from ALLOWED in tests/test_macro_fence.py"
