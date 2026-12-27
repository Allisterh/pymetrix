"""The public modules (pymetrix._public, docs/design/beta-plan.md decision 2): each is importable and declares its public
names in ``__all__``, every name there exists and none is private. And the docs and examples import pymetrix only from
public modules, except those listed in ``NOT_YET``, which can only shrink (beta-plan.md, phase 2: the docs and
examples moved to public modules)."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (where, module) -> why it is allowed for now; an entry that no longer occurs fails until it is taken off
NOT_YET: dict[tuple[str, str], str] = {
    ("examples", "pymetrix.adapters"): "the wrapper example's backend and require (require is in pymetrix.extension)",
    ("examples", "pymetrix.forms"): "Widget, also pymetrix.extension.Widget",
    ("examples", "pymetrix.plugins"): "PluginInfo, plugin_context and register, also in pymetrix.extension",
    ("docs", "pymetrix.forms"): "Widget, also pymetrix.extension.Widget",
    ("docs", "pymetrix.plugins"): "register, also in pymetrix.extension",
    ("docs", "pymetrix.data.each"): "preview_each",
    ("docs", "pymetrix.disaggregation"): "ChowLin",
    ("docs", "pymetrix.estimation.criteria"): "the information criteria's definitions",
    ("docs", "pymetrix.ext.sklearn"): "ElasticNet, also exported by pymetrix",
    ("docs", "pymetrix.io"): "scan",
}


def _private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def test_the_list_holds_the_modules_for_plugins_and_for_users():
    from pymetrix._public import PUBLIC_MODULES, USER_MODULES
    from pymetrix.extension import STABLE

    assert PUBLIC_MODULES == (*STABLE, *USER_MODULES)
    assert len(set(PUBLIC_MODULES)) == len(PUBLIC_MODULES)


def test_each_public_module_declares_its_names():
    from pymetrix._public import PUBLIC_MODULES

    problems = []
    for name in PUBLIC_MODULES:
        module = importlib.import_module(name)
        names = getattr(module, "__all__", None)
        if names is None:
            problems.append(f"{name}: no __all__")
            continue
        if len(set(names)) != len(names):
            problems.append(f"{name}: a name twice in __all__")
        problems += [f"{name}.{n}: private" for n in names if _private(n)]
        problems += [f"{name}.{n}: not there" for n in names if not hasattr(module, n)]
    assert not problems, "\n".join(problems)


def test_docs_and_examples_import_only_public_modules():
    from pymetrix._public import PUBLIC_MODULES

    spec = importlib.util.spec_from_file_location("public_surface", ROOT / "scripts" / "public_surface.py")
    surface = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(surface)
    found = surface.imports()
    outside = {(where, module) for where in ("examples", "docs") for module in found[where].get(where, {})
               if module not in PUBLIC_MODULES}
    assert outside <= set(NOT_YET), f"import these from a public module instead: {sorted(outside - set(NOT_YET))}"
    assert set(NOT_YET) <= outside, f"no longer imported, take off NOT_YET: {sorted(set(NOT_YET) - outside)}"
