"""Every public name has a maturity tier, its own or its category's (docs/design/beta-plan.md, decision 5; GOVERNANCE.md,
Decided 8; pymetrix._maturity.category): a result takes its estimator's tier; data, output, metadata, error, session and
plugin types are stable as interfaces; every other name at pymetrix's top level, every settings class pymetrix
registers and every dialog of pymetrix's declares its own (``maturity: ClassVar[str]`` on a class, ``@maturity`` on a
function).

When this fails, give the name the tier of its row in docs/features.md (tests/test_features_maturity.py holds the two
together), or the tier its validation earns if it has no row."""

from __future__ import annotations

import inspect
import pytest

from pymetrix._maturity import TIERS, category, tier_of

SETTINGS_GROUPS = ("methods", "tests", "filters", "variances", "seasonal", "systems", "models", "solvers")


def test_every_top_level_name_has_a_tier():
    import pymetrix

    untiered = [n for n in pymetrix.__all__ if n not in pymetrix._MACRO and n != "__version__"
                and not category(getattr(pymetrix, n))]
    assert not untiered, f"give these a tier: {untiered}"


def test_every_settings_class_pymetrix_registers_has_its_own_tier():
    from pymetrix.plugins import load_all, registry

    load_all()
    untiered = []
    for group in SETTINGS_GROUPS:
        for entry in registry(group).entries():
            cls = entry.obj if isinstance(entry.obj, type) else type(entry.obj)
            if cls.__module__.split(".")[0] == "pymetrix" and not tier_of(cls):
                untiered.append(f"{group}/{entry.name}")
    assert not untiered, f"give these a tier: {untiered}"


def test_every_dialog_of_pymetrixs_has_its_own_tier():
    """A dialog takes the tier of what it runs: the least mature call it records, or, for a dataset's or a result's
    method or a dialog that records none, the row of docs/features.md that covers it (beta without one)."""
    from pymetrix.commands import COMMANDS
    from pymetrix.help import _load_all

    _load_all()
    untiered = sorted(cid for cid, info in COMMANDS.items() if info.plugin == "pymetrix" and not tier_of(info.cls))
    assert not untiered, f"give these a tier: {untiered}"


def test_the_categories():
    import pymetrix
    from pymetrix.errors import DataError
    from pymetrix.metadata import Role

    assert category(pymetrix.OLS) == "tiered" and category(pymetrix.at_risk) == "tiered"
    assert category(pymetrix.FittedVAR) == "result" and category(pymetrix.IRF) == "result"
    assert category(pymetrix.Dataset) == "interface" and category(DataError) == "interface" and category(Role) == "interface"
    assert category(pymetrix.toolkit) == "module"
    assert category(inspect.signature) == ""
    assert all(tier_of(getattr(pymetrix, n)) in ("", *TIERS) for n in pymetrix.__all__ if n not in pymetrix._MACRO)


def _first_party_plugins() -> list[str]:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "packages"
    return sorted(p.parent.name for p in root.glob("*/src/*/__init__.py"))


def test_every_first_party_plugin_states_its_tier_and_its_names_have_one():
    """A plugin states its package's tier once (``__maturity__``), which its public names without one of their own
    take: pymetrix-macro is beta, with its experimental functions marked; the plugins outside the beta's promise are
    experimental (docs/design/beta-plan.md, decision 8)."""
    import importlib

    from pymetrix._maturity import plugin_tier

    problems = []
    for package in _first_party_plugins():
        try:
            module = importlib.import_module(package)
        except ImportError:  # a plugin whose own dependencies are not installed here
            continue
        if getattr(module, "__maturity__", None) not in TIERS:
            problems.append(f"{package}: no __maturity__")
            continue
        for name in getattr(module, "__all__", ()):
            obj = getattr(module, name, None)
            own = (getattr(obj, "__module__", "") or "").split(".")[0] == package  # not a name of pymetrix's it re-exports
            if own and (callable(obj) or isinstance(obj, type)) and not category(obj):
                problems.append(f"{package}.{name}")
    assert not problems, f"give these a tier: {problems}"
    pymetrix_finance = pytest.importorskip("pymetrix_finance")
    pymetrix_macro = pytest.importorskip("pymetrix_macro")

    assert plugin_tier(pymetrix_finance.value_at_risk) == "beta" and category(pymetrix_macro.read_mod) == "plugin"
    assert tier_of(pymetrix_macro.occbin) == "experimental" and tier_of(pymetrix_macro.Regime) == "experimental"


def test_every_dialog_and_settings_class_of_a_first_party_plugin_has_its_own_tier():
    from pymetrix.commands import COMMANDS
    from pymetrix.help import _load_all
    from pymetrix.plugins import load_all, registry

    load_all()
    _load_all()
    plugins = {p.replace("_", "-") for p in _first_party_plugins()}
    untiered = sorted(cid for cid, info in COMMANDS.items() if info.plugin in plugins and not tier_of(info.cls))
    for group in SETTINGS_GROUPS:
        for entry in registry(group).entries():
            cls = entry.obj if isinstance(entry.obj, type) else type(entry.obj)
            if cls.__module__.split(".")[0].replace("_", "-") in plugins and not tier_of(cls):
                untiered.append(f"{group}/{entry.name}")
    assert not untiered, f"give these a tier: {untiered}"
