"""Maturity tiers (docs/features.md; docs/design/beta-plan.md, decisions 4 and 5; GOVERNANCE.md, Decided 8).

A tier is one of ``TIERS``. A class declares its own (``maturity: ClassVar[str] = "beta"``); a function or recorded call
is given one by ``@maturity("beta")``, which sets the same attribute and adds the tier to its docstring, so ``help()``
shows it as a class's help page does. ``tier_of`` reads either.

What each tier promises during the beta (the stability page says the same):

- stable: no removal or rename within 0.1; additions only;
- beta: a rename or removal only through a deprecation;
- experimental: may change or go, with a CHANGELOG entry.

In every tier a result may change as a bug fix, marked "results change" in the CHANGELOG.

Not every public name needs a tier of its own (``category``): a result takes the tier of the estimator or function that
made it, and the types of data, output, metadata, errors, sessions and plugins are stable as interfaces (their
promise is about names and behaviour, not about validated numbers). Every other public name carries a tier;
tests/test_untiered_names.py fails on one that does not. A plugin states its package's tier once, as ``__maturity__``
in its top-level module (``__maturity__ = "beta"``), and its public names without one of their own take it
(``plugin_tier``); its dialogs and settings classes still declare their own, as pymetrix's do.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

TIERS = ("experimental", "beta", "stable")  # least mature first

MATURITY = {
    "stable": "checked against an independent implementation and on the main, well-used path",
    "beta": "validated in tests, little use so far",
    "experimental": "working but thinly checked, likely to change",
}
"""What each tier means; docs/features.md defines them."""

F = TypeVar("F", bound=Callable[..., Any])

# where a type is stable as an interface: data, output, figures, metadata, errors, sessions and commands, saved
# results, plugins and themes
INTERFACE_MODULES = ("pymetrix.data", "pymetrix.output", "pymetrix.figures", "pymetrix.metadata", "pymetrix.errors",
                     "pymetrix.commands", "pymetrix.saved", "pymetrix.plugins", "pymetrix.themes")

__all__ = ["INTERFACE_MODULES", "MATURITY", "TIERS", "category", "maturity", "plugin_tier", "tier_of"]


# public as pymetrix.extension.maturity (supported: keep its parameters)
def maturity(tier: str) -> Callable[[F], F]:
    """``@maturity("beta")``: a function's (or recorded call's) maturity tier, as a class declares its own with
    ``maturity: ClassVar[str]``. Sets ``fn.maturity`` and adds a line with the tier to the docstring; returns the
    function itself. Put it above or below ``@api``: either way the attribute reaches the function users call."""
    if tier not in TIERS:
        from .errors import SpecificationError

        raise SpecificationError(f"a maturity tier is one of {', '.join(TIERS)}, not {tier!r}")

    def mark(fn: F) -> F:
        fn.maturity = tier  # type: ignore[attr-defined]
        line = f"Maturity: {tier} ({MATURITY[tier]})."
        doc = fn.__doc__ or ""
        if line not in doc:
            # indented as the docstring's own lines after the first, so inspect.cleandoc keeps its layout
            rest = [ln for ln in doc.splitlines()[1:] if ln.strip()]
            indent = min((len(ln) - len(ln.lstrip()) for ln in rest), default=0)
            fn.__doc__ = f"{doc.rstrip()}\n\n{' ' * indent}{line}" if doc.strip() else line
        return fn

    return mark


def tier_of(obj: Any) -> str:
    """The tier ``obj`` declares itself (a class's ``maturity``, or a function's from ``@maturity``), or "" for none."""
    found = getattr(obj, "maturity", "") if isinstance(obj, type) or callable(obj) else ""
    return found if isinstance(found, str) and found in TIERS else ""


def plugin_tier(obj: Any) -> str:
    """The tier a plugin states for its package (``__maturity__`` in its top-level module), for a name it defines; ""
    for pymetrix's own names and for a plugin that states none."""
    import sys

    root = (getattr(obj, "__module__", "") or "").split(".")[0]
    package = sys.modules.get(root) if root and root != "pymetrix" else None
    found = getattr(package, "__maturity__", "")
    return found if isinstance(found, str) and found in TIERS else ""


def category(obj: Any) -> str:
    """How ``obj`` gets its tier: "tiered" (its own), "result" (a result type: its estimator's or function's tier),
    "interface" (a type or function of data, output, metadata, errors, sessions or plugins, an exception or an
    enumeration: stable as an interface), "module" (a module, whose names have their own), "plugin" (a plugin's name
    without a tier of its own: its plugin's, ``plugin_tier``), or "" (none: a public name that needs a tier)."""
    import enum
    import inspect

    if inspect.ismodule(obj):
        return "module"
    if tier_of(obj):
        return "tiered"
    if isinstance(obj, type):
        if issubclass(obj, (BaseException, enum.Enum)):
            return "interface"
        if obj.__name__.startswith("Fitted") or obj in _result_types():
            return "result"
    module = getattr(obj, "__module__", "") or ""
    if any(module == m or module.startswith(m + ".") for m in INTERFACE_MODULES):
        return "interface"
    if plugin_tier(obj):
        return "plugin"
    return ""


def _result_types() -> set[type]:
    """The types with registered views: results, as the app shows them."""
    from .plugins import registry

    return {e.obj for e in registry("views").entries() if isinstance(e.obj, type)}


_CALL_TIERS: dict[str, tuple[str, str]] = {}


def call_tier(spec: Any) -> tuple[str, str]:
    """A recorded call's tier and what has it (``("experimental", "pymetrix.TVPVAR.fit")``): a function's own; a method's
    own, else its class's (a result's methods have none: their result keeps its estimator's). ``("", "")`` untiered."""
    known = _CALL_TIERS.get(spec.id)
    if known is not None:
        return known
    import importlib

    fn = spec.function
    package = fn.__module__.split(".")[0]
    found = ("", "")
    try:
        owner = spec.owner
        if owner is None:
            public = getattr(importlib.import_module(fn.__module__), fn.__name__, fn)
            if tier_of(public):
                found = (tier_of(public), f"{package}.{fn.__qualname__}")
        else:
            method = getattr(owner, fn.__name__, None)
            tier = tier_of(method) or tier_of(owner)
            if tier:
                found = (tier, f"{package}.{fn.__qualname__}")
    except (AttributeError, ImportError):  # defined where it cannot be looked up again (a test's local function)
        pass
    _CALL_TIERS[spec.id] = found
    return found


def stamp(spec: Any, result: Any) -> None:
    """Write the tier of the recorded call ``spec`` into ``result``'s provenance (``Provenance.maturity``), unless it
    already records one as mature or less (a result made with experimental code says so, whatever stable code handed
    it on). Results without a ``Provenance`` of their own, or that cannot take a new one, are left as they are."""
    prov = getattr(result, "provenance", None)
    if prov is None:  # most results of plain functions: no import or lookup, as this runs on every recorded call
        return
    from .metadata import Provenance

    if not isinstance(prov, Provenance):
        return
    tier, of = call_tier(spec)
    if not tier:
        return
    have = prov.maturity.get("tier") if isinstance(prov.maturity, dict) else None
    if have in TIERS and TIERS.index(have) <= TIERS.index(tier):
        return
    import copy

    new = copy.copy(prov)  # not dataclasses.replace: that would run __post_init__ again
    object.__setattr__(new, "maturity", {"tier": tier, "of": of})
    try:
        object.__setattr__(result, "provenance", new)
    except (AttributeError, TypeError):  # a property, or slots without the field
        pass
