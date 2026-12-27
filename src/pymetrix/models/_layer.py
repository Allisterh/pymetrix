"""The hook between the equation-system engine and the DSGE layer.

The engine (``Model``, its solvers, stochastic simulation, perfect foresight, plans and decompositions) reaches the
DSGE side for a few methods: ``Model.steady_state``, ``linearize``, ``calibrate``, ``estimate``, ``dsge_var``,
``identification`` and ``in_logs``, models linked across entities (``Model(links=...)``), and the ``regimes=`` and
posterior paths of ``stochastic``, ``perfect_foresight``, ``plans`` and ``decompose``. It finds those modules here,
through the ``model_layer`` registry, instead of importing them: the ``pymetrix-macro`` plugin, which holds the DSGE
layer, registers its package there (docs/design/plugin-split.md, stage 1, item 4, and stage 2). With nothing registered
(the plugin missing or disabled), asking for the layer raises ``PluginUnavailable``.

A registration is a ``ModelLayer``: the package holding the layer's modules (``linear``, ``regimes``, ``estimation``...),
imported only when first asked for.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from ..errors import PluginUnavailable
from ..plugins import registry

__all__ = ["GROUP", "MODULES", "ModelLayer", "layer", "provider"]

GROUP = "model_layer"
# the layer's modules the engine asks for, by name (each a module of the registered package)
MODULES = ("bayes", "calibrate", "dsge_var", "dynare", "estimation", "iris", "linear", "links", "occbin_filter", "perturbation",
           "regimes", "source", "third_order")


# public as pymetrix.extension.ModelLayer (provisional: may change in a minor version)
@dataclass(frozen=True)
class ModelLayer:
    """Where the DSGE layer's modules are: ``package`` holds ``linear``, ``regimes``, ``estimation``... by those names."""

    package: str
    label = "DSGE models"

    def module(self, name: str) -> ModuleType:
        return importlib.import_module(f"{self.package}.{name}")


def layer(module: str, *names: str) -> Any:
    """The DSGE layer's ``module`` (one of ``MODULES``) from the registered layer; with ``names``, those of its
    attributes instead (one name: the attribute; several: a tuple), as ``from .module import a, b`` would give."""
    entries = registry(GROUP).entries()
    usable = [e for e in entries if e.available]
    if not usable:
        from .._macro import INSTALL

        why = next((e.problem for e in entries if e.problem), None) or f"which is not installed: {INSTALL}"
        raise PluginUnavailable(f"pymetrix-macro: rational-expectations (DSGE) models, their estimation, known-date regimes and "
                                f"linked entities need the pymetrix-macro plugin, {why}")
    found = usable[-1].obj.module(module)  # the latest registration
    if not names:
        return found
    values = tuple(getattr(found, n) for n in names)
    return values[0] if len(values) == 1 else values


def provider() -> dict[str, str] | None:
    """The plugin that registered the DSGE layer ``layer`` uses (the latest usable registration): ``{"name":
    "pymetrix-macro", "version": "0.1.0"}``; None when none is usable. A solution the layer computed records it in
    ``Provenance.backend``, beside pymetrix's own ``package_version``."""
    usable = [e for e in registry(GROUP).entries() if e.available]
    if not usable:
        return None
    plugin = usable[-1].plugin
    return {"name": str(plugin.name), "version": str(plugin.version or "")}
