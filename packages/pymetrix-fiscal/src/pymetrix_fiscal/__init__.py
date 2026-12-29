"""First-party plugin: fiscal analysis (``pymetrix-fiscal``; in a clone, ``pip install -e packages/pymetrix-fiscal``).

Phase 1 is the deterministic debt sustainability analysis of docs/design/debt-sustainability.md: a ``DebtProfile``
(the debt and its composition by year, with the data's provenance), ``Assumptions`` (the projected drivers, each with
its source), a ``DSA`` (the two, a horizon and the conventions) and its verbs, each returning a result with
provenance, a summary and views:

    from pymetrix_fiscal import DSA, Assumptions, DebtProfile, StressTests
    profile = DebtProfile.read("country.csv")             # the documented layout (pymetrix_fiscal.layout)
    dsa = DSA(profile, Assumptions.read("country.csv"))
    path = dsa.project()                                  # DebtPath: debt, both decompositions, GFN, stabilising balance
    history = dsa.decompose()                             # the identity on history, with its residual
    tests = dsa.stress(StressTests.ddt2021())             # StressTestResult: the Debt Dynamics Tool's scenarios
    sim = dsa.simulate(paths, mapping={"growth": "g"})   # DebtSimulation: the identity over joint draws (experimental)

The second workflow is the cyclically adjusted (structural) budget balance: ``cyclically_adjusted_balance`` returns a
``CyclicalAdjustment`` (the balance, its cyclical and cyclically adjusted parts, the structural and structural primary
balances and the fiscal stance), by the IMF's aggregate elasticities (Fedelino, Ivanova and Horton 2009), elasticities
by item, or the European Commission's semi-elasticity (Mourre, Astarita and Princen 2014):

    from pymetrix_fiscal import cyclically_adjusted_balance
    cab = cyclically_adjusted_balance(data, revenue="revenue", expenditure="expenditure", real_gdp="real_gdp")

The identity and the decompositions follow the published guidance (the IMF's Debt Dynamics Tool manual, the SRDSF
and 2013 MAC DSA guidance notes), reimplemented here: results are PyMetrix's implementation, not an IMF or World Bank
product; the same holds for the cyclical adjustment and the IMF, OECD and European Commission. In the app: the
Fiscal menu.
"""

from __future__ import annotations

from pymetrix.extension import PluginInfo, plugin_context

from ._version import __version__

# the tier of this plugin's public names that state none of their own: an experimental plugin (docs/design/beta-plan.md, decision 8)
__maturity__ = "experimental"

PLUGIN = PluginInfo(
    name="pymetrix-fiscal",
    version=__version__,
    license="BSD-3-Clause",
    maintainer="Geoffrey Heenan",
    description="Fiscal analysis: deterministic debt sustainability analysis (the debt-dynamics identity, its "
                "decompositions, gross financing needs, the debt-stabilising primary balance and stress tests) and "
                "cyclically adjusted and structural budget balances",
    install="pip install -e packages/pymetrix-fiscal",
)

with plugin_context(PLUGIN):  # the recorded calls (@api) register under the plugin
    from . import layout  # noqa: E402
    from .assumptions import Assumptions  # noqa: E402
    from .cab import EC2014_SEMI_ELASTICITIES, CyclicalAdjustment, cyclically_adjusted_balance  # noqa: E402
    from .dsa import DSA  # noqa: E402
    from .profile import DebtProfile  # noqa: E402
    from .results import DebtPath, StressTestResult  # noqa: E402
    from .simulation import Breaches, DebtSimulation, FinancingLimit  # noqa: E402
    from .structure import DebtBucket, DebtStructure  # noqa: E402
    from .stress import ConstantPrimaryBalance, Custom, HistoricalScenario, Shock, StressTest, StressTests  # noqa: E402

_registered = False


def register() -> None:
    """The entry point: the help topic, recorded calls, dialogs, views, menu, workspace, report template and example
    datasets. Importing the package registers them too; a second call does nothing."""
    global _registered
    if _registered:
        return
    _registered = True
    with plugin_context(PLUGIN):
        from . import app  # noqa: F401
        from . import datasets  # noqa: F401


register()

__all__ = ["DSA", "EC2014_SEMI_ELASTICITIES", "PLUGIN", "Assumptions", "Breaches", "ConstantPrimaryBalance", "Custom",
           "CyclicalAdjustment", "DebtBucket", "DebtPath", "DebtProfile", "DebtSimulation", "DebtStructure", "FinancingLimit", "HistoricalScenario", "Shock", "StressTest",
           "StressTestResult", "StressTests", "__version__", "cyclically_adjusted_balance", "layout", "register"]
