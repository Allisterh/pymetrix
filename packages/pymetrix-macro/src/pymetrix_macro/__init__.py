"""First-party plugin: the DSGE layer of pymetrix's modelling (``pymetrix-macro``).

Rational-expectations models built on pymetrix's equation-system engine: their first-, second- and third-order
solution, OccBin and its filter, known-date regimes, estimation (Kalman-filter likelihood and scores, particle filter,
Metropolis-Hastings, sequential Monte Carlo, NUTS), DSGE-VAR, identification, calibration, moments, optimal policy and
control, stability mapping, parameter sweeps, the model-file text format with Dynare's and IRIS's files, writers to
Dynare, LaTeX and algebra, and the templates (``new_keynesian``, ``rbc``, ``gap_model``, ``qpm``, ``mvf``).

    from pymetrix_macro import templates           # or, as before the move: from pymetrix import templates
    nk = templates.new_keynesian()
    nk.solve().irf(20).plot()
    fit = nk.estimate(data, estimate=["rho", "sd_ei"])

These were in pymetrix itself until 0.1.0a25; they keep working as written then: ``from pymetrix import read_mod``,
``from pymetrix.models.dynare import read_mod`` and ``from pymetrix.commands import LoadTemplate`` find them here, and
projects keep their steps' IDs (``pymetrix:read_mod``, ``pymetrix:load_template``). The engine (``Model``, its solvers,
scenarios and stochastic simulation) stays in pymetrix; it reaches this layer through the ``model_layer`` registry
(``Model.linearize``, ``estimate``, ``dsge_var``, ``regimes=``...), which ``register`` fills. In the app: the Model
menu's DSGE dialogs.
"""

from __future__ import annotations

from pymetrix.extension import PluginInfo, plugin_context

from ._version import __version__

# the tier of this plugin's public names that state none of their own: its own functions and classes say where they are experimental (docs/features.md)
__maturity__ = "beta"

PLUGIN = PluginInfo(
    name="pymetrix-macro",
    version=__version__,
    api="1.16",  # the oldest it works with: what the DSGE layer takes from the core (extension API 1.16)
    license="BSD-3-Clause",
    maintainer="Geoffrey Heenan",
    description="DSGE models on pymetrix's equation-system engine: rational-expectations solution, OccBin, regimes, "
                "estimation (Kalman, particle, MH, SMC, NUTS), DSGE-VAR, optimal policy, sweeps, Dynare and IRIS files",
    # as pymetrix._macro.INSTALL says (tests/test_macro_install_hint.py): the [macro] extra
    install='pip install "pymetrix[macro]"',
)

_registered = False


def register() -> None:
    """The entry point (``pymetrix.plugins``, ``model_layer``, ``commands``, ``views``, ``real_time``): fills the
    engine's ``model_layer`` registry with this package, registers the dialogs, the results' views, the help topic and
    the real-time study's methods. Importing the package does it too; a second call does nothing."""
    global _registered
    if _registered:
        return
    _registered = True
    with plugin_context(PLUGIN):
        from . import _register

        _register.register_all()


register()

from . import templates  # noqa: E402
from .bayes import Identification, Posterior  # noqa: E402
from .calibrate import Calibration  # noqa: E402
from .control import OptimalControl, optimal_control  # noqa: E402
from .dsge_var import FittedDSGEVAR  # noqa: E402
from .dynare import DynareModel, read_mod  # noqa: E402
from .estimation import FittedModel  # noqa: E402
from .inspection import ModelFileInspection, inspect_model_file  # noqa: E402
from .iris import read_iris  # noqa: E402
from .linear import LinearModel, LinearSolution, SteadyState  # noqa: E402
from .links import Link  # noqa: E402
from .measurement import MeasurementMap  # noqa: E402
from .occbin import OccBinPath, occbin  # noqa: E402
from .occbin_filter import OccBinFilter, occbin_filter  # noqa: E402
from .particle import ParticleFilter, particle_filter  # noqa: E402
from .perturbation import SecondOrderSolution, second_order  # noqa: E402
from .policy import OptimalPolicy, OSRResult, optimal_policy, osr  # noqa: E402
from .regimes import Regime, RegimeFilter, parse_regimes, regime_filter  # noqa: E402
from .sensitivity import StabilityMapping, stability_mapping  # noqa: E402
from .source import ModelSource, SolutionCheck, check_solution  # noqa: E402
from .sweeps import SweepResult, sweep  # noqa: E402
from .third_order import ThirdOrderSolution, third_order  # noqa: E402
from .writers import AlgebraicEquation, Translation, algebraic_equations, export_model, write_latex  # noqa: E402

__all__ = ["AlgebraicEquation", "Calibration", "DynareModel", "FittedDSGEVAR", "FittedModel", "Identification", "LinearModel",
           "LinearSolution", "Link", "MeasurementMap", "ModelFileInspection", "ModelSource", "OSRResult", "OccBinFilter", "OccBinPath", "OptimalControl",
           "OptimalPolicy", "PLUGIN", "ParticleFilter", "Posterior", "Regime", "RegimeFilter", "SecondOrderSolution",
           "SolutionCheck", "StabilityMapping", "SteadyState", "SweepResult", "ThirdOrderSolution", "Translation", "__version__",
           "algebraic_equations", "check_solution", "export_model", "inspect_model_file", "occbin", "occbin_filter", "optimal_control", "optimal_policy",
           "osr", "parse_regimes", "particle_filter", "read_iris", "read_mod", "regime_filter", "register", "second_order",
           "stability_mapping", "sweep", "templates", "third_order", "write_latex"]
