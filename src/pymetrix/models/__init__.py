"""The equation-system engine: ``Model`` and its solvers, solutions, scenarios, stochastic simulation and checks.

The DSGE layer built on it (rational-expectations solution, OccBin, regimes, model estimation, DSGE-VAR, optimal
policy, Dynare and IRIS files, templates) is the ``pymetrix-macro`` plugin's (to install it: ``pymetrix._macro.INSTALL``); its
names are still found here when it is installed (``from pymetrix.models import LinearSolution``), and without it
each says how to install it (``pymetrix._macro``).
"""

from .model import Block, Model, ModelEquation
from .model_plan import ModelPlan
from .scenario import Scenario
from .solution import Solution
from .solvers import Fallback, FirstOrder, GaussSeidel, ModelError, Newton, PerfectForesight
from .system import ModelCheck, ModelSystem, Parameter, ParameterSet, SystemEquation
from . import template_base as _template_base  # noqa: F401 - registers Template's recorded calls (solve, estimate...)
from .._macro import MODEL_NAMES as _MACRO, installed as _macro_installed, keep_names as _keep_names

__all__ = [
    "Block", "Fallback", "GaussSeidel", "Model", "ModelEquation", "ModelError", "Newton", "PerfectForesight", "FirstOrder",
    "Scenario", "Solution", "ModelCheck", "ModelPlan", "ModelSystem", "Parameter", "ParameterSet", "SystemEquation",
]
if _macro_installed():
    __all__ += list(_MACRO)
del _macro_installed
_keep_names(__name__)  # pymetrix.models.occbin_filter stays the function once its old module path is imported
del _keep_names


def __getattr__(name: str):
    if name in _MACRO:
        from .. import _macro

        value = _macro.name_in(_MACRO, "pymetrix.models", name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pymetrix.models' has no attribute {name!r}")
