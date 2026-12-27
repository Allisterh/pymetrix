"""pymetrix's errors: one hierarchy, so that ``except PyMetrixError`` catches everything pymetrix raises about its own
inputs and results, while each error is still the built-in kind code expects (``except ValueError`` keeps working).

    PyMetrixError
      DataError (ValueError)            the data: missing series values, frequencies, too few observations, gaps
      NotFoundError (KeyError)          a series, object, test, template or other name that does not exist
        PluginUnavailable               something a plugin provides, while the plugin is disabled or not installed
      SpecificationError (ValueError)   a formula, option or argument that cannot be used as given
        ExpressionError                 a formula or matrix expression that cannot be parsed or evaluated
      ModelError (ValueError)           a model that cannot be solved, linearised or estimated as specified
      CommandError (ValueError)         a dialog step whose fields do not validate
      MigrationError (ValueError)       a saved step that cannot be brought up to the current version
      NotSupportedError (AttributeError)  a generic verb that this kind of result does not have
      PlannedError (NotImplementedError)  deprecated: pymetrix no longer raises it (removed in 0.2)
      ProjectChangedOnDisk              saving would replace a project file another session saved since

    FormulaWarning (UserWarning)        a formula that R, Stata or statsmodels would read differently

Each module's own errors are kinds of these: a ``VintageError`` is a ``DataError``, a ``ConditionError`` a
``SpecificationError``, and so on. The classes defined here are also importable from the modules that defined them
before 0.1.0a30 (``pymetrix.models.solvers.ModelError``, ``pymetrix.commands.session.CommandError``,
``pymetrix.commands.registry.MigrationError``, ``pymetrix.expr.ExpressionError``,
``pymetrix.matrix_expr.ExpressionError``): the same classes.

Errors from other libraries (pandas, NumPy, SciPy, statsmodels) are not wrapped: they pass through as they are.
"""

from __future__ import annotations

__all__ = ["CommandError", "DataError", "ExpressionError", "FormulaWarning", "MigrationError", "ModelError",
           "NotFoundError",
           "NotSupportedError", "PlannedError", "PluginUnavailable", "ProjectChangedOnDisk", "PyMetrixError",
           "SpecificationError"]


class PyMetrixError(Exception):
    """Base class of every error pymetrix raises itself."""


class DataError(PyMetrixError, ValueError):
    """Something about the data: a series' values, frequency, sample, or too few observations."""


class NotFoundError(PyMetrixError, KeyError):
    """A name that does not exist: a series, an object, a test, a template, an equation."""

    def __str__(self) -> str:  # the message as given, not KeyError's quoted repr
        return str(self.args[0]) if self.args else ""


class PluginUnavailable(NotFoundError):
    """Something a plugin provides, asked for while that plugin is disabled or not installed."""


class SpecificationError(PyMetrixError, ValueError):
    """A formula, option or argument that cannot be used as given."""


class ExpressionError(SpecificationError):
    """A formula, expression or matrix expression that cannot be parsed, evaluated or used: not an expression, a name
    that is not there, or a construct that is not allowed."""


class ModelError(PyMetrixError, ValueError):
    """A model could not be built or solved; ``code`` says why and ``details`` gives the facts, both stable.

    An application reads ``code`` (one of ``MODEL_ERROR_CODES``) and ``details`` (a dict: the variable, period,
    equation, counts...) instead of parsing the message, whose wording may change: ``ModelError(message,
    code="determinacy_indeterminate", details={"stable": 3, "predetermined": 2})``. An error raised without a code
    has ``code == "model_error"`` and empty details. Both survive pickling, as the message does."""

    code: str = "model_error"

    def __init__(self, *args: object, code: str | None = None, details: dict[str, object] | None = None) -> None:
        super().__init__(*args)
        if code is not None:
            self.code = code
        self.details: dict[str, object] = dict(details or {})


# the reason codes a ModelError carries (``ModelError.code``), with the keys of its ``details``; an application can
# rely on them: a code is never renamed or reused, and its keys are only ever added to (not in __all__, which lists
# the error classes: import it as pymetrix.errors.MODEL_ERROR_CODES)
MODEL_ERROR_CODES: dict[str, str] = {
    "model_error": "no reason code was given (details empty)",
    "missing_input": "a value the solve needs is missing: variable, period (the first), periods, equation, input "
                     "(as x[-1]), role (exogenous, lagged, fixed, held, terminal, initial_state); for an initial "
                     "state also variables, inputs (each as x[2024Q4]) and start (what start= asked for)",
    "infeasible_hold": "a held variable cannot be put on its path by its free instrument: variable, instrument, "
                       "period, equation, reason (structural: the instrument does not enter the equations solved; "
                       "no_solution: the solver found no value that meets it; for a first-order plan, underidentified: "
                       "no free shock it may use moves a held value, or redundant holds leave paired shocks "
                       "undetermined; inconsistent: held values contradict each other; before_surprise: a surprise "
                       "is asked to move a held value before it occurs), solver_code; a first-order plan adds periods, "
                       "conditions (each held value concerned: variable, period), holds, free, shocks (the free shocks "
                       "concerned), rank, n_conditions, n_unknowns",
    "hold_pairing": "held and free variables are not paired one for one: holds, free (the names); with free_for=, "
                    "unmapped (held variables given no free shock) and unused (free shocks no held variable uses)",
    "misdated_input": "a value dated where it cannot apply, such as a starting value in or after the first simulated "
                      "period: field, variable, period (the first), periods, first (the span's first period), role",
    "unsupported_timing": "an information timing the solver does not model, such as a shock known from a date after "
                          "the first period: shocks, known_from (shock: date), supported (the timings it models)",
    "unknown_name": "a scenario names a variable the model does not have in that role: field, names, role",
    "leads_need_forward_solver": "the model has leads (x[+1]) and the solver solves period by period: solver, leads",
    "terminal_data_missing": "terminal='data' but the data stop before a lead beyond the span: variable, lead, period",
    "partial_hold_with_leads": "perfect foresight with partial holds (Scenario(partial=...) on hold=): holds",
    "solver_cannot_hold": "the solver cannot solve for a free instrument (Gauss-Seidel): solver, holds",
    "no_convergence": "the solver ran out of iterations: period, iterations, residual, equation, solver",
    "singular_jacobian": "the Jacobian is singular (an equation does not determine its variable): period, iterations, "
                         "residual, equation, solver",
    "non_finite_residual": "a residual did not evaluate to a finite number: period, iterations, residual, equation, "
                           "solver",
    "line_search_failed": "the line search found no step that reduces the residuals: period, iterations, residual, "
                          "equation, solver",
    "fallback_exhausted": "every solver of a Fallback failed: period, attempts (each a dict of solver, code and "
                          "iterations), "
                          "iterations, residual, equation",
    "determinacy_explosive": "no stable solution: fewer stable roots than predetermined variables: stable, "
                             "predetermined",
    "determinacy_indeterminate": "the solution is not unique: more stable roots than predetermined variables: "
                                 "stable, predetermined",
    "determinacy_singular": "as many stable roots as predetermined variables, but they do not determine the lagged "
                            "variables: stable, predetermined",
    "no_steady_state": "no steady state was found from the starting values: equation, residual",
    "draws_failed": "no draw of a stochastic simulation could be solved: draws, failed, draw_ids (the first 20), "
                    "innovations (True when they were supplied)",
}


class CommandError(PyMetrixError, ValueError):
    """A dialog step whose fields do not validate."""


class MigrationError(PyMetrixError, ValueError):
    """A saved step cannot be brought up to the installed command's schema."""


class PlannedError(PyMetrixError, NotImplementedError):
    """Deprecated, to be removed in pymetrix 0.2: a feature that was planned but not built yet. pymetrix no longer
    raises it (since 0.1.0a30 a request it cannot meet is a ``SpecificationError`` naming what it takes), so code that
    catches it can stop; code that raises it should raise ``NotImplementedError`` or ``SpecificationError``. Catching
    it and importing it still work, silently; raising it or subclassing it gives a ``DeprecationWarning``
    (docs/design/beta-plan.md, decision 17)."""

    _MESSAGE = ("PlannedError is deprecated and will be removed in pymetrix 0.2: pymetrix no longer raises it; raise "
                "NotImplementedError or SpecificationError instead")

    def __init__(self, *args: object) -> None:
        import warnings

        warnings.warn(self._MESSAGE, DeprecationWarning, stacklevel=2)
        super().__init__(*args)

    def __init_subclass__(cls, **kwargs: object) -> None:
        import warnings

        warnings.warn(PlannedError._MESSAGE, DeprecationWarning, stacklevel=2)
        super().__init_subclass__(**kwargs)


class ProjectChangedOnDisk(PyMetrixError):
    """Saving would replace a project file that changed on disk since this session opened or last saved it (another
    session or process saved it, or it was copied over): the save is refused and the file is left as it is, so neither
    session's work is lost. The session keeps its unsaved changes. Save them to another file
    (``save_project(session, other_path)``), or open the file again to work on its latest version; to replace it
    regardless, ``save_project(session, path, overwrite=True)``. ``path`` is the file."""

    def __init__(self, message: str, path: object = None) -> None:
        super().__init__(message)
        self.path = path


class NotSupportedError(PyMetrixError, AttributeError):
    """A generic verb (``resid``, ``predict``...) that this kind of result does not have; the message says what to
    use instead. It is an ``AttributeError``, so ``hasattr`` and duck typing behave as before."""


class FormulaWarning(UserWarning):
    """A formula that pymetrix reads unlike R, Stata or statsmodels would: a product ``a*b`` without ``a`` and ``b``
    as terms of their own (one regressor, the product), or a sum in parentheses ``(a + b)`` (one regressor, the sum).
    A warning, not an error: both are sometimes what is meant."""
