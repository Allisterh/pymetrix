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
      PlannedError (NotImplementedError)  a feature that is planned but not built yet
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

__all__ = ["CommandError", "DataError", "ExpressionError", "FormulaWarning", "MigrationError", "ModelError", "NotFoundError",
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
    """A model could not be built or solved."""


class CommandError(PyMetrixError, ValueError):
    """A dialog step whose fields do not validate."""


class MigrationError(PyMetrixError, ValueError):
    """A saved step cannot be brought up to the installed command's schema."""


class PlannedError(PyMetrixError, NotImplementedError):
    """A feature that is planned but not built yet."""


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
