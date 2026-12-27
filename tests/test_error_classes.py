"""pymetrix's errors in one place (``pymetrix.errors``): the classes defined elsewhere before 0.1.0a30 are the same
classes from their old modules, one ``ExpressionError`` serves formulas and matrix expressions, and each module's own
error is a ``DataError`` or a ``SpecificationError`` while staying the ``PyMetrixError`` and ``ValueError`` it was."""

import importlib

import pytest

from pymetrix import errors

MOVED = [("pymetrix.models.solvers", "ModelError"), ("pymetrix.commands.session", "CommandError"),
         ("pymetrix.commands.registry", "MigrationError"), ("pymetrix.expr", "ExpressionError"),
         ("pymetrix.expr.nodes", "ExpressionError"), ("pymetrix.matrix_expr", "ExpressionError")]

MODULE_ERRORS = [("pymetrix.vintages", "VintageError", errors.DataError),
                 ("pymetrix.nowcast_components", "ComponentBridgeError", errors.SpecificationError),
                 ("pymetrix.tcodes", "TransformCodeError", errors.SpecificationError),
                 ("pymetrix.bootstrap", "BootstrapError", errors.DataError),
                 ("pymetrix.nowcast_refresh", "NowcastRefreshError", errors.SpecificationError),
                 ("pymetrix.nowcast_backtest", "NowcastBacktestError", errors.SpecificationError),
                 ("pymetrix.release_calendar", "ReleaseCalendarError", errors.DataError),
                 ("pymetrix.mfbvar", "MixedFrequencyBVARError", errors.DataError),
                 ("pymetrix.real_time_study", "RealTimeError", errors.SpecificationError)]


@pytest.mark.parametrize(("module", "name"), MOVED)
def test_old_import_paths_give_the_same_class(module, name):
    assert getattr(importlib.import_module(module), name) is getattr(errors, name)


def test_the_bases_are_kept():
    assert issubclass(errors.ModelError, errors.PyMetrixError) and issubclass(errors.ModelError, ValueError)
    assert issubclass(errors.CommandError, errors.PyMetrixError) and issubclass(errors.CommandError, ValueError)
    assert issubclass(errors.MigrationError, ValueError)
    assert issubclass(errors.ExpressionError, errors.SpecificationError)
    assert issubclass(errors.NotSupportedError, AttributeError)


def test_one_expression_error_for_formulas_and_matrices():
    from pymetrix.expr import parse_expression
    from pymetrix.matrix_expr import ExpressionError

    with pytest.raises(ExpressionError):
        parse_expression("x +")


def test_all_lists_every_error():
    public = {name for name, obj in vars(errors).items() if isinstance(obj, type) and obj.__module__ == errors.__name__}
    assert public == set(errors.__all__)
    assert "NotSupportedError" in errors.__all__


@pytest.mark.parametrize(("module", "name", "kind"), MODULE_ERRORS)
def test_module_errors_are_data_or_specification_errors(module, name, kind):
    cls = getattr(importlib.import_module(module), name)
    assert issubclass(cls, kind)
    assert issubclass(cls, errors.PyMetrixError) and issubclass(cls, ValueError)  # every except clause still catches


def test_planned_error_is_deprecated_when_raised_or_subclassed_only():
    """pymetrix no longer raises PlannedError, which 0.2 removes (docs/design/beta-plan.md, decision 17): importing and
    catching it stay silent, so code written for it keeps running; raising or subclassing it warns."""
    import warnings

    import pytest

    import pymetrix
    from pymetrix.errors import PlannedError, PyMetrixError

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert pymetrix.PlannedError is PlannedError and issubclass(PlannedError, (PyMetrixError, NotImplementedError))
        try:
            raise ValueError("not this one")
        except PlannedError:  # catching it: no warning
            raise AssertionError("caught the wrong error") from None
        except ValueError:
            pass
    with pytest.warns(DeprecationWarning, match="removed in pymetrix 0.2"):
        error = PlannedError("later")
    assert isinstance(error, NotImplementedError) and str(error) == "later"
    with pytest.warns(DeprecationWarning, match="removed in pymetrix 0.2"):
        class Mine(PlannedError):
            pass
