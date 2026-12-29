"""The optimisers' starting values are ``start_params`` (P1 of docs/notes/api-conventions.md; docs/design/beta-plan.md,
decision 15). ``start`` still works, with a DeprecationWarning, and what was saved under it reads as before."""

from __future__ import annotations

import warnings

import pytest

from pymetrix import GMM, IV, ML, OLS, MomentGMM
from pymetrix.commands import FitEquation


@pytest.mark.parametrize("make", [OLS, ML, GMM, lambda **kw: IV(["x"], ["z"], **kw),
                                  lambda **kw: MomentGMM(lambda p, f: None, **kw)])
def test_the_old_name_warns_and_means_the_same(make):
    with pytest.warns(DeprecationWarning, match="'start' of .* is now called 'start_params'"):
        old = make(start={"a": 0.5})
    assert old.start_params == make(start_params={"a": 0.5}).start_params == {"a": 0.5}


def test_saved_calls_and_dialog_steps_read_as_before():
    from pymetrix._api import _MIGRATIONS

    for call in ("pymetrix:state_space.fit", "pymetrix:system.fit"):
        assert _MIGRATIONS[(call, 1)]({"start": {"a": 1.0}}) == {"start_params": {"a": 1.0}}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for typed in ("start='a=0.5'", "start_params='a=0.5'"):  # a step saved before, and one saved now
            assert FitEquation("y ~ a + b*x", method="ML", method_settings=typed)._method().start_params == {"a": 0.5}
