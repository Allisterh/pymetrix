"""The central-difference Hessian: the same entries, to the last bit, as the four-point formula evaluated at every
point, with f(x) evaluated once for the diagonal's middle points where they are exactly x."""

from __future__ import annotations

import numpy as np
import pytest

from pymetrix.estimation.numdiff import _steps, hessian


def _hessian_every_point(f, x):
    """The Hessian as written before: four evaluations for every entry, the diagonal's middle points included."""
    x = np.asarray(x, dtype=float)
    k = len(x)
    h = _steps(x, 1 / 4)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.zeros(k), np.zeros(k)
            ei[i], ej[j] = h[i], h[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h[i] * h[j])
    return H


def _loglike(p):
    return float(-np.sum(np.cosh(p - 0.3)) - 0.5 * np.sum(np.outer(p, p) * np.arange(1, len(p) ** 2 + 1).reshape(len(p), -1) / 50))


@pytest.mark.parametrize("x", [np.array([0.7, -1.2, 3.4, 0.05, -0.4]),
                               np.array([-31.99781129, 0.2]),  # x + h - h is not x in the first element
                               np.array([1.36652908e-05, 8.59850656e-06, 2.0]),  # nor here, in the first two
                               np.array([0.0, 0.0])])
def test_hessian_is_the_four_point_formula_with_f_of_x_evaluated_once(x):
    calls = []

    def f(p):
        calls.append(p.copy())
        return _loglike(p)

    want = _hessian_every_point(_loglike, x)
    got = hessian(f, x)
    assert np.array_equal(got, want)
    k = len(x)
    h = _steps(x, 1 / 4)
    at_x = int(np.sum((x + h) - h == x) + np.sum((x - h) + h == x))  # the diagonal's middle points that are x
    assert len(calls) == 2 * k * (k + 1) - at_x + (1 if at_x else 0)  # those all as one evaluation of f(x)
