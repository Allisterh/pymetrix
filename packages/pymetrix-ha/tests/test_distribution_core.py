"""The Lorenz curve and Gini coefficient of a steady-state distribution: the plugin computes them itself
(``pymetrix.inequality`` is not among the extension API's stable modules), and they equal core pymetrix's where it
has them, and the Gini of every pair of households."""

import numpy as np
import pytest

from pymetrix_ha import distribution


def _distribution():
    rng = np.random.default_rng(0)
    wealth = np.linspace(-1.0, 50.0, 7 * 40).reshape(7, 40)  # borrowing at the bottom of the grid
    mass = rng.random((7, 40))
    mass[0, :3] = 0.0
    return wealth, mass / mass.sum()


def test_the_gini_is_the_mean_difference_over_pairs():
    wealth, mass = _distribution()
    v, m = wealth.ravel(), mass.ravel()
    by_pairs = (m[:, None] * m[None, :] * np.abs(v[:, None] - v[None, :])).sum() / (2 * (m @ v))
    assert distribution.gini(wealth, mass) == pytest.approx(by_pairs, abs=1e-12)


def test_the_plugin_and_core_agree():
    inequality = pytest.importorskip("pymetrix.inequality")  # core pymetrix after 0.1.0a31
    wealth, mass = _distribution()
    v, m = wealth.ravel(), mass.ravel()
    F, L = distribution.lorenz(wealth, mass)
    F0, L0 = inequality.lorenz_points(v, weights=m)
    np.testing.assert_allclose(F, F0, atol=1e-14)
    np.testing.assert_allclose(L, L0, atol=1e-14)
    assert distribution.gini(wealth, mass) == pytest.approx(inequality.gini_index(v, weights=m), abs=1e-14)
