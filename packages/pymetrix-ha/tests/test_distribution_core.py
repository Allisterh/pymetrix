"""The Lorenz curve and Gini coefficient of a steady-state distribution: core pymetrix's (``pymetrix.inequality``),
equal to the plugin's own computation, which an older core (without the module) still uses."""

import builtins

import numpy as np
import pytest

from pymetrix_ha import distribution


def _distribution():
    rng = np.random.default_rng(0)
    wealth = np.linspace(-1.0, 50.0, 7 * 40).reshape(7, 40)  # borrowing at the bottom of the grid
    mass = rng.random((7, 40))
    mass[0, :3] = 0.0
    return wealth, mass / mass.sum()


def test_core_and_own_computation_agree():
    wealth, mass = _distribution()
    F, L = distribution.lorenz(wealth, mass)
    F0, L0 = distribution._lorenz(wealth, mass)
    np.testing.assert_allclose(F, F0, atol=1e-14)
    np.testing.assert_allclose(L, L0, atol=1e-14)
    v, m = wealth.ravel(), mass.ravel()
    by_pairs = (m[:, None] * m[None, :] * np.abs(v[:, None] - v[None, :])).sum() / (2 * (m @ v))
    assert distribution.gini(wealth, mass) == pytest.approx(by_pairs, abs=1e-12)


def test_an_older_core_uses_the_plugins_own(monkeypatch):
    wealth, mass = _distribution()
    with_core = distribution.gini(wealth, mass), distribution.lorenz(wealth, mass)
    real = builtins.__import__

    def without_inequality(name, *args, **kwargs):
        if name == "pymetrix.inequality":
            raise ImportError("no module named pymetrix.inequality")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_inequality)
    assert distribution.gini(wealth, mass) == pytest.approx(with_core[0], abs=1e-14)
    np.testing.assert_allclose(distribution.lorenz(wealth, mass)[1], with_core[1][1], atol=1e-14)
