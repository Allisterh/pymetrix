"""The households' income process: core pymetrix's Rouwenhorst matrix, with the library's stationary distribution and
scaling, so the numbers are sequence-jacobian's own; and the library's function itself with a core that has no
``pymetrix.markov_chains`` (0.1.0a31, the oldest the plugin supports)."""

import builtins

import numpy as np
import pytest
from sequence_jacobian import grids

from pymetrix_ha._income import rouwenhorst_income


@pytest.mark.parametrize("rho, sd, n", [(0.966, 0.5, 7), (0.9, 0.92, 3.0), (0.5, 0.2, 11), (0.0, 1.0, 2)])
def test_the_income_process_is_the_librarys(rho, sd, n):
    ours = rouwenhorst_income(rho, sd, n)
    lib = grids.markov_rouwenhorst(rho=rho, sigma=sd, N=int(n))
    for a, b in zip(ours, lib):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-13)


def test_an_older_core_falls_back_to_the_library(monkeypatch):
    real = builtins.__import__

    def without_markov_chains(name, *args, **kwargs):
        if name == "pymetrix.markov_chains":
            raise ImportError("no module named pymetrix.markov_chains")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_markov_chains)
    out = rouwenhorst_income(0.9, 0.5, 5)
    lib = grids.markov_rouwenhorst(rho=0.9, sigma=0.5, N=5)
    for a, b in zip(out, lib):
        np.testing.assert_array_equal(a, b)
