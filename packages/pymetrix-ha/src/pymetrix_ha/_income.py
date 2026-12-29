"""The income process of the household blocks: Rouwenhorst's discretisation of an AR(1) in log income, its matrix from
core pymetrix (``pymetrix.rouwenhorst``, added after 0.1.0a31).

``rouwenhorst_income(rho, sd, n)`` gives what sequence-jacobian's ``grids.markov_rouwenhorst(rho, sigma=sd, N=n)``
gives, to the last digit, so the blocks' numbers stay the library's: income levels exp(s) scaled to a stationary mean
of one, the stationary distribution and the transition matrix, with ``sd`` the unconditional standard deviation of
log income. The matrix is core's; the stationary distribution, and so the grid's scale, is found as the library finds
it, by iterating from the uniform distribution (core's exact one differs by about 1e-11, which moves a calibrated
discount factor by a few parts in 1e12). With a core older than the one that has ``rouwenhorst``, the library's own
function is used instead.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["rouwenhorst_income"]


def _iterated_stationary(Pi, tol=1e-11, maxit=10_000):
    """The stationary distribution by iterating pi P from the uniform distribution, as sequence-jacobian does."""
    pi = np.ones(Pi.shape[0]) / Pi.shape[0]
    for _ in range(maxit):
        new = pi @ Pi
        if np.max(np.abs(new - pi)) < tol:
            return new
        pi = new
    from pymetrix.errors import ModelError

    raise ModelError(f"the income process's stationary distribution did not converge in {maxit} iterations")


def rouwenhorst_income(rho, sd, n):
    """Income levels (stationary mean one), their stationary distribution and the transition matrix: Rouwenhorst's
    discretisation of log income, an AR(1) with persistence ``rho`` and unconditional standard deviation ``sd``, on
    ``n`` states."""
    try:
        from pymetrix.markov_chains import rouwenhorst
    except ImportError:  # core pymetrix 0.1.0a31 and older
        from sequence_jacobian import grids

        return grids.markov_rouwenhorst(rho=rho, sigma=sd, N=n)
    n = int(n)  # calibrations hold whole numbers as floats
    Pi = rouwenhorst(n, float(rho), float(sd) * math.sqrt(1 - float(rho) ** 2)).P
    pi = _iterated_stationary(Pi)
    s = np.linspace(-1, 1, n)
    s = s * (sd / np.sqrt(np.sum(pi * (s - np.sum(pi * s)) ** 2)))
    y = np.exp(s) / np.sum(pi * np.exp(s))
    return y, pi, Pi
