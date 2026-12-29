"""Standard household blocks: sequence-jacobian's own het blocks (``hetblocks.hh_sim``, ``hh_labor``, ``hh_twoasset``)
with their grids and income processes made from named parameters.

    from pymetrix_ha import households
    hh = households.one_asset()             # saves in one asset against income risk; income w * e
    households.parameters("one_asset")      # a Table: each parameter the block needs, with what it is

Each function returns a new het block (``HetBlock``), ready for ``HAModel``. The backward steps are the library's
own, unchanged; what is added here are the grids and the income (hetinputs, adapted from sequence-jacobian's
notebooks, MIT licence: THIRD-PARTY-NOTICES.md). The asset grids are ``grids.agrid``, as the notebooks use: the
newer ``grids.asset_grid`` places the points differently and moves the numbers slightly.

Every block's policy ``c`` is consumption and ``a`` assets (``b`` and ``a``, liquid and illiquid, for two assets);
its aggregate outputs are the policies in capitals (``C``, ``A``...), the distribution's sums of them.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._income import rouwenhorst_income
from ._library import library

__all__ = ["PARAMETERS", "one_asset", "one_asset_labor", "parameters", "two_asset"]

# what each block needs, by name: (parameter, what it is); "input" marks those that move along a transition
PARAMETERS: dict[str, dict[str, str]] = {
    "one_asset": {
        "r": "input: the real interest rate on assets",
        "w": "input: the wage; household income is w * e",
        "beta": "the discount factor",
        "eis": "the elasticity of intertemporal substitution (1 / risk aversion)",
        "rho_e": "persistence of log income e (an AR(1), by Rouwenhorst's method)",
        "sd_e": "the cross-sectional standard deviation of log income",
        "nE": "income states",
        "amin": "the borrowing limit (the asset grid's lowest point)",
        "amax": "the asset grid's highest point",
        "nA": "asset grid points",
    },
    "one_asset_labor": {
        "r": "input: the real interest rate on assets",
        "w": "input: the wage per efficiency unit of labour; a household earns w * e * n",
        "Div": "input: firms' dividends, paid to households in proportion to e",
        "Tax": "input: lump-sum taxes, levied in proportion to e",
        "beta": "the discount factor",
        "eis": "the elasticity of intertemporal substitution",
        "frisch": "the Frisch elasticity of labour supply",
        "vphi": "the weight on the disutility of labour",
        "rho_e": "persistence of log productivity e",
        "sd_e": "the cross-sectional standard deviation of log productivity",
        "nE": "productivity states",
        "amin": "the borrowing limit",
        "amax": "the asset grid's highest point",
        "nA": "asset grid points",
    },
    "two_asset": {
        "rb": "input: the return on the liquid asset b",
        "ra": "input: the return on the illiquid asset a",
        "w": "input: the wage",
        "N": "input: hours (set by a union; each household works N)",
        "tax": "input: the labour income tax rate; income is (1 - tax) * w * N * e",
        "beta": "the discount factor",
        "eis": "the elasticity of intertemporal substitution",
        "chi0": "adjustment cost: its constant (makes small adjustments cheap)",
        "chi1": "adjustment cost: its scale",
        "chi2": "adjustment cost: its curvature (2 for quadratic)",
        "rho_z": "persistence of log productivity",
        "sigma_z": "the cross-sectional standard deviation of log productivity",
        "nZ": "productivity states",
        "bmax": "the liquid grid's highest point",
        "amax": "the illiquid grid's highest point",
        "kmax": "the highest multiplier on the liquid borrowing constraint (a grid for the constrained step)",
        "nB": "liquid grid points",
        "nA": "illiquid grid points",
        "nK": "multiplier grid points",
    },
}


def parameters(block: str) -> Any:
    """What a standard household block needs: a ``Table`` of its parameters and inputs, each with what it is."""
    from pymetrix.errors import SpecificationError
    from pymetrix.output import Table

    if block not in PARAMETERS:
        raise SpecificationError(f"no standard household block {block!r}; they are {', '.join(PARAMETERS)}")
    rows = [[text.removeprefix("input: "), "input" if text.startswith("input: ") else "parameter"]
            for text in PARAMETERS[block].values()]
    return Table(["what it is", "kind"], rows, index=list(PARAMETERS[block]), title=f"households.{block}()",
                 index_name="name", notes=["Inputs move along a transition; parameters are fixed by the calibration"])


# hetinputs: the grids and the income each period, as functions of named parameters -----------------------------------

def income_grid(rho_e, sd_e, nE, amin, amax, nA):
    """Rouwenhorst's discretisation of log income and the asset grid (grids.agrid)."""
    from sequence_jacobian import grids

    e_grid, _, Pi = rouwenhorst_income(rho_e, sd_e, nE)
    a_grid = grids.agrid(amin=amin, amax=amax, n=nA)
    return e_grid, Pi, a_grid


def labour_income(w, e_grid):
    """Income w * e in each state."""
    y = w * e_grid
    return y


def labour_grid(rho_e, sd_e, nE, amin, amax, nA):
    """Productivity e, its stationary distribution pi_e and Markov matrix, and the asset grid (the one-asset HANK
    notebook's make_grid)."""
    from sequence_jacobian import grids

    e_grid, pi_e, Pi = rouwenhorst_income(rho_e, sd_e, nE)
    a_grid = grids.agrid(amin=amin, amax=amax, n=nA)
    return e_grid, pi_e, Pi, a_grid


def transfers(pi_e, Div, Tax, e_grid):
    """Dividends less taxes, each in proportion to productivity (the notebook's incidence rule)."""
    tax_rule, div_rule = e_grid, e_grid
    div = Div / np.sum(pi_e * div_rule) * div_rule
    tax = Tax / np.sum(pi_e * tax_rule) * tax_rule
    T = div - tax
    return T


def wages(w, e_grid):
    """The wage per hour in each productivity state."""
    we = w * e_grid
    return we


def labor_supply(n, e_grid):
    """Effective labour, e * n: its aggregate is NE."""
    ne = e_grid[:, np.newaxis] * n
    return ne


def two_asset_grids(bmax, amax, kmax, nB, nA, nK, nZ, rho_z, sigma_z):
    """The liquid, illiquid and multiplier grids and the productivity process (the two-asset notebook's)."""
    from sequence_jacobian import grids

    b_grid = grids.agrid(amax=bmax, n=nB)
    a_grid = grids.agrid(amax=amax, n=nA)
    k_grid = grids.agrid(amax=kmax, n=nK)[::-1].copy()
    e_grid, _, Pi = rouwenhorst_income(rho_z, sigma_z, nZ)
    return b_grid, a_grid, k_grid, e_grid, Pi


def after_tax_income(e_grid, tax, w, N):
    """Labour income after tax in each productivity state."""
    z_grid = (1 - tax) * w * N * e_grid
    return z_grid


# the blocks ------------------------------------------------------------------------------------------------------------

def one_asset() -> Any:
    """Households that save in one asset against uninsurable income risk (the standard incomplete-markets model,
    sequence-jacobian's ``hh_sim``): income ``w * e``, returns ``r``. Outputs ``A`` and ``C``. Parameters:
    ``parameters("one_asset")``."""
    sj = library()
    return sj.hetblocks.hh_sim.hh.add_hetinputs([labour_income, income_grid])


def one_asset_labor() -> Any:
    """The one-asset HANK household (sequence-jacobian's ``hh_labor``): it chooses consumption and hours, earns
    ``w * e * n`` and receives dividends less taxes in proportion to productivity. Outputs ``A``, ``C``, ``N`` and
    effective labour ``NE``. Parameters: ``parameters("one_asset_labor")``."""
    sj = library()
    return sj.hetblocks.hh_labor.hh.add_hetinputs([labour_grid, transfers, wages]).add_hetoutputs([labor_supply])


def two_asset() -> Any:
    """The two-asset HANK household (sequence-jacobian's ``hh_twoasset``, after Kaplan, Moll and Violante 2018): a
    liquid asset ``b`` and an illiquid asset ``a`` that costs something to adjust. Outputs ``B``, ``A``, ``C``,
    ``UCE`` (marginal utility weighted by productivity, for the union) and ``CHI`` (adjustment costs). Parameters:
    ``parameters("two_asset")``."""
    sj = library()
    return sj.hetblocks.hh_twoasset.hh.add_hetinputs([after_tax_income, two_asset_grids])
