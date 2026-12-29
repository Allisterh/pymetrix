"""The steady-state distribution of a het block, summarised: wealth by state, groups of households (quantiles of
wealth, income states), the Lorenz curve, the Gini coefficient and wealth shares.

A het block's distribution ``D`` is the mass of households at each income state and asset point (income states
first, then one axis per asset: ``(nE, nA)``, or ``(nZ, nB, nA)`` with two assets). A household's wealth is the sum
of its assets at the grid points (``a``; ``b + a`` with two). Groups are fixed sets of states, so that what a group
holds or consumes can be followed along a transition: a quantile group is the states whose wealth lies in that
quantile of the steady-state distribution, the state at each cut split between the groups on either side so that
each group has exactly its share of the mass.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pymetrix.errors import SpecificationError

__all__ = ["gini", "group_weights", "lorenz", "quantile_weights", "state_values", "top_shares"]


def _policies(block: Any) -> list[str]:
    return [str(p) for p in block.policy]


def state_values(block: Any, internals: dict[str, np.ndarray], by: str = "wealth") -> np.ndarray:
    """An array the shape of ``D``: each state's wealth (``by="wealth"``: the sum of its assets), one asset's
    holding (``by`` a policy's name, such as ``"b"``), or its income state's index (``by="income"``)."""
    D = np.asarray(internals["D"])
    policies = _policies(block)
    if by == "income":
        return np.broadcast_to(np.arange(D.shape[0]).reshape((-1,) + (1,) * (D.ndim - 1)), D.shape).astype(float)
    chosen = policies if by == "wealth" else [by]
    unknown = [p for p in chosen if p not in policies]
    if unknown:
        raise SpecificationError(f"by is 'wealth', 'income' or one of the block's assets ({', '.join(policies)}), not {by!r}")
    out = np.zeros(D.shape)
    for p in chosen:
        k = policies.index(p)
        grid = np.asarray(internals[f"{p}_grid"], dtype=float)
        shape = [1] * D.ndim
        shape[1 + k] = len(grid)
        out = out + grid.reshape(shape)
    return out


def quantile_weights(values: np.ndarray, mass: np.ndarray, groups: int) -> np.ndarray:
    """Weights ``(groups, *values.shape)``, each state's split among ``groups`` quantile groups of ``values`` under
    ``mass``: states are ordered by value (ties in their order in the array), and each group takes an equal share of
    the mass, a state at a cut split between the two groups. Every state's weights sum to 1, those with no mass
    included (they go to the group their place in the order falls in), so the groups partition the states."""
    if int(groups) != groups or groups < 1:
        raise SpecificationError(f"groups is a whole number, 1 or more, not {groups!r}")
    groups = int(groups)
    v, m = np.asarray(values, dtype=float).ravel(), np.asarray(mass, dtype=float).ravel()
    if np.any(m < -1e-14):
        raise SpecificationError("the mass is negative at some states")
    m = np.clip(m, 0.0, None)
    order = np.argsort(v, kind="stable")
    cum = np.concatenate([[0.0], np.cumsum(m[order])])
    total = cum[-1]
    if total <= 0:
        raise SpecificationError("the distribution has no mass")
    edges = np.linspace(0.0, total, groups + 1)
    lo, hi = cum[:-1], cum[1:]
    W = np.zeros((groups, v.size))
    sized = hi > lo  # in the order: states whose mass moves the cumulative sum (not those with none, or too little)
    width = hi - lo
    for g in range(groups):
        overlap = np.clip(np.minimum(hi, edges[g + 1]) - np.maximum(lo, edges[g]), 0.0, None)
        W[g, order[sized]] = overlap[sized] / width[sized]
    # states with no mass: the group their place in the order falls in
    place = np.clip(np.searchsorted(edges, lo[~sized], side="right") - 1, 0, groups - 1)
    W[place, order[~sized]] = 1.0
    W /= W.sum(axis=0, keepdims=True)
    return W.reshape((groups, *np.shape(values)))


def group_weights(block: Any, internals: dict[str, np.ndarray], by: str = "wealth", groups: int = 10) -> tuple[np.ndarray, list[str]]:
    """The groups' weights at each state (``(groups, *D.shape)``, summing to 1 at every state) and their labels:
    quantile groups of wealth or of one asset (``groups`` of them: deciles by default), or the income states
    (``by="income"``: one group each)."""
    D = np.asarray(internals["D"])
    if by == "income":
        W = np.zeros((D.shape[0], *D.shape))
        for k in range(D.shape[0]):
            W[k, k] = 1.0
        return W, [f"income state {k + 1}" for k in range(D.shape[0])]
    W = quantile_weights(state_values(block, internals, by), D, groups)
    what = "wealth" if by == "wealth" else by
    names = {10: "decile", 5: "quintile", 4: "quartile", 100: "percentile"}
    word = names.get(int(groups), "group")
    return W, [f"{what} {word} {k + 1}" for k in range(int(groups))]


def lorenz(values: np.ndarray, mass: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The Lorenz curve: the cumulative share of households (from 0) and of the total of ``values`` they hold,
    households ordered by value. Core pymetrix's ``lorenz_points`` (after 0.1.0a31), which survey data use too; with an
    older core, the same computed here."""
    try:
        from pymetrix.inequality import lorenz_points
    except ImportError:  # core pymetrix 0.1.0a31 and older
        return _lorenz(values, mass)
    return lorenz_points(np.asarray(values, dtype=float).ravel(), np.asarray(mass, dtype=float).ravel())


def _lorenz(values: np.ndarray, mass: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v, m = np.asarray(values, dtype=float).ravel(), np.asarray(mass, dtype=float).ravel()
    order = np.argsort(v, kind="stable")
    F = np.concatenate([[0.0], np.cumsum(m[order])]) / m.sum()
    L = np.concatenate([[0.0], np.cumsum(m[order] * v[order])])
    return F, L / L[-1]


def gini(values: np.ndarray, mass: np.ndarray) -> float:
    """The Gini coefficient, one less twice the area under the Lorenz curve (exact for a discrete distribution): core
    pymetrix's ``gini_index`` (after 0.1.0a31), with an older core the same computed here."""
    try:
        from pymetrix.inequality import gini_index
    except ImportError:  # core pymetrix 0.1.0a31 and older
        F, L = _lorenz(values, mass)
        return float(1.0 - np.sum(np.diff(F) * (L[1:] + L[:-1])))
    return gini_index(np.asarray(values, dtype=float).ravel(), np.asarray(mass, dtype=float).ravel())


def top_shares(values: np.ndarray, mass: np.ndarray) -> dict[str, float]:
    """The shares of the total held by the bottom 50%, the top 10% and the top 1%, from percentile groups."""
    W = quantile_weights(values, mass, 100).reshape(100, -1)
    held = W @ (np.asarray(mass, dtype=float).ravel() * np.asarray(values, dtype=float).ravel())
    total = held.sum()
    return {"bottom 50%": float(held[:50].sum() / total), "top 10%": float(held[90:].sum() / total),
            "top 1%": float(held[99] / total)}
