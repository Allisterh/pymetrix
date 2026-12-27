"""One set of labelled innovations replayed in two models, paired draw by draw (issue #24).

Two separate models share shocks: a backward-looking macro block (output ``y``, government spending ``g`` and a
fragile indicator ``q = log(5 + y)``) and a fiscal block (its own output equation, the same ``g`` and the debt ratio
``d``). The client draws the shocks once, as a ``Paths`` of kind ``"innovations"`` with explicit periods, shock names,
draw IDs and weights, and gives them to both models with ``Model.solve(..., innovations=...)``:

1. the macro block gets them as drawn; the fiscal block gets them rebuilt from frames whose rows (draws) and columns
   (periods, shocks) are in another order: the results pair by draw ID, never by position;
2. one draw is given a shock that breaks the macro block (``q`` of a negative number): it stays in place with status
   ``"failed"`` and its ID, and no other draw's pairing moves;
3. ``paired`` lines the two results up by ID and marks failed any draw that failed in either; cross-model statistics
   (weighted correlations, joint tail frequencies) come from that table's other draws.

A shared seed is not enough for this: two models drawing their own errors from the same seed get the same draw IDs
but different innovations (each draws its own equations' errors, in its own order and scale), so the draws are not
the same states of the world. Supplied innovations are.

What the client owns: which scenario each model is solved under (the plan), and when the paired results are released.
pymetrix replays the innovations it is given and keeps their IDs, status and weights; it does not choose the scenario
or publish anything.

    data = synthetic_data()
    shocks = labelled_innovations()
    joint = run(data, shocks)
    joint["table"]           # by draw ID: macro y, fiscal y and d, weight, status
    joint["correlation"]     # macro y with fiscal y: weighted, over the draws that did not fail in either model

Run it from the repository folder:  python examples/joint_innovations.py
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pymetrix import Dataset, Equation, Model
from pymetrix.paths import Paths

SPAN = ("2010Q1", "2011Q4")
PERIODS = pd.period_range(*SPAN, freq="Q")
SHOCK_PERIODS = pd.period_range("2010Q1", "2012Q2", freq="Q")  # past the span: only the span's periods are used
FAILING = "k013"  # the draw given a shock the macro block cannot solve


def macro_model() -> Model:
    """y = 0.6 y[-1] + 0.3 g + x, g = 0.5 g[-1], q = log(5 + y): ``q`` fails when output falls below -5."""
    return Model([Equation("y = 0.6*y[-1] + 0.3*g + x"), Equation("g = 0.5*g[-1]"), Equation("q = log(5 + y)")])


def fiscal_model() -> Model:
    """y = 0.8 y[-1] + x, g = 0.5 g[-1], d = 0.9 d[-1] + g - 0.5 y: the same shocks to y and g, a different model."""
    return Model([Equation("y = 0.8*y[-1] + x"), Equation("g = 0.5*g[-1]"), Equation("d = 0.9*d[-1] + g - 0.5*y")])


def synthetic_data(seed: int = 4) -> Dataset:
    """Quarterly synthetic data, 2000Q1 to 2011Q4: the exogenous ``x`` over the span, the rest's history."""
    idx = pd.period_range("2000Q1", "2011Q4", freq="Q", name="time")
    rng = np.random.default_rng(seed)
    x = 0.2 * rng.normal(size=len(idx))
    y, g, d = np.zeros(len(idx)), np.zeros(len(idx)), np.full(len(idx), 60.0)
    for t in range(1, len(idx)):
        g[t] = 0.5 * g[t - 1] + 0.2 * rng.normal()
        y[t] = 0.6 * y[t - 1] + 0.3 * g[t] + x[t] + 0.2 * rng.normal()
        d[t] = 0.9 * d[t - 1] + g[t] - 0.5 * y[t] + 6.0
    return Dataset.from_frame(pd.DataFrame({"y": y, "g": g, "q": np.log(5 + y), "d": d, "x": x}, index=idx))


def labelled_innovations(draws: int = 40, seed: int = 3) -> tuple[Paths, np.ndarray, list[str], np.ndarray]:
    """The client's shocks: correlated innovations to y and g, with explicit periods, names, draw IDs and weights.

    Returns the ``Paths`` and, for checking, the raw array (draws x periods x [y, g]), the IDs and the weights."""
    rng = np.random.default_rng(seed)
    e = rng.multivariate_normal([0.0, 0.0], [[0.25, 0.1], [0.1, 0.16]], size=(draws, len(SHOCK_PERIODS)))
    ids = [f"k{3 * k + 1:03d}" for k in range(draws)]  # labels, not positions: k001, k004, ...
    e[ids.index(FAILING), 2, 0] = -100.0  # output collapses: log(5 + y) is undefined in the macro block
    w = rng.uniform(0.5, 1.5, draws)
    w /= w.sum()
    shocks = Paths.from_draws({"y": pd.DataFrame(e[:, :, 0], index=ids, columns=SHOCK_PERIODS),
                               "g": pd.DataFrame(e[:, :, 1], index=ids, columns=SHOCK_PERIODS)},
                              kind="innovations", seed=seed, units={"y": "percent", "g": "percent of GDP"},
                              weights=w, source="client draw")
    return shocks, e, ids, w


def reordered(shocks: Paths, seed: int = 9) -> Paths:
    """The same innovations as another system would hand them over: draws shuffled, periods reversed, shocks swapped.

    Built from wide frames (draws by periods, one per shock) whose rows and columns are in another order; the weights
    travel with their draws."""
    order = list(np.random.default_rng(seed).permutation(shocks.draws))
    ids = [shocks.draw_ids[k] for k in order]
    frames = {n: shocks.frame(n).T.loc[ids, shocks.index[::-1]] for n in reversed(shocks.names)}
    return Paths.from_draws(frames, kind="innovations", units=dict(shocks.units), weights=shocks.weights[order],
                            source="client draw, reordered")


def paired(a: Paths, b: Paths, period: Any, columns: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Two models' results lined up by draw ID (``a``'s order) at one period.

    ``columns``: {column: ("a" or "b", series)}. Adds the weight and the joint status, ``"failed"`` when the draw
    failed in either model."""
    b = b.select(draws=list(a.draw_ids))  # by label: b's own order does not matter
    at = a.index.get_loc(pd.Period(period, freq=a.index.freqstr))
    out = {col: (a if side == "a" else b).frame(name).iloc[at].to_numpy() for col, (side, name) in columns.items()}
    failed = [x == "failed" or y == "failed" for x, y in zip(a.status, b.status)]
    out["weight"] = a.weights if a.weights is not None else np.full(a.draws, 1 / a.draws)
    out["status"] = ["failed" if f else "ok" for f in failed]
    return pd.DataFrame(out, index=pd.Index(a.draw_ids, name="draw"))


def weighted_correlation(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """The correlation of ``x`` and ``y`` with weights ``w`` (scaled to sum to one)."""
    w = w / w.sum()
    dx, dy = x - w @ x, y - w @ y
    return float((w @ (dx * dy)) / np.sqrt((w @ dx**2) * (w @ dy**2)))


def run(data: Dataset, shocks: Paths, period: str = "2011Q4") -> dict[str, Any]:
    """Solve both models with the same innovations (the fiscal block's reordered) and pair their results by ID."""
    macro = macro_model().solve(data, SPAN, innovations=shocks)
    fiscal = fiscal_model().solve(data, SPAN, innovations=reordered(shocks))
    a, b = macro.simulation.to_paths("variables"), fiscal.simulation.to_paths("variables")
    table = paired(a, b, period, {"macro y": ("a", "y"), "fiscal y": ("b", "y"), "fiscal d": ("b", "d")})
    ok = table[table["status"] == "ok"]
    from pymetrix import joint_tail_frequencies

    tails = joint_tail_frequencies(ok[["macro y", "fiscal y"]], levels={"macro y": 0.2, "fiscal y": 0.2},
                                   side="below", weights=(ok["weight"] / ok["weight"].sum()).to_numpy())
    w = ok["weight"].to_numpy()
    return {"macro": macro, "fiscal": fiscal, "table": table, "tails": tails,
            "correlation": weighted_correlation(ok["macro y"].to_numpy(), ok["fiscal y"].to_numpy(), w),
            "correlation d": weighted_correlation(ok["macro y"].to_numpy(), ok["fiscal d"].to_numpy(), w)}


if __name__ == "__main__":
    data = synthetic_data()
    shocks, *_ = labelled_innovations()
    out = run(data, shocks)
    print(out["table"].head(8))
    print("failed in the macro block:", out["macro"].simulation.failed)
    print(f"weighted correlation of macro y and fiscal y, 2011Q4: {out['correlation']:.4f}")
    print(f"weighted correlation of macro y and fiscal d, 2011Q4: {out['correlation d']:.4f}")
    print(out["tails"].summary())
