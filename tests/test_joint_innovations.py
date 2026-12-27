"""Joint replay across models (issue #24, as revised): one labelled set of innovations, with explicit periods, shock
names, draw IDs and weights, given to two different models (examples/joint_innovations.py).

- The second model gets the innovations rebuilt with draws, periods and shocks in another order: every draw's results
  equal a reference worked out by hand from the raw shocks, by label, in both models.
- A draw that fails in the first model keeps its ID and place with status ``"failed"``; no other draw moves; handed on
  as that model's realised innovations, it stays failed in the second model too.
- Cross-model statistics (weighted correlation, joint tail frequencies) equal those from the hand-aligned reference.
- A shared seed does not pair draws across models: two models drawing from the same seed get the same IDs but
  different innovations. Supplied innovations are needed.
- When no draw can be solved, the ModelError carries the registry code ``draws_failed``."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Equation, Model, joint_tail_frequencies
from pymetrix.errors import MODEL_ERROR_CODES, ModelError, SpecificationError
from pymetrix.paths import Paths

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="module")
def ex():
    spec = importlib.util.spec_from_file_location("joint_innovations", EXAMPLES / "joint_innovations.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["joint_innovations"] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop("joint_innovations", None)


@pytest.fixture(scope="module")
def solved(ex):
    data = ex.synthetic_data()
    shocks, e, ids, w = ex.labelled_innovations()
    return data, shocks, e, ids, w, ex.run(data, shocks)


def _by_hand(ex, data: Dataset, e: np.ndarray) -> dict[str, np.ndarray]:
    """Both models' paths worked out from the raw shocks (draws x periods x [y, g]), in the raw draws' order."""
    f = data.frame
    x = f.loc[ex.PERIODS, "x"].to_numpy()
    start = ex.PERIODS[0] - 1
    D, T = e.shape[0], len(ex.PERIODS)
    out = {k: np.empty((D, T)) for k in ("macro y", "g", "fiscal y", "fiscal d")}
    for i in range(D):
        ya, g, yb, d = (float(f.loc[start, n]) for n in ("y", "g", "y", "d"))
        for t in range(T):
            g = 0.5 * g + e[i, t, 1]
            ya = 0.6 * ya + 0.3 * g + x[t] + e[i, t, 0]
            yb = 0.8 * yb + x[t] + e[i, t, 0]
            d = 0.9 * d + g - 0.5 * yb
            out["macro y"][i, t], out["g"][i, t], out["fiscal y"][i, t], out["fiscal d"][i, t] = ya, g, yb, d
    return out


def test_one_labelled_set_of_innovations_pairs_two_models_by_label(ex, solved):
    data, shocks, e, ids, w, out = solved
    assert shocks.draw_ids == tuple(ids) and shocks.names == ("y", "g") and shocks.kind == "innovations"
    assert shocks.index[0] == ex.PERIODS[0] and len(shocks.index) > len(ex.PERIODS)  # longer than the span
    moved = ex.reordered(shocks)
    assert moved.draw_ids != shocks.draw_ids and moved.names == ("g", "y") and sorted(moved.draw_ids) == sorted(ids)
    macro, fiscal = out["macro"].simulation, out["fiscal"].simulation
    assert macro.draw_ids == tuple(ids) and fiscal.draw_ids == moved.draw_ids  # each in the order it was given
    ref = _by_hand(ex, data, e)
    a, b = macro.to_paths("variables"), fiscal.to_paths("variables")
    for k, i in enumerate(ids):
        if i == ex.FAILING:
            continue
        np.testing.assert_allclose(a.frame("y")[i].to_numpy(), ref["macro y"][k], atol=1e-9)
        np.testing.assert_allclose(b.frame("y")[i].to_numpy(), ref["fiscal y"][k], atol=1e-9)
        np.testing.assert_allclose(b.frame("d")[i].to_numpy(), ref["fiscal d"][k], atol=1e-9)
        np.testing.assert_allclose(b.frame("g")[i].to_numpy(), ref["g"][k], atol=1e-9)
    # the weights travel with their draws, the units with their shocks; the provenance gives the periods used
    weight = dict(zip(fiscal.draw_ids, fiscal.weights))
    assert all(weight[i] == pytest.approx(wk, rel=1e-15) for i, wk in zip(ids, w))
    assert fiscal.to_paths().units == {"y": "percent", "g": "percent of GDP"}
    assert macro.info["innovations"]["periods used"] == "2010Q1 to 2011Q4"
    # solved with the innovations in their own order, the fiscal block gives the same draws, by label
    direct = ex.fiscal_model().solve(data, ex.SPAN, innovations=shocks).simulation.to_paths("variables")
    diff = direct.difference(b)
    assert diff.draw_ids == shocks.draw_ids
    np.testing.assert_allclose(diff.values, 0.0, atol=1e-12)


def test_a_draw_failed_in_one_model_keeps_its_id_and_no_pairing_moves(ex, solved):
    data, shocks, e, ids, w, out = solved
    macro, fiscal = out["macro"].simulation, out["fiscal"].simulation
    k = ids.index(ex.FAILING)
    assert macro.failed == (ex.FAILING,) and macro.status[k] == "failed" and np.all(np.isnan(macro.values[k]))
    assert macro.status.count("ok") == len(ids) - 1 and not fiscal.failed  # the fiscal block can solve it
    table = out["table"]
    assert list(table.index) == ids and table.loc[ex.FAILING, "status"] == "failed"
    assert (table.drop(ex.FAILING)["status"] == "ok").all()
    ref = _by_hand(ex, data, e)
    keep = [j for j in range(len(ids)) if j != k]
    np.testing.assert_allclose(table.drop(ex.FAILING)["macro y"].to_numpy(), ref["macro y"][keep, -1], atol=1e-9)
    np.testing.assert_allclose(table.drop(ex.FAILING)["fiscal y"].to_numpy(), ref["fiscal y"][keep, -1], atol=1e-9)
    # handed on as the macro block's realised innovations, through a long table in another order, it stays failed
    long = macro.to_paths().to_frame()
    shuffled = long.sample(frac=1.0, random_state=5)
    handed = Paths.from_frame(shuffled, kind="innovations")
    assert handed.failed == (ex.FAILING,) and sorted(handed.draw_ids) == sorted(ids)
    again = ex.fiscal_model().solve(data, ex.SPAN, innovations=handed).simulation
    assert again.failed == (ex.FAILING,) and np.all(np.isnan(again.values[again.draw_ids.index(ex.FAILING)]))
    assert again.info["innovations"]["failed before"] == 1 and again.info["failed"] == 1
    paths = again.to_paths("variables")
    for j in keep:
        np.testing.assert_allclose(paths.frame("y")[ids[j]].to_numpy(), ref["fiscal y"][j], atol=1e-9)
    # a failed draw handed on without values (a CSV that left them blank) is still taken, and still failed
    blank = long.copy()
    blank.loc[blank["draw"] == ex.FAILING, "value"] = np.nan
    still = ex.fiscal_model().solve(data, ex.SPAN, innovations=Paths.from_frame(blank, kind="innovations"))
    assert still.simulation.failed == (ex.FAILING,)


def test_cross_model_statistics_equal_the_hand_aligned_reference(ex, solved):
    data, shocks, e, ids, w, out = solved
    ref = _by_hand(ex, data, e)
    keep = np.array([i != ex.FAILING for i in ids])
    a, b, d, wk = ref["macro y"][keep, -1], ref["fiscal y"][keep, -1], ref["fiscal d"][keep, -1], w[keep] / w[keep].sum()

    def corr(x, y):
        mx, my = wk @ x, wk @ y
        return (wk @ ((x - mx) * (y - my))) / np.sqrt((wk @ (x - mx) ** 2) * (wk @ (y - my) ** 2))

    assert out["correlation"] == pytest.approx(corr(a, b), abs=1e-12)
    assert out["correlation d"] == pytest.approx(corr(a, d), abs=1e-12)
    assert out["correlation"] > 0.8  # the same shocks drive both outputs: paired draws move together
    # joint tail frequencies: the same thresholds, the weighted share of draws below both
    tails = out["tails"]
    ta, tb = tails.marginal.loc["macro y", "threshold"], tails.marginal.loc["fiscal y", "threshold"]
    assert tails.joint == pytest.approx(float(wk @ ((a < ta) & (b < tb))), abs=1e-12)
    assert tails.draws == len(ids) - 1 and set(tails.draw_ids) == set(np.array(ids)[keep])
    hand = joint_tail_frequencies(pd.DataFrame({"macro y": a, "fiscal y": b}, index=np.array(ids)[keep]),
                                  {"macro y": ta, "fiscal y": tb}, weights=wk)
    assert hand.joint == pytest.approx(tails.joint, abs=1e-12)
    # pairing by position instead of label (the fiscal block's draws in the order it was given them) loses it
    moved = out["fiscal"].simulation.to_paths("variables")
    wrong = moved.frame("y").iloc[-1].to_numpy()
    by_position = np.array([wrong[j] for j in range(len(ids))])[keep]
    assert abs(corr(a, by_position)) < 0.5


def test_paired_lines_up_two_paths_by_draw_id():
    idx = pd.period_range("2020Q1", periods=3, freq="Q")
    later = pd.period_range("2020Q2", periods=3, freq="Q")  # the other model's span may differ
    a = Paths.from_draws({"y": pd.DataFrame([[1.0, 2, 3], [4, 5, 6], [7, 8, 9]], index=["p", "q", "r"], columns=idx)},
                         status=["ok", "failed", "ok"], weights=[0.5, 0.3, 0.2])
    b = Paths.from_draws({"y": pd.DataFrame([[70.0, 80, 90], [10, 20, 30], [40, 50, 60]], index=["r", "p", "q"],
                                            columns=later),
                          "d": pd.DataFrame([[-7.0, -8, -9], [-1, -2, -3], [-4, -5, -6]], index=["r", "p", "q"],
                                            columns=later)})
    table = a.paired(b, "2020Q3", names={"a y": "y"}, other_names={"b y": "y", "b d": "d"})
    assert list(table.index) == ["p", "q", "r"] and table.index.name == "draw"
    assert list(table.columns) == ["a y", "b y", "b d", "weight", "status"]
    np.testing.assert_array_equal(table["a y"].to_numpy(), [3.0, np.nan, 9.0])  # q failed in a: missing on both sides
    np.testing.assert_array_equal(table["b y"].to_numpy(), [20.0, np.nan, 80.0])
    np.testing.assert_array_equal(table["b d"].to_numpy(), [-2.0, np.nan, -8.0])
    np.testing.assert_allclose(table["weight"].to_numpy(), [0.5, 0.3, 0.2])
    assert list(table["status"]) == ["ok", "failed", "ok"]
    # a list of series, and equal weights when neither side has any
    plain = b.paired(b.select(names=["d"]), "2020Q2", names=["y"])
    assert list(plain.columns) == ["y", "d", "weight", "status"] and list(plain.index) == ["r", "p", "q"]
    np.testing.assert_allclose(plain["weight"].to_numpy(), 1 / 3)
    with pytest.raises(SpecificationError, match="name them apart"):
        a.paired(b, "2020Q3")
    with pytest.raises(SpecificationError, match="2020Q1 is not among them"):
        a.paired(b, "2020Q1", other_names={"b y": "y"})
    with pytest.raises(SpecificationError, match="do not hold"):
        a.paired(b, "2020Q3", other_names=["x"])
    with pytest.raises(SpecificationError, match="only here p"):
        a.paired(b.select(draws=["q", "r"]), "2020Q3", other_names={"b y": "y"})
    with pytest.raises(SpecificationError, match="weight their draws differently"):
        other = Paths.from_draws({"y": pd.DataFrame(np.ones((3, 3)), index=["p", "q", "r"], columns=later)},
                                 weights=[0.2, 0.3, 0.5])
        a.paired(other, "2020Q3", other_names={"b y": "y"})


def test_a_shared_seed_does_not_pair_draws_across_models(ex):
    data = ex.synthetic_data()
    fit = data.select(span=("2000Q1", "2009Q4"))
    macro = Model([Equation("y ~ y[-1] + g + x").fit(fit), Equation("g ~ g[-1]").fit(fit), Equation("q = log(5 + y)")])
    fiscal = Model([Equation("y ~ y[-1] + x").fit(fit), Equation("g ~ g[-1]").fit(fit),
                    Equation("d ~ d[-1] + g + y").fit(fit)])
    a = macro.solve(data, ex.SPAN, draws=200, seed=5).simulation.to_paths()
    b = fiscal.solve(data, ex.SPAN, draws=200, seed=5).simulation.to_paths()
    assert a.draw_ids == b.draw_ids  # the same IDs ...
    ya, yb = a.frame("y").T.to_numpy(), b.frame("y").T.to_numpy()
    r = np.corrcoef(ya.ravel(), yb.ravel())[0, 1]
    assert abs(r) < 0.2 and np.max(np.abs(ya - yb)) > 0.1  # ... but not the same shocks: the draws are not paired
    # supplied, the macro block's shocks are the fiscal block's, draw by draw
    given = fiscal.solve(data, ex.SPAN, innovations=a.select(names=["y", "g"])).simulation.to_paths()
    np.testing.assert_array_equal(given.frame("y").to_numpy(), a.frame("y").to_numpy())
    assert given.draw_ids == a.draw_ids


def test_no_draw_solved_carries_the_registry_code(ex):
    data = ex.synthetic_data()
    bad = Paths.from_draws({"y": np.full((3, len(ex.PERIODS)), -100.0)}, ex.PERIODS, kind="innovations",
                           draw_ids=["a", "b", "c"])
    with pytest.raises(ModelError) as info:
        ex.macro_model().solve(data, ex.SPAN, innovations=bad)
    assert info.value.code == "draws_failed" and info.value.code in MODEL_ERROR_CODES
    assert info.value.details == {"draws": 3, "failed": 3, "draw_ids": ["a", "b", "c"], "innovations": True}
