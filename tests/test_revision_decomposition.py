"""Forecast revisions split by grouped counterfactual reruns (GitHub #31): known contributions of an additive model in
any order, order dependence with an interaction (both orders closing to the same endpoint), incompatible outputs,
unreproduced endpoints and infeasible or failed mixtures flagged and never counted as zero, and matched draws."""

import numpy as np
import pandas as pd
import pytest

from pymetrix.revision_decomposition import RevisionDecomposition, decompose_revision

PERIODS = pd.period_range("2025Q1", periods=3, freq="Q")
BEFORE = {"x": 1.0, "y": 2.0, "z": 0.5, "note": "round 1"}
AFTER = {"x": 1.5, "y": 1.0, "z": 0.5, "note": "round 2"}


def additive(inputs):
    path = 2.0 * inputs["x"] - 3.0 * inputs["y"] + 4.0 * inputs["z"] + np.arange(3.0)
    return pd.Series(path, index=PERIODS)


def interacting(inputs):
    return pd.Series(inputs["x"] * inputs["y"] * np.ones(3), index=PERIODS)


GROUPS = {"data": ["x"], "assumptions": ["y", "z"], "notes": ["note"]}


def test_an_additive_models_contributions_in_any_order():
    a = decompose_revision(BEFORE, AFTER, evaluate=additive, groups=GROUPS)
    b = decompose_revision(BEFORE, AFTER, evaluate=additive, groups=GROUPS, order=["notes", "assumptions", "data"])
    assert isinstance(a, RevisionDecomposition) and a.complete and a.order == ("data", "assumptions", "notes")
    # by hand: 2 x 0.5 from the data, -3 x (-1) from the assumptions, nothing from the notes
    for r in (a, b):
        np.testing.assert_allclose(r.contributions["data"], 1.0)
        np.testing.assert_allclose(r.contributions["assumptions"], 3.0)
        np.testing.assert_allclose(r.contributions["notes"], 0.0)
        np.testing.assert_allclose(r.residual, 0.0)
        np.testing.assert_allclose(r.change, 4.0)
        np.testing.assert_allclose(r.check()["gap"], 0.0, atol=1e-12)
    assert list(a.steps["status"]) == ["ok"] * 3 and a.steps["replaced"].iloc[-1] == "data, assumptions, notes"
    assert a.provenance.spec["changed"] == ["x", "y", "note"] and a.provenance.spec["order"] == ["data", "assumptions", "notes"]


def test_an_interaction_depends_on_the_order_and_both_orders_close():
    xy = decompose_revision(BEFORE, AFTER, evaluate=interacting, groups=GROUPS, order=["data", "assumptions", "notes"])
    yx = decompose_revision(BEFORE, AFTER, evaluate=interacting, groups=GROUPS, order=["assumptions", "data", "notes"])
    # x first: (1.5 - 1) x 2 = 1, then 1.5 x (1 - 2) = -1.5; y first: 1 x (1 - 2) = -1, then (1.5 - 1) x 1 = 0.5
    np.testing.assert_allclose(xy.contributions[["data", "assumptions"]].iloc[0], [1.0, -1.5])
    np.testing.assert_allclose(yx.contributions[["data", "assumptions"]].iloc[0], [0.5, -1.0])
    for r in (xy, yx):  # the same endpoint: 1.5 x 1 - 1 x 2 = -0.5, the residual included
        np.testing.assert_allclose(r.contributions.sum(axis=1) + r.residual, -0.5)
    free = decompose_revision(BEFORE, AFTER, evaluate=interacting, groups=GROUPS, shapley=True).shapley
    np.testing.assert_allclose(free.iloc[0][["data", "assumptions", "notes"]], [0.75, -1.25, 0.0])  # the two orders' average


def test_incompatible_outputs_and_unreproduced_endpoints_are_flagged():
    def shifting(inputs):  # the later assumptions move the forecast a quarter on, and change its units
        index = PERIODS + (1 if inputs["y"] == 1.0 else 0)
        out = pd.Series(np.ones(3), index=index)
        out.attrs["units"] = "percent" if inputs["y"] == 1.0 else "points"
        return out

    r = decompose_revision(BEFORE, AFTER, evaluate=shifting, groups=GROUPS)
    assert any("labels differ" in f for f in r.flags) and any("units" in f for f in r.flags) and not r.complete
    given = additive(AFTER) + 0.25  # the later forecast as published differs from its rerun
    u = decompose_revision(BEFORE, AFTER, evaluate=additive, groups=GROUPS, after_outputs=given)
    assert any("later forecast is not reproduced" in f for f in u.flags)
    np.testing.assert_allclose(u.residual, 0.25)
    np.testing.assert_allclose(u.check()["gap"], 0.0, atol=1e-12)


def test_infeasible_and_failed_mixtures_are_missing_not_zero():
    groups = {"x": ["x"], "y": ["y"], "z": ["z"], "note": ["note"]}
    after = {**AFTER, "z": 0.75}

    def feasible(inputs):  # new data with old assumptions is not a forecast anyone would make
        return "x without y" if inputs["x"] == 1.5 and inputs["y"] == 2.0 else True

    r = decompose_revision(BEFORE, after, evaluate=additive, groups=groups, feasible=feasible)
    assert list(r.failed["group"]) == ["x"] and r.failed["reason"].iloc[0] == "infeasible: x without y"
    assert r.contributions[["x", "y"]].isna().all().all()  # the failed step and the one after it: unknown, not zero
    np.testing.assert_allclose(r.contributions["z"], 1.0)
    joint = r.joint.set_index("output")["contribution"]
    assert set(r.joint["groups"]) == {"x, y"}
    np.testing.assert_allclose(joint.to_numpy(float), 1.0 + 3.0)  # x and y together
    np.testing.assert_allclose(r.check()["gap"], 0.0, atol=1e-12)

    def fragile(inputs):
        if inputs["note"] == "round 2" and inputs["x"] == 1.0:
            raise ValueError("no model for that")
        return additive(inputs)

    f = decompose_revision(BEFORE, AFTER, evaluate=fragile, groups=GROUPS, order=["notes", "data", "assumptions"])
    assert f.failed["reason"].iloc[0].startswith("failed: ValueError: no model for that")
    assert f.contributions[["notes", "data"]].isna().all().all() and not f.contributions["assumptions"].isna().any()


def test_inputs_and_groups_are_checked():
    with pytest.raises(Exception, match="in no group"):
        decompose_revision(BEFORE, AFTER, evaluate=additive, groups={"data": ["x"], "notes": ["note"]})
    with pytest.raises(Exception, match="several"):
        decompose_revision(BEFORE, AFTER, evaluate=additive, groups={"a": ["x", "y"], "b": ["y", "z", "note"]})
    with pytest.raises(Exception, match="neither forecast"):
        decompose_revision(BEFORE, AFTER, evaluate=additive, groups={**GROUPS, "more": ["w"]})
    with pytest.raises(Exception, match="order lists each group once"):
        decompose_revision(BEFORE, AFTER, evaluate=additive, groups=GROUPS, order=["data", "notes"])


def test_matched_draws_reproduce_and_cancel_noise():
    def simulated(inputs, seed=None):
        rng = np.random.default_rng(seed)
        draws = rng.normal(size=(2000, 3))
        return pd.Series(additive(inputs).to_numpy() + draws.mean(axis=0) * (1 + inputs["z"]), index=PERIODS)

    a = decompose_revision(BEFORE, AFTER, evaluate=simulated, groups=GROUPS, seed=11)
    b = decompose_revision(BEFORE, AFTER, evaluate=simulated, groups=GROUPS, seed=11)
    pd.testing.assert_frame_equal(a.contributions, b.contributions)
    # the same draws in every rerun: the noise cancels and the known contributions come back exactly
    np.testing.assert_allclose(a.contributions[["data", "assumptions"]].to_numpy(float), [[1.0, 3.0]] * 3, atol=1e-12)
    assert a.provenance.seed == 11 and "seed 11" in " ".join(a.summary().notes)


@pytest.mark.reference("decompose_revision", ref="hand calculation: the Shapley value needs every mixture of groups",
                       what="a Shapley decomposition with one infeasible mixture", tol="exact")
def test_an_infeasible_mixture_leaves_every_shapley_value_missing_and_named():
    """With three groups and the mixture {data, assumptions} infeasible, every group's Shapley average needs it (data
    and assumptions as the mixture with them, notes as the mixture without), so all three are missing, never a
    partial average; the result names the mixture. The ordered contributions along an order avoiding it are kept."""
    def feasible(inputs):  # the new data and the new assumptions together, with the old notes, is no forecast
        return "data and assumptions without the notes" if (inputs["x"], inputs["y"], inputs["note"]) == (1.5, 1.0, "round 1") else True

    r = decompose_revision(BEFORE, AFTER, evaluate=interacting, groups=GROUPS, feasible=feasible, shapley=True,
                           order=["notes", "data", "assumptions"])
    assert r.shapley.isna().all().all() and list(r.shapley.columns) == ["data", "assumptions", "notes"]
    assert r.provenance.method["shapley unavailable"] == [
        {"groups": ["assumptions", "data"], "reason": "infeasible: data and assumptions without the notes"}]
    flag = [f for f in r.flags if f.startswith("Shapley:")]
    assert len(flag) == 1 and "{assumptions, data}" in flag[0] and "data, assumptions, notes are missing" in flag[0]
    assert not r.complete and not len(r.failed)  # the order notes, data, assumptions never passes through it
    # by hand along that order: notes 0; data (1.5 - 1) x 2 = 1; assumptions 1.5 x (1 - 2) = -1.5
    np.testing.assert_allclose(r.contributions.iloc[0][["notes", "data", "assumptions"]], [0.0, 1.0, -1.5])
    np.testing.assert_allclose(r.check()["gap"], 0.0, atol=1e-12)
    # without the infeasible mixture, the same Shapley values as before
    free = decompose_revision(BEFORE, AFTER, evaluate=interacting, groups=GROUPS, shapley=True)
    assert "shapley unavailable" not in free.provenance.method and free.complete


def test_decompose_revision_is_at_the_top_level_with_its_tier():
    import pymetrix

    assert pymetrix.decompose_revision is decompose_revision and decompose_revision.maturity == "experimental"
