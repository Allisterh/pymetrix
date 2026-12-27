"""Reverse stress tests and bounded feedback (issue #32): the minimum-norm shocks reaching a threshold by hand, with a cap
on an instrument, unreachable thresholds told from numerical failures, several starts on a nonlinear outcome, an affine
contraction's fixed point, a diverging update stopped and marked, and the first round reproduced."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import iterate_feedback, reverse_stress
from pymetrix.errors import NotFoundError, SpecificationError


@pytest.mark.reference("reverse_stress", ref="hand calculation: min x^2 + y^2 subject to x + y = 2 is x = y = 1 (Lagrange); "
                       "with x at most 0.5, x = 0.5 and y = 1.5", what="minimum-norm shocks reaching a threshold, with a cap",
                       tol="1e-6")
def test_the_minimum_norm_solution_by_hand_and_with_a_cap():
    def outcome(s):
        return s["x"] + s["y"]

    rs = reverse_stress(outcome, threshold=2.0, instruments=["x", "y"], side="equal")
    assert rs.status == "found" and rs.reached
    assert rs.shocks.tolist() == pytest.approx([1.0, 1.0], abs=1e-6)
    assert rs.outcome == pytest.approx(2.0, abs=1e-8) and rs.severity == pytest.approx(2.0, abs=1e-6)
    assert rs.binding == () and rs.baseline_outcome == 0.0 and rs.change == pytest.approx(2.0)
    # "at least 2" has the same answer; a cap on x binds and moves the rest to y
    assert reverse_stress(outcome, threshold=2.0, instruments=["x", "y"], side="above").shocks.tolist() == pytest.approx([1, 1], abs=1e-6)
    capped = reverse_stress(outcome, threshold=2.0, instruments=["x", "y"], side="equal", bounds={"x": (None, 0.5)})
    assert capped.shocks.tolist() == pytest.approx([0.5, 1.5], abs=1e-6)
    assert capped.binding == (("x", "upper"),) and capped.to_frame().loc["x", "binding"] == "upper"
    # weights make a move dearer: min 4x^2 + y^2 subject to x + y = 2 is x = 0.4, y = 1.6
    weighted = reverse_stress(outcome, threshold=2.0, instruments=["x", "y"], side="equal", weights={"x": 4})
    assert weighted.shocks.tolist() == pytest.approx([0.4, 1.6], abs=1e-6)
    # Mahalanobis with an identity covariance is the norm; a severity, not a probability
    m = reverse_stress(outcome, threshold=2.0, instruments=["x", "y"], side="equal", metric="mahalanobis", covariance=np.eye(2))
    assert m.shocks.tolist() == pytest.approx([1.0, 1.0], abs=1e-6)
    assert "not a probability" in str(m.summary())
    assert rs.provenance.spec["threshold"] == 2.0 and rs.provenance.spec["metric"] == "norm"


def test_an_unreachable_threshold_is_told_from_a_numerical_failure():
    def bounded(s):
        return float(np.tanh(s["x"] + s["y"]))  # never below -1

    rs = reverse_stress(bounded, threshold=-2.0, instruments=["x", "y"], bounds={"x": (-5, 5), "y": (-5, 5)}, starts=3, seed=1)
    assert rs.status == "unreachable" and not rs.reached
    assert -1 < rs.outcome < -0.999  # the closest outcome found, near tanh(-10)
    assert any("closest outcome" in m for m in rs.messages)

    def broken(s):
        return float("nan")

    failed = reverse_stress(broken, threshold=-2.0, instruments=["x"], bounds={"x": (-1, 1)})
    assert failed.status == "failed" and any("could not tell" in m for m in failed.messages)


def test_several_starts_on_a_nonlinear_outcome_without_a_global_claim():
    def outcome(s):  # small only near x = 1 and near x = -3
        x = s["x"]
        return (x - 1) ** 2 * (x + 3) ** 2

    one = reverse_stress(outcome, threshold=0.25, instruments=["x"], starts=[{"x": -2.5}])
    # (x - 1)(x + 3) = -0.5 at x = -1 -+ sqrt(3.5): from -2.5 the local solution near -3, not the least severe one
    assert one.status == "found" and one.shocks["x"] == pytest.approx(-1 - np.sqrt(3.5), abs=1e-5)
    many = reverse_stress(outcome, threshold=0.25, instruments=["x"], starts=[{"x": -2.5}, {"x": 2.0}, {"x": -2.0}])
    table = many.starts_table
    assert table["reached"].all() and table["x"].round(4).nunique() == 2  # two local solutions
    assert many.shocks["x"] == pytest.approx(-1 + np.sqrt(3.5), abs=1e-5)  # the least severe of those found
    assert many.found_by == 1 and "not shown to be global" in str(many.summary())


@pytest.mark.reference("iterate_feedback", ref="closed form: the fixed point of x = A x + b is (I - A)^-1 b",
                       what="an affine contraction's fixed point; a diverging update", tol="1e-9")
def test_an_affine_contraction_and_a_diverging_update():
    A = np.array([[0.5, 0.2], [0.1, 0.3]])
    b = np.array([1.0, 2.0])
    fixed = np.linalg.solve(np.eye(2) - A, b)
    fb = iterate_feedback(lambda x: A @ x + b, np.zeros(2), tol=1e-12, max_iter=500)
    assert fb.converged and fb.status == "converged"
    assert fb.state == pytest.approx(fixed, abs=1e-9)
    assert fb.trace.iloc[0] == pytest.approx(2.0) and fb.trace.is_monotonic_decreasing
    damped = iterate_feedback(lambda x: A @ x + b, np.zeros(2), damping=0.5, tol=1e-12, max_iter=500)
    assert damped.state == pytest.approx(fixed, abs=1e-9) and damped.iterations > fb.iterations
    # a {name: value} state and a Series come back as they went in
    named = iterate_feedback(lambda s: {"a": 0.5 * s["a"] + 1}, {"a": 0.0}, tol=1e-12, max_iter=200)
    assert named.state["a"] == pytest.approx(2.0, abs=1e-9)
    series = iterate_feedback(lambda s: 0.5 * s + 1, pd.Series([0.0, 4.0], index=["p", "q"]), tol=1e-12, max_iter=200)
    assert list(series.state.index) == ["p", "q"] and series.state.tolist() == pytest.approx([2.0, 2.0])
    # x = 2x + 1 diverges: it stops at the limit, visibly unconverged
    bad = iterate_feedback(lambda x: 2 * x + 1, 0.0, max_iter=20)
    assert not bad.converged and bad.iterations == 20 and bad.status == "not converged"
    assert "diverges" in bad.message and bad.trace.is_monotonic_increasing
    assert bad.provenance.converged is False and "not converged" in str(bad.summary())


def test_disabling_feedback_gives_the_first_round_and_baseline_and_stress_share_conventions():
    A, b = 0.4, 1.0

    def step(x):
        return A * x + b

    first = iterate_feedback(step, 3.0, feedback=False)
    assert first.state == step(3.0) == first.first_round and first.status == "first round only"
    full = iterate_feedback(step, 3.0, tol=1e-12, max_iter=200)
    assert full.first_round == first.state and full.state == pytest.approx(b / (1 - A))

    # a loss with a second round: the shock's first-round loss, amplified by feedback to its fixed point
    def loss(shocks, feedback=True):
        first_round = -2.0 * shocks["gdp"]  # step(0): the loss before any feedback
        return iterate_feedback(lambda x: first_round + 0.5 * x, 0.0, feedback=feedback, tol=1e-12, max_iter=500).state

    with_fb = reverse_stress(loss, threshold=-4.0, instruments=["gdp"], side="below")
    without = reverse_stress(lambda s: loss(s, feedback=False), threshold=-4.0, instruments=["gdp"], side="below")
    # with feedback the loss is twice the first round's (-2g / (1 - 0.5)), so half the shock reaches the threshold
    assert with_fb.shocks["gdp"] == pytest.approx(1.0, abs=1e-5) and without.shocks["gdp"] == pytest.approx(2.0, abs=1e-5)
    # the baseline is evaluated with the same function as the stress
    assert with_fb.baseline_outcome == loss({"gdp": 0.0}) and with_fb.outcome == pytest.approx(loss(dict(with_fb.shocks)))


def test_bad_arguments_are_refused():
    def f(s):
        return s["x"]

    with pytest.raises(SpecificationError, match="side is one of"):
        reverse_stress(f, threshold=1, instruments=["x"], side="less")
    with pytest.raises(NotFoundError, match="'y'"):
        reverse_stress(f, threshold=1, instruments=["x"], bounds={"y": (0, 1)})
    with pytest.raises(SpecificationError, match="lower bound"):
        reverse_stress(f, threshold=1, instruments=["x"], bounds={"x": (2, 1)})
    with pytest.raises(SpecificationError, match="covariance"):
        reverse_stress(f, threshold=1, instruments=["x"], metric="mahalanobis")
    with pytest.raises(SpecificationError, match="outside the bounds"):
        reverse_stress(f, threshold=1, instruments=["x"], bounds={"x": (1, 2)})
    with pytest.raises(SpecificationError, match="damping"):
        iterate_feedback(lambda x: x, 0.0, damping=1.0)
    with pytest.raises(SpecificationError, match="returned 2 values"):
        iterate_feedback(lambda x: np.zeros(2), 0.0)


def test_the_calls_record_save_and_replay(tmp_path):
    from pymetrix.commands import Session, load_project, save_project

    s = Session()
    s.run_code("def outcome(shocks):\n    return shocks['x'] + shocks['y']")
    s.run_code("rs = reverse_stress(outcome, threshold=2.0, instruments=['x', 'y'], side='equal', bounds={'x': (None, 0.5)})")
    s.run_code("fb = iterate_feedback(lambda x: 0.5 * x + 1, 0.0, tol=1e-10, max_iter=100)")
    assert all(h.ok for h in s.history)
    # a function argument cannot be encoded, so each step is kept as its code, which replays
    assert "rs = reverse_stress(outcome, threshold=2.0" in s.script() and "fb = iterate_feedback(" in s.script()
    reopened = load_project(save_project(s, tmp_path / "stress.pymx"))
    assert reopened["rs"].shocks.tolist() == pytest.approx([0.5, 1.5], abs=1e-6)
    assert reopened["rs"].binding == (("x", "upper"),)
    assert reopened["fb"].state == pytest.approx(2.0)
