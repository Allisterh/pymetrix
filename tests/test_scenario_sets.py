"""Scenario sets (``pymetrix.scenario_sets``): the tables a policy brief shows, worked out by hand on paths written
here. Each scenario's paths are a frame of four quarters; the deviations, the impact at each ``at``, the loss with a
discount and desired values, the summary, the labels and the errors are checked against the numbers below."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.scenario_sets import ScenarioSet, compare_solutions, scenarios

PERIODS = pd.period_range("2025Q1", periods=4, freq="Q")


def _sol(y, pi):
    return SimpleNamespace(frame=pd.DataFrame({"y": y, "pi": pi}, index=PERIODS))


BASE = _sol([100.0, 101.0, 102.0, 103.0], [2.0, 2.0, 2.0, 2.0])
TIGHT = _sol([100.0, 100.0, 101.0, 102.0], [2.0, 1.5, 1.0, 1.5])  # y less by 0, 1, 1, 1; pi by 0, -.5, -1, -.5
LOOSE = _sol([101.0, 103.0, 102.0, 103.0], [2.5, 3.0, 2.0, 2.0])  # y more by 1, 2, 0, 0; pi by .5, 1, 0, 0


@pytest.fixture
def three():
    return compare_solutions(tight=TIGHT, baseline=BASE, loose=LOOSE)


def test_the_baseline_and_the_deviations(three):
    assert three.baseline == "baseline" and three.names == ["tight", "baseline", "loose"]
    assert three.alternatives == ["tight", "loose"] and three.variables == ["y", "pi"]
    dev = three.deviations("y")
    assert list(dev.columns) == ["tight", "loose"]
    np.testing.assert_allclose(dev["tight"], [0, -1, -1, -1])
    np.testing.assert_allclose(dev["loose"], [1, 2, 0, 0])
    np.testing.assert_allclose(three.deviations("y", percent=True)["loose"], [1, 200 / 101, 0, 0])
    np.testing.assert_allclose(three.difference("loose").to_frame()["pi"], [0.5, 1, 0, 0])
    np.testing.assert_allclose(three.difference("loose", "tight").to_frame()["y"], [1, 3, 1, 1])
    assert three.with_baseline("tight").deviations("y").columns.tolist() == ["baseline", "loose"]
    assert list(three.frame("pi").columns) == ["tight", "baseline", "loose"]


@pytest.mark.parametrize("at, tight, loose, words", [
    ("average", [-0.75, -0.5], [0.75, 0.375], "on average"),
    ("end", [-1, -0.5], [0, 0], "at the end"),
    ("peak", [-1, -1], [2, 1], "at the largest departure"),  # the largest departure, with its sign
    ("2025Q2", [-1, -0.5], [2, 1], "in 2025Q2"),
])
def test_impact(three, at, tight, loose, words):
    table = three.impact(["y", "pi"], at=at)
    frame = table.to_frame()
    np.testing.assert_allclose(frame.loc["tight", ["y", "pi"]].to_numpy(float), tight)
    np.testing.assert_allclose(frame.loc["loose", ["y", "pi"]].to_numpy(float), loose)
    assert words in table.title and "less baseline" in table.title


def test_impact_refuses_what_it_cannot_compare(three):
    with pytest.raises(NotFoundError, match="no period '2030Q1' among those solved"):
        three.impact("y", at="2030Q1")
    alone = compare_solutions(baseline=BASE, other=None)
    with pytest.raises(SpecificationError, match="nothing to compare"):
        alone.impact("y")


def test_the_loss_by_hand(three):
    ranked = three.with_loss({"pi": 1.0, "y": 0.5}, desired={"pi": 2.0, "y": 101.0}, discount=0.5)
    w = 0.5 ** np.arange(4)

    def loss(sol):
        f = sol.frame
        return float(np.sum(w * (f["pi"] - 2) ** 2) + 0.5 * np.sum(w * (f["y"] - 101) ** 2))

    frame = ranked.losses().to_frame()
    for name, sol in (("tight", TIGHT), ("baseline", BASE), ("loose", LOOSE)):
        assert frame.loc[name, "loss"] == pytest.approx(loss(sol), rel=1e-12)
        assert frame.loc[name, "less baseline"] == pytest.approx(loss(sol) - loss(BASE), rel=1e-12, abs=1e-12)
    # tight: pi gaps 0, -.5, -1, -.5 weighted 1, .5, .25, .125 -> .125 + .25 + .03125; y gaps -1, -1, 0, 1 -> 1 + .5 + .125, halved
    assert frame.loc["tight", "pi"] == pytest.approx(0.40625) and frame.loc["tight", "y"] == pytest.approx(0.8125)
    assert "discounted by 0.5 a period" in ranked.losses().title
    summary = ranked.summary().to_frame().set_index("scenario")
    assert summary.loc["baseline", "role"] == "baseline" and summary.loc["loose", "loss"] == pytest.approx(loss(LOOSE))


@pytest.mark.parametrize("loss, desired, discount, error, words", [
    ({}, None, 1.0, SpecificationError, "give the loss's weights"),
    ({"pi": -1}, None, 1.0, SpecificationError, "zero or more"),
    ({"pi": 1}, None, 0.0, SpecificationError, "above 0 and at most 1"),
    ({"pi": 1}, {"y": 1}, 1.0, SpecificationError, "desired values for y, which are not in the loss"),
    ({"u": 1}, None, 1.0, NotFoundError, "no variable u in the scenarios"),
])
def test_loss_settings_refused(three, loss, desired, discount, error, words):
    with pytest.raises(error, match=words):
        three.with_loss(loss, desired=desired, discount=discount)
    with pytest.raises(SpecificationError, match="set the loss first"):
        three.losses()


def test_showing_labels_and_the_chart(three):
    shown = three.showing("pi", labels={"tight": "Tighter policy"})
    figure = shown.plot()
    assert [p.title for p in figure.panels] == ["pi"]
    assert [line.label for line in figure.panels[0].layers] == ["baseline", "Tighter policy", "loose"]  # the baseline first
    dev = three.plot(["y", "pi"], deviations=True)
    assert dev.title == "Scenarios less baseline" and [p.title for p in dev.panels] == ["y less baseline", "pi less baseline"]
    with pytest.raises(NotFoundError, match="no 'u' in the scenarios' paths"):
        three.showing("u")
    with pytest.raises(NotFoundError, match="no scenario 'other' to label"):
        three.showing("y", labels={"other": "x"})
    with pytest.raises(NotFoundError, match="no variable 'u' in scenario"):
        three.frame("u")
    with pytest.raises(NotFoundError, match="no scenario 'nope' to use as the baseline"):
        ScenarioSet({"a": BASE}, baseline="nope")


class _Model:
    """A source whose solve fails for one scenario."""

    def solve(self, data, span, scenario):
        if scenario == "bad":
            raise ValueError("did not converge")
        return _sol([100.0 + scenario] * 4, [2.0] * 4)


def test_scenarios_keep_a_failure_and_solve_the_rest():
    s = scenarios(_Model(), {"baseline": 0.0, "up": 1.0, "bad": "bad"}, ("2025Q1", "2025Q4"))
    assert s.errors == {"baseline": None, "up": None, "bad": "ValueError: did not converge"}
    assert s.alternatives == ["up"] and s.deviations("y")["up"].tolist() == [1.0] * 4
    with pytest.raises(SpecificationError, match="the scenario 'bad' failed: ValueError: did not converge"):
        s["bad"]
    assert s.summary().to_frame().set_index("scenario").loc["bad", "status"] == "ValueError: did not converge"
    with pytest.raises(SpecificationError, match="give each scenario its own name"):
        scenarios(_Model(), [SimpleNamespace(name="a"), SimpleNamespace(name="a")], ("2025Q1", "2025Q4"))
    with pytest.raises(SpecificationError, match="give the scenarios to compare"):
        scenarios(_Model(), {}, ("2025Q1", "2025Q4"))
    with pytest.raises(SpecificationError, match="at least two solutions"):
        compare_solutions(baseline=BASE)


def test_runs_that_cannot_go_to_other_processes_say_why():
    class Local(_Model):  # defined in a function: pickle cannot send it
        pass

    with pytest.raises(SpecificationError, match="cannot be sent to other processes"):
        scenarios(Local(), {"baseline": 0.0, "up": 1.0}, ("2025Q1", "2025Q4"), workers=2)
