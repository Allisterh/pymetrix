"""Supplied innovations with stable draw IDs (issue #24): ``Model.solve(..., innovations=paths)`` and
``Solution.simulation.to_paths()``.

- Zero innovations recover the deterministic solution; a one-unit shock in a known linear model gives its analytical
  response (a backward-looking model's add factor, and a first-order solution's shock).
- Replayed innovations give the same draws with one and two workers, keeping the IDs, the innovations as given
  (their cross-series dependence) and the results.
- Two scenarios solved with the same innovations are compared draw by draw: a zero intervention gives zero paired
  effects, and in a linear model every draw's effect is the deterministic one.
- IDs survive selection, reconciliation and export; a failed draw stays identified, in its place, and the draws after
  it keep their pairing.
- Options that say how to draw innovations are refused with them; so are paths of values, unknown names, missing
  periods and equations the scenario fixes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Equation, Model, Scenario
from pymetrix.errors import SpecificationError
from pymetrix.models.solvers import FirstOrder
from pymetrix.paths import Paths

SPAN = ("2010Q1", "2011Q4")
PERIODS = pd.period_range(*SPAN, freq="Q")
A = 0.6  # y's own lag


def _data() -> Dataset:
    idx = pd.period_range("2000Q1", "2011Q4", freq="Q", name="time")
    rng = np.random.default_rng(4)
    x = rng.normal(size=len(idx))
    y, z = np.zeros(len(idx)), np.zeros(len(idx))
    for t in range(1, len(idx)):
        y[t] = A * y[t - 1] + x[t] + 0.3 * rng.normal()
        z[t] = 0.5 * z[t - 1] + 0.4 * y[t] + 0.3 * rng.normal()
    return Dataset.from_frame(pd.DataFrame({"y": y, "z": z, "x": x, "w": np.exp(y / 10) + 5}, index=idx))


def _linear() -> Model:
    """y = A y[-1] + x, z = 0.5 z[-1] + 0.4 y: known coefficients, so the responses are exact."""
    return Model([Equation(f"y = {A}*y[-1] + x"), Equation("z = 0.5*z[-1] + 0.4*y")])


def _innovations(draws: int = 6, seed: int = 1, ids: list[str] | None = None) -> Paths:
    """Correlated innovations for y and z, labelled draws."""
    rng = np.random.default_rng(seed)
    e = rng.multivariate_normal([0, 0], [[1.0, 0.8], [0.8, 1.0]], size=(draws, len(PERIODS)))
    rows = ids or [f"id-{k:03d}" for k in range(draws)]
    return Paths.from_draws({"y": pd.DataFrame(e[:, :, 0], index=rows, columns=PERIODS),
                             "z": pd.DataFrame(e[:, :, 1], index=rows, columns=PERIODS)},
                            kind="innovations", seed=seed, units={"y": "percent"})


# ---------------------------------------------------------------------------------------------
# zero innovations, one-unit responses


def test_zero_innovations_recover_the_deterministic_solution():
    data, model = _data(), _linear()
    zero = Paths.from_draws({"y": np.zeros((3, len(PERIODS)))}, PERIODS, kind="innovations")
    sol = model.solve(data, SPAN, innovations=zero)
    det = sol.solved().frame[["y", "z"]].to_numpy()
    sims = sol.simulation
    for k in range(3):
        np.testing.assert_allclose(sims.values[k][:, [sims.names.index("y"), sims.names.index("z")]], det, atol=1e-10)
    assert sims.draw_ids == ("draw 1", "draw 2", "draw 3") and sims.status == ("ok",) * 3


def test_a_one_unit_add_factor_gives_the_analytical_response():
    data, model = _data(), _linear()
    e = np.zeros((2, len(PERIODS)))
    e[1, 0] = 1.0  # draw 2: one unit added to y's equation in the first period
    sol = model.solve(data, SPAN, innovations=Paths.from_draws({"y": e}, PERIODS, kind="innovations"))
    effect = sol.simulation.to_paths("variables").select(draws=["draw 2"]).values[0] - sol.simulation.to_paths("variables").select(draws=["draw 1"]).values[0]
    h = np.arange(len(PERIODS))
    dy = A ** h
    dz = np.zeros(len(PERIODS))  # z_t = 0.5 z_{t-1} + 0.4 y_t
    for t in h:
        dz[t] = (0.5 * dz[t - 1] if t else 0.0) + 0.4 * dy[t]
    names = sol.simulation.names
    n = len(PERIODS)
    np.testing.assert_allclose(effect[names.index("y") * n:(names.index("y") + 1) * n], dy, atol=1e-10)
    np.testing.assert_allclose(effect[names.index("z") * n:(names.index("z") + 1) * n], dz, atol=1e-10)


def test_a_one_unit_shock_to_a_first_order_solution_gives_the_analytical_response():
    start = Dataset.from_frame(pd.DataFrame({"y": [0.0], "e": [0.0]}, index=pd.period_range("2024Q4", periods=1, freq="Q", name="time")))
    span = ("2025Q1", "2026Q4")
    periods = pd.period_range(*span, freq="Q")
    e = np.zeros((2, len(periods)))
    e[1, 0] = 1.0
    sol = Model([Equation("y = 0.9*y[-1] + e")]).solve(start, span, solver=FirstOrder(),
                                                       innovations=Paths.from_draws({"e": e}, periods, kind="innovations"))
    sims = sol.simulation
    y = sims["y"]
    np.testing.assert_allclose(y.iloc[:, 0].to_numpy(), sol.solved()["y"].to_numpy(), atol=1e-12)  # zero: the reference
    np.testing.assert_allclose((y.iloc[:, 1] - y.iloc[:, 0]).to_numpy(), 0.9 ** np.arange(len(periods)), atol=1e-12)
    back = sims.to_paths()
    assert back.kind == "innovations" and back.names == ("e",) and np.array_equal(back.values, e)


def test_first_order_draws_are_kept_and_replayed():
    start = Dataset.from_frame(pd.DataFrame({"y": [0.0], "e": [0.0]}, index=pd.period_range("2024Q4", periods=1, freq="Q", name="time")))
    model = Model([Equation("y = 0.9*y[-1] + e")])
    drawn = model.solve(start, ("2025Q1", "2026Q4"), solver=FirstOrder(), draws=50, shock_sd={"e": 1.0}, seed=7)
    again = model.solve(start, ("2025Q1", "2026Q4"), solver=FirstOrder(), innovations=drawn.simulation.to_paths())
    np.testing.assert_allclose(again.simulation.values, drawn.simulation.values, atol=1e-12)
    assert again.simulation.draw_ids == drawn.simulation.draw_ids == tuple(f"s7.{k + 1}" for k in range(50))


# ---------------------------------------------------------------------------------------------
# replay with one and several workers


def test_replay_with_one_and_two_workers_keeps_ids_dependence_and_results():
    data = _data()
    fy = Equation("y ~ y[-1] + x").fit(data.select(span=("2000Q1", "2009Q4")))
    fz = Equation("z ~ z[-1] + y").fit(data.select(span=("2000Q1", "2009Q4")))
    model = Model([fy, fz])
    drawn = model.solve(data, SPAN, draws=40, seed=11)
    shocks = drawn.simulation.to_paths()
    assert shocks.kind == "innovations" and set(shocks.names) == {"y", "z"}
    one = model.solve(data, SPAN, innovations=shocks)
    two = model.solve(data, SPAN, innovations=shocks, workers=2)
    for sol in (one, two):
        sims = sol.simulation
        assert sims.draw_ids == shocks.draw_ids == drawn.simulation.draw_ids
        np.testing.assert_allclose(sims.values, drawn.simulation.values, atol=1e-8)
        realised = sims.to_paths()
        np.testing.assert_array_equal(realised.values, shocks.values)  # the innovations as given: their dependence too
    assert two.simulation.info["workers"] == 2 and "workers" not in one.simulation.info
    e = shocks.values
    n = len(PERIODS)
    corr = np.corrcoef(e[:, :n].ravel(), e[:, n:].ravel())[0, 1]
    realised = two.simulation.to_paths().values
    assert np.isclose(np.corrcoef(realised[:, :n].ravel(), realised[:, n:].ravel())[0, 1], corr)


def test_innovations_built_elsewhere_replay_by_label_in_any_order():
    data, model = _data(), _linear()
    shocks = _innovations()
    sol = model.solve(data, SPAN, innovations=shocks)
    shuffled = shocks.select(draws=list(reversed(shocks.draw_ids)))
    other = model.solve(data, SPAN, innovations=shuffled)
    diff = other.simulation.to_paths("variables").difference(sol.simulation.to_paths("variables"))
    assert diff.draw_ids == shuffled.draw_ids
    np.testing.assert_allclose(diff.values, 0.0, atol=1e-10)
    assert sol.simulation.to_paths().units == {"y": "percent"}  # the units the innovations were given in


# ---------------------------------------------------------------------------------------------
# paired scenario comparison


def test_a_zero_intervention_gives_zero_paired_effects():
    data, model = _data(), _linear()
    shocks = _innovations(draws=8)
    base = model.solve(data, SPAN, innovations=shocks)
    same = model.solve(data, SPAN, scenario=Scenario(shift={"x": 0.0}, name="nothing"), innovations=shocks)
    effect = same.simulation.to_paths("variables").difference(base.simulation.to_paths("variables"))
    assert effect.draw_ids == shocks.draw_ids
    assert np.array_equal(effect.values, np.zeros_like(effect.values))


def test_a_linear_models_paired_effect_is_the_deterministic_one_in_every_draw():
    data, model = _data(), _linear()
    shocks = _innovations(draws=8)
    base = model.solve(data, SPAN, innovations=shocks)
    plan = model.solve(data, SPAN, scenario=Scenario(shift={"x": 1.0}, name="plan"), innovations=shocks)
    effect = plan.simulation.to_paths("variables").difference(base.simulation.to_paths("variables"))
    det = (plan.solved().frame[list(effect.names)] - base.solved().frame[list(effect.names)]).to_numpy().T.ravel()
    np.testing.assert_allclose(effect.values, np.broadcast_to(det, effect.values.shape), atol=1e-10)
    np.testing.assert_allclose(effect.point, det, atol=1e-10)


def test_paired_comparison_refuses_different_draw_ids():
    data, model = _data(), _linear()
    a = model.solve(data, SPAN, innovations=_innovations(ids=[f"a{k}" for k in range(6)]))
    b = model.solve(data, SPAN, innovations=_innovations(ids=[f"b{k}" for k in range(6)]))
    with pytest.raises(SpecificationError, match="paired by draw ID"):
        a.simulation.to_paths("variables").difference(b.simulation.to_paths("variables"))


def test_paired_comparison_over_different_spans_covers_the_periods_both_have():
    data, model = _data(), _linear()
    shocks = _innovations(draws=5)
    base = model.solve(data, SPAN, innovations=shocks).simulation.to_paths("variables")
    plan = model.solve(data, ("2010Q1", "2011Q2"), scenario=Scenario(shift={"x": 1.0}), innovations=shocks)
    short = plan.simulation.to_paths("variables")
    effect = short.difference(base)
    assert list(effect.index) == list(short.index) and effect.draw_ids == shocks.draw_ids
    assert any("Over the 6 periods both cover, 2010Q1 to 2011Q2" in n for n in effect.notes)
    same = short.difference(base.select(span=("2010Q1", "2011Q2")))  # the base cut to the plan's span by hand
    np.testing.assert_array_equal(effect.values, same.values)
    np.testing.assert_array_equal(effect.point, same.point)
    # the other way round, and with the series in another order: the shared periods, in this paths' order
    back = base.select(names=list(reversed(base.names))).difference(short)
    assert back.names == tuple(reversed(base.names)) and list(back.index) == list(short.index)
    np.testing.assert_allclose(back.frame("y").to_numpy(), -effect.frame("y").to_numpy(), atol=1e-12)
    # equal spans: no note
    assert not any(n.startswith("Over the") for n in base.difference(base).notes)
    with pytest.raises(SpecificationError, match="same series: only here z"):
        base.difference(base.select(names=["y"]))
    late = model.solve(data, ("2011Q3", "2011Q4"), innovations=shocks).simulation.to_paths("variables")
    with pytest.raises(SpecificationError, match="share no period"):
        short.difference(late)


# ---------------------------------------------------------------------------------------------
# IDs through selection, reconciliation and export; failed draws


def _fragile() -> Model:
    """w = 5 + x, then y = log(w): an innovation of -100 to w makes y undefined, so that draw fails."""
    return Model([Equation("w = 5 + x"), Equation("y = log(w)")])


def test_a_failed_draw_stays_identified_and_does_not_shift_the_pairing():
    data, model = _data(), _fragile()
    e = np.random.default_rng(2).normal(scale=0.1, size=(5, len(PERIODS)))
    e[2, 3] = -100.0  # draw "c" fails in its fourth period
    ids = list("abcde")
    shocks = Paths.from_draws({"w": pd.DataFrame(e, index=ids, columns=PERIODS)}, kind="innovations")
    sol = model.solve(data, SPAN, innovations=shocks)
    sims = sol.simulation
    assert sims.draw_ids == tuple(ids) and sims.status == ("ok", "ok", "failed", "ok", "ok") and sims.failed == ("c",)
    assert np.all(np.isnan(sims.values[2])) and np.all(np.isfinite(sims.values[[0, 1, 3, 4]]))
    values = sims.to_paths("variables")
    assert values.failed == ("c",) and "1 failed" in repr(values)
    # the draws after the failed one keep their own innovations: each is its own draw solved alone
    for k, i in ((3, "d"), (4, "e")):
        alone = model.solve(data, SPAN, innovations=shocks.select(draws=[i]))
        np.testing.assert_allclose(alone.simulation.values[0], sims.values[k], atol=1e-10)
    # replayed under another scenario, the failure stays with its ID
    other = model.solve(data, SPAN, scenario=Scenario(shift={"x": 0.0}), innovations=sims.to_paths())
    diff = other.simulation.to_paths("variables").difference(values)
    assert diff.failed == ("c",) and np.all(np.isnan(diff.select(draws="c").values))
    np.testing.assert_allclose(diff.select(status="ok").values, 0.0, atol=1e-12)
    assert values.select(status="ok").draw_ids == ("a", "b", "d", "e")
    assert np.isfinite(values.mean().to_numpy()).all()


def test_ids_survive_selection_reconciliation_and_export(tmp_path):
    from pymetrix import Constraints, reconcile_paths

    data, model = _data(), _fragile()
    e = np.random.default_rng(3).normal(scale=0.1, size=(4, len(PERIODS)))
    e[1, 0] = -100.0
    shocks = Paths.from_draws({"w": pd.DataFrame(e, index=["k1", "k2", "k3", "k4"], columns=PERIODS)}, kind="innovations")
    paths = model.solve(data, SPAN, innovations=shocks).simulation.to_paths("variables")
    picked = paths.select(draws=["k4", "k2", "k1"], names=["w", "y"], span=("2010Q2", "2011Q1"))
    assert picked.draw_ids == ("k4", "k2", "k1") and picked.status == ("ok", "failed", "ok")
    assert picked.frame("w").columns.tolist() == ["k4", "k2", "k1"]
    np.testing.assert_array_equal(picked.frame("w")["k4"].to_numpy(), paths.frame("w").loc[picked.index, "k4"].to_numpy())
    # reconciliation: each draw moved so that w = y + 4 holds; the failed draw left as it is
    frame = picked.mean()
    frame.index.name = "time"
    rule = Constraints.from_identities(Dataset.from_frame(frame), "w = y + 4")
    rec = reconcile_paths(picked, rule)
    assert rec.draw_ids == ("k4", "k2", "k1") and rec.status == ("ok", "failed", "ok")
    assert np.all(np.isnan(rec.select(draws="k2").values)) and rec.check() < 1e-8
    ok = rec.select(status="ok")
    np.testing.assert_allclose(ok.frame("w").to_numpy(), ok.frame("y").to_numpy() + 4, atol=1e-8)
    # export: long form to CSV and back
    out = tmp_path / "paths.csv"
    long = paths.to_frame()
    assert set(long.columns) == {"draw", "status", "series", "period", "value"}
    long.to_csv(out, index=False)
    back = Paths.from_frame(pd.read_csv(out), kind="values", freq="Q")
    assert back.draw_ids == paths.draw_ids and back.status == paths.status and back.names == paths.names
    np.testing.assert_array_equal(np.isnan(back.values), np.isnan(paths.values))
    np.testing.assert_allclose(back.values[np.isfinite(back.values)], paths.values[np.isfinite(paths.values)])
    again = Paths.from_frame(shocks.to_frame())  # kind and frequency kept in attrs
    assert again.kind == "innovations" and again.draw_ids == shocks.draw_ids


# ---------------------------------------------------------------------------------------------
# refusals


@pytest.mark.parametrize("option", [
    {"draws": 3}, {"seed": 5}, {"errors": "bootstrap"}, {"shock_sd": {"y": 1.0}}, {"coefficients": True},
    {"error_scale": {"2010Q1": 0.5}},
])
def test_options_that_draw_innovations_are_refused_with_them(option):
    data, model = _data(), _linear()
    name = next(iter(option))
    with pytest.raises(SpecificationError, match=f"leave out {name}"):
        model.solve(data, SPAN, innovations=_innovations(), **option)


def test_the_matching_number_of_draws_is_accepted():
    data, model = _data(), _linear()
    assert model.solve(data, SPAN, innovations=_innovations(draws=6), draws=6).simulation.values.shape[0] == 6


def test_paths_of_values_are_not_innovations():
    data, model = _data(), _linear()
    values = Paths.from_draws({"y": np.zeros((2, len(PERIODS)))}, PERIODS)
    with pytest.raises(SpecificationError, match="kind='innovations'"):
        model.solve(data, SPAN, innovations=values)


@pytest.mark.parametrize("make, match", [
    (lambda: Paths.from_draws({"q": np.zeros((2, 8))}, PERIODS, kind="innovations"), "not equations of the model"),
    (lambda: Paths.from_draws({"y": np.zeros((2, 4))}, PERIODS[:4], kind="innovations"), "no values for 2011Q1"),
    (lambda: Paths.from_draws({"y": np.full((2, 8), np.nan)}, PERIODS, kind="innovations"), "missing values"),
])
def test_bad_innovations_are_refused(make, match):
    data, model = _data(), _linear()
    with pytest.raises(SpecificationError, match=match):
        model.solve(data, SPAN, innovations=make())


def test_an_innovation_on_an_equation_the_scenario_fixes_is_refused():
    data, model = _data(), _linear()
    plan = Scenario(fix={"y": {"2010Q3": 1.0}}, partial=True)
    with pytest.raises(SpecificationError, match="imposes the values of y in 2010Q3"):
        model.solve(data, SPAN, scenario=plan, innovations=_innovations())
    # the other equation still takes its innovations under the same scenario
    only_z = _innovations().select(names=["z"])
    sol = model.solve(data, SPAN, scenario=plan, innovations=only_z)
    assert sol.simulation.error_names == ("z",)


def test_paths_validate_ids_and_status():
    with pytest.raises(SpecificationError, match="own ID"):
        Paths(np.zeros((2, 1)), ("y",), PERIODS[:1], np.zeros(1), draw_ids=("a", "a"))
    with pytest.raises(SpecificationError, match="'ok' or 'failed'"):
        Paths(np.zeros((2, 1)), ("y",), PERIODS[:1], np.zeros(1), status=("ok", "lost"))
    with pytest.raises(SpecificationError, match="kind is"):
        Paths(np.zeros((2, 1)), ("y",), PERIODS[:1], np.zeros(1), kind="levels")


def test_paths_and_simulations_pickled_before_ids_get_default_ones():
    from pymetrix.models.stochastic import Simulations

    p = Paths(np.zeros((2, 2)), ("y",), PERIODS[:2], np.zeros(2))
    old = Paths.__new__(Paths)
    old.__setstate__({k: v for k, v in p.__dict__.items() if k not in ("draw_ids", "status", "kind", "units")})
    assert old.draw_ids == ("draw 1", "draw 2") and old.kind == "values" and old.frame().columns.tolist() == ["draw 1", "draw 2"]
    s = Simulations(np.zeros((2, 2, 1)), ("y",), PERIODS[:2], {"seed": 4})
    sims = Simulations.__new__(Simulations)
    sims.__setstate__({k: v for k, v in s.__dict__.items() if k not in ("draw_ids", "status", "units", "centre")})
    assert sims.draw_ids == ("s4.1", "s4.2") and sims.status == ("ok", "ok")


def test_innovations_longer_than_the_span_use_its_periods_and_record_them():
    data, model = _data(), _linear()
    longer = pd.period_range("2009Q1", "2012Q4", freq="Q")
    e = np.random.default_rng(5).normal(size=(3, len(longer)))
    shocks = Paths.from_draws({"y": e}, longer, kind="innovations")
    sol = model.solve(data, SPAN, innovations=shocks)
    used = sol.simulation.info["innovations"]
    assert used["periods"] == "2009Q1 to 2012Q4" and used["periods used"] == "2010Q1 to 2011Q4"
    assert sol.provenance.method["stochastic"]["innovations"]["periods used"] == "2010Q1 to 2011Q4"
    np.testing.assert_array_equal(sol.simulation.to_paths().values, e[:, 4:12])


def test_an_explicit_default_seed_is_ignored():
    data, model = _data(), _linear()
    a = model.solve(data, SPAN, innovations=_innovations(), seed=0)
    b = model.solve(data, SPAN, innovations=_innovations())
    np.testing.assert_array_equal(a.simulation.values, b.simulation.values)


@pytest.mark.parametrize("option, match", [
    ({"regimes": "2010Q1..2011Q4: x=1"}, "known-date regimes"),
    ({"solver": "perfect"}, "perfect foresight"),
])
def test_regimes_and_perfect_foresight_are_refused_with_their_own_messages(option, match):
    from pymetrix.models.solvers import PerfectForesight

    data, model = _data(), _linear()
    if option.get("solver") == "perfect":
        option = {"solver": PerfectForesight()}
    with pytest.raises(SpecificationError, match=match):
        model.solve(data, SPAN, innovations=_innovations(), **option)


def test_a_model_solved_per_entity_is_refused_with_its_own_message():
    from pymetrix.models.innovations import check_options

    with pytest.raises(SpecificationError, match="per entity"):
        check_options(_innovations(), draws=None, seed=0, errors="normal", shock_sd=None, shock_corr=None,
                      coefficients=False, error_scale=None, regimes=None, over="country", solver=None)


# ---------------------------------------------------------------------------------------------
# a held target with supplied innovations (issue #24, 27 Dec)


def test_a_held_target_is_met_exactly_in_every_draw_with_ids_kept():
    data, model = _data(), _linear()
    shocks = _innovations(draws=10)
    plan = Scenario(hold={"y": 1.5}, free=["x"], name="hold y")
    sol = model.solve(data, SPAN, scenario=plan, innovations=shocks)
    sims = sol.simulation
    assert sims.draw_ids == shocks.draw_ids and sims.status == ("ok",) * 10
    np.testing.assert_allclose(sims["y"].to_numpy(), 1.5, atol=1e-9)  # the target, in every draw and period
    # the instrument absorbs y's innovation: x = 1.5 - A y[-1] - e_y, draw by draw
    e_y = shocks.frame("y").to_numpy()
    x = sims["x"].to_numpy()
    np.testing.assert_allclose(x[1:], 1.5 - A * 1.5 - e_y[1:], atol=1e-9)
    np.testing.assert_array_equal(sims.to_paths().values, shocks.values)  # the innovations as given


# ---------------------------------------------------------------------------------------------
# weights


def _weights(n: int, seed: int = 9) -> np.ndarray:
    w = np.random.default_rng(seed).uniform(0.2, 1.0, n)
    return w / w.sum()


def test_weights_are_checked():
    v, p = np.zeros((3, 1)), PERIODS[:1]
    for bad, match in (([0.5, 0.5], "a weight per draw"), ([0.5, 0.6, -0.1], "not negative"),
                       ([0.2, 0.2, 0.2], "sum to one"), ([np.nan, 0.5, 0.5], "finite")):
        with pytest.raises(SpecificationError, match=match):
            Paths(v, ("y",), p, np.zeros(1), weights=bad)


def test_weighted_mean_and_quantiles_and_equal_weights_change_nothing():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(400, len(PERIODS)))
    w = _weights(400)
    p = Paths.from_draws({"y": x}, PERIODS, weights=w)
    np.testing.assert_allclose(p.mean()["y"].to_numpy(), w @ x, atol=1e-12)
    # a weighted median: half the weight on each side
    med = p.quantiles([0.5])[0.5].to_numpy()
    for t in range(len(PERIODS)):
        below = w[x[:, t] < med[t]].sum()
        assert abs(below - 0.5) < 0.01
    equal = Paths.from_draws({"y": x}, PERIODS, weights=np.full(400, 1 / 400))
    plain = Paths.from_draws({"y": x}, PERIODS)
    np.testing.assert_allclose(equal.quantiles([0.05, 0.5, 0.95]).to_numpy(), plain.quantiles([0.05, 0.5, 0.95]).to_numpy(), atol=1e-12)
    np.testing.assert_allclose(equal.mean().to_numpy(), plain.mean().to_numpy(), atol=1e-12)


def test_weights_survive_selection_reconciliation_aggregation_export_and_replay():
    from pymetrix import Constraints, reconcile_paths

    data, model = _data(), _linear()
    w = _weights(6)
    shocks = Paths.from_draws({"y": _innovations().frame("y").T, "z": _innovations().frame("z").T},
                              kind="innovations", weights=w)
    assert shocks.draw_ids == _innovations().draw_ids
    sol = model.solve(data, SPAN, innovations=shocks)
    np.testing.assert_array_equal(sol.simulation.weights, w)
    back = sol.simulation.to_paths()
    np.testing.assert_array_equal(back.weights, w)
    values = sol.simulation.to_paths("variables")
    np.testing.assert_allclose(values.mean()["y"].to_numpy(), w @ sol.simulation["y"].to_numpy().T, atol=1e-10)
    np.testing.assert_allclose(sol.mean()["y"].to_numpy(), values.mean()["y"].to_numpy(), atol=1e-10)
    np.testing.assert_allclose(sol.quantiles([0.5])["y_q50"].to_numpy(), values.quantiles([0.5])[("y", 0.5)].to_numpy(), atol=1e-10)
    # selection: the kept weights scaled to one, the total they had noted
    picked = values.select(draws=list(values.draw_ids[:3]))
    np.testing.assert_allclose(picked.weights, w[:3] / w[:3].sum())
    assert any("their total was" in n for n in picked.notes)
    # reconciliation and aggregation keep them
    frame = values.mean()
    frame.index.name = "time"
    rec = reconcile_paths(values.select(names=["y", "z"]), Constraints.from_identities(Dataset.from_frame(frame[["y", "z"]]), "z = y"))
    np.testing.assert_array_equal(rec.weights, w)
    agg = values.select(names=["y"]).aggregate("Y", "sum")
    np.testing.assert_array_equal(agg.paths.weights, w)
    yearly = values.select(names=["y"], span=("2010Q1", "2010Q4")).frame("y").sum().to_numpy()
    assert agg.quantiles([0.5]).iloc[0, 0] == pytest.approx(
        float(Paths.from_draws({"y": yearly[:, None]}, PERIODS[:1], weights=w).quantiles([0.5]).iloc[0, 0]), abs=1e-10)
    # export: a weight column, read back
    again = Paths.from_frame(values.to_frame())
    np.testing.assert_allclose(again.weights, w)
    # paired comparison keeps the weights
    other = model.solve(data, SPAN, scenario=Scenario(shift={"x": 0.0}), innovations=back)
    diff = other.simulation.to_paths("variables").difference(values)
    np.testing.assert_array_equal(diff.weights, w)


# ---------------------------------------------------------------------------------------------
# failed draws in aggregation, and the draw_labels alias


def test_aggregation_leaves_failed_draws_out_and_counts_them_apart_from_missing_values():
    data, model = _data(), _fragile()
    e = np.random.default_rng(6).normal(scale=0.1, size=(5, len(PERIODS)))
    e[1, 2] = -100.0  # draw "b" fails
    shocks = Paths.from_draws({"w": pd.DataFrame(e, index=list("abcde"), columns=PERIODS)}, kind="innovations")
    paths = model.solve(data, SPAN, innovations=shocks).simulation.to_paths("variables")
    agg = paths.select(names=["y"]).aggregate("Y", "sum")
    assert agg.paths.draw_ids == tuple("abcde") and agg.paths.status[1] == "failed"
    cov = agg.coverage.set_index("period")
    assert (cov["draws failed"] == 1).all() and (cov["draws used"] == 4).all() and (cov["draws missing"] == 0).all()
    assert cov["weight used"].iloc[0] == pytest.approx(0.8)
    assert (cov["status"] == "complete").all()  # a failure is not a missing value
    ok = paths.select(names=["y"], status="ok")
    yearly = ok.frame("y").groupby(ok.index.year).sum()
    np.testing.assert_allclose(agg.quantiles([0.5]).iloc[:, 0].to_numpy(), yearly.median(axis=1).to_numpy(), atol=1e-10)
    np.testing.assert_allclose(agg.mean()["y"].to_numpy(), yearly.mean(axis=1).to_numpy(), atol=1e-10)
    assert any("1 draws failed" in n for n in agg.summary().notes)


def test_draw_labels_are_the_ids():
    p = Paths(np.zeros((2, 1)), ("y",), PERIODS[:1], np.zeros(1), draw_labels=(7, 8))
    assert p.draw_ids == ("7", "8") == p.draw_labels and p.labels == ["7", "8"]
    q = Paths(np.zeros((2, 1)), ("y",), PERIODS[:1], np.zeros(1), None, (), "", None, None, (), None, (), ("a", "b"))
    assert q.draw_ids == ("a", "b")  # by position, as before
    with pytest.raises(SpecificationError, match="give one of them"):
        Paths(np.zeros((2, 1)), ("y",), PERIODS[:1], np.zeros(1), draw_labels=("a", "b"), draw_ids=("c", "d"))
    with pytest.raises(TypeError):
        Paths(np.zeros((2, 1)), ("y",), PERIODS[:1], np.zeros(1), None, (), "", None, None, (), None, (), (), ("a", "b"))
