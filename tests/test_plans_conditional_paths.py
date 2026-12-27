"""Multi-target conditional paths on a first-order solution (issue #37): a small QPM-like model with a nonzero steady
state, solved from a dated state off it, under a free rule, imported inflation held alone, a reserve glide held alone
and both together, with named shocks.

Every path is checked against an independent calculation: the model's equations written out by hand in levels and
stacked over 300 quarters (perfect foresight, the steady state as the terminal condition), with the held values and
their free shocks added to the stacked system and solved by numpy. Failures are checked by their ``ModelError.code``
and ``details``, never by message text."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Equation, Model, Scenario
from _macro import missing  # noqa: E402 - stand-ins for the pymetrix-macro plugin's names (tests/_macro.py)
try:  # the DSGE layer, the pymetrix-macro plugin's (without it, the tests that use it skip: tests/_macro.py)
    from pymetrix import templates  # noqa: F401 - only to know the plugin is there
except (ImportError, LookupError):  # the plugin is not installed
    templates = missing("templates")
from pymetrix.errors import MODEL_ERROR_CODES, SpecificationError
from pymetrix.metadata import Role
from pymetrix.models import ModelError

V = ["y", "pi", "pim", "res", "i", "i4"]
SHOCKS = ["ey", "epi", "epim", "eres", "ei"]
STEADY = {"y": 0.0, "pi": 3.0, "pim": 3.0, "res": 10.0, "i": 5.0, "i4": 20.0}
START = {"y": 0.5, "pi": 4.0, "pim": 5.0, "res": 12.0, "i": 6.0, "i4": 24.0}  # 2024Q4, off the steady state
SPAN = ("2025Q1", "2029Q4")
T = 20
Q = [str(q) for q in pd.period_range("2025Q1", periods=T, freq="Q")]
IMPORTED = {0: 4.0, 1: 3.6, 2: 3.3, 3: 3.1}  # imported inflation brought down over 2025
GLIDE = {t: 12 - 0.5 * (t + 1) for t in range(6)}  # reserves glide from 12 to 9 by 2026Q2

EQUATIONS = [
    "y = 0.6*y[-1] + 0.2*y[+1] - 0.3*(i - pi[+1] - 2) + ey",
    "pi = 0.5*pi[-1] + 0.3*pi[+1] + 0.2*pim + 0.1*y + epi",
    "pim = 0.7*pim[-1] + 0.3*3 + epim",
    "res = 0.8*res[-1] + 0.2*10 + 0.5*(i - 5) + eres",
    "i = 0.7*i[-1] + 0.3*(5 + 1.5*(pi[+1] - 3) + 0.5*y) - 0.1*(res - 10) + ei",
    "i4 = 4*i",
]


@pytest.fixture(scope="module")
def model():
    labels = {"pim": "Imported inflation", "res": "Reserves", "epim": "Imported inflation shock"}
    return Model([Equation(e) for e in EQUATIONS], roles={s: Role.SHOCK for s in SHOCKS}, labels=labels)


@pytest.fixture(scope="module")
def sol(model):
    return model.linearize(model.steady_state(), shocks=SHOCKS).solve()


@pytest.fixture(scope="module")
def data():
    idx = pd.period_range("2023Q1", "2024Q4", freq="Q")
    frame = pd.DataFrame({v: [np.nan] * 7 + [START[v]] for v in V}, index=idx)
    return Dataset.from_frame(frame)


def _dated(path):
    return {Q[t]: v for t, v in path.items()}


def _stacked(holds=None, free=None, shocks=None, N=300):
    """The paths in levels over the span, and the free shocks in the held periods (in the order of ``holds``, then
    period), from the model written out by hand and stacked over N periods: x(-1) is START, x(N) the steady state."""
    holds, free, shocks = holds or {}, free or {}, shocks or {}
    nv = len(V)
    extra = [(v, t) for v in holds for t in holds[v]]
    n = N * nv + len(extra)
    A, b = np.zeros((n, n)), np.zeros(n)
    e = {s: np.zeros(N) for s in SHOCKS}
    for s, path in shocks.items():
        for t, value in path.items():
            e[s][t] = value

    for t in range(N):
        def term(row, v, lag, c):
            tt = t + lag
            if tt < 0:
                b[row] -= c * START[v]
            elif tt >= N:
                b[row] -= c * STEADY[v]
            else:
                A[row, tt * nv + V.index(v)] += c

        r = t * nv  # each equation as sum(c * x) = constant + shock
        for v, lag, c in (("y", 0, 1), ("y", -1, -0.6), ("y", 1, -0.2), ("i", 0, 0.3), ("pi", 1, -0.3)):
            term(r, v, lag, c)
        b[r] += 0.6 + e["ey"][t]
        for v, lag, c in (("pi", 0, 1), ("pi", -1, -0.5), ("pi", 1, -0.3), ("pim", 0, -0.2), ("y", 0, -0.1)):
            term(r + 1, v, lag, c)
        b[r + 1] += e["epi"][t]
        for v, lag, c in (("pim", 0, 1), ("pim", -1, -0.7)):
            term(r + 2, v, lag, c)
        b[r + 2] += 0.9 + e["epim"][t]
        for v, lag, c in (("res", 0, 1), ("res", -1, -0.8), ("i", 0, -0.5)):
            term(r + 3, v, lag, c)
        b[r + 3] += 2.0 - 2.5 + e["eres"][t]
        for v, lag, c in (("i", 0, 1), ("i", -1, -0.7), ("pi", 1, -0.45), ("y", 0, -0.15), ("res", 0, 0.1)):
            term(r + 4, v, lag, c)
        b[r + 4] += 1.5 - 1.35 + 1.0 + e["ei"][t]
        for v, lag, c in (("i4", 0, 1), ("i", 0, -4)):
            term(r + 5, v, lag, c)
    for c, (v, t) in enumerate(extra):  # the free shock enters its equation; the held value is a new equation
        A[t * nv + SHOCKS.index(free[v]), N * nv + c] = -1.0
        A[N * nv + c, t * nv + V.index(v)] = 1.0
        b[N * nv + c] = holds[v][t]
    z = np.linalg.solve(A, b)
    return z[:N * nv].reshape(N, nv)[:T], z[N * nv:]


def _paths(solution):
    return solution.frame.loc[Q[0]:Q[-1], V].to_numpy()


@pytest.mark.reference("FirstOrder", ref="the model stacked by hand in levels over 300 quarters, solved by numpy",
                       what="free, one-target and two-target paths from a dated state, and the implied shocks", tol="1e-10")
def test_free_and_conditional_paths_match_a_stacked_solve(sol, data):
    free = sol.solve(data, SPAN)
    np.testing.assert_allclose(_paths(free), _stacked()[0], atol=1e-10)
    for holds, pairs in (({"pim": IMPORTED}, {"pim": "epim"}), ({"res": GLIDE}, {"res": "eres"}),
                         ({"pim": IMPORTED, "res": GLIDE}, {"pim": "epim", "res": "eres"})):
        path = sol.solve(data, SPAN, Scenario(hold={v: _dated(p) for v, p in holds.items()}, free=list(pairs.values())))
        expected, shocks = _stacked(holds, pairs)
        np.testing.assert_allclose(_paths(path), expected, atol=1e-10)
        implied = [path[pairs[v]].loc[Q[t]] for v in holds for t in holds[v]]
        np.testing.assert_allclose(implied, shocks, atol=1e-10)
        for v, p in holds.items():  # residuals of the held values
            assert max(abs(path[v].loc[Q[t]] - value) for t, value in p.items()) < 1e-8
        conditioning = path.provenance.resolved["conditioning"]
        n = sum(len(p) for p in holds.values())
        assert conditioning["method"] == "exact pairing" and conditioning["rank"] == conditioning["n_conditions"] == n
        assert conditioning["redundant"] == conditioning["inconsistent"] == [] and conditioning["residual"] < 1e-8
        assert 1 <= conditioning["condition_number"] < 1e3
        assert path.provenance.resolved["start"]["origin"] == "data"
    assert "conditioning" not in free.provenance.resolved  # nothing held: nothing to diagnose


def test_zero_innovations_reproduce_the_unconditioned_path(sol, data):
    free = sol.solve(data, SPAN)
    zero = sol.solve(data, SPAN, Scenario(set=dict.fromkeys(SHOCKS, 0.0)))
    np.testing.assert_array_equal(_paths(zero), _paths(free))
    # holding a variable on its own free path needs no shock at all
    own = {t: free["pim"].loc[Q[t]] for t in range(4)}
    held = sol.solve(data, SPAN, Scenario(hold={"pim": _dated(own)}, free=["epim"]))
    np.testing.assert_allclose(held["epim"].loc[Q[0]:Q[-1]], 0.0, atol=1e-12)
    np.testing.assert_allclose(_paths(held), _paths(free), atol=1e-12)


@pytest.mark.reference("FirstOrder", ref="hand formula: x(t) - ss = P (x(t-1) - ss)", what="the affine constant", tol="1e-12")
def test_the_steady_state_is_the_affine_constant(sol, data):
    steady = sol.solve(None, SPAN)  # from the steady state, nothing moves: the levels are the constant
    np.testing.assert_allclose(_paths(steady), np.tile([STEADY[v] for v in V], (T, 1)), atol=1e-12)
    path = sol.solve(data, SPAN)
    x = np.array([START[v] - STEADY[v] if v in START else 0.0 for v in sol.variables])
    for t in range(T):  # the deviations follow the decision rules, around the steady state
        x = sol.P @ x
        np.testing.assert_allclose([path[v].loc[Q[t]] - STEADY[v] for v in V], [x[sol.variables.index(v)] for v in V], atol=1e-12)
    # twice the distance from the steady state, twice the deviation: affine, not linear, in the levels
    double = sol.solve(None, SPAN, start={v: STEADY[v] + 2 * (START[v] - STEADY[v]) for v in V})
    np.testing.assert_allclose(_paths(double) - _paths(steady), 2 * (_paths(path) - _paths(steady)), atol=1e-12)


@pytest.mark.reference("FirstOrder", ref="hand formula for a surprise (P^(t-k) Q e) and the stacked solve for news",
                       what="contemporaneous surprises and anticipated shocks", tol="1e-10")
def test_surprises_are_not_news(sol, data):
    free = sol.solve(data, SPAN)
    news = sol.solve(data, SPAN, Scenario(set={"ei": {Q[4]: 0.5}}))
    np.testing.assert_allclose(_paths(news), _stacked(shocks={"ei": {4: 0.5}})[0], atol=1e-10)
    assert abs(news["i"].loc[Q[0]] - free["i"].loc[Q[0]]) > 1e-3  # announced in 2025Q1: moves things at once
    surprise = sol.solve(data, SPAN, Scenario(set={"ei": {Q[4]: 0.5}}, unanticipated=["ei"]))
    np.testing.assert_array_equal(_paths(surprise)[:4], _paths(free)[:4])  # nothing moves before it happens
    impulse = sol.Q[:, sol.shocks.index("ei")] * 0.5
    for t in range(4, T):
        np.testing.assert_allclose([surprise[v].loc[Q[t]] - free[v].loc[Q[t]] for v in V],
                                   [impulse[sol.variables.index(v)] for v in V], atol=1e-12)
        impulse = sol.P @ impulse


def test_release_at_expiry_keeps_every_other_innovation(sol, data):
    other = {"epi": {Q[1]: 0.2, Q[10]: -0.3}, "epim": {Q[12]: 0.4}, "eres": {Q[8]: 0.1}}
    both = sol.solve(data, SPAN, Scenario(set=other, hold={"pim": _dated(IMPORTED), "res": _dated(GLIDE)}, free=["epim", "eres"]))
    expected, _ = _stacked({"pim": IMPORTED, "res": GLIDE}, {"pim": "epim", "res": "eres"},
                           shocks={s: {Q.index(q): v for q, v in p.items()} for s, p in other.items()})
    np.testing.assert_allclose(_paths(both), expected, atol=1e-10)
    np.testing.assert_array_equal(both["epi"].loc[Q[0]:Q[-1]].to_numpy(), [other["epi"].get(q, 0.0) for q in Q])
    assert both["epim"].loc[Q[12]] == 0.4 and both["eres"].loc[Q[8]] == 0.1  # after expiry, the given shocks
    assert (both["epim"].loc[Q[4]:Q[11]] == 0).all() and (both["eres"].loc[Q[6]:Q[7]] == 0).all()
    # each pairing's shock is free only in its held periods; with free_for, a least-norm shock is released at the last
    # held period of the variables that use it
    blocked = sol.solve(data, SPAN, Scenario(hold={"pim": _dated(IMPORTED), "res": _dated(GLIDE)}, free=["epim", "eres"],
                                             free_for={"pim": ["epim"], "res": ["eres"]}))
    assert blocked.provenance.resolved["conditioning"]["free_until"] == {"epim": Q[3], "eres": Q[5]}
    assert (blocked["epim"].loc[Q[4]:Q[-1]] == 0).all() and (blocked["eres"].loc[Q[6]:Q[-1]] == 0).all()
    paired = sol.solve(data, SPAN, Scenario(hold={"pim": _dated(IMPORTED), "res": _dated(GLIDE)}, free=["epim", "eres"]))
    np.testing.assert_allclose(_paths(blocked), _paths(paired), atol=1e-10)  # here as many shock values as held values


def test_free_for_with_every_shock_is_the_plan_without_it(sol, data):
    hold = {"pim": _dated(IMPORTED), "res": _dated(GLIDE)}
    plain = sol.solve(data, SPAN, Scenario(hold=hold, free=["epim", "eres", "ei"]))
    grouped = sol.solve(data, SPAN, Scenario(hold=hold, free=["epim", "eres", "ei"],
                                             free_for={"pim": ["epim", "eres", "ei"], "res": ["ei", "eres", "epim"]}))
    np.testing.assert_array_equal(grouped.frame.to_numpy(), plain.frame.to_numpy())


@pytest.mark.reference("FirstOrder", ref="numpy's pseudo-inverse on the stacked responses", what="scaled least norm", tol="1e-10")
def test_scaled_least_norm(sol, data):
    hold = {"pim": {Q[0]: 4.0, Q[1]: 3.6}, "res": {Q[1]: 11.5}}
    rows = [("pim", 0), ("pim", 1), ("res", 1)]
    base = _stacked()[0]
    columns = []  # the response of each held value to one unit of each free shock in each period up to the last held one
    for s in ("epim", "eres", "ei"):
        for t in range(2):
            moved = _stacked(shocks={s: {t: 1.0}})[0]
            columns.append([moved[t2, V.index(v)] - base[t2, V.index(v)] for v, t2 in rows])
    A = np.array(columns).T
    g = np.array([hold[v][Q[t]] - base[t, V.index(v)] for v, t in rows])
    w = np.repeat([1.0, 2.0, 0.25], 2)
    plan = sol.solve(data, SPAN, Scenario(hold=hold, free=["epim", "eres", "ei"], free_sd={"eres": 2.0, "ei": 0.25}))
    expected = w * (np.linalg.pinv(A * w) @ g)
    np.testing.assert_allclose([plan[s].loc[Q[t]] for s in ("epim", "eres", "ei") for t in range(2)], expected, atol=1e-10)
    conditioning = plan.provenance.resolved["conditioning"]
    assert conditioning["method"] == "least norm" and (conditioning["n_conditions"], conditioning["n_unknowns"], conditioning["rank"]) == (3, 6, 3)
    np.testing.assert_allclose(conditioning["condition_number"], np.linalg.cond(A * w), rtol=1e-8)


def test_redundant_and_inconsistent_holds(sol, data):
    rate = {Q[0]: 6.0, Q[1]: 5.8}
    consistent = {"i": rate, "i4": {q: 4 * v for q, v in rate.items()}}
    plan = sol.solve(data, SPAN, Scenario(hold=consistent, free=["ei", "eres"], free_sd={"ei": 1.0}))
    conditioning = plan.provenance.resolved["conditioning"]  # least norm: met, and the redundant values reported
    assert conditioning["redundant"] == [{"variable": "i4", "period": Q[0]}, {"variable": "i4", "period": Q[1]}]
    assert (conditioning["rank"], conditioning["n_conditions"]) == (2, 4) and conditioning["residual"] < 1e-8
    with pytest.raises(ModelError) as paired:  # exact pairing: the paired shocks are not determined
        sol.solve(data, SPAN, Scenario(hold=consistent, free=["ei", "eres"]))
    d = paired.value.details
    assert paired.value.code == "infeasible_hold" and d["reason"] == "underidentified"
    assert (d["variable"], d["period"], d["periods"], d["instrument"]) == ("i4", Q[0], Q[:2], "eres")
    assert d["holds"] == ["i", "i4"] and d["shocks"] == ["eres"] and (d["rank"], d["n_conditions"]) == (2, 4)
    contradiction = {"i": rate, "i4": {Q[0]: 24.0, Q[1]: 20.0}}  # 4 x 5.8 is not 20
    for extra in ({}, {"free_sd": {"ei": 1.0}}):
        with pytest.raises(ModelError) as bad:
            sol.solve(data, SPAN, Scenario(hold=contradiction, free=["ei", "eres"], **extra))
        assert bad.value.code == "infeasible_hold" and bad.value.details["reason"] == "inconsistent"
        assert bad.value.details["conditions"] == [{"variable": "i4", "period": Q[1]}]


def test_underidentified_and_before_surprise(sol, data):
    with pytest.raises(ModelError) as none:  # the policy shock never moves imported inflation
        sol.solve(data, SPAN, Scenario(hold={"pim": _dated(IMPORTED)}, free=["ei"]))
    d = none.value.details
    assert none.value.code == "infeasible_hold" and d["reason"] == "underidentified"
    assert (d["variable"], d["periods"], d["shocks"], d["instrument"]) == ("pim", Q[:4], ["ei"], "ei")
    with pytest.raises(ModelError) as own:  # each held variable's own shocks must move it (free_for)
        sol.solve(data, SPAN, Scenario(hold={"pim": _dated(IMPORTED), "res": _dated(GLIDE)}, free=["ei", "epim"],
                                       free_for={"pim": ["ei"], "res": ["epim", "ei"]}))
    assert own.value.details["reason"] == "underidentified" and own.value.details["shocks"] == ["ei"]
    # a surprise cannot move a value before it occurs: a variable that reacts only to news of the next period's shock
    m = Model([Equation("a = 0.5*a[-1] + 0.4*d[+1] + ea"), Equation("d = eb")], roles={"ea": Role.SHOCK, "eb": Role.SHOCK})
    small = m.linearize(m.steady_state(), shocks=["ea", "eb"]).solve()
    news = small.solve(None, SPAN, Scenario(hold={"a": {Q[1]: 1.0}}, free=["eb"]))  # eb in 2025Q2, known in 2025Q1
    assert abs(news["a"].loc[Q[1]] - 1.0) < 1e-12 and abs(news["a"].loc[Q[0]]) > 0.1  # met by news...
    for extra in ({}, {"free_sd": {"eb": 1.0}}):
        with pytest.raises(ModelError) as late:  # ...but not by a surprise
            small.solve(None, SPAN, Scenario(hold={"a": {Q[1]: 1.0}}, free=["eb"], unanticipated=["eb"], **extra))
        assert late.value.code == "infeasible_hold" and late.value.details["reason"] == "before_surprise"
        assert (late.value.details["variable"], late.value.details["period"], late.value.details["shocks"]) == ("a", Q[1], ["eb"])


def test_states_must_be_there_when_asked_for(sol, data):
    with pytest.raises(ModelError) as none:  # an explicitly required state never becomes the steady state
        sol.solve(None, SPAN, start="data")
    d = none.value.details
    assert none.value.code == "missing_input" and d["role"] == "initial_state" and d["start"] == "data"
    assert d["variables"] == ["y", "pi", "pim", "res", "i"] and d["periods"] == ["2024Q4"] * 5 and d["inputs"][0] == "y[2024Q4]"
    gap = Dataset.from_frame(data.frame.drop(columns=["res"]).assign(pi=lambda f: f["pi"].shift(-1)))  # pi dated 2024Q3
    for start in (None, "data"):
        with pytest.raises(ModelError) as missing_state:
            sol.solve(gap, SPAN, start=start)
        assert missing_state.value.code == "missing_input"
        assert (missing_state.value.details["variables"], missing_state.value.details["periods"]) == (["pi", "res"], ["2024Q4", "2024Q4"])
    with pytest.raises(ModelError) as late:
        sol.solve(None, SPAN, start={**START, "pi": {"2024Q4": 4.0, "2025Q1": 4.1}})
    assert late.value.code == "misdated_input" and (late.value.details["variable"], late.value.details["period"]) == ("pi", "2025Q1")
    with pytest.raises(ModelError) as short:
        sol.solve(None, SPAN, start={v: x for v, x in START.items() if v != "res"})
    assert short.value.code == "missing_input" and short.value.details["variables"] == ["res"]
    with pytest.raises(ModelError) as unknown:
        sol.solve(None, SPAN, start={**START, "zz": 1.0})
    assert unknown.value.code == "unknown_name" and unknown.value.details == {"field": "start", "names": ["zz"], "role": "variables"}
    with pytest.raises(SpecificationError):
        sol.solve(data, SPAN, start="steady")
    # where the state came from is recorded
    given = sol.solve(None, SPAN, start=START)
    np.testing.assert_array_equal(_paths(given), _paths(sol.solve(data, SPAN)))
    assert given.provenance.resolved["start"] == {"requested": "given", "origin": "given", "period": "2024Q4",
                                                  "state": {v: {"2024Q4": START[v]} for v in V if v != "i4"}}
    assert sol.solve(None, SPAN).provenance.resolved["start"]["origin"] == "steady_state"
    steady = sol.solve(data, SPAN, start="steady_state")
    assert steady.provenance.resolved["start"]["requested"] == steady.provenance.resolved["start"]["origin"] == "steady_state"
    np.testing.assert_allclose(_paths(steady), np.tile([STEADY[v] for v in V], (T, 1)), atol=1e-12)


def test_incomplete_shock_mappings_and_timing(sol, data):
    hold = {"pim": _dated(IMPORTED), "res": _dated(GLIDE)}
    with pytest.raises(ModelError) as unmapped:
        sol.solve(data, SPAN, Scenario(hold=hold, free=["epim", "eres"], free_for={"pim": ["epim"]}))
    assert unmapped.value.code == "hold_pairing" and unmapped.value.details["unmapped"] == ["res"]
    assert unmapped.value.details["unused"] == ["eres"]
    with pytest.raises(ModelError) as stray:
        sol.solve(data, SPAN, Scenario(hold=hold, free=["epim", "eres"], free_for={"pim": ["epim"], "res": ["ei"]}))
    assert stray.value.code == "unknown_name" and stray.value.details == {"field": "free_for", "names": ["ei"], "role": "free shocks"}
    with pytest.raises(ModelError) as count:
        sol.solve(data, SPAN, Scenario(hold=hold, free=[]))
    assert count.value.code == "hold_pairing" and count.value.details == {"holds": ["pim", "res"], "free": []}
    with pytest.raises(ModelError) as name:
        sol.solve(data, SPAN, Scenario(hold={"pimm": {Q[0]: 1.0}}, free=["epim"]))
    assert name.value.code == "unknown_name" and name.value.details["names"] == ["pimm"]
    with pytest.raises(ModelError) as timing:  # news that arrives part-way through is not modelled
        sol.solve(data, SPAN, Scenario(set={"ei": {Q[4]: 0.5}}, unanticipated={"ei": Q[2]}))
    assert timing.value.code == "unsupported_timing" and timing.value.details["known_from"] == {"ei": Q[2]}
    for code in ("unsupported_timing", "misdated_input", "missing_input", "infeasible_hold", "hold_pairing", "unknown_name"):
        assert code in MODEL_ERROR_CODES


def test_reproducible_and_round_trips(sol, data, tmp_path):
    from pymetrix import load_result, save_result

    scenario = Scenario(name="imported inflation and reserve glide", hold={"pim": _dated(IMPORTED), "res": _dated(GLIDE)},
                        free=["epim", "eres"], set={"epi": {Q[1]: 0.2}})
    one, two = sol.solve(data, SPAN, scenario), sol.solve(data, SPAN, scenario)
    np.testing.assert_array_equal(one.frame.to_numpy(), two.frame.to_numpy())  # bit for bit
    assert one.provenance.resolved == two.provenance.resolved
    save_result(one, tmp_path / "plan.pymxr")
    loaded = load_result(tmp_path / "plan.pymxr").provenance
    assert loaded["spec"]["shocks"] == SHOCKS and loaded["spec"]["variables"] == V
    assert list(loaded["spec"]["implied shocks"]) == ["epim", "eres"]
    assert loaded["resolved"]["start"] == one.provenance.resolved["start"]
    assert loaded["resolved"]["conditioning"]["holds"] == ["pim", "res"]
    assert loaded["resolved"]["conditioning"]["rank"] == 10
    assert loaded["labels"]["res"]["label"] == "Reserves" and loaded["labels"]["epim"]["label"] == "Imported inflation shock"


@pytest.mark.reference("FirstOrder", ref="hand formula: pim = 0.7 pim[-1] + 0.9 + epim from pim = 5 in 2024Q4",
                       what="the example's implied imported-inflation shocks", tol="1e-12")
def test_the_example(capsys):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "examples" / "conditional_paths.py"
    spec = importlib.util.spec_from_file_location("conditional_paths", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    paths = example.run()
    for name in ("imported inflation", "both"):
        np.testing.assert_allclose(paths[name]["epim"].loc["2025Q1":"2025Q4"], [-0.4, -0.1, -0.12, -0.11], atol=1e-12)
        np.testing.assert_allclose(paths[name]["pim"].loc["2025Q1":"2025Q4"], list(example.IMPORTED.values()), atol=1e-12)
    both = paths["both"]
    np.testing.assert_allclose(both["res"].loc["2025Q1":"2026Q2"], list(example.GLIDE.values()), atol=1e-12)
    assert (both["epim"].loc["2026Q1":] == 0).all() and (both["eres"].loc["2026Q3":] == 0).all()
    assert both["epi"].loc["2025Q2"] == 0.25 and both.provenance.spec["unanticipated"] == ["epi"]
    # timing: anticipated free shocks are solved with every other shock in view, so the announced instrument paths
    # carry a later surprise into earlier periods; with surprise free shocks too, nothing moves before 2025Q2
    solution = example.model().linearize(example.model().steady_state(), shocks=example.SHOCKS).solve()
    first = ["y", "pi", "pim", "res", "i"]

    def plan(epi, unanticipated):
        return solution.solve(example.data(), example.SPAN, Scenario(
            hold={"pim": example.IMPORTED, "res": example.GLIDE}, free=["epim", "eres"], set={"epi": {"2025Q2": epi}},
            free_for={"pim": ["epim"], "res": ["eres"]}, unanticipated=unanticipated), start="data").frame.loc["2025Q1", first]

    assert np.max(np.abs(plan(0.25, ["epi"]) - plan(0.0, ["epi"]))) > 1e-4
    np.testing.assert_allclose(plan(0.25, ["epi", "epim", "eres"]).to_numpy(float),
                               plan(0.0, ["epi", "epim", "eres"]).to_numpy(float), atol=1e-12)
    frozen, replayed = example.freeze_and_replay(paths)
    assert frozen.variables["epim"].label == "Imported inflation shock" and frozen["epi"].loc["2025Q2"] == 0.25
    assert np.max(np.abs(replayed.frame.loc["2025Q1":, first].to_numpy() - both.frame.loc["2025Q1":, first].to_numpy())) <= 1e-10
    example.main()
    out = capsys.readouterr().out
    assert "released at expiry" in out and "replayed with the holds released" in out


def test_crossed_pairings_are_solved_jointly(sol, data):
    """An exact pairing is one joint system: a hold its own paired shock does not move is met by the others, as before."""
    hold = {"pim": _dated(IMPORTED), "res": _dated({t: GLIDE[t] for t in range(4)})}
    crossed = sol.solve(data, SPAN, Scenario(hold=hold, free=["eres", "epim"]))  # pim with eres, res with epim
    straight = sol.solve(data, SPAN, Scenario(hold=hold, free=["epim", "eres"]))
    np.testing.assert_allclose(_paths(crossed), _paths(straight), atol=1e-10)
    assert crossed.provenance.resolved["conditioning"]["rank"] == 8


@pytest.mark.reference("FirstOrder", ref="the conditioned path itself, and the response to one shock alone (linearity)",
                       what="replaying frozen implied shocks with the holds released", tol="1e-10")
def test_released_holds_replay_the_frozen_implied_shocks(sol, data, tmp_path):
    """Hold, take the implied shocks out as a dated, labelled Dataset (the caller's frozen baseline), release the holds
    and replay the shocks as fixed inputs with the same timing: the conditioned path comes back."""
    held = Scenario(name="conditioned", hold={"pim": _dated(IMPORTED), "res": _dated(GLIDE)}, free=["epim", "eres", "ei"],
                    free_for={"pim": ["epim"], "res": ["eres", "ei"]}, free_sd={"ei": 0.25},  # permissions, scaling
                    set={"epi": {Q[2]: 0.2}}, unanticipated=["epi"])  # and a named surprise
    path = sol.solve(data, SPAN, held, start="data")
    frozen = path.solved().keep(*SHOCKS)  # the implied shocks (and the given ones), dated, with the model's labels
    assert list(frozen.frame.index.astype(str)) == Q and frozen.names == SHOCKS
    assert frozen.variables["epim"].label == "Imported inflation shock"

    def replay(shocks, unanticipated=("epi",)):
        return sol.solve(data, SPAN, Scenario(name="replay", set={s: shocks[s] for s in shocks.names},
                                              unanticipated=list(unanticipated)), start="data")

    again = replay(frozen)
    assert np.max(np.abs(_paths(again) - _paths(path))) <= 1e-10  # observed: 0 (the same deviations, the same rules)
    assert "conditioning" not in again.provenance.resolved  # nothing held: the targets are released
    for v, p in (("pim", IMPORTED), ("res", GLIDE)):
        assert max(abs(again[v].loc[Q[t]] - value) for t, value in p.items()) <= 1e-10
    # the frozen shocks saved and read back replay the same path
    frozen.write(str(tmp_path / "frozen.parquet"))
    read = Dataset.read(str(tmp_path / "frozen.parquet"))
    assert read.names == SHOCKS and read.variables["epim"].label == "Imported inflation shock"
    np.testing.assert_array_equal(_paths(replay(read)), _paths(again))
    # one shock dropped: the path moves by exactly that shock's response, not silently the same
    dropped = Dataset.from_frame(frozen.frame.drop(columns=["eres"]))
    gap = _paths(path) - _paths(replay(dropped))
    alone = sol.solve(None, SPAN, Scenario(set={"eres": frozen["eres"]}))
    np.testing.assert_allclose(gap, _paths(alone) - _paths(sol.solve(None, SPAN)), atol=1e-10)
    assert np.max(np.abs(gap[:, V.index("res")])) > 0.5
    # the same shocks with another timing are another path: the surprise as news moves the periods before it
    news = replay(frozen, unanticipated=())
    assert np.max(np.abs(_paths(news)[:2] - _paths(path)[:2])) > 1e-3
    np.testing.assert_array_equal(_paths(replay(frozen))[:2], _paths(again)[:2])
