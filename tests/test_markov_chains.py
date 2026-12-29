"""Finite Markov chains (pymetrix.markov_chains): discretised AR(1) and VAR(1) processes against their closed forms,
a chain's structure and long run against chains whose answers are known, and transition matrices estimated from
data against counts made by hand and against the chain that drew the data."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import comb
from scipy.stats import chi2, norm

from pymetrix import Dataset, MarkovChain, rouwenhorst, tauchen, tauchen_hussey, tauchen_var, transition_matrix
from pymetrix.errors import SpecificationError


# -- discretising ---------------------------------------------------------------------------------------------------


@pytest.mark.reference("rouwenhorst", ref="closed form (Kopecky and Suen 2010)",
                       what="mean, variance and first-order autocorrelation equal the AR(1)'s; stationary distribution binomial(n-1, 1/2)",
                       tol="1e-12")
@pytest.mark.parametrize("n, rho, sigma, mean", [(2, 0.5, 1.0, 0.0), (5, 0.9, 0.1, 1.0), (11, 0.99, 0.02, -2.0), (7, -0.6, 0.3, 0.0)])
def test_rouwenhorst_matches_the_ar1_exactly(n, rho, sigma, mean):
    mc = rouwenhorst(n, rho, sigma, mean=mean)
    m = mc.moments().loc["y"]
    assert m["mean"] == pytest.approx(mean, abs=1e-12)
    assert m["sd"] == pytest.approx(sigma / math.sqrt(1 - rho**2), rel=1e-12)
    assert m["autocorrelation"] == pytest.approx(rho, abs=1e-12)
    binomial = np.array([comb(n - 1, k) for k in range(n)]) / 2 ** (n - 1)
    np.testing.assert_allclose(mc.stationary().to_numpy(), binomial, atol=1e-14)
    np.testing.assert_allclose(mc.P.sum(axis=1), 1.0, atol=1e-14)
    # its eigenvalues are rho^k (Kopecky and Suen), so the spectral gap is 1 - |rho|
    assert mc.spectral_gap == pytest.approx(1 - abs(rho), abs=1e-9)


def test_rouwenhorst_two_states_by_hand():
    mc = rouwenhorst(2, 0.5, 1.0)
    p = 0.75
    np.testing.assert_allclose(mc.P, [[p, 1 - p], [1 - p, p]])
    sd = 1 / math.sqrt(0.75)
    np.testing.assert_allclose(mc.values[:, 0], [-sd, sd])


@pytest.mark.reference("tauchen", ref="hand formula (Tauchen 1986), each entry by scipy.stats.norm",
                       what="transition probabilities of the intervals around each grid point; moments near the AR(1)'s on a fine grid",
                       tol="1e-14")
def test_tauchen_entries_and_convergence():
    n, rho, sigma, width = 9, 0.8, 0.5, 2.5
    mc = tauchen(n, rho, sigma, width=width)
    sd_y = sigma / math.sqrt(1 - rho**2)
    y = np.linspace(-width * sd_y, width * sd_y, n)
    d = y[1] - y[0]
    for i in range(n):
        for j in range(n):
            if j == 0:
                want = norm.cdf((y[0] + d / 2 - rho * y[i]) / sigma)
            elif j == n - 1:
                want = 1 - norm.cdf((y[-1] - d / 2 - rho * y[i]) / sigma)
            else:
                want = norm.cdf((y[j] + d / 2 - rho * y[i]) / sigma) - norm.cdf((y[j] - d / 2 - rho * y[i]) / sigma)
            assert mc.P[i, j] == pytest.approx(want, abs=1e-14)
    np.testing.assert_allclose(mc.values[:, 0], y)
    # with the grid fixed at 3 standard deviations the error does not vanish as n grows (the tails are cut off), but it
    # is small once the grid is fine
    errors = [abs(tauchen(k, 0.5, 1.0).moments().at["y", "sd"] - 1 / math.sqrt(0.75)) for k in (5, 25, 101)]
    assert errors[0] > 0.1 and max(errors[1:]) < 0.005
    assert tauchen(51, 0.5, 1.0).moments().at["y", "autocorrelation"] == pytest.approx(0.5, abs=5e-3)


@pytest.mark.reference("tauchen_hussey", ref="closed form (Tauchen and Hussey 1991)",
                       what="with rho = 0 every row is the Gauss-Hermite weights; nodes sqrt(2) sigma x_k; moments converge",
                       tol="1e-12")
def test_tauchen_hussey():
    x, w = np.polynomial.hermite.hermgauss(7)
    mc = tauchen_hussey(7, 0.0, 2.0, mean=1.0)
    for row in mc.P:
        np.testing.assert_allclose(row, w / math.sqrt(math.pi), atol=1e-12)
    np.testing.assert_allclose(mc.values[:, 0], 1.0 + math.sqrt(2) * 2.0 * x, atol=1e-12)
    m = tauchen_hussey(15, 0.5, 1.0).moments().loc["y"]
    assert m["sd"] == pytest.approx(1 / math.sqrt(0.75), rel=1e-3) and m["autocorrelation"] == pytest.approx(0.5, abs=1e-3)
    # Flodén's base: closer to the persistent process's standard deviation than the original's
    target = 0.1 / math.sqrt(1 - 0.95**2)
    plain = abs(tauchen_hussey(9, 0.95, 0.1).moments().at["y", "sd"] - target)
    floden = abs(tauchen_hussey(9, 0.95, 0.1, floden=True).moments().at["y", "sd"] - target)
    assert floden < plain


@pytest.mark.reference("tauchen_var", ref="closed form: Kronecker product of univariate Tauchen chains",
                       what="with diagonal A and cov the VAR's chain is the product of each variable's own; with correlated "
                            "innovations the moments converge to the VAR's (discrete Lyapunov)", tol="1e-12")
def test_tauchen_var():
    v = tauchen_var([5, 4], [[0.6, 0.0], [0.0, -0.3]], [[0.5, 0.0], [0.0, 2.0]], mean=[1.0, -1.0], variables=["a", "b"])
    one, two = tauchen(5, 0.6, math.sqrt(0.5), mean=1.0), tauchen(4, -0.3, math.sqrt(2.0), mean=-1.0)
    np.testing.assert_allclose(v.P, np.kron(one.P, two.P), atol=1e-12)
    np.testing.assert_allclose(v.values[:, 0], np.repeat(one.values[:, 0], 4), atol=1e-12)
    np.testing.assert_allclose(v.values[:, 1], np.tile(two.values[:, 0], 5), atol=1e-12)
    assert v.states[0] == "(1, 1)" and v.variables == ("a", "b")
    # correlated innovations: the unconditional standard deviations and autocorrelations approach the VAR's
    from scipy.linalg import solve_discrete_lyapunov

    A, S = np.array([[0.5, 0.2], [0.1, 0.4]]), np.array([[1.0, 0.4], [0.4, 0.5]])
    V = solve_discrete_lyapunov(A, S)
    m = tauchen_var(25, A, S).moments()
    np.testing.assert_allclose(m["sd"], np.sqrt(np.diag(V)), rtol=0.02)
    np.testing.assert_allclose(m["autocorrelation"], np.diag(A @ V) / np.diag(V), atol=0.02)


def test_discretisations_refuse_bad_inputs():
    for bad in (dict(n=1, rho=0.5, sigma=1), dict(n=5, rho=1.0, sigma=1), dict(n=5, rho=0.5, sigma=0), dict(n=2.5, rho=0.5, sigma=1)):
        with pytest.raises(SpecificationError):
            rouwenhorst(**bad)
    with pytest.raises(SpecificationError, match="not stationary"):
        tauchen_var(3, [[1.0, 0.0], [0.0, 0.5]], np.eye(2))
    with pytest.raises(SpecificationError, match="positive definite"):
        tauchen_var(3, np.eye(2) * 0.5, [[1.0, 2.0], [2.0, 1.0]])


# -- a chain's structure and long run ------------------------------------------------------------------------------


def test_stationary_distribution_of_known_chains():
    # two states: pi = (q, p) / (p + q) with p, q the probabilities of leaving
    p, q = 0.3, 0.1
    np.testing.assert_allclose(MarkovChain([[1 - p, p], [q, 1 - q]]).stationary(), [q / (p + q), p / (p + q)], atol=1e-15)
    # a doubly stochastic matrix: uniform
    D = np.array([[0.2, 0.5, 0.3], [0.5, 0.1, 0.4], [0.3, 0.4, 0.3]])
    np.testing.assert_allclose(MarkovChain(D).stationary(), np.full(3, 1 / 3), atol=1e-15)
    # a birth-death chain: detailed balance pi_i p_i = pi_{i+1} q_{i+1}
    up, down = [0.3, 0.2, 0.4, 0.1], [0.5, 0.25, 0.3, 0.6]
    n = 5
    P = np.zeros((n, n))
    for i in range(n - 1):
        P[i, i + 1] = up[i]
        P[i + 1, i] = down[i]
    P += np.diag(1 - P.sum(axis=1))
    pi = np.cumprod([1.0, *(u / d for u, d in zip(up, down))])
    np.testing.assert_allclose(MarkovChain(P).stationary(), pi / pi.sum(), atol=1e-14)
    # tiny probabilities keep their accuracy (GTH)
    eps = 1e-14
    tiny = MarkovChain([[1 - eps, eps], [0.5, 0.5]]).stationary().to_numpy()
    assert tiny[1] == pytest.approx(eps / (0.5 + eps), rel=1e-10)


def test_classes_periods_and_ergodicity():
    cycle = MarkovChain([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    assert cycle.is_irreducible and cycle.period == 3 and not cycle.is_aperiodic and not cycle.is_ergodic
    np.testing.assert_allclose(cycle.stationary(), np.full(3, 1 / 3))
    assert cycle.spectral_gap == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(SpecificationError, match="ergodic"):
        cycle.mixing_time()
    walk = MarkovChain([[0, 1, 0, 0], [0.5, 0, 0.5, 0], [0, 0.5, 0, 0.5], [0, 0, 1, 0]])
    assert walk.period == 2
    # an absorbing state and a transient one; two closed classes
    P = [[0.5, 0.5, 0, 0, 0], [0.3, 0.7, 0, 0, 0], [0.2, 0, 0.5, 0.3, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0.4, 0.6]]
    mc = MarkovChain(P, states=["a", "b", "t", "D", "u"])
    assert mc.communication_classes() == [("a", "b"), ("t",), ("D",), ("u",)]
    assert mc.recurrent_classes() == [("a", "b"), ("D",)]
    assert not mc.is_irreducible and mc.is_aperiodic and not mc.is_ergodic
    pis = mc.stationary_distributions()
    assert list(pis.columns) == ["class 1", "class 2"]
    np.testing.assert_allclose(pis["class 1"], [0.375, 0.625, 0, 0, 0], atol=1e-15)
    np.testing.assert_allclose(pis["class 2"], [0, 0, 0, 1, 0])
    with pytest.raises(SpecificationError, match="2 recurrent classes"):
        mc.stationary()
    with pytest.raises(SpecificationError, match="periods"):
        mc.period
    assert mc.periods()[("a", "b")] == 1


def test_spectral_gap_and_mixing_time():
    p, q = 0.3, 0.1
    mc = MarkovChain([[1 - p, p], [q, 1 - q]])
    assert mc.spectral_gap == pytest.approx(p + q)  # eigenvalues 1 and 1 - p - q
    # from state 1 the distance to pi is p/(p+q) (1-p-q)^t, from state 2 q/(p+q) (1-p-q)^t
    t = math.ceil(math.log(0.25 / (p / (p + q))) / math.log(1 - p - q))
    assert mc.mixing_time() == t
    assert mc.mixing_time(0.01) == math.ceil(math.log(0.01 / 0.75) / math.log(0.6))
    np.testing.assert_allclose(mc.power(3).to_numpy(), np.linalg.matrix_power(mc.P, 3))


def test_simulation_is_seeded_and_has_the_stationary_frequencies():
    mc = rouwenhorst(5, 0.5, 1.0)
    a, b = mc.simulate(20_000, seed=3), mc.simulate(20_000, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(mc.simulate(20_000, seed=4))
    freq = a["state"].value_counts(normalize=True).reindex(mc.states, fill_value=0)
    np.testing.assert_allclose(freq.to_numpy(), mc.stationary().to_numpy(), atol=0.015)
    assert a["y"].autocorr() == pytest.approx(0.5, abs=0.03)
    start = mc.simulate(3, initial="5", seed=0)
    assert start["state"].iloc[0] == "5"
    with pytest.raises(SpecificationError, match="no state"):
        mc.simulate(3, initial="9")


def test_a_chain_refuses_what_is_not_a_transition_matrix():
    for bad in ([[0.5, 0.6], [0.5, 0.5]], [[1.2, -0.2], [0, 1]], [[1, 0, 0]], [[np.nan, 1], [0, 1]]):
        with pytest.raises(SpecificationError):
            MarkovChain(bad)
    with pytest.raises(SpecificationError, match="labels"):
        MarkovChain([[1.0]], states=["a", "b"])
    frame = pd.DataFrame([[0.9, 0.1], [0.2, 0.8]], index=["E", "U"], columns=["E", "U"])
    assert MarkovChain(frame).states == ("E", "U")


def test_output():
    mc = rouwenhorst(3, 0.9, 0.1)
    s = mc.summary()
    assert s.columns == ["y", "stationary"] and len(s.rows) == 3
    assert any("autocorrelation 0.9" in note for note in s.notes)
    props = mc.properties().to_frame()["value"]
    assert props["ergodic"] is True or props["ergodic"] == "True" or bool(props["ergodic"])
    assert mc.to_frame().shape == (3, 3)
    assert mc.provenance.method["method"] == "Rouwenhorst"
    assert "ergodic" in repr(mc)


# -- estimating a transition matrix -----------------------------------------------------------------------------------


@pytest.mark.reference("transition_matrix", ref="hand counts (Anderson and Goodman 1957)",
                       what="P_ij = n_ij / n_i and sqrt(P (1 - P) / n_i) from a sequence counted by hand; the homogeneity "
                            "likelihood ratio and its degrees of freedom computed by hand", tol="1e-12")
def test_transition_matrix_by_hand():
    seq = list("AABABBBAAB")
    # moves: AA AB BA AB BB BB BA AA AB -> A: AA 2, AB 3; B: BA 2, BB 2
    tm = transition_matrix(seq)
    np.testing.assert_array_equal(tm.counts.to_numpy(), [[2, 3], [2, 2]])
    np.testing.assert_allclose(tm.probabilities.to_numpy(), [[0.4, 0.6], [0.5, 0.5]])
    np.testing.assert_allclose(tm.se.to_numpy(), np.sqrt([[0.4 * 0.6 / 5] * 2, [0.25 / 4] * 2]))
    assert tm.transitions == 9 and tm.sequences == 1
    # two blocks of moves: the first five (AA AB BA AB BB) and the last four (BB BA AA AB)
    h = transition_matrix(seq, homogeneity=2).homogeneity
    blocks = [np.array([[1, 2], [1, 1]]), np.array([[1, 1], [1, 1]])]
    P = np.array([[0.4, 0.6], [0.5, 0.5]])
    lr = sum(2 * np.sum(C * np.log((C / C.sum(axis=1, keepdims=True)) / P)) for C in blocks)
    assert h.statistic == pytest.approx(lr, abs=1e-12)
    assert h.df == 2  # each state: (2 blocks - 1) x (2 destinations - 1)
    assert h.pvalue == pytest.approx(chi2.sf(lr, 2), abs=1e-12)


def _panel(truth: MarkovChain, firms: int, years: int, seed: int = 0) -> Dataset:
    frames = [truth.simulate(years, initial=truth.states[f % 2], seed=seed * 100_000 + f).assign(firm=f, year=range(2000, 2000 + years))
              for f in range(firms)]
    data = pd.concat(frames).rename(columns={"state": "rating"})
    return Dataset.from_frame(data[["firm", "year", "rating"]], time="year", entity="firm", freq="Y")


def test_transition_matrix_from_a_panel_recovers_the_chain():
    truth = MarkovChain([[0.90, 0.08, 0.02], [0.10, 0.80, 0.10], [0.0, 0.0, 1.0]], states=["A", "B", "D"])
    tm = transition_matrix(_panel(truth, 400, 12), "rating")
    assert tm.sequences == 400 and tm.transitions == 400 * 11
    z = (tm.probabilities.to_numpy() - truth.P) / np.where(tm.se.to_numpy() > 0, tm.se.to_numpy(), 1)
    assert np.all(np.abs(z) < 4)
    assert tm.chain.recurrent_classes() == [("D",)]
    np.testing.assert_allclose(tm.chain.stationary(), [0, 0, 1])


def test_homogeneity_size_and_power():
    truth = MarkovChain([[0.7, 0.3], [0.4, 0.6]], states=["E", "U"])
    rejections = sum(transition_matrix(_panel(truth, 100, 6, seed=s), "rating", homogeneity="period").homogeneity.pvalue < 0.05
                     for s in range(40))
    assert rejections <= 6  # about 2 of 40 expected at the 5% level
    # the matrix changes half way through: rejected
    early, late = MarkovChain([[0.9, 0.1], [0.1, 0.9]], states=["E", "U"]), MarkovChain([[0.5, 0.5], [0.5, 0.5]], states=["E", "U"])
    a, b = _panel(early, 200, 5).frame.reset_index(), _panel(late, 200, 5, seed=1).frame.reset_index()
    b["year"] = b["year"].apply(lambda p: p + 5)
    both = Dataset.from_frame(pd.concat([a, b]), time="year", entity="firm", freq="Y")
    h = transition_matrix(both, "rating", homogeneity=2).homogeneity
    assert h.pvalue < 1e-6 and h.groups == 2


def test_gaps_and_missing_states_break_a_sequence():
    df = pd.DataFrame({"firm": ["a"] * 5 + ["b"] * 3, "year": [2000, 2001, 2002, 2004, 2005, 2000, 2001, 2002],
                       "r": ["A", "B", "B", "A", "A", "A", None, "B"]})
    data = Dataset.from_frame(df, time="year", entity="firm", freq="Y")
    tm = transition_matrix(data, "r")
    # a: A->B, B->B, (gap 2002-2004), A->A; b: A->(missing), (missing)->B
    np.testing.assert_array_equal(tm.counts.to_numpy(), [[1, 1], [0, 1]])
    assert tm.transitions == 3
    with pytest.raises(SpecificationError, match="leaves out"):
        transition_matrix(data, "r", states=["A"])
    tm = transition_matrix(data, "r", states=["B", "A", "D"])
    assert tm.states == ("B", "A", "D") and np.isnan(tm.probabilities.loc["D"]).all()
    with pytest.raises(SpecificationError, match="no move from D"):
        tm.chain
    assert "Never left" in "\n".join(tm.summary().notes)


def test_homogeneity_by_a_series_and_output():
    truth = MarkovChain([[0.7, 0.3], [0.4, 0.6]], states=["E", "U"])
    data = _panel(truth, 50, 8)
    data = data.with_series(half=pd.Series((data.frame.index.get_level_values("year").year >= 2004).astype(float), index=data.frame.index))
    tm = transition_matrix(data, "rating", homogeneity="half")
    assert tm.homogeneity.by == "half" and tm.homogeneity.groups == 2
    assert tm.summary().title == "Transition matrix of rating"
    assert tm.matrix_table().columns == ["E", "U"]
    assert tm.provenance.nobs > 0 and tm.provenance.method["transitions"] == tm.transitions
    with pytest.raises(SpecificationError, match="homogeneity"):
        transition_matrix(data, "rating", homogeneity="nope")


# -- QuantEcon.py, recorded ------------------------------------------------------------------------------------------

QUANTECON = json.loads((Path(__file__).parent / "fixtures" / "reference" / "quantecon_markov.json").read_text(encoding="utf-8"))


@pytest.mark.reference("tauchen", ref="QuantEcon.py 0.13.1 quantecon.markov.tauchen (recorded, tests/fixtures/reference/quantecon_markov.py)",
                       what="transition matrix and grid for four AR(1)s, rho from -0.6 to 0.99", tol="1e-14")
@pytest.mark.reference("rouwenhorst", ref="QuantEcon.py 0.13.1 quantecon.markov.rouwenhorst (recorded, tests/fixtures/reference/quantecon_markov.py)",
                       what="transition matrix and grid for four AR(1)s, rho from -0.6 to 0.99", tol="1e-14")
@pytest.mark.parametrize("case", QUANTECON["discretised"], ids=lambda c: f"n{c['n']}-rho{c['rho']}")
def test_discretisations_match_quantecon(case):
    mean = case["mu"] / (1 - case["rho"])  # QuantEcon's mu is the intercept; pymetrix's mean the unconditional mean
    for name, fn in (("tauchen", tauchen), ("rouwenhorst", rouwenhorst)):
        ours = fn(case["n"], case["rho"], case["sigma"], mean=mean)
        np.testing.assert_allclose(ours.P, case[name]["P"], rtol=0, atol=1e-14, err_msg=name)
        np.testing.assert_allclose(ours.values[:, 0], case[name]["grid"], rtol=0, atol=1e-13, err_msg=name)


@pytest.mark.parametrize("name", sorted(QUANTECON["chains"]))
def test_chains_match_quantecon(name):
    ref = QUANTECON["chains"][name]
    mc = MarkovChain(ref["P"])
    index = lambda classes: sorted(sorted(int(s) - 1 for s in c) for c in classes)  # noqa: E731 - states are labelled 1..n
    assert index(mc.communication_classes()) == ref["communication_classes"]
    assert index(mc.recurrent_classes()) == ref["recurrent_classes"]
    assert mc.is_irreducible == ref["is_irreducible"] and mc.is_aperiodic == ref["is_aperiodic"]
    if ref["period"] is not None:
        assert mc.period == ref["period"]
    ours = mc.stationary_distributions().to_numpy().T
    theirs = np.array(ref["stationary"])
    order = lambda D: D[np.lexsort(D.T[::-1])]  # noqa: E731 - the same distributions in one order
    np.testing.assert_allclose(order(ours), order(theirs), rtol=0, atol=1e-14)


@pytest.mark.reference("transition_matrix", ref="QuantEcon.py 0.13.1 quantecon.estimate_mc (recorded, tests/fixtures/reference/quantecon_markov.py)",
                       what="maximum-likelihood transition matrix of a 500-step sequence of three states", tol="1e-15")
def test_estimated_matrix_matches_quantecon():
    ref = QUANTECON["estimate_mc"]
    tm = transition_matrix(ref["sequence"])
    assert [int(s) for s in tm.states] == ref["states"]
    np.testing.assert_allclose(tm.probabilities.to_numpy(), ref["P"], rtol=0, atol=1e-15)
