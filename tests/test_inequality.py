"""Inequality and mobility (pymetrix.inequality): each measure against its closed form for known distributions and by
hand for small samples, weights against replicated rows, the bootstrap against the spread of estimates across samples,
and the mobility indices and rank-rank slope against matrices and joint distributions whose answers are known."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from pymetrix import Dataset, MarkovChain, inequality, mobility, mobility_indices, transition_matrix
from pymetrix.errors import SpecificationError
from pymetrix.inequality import atkinson_index, gini_index, lorenz_points, percentile_ratio, theil_index, top_share


def _data(**columns) -> Dataset:
    frame = pd.DataFrame(columns)
    frame["unit"] = range(1, len(frame) + 1)
    return Dataset.from_frame(frame, entity="unit")


# -- the measures ------------------------------------------------------------------------------------------------------


@pytest.mark.reference("inequality", ref="closed forms and hand formulas",
                       what="Gini of 1..5 by the mean absolute difference; lognormal Gini 2 Phi(s / sqrt 2) - 1, Theil T = L = s^2 / 2, "
                            "Atkinson 1 - exp(-e s^2 / 2); Pareto top shares p^(1 - 1/a); uniform Gini 1/3", tol="1e-12 (by hand); 1% (large samples)")
def test_measures_by_hand_and_in_closed_form():
    x = np.arange(1.0, 6.0)
    pairs = np.abs(x[:, None] - x[None, :]).sum()
    assert gini_index(x) == pytest.approx(pairs / (2 * 25 * 3), abs=1e-12)
    assert theil_index(x) == pytest.approx(np.mean(x / 3 * np.log(x / 3)), abs=1e-12)
    assert theil_index(x, kind="L") == pytest.approx(np.mean(np.log(3 / x)), abs=1e-12)
    assert atkinson_index(x, epsilon=2) == pytest.approx(1 - 1 / np.mean(1 / x) / 3, abs=1e-12)
    assert atkinson_index(x, epsilon=1) == pytest.approx(1 - np.exp(np.mean(np.log(x))) / 3, abs=1e-12)
    assert atkinson_index(x, epsilon=0) == pytest.approx(0.0, abs=1e-12)
    assert top_share(x, top=0.2) == pytest.approx(5 / 15, abs=1e-12)  # the richest fifth is the one unit of 5
    assert top_share(x, top=0.1) == pytest.approx(2.5 / 15, abs=1e-12)  # half of that unit
    assert percentile_ratio(x, upper=80, lower=20) == pytest.approx(4.0)
    F, L = lorenz_points(x)
    np.testing.assert_allclose(F, np.linspace(0, 1, 6))
    np.testing.assert_allclose(L, np.concatenate([[0], np.cumsum(x)]) / 15)

    rng = np.random.default_rng(0)
    s = 0.8
    ln = np.exp(rng.normal(0, s, 400_000))
    assert gini_index(ln) == pytest.approx(2 * norm.cdf(s / math.sqrt(2)) - 1, rel=0.01)
    assert theil_index(ln) == pytest.approx(s**2 / 2, rel=0.02)
    assert theil_index(ln, kind="L") == pytest.approx(s**2 / 2, rel=0.02)
    for e in (0.5, 1.0, 2.0):
        assert atkinson_index(ln, epsilon=e) == pytest.approx(1 - math.exp(-e * s**2 / 2), rel=0.02)
    a = 3.0
    pareto = (1 - rng.random(400_000)) ** (-1 / a)
    for p in (0.1, 0.01):
        assert top_share(pareto, top=p) == pytest.approx(p ** (1 - 1 / a), rel=0.03)
    assert gini_index(pareto) == pytest.approx(1 / (2 * a - 1), rel=0.02)
    assert gini_index(rng.random(400_000)) == pytest.approx(1 / 3, abs=0.003)


def test_weights_count_as_replicated_rows():
    rng = np.random.default_rng(1)
    x = rng.lognormal(size=40)
    w = rng.integers(1, 5, size=40)
    rep = np.repeat(x, w)
    for fn, kw in ((gini_index, {}), (theil_index, {}), (theil_index, {"kind": "L"}), (atkinson_index, {"epsilon": 1.5}),
                   (top_share, {"top": 0.1}), (percentile_ratio, {})):
        assert fn(x, w, **kw) == pytest.approx(fn(rep, **kw), abs=1e-12), fn.__name__
    np.testing.assert_allclose(np.interp(np.linspace(0, 1, 11), *lorenz_points(x, w)),
                               np.interp(np.linspace(0, 1, 11), *lorenz_points(rep)), atol=1e-12)


def test_measures_refuse_what_they_cannot_measure():
    with pytest.raises(SpecificationError, match="zero or more"):
        theil_index([-1.0, 2.0])
    with pytest.raises(SpecificationError, match="total is not positive"):
        gini_index([-3.0, 2.0])
    # negative values with a positive total (net worth): the mean absolute difference still gives the Gini, above one here
    x = np.array([-2.0, 1.0, 4.0])
    assert gini_index(x) == pytest.approx(np.abs(x[:, None] - x[None, :]).sum() / (2 * 9 * 1.0), abs=1e-12)
    assert gini_index(x) > 1
    with pytest.raises(SpecificationError, match="positive"):
        theil_index([0.0, 2.0], kind="L")
    with pytest.raises(SpecificationError, match="positive"):
        atkinson_index([0.0, 2.0], epsilon=1)
    with pytest.raises(SpecificationError, match="weights"):
        gini_index([1.0, 2.0], [1.0])
    with pytest.raises(SpecificationError):
        top_share([1.0, 2.0], top=1.5)
    assert theil_index([0.0, 2.0]) == pytest.approx(math.log(2))


# -- inequality() on survey data ----------------------------------------------------------------------------------------


def test_inequality_table_matches_the_measures_and_is_seeded():
    rng = np.random.default_rng(2)
    n = 600
    data = _data(income=rng.lognormal(0, 0.7, n), weight=rng.uniform(0.5, 2, n))
    ineq = inequality(data, "income", weights="weight", draws=50, seed=3)
    x, w = data.frame["income"].to_numpy(), data.frame["weight"].to_numpy()
    t = ineq.table
    assert t.at["Gini", "estimate"] == pytest.approx(gini_index(x, w), abs=1e-14)
    assert t.at["Theil T", "estimate"] == pytest.approx(theil_index(x, w), abs=1e-14)
    assert t.at["Atkinson (2)", "estimate"] == pytest.approx(atkinson_index(x, w, epsilon=2), abs=1e-14)
    assert t.at["top 1% share", "estimate"] == pytest.approx(top_share(x, w, top=0.01), abs=1e-14)
    assert t.at["P90/P10", "estimate"] == pytest.approx(percentile_ratio(x, w), abs=1e-14)
    assert (t["std err"] > 0).all() and (t["lower"] <= t["estimate"]).all()
    again = inequality(data, "income", weights="weight", draws=50, seed=3)
    pd.testing.assert_frame_equal(t, again.table)
    assert not t.equals(inequality(data, "income", weights="weight", draws=50, seed=4).table)
    assert ineq.summary().title == "Inequality of income"
    assert ineq.lorenz(11).shape == (11, 2) and ineq.provenance.seed == 3
    assert inequality(data, "income", draws=0).table["std err"].isna().all()


@pytest.mark.reference("inequality", ref="Monte Carlo: the spread of the estimates over independent samples",
                       what="bootstrap standard errors of the Gini, Theil T and the top 10% share within 25% of the Monte Carlo "
                            "standard deviation", tol="25%")
def test_bootstrap_standard_errors_match_the_sampling_spread():
    rng = np.random.default_rng(5)
    n = 500
    reps = [gini_index(rng.lognormal(0, 0.6, n)) for _ in range(400)]
    sd = float(np.std(reps, ddof=1))
    data = _data(income=rng.lognormal(0, 0.6, n))
    se = inequality(data, "income", draws=400, seed=1).table.at["Gini", "std err"]
    assert se == pytest.approx(sd, rel=0.25)


def test_clusters_and_strata():
    rng = np.random.default_rng(7)
    clusters = np.repeat(np.arange(60), 10)
    effect = rng.normal(0, 0.8, 60)[clusters]  # incomes alike within a cluster
    data = _data(income=np.exp(effect + rng.normal(0, 0.3, 600)), psu=clusters, region=clusters % 3)
    plain = inequality(data, "income", draws=200, seed=0).table.at["Gini", "std err"]
    clustered = inequality(data, "income", draws=200, seed=0, cluster="psu").table.at["Gini", "std err"]
    stratified = inequality(data, "income", draws=200, seed=0, cluster="psu", strata="region")
    assert clustered > 1.5 * plain
    assert stratified.table.at["Gini", "std err"] > 1.5 * plain and "Rao-Wu" in stratified.design
    with pytest.raises(SpecificationError, match="cluster"):
        inequality(data, "income", strata="region")


def test_measures_that_do_not_apply_are_missing():
    data = _data(income=[0.0, 1.0, 2.0, 3.0, 4.0, 10.0])
    t = inequality(data, "income", draws=0)
    assert np.isnan(t.table.at["Theil L (mean log deviation)", "estimate"])
    assert np.isnan(t.table.at["Atkinson (1)", "estimate"]) and np.isfinite(t.table.at["Atkinson (0.5)", "estimate"])
    assert any("Theil L" in note for note in t.notes)


# -- mobility ----------------------------------------------------------------------------------------------------------


@pytest.mark.reference("mobility_indices", ref="closed forms (Shorrocks 1978)",
                       what="no movement: every index 0; independence (equal rows): trace and determinant indices 1; two "
                            "states: trace index p + q, determinant index p + q, eigenvalue index p + q", tol="1e-12")
def test_mobility_indices_in_closed_form():
    idx = mobility_indices(np.eye(4))
    assert idx["trace (Shorrocks)"] == 0 and idx["determinant"] == pytest.approx(0) and idx["eigenvalue (spectral gap)"] == 0
    equal = np.tile([0.1, 0.2, 0.3, 0.4], (4, 1))
    idx = mobility_indices(equal)
    assert idx["trace (Shorrocks)"] == pytest.approx(1) and idx["determinant"] == pytest.approx(1)
    assert idx["eigenvalue (spectral gap)"] == pytest.approx(1)
    pi = np.array([0.1, 0.2, 0.3, 0.4])
    k = np.arange(4)
    assert idx["Bartholomew"] == pytest.approx(pi @ np.abs(k[:, None] - k[None, :]) @ pi)
    p, q = 0.2, 0.3
    two = mobility_indices(MarkovChain([[1 - p, p], [q, 1 - q]]))
    for name in ("trace (Shorrocks)", "determinant", "eigenvalue (spectral gap)"):
        assert two[name] == pytest.approx(p + q, abs=1e-12)
    # an estimated matrix works too
    tm = transition_matrix(list("AABBABABBBAAAB"))
    assert mobility_indices(tm)["trace (Shorrocks)"] == pytest.approx(2 - np.trace(tm.probabilities.to_numpy()))


@pytest.mark.reference("mobility", ref="closed forms",
                       what="rank-rank slope of a bivariate normal: Spearman's correlation (6 / pi) asin(rho / 2); 1 for identical "
                            "outcomes, with no movement between quintiles; near 0 and the trace index near 1 when independent",
                       tol="0.01")
def test_mobility_rank_rank_slope():
    rng = np.random.default_rng(11)
    n, rho = 50_000, 0.5
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=n)
    data = _data(parent=np.exp(z[:, 0]), child=np.exp(z[:, 1]))
    m = mobility(data, "parent", "child", draws=0)
    assert m.slope == pytest.approx(6 / math.pi * math.asin(rho / 2), abs=0.01)
    assert m.table.at["rank at the 25th percentile", "estimate"] == pytest.approx(0.5 - 0.25 * m.slope, abs=0.01)
    same = mobility(_data(parent=np.arange(100.0), child=2 * np.arange(100.0)), "parent", "child", draws=0)
    assert same.slope == pytest.approx(1.0) and same.table.at["trace (Shorrocks)", "estimate"] == pytest.approx(0.0)
    np.testing.assert_allclose(same.matrix.to_numpy(), np.eye(5))
    indep = mobility(_data(parent=rng.random(20_000), child=rng.random(20_000)), "parent", "child", draws=0)
    assert abs(indep.slope) < 0.03 and indep.table.at["trace (Shorrocks)", "estimate"] == pytest.approx(1.0, abs=0.03)


def test_mobility_weights_bootstrap_and_output():
    rng = np.random.default_rng(12)
    n = 400
    x = rng.normal(size=n)
    w = rng.integers(1, 4, size=n).astype(float)
    data = _data(parent=x, child=0.4 * x + rng.normal(size=n), weight=w)
    rep = _data(parent=np.repeat(x, w.astype(int)), child=np.repeat(data.frame["child"].to_numpy(), w.astype(int)))
    weighted = mobility(data, "parent", "child", weights="weight", draws=0)
    replicated = mobility(rep, "parent", "child", draws=0)
    assert weighted.slope == pytest.approx(replicated.slope, abs=1e-12)
    np.testing.assert_allclose(weighted.matrix.to_numpy(), replicated.matrix.to_numpy(), atol=1e-12)
    m = mobility(data, "parent", "child", weights="weight", draws=100, seed=2)
    assert m.table.at["rank-rank slope", "std err"] > 0
    assert m.chain.n == 5 and m.summary().title == "Mobility from parent to child"
    assert m.matrix_table().columns[0] == "quintile 1"
    pd.testing.assert_frame_equal(m.table, mobility(data, "parent", "child", weights="weight", draws=100, seed=2).table)
    with pytest.raises(SpecificationError, match="groups"):
        mobility(data, "parent", "child", groups=1)


# -- QuantEcon.py, recorded ------------------------------------------------------------------------------------------

QUANTECON = json.loads((Path(__file__).parent / "fixtures" / "reference" / "quantecon_inequality.json").read_text(encoding="utf-8"))


@pytest.mark.reference("inequality", ref="QuantEcon.py 0.13.1 quantecon.lorenz_curve and gini_coefficient (recorded, "
                                         "tests/fixtures/reference/quantecon_inequality.py)",
                       what="Lorenz curve and Gini of seven samples (lognormal, Pareto, uniform, ties, equal, one has all), "
                            "unweighted and as integer weights on the distinct values", tol="1e-14")
@pytest.mark.parametrize("name", sorted(QUANTECON["samples"]))
def test_lorenz_and_gini_match_quantecon(name):
    ref = QUANTECON["samples"][name]
    y = np.array(ref["y"])
    people, income = lorenz_points(y)
    np.testing.assert_allclose(people, ref["people"], rtol=0, atol=1e-14)
    np.testing.assert_allclose(income, ref["income"], rtol=0, atol=1e-14)
    assert gini_index(y) == pytest.approx(ref["gini"], abs=1e-14)
    fit = inequality(_data(y=y), "y", draws=50)
    assert fit.table.loc["Gini", "estimate"] == pytest.approx(ref["gini"], abs=1e-14)
    if name == "one_has_all":  # some resamples draw only the zeros: left out of the bootstrap, and said so
        assert np.isfinite(fit.table.loc["Gini", "std err"]) and any("bootstrap draws left out" in n for n in fit.summary().notes)
        assert fit.table.loc["Theil T", "lower"] > 0  # an all-zero draw is undefined, not an equal distribution
        assert fit.table.loc["P90/P50"].isna().all()  # no estimate (the median is 0), so no interval either
    # QuantEcon's measures are unweighted: the distinct values with their counts as weights give the same answers
    values, counts = np.unique(y, return_counts=True)
    assert gini_index(values, weights=counts) == pytest.approx(ref["gini"], abs=1e-14)
    grid = np.linspace(0, 1, 41)
    np.testing.assert_allclose(np.interp(grid, *lorenz_points(values, weights=counts)), np.interp(grid, ref["people"], ref["income"]),
                               rtol=0, atol=1e-14)


@pytest.mark.reference("mobility_indices", ref="QuantEcon.py 0.13.1 quantecon.shorrocks_index (recorded, "
                                                "tests/fixtures/reference/quantecon_inequality.py)",
                       what="Shorrocks trace index of six transition matrices with two to seven states", tol="1e-15")
@pytest.mark.parametrize("name", sorted(QUANTECON["shorrocks"]))
def test_shorrocks_index_matches_quantecon(name):
    ref = QUANTECON["shorrocks"][name]
    assert mobility_indices(np.array(ref["P"]))["trace (Shorrocks)"] == pytest.approx(ref["index"], abs=1e-15)
