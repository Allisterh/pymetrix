"""Properties of the index formulas and of the compilation, on random prices (no published numbers needed): the
axiomatic tests (CPI Manual 2020, chapter 8; Consumer Price Index Manual: Theory, 2025, chapter 6), consistency in
aggregation, contributions that add up, and the Lowe index against pymetrix's own (an independent implementation)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import price_index as core_price_index
from pymetrix_official_stats import (Classification, ElementaryAggregate, PriceIndexSpec, WeightSet, elementary_index,
                                     price_index)

SEEDS = range(8)


def _prices(seed: int, n: int = 9, periods: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    p = np.exp(rng.normal(1.0, 0.4, (n, 1)) + np.cumsum(rng.normal(0.0, 0.08, (n, periods)), axis=1))
    return pd.DataFrame(p, columns=[f"t{t}" for t in range(periods)])


@pytest.mark.parametrize("seed", SEEDS)
def test_time_reversal_jevons_and_dutot_pass_carli_fails_upward(seed):
    p = _prices(seed, periods=2)
    back = p[["t1", "t0"]]
    for formula in ("jevons", "dutot"):
        there = elementary_index(p, formula, chained=False).iloc[-1] / 100
        again = elementary_index(back, formula, chained=False).iloc[-1] / 100
        assert there * again == pytest.approx(1.0, rel=1e-12)
    there = elementary_index(p, "carli", chained=False).iloc[-1] / 100
    again = elementary_index(back, "carli", chained=False).iloc[-1] / 100
    assert there * again > 1.0  # the mean of relatives times the mean of their inverses: at least 1 (Jensen)


@pytest.mark.parametrize("seed", SEEDS)
def test_transitivity_and_proportionality(seed):
    p = _prices(seed)
    for formula in ("jevons", "dutot"):  # direct and chained agree on complete prices
        np.testing.assert_allclose(elementary_index(p, formula, chained=True), elementary_index(p, formula, chained=False),
                                   rtol=1e-12)
    scaled = p.copy()
    scaled["t5"] = scaled["t0"] * 1.07  # every price 7 per cent above the base
    for formula in ("jevons", "dutot", "carli"):
        assert elementary_index(scaled, formula, chained=False)["t5"] == pytest.approx(107.0)
    w = np.random.default_rng(seed).uniform(0.1, 1.0, len(p))
    for formula in ("laspeyres", "geometric_laspeyres"):
        assert elementary_index(scaled, formula, chained=False, weights=w)["t5"] == pytest.approx(107.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_price_bounce_drives_the_chained_carli_up(seed):
    """Prices switched between varieties and back (the Manual's price bouncing, paragraph 8.25): the chained Carli
    drifts up, Jevons and Dutot return to 100."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(1, 10, 6)
    order = rng.permutation(6)
    while (order == np.arange(6)).all():
        order = rng.permutation(6)
    p = pd.DataFrame(np.column_stack([base, base[order], base, base[order], base]), columns=list("abcde"))
    assert elementary_index(p, "carli")["e"] > 100.0
    assert elementary_index(p, "jevons")["e"] == pytest.approx(100.0)
    assert elementary_index(p, "dutot")["e"] == pytest.approx(100.0)
    assert elementary_index(p, "carli", chained=False)["e"] == pytest.approx(100.0)


def _tree() -> Classification:
    return Classification.from_codes(["1", "11", "111", "112", "12", "121", "2", "21", "211", "212", "213", "3"])


def _random_index(seed: int, aggregation: str):
    rng = np.random.default_rng(seed)
    tree = _tree()
    leaves = tree.leaves
    periods = pd.period_range("2025-12", periods=14, freq="M")
    levels = np.exp(np.cumsum(np.r_[[np.zeros(len(leaves))], rng.normal(0.003, 0.01, (13, len(leaves)))], axis=0))
    elementary = pd.DataFrame(levels * 100, index=periods, columns=list(leaves))
    weights = WeightSet(dict(zip(leaves, rng.uniform(1, 50, len(leaves)), strict=True)), weight_period="2025-12")
    return tree, price_index(PriceIndexSpec(tree, aggregation=aggregation), elementary=elementary, weights=weights)


@pytest.mark.parametrize("aggregation", ["young", "geometric"])
@pytest.mark.parametrize("seed", SEEDS)
def test_a_level_computed_directly_equals_one_built_from_its_parts(seed, aggregation):
    tree, cpi = _random_index(seed, aggregation)
    w = cpi.weights_used["weight"]
    for code in (tree.root, *tree.codes):
        kids = tree.children(code)
        if not kids:
            continue
        ww = w[list(kids)].to_numpy() / w[list(kids)].sum()
        parts = cpi.levels[list(kids)].to_numpy()
        built = np.exp(np.log(parts) @ ww) if aggregation == "geometric" else parts @ ww
        np.testing.assert_allclose(cpi.levels[code].to_numpy(), built, rtol=1e-12)
    assert w[tree.root] == pytest.approx(100.0)
    assert sum(w[c] for c in tree.codes_at(1)) == pytest.approx(100.0)


@pytest.mark.parametrize("aggregation", ["young", "geometric"])
@pytest.mark.parametrize("seed", SEEDS)
def test_contributions_add_up_to_the_change(seed, aggregation):
    tree, cpi = _random_index(seed, aggregation)
    for level in (1, 2, 3):
        for over in (1, 12):
            c = cpi.contributions("2027-01", over=over, level=level)
            assert c["contribution"].sum() == pytest.approx(c.attrs["total"], abs=1e-10)
            assert c.attrs["total"] == pytest.approx(cpi.change("2027-01", over))
            assert c["share"].sum() == pytest.approx(100.0)
    assert set(cpi.contributions("2027-01", level=1).index) == {"1", "2", "3"}


@pytest.mark.parametrize("seed", SEEDS)
def test_contributions_across_a_link_add_up(seed):
    tree, old = _random_index(seed, "young")
    _, new = _random_index(seed + 100, "young")
    new_levels = new.levels.copy()
    new_levels.index = pd.period_range("2026-12", periods=len(new_levels), freq="M")
    later = price_index(PriceIndexSpec(tree, aggregation="young"), elementary=new_levels[list(tree.leaves)],
                        weights=WeightSet(new.weights.weights * np.linspace(0.5, 2, 7), weight_period="2026"))
    linked = old.link(later, at="2026-12")
    assert len(linked.periods) == 13 + 13  # the old series to the link month, the new one after it
    for when, over in (("2027-06", 12), ("2027-01", 1), ("2026-12", 12), ("2027-12", 12)):
        c = linked.contributions(when, over=over, level=1)
        assert c["contribution"].sum() == pytest.approx(c.attrs["total"], abs=1e-10)
        assert c.attrs["total"] == pytest.approx(linked.change(when, over))
    # after the link, the series moves as the new one does
    np.testing.assert_allclose(linked.all_items["2026-12":].pct_change().dropna().to_numpy(),
                               later.all_items.pct_change().dropna().to_numpy(), rtol=0, atol=1e-13)


@pytest.mark.parametrize("seed", SEEDS)
def test_lowe_against_pymetrix_core(seed):
    """One price per elementary aggregate: the Lowe index with weights price-updated from b to 0 is pymetrix's
    price_index(formula="lowe") with b's quantities, sum p_t q_b / sum p_0 q_b (CPI Manual 2020, equation 9.9)."""
    rng = np.random.default_rng(seed)
    codes = ["a", "b", "c", "d", "e"]
    periods = pd.period_range("2023-01", "2026-06", freq="M")
    prices = pd.DataFrame(np.exp(np.cumsum(rng.normal(0.004, 0.02, (len(periods), 5)), axis=0)), index=periods,
                          columns=codes)
    q_b = rng.uniform(1, 10, 5)
    pb = prices.loc["2023"].mean()
    expenditure = WeightSet(pd.Series(pb.to_numpy() * q_b, index=codes), weight_period="2023")
    lowe = expenditure.price_updated(prices, to="2024-12")
    quotes = pd.DataFrame([{"period": p, "aggregate": c, "product": "only", "price": prices.at[p, c]}
                           for p in periods for c in codes])
    tree = Classification(tuple(codes), (None,) * 5)
    cpi = price_index(PriceIndexSpec(tree, aggregation="lowe", price_reference="2024-12"), prices=quotes, weights=lowe)
    quantities = pd.DataFrame(np.tile(q_b, (len(periods), 1)), index=periods, columns=codes)
    core = core_price_index(prices, quantities, formula="lowe", weight_period="2023", base="2024-12")
    np.testing.assert_allclose(cpi.all_items.to_numpy(), core.loc["2024-12":].to_numpy(), rtol=1e-10)


def test_strata_combine_by_the_formulas_mean():
    """Two strata with weights 0.7 and 0.3: a Jevons aggregate's index is the weighted geometric mean of the strata's
    Jevons indices; a Dutot one's the weighted arithmetic mean of theirs."""
    rng = np.random.default_rng(3)
    p = _prices(5, n=8)
    strata = np.array(["u", "r"] * 4)
    quotes = p.assign(product=[f"x{i}" for i in range(8)], stratum=strata).melt(
        id_vars=["product", "stratum"], var_name="period", value_name="price")
    quotes["period"] = quotes["period"].map(lambda t: f"2025-{int(t[1:]) + 1:02d}")
    quotes["aggregate"] = "A"
    tree = Classification(("A",), (None,))
    for formula, geometric in (("jevons", True), ("dutot", False)):
        ea = ElementaryAggregate("A", formula=formula, strata={"u": 0.7, "r": 0.3})
        cpi = price_index(PriceIndexSpec(tree, aggregates=[ea], aggregation="young"), prices=quotes,
                          weights=WeightSet({"A": 1.0}, weight_period="2025-01"))
        u = elementary_index(p[strata == "u"], formula).to_numpy()
        r = elementary_index(p[strata == "r"], formula).to_numpy()
        expected = np.exp(0.7 * np.log(u) + 0.3 * np.log(r)) if geometric else 0.7 * u + 0.3 * r
        np.testing.assert_allclose(cpi.index("A").to_numpy(), expected, rtol=1e-12)
    del rng


def test_an_imputed_price_is_used_at_most_max_imputed_periods():
    p = _prices(1, n=5, periods=8)
    p.iloc[0, 2:6] = np.nan  # missing for four periods, then back
    out = elementary_index(p, "jevons", imputation="class-mean", max_imputed=2)
    counts = out.attrs["counts"]
    assert counts["imputed"].tolist() == [0, 0, 1, 1, 0, 0, 0, 0]
    assert counts["left_out"].tolist() == [0, 0, 0, 0, 1, 1, 0, 0]
    unlimited = elementary_index(p, "jevons", imputation="class-mean").attrs["counts"]
    assert unlimited["imputed"].sum() == 4 and unlimited["left_out"].sum() == 0


def test_carry_forward_biases_towards_no_change():
    """Carrying the last price forward holds the missing product's relative at 1 (paragraph 8.56: it 'biases the
    resulting index toward zero change'); class-mean imputation moves it with the others."""
    p = _prices(2, n=6, periods=4)
    p.loc[:, "t2"] = p["t1"] * 1.10
    p.iloc[0, 2] = np.nan
    carried = elementary_index(p, "jevons", imputation="carry-forward")["t2"] / elementary_index(p, "jevons")["t1"]
    imputed = elementary_index(p, "jevons", imputation="class-mean")["t2"] / elementary_index(p, "jevons")["t1"]
    assert imputed == pytest.approx(1.10)
    assert 1.0 < carried < 1.10
