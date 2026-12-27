"""Replacements in compilation from quotes: the ``replaces`` and ``quality`` columns, the counts by aggregate and
method (never a product), the hedonic adjustment fitted on a small synthetic dataset (the design note's validation
item 7), class-mean imputation of replacements, the HICP's two-month limit reported as replacements due, the rule
sets, the errors, and linking."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Equation
from pymetrix.errors import DataError, SpecificationError
from pymetrix_official_stats import (Classification, ElementaryAggregate, PriceIndexSpec, QualityAdjustment, WeightSet,
                                     elementary_index, price_index)

SECRET = "OUTLET-4471-SECRETSHOP"
TREE = Classification(("1", "1.1", "1.2"), (None, "1", "1"), ("Goods", "Appliances", "Food"))
WEIGHTS = WeightSet({"1.1": 40.0, "1.2": 60.0}, weight_period="2025-12")
PERIODS = [str(p) for p in pd.period_range("2025-12", periods=8, freq="M")]


def _quotes(seed: int = 3) -> pd.DataFrame:
    """Aggregate 1.1: six appliances with capacity and steel, log price 4.8 + 0.17 capacity + 0.2 steel and a common
    monthly rise of 1 per cent, with noise; product 0 leaves after March 2026 and product 6 (larger, steel) replaces
    it from April, priced from March (an overlap). Aggregate 1.2: four foods, complete."""
    rng = np.random.default_rng(seed)
    rows = []
    chars = {j: (rng.uniform(6, 10), float(j % 2)) for j in range(6)}
    chars[6] = (11.5, 1.0)
    noise = {j: rng.normal(0, 0.04) for j in chars}
    for t, p in enumerate(PERIODS):
        for j, (capacity, steel) in chars.items():
            if (j == 0 and t > 3) or (j == 6 and t < 3):
                continue
            price = np.exp(4.8 + 0.17 * capacity + 0.2 * steel + noise[j] + 0.01 * t + rng.normal(0, 0.005))
            rows.append({"period": p, "aggregate": "1.1", "product": f"{SECRET}-{j}", "price": round(price, 4),
                         "capacity": round(capacity, 3), "steel": steel,
                         "replaces": f"{SECRET}-0" if j == 6 else None})
        for j in range(4):
            rows.append({"period": p, "aggregate": "1.2", "product": f"{SECRET}-f{j}",
                         "price": round((2 + j) * (1.004 + 0.001 * j) ** t, 4)})
    return pd.DataFrame(rows)


def _spec(quality, **kw) -> PriceIndexSpec:
    return PriceIndexSpec(TREE, aggregation="young", default=ElementaryAggregate(quality=quality), **kw)


def test_a_replacement_in_the_quotes_is_linked_in_and_counted():
    quotes = _quotes()
    cpi = price_index(_spec("overlap"), prices=quotes, weights=WEIGHTS)
    assert cpi.replacements().to_dict("records") == [{"aggregate": "1.1", "method": "overlap", "count": 1}]
    assert cpi.replacements(by_period=True)["period"].tolist() == ["2026-04"]
    detail = cpi.aggregates()
    assert detail.loc["1.1", "replaced"] == 1 and detail.loc["1.1", "quality adjusted"] == 0
    assert detail.loc["1.1", "quality adjustment"] == "overlap" and detail.loc["1.2", "replaced"] == 0
    assert cpi.provenance.resolved["replacements"] == {"overlap": 1}
    assert "replacements (overlap)" in str(cpi.summary())
    # by hand: the chained Jevons's April link compares product 6 with its own March price
    wide = quotes[quotes["aggregate"] == "1.1"].pivot(index="product", columns="period", values="price")
    april = [f"{SECRET}-{j}" for j in range(1, 7)]
    link = np.exp(np.mean(np.log(wide.loc[april, "2026-04"] / wide.loc[april, "2026-03"])))
    level = cpi.index("1.1")
    assert level["2026-04"] / level["2026-03"] == pytest.approx(link, rel=1e-12)
    # the old product is not imputed after it is replaced
    assert cpi.imputed().empty


def test_counts_never_name_a_product_or_give_a_price():
    quotes = _quotes()
    cpi = price_index(_spec(QualityAdjustment("hedonic", characteristics=("capacity", "steel"))), prices=quotes, weights=WEIGHTS)
    from pymetrix.codec import allow_module, decode, encode

    texts = [repr(cpi.provenance), str(cpi.summary()), cpi.aggregates().to_string(), cpi.replacements().to_csv(),
             cpi.replacements(by_period=True).to_csv(), cpi.counts.to_csv(), json.dumps(encode(cpi.spec))]
    for text in texts:
        assert SECRET not in text
        for price in quotes["price"].sample(30, random_state=1):
            assert f"{price:.4f}" not in text
    allow_module("pymetrix_official_stats")
    spec = _spec(QualityAdjustment("hedonic", equation={"const": 4.8, "capacity": 0.17}))
    assert decode(json.loads(json.dumps(encode(spec)))) == spec  # a setting saved by value, the equation as coefficients
    bad = quotes.copy()
    bad.loc[bad["product"] == f"{SECRET}-6", "replaces"] = f"{SECRET}-f1"  # a product of another aggregate
    with pytest.raises(DataError) as info:
        price_index(_spec("overlap"), prices=bad, weights=WEIGHTS)
    assert SECRET not in str(info.value)


def test_hedonic_adjustment_fitted_on_a_small_synthetic_dataset():
    """Validation item 7: log price on capacity and steel, fitted by least squares on the aggregate's quotes in March
    2026 (the month before the replacement takes over), predicts the replacement's March price; the April link
    compares its April price with that. Checked against numpy's least squares and, as a fitted pymetrix equation
    given to the adjustment, against Equation.fit."""
    quotes = _quotes()
    qa = QualityAdjustment("hedonic", characteristics=("capacity", "steel"))
    cpi = price_index(PriceIndexSpec(TREE, aggregation="young", default=ElementaryAggregate(quality=qa, chained=False)),
                      prices=quotes, weights=WEIGHTS)
    assert cpi.replacements().to_dict("records") == [{"aggregate": "1.1", "method": "hedonic", "count": 1}]
    assert cpi.aggregates().loc["1.1", "quality adjusted"] == 1
    march = quotes[(quotes["aggregate"] == "1.1") & (quotes["period"] == "2026-03")].set_index("product")
    X = np.c_[np.ones(len(march)), march[["capacity", "steel"]].to_numpy()]
    beta = np.linalg.lstsq(X, np.log(march["price"].to_numpy()), rcond=None)[0]
    new = march.loc[f"{SECRET}-6"]
    predicted = np.exp(beta @ [1.0, new["capacity"], new["steel"]])
    assert beta[1] == pytest.approx(0.17, abs=0.05) and beta[2] == pytest.approx(0.2, abs=0.1)  # seven products
    # the direct Jevons: the replacement's base price keeps March's index, b_6 = b_0 x predicted / p_0(March)
    wide = quotes[quotes["aggregate"] == "1.1"].pivot(index="product", columns="period", values="price")
    old = f"{SECRET}-0"
    base = wide[PERIODS[0]].copy()
    base[f"{SECRET}-6"] = base[old] * predicted / wide.loc[old, "2026-03"]
    keep = [f"{SECRET}-{j}" for j in range(1, 7)]
    for p in PERIODS[4:]:
        by_hand = np.exp(np.mean(np.log(wide.loc[keep, p] / base[keep]))) * 100
        assert cpi.index("1.1")[p] == pytest.approx(by_hand, rel=1e-10)
    # the same equation fitted with pymetrix and given to the adjustment
    data = Dataset.from_frame(march.reset_index()[["product", "price", "capacity", "steel"]], entity="product")
    fitted = Equation("log(price) ~ capacity + steel").fit(data)
    given = QualityAdjustment("hedonic", equation=fitted)
    assert given.form == "log" and given.characteristics == ("capacity", "steel")
    np.testing.assert_allclose([given.coefficients[k] for k in ("const", "capacity", "steel")], beta, rtol=1e-8)
    same = price_index(PriceIndexSpec(TREE, aggregation="young",
                                      default=ElementaryAggregate(quality=given, chained=False)), prices=quotes, weights=WEIGHTS)
    pd.testing.assert_frame_equal(same.levels, cpi.levels, rtol=1e-8)
    # adjustment: the old price scaled by the predicted ratio
    ratio = QualityAdjustment("hedonic", equation=fitted, hedonic="adjustment")
    adj = price_index(PriceIndexSpec(TREE, aggregation="young", default=ElementaryAggregate(quality=ratio, chained=False)),
                      prices=quotes, weights=WEIGHTS)
    z_old = march.loc[old]
    factor = np.exp(beta[1] * (new["capacity"] - z_old["capacity"]) + beta[2] * (new["steel"] - z_old["steel"]))
    base[f"{SECRET}-6"] = base[old] * factor
    by_hand = np.exp(np.mean(np.log(wide.loc[keep, PERIODS[-1]] / base[keep]))) * 100
    assert adj.index("1.1")[PERIODS[-1]] == pytest.approx(by_hand, rel=1e-8)


def test_class_mean_uses_this_periods_comparable_or_adjusted_replacements():
    """Two replacements in April: q replaces p by quantity adjustment (twice the size at 1.9 times the price: a 5 per
    cent fall), s replaces r by class mean, which takes q's adjusted change; with none of those, it falls back to
    bridged overlap (the other products' change)."""
    prices = pd.DataFrame({"Mar": [10.0, np.nan, 20.0, np.nan, 5.0], "Apr": [np.nan, 19.0, np.nan, 30.0, 5.5]},
                          index=["p", "q", "r", "s", "o"])
    attrs = pd.DataFrame({"size": [1.0, 2.0, np.nan, np.nan, np.nan]}, index=prices.index)
    index = elementary_index(prices, replacements={"q": ("p", "quantity"), "s": ("r", "class-mean")},
                             quality="overlap", attributes=attrs)
    assert sorted(index.attrs["replacements"]["method"]) == ["class-mean", "quantity"]
    assert index["Apr"] == pytest.approx(100 * np.exp(np.mean(np.log([0.95, 0.95, 1.1]))))
    alone = elementary_index(prices.drop(index=["p", "q"]), replacements={"s": "r"}, quality="class-mean")
    assert alone.attrs["replacements"]["method"].tolist() == ["bridged-overlap"]
    assert alone["Apr"] == pytest.approx(110.0)


def test_the_hicp_two_month_limit_reports_replacements_due():
    """Under hicp-2024 an estimated price is used for two months at most; a product still unpriced after that, and
    not replaced, is a replacement due. A replacement, or a seasonal aggregate, has none. Products 0 (from April) and
    2 (from February) go unreplaced."""
    quotes = _quotes().drop(columns=["replaces", "capacity", "steel"])
    gone = quotes[~((quotes["product"] == f"{SECRET}-2") & (quotes["period"] >= "2026-02"))]
    gone = gone[gone["product"] != f"{SECRET}-6"]
    spec = PriceIndexSpec(TREE, aggregation="young", link_month=12, rules="hicp-2024")
    cpi = price_index(spec, prices=gone, weights=WEIGHTS)
    detail = cpi.aggregates()
    assert detail.loc["1.1", "imputed"] == 4 and detail.loc["1.1", "replacements due"] == 2
    assert detail.loc["1.1", "left out"] == (len(PERIODS) - 4) + (len(PERIODS) - 6)
    assert cpi.provenance.resolved["replacements_due"] == 2
    assert "replacements due (an estimated price for at most two months" in str(cpi.summary())
    # replaced in June: linked in (the old price bridged over the months it was left out), nothing due
    later = pd.concat([gone, pd.DataFrame([{"period": p, "aggregate": "1.1", "product": "new", "price": 99.0 + t,
                                            "replaces": f"{SECRET}-2", "quality": "bridged-overlap"}
                                           for t, p in enumerate(PERIODS[6:])])], ignore_index=True)
    replaced = price_index(spec, prices=later, weights=WEIGHTS)
    assert replaced.aggregates().loc["1.1", "replacements due"] == 1  # product 0's
    assert replaced.replacements().to_dict("records") == [{"aggregate": "1.1", "method": "bridged-overlap", "count": 1}]
    np.testing.assert_allclose(replaced.index("1.1")[:6], cpi.index("1.1")[:6], rtol=1e-12)
    seasonal = PriceIndexSpec(TREE, aggregation="young", link_month=12, rules="hicp-2024",
                              aggregates=[ElementaryAggregate("1.1", seasonal=True)])
    assert price_index(seasonal, prices=gone, weights=WEIGHTS).aggregates().loc["1.1", "replacements due"] == 0


def test_the_cpi_manual_rule_set_refuses_link_to_show_no_change():
    with pytest.raises(SpecificationError, match="6.115"):
        _spec("link-to-show-no-change", rules="cpi-manual-2020")
    with pytest.raises(SpecificationError, match="6.115"):
        _spec(QualityAdjustment("overlap", fallback="link-to-show-no-change"), rules="cpi-manual-2020")
    quotes = _quotes().assign(quality=lambda q: np.where(q["replaces"].notna(), "link-to-show-no-change", None))
    with pytest.raises(SpecificationError, match="6.115"):
        price_index(_spec("overlap", rules="cpi-manual-2020"), prices=quotes, weights=WEIGHTS)
    assert price_index(_spec("overlap"), prices=quotes, weights=WEIGHTS).replacements()["method"].tolist() == ["link-to-show-no-change"]


def test_settings_and_errors():
    assert ElementaryAggregate(quality="quantity").quality == QualityAdjustment("quantity")
    with pytest.raises(SpecificationError, match="method is one of"):
        QualityAdjustment("guess")
    with pytest.raises(SpecificationError, match="fitted equation"):
        QualityAdjustment("hedonic")
    with pytest.raises(SpecificationError, match="terms are characteristics"):
        QualityAdjustment("hedonic", equation={"const": 1.0, "log(capacity)": 0.5})
    prices = pd.DataFrame({1: [1.0, np.nan, 2.0], 2: [np.nan, 1.2, 2.0]}, index=["a", "b", "c"])
    with pytest.raises(DataError, match="sizes"):
        elementary_index(prices, replacements={"b": "a"}, quality="quantity")
    with pytest.raises(DataError, match="option"):
        elementary_index(prices, replacements={"b": "a"}, quality="option-cost")
    with pytest.raises(DataError, match="replaced twice"):
        elementary_index(prices, replacements={"b": "a", "c": "a"})
    with pytest.raises(DataError, match="loop"):
        elementary_index(prices, replacements={"b": "a", "a": "b"})
    with pytest.raises(DataError, match="not priced in the aggregate"):
        elementary_index(prices, replacements={"b": "zz"})
    with pytest.raises(DataError, match="quality method is one of"):
        elementary_index(prices, replacements={"b": ("a", "guess")})


def test_a_chain_of_replacements_and_a_linked_index_keep_their_counts():
    """b replaces a, then c replaces b; comparable replacements chain their prices as one product's."""
    prices = pd.DataFrame({1: [1.0, np.nan, np.nan, 3.0], 2: [np.nan, 1.1, np.nan, 3.0], 3: [np.nan, np.nan, 1.21, 3.0]},
                          index=["a", "b", "c", "o"])
    index = elementary_index(prices, replacements={"b": "a", "c": "b"}, quality="comparable")
    np.testing.assert_allclose(index.to_numpy(), 100 * np.sqrt([1.0, 1.1, 1.21]))
    assert index.attrs["counts"]["replaced"].tolist() == [0, 1, 1]
    quotes = _quotes()
    old = price_index(_spec("overlap"), prices=quotes, weights=WEIGHTS)
    new = price_index(_spec("overlap", price_reference="2026-02"), prices=quotes, weights=WEIGHTS)
    linked = old.link(new, at="2026-02")
    assert linked.replacements().to_dict("records") == [{"aggregate": "1.1", "method": "overlap", "count": 1}]
