"""Compiling from price quotes: the classification and weight set, the example data, imputation and the fallbacks,
reference periods, the result's verbs, the recorded call, and that no price or product identifier leaves the
computation (docs/design/official-statistics.md, section 3.6)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.errors import DataError, SpecificationError
from pymetrix_official_stats import (PLUGIN, Classification, ElementaryAggregate, PriceIndex, PriceIndexSpec, WeightSet,
                                     price_index)
from pymetrix_official_stats.datasets import example_classification, example_quotes, example_weights

SECRET_OUTLET = "OUTLET-7731-SHOPNAME"


def _quotes(seed: int = 0, months: int = 14, missing: bool = True) -> pd.DataFrame:
    """Two divisions, three elementary aggregates, five products each, prices with odd decimals (so that a leaked
    value would be found by its text)."""
    rng = np.random.default_rng(seed)
    periods = pd.period_range("2025-12", periods=months, freq="M")
    rows = []
    for k, code in enumerate(("1.1", "1.2", "2.1")):
        for j in range(5):
            level = 10 + 3 * k + j + rng.uniform(0.1234, 0.9876)
            for t, p in enumerate(periods):
                if missing and code == "1.1" and j == 0 and t in (3, 4):
                    continue
                rows.append({"period": str(p), "aggregate": code, "product": f"{SECRET_OUTLET}-{code}-{j}",
                             "stratum": "a" if j % 2 else "b", "price": round(level * (1 + 0.004 * t) ** (k + 1), 4)})
    return pd.DataFrame(rows)


TREE = Classification(("1", "1.1", "1.2", "2", "2.1"), (None, "1", "1", None, "2"), ("Food", "Bread", "Meat",
                                                                                      "Transport", "Fuel"))
WEIGHTS = WeightSet({"1.1": 30.0, "1.2": 45.0, "2.1": 25.0}, weight_period="2025-12", source="test survey")


def test_the_classification_reads_its_tree():
    c = Classification.from_codes(["01", "01.1", "01.1.1", "01.1.2", "01.2", "02"], labels=list("abcdef"))
    assert c.leaves == ("01.1.1", "01.1.2", "01.2", "02")
    assert c.parent("01.1.1") == "01.1" and c.parent("01") is None or c.parent("01") == c.root
    assert c.level("01.1.1") == 3 and c.codes_at(1) == ("01", "02") and c.depth == 3
    assert c.partition(2) == {"01.1": ("01.1.1", "01.1.2"), "01.2": ("01.2",), "02": ("02",)}
    assert c.ancestors("01.1.2") == ("01.1", "01", "all") and c.label("all") == "All items"
    table = pd.DataFrame({"code": ["A", "B", "A1"], "label": ["a", "b", "a1"], "parent": ["", "", "A"]})
    assert Classification.read(table).leaves == ("B", "A1")
    with pytest.raises(SpecificationError, match="parents that are not codes"):
        Classification(("A",), ("Z",))
    with pytest.raises(SpecificationError, match="twice"):
        Classification(("A", "A"), (None, None))


def test_a_weight_set_says_its_periods_and_refuses_bad_weights():
    w = WeightSet({"a": 1, "b": 3}, weight_period=2023, source="HBS")
    assert w.weight_period == "2023" and not w.updated and w.shares().tolist() == [25.0, 75.0]
    assert w.describe() == {"weight_period": "2023", "price_reference_period": None, "source": "HBS",
                            "kind": "expenditure", "codes": 2}
    with pytest.raises(DataError, match="negative"):
        WeightSet({"a": -1}, weight_period="2023")
    with pytest.raises(SpecificationError, match="weight reference period"):
        WeightSet({"a": 1}, weight_period="")
    prices = pd.DataFrame({"a": [100.0, 110.0], "b": [100.0, 100.0]}, index=pd.PeriodIndex(["2023-06", "2024-12"], freq="M"))
    up = w.price_updated(prices, to="2024-12")
    assert up.updated and up.price_reference_period == "2024-12"
    assert up.weights.to_dict() == pytest.approx({"a": 110 / 410 * 100, "b": 300 / 410 * 100})
    with pytest.raises(SpecificationError, match="already price-updated"):
        up.price_updated(prices, to="2024-12")
    # dates, read as periods, would be periods of a second: refused, as price_index refuses them
    dated = prices.set_axis(pd.DatetimeIndex(["2023-06-01", "2024-12-01"]))
    with pytest.raises(DataError, match="are dates"):
        w.price_updated(dated, to="2024-12")
    with pytest.raises(DataError, match="are dates"):
        w.price_updated(dated.set_axis([d.date() for d in dated.index]), to="2024-12")


def test_compiles_from_quotes_with_imputation_counted():
    cpi = price_index(PriceIndexSpec(TREE, aggregation="young"), prices=_quotes(), weights=WEIGHTS)
    assert isinstance(cpi, PriceIndex) and list(cpi.levels.columns) == ["all", "1", "1.1", "1.2", "2", "2.1"]
    assert cpi.all_items.iloc[0] == pytest.approx(100.0)
    imputed = cpi.imputed()
    assert imputed.to_dict("records") == [{"aggregate": "1.1", "method": "class-mean", "count": 2}]
    by_period = cpi.imputed(by_period=True)
    assert by_period["period"].tolist() == ["2026-03", "2026-04"]
    assert cpi.weights_used["weight"].to_dict() == pytest.approx({"1": 75, "1.1": 30, "1.2": 45, "2": 25, "2.1": 25,
                                                                  "all": 100})
    assert cpi.table(level=1).columns.tolist() == ["1", "2"]
    assert cpi.to_frame().equals(cpi.levels)


def test_the_result_never_carries_a_price_or_a_product():
    quotes = _quotes()
    cpi = price_index(PriceIndexSpec(TREE, aggregation="young"), prices=quotes, weights=WEIGHTS)
    from pymetrix.codec import encode

    texts = [repr(cpi.provenance), json.dumps(encode(cpi.spec)), str(cpi.summary()), repr(cpi),
             cpi.counts.to_csv(), cpi.imputed(by_period=True).to_csv()]
    for text in texts:
        assert SECRET_OUTLET not in text
        for price in quotes["price"].sample(40, random_state=0):
            assert f"{price:.4f}" not in text and repr(price) not in text
    assert len(cpi.provenance.resolved["data_fingerprint"]) == 64
    assert cpi.provenance.resolved["quotes"] == len(quotes) and cpi.provenance.resolved["products"] == 15
    bad = pd.concat([quotes, quotes.iloc[[0]]])  # a quote given twice: the message counts, it names no product
    with pytest.raises(DataError) as info:
        price_index(PriceIndexSpec(TREE, aggregation="young"), prices=bad, weights=WEIGHTS)
    assert "1 prices are given twice" in str(info.value) and SECRET_OUTLET not in str(info.value)


def test_a_dataset_of_quotes_gives_the_same_index():
    quotes = _quotes()
    frame = quotes.assign(period=pd.PeriodIndex(quotes["period"], freq="M"))
    data = Dataset.from_frame(frame, time="period", entity=["aggregate", "product"], freq="M")
    spec = PriceIndexSpec(TREE, aggregation="young")
    pd.testing.assert_frame_equal(price_index(spec, prices=data, weights=WEIGHTS).levels, price_index(spec, prices=quotes, weights=WEIGHTS).levels)


def test_an_unpriced_aggregate_moves_with_the_level_above_or_is_refused():
    quotes = _quotes(missing=False)
    quotes = quotes[~((quotes["aggregate"] == "1.2") & (quotes["period"] == "2026-02"))]
    cpi = price_index(PriceIndexSpec(TREE, aggregation="young"), prices=quotes, weights=WEIGHTS)
    assert cpi.imputed().to_dict("records") == [{"aggregate": "1.2", "method": "higher-level", "count": 1}]
    bread = cpi.index("1.1")
    meat = cpi.index("1.2")
    assert meat["2026-02"] / meat["2026-01"] == pytest.approx(bread["2026-02"] / bread["2026-01"])  # its sibling's
    # priced again in March: from January's level by the prices' own change since January, not on top of the filled
    # February (which would carry the imputation on)
    m = quotes[quotes["aggregate"] == "1.2"].pivot(index="product", columns="period", values="price")
    jevons = float(np.exp(np.log(m["2026-03"] / m["2026-01"]).mean()))
    assert meat["2026-03"] / meat["2026-01"] == pytest.approx(jevons)
    refuse = PriceIndexSpec(TREE, aggregates=[ElementaryAggregate("1.2", fallback="error")], aggregation="young")
    with pytest.raises(DataError, match=r"elementary aggregate 1.2 has no matched prices in 2026-02"):
        price_index(refuse, prices=quotes, weights=WEIGHTS)
    keep = PriceIndexSpec(TREE, aggregates=[ElementaryAggregate("1.2", fallback="carry-forward")], aggregation="young")
    kept = price_index(keep, prices=quotes, weights=WEIGHTS).index("1.2")
    assert kept["2026-02"] == pytest.approx(kept["2026-01"])


def test_lowe_needs_price_updated_weights_and_young_refuses_them():
    quotes = _quotes()
    old = WeightSet({"1.1": 30.0, "1.2": 45.0, "2.1": 25.0}, weight_period="2024")
    with pytest.raises(SpecificationError, match="price-update the weights first"):
        price_index(PriceIndexSpec(TREE, aggregation="lowe"), prices=quotes, weights=old)
    history = pd.DataFrame({"1.1": [90.0, 100.0], "1.2": [80.0, 100.0], "2.1": [100.0, 100.0]},
                           index=pd.PeriodIndex(["2024-06", "2025-12"], freq="M"))
    updated = old.price_updated(history, to="2025-12")
    lowe = price_index(PriceIndexSpec(TREE, aggregation="lowe", link_month=12), prices=quotes, weights=updated)
    young = price_index(PriceIndexSpec(TREE, aggregation="young"), prices=quotes, weights=old)
    assert lowe.weights_used.at["1.2", "weight"] > young.weights_used.at["1.2", "weight"]  # its price rose most
    with pytest.raises(SpecificationError, match="use 'lowe'"):
        price_index(PriceIndexSpec(TREE, aggregation="young"), prices=quotes, weights=updated)
    with pytest.raises(SpecificationError, match="price-updated to 2025-12, but the price reference period is 2026-01"):
        price_index(PriceIndexSpec(TREE, aggregation="lowe", price_reference="2026-01"), prices=quotes, weights=updated)


def test_reference_periods():
    spec = PriceIndexSpec(TREE, aggregation="young", index_reference="2026")
    cpi = price_index(spec, prices=_quotes(), weights=WEIGHTS)
    assert cpi.all_items["2026"].mean() == pytest.approx(100.0) and cpi.index("2.1")["2026"].mean() == pytest.approx(100)
    later = PriceIndexSpec(TREE, aggregation="young", price_reference="2026-01")
    cpi = price_index(later, prices=_quotes(), weights=WeightSet(WEIGHTS.weights, weight_period="2026-01"))
    assert str(cpi.periods[0]) == "2026-01" and cpi.all_items.iloc[0] == pytest.approx(100.0)
    assert cpi.provenance.resolved["quotes_before_price_reference"] == 15


def test_the_example_data_compile_under_the_cpi_manual_rules():
    quotes = Dataset.example("cpi_quotes_example")
    assert set(quotes.frame.reset_index().columns) >= {"period", "aggregate", "product", "stratum", "price"}
    coicop = example_classification()
    assert coicop.level_names == ("division", "group", "class") and len(coicop.leaves) == 7
    spec = PriceIndexSpec(coicop, aggregates=[ElementaryAggregate("07.1.2", imputation="carry-forward", regulated=True),
                                              ElementaryAggregate("01.1.3", seasonal=True,
                                                                  strata={"urban": 0.6, "rural": 0.4})],
                          aggregation="young", link_month=12, index_reference="2025", rules="cpi-manual-2020")
    cpi = price_index(spec, prices=example_quotes(), weights=example_weights())
    assert cpi.periods.freqstr.startswith("M") and str(cpi.periods[-1]) == "2026-12"
    assert cpi.all_items["2025"].mean() == pytest.approx(100.0)
    methods = set(cpi.imputed()["method"])
    assert methods == {"class-mean", "higher-level"}  # stock-outs, and the fruit out of season in June to August
    out_of_season = cpi.imputed(by_period=True).query("method == 'higher-level'")["period"]
    assert {p[-2:] for p in out_of_season} == {"06", "07", "08"}
    c = cpi.contributions("2026-12", over=12)
    assert c["contribution"].sum() == pytest.approx(c.attrs["total"]) and list(c.index) == ["01", "07"]
    text = str(cpi.summary())
    assert "Consumer Price Index Manual" in text and "imputed (class-mean)" in text


def test_price_index_is_a_recorded_call_of_the_plugin():
    from pymetrix.calls import API_CALLS
    from pymetrix.codec import allow_module, decode, encode

    call = API_CALLS["officialstats:price_index"]
    assert call.plugin == PLUGIN.name == "pymetrix-official-stats"
    # the specification is a setting: the recorded call saves it by value, and it reads back equal
    allow_module("pymetrix_official_stats")  # as an installed plugin's entry points do
    spec = PriceIndexSpec(example_classification(), aggregates=[ElementaryAggregate("01.1.3", strata={"u": 2, "r": 1})],
                          link_month=12, index_reference="2025", rules="hicp-2024")
    assert decode(json.loads(json.dumps(encode(spec)))) == spec


def test_refuses_what_it_cannot_compile():
    quotes = _quotes()
    with pytest.raises(SpecificationError, match="one of the two"):
        price_index(PriceIndexSpec(TREE), weights=WEIGHTS)
    with pytest.raises(DataError, match="not leaves of the classification"):
        price_index(PriceIndexSpec(TREE, aggregation="young"), prices=quotes.assign(aggregate="9.9"), weights=WEIGHTS)
    with pytest.raises(DataError, match="no column price"):
        price_index(PriceIndexSpec(TREE, aggregation="young"), prices=quotes.drop(columns="price"), weights=WEIGHTS)
    with pytest.raises(DataError, match="have no weight"):
        price_index(PriceIndexSpec(TREE, aggregation="young"), prices=quotes, weights=WeightSet({"1.1": 1.0}, weight_period="2025-12"))
    weighted = PriceIndexSpec(TREE, aggregates=[ElementaryAggregate("1.1", formula="laspeyres")], aggregation="young")
    with pytest.raises(DataError, match="a weight column"):
        price_index(weighted, prices=quotes, weights=WEIGHTS)
    with pytest.raises(SpecificationError, match="not leaves of the classification"):
        PriceIndexSpec(TREE, aggregates=[ElementaryAggregate("1")])


def test_periods_given_as_dates_are_refused_not_read_as_seconds():
    """A date column (2025-03-01) read as periods became periods of a second: with link_month=12 the price reference
    period then fell silently on the first period (March) instead of December, and no 12-month change was found.
    Dates are refused, asking for periods; the same quotes as periods compile from December."""
    quotes = example_quotes()
    quotes = quotes[quotes["period"] >= pd.Period("2025-03", "M")]
    spec = PriceIndexSpec(example_classification(), aggregation="young", link_month=12)
    assert price_index(spec, prices=quotes, weights=example_weights()).provenance.resolved["price_reference_period"] == "2025-12"
    dated = quotes.assign(period=quotes["period"].dt.to_timestamp())
    with pytest.raises(DataError, match="are dates"):
        price_index(spec, prices=dated, weights=example_weights())
    with pytest.raises(DataError, match="are dates"):  # an object column of dates too
        price_index(spec, prices=dated.assign(period=dated["period"].dt.date), weights=example_weights())
    elementary = pd.DataFrame(1.0, index=pd.date_range("2025-01-01", periods=3, freq="MS"),
                              columns=list(example_classification().leaves))
    with pytest.raises(DataError, match="are dates"):
        price_index(spec, elementary=elementary, weights=example_weights())
