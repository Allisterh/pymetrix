"""The CPI Manual 2020's chapter 9 worked examples, to the figures printed: a chain index linked at December (Table
9.1, p. 199), price-updating weights (Table 9.2, p. 204), the Young and Lowe indices with a new price reference period
(Table 9.4, p. 207), linking factors (Table 9.5, p. 209) and the decomposition of an index change into contributions
(Table 9.11, p. 218). Transcribed in tests/fixtures with their source."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from _officialstats_manual import assert_printed, read

from pymetrix import link_factor
from pymetrix_official_stats import Classification, PriceIndexSpec, WeightSet, price_index

TREE_9_1 = Classification(("G", "H", "A", "B", "C", "D", "E"), (None, None, "G", "G", "G", "H", "H"))


def _table_9_1():
    t = read("cpi_manual_2020_table_9_1.csv")
    ea = t[t["kind"] == "elementary"].set_index("code")
    old = price_index(PriceIndexSpec(TREE_9_1, aggregation="young"),
                      elementary=ea[["2016-11", "2016-12"]].T, weights=WeightSet(ea["weight_2008"], weight_period="2008"))
    new_cols = ["new_2016-12", "new_2017-01", "new_2017-02", "new_2017-03"]
    new = price_index(PriceIndexSpec(TREE_9_1, aggregation="young"),
                      elementary=ea[new_cols].T.set_axis([c.removeprefix("new_") for c in new_cols]),
                      weights=WeightSet(ea["weight_2016"], weight_period="2016"))
    return t, old, new


def test_table_9_1_each_series_aggregates_its_elementary_indices():
    t, old, new = _table_9_1()
    higher = t[t["kind"] == "higher"].set_index("code")
    for code in ("G", "H", "all"):
        assert_printed(old.index(code)[["2016-11", "2016-12"]], higher.loc[code, ["2016-11", "2016-12"]], 2, f"old {code}")
        printed = higher.loc[code, ["new_2016-12", "new_2017-01", "new_2017-02", "new_2017-03"]]
        assert_printed(new.index(code), printed, 2, f"new {code}")


def test_table_9_1_the_new_series_chained_onto_the_old_at_december():
    """Section 3 of Table 9.1: the new higher-level indices times the old ones' December 2016 levels (equation 9.2)."""
    t, old, new = _table_9_1()
    linked = old.link(new, at="2016-12")
    chained = t[t["kind"] == "chained"].set_index("code")
    cols = ["new_2016-12", "new_2017-01", "new_2017-02", "new_2017-03"]
    for code in ("G", "H", "all"):
        assert_printed(linked.index(code)[["2016-12", "2017-01", "2017-02", "2017-03"]], chained.loc[code, cols], 2,
                       f"chained {code}")
        assert_printed(linked.index(code)[["2016-11"]], chained.loc[code, ["2016-11"]], 2, f"old part {code}")
    assert list(linked.periods.astype(str)) == ["2016-11", "2016-12", "2017-01", "2017-02", "2017-03"]
    # the contributions across the link add up to the change over it
    c = linked.contributions("2017-03", over=2)
    assert c["contribution"].sum() == pytest.approx(c.attrs["total"], abs=1e-10)
    assert c.attrs["total"] == pytest.approx((linked.all_items["2017-03"] / linked.all_items["2017-01"] - 1) * 100)
    c = linked.contributions("2017-02", over=3)  # from November 2016, across the December link
    assert c["contribution"].sum() == pytest.approx(c.attrs["total"], abs=1e-10)
    assert c.attrs["total"] == pytest.approx((linked.all_items["2017-02"] / linked.all_items["2016-11"] - 1) * 100)


def _table_9_2():
    t = read("cpi_manual_2020_tables_9_2_9_4.csv")
    return t, t[t["level"] == "item"].set_index("code")


def _update_bound(items: pd.DataFrame, value: pd.Series) -> pd.Series:
    """How far a value proportional to share x CPI Dec 2017 / CPI 2015 may move with the rounding of the three printed
    inputs (three decimals for the share, one for each CPI)."""
    return value * (0.0005 / items["share_2015"] + 0.05 / items["avg_cpi_2015"] + 0.05 / items["cpi_dec_2017"])


def _updated(items: pd.DataFrame) -> WeightSet:
    prices = pd.DataFrame([items["avg_cpi_2015"], items["cpi_dec_2017"]], index=pd.PeriodIndex(["2015-06", "2017-12"], freq="M"))
    return WeightSet(items["share_2015"], weight_period="2015", source="Table 9.2").price_updated(prices, to="2017-12",
                                                                                                total=None)


def test_table_9_2_price_updating_weights():
    """Column F (the update factor, CPI December 2017 over the 2015 average), G (F x C) and H (G normalised by the
    division's 206.883), and the classes' sums of G; each within the rounding of the printed inputs.

    Corned beef's printed F (2.114) and G (1.832) are misprints: its CPIs give F = 253.7 / 111.9 = 2.267 and G =
    0.866 x 2.267 = 1.963, which is what its printed H (0.949 = 1.963 / 206.883 x 100, also in Table 9.4) and the Meat
    class's printed G (39.94, the sum of the items' G with 1.963; 39.81 with 1.832) were computed from."""
    t, items = _table_9_2()
    w = _updated(items)
    frame = w.to_frame()
    assert w.updated and w.price_reference_period == "2017-12" and w.weight_period == "2015"
    ok = items.index != "01.1.210"
    factor_bound = items["factor"] * (0.05 / items["avg_cpi_2015"] + 0.05 / items["cpi_dec_2017"]) + 0.0005
    assert (np.abs(frame["factor"] - items["factor"])[ok] <= factor_bound[ok]).all()
    assert (np.abs(frame["weight"] - items["updated"])[ok] <= (_update_bound(items, items["updated"]) + 0.0005)[ok]).all()
    assert frame.at["01.1.210", "factor"] == pytest.approx(2.267, abs=0.001) and items.at["01.1.210", "factor"] == 2.114
    assert frame.at["01.1.210", "weight"] == pytest.approx(1.963, abs=0.001) and items.at["01.1.210", "updated"] == 1.832
    normal = frame["weight"] / 206.883 * 100
    assert (np.abs(normal - items["normalized"]) <= _update_bound(items, items["normalized"]) + 0.0005).all()
    classes = t[t["level"] == "class"].set_index("code")
    for code in ("01.1.1", "01.1.2"):
        mine = [c for c in items.index if c.startswith(code)]
        bound = float(_update_bound(items.loc[mine], items.loc[mine, "updated"]).sum()) + 0.005
        assert abs(frame.loc[mine, "weight"].sum() - classes.at[code, "updated"]) <= bound
        assert abs(frame.loc[mine, "weight"].sum() / 206.883 * 100 - classes.at[code, "normalized"]) <= bound / 2 + 0.005


@pytest.mark.reference("pymetrix_official_stats.price_index", ref="published (ILO et al. CPI Manual 2020, Table 9.4, p. 207)",
                       what="Young and Lowe class indices with a new price reference period", tol="the rounding of the printed inputs")
def test_table_9_4_young_and_lowe_with_a_new_price_reference_period():
    """Table 9.4: the classes' January 2018 indices, December 2017 = 100, from the items' with the 2015 shares (Young,
    column E, equation 9.8) and with the shares price-updated to December 2017 (Lowe, column G, equation 9.9). The
    items' indices are printed to two decimals, so the classes are allowed that rounding too (the Meat class's Young
    index computes to 100.1646 from the printed items, printed 100.17)."""
    t, items = _table_9_2()
    tree = Classification.from_codes(["01.1.1", "01.1.2", *items.index])  # the items under their class, by code
    assert tree.parent("01.1.101") == "01.1.1" and tree.parent("01.1.215") == "01.1.2"
    elementary = pd.DataFrame([np.full(len(items), 100.0), items["index_jan_2018"].to_numpy()], columns=items.index,
                              index=pd.PeriodIndex(["2017-12", "2018-01"], freq="M"))
    young = price_index(PriceIndexSpec(tree, aggregation="young"), elementary=elementary,
                        weights=WeightSet(items["share_2015"], weight_period="2015"))
    lowe = price_index(PriceIndexSpec(tree, aggregation="lowe", link_month=12), elementary=elementary,
                       weights=_updated(items))
    classes = t[t["level"] == "class"].set_index("code")
    for code in ("01.1.1", "01.1.2"):
        assert_printed(young.index(code)["2018-01"], classes.at[code, "index_jan_2018"], 2, f"Young {code}", inputs=2)
        assert_printed(lowe.index(code)["2018-01"], classes.at[code, "lowe_jan_2018"], 2, f"Lowe {code}", inputs=2)
    # the Lowe weights are the price-updated ones (normalised to 100 in weights_used)
    assert lowe.weights_used.at["01.1.206", "weight"] > young.weights_used.at["01.1.206", "weight"]


def test_table_9_5_linking_factors():
    """Backward (new over old in December 2017) and forward (old over new) linking factors, four decimals, within the
    rounding of the printed old index."""
    t = read("cpi_manual_2020_tables_9_5_9_11.csv")
    rows = t[t["table"] == 9.5]
    when = pd.PeriodIndex(["2017-12"], freq="M")
    for r in rows.itertuples():
        old, new = pd.Series([r.old_index], index=when), pd.Series([100.0], index=when)
        decimals = len(f"{r.old_index}".split(".")[1]) if "." in f"{r.old_index}" else 0
        bound = 100 * 0.5 * 10.0 ** (-max(decimals, 1)) / r.old_index ** 2 + 0.00005 + 1e-12
        backward = link_factor(old, new, at="2017-12")
        assert abs(backward - r.backward) <= bound, (r.code, backward, r.backward)
        assert abs(1 / backward - r.forward) <= bound * r.forward ** 2 * 2, (r.code, 1 / backward, r.forward)


def test_table_9_11_decomposition_of_index_changes():
    """Each group's effect on the change from January 2018 to January 2019, in percentage points of the all-items
    change and in per cent of it (equations 9.25-9.26, paragraph 9.114)."""
    t = read("cpi_manual_2020_tables_9_5_9_11.csv")
    rows = t[t["table"] == 9.11].set_index("code")
    groups = rows.drop(index="all")
    tree = Classification(tuple(groups.index), (None,) * len(groups), tuple(groups["description"]))
    elementary = pd.DataFrame([groups["index_jan_2018"], groups["index_jan_2019"]],
                              index=pd.PeriodIndex(["2018-01", "2019-01"], freq="M"))
    cpi = price_index(PriceIndexSpec(tree, aggregation="young"), elementary=elementary,
                      weights=WeightSet(groups["weight"], weight_period="2015"))
    assert_printed(cpi.all_items, [rows.at["all", "index_jan_2018"], rows.at["all", "index_jan_2019"]], 1, "Items")
    c = cpi.contributions("2019-01", over=1)
    assert_printed(c["change"], groups["change"], 2, "change")
    assert_printed(c["contribution"], groups["effect"], 2, "effect")
    assert_printed(c["share"], groups["share"], 2, "share of the total")
    assert_printed(c.attrs["total"], rows.at["all", "change"], 2, "all items")
    assert c["contribution"].sum() == pytest.approx(c.attrs["total"], abs=1e-12)
