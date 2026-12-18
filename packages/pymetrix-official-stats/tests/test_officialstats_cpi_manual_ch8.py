"""The CPI Manual 2020's chapter 8 worked examples, to the digits printed: elementary indices with complete, missing
and imputed prices (Tables 8.1-8.5B, pp. 178, 184-185), a weighted elementary index (Table 8.9, p. 189) and the
aggregation of elementary indices (Tables 8.10 and 8.11, p. 197). The tables are transcribed in tests/fixtures with
their source; ILO, IMF, OECD, Eurostat, UNECE and World Bank (2020), Consumer Price Index Manual: Concepts and Methods.
Elementary indices are computed from the printed prices and must round to the printed figures. Aggregates are computed
from the printed elementary indices, which are themselves rounded to two decimals while the Manual's spreadsheet used
the unrounded ones, so they are allowed that rounding as well (``inputs=2``): within 0.01."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from _officialstats_manual import MONTHS, assert_printed, periods, read

from pymetrix_official_stats import Classification, PriceIndexSpec, WeightSet, elementary_index, price_index
from pymetrix_official_stats.elementary import _fill


@pytest.fixture(scope="module")
def prices() -> pd.DataFrame:
    return read("cpi_manual_2020_ch8_prices.csv").set_index("variety")


def _with_missing(prices: pd.DataFrame) -> pd.DataFrame:
    """Tables 8.4A-8.5B: variety 6's March price is missing (paragraph 8.58, p. 183)."""
    out = prices.copy()
    out.loc[6, "Mar"] = np.nan
    return out


EXPECTED = read("cpi_manual_2020_ch8_elementary_indices.csv")


@pytest.mark.parametrize("row", EXPECTED.to_dict("records"), ids=lambda r: f"{r['table']}-{r['formula']}-{r['method']}")
@pytest.mark.reference("pymetrix_official_stats.elementary_index", ref="published (ILO et al. CPI Manual 2020, Tables 8.1-8.5B, pp. 178, "
                       "184-185)", what="Carli, Dutot, Jevons and the others, direct and chained, with missing and "
                       "imputed prices", tol="the digits printed")
def test_elementary_indices_match_the_printed_tables(prices, row):
    data = prices if row["missing"] == "none" else _with_missing(prices)
    imputation = "class-mean" if row["missing"] == "imputed" else "exclude"
    index = elementary_index(data, row["formula"], chained=row["method"] == "chained", imputation=imputation)
    assert index.iloc[0] == pytest.approx(100.0)
    computed = index[MONTHS].to_numpy()
    printed = np.array([row[m] for m in MONTHS], dtype=float)
    if (row["table"], row["formula"], row["method"]) == ("8.5B", "carli", "chained"):
        # The printed chained Carli with imputed prices comes from the printed three-decimal aggregate relatives
        # (0.965, 0.971, 1.164, 0.868, 1.018, 1.219, 0.909) chained, not from the unrounded ones: computed exactly it
        # is 109.1, 94.6, 96.2, 117.3, 106.6 from March on (the same as Table 8.4B's, as the Manual says it should be
        # nearly). Check January and February to the digit, and the rest to within the rounding of the relatives.
        assert_printed(computed[:2], printed[:2], 1, "Table 8.5B chained Carli, Jan-Feb")
        assert np.all(np.abs(computed - printed) < 0.25), (computed, printed)
        rounded = np.round([0.965, 0.971, 1.164, 0.868, 1.018, 1.219, 0.909], 3)
        assert_printed(100 * np.cumprod(rounded)[3:], printed[3:], 1, "8.5B from the printed relatives, April on")
        return
    assert_printed(computed, printed, 1, f"Table {row['table']} {row['row']}")


def test_the_imputed_prices_of_table_8_5a(prices):
    """Variety 6's March price imputed by the other six's short-term change from February (paragraph 8.64, p. 184):
    3.25 by their geometric mean (Jevons) and 3.16 by the ratio of their average prices (Dutot); Table 8.5A, p. 185."""
    P = _with_missing(prices).to_numpy(dtype=float)
    classes = np.zeros(len(P), dtype=object)
    for formula, printed in (("jevons", 3.25), ("dutot", 3.16)):
        filled, imputed, _ = _fill(P, formula, "class-mean", np.ones(len(P)), classes, None)
        assert imputed["class-mean"].sum() == 1 and imputed["class-mean"][5, 3]
        assert_printed(filled[5, 3], printed, 2, f"variety 6's imputed March price ({formula})")


def test_the_counts_say_what_was_imputed_without_prices(prices):
    index = elementary_index(_with_missing(prices), "jevons", imputation="class-mean")
    counts = index.attrs["counts"]
    assert counts.loc["Mar", "priced"] == 6 and counts.loc["Mar", "imputed"] == 1 and counts["imputed"].sum() == 1
    assert set(counts.columns) == {"priced", "matched", "imputed", "method", "left_out", "strata_filled", "replaced",
                                   "quality_adjusted", "replacement_due"}
    assert counts[["replaced", "quality_adjusted", "replacement_due"]].to_numpy().sum() == 0


@pytest.mark.reference("pymetrix_official_stats.elementary_index", ref="published (ILO et al. CPI Manual 2020, Table 8.9, p. 189)",
                       what="weighted elementary indices (Laspeyres, geometric Laspeyres)", tol="the digits printed")
def test_table_8_9_a_weighted_elementary_index():
    """Table 8.9 (p. 189): weighted arithmetic mean of the price relatives 112.64, weighted geometric mean 105.95."""
    t = read("cpi_manual_2020_table_8_9.csv").set_index("variety")
    prices, weights = t[["Dec", "Jan", "Feb"]], t["weight"]
    las = elementary_index(prices, "laspeyres", chained=False, weights=weights)
    geo = elementary_index(prices, "geometric_laspeyres", chained=False, weights=weights)
    assert_printed(las["Feb"], 112.64, 2, "weighted arithmetic")
    assert_printed(geo["Feb"], 105.95, 2, "weighted geometric")
    assert las["Jan"] == pytest.approx(100.0) and geo["Jan"] == pytest.approx(100.0)


def _table_8_10():
    t = read("cpi_manual_2020_table_8_10.csv")
    cols = [m for m in MONTHS if m in t.columns]
    return t, cols


def test_table_8_10_month_to_month_indices_chain_to_the_levels():
    """The transcription's check: the printed month-to-month indices, chained, give the printed levels."""
    t, cols = _table_8_10()
    mtm = t[t["kind"] == "mtm"].set_index("code")[cols]
    level = t[t["kind"] == "level"].set_index("code")[cols].drop(index="all")
    assert_printed(100 * np.cumprod(mtm.to_numpy() / 100, axis=1), level.loc[mtm.index].to_numpy(), 1, "Table 8.10")


@pytest.mark.parametrize("aggregation", ["arithmetic", "geometric"])
@pytest.mark.reference("pymetrix_official_stats.price_index", ref="published (ILO et al. CPI Manual 2020, Table 8.10, p. 197)",
                       what="aggregation of elementary indices, arithmetic and geometric", tol="0.01 (the inputs printed to two decimals)")
def test_table_8_10_aggregation(aggregation):
    """Table 8.10 (p. 197), arithmetic and geometric aggregation with b = 0 (paragraphs 8.137-8.138): G, H and the
    total, to the two decimals printed, from the five elementary indices and their weights."""
    t, cols = _table_8_10()
    level = t[t["kind"] == "level"].set_index("code")
    ea = level.drop(index="all")
    tree = Classification(("G", "H", "A", "B", "C", "D", "E"), (None, None, "G", "G", "G", "H", "H"))
    weights = WeightSet(ea["weight"], weight_period="2020-01")
    spec = PriceIndexSpec(tree, aggregation="young" if aggregation == "arithmetic" else "geometric")
    elementary = ea[cols].T.set_axis(periods(cols))
    cpi = price_index(spec, elementary=elementary, weights=weights)
    printed = t[t["kind"] == aggregation].set_index("code")[cols]
    for code in ("G", "H", "all"):
        assert_printed(cpi.index(code).to_numpy(), printed.loc[code].to_numpy(), 2, f"Table 8.10 {aggregation} {code}",
                       inputs=2)
    if aggregation == "arithmetic":  # the "Total" of the elementary section is the same all-items index
        assert_printed(cpi.all_items.to_numpy(), level.loc["all", cols].to_numpy(), 2, "Table 8.10 total", inputs=2)
        # and the worked example of paragraph 8.137: (0.6 x 103.91) + (0.4 x 101.79) = 103.06
        assert_printed(0.6 * cpi.index("G")["2020-04"] + 0.4 * cpi.index("H")["2020-04"], 103.06, 2, "8.137", inputs=2)


def test_table_8_11_aggregation_across_locations():
    """Table 8.11 (p. 197): the areas' all-items indices from their elementary indices (equation 8.16), the national
    item indices from the areas' (equation 8.27) and the national all-items index (8.28 or 8.29), to two decimals."""
    t = read("cpi_manual_2020_table_8_11.csv")
    cols = [m for m in MONTHS if m in t.columns]
    areas = t[t["area"].isin(["1", "2"]) & (t["code"] != "all")]
    leaves = [f"{r.code}{r.area}" for r in areas.itertuples()]
    elementary = pd.DataFrame(areas[cols].to_numpy().T, index=periods(cols), columns=leaves)
    weights = WeightSet(pd.Series(areas["weight"].to_numpy(), index=leaves), weight_period="2020-01")
    # by item: national item A over A1 and A2, and so on
    by_item = Classification(("A", "B", "C", "D", "E", *leaves), (None,) * 5 + tuple(code[0] for code in leaves))
    cpi = price_index(PriceIndexSpec(by_item, aggregation="young"), elementary=elementary, weights=weights)
    national = t[t["area"] == "national"].set_index("code")[cols]
    for code in ("A", "B", "C", "D", "E", "all"):
        assert_printed(cpi.index(code).to_numpy(), national.loc[code].to_numpy(), 2, f"Table 8.11 national {code}", inputs=2)
    # by area: area 2's all-items index over its five items
    by_area = Classification(("1", "2", *leaves), (None, None) + tuple(code[1] for code in leaves))
    cpi = price_index(PriceIndexSpec(by_area, aggregation="young"), elementary=elementary, weights=weights)
    for area in ("1", "2"):
        printed = t[(t["area"] == area) & (t["code"] == "all")][cols].to_numpy()[0]
        assert_printed(cpi.index(area).to_numpy(), printed, 2, f"Table 8.11 area {area}", inputs=2)
    assert_printed(cpi.all_items.to_numpy(), national.loc["all"].to_numpy(), 2, "Table 8.11 national, by area", inputs=2)
