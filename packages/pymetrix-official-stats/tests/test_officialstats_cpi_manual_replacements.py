"""Replacements and quality adjustment against the CPI Manual 2020's worked cases, to the digits printed: chapter 8's
Tables 8.6-8.8 (pp. 187-188, replacements without and with overlapping prices) and chapter 6's Tables 6.5A-6.5C
(pp. 131-133, comparable replacement, overlap, imputed overlap), 6.6 and 6.6A (p. 135, overlap and
link-to-show-no-change), 6.7 (p. 137, quantity adjustment), the option-cost examples (paragraphs 6.123 and 6.127)
and the hedonic examples (Tables 6.8-6.10A, pp. 141-143). The tables are transcribed in tests/fixtures with their
source; ILO, IMF, OECD, Eurostat, UNECE and World Bank (2020), Consumer Price Index Manual: Concepts and Methods.
Tables 6.1, 6.10B and 6.10C are symbolic (no numbers). Where a printed figure is not reproduced, the fixture says why
and the test checks the reason."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from _officialstats_manual import assert_printed, read

from pymetrix_official_stats import QualityAdjustment, elementary_index
from pymetrix_official_stats.elementary import _impute, _Replacing, _slots

M5 = ["Jan", "Feb", "Mar", "Apr", "May"]
M7 = ["Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun"]


def _table_8(table: str) -> tuple[pd.DataFrame, dict[str, str]]:
    t = read("cpi_manual_2020_tables_8_6_8_8_prices.csv")
    t = t[t["table"].astype(str) == table].set_index("variety")
    return t[M5].astype(float), {k: v for k, v in t["replaces"].dropna().items()}


EXPECTED_8 = read("cpi_manual_2020_tables_8_6_8_8_indices.csv")


@pytest.mark.parametrize("row", EXPECTED_8.to_dict("records"),
                         ids=lambda r: f"{r['table']}{r['part'] or ''}-{r['formula']}-{r['method']}")
@pytest.mark.reference("pymetrix_official_stats.elementary_index", ref="published (ILO et al. CPI Manual 2020, Tables 8.6-8.8, pp. 187-188)",
                       what="elementary indices with replacements, without and with overlapping prices", tol="the digits printed")
def test_tables_8_6_to_8_8(row):
    prices, replaces = _table_8("8.6" if str(row["table"]) in ("8.6", "8.7") else "8.8")
    index = elementary_index(prices, row["formula"], chained=row["method"] == "chained", replacements=replaces,
                             quality=row["quality"])
    computed = index[M5].to_numpy()
    printed = np.array([row[m] for m in M5], dtype=float)
    what = f"Table {row['table']}{row['part'] or ''} {row['row']}"
    if row["check"] == "exact":
        assert_printed(computed, printed, int(row["decimals"]), what)
        assert index.attrs["replacements"]["method"].tolist() == [row["quality"]]
        return
    # not reproduced: everything before the replacement is, and the difference is the one the fixture explains
    assert_printed(computed[:3], printed[:3], int(row["decimals"]), what + ", January to March")
    if (str(row["table"]), row["formula"], row["method"]) == ("8.6", "carli", "direct"):
        assert_printed(computed[4], printed[4], 1, what + ", May")
        assert_printed(computed[3], (9 / 6 + 5 / 3 + 10 / 7) / 3 * 100, 1, "without imputation, April")
    elif row["formula"] == "jevons":  # from the printed geometric means and March index, as the Manual chained them
        assert_printed(computed[3:], [121.32, 119.68], 2, "unrounded, as the direct index")
        assert_printed(112.62 * np.cumprod([7.66 / 7.11, 7.56 / 7.66]), printed[3:], 2, what + " from the printed means")
    else:  # Table 8.8's Carli: D's base price is its March price deflated by the aggregate's March index
        base = 10.00 / (computed[2] / 100)
        assert_printed(base, 8.69, 2, "D's imputed January price")
        r = np.array([[5 / 3, 10 / 7, 9 / base], [6 / 3, 9 / 7, 8 / base]])
        assert_printed(r.mean(axis=1) * 100, printed[3:], 2, what + " by paragraph 8.76's method")
        assert_printed(computed[3:], [128.17, 131.75], 2, "by the overlap method")


def _link(prices: pd.DataFrame, replaces: dict[str, str], formula: str, method: str, attributes=None):
    """The engine's quality-adjusted price of each replacement in the period before it takes over (G) and the
    replaced product's price it was adjusted from (H), as the takeover period, G and H."""
    P0 = prices.to_numpy(dtype=float)
    qa = QualityAdjustment(method)
    P, _, takeovers = _slots(list(prices.index), P0, [(o, n, None) for n, o in replaces.items()], qa, "test")
    by_t: dict[int, list] = {}
    for x in takeovers:
        by_t.setdefault(x.t, []).append(x)
    rep = _Replacing(by_t, P0, attributes, qa)
    out = _impute(P, formula, "class-mean", np.ones(len(P)), np.zeros(len(P), dtype=object), None, rep)
    (k, t), = [(x.slot, x.t) for x in takeovers]
    return t, out.G[k, t], out.H[k, t], P[k, t]


def test_the_imputed_prices_of_tables_8_6_and_8_7():
    """A's April price imputed by B's and C's change: 5.00 x (5 x 10 / (4 x 9)) ** 0.5 = 5.89 (Jevons), 5.00 x 1.181 =
    5.90 (Carli), 5.00 x (5 + 10)/(4 + 9) = 5.77 (Dutot); D's January price A's adjusted by D's April price over A's
    imputed one, 6 x 9/5.89 = 9.17 (Jevons) and 6 x 9/5.90 = 9.15 (Carli), computed from the printed imputed prices."""
    prices, replaces = _table_8("8.6")
    for formula, imputed, base in (("jevons", 5.89, 9.17), ("carli", 5.90, 9.15), ("dutot", 5.77, None)):
        t, G, H, p_new = _link(prices, replaces, formula, "bridged-overlap")
        assert t == 3  # April
        old_now = p_new * H / G  # the replaced product's imputed April price
        assert_printed(old_now, imputed, 2, f"A's imputed April price ({formula})")
        if base is not None:
            # the Manual divides by the imputed price as printed (6 x 9/5.89 = 9.168; unrounded 9.164)
            assert_printed(6.0 * p_new / old_now, base, 2, f"D's imputed January price ({formula})", inputs=2)


def test_table_8_7_and_8_8_adjusted_base_prices():
    """The direct Dutot's base average after the replacement: the new sample's average in April deflated by the
    April index, 8/1.2981 = 6.16 (Table 8.7); in March, (4 + 9 + 10)/3 = 7.67 over 1.1250 = 6.81 (Table 8.8); and
    the Jevons', the March geometric mean 7.11 over 1.1262 = 6.31 (Table 8.8)."""
    p86, rep = _table_8("8.6")
    p88, _ = _table_8("8.8")
    dutot = elementary_index(p86, "dutot", chained=False, replacements=rep, quality="bridged-overlap")
    assert_printed((5 + 10 + 9) / 3 / (dutot["Apr"] / 100), 6.16, 2, "Table 8.7 adjusted average")
    assert_printed(7.67 / (dutot["May"] / 100), 6.16, 2, "Table 8.7, May", inputs=2)
    dutot = elementary_index(p88, "dutot", chained=False, replacements=rep, quality="overlap")
    assert_printed((4 + 9 + 10) / 3 / (dutot["Mar"] / 100), 6.81, 2, "Table 8.8 Dutot adjusted base")
    jevons = elementary_index(p88, "jevons", chained=False, replacements=rep, quality="overlap")
    # printed from the two-decimal geometric mean, 7.11/1.1262 = 6.3133; unrounded, 7.1138/1.1262 = 6.3166
    assert_printed((4 * 9 * 10) ** (1 / 3) / (jevons["Mar"] / 100), 6.31, 2, "Table 8.8 Jevons adjusted base", inputs=2)


def _table_6_5(table: str) -> tuple[pd.DataFrame, dict[str, str], pd.DataFrame]:
    t = read("cpi_manual_2020_tables_6_5.csv")
    prices = t[(t["kind"] == "price") & t["table"].isin(["all", table])].set_index("outlet")
    printed = t[(t["table"] == table) & (t["kind"] != "price")].set_index("kind")
    return prices[M7].astype(float), {k: v for k, v in prices["replaces"].dropna().items()}, printed


@pytest.mark.parametrize("table, method", [("6.5A", "comparable"), ("6.5B", "overlap"), ("6.5C", "bridged-overlap")])
def test_tables_6_5a_to_6_5c(table, method):
    prices, replaces, printed = _table_6_5(table)
    index = elementary_index(prices, "jevons", chained=True, replacements=replaces, quality=method)
    assert_printed(index[M7].to_numpy(), printed.loc["index", M7].to_numpy(dtype=float), 2, f"Table {table} indices")
    relatives = (index / index.shift(1))[M7[1:]].to_numpy()
    decimals = int(printed.loc["relative", "decimals"])
    assert_printed(relatives, printed.loc["relative", M7[1:]].to_numpy(dtype=float), decimals, f"Table {table} relatives")
    assert index.attrs["replacements"].to_dict("records") == [{"period": "May", "method": method, "count": 1}]
    # the same when the overlap method finds no overlap price (6.5C) and falls back to bridged overlap
    if table == "6.5C":
        fallback = elementary_index(prices, "jevons", replacements=replaces, quality="overlap")
        pd.testing.assert_series_equal(fallback, index, check_names=False)


def test_table_6_5c_the_imputed_price():
    """F's May price imputed by A to E's change from April, 5.78/5.76 = 1.0037, times its April price: 6.17
    (paragraphs 6.94-6.95, p. 133)."""
    prices, replaces, _ = _table_6_5("6.5C")
    t, G, H, p_new = _link(prices, replaces, "jevons", "bridged-overlap")
    assert M7[t] == "May" and H == 6.15
    assert_printed(p_new * H / G, 6.17, 2, "F's imputed May price")


EXAMPLES = read("cpi_manual_2020_ch6_examples.csv")


@pytest.mark.parametrize("row", EXAMPLES.to_dict("records"), ids=lambda r: f"{r['example']}-{r['to']}")
def test_chapter_6_examples(row):
    n = 6
    old = [row[f"p{i}"] for i in range(1, n + 1)]
    new = [row[f"new{i}"] for i in range(1, n + 1)]
    prices = pd.DataFrame([old, new], index=["m", "n"], columns=range(1, n + 1)).astype(float)
    prices = prices.loc[:, prices.notna().any()]
    attributes = None
    if isinstance(row["attribute"], str):
        attributes = pd.DataFrame({row["attribute"]: [row["old_attribute"], row["new_attribute"]]}, index=["m", "n"])
    index = elementary_index(prices, "jevons", replacements={"n": "m"}, quality=row["method"], attributes=attributes)
    computed = index[int(row["to"])] / index[int(row["from"])]
    assert_printed(computed, row["printed"], int(row["decimals"]), f"example {row['example']}")
    assert index.attrs["counts"]["quality_adjusted"].sum() == (row["method"] in ("quantity", "option-cost"))


def test_table_6_10a_hedonic_imputation():
    """Equation 6.13 (Table 6.8) estimated in t+2, as paragraph 6.158 rounds it: the 12 kg replacement's predicted
    price in t+2 is 117.3 x 12 - 436.23 = 971.37, and the 10 kg model's price there, 750, over it is 0.7721; the
    replacement's price in t+3 is then compared with 971.37 (paragraph 6.157)."""
    qa = QualityAdjustment("hedonic", equation={"const": -436.23, "capacity": 117.3}, form="linear")
    assert qa.form == "linear" and qa.characteristics == ("capacity",)
    assert_printed(qa.predict({"capacity": 12}), 971.37, 2, "predicted price")
    prices = pd.DataFrame({"t+2": [750.0, np.nan], "t+3": [np.nan, 990.0]}, index=["m", "n"])
    chars = pd.DataFrame({"capacity": [10.0, 12.0]}, index=["m", "n"])
    index = elementary_index(prices, replacements={"n": "m"}, quality=qa, attributes=chars)
    assert index["t+3"] == pytest.approx(100 * 990.0 / 971.37)
    assert_printed(750 / (990.0 / (index["t+3"] / 100)), 0.7721, 4, "the quality adjustment")
    # Table 6.8's unrounded coefficients predict 971.35: the same 0.7721
    full = QualityAdjustment("hedonic", equation={"const": -436.229, "capacity": 117.298}, form="linear")
    assert_printed(750 / full.predict({"capacity": 12}), 0.7721, 4, "with Table 6.8's coefficients")


def test_paragraph_6_149_a_dummy_in_the_semilogarithmic_equation():
    """Brand A's coefficient in Table 6.9's log-linear equation, -0.219743: (exp(-0.219743) - 1) x 100 = -19.73 per
    cent. Adjusting a Brand B model's price to a Brand A replacement's quality by the predicted ratio: a Brand A
    replacement at the old price is a price rise of 1/exp(-0.219743)."""
    qa = QualityAdjustment("hedonic", equation={"const": 5.217, "brand_a": -0.219743}, hedonic="adjustment")
    assert qa.form == "log"
    ratio = qa.predict({"brand_a": 1}) / qa.predict({"brand_a": 0})
    assert_printed((ratio - 1) * 100, -19.73, 2, "Brand A against Brand B")
    prices = pd.DataFrame({1: [500.0, np.nan], 2: [np.nan, 500.0]}, index=["m", "n"])
    index = elementary_index(prices, replacements={"n": "m"}, quality=qa,
                             attributes=pd.DataFrame({"brand_a": [0, 1]}, index=["m", "n"]))
    assert index[2] == pytest.approx(100 / np.exp(-0.219743))
