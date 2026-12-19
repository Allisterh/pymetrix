"""Published numbers: the worked examples of the IMF Quarterly National Accounts Manual (2017 edition), transcribed in
tests/fixtures/reference/imf_qna_2017.json with the chapter, page and example each comes from.

- Example 6.2 (chapter 6, p. 95): proportional Denton benchmarking of a quarterly indicator to three annual totals,
  with the fourth year extrapolated (``TemporalDisaggregation(method="denton")``);
- Example 6.3 (chapter 6, p. 101): the same indicator and benchmarks, benchmarked by proportional Cholette-Dagum with
  an AR(1) error (``TemporalDisaggregation(method="cholette-dagum")``, rho 0.84), 2013 extrapolated by the AR error;
- Examples 6.5, 6.6 and 6.9 (chapter 6, pp. 112-116): three components reconciled with their annual benchmarks and an
  independent quarterly total by the multivariate proportional Denton method (``reconcile(method="denton")``). The
  printed inputs are rounded: 2011's quarterly totals add to 119.8, its benchmarks to 119.9 (the example says 119.9),
  so the test spreads the 0.1 over 2011's totals in proportion and compares the reconciled values within a whole
  printed digit (0.1; the worst, 2011q3's b, is 21.46 against 21.4) and the ratios within two (0.002; the worst is
  0.0013). Examples 6.7 and 6.8's two-step procedure, the same way: univariate proportional Denton
  (``TemporalDisaggregation(method="denton")`` on two years), then balancing that minimises sum ((R - B) / B)^2
  (equation 22; ``reconcile(method="relative")``; ``least-squares``, which divides by B rather than B squared,
  misses Example 6.9's ratios by 0.03);
- Example 8.6 (chapter 8, pp. 187-188): annual-overlap chain-linking of two components and their total, quarterly and
  annual (``chain_link(method="annual-overlap")``); and Example 8.7 (p. 190), the same data linked with the
  one-quarter overlap (``method="one-period-overlap"``, earlier ``"one-quarter-overlap"``);
- Example 8.9 (chapter 8, p. 197): contributions to percent change of the annual-overlap chain-linked volume,
  quarterly and annual (``contributions_to_growth(method="annual-overlap")``; equations 29 and 30, p. 196).

Every printed figure is compared within half its last printed digit (0.05 for one decimal, 0.005 for two). The
chain-linking inputs are Example 8.2's (p. 175): current prices and elementary price indices, from which Example 8.6's
values at previous year's prices (printed to one decimal, and checked here as a transcription check) are derived.
Linking the printed one-decimal values instead gives figures up to 0.15 away from the printed ones: the manual
computed its tables from the unrounded values. The one exception is Example 8.9's second component, B: the table is
made additive at two decimals (in every row, B is printed as the printed sum less the printed A), so B carries two
roundings and is compared within a whole last digit (0.01); 2012q3's B is -2.1575 by equation (29) even from the
table's own two-decimal inputs, printed -2.15 = 0.52 - 2.67. Example 6.3's box prints q4 2012's benchmarked value to four
decimals, 267.2743 (270.2452 less the error 2.9709); the model gives 267.27424 (and the error 2.97092), so that one
figure is compared within a whole last digit (0.0001). Its column heading says rho = 0.8; the box says the example
uses 0.84, and only 0.84 reproduces the table.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import (
    Dataset,
    TemporalDisaggregation,
    chain_link,
    contributions_to_growth,
)
from pymetrix.reconciliation import reconcile

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "reference" / "imf_qna_2017.json").read_text(encoding="utf-8"))


def _half_digit(decimals: int) -> float:
    return 0.5 * 10.0 ** -decimals


def _close(got, printed, decimals: int, what: str, digits: float = 0.5) -> None:
    """``got`` within ``digits`` of the last printed digit of ``printed`` (half of it by default)."""
    got, printed = np.asarray(got, dtype=float), np.asarray(printed, dtype=float)
    worst = np.abs(got - printed)
    assert worst.max() <= 2 * digits * _half_digit(decimals) + 1e-9, \
        f"{what}: off by {worst.max():.4f} at {int(worst.argmax())} (printed {printed[worst.argmax()]}, got {got[worst.argmax()]:.4f})"


@pytest.mark.reference("TemporalDisaggregation", ref="published (IMF QNA Manual 2017, Example 6.2, proportional Denton)",
                       what="16 benchmarked quarters (2013 extrapolated), quarterly BI ratios, annual totals",
                       tol="half the last printed digit (0.05; 0.00005 for the ratios)")
def test_proportional_denton_reproduces_example_6_2():
    ex = FIXTURE["denton"]
    quarters = pd.period_range(ex["first_quarter"], periods=len(ex["indicator"]), freq="Q", name="time")
    years = pd.period_range(ex["first_year"], periods=len(ex["annual"]), freq="Y", name="time")
    indicator = Dataset.from_frame(pd.DataFrame({"x": ex["indicator"]}, index=quarters))
    annual = Dataset.from_frame(pd.DataFrame({"y": ex["annual"]}, index=years))
    fit = TemporalDisaggregation("y ~ x", method="denton").fit(annual, indicator)
    got = np.asarray(fit.series, dtype=float)
    assert len(got) == 16  # the back series (2010-2012) and the forward series (2013)
    _close(got, ex["benchmarked"], ex["decimals"]["benchmarked"], "benchmarked data (column 4)")
    _close(got / np.asarray(ex["indicator"]), ex["bi_ratios"], ex["decimals"]["bi_ratios"], "quarterly BI ratios (column 5)")
    _close(got.reshape(4, 4).sum(axis=1), ex["annual_benchmarked"], ex["decimals"]["annual_benchmarked"], "annual sums")
    np.testing.assert_allclose(got[:12].reshape(3, 4).sum(axis=1), ex["annual"], rtol=1e-10)  # the benchmarks hold


@pytest.mark.reference("TemporalDisaggregation", ref="published (IMF QNA Manual 2017, Example 6.3, proportional "
                       "Cholette-Dagum with AR error)",
                       what="16 benchmarked quarters (2013 extrapolated), quarterly BI ratios, the bias-adjusted indicator, "
                            "the historical BI ratio, growth rates, annual totals and the AR extrapolation terms",
                       tol="half the last printed digit (0.05; 0.00005 for the ratios); q4 2012 at four decimals, a whole digit")
def test_proportional_cholette_dagum_reproduces_example_6_3():
    ex = FIXTURE["cholette_dagum"]
    digits = ex["decimals"]
    quarters = pd.period_range(ex["first_quarter"], periods=len(ex["indicator"]), freq="Q", name="time")
    years = pd.period_range(ex["first_year"], periods=len(ex["annual"]), freq="Y", name="time")
    indicator = np.asarray(ex["indicator"])
    high = Dataset.from_frame(pd.DataFrame({"x": indicator}, index=quarters))
    annual = Dataset.from_frame(pd.DataFrame({"y": ex["annual"]}, index=years))
    # the printed inputs: the indicator's annual sums, the annual and historical BI ratios, the bias-adjusted indicator
    _close(indicator.reshape(4, 4).sum(axis=1), ex["annual_indicator"], 1, "annual indicator")
    _close(np.asarray(ex["annual"]) / indicator[:12].reshape(3, 4).sum(axis=1), ex["annual_bi_ratios"], digits["annual_bi_ratios"],
           "annual BI ratios (column 4)")
    _close([sum(ex["annual"]), indicator[:12].sum()], list(ex["historical_sums"].values()), 1, "the historical sums")
    d = sum(ex["annual"]) / indicator[:12].sum()
    _close(d, ex["historical_bi_ratio"], digits["historical_bi_ratio"], "historical BI ratio")
    _close(d * indicator, ex["bias_adjusted"], digits["bias_adjusted"], "bias-adjusted indicator (column 2)")
    # the defaults are the example's: proportional, a multiplicative bias (the historical BI ratio), rho 0.84 quarterly
    fit = TemporalDisaggregation("y ~ x", method="cholette-dagum").fit(annual, high)
    explicit = TemporalDisaggregation("y ~ x", method="cholette-dagum", rho=ex["ar_parameter"], lambda_=1.0,
                                      bias="multiplicative").fit(annual, high)
    np.testing.assert_allclose(fit.series, explicit.series, rtol=1e-12)
    assert fit.rho == ex["ar_parameter"] and fit.info["bias_value"] == pytest.approx(d, rel=1e-12)
    got = np.asarray(fit.series, dtype=float)
    assert len(got) == 16
    _close(got, ex["benchmarked"], digits["benchmarked"], "benchmarked data (column 5)")
    _close(got / indicator, ex["bi_ratios"], digits["bi_ratios"], "estimated quarterly BI ratios (column 6)")
    _close(got.reshape(4, 4).sum(axis=1), ex["annual_benchmarked"], digits["annual_benchmarked"], "annual sums")
    np.testing.assert_allclose(got[:12].reshape(3, 4).sum(axis=1), ex["annual"], rtol=1e-12)  # the benchmarks hold
    _close(100 * (got[1:] / got[:-1] - 1), ex["benchmarked_qoq"], digits["growth"], "quarter-to-quarter growth")
    _close(100 * (got[4:] / got[:-4] - 1), ex["benchmarked_yoy"], digits["growth"], "year-on-year growth")
    annual_sums = got.reshape(4, 4).sum(axis=1)
    _close(100 * (annual_sums[1:] / annual_sums[:-1] - 1), ex["annual_benchmarked_growth"], digits["growth"], "annual growth")
    # the box: the q4 2012 error, and 2013 as the bias-adjusted indicator less 0.84^k times it
    box = ex["extrapolation"]
    _close(d * indicator[11], box["bias_adjusted_2012q4"], digits["extrapolation"], "q4 2012 bias-adjusted indicator")
    _close(got[11], box["benchmarked_2012q4"], digits["extrapolation"], "q4 2012 benchmarked (four decimals)", digits=1.0)
    error = d * indicator[11] - got[11]
    _close(error, box["error_2012q4"], digits["extrapolation"], "q4 2012 error")
    # the box's terms are 0.84^k times the q4 2012 error; the table itself follows equation (15), which decays the
    # standardised error e / I^a, so each quarter's correction is that times its own bias-adjusted indicator (the
    # quarterly BI ratios printed in column 6 are the table's, not the box's arithmetic: 2.4875, not 2.4874, in q2 2013)
    powers = ex["ar_parameter"] ** np.arange(1, 5)
    _close(powers * error, box["ar_corrections_2013"], digits["extrapolation"], "the box's AR terms")
    np.testing.assert_allclose(d * indicator[12:] - got[12:], d * indicator[12:] * powers * error / (d * indicator[11]), rtol=1e-9)
    # the box's 0.84, not the column heading's 0.8, is what the table was computed with
    assert np.abs(TemporalDisaggregation("y ~ x", method="cholette-dagum", rho=0.8).fit(annual, high).series.to_numpy()
                  - np.asarray(ex["benchmarked"])).max() > 0.2


def _chain_inputs():
    """Example 8.2's two components as prices and quantities: each quarter's price is the previous year's average
    price times its elementary price index (previous year = 100), the annual average price is the unit value, and
    the reference year 2010 (given only annually) is spread evenly over its quarters, which changes nothing after it
    (the first year's links are annual)."""
    ex = FIXTURE["chain_linking"]
    quarters = pd.period_range(f"{ex['base_year']}Q1", periods=16, freq="Q")
    prices, quantities = {}, {}
    for name, base in ex["base_year_values"].items():
        values = np.array([base / 4] * 4 + ex["current_prices"][name])
        price = np.ones(16)
        average = 1.0
        for year in range(1, 4):
            rows = slice(4 * year, 4 * year + 4)
            price[rows] = average * np.array(ex["price_indices"][name][4 * (year - 1):4 * year]) / 100
            average = values[rows].sum() / (values[rows] / price[rows]).sum()
        prices[name], quantities[name] = price, values / price
    return pd.DataFrame(prices, index=quarters), pd.DataFrame(quantities, index=quarters)


def _check_linked(out: pd.DataFrame, ex: dict, base: dict) -> None:
    quarters = out.iloc[4:]
    for name in ("A", "B", "total"):
        _close(quarters[name], ex["chain_volumes"][name], 1, f"{name}: chain volumes in monetary terms")
        _close(quarters[name] / (base[name] / 4) * 100, ex["chain_indices"][name], 2, f"{name}: chain indices (2010 = 100)")
    _close(-quarters["discrepancy"], ex["discrepancies"], 1, "discrepancies")  # the manual's sign: components less total
    annual = out.groupby(out.index.year).sum().loc[ex["annual"]["years"]]
    for name in ("A", "B", "total"):
        _close(annual[name], ex["annual"]["chain_volumes"][name], 1, f"{name}: sum of the quarters")
    _close(-annual["discrepancy"], ex["annual"]["discrepancies"], 1, "annual discrepancies")


@pytest.mark.reference("chain_link", ref="published (IMF QNA Manual 2017, Examples 8.6 and 8.7: annual-overlap and "
                       "one-quarter-overlap chain-linking)",
                       what="chain volumes, chain indices and discrepancies, quarterly and annual",
                       tol="half the last printed digit (0.05; 0.005 for indices)")
def test_chain_link_reproduces_examples_8_6_and_8_7():
    ex = FIXTURE["chain_linking"]
    prices, quantities = _chain_inputs()
    base = {**ex["base_year_values"], "total": sum(ex["base_year_values"].values())}
    ao, qo = ex["annual_overlap"], ex["one_quarter_overlap"]
    # the inputs as Examples 8.6 and 8.7 print them: values at previous year's prices, and at the same year's prices
    for name in ("A", "B"):
        _close((quantities[name] * _annual_average(prices, quantities, name, lag=1)).iloc[4:],
               ao["previous_year_prices"][name], 1, f"{name}: at previous year's prices (Example 8.6, column 2)")
        _close((quantities[name] * _annual_average(prices, quantities, name, lag=0)).iloc[4:],
               qo["current_year_prices"][name], 1, f"{name}: at the same year's prices (Example 8.7, column 1)")
    # Example 8.6: the annual overlap, from prices and quantities and from values at previous year's prices
    _check_linked(chain_link(quantities=quantities, prices=prices, method="annual-overlap", reference=2010), ao, base)
    values = prices * quantities
    at_previous = pd.DataFrame({n: quantities[n] * _annual_average(prices, quantities, n, lag=1) for n in ("A", "B")})
    at_previous.iloc[:4] = np.nan  # the table starts in 2011: no values at 2009's prices
    _check_linked(chain_link(values, previous_year_prices=at_previous, method="annual-overlap", reference=2010), ao, base)
    # ... and annual data linked annually: the chain-linked volumes of the table's annual rows
    years = pd.period_range("2010", periods=4, freq="Y")
    annual = chain_link(values.groupby(values.index.year).sum().set_axis(years),
                        previous_year_prices=at_previous.groupby(at_previous.index.year).sum(min_count=4).set_axis(years),
                        method="annual-overlap", reference=2010).iloc[1:]
    for name in ("A", "B", "total"):
        _close(annual[name], ao["annual"]["chain_volumes"][name], 1, f"{name}: annual chain volumes")
        _close(annual[name] / base[name] * 100, ao["annual"]["chain_indices"][name], 2, f"{name}: annual chain indices")
    _close(-annual["discrepancy"], ao["annual"]["discrepancies"], 1, "annual discrepancies")
    # Example 8.7: the one-quarter overlap, which needs the quarters at their own year's average prices
    _check_linked(chain_link(quantities=quantities, prices=prices, method="one-period-overlap", reference=2010), qo, base)


@pytest.mark.reference("contributions_to_growth", ref="published (IMF QNA Manual 2017, Example 8.9: contributions to "
                       "percent change of the annual-overlap chain-linked volume, equations 29 and 30)",
                       what="contributions of A and B and the total's percent change, quarterly and annual",
                       tol="half the last printed digit (0.005); B, printed as the sum less A, a whole digit (0.01)")
def test_contributions_reproduce_example_8_9():
    ex = FIXTURE["contributions"]
    digits = ex["decimals"]
    prices, quantities = _chain_inputs()
    got = contributions_to_growth(quantities=quantities, prices=prices, method="annual-overlap").loc[ex["first_quarter"]:]
    printed = ex["quarterly"]
    # B is printed as the printed sum less the printed A (the table adds up at two decimals): two roundings, a whole digit
    for name, slack in (("A", 0.5), ("B", 1.0), ("total", 0.5)):
        _close(got[name], printed[name], digits, f"{name}: quarterly contributions (column {5 if name == 'total' else 4})", slack)
    _close(got[["A", "B"]].sum(axis=1), printed["sum"], digits, "sum of the quarterly contributions (column 4)")
    # annual data, linked annually: equation (29) for the year
    values = prices * quantities
    at_previous = pd.DataFrame({n: quantities[n] * _annual_average(prices, quantities, n, lag=1) for n in ("A", "B")})
    years = pd.period_range("2010", periods=4, freq="Y")
    annual = contributions_to_growth(values.groupby(values.index.year).sum().set_axis(years),
                                     previous_year_prices=at_previous.groupby(at_previous.index.year).sum(min_count=4).set_axis(years),
                                     method="annual-overlap").iloc[1:]
    for name, slack in (("A", 0.5), ("B", 1.0), ("total", 0.5)):
        _close(annual[name], ex["annual"][name], digits, f"{name}: annual contributions", slack)
    _close(annual[["A", "B"]].sum(axis=1), ex["annual"]["sum"], digits, "sum of the annual contributions")


def _annual_average(prices: pd.DataFrame, quantities: pd.DataFrame, name: str, lag: int) -> pd.Series:
    """Each quarter's annual average price (the unit value) of its own year (``lag=0``) or the year before (1)."""
    years = prices.index.year
    value = (prices[name] * quantities[name]).groupby(years).sum()
    average = value / quantities[name].groupby(years).sum()
    return pd.Series([average.get(y - lag, np.nan) for y in years], index=prices.index)


@pytest.mark.reference("reconcile", ref="published (IMF QNA Manual 2017, Examples 6.5, 6.6 and 6.9: multivariate "
                       "proportional Denton reconciliation)",
                       what="3 components x 8 reconciled quarters and their reconciled-to-indicator ratios; the annual and "
                            "quarterly constraints",
                       tol="a whole printed digit (0.1), two for the ratios (0.002): the printed inputs are rounded")
def test_multivariate_denton_reproduces_examples_6_6_and_6_9():
    ex = FIXTURE["reconciliation"]
    quarters = pd.period_range(ex["first_quarter"], periods=len(ex["total"]), freq="Q", name="time")
    years = pd.period_range(ex["first_year"], periods=2, freq="Y", name="time")
    names = list(ex["components"])
    frame = pd.DataFrame(ex["components"], index=quarters).assign(total=ex["total"])
    annual = pd.DataFrame(ex["annual"], index=years)
    # the printed totals: 2010 adds to the printed 118.0, 2011 to 119.8 against the printed 119.9 (rounding)
    sums = frame["total"].to_numpy().reshape(2, 4).sum(axis=1)
    np.testing.assert_allclose(sums, [118.0, 119.8], atol=1e-9)
    np.testing.assert_allclose(annual.sum(axis=1), ex["total_annual_printed"], atol=1e-9)
    frame.loc[frame.index.year == 2011, "total"] *= 119.9 / 119.8
    rec = reconcile(Dataset.from_frame(frame), names, "total", Dataset.from_frame(annual), method="denton")
    got = pd.DataFrame({c: np.asarray(rec.series[c], dtype=float) for c in names}, index=quarters)
    for c in names:
        _close(got[c], ex["reconciled"][c], 1, f"Example 6.6, reconciled {c}", digits=1)
        _close(got[c] / frame[c], ex["reconciled_to_indicator"][c], 3, f"Example 6.9, reconciled-to-indicator {c}", digits=2)
        np.testing.assert_allclose(got[c].to_numpy().reshape(2, 4).sum(axis=1), annual[c], atol=1e-9)
    np.testing.assert_allclose(got.sum(axis=1), frame["total"], atol=1e-9)


@pytest.mark.reference("reconcile", ref="published (IMF QNA Manual 2017, Examples 6.7, 6.8 and 6.9: two-step reconciliation, "
                       "univariate proportional Denton then relative least-squares balancing, equation 22)",
                       what="3 components x 8 benchmarked and reconciled quarters, the BI, reconciled-to-benchmark and "
                            "reconciled-to-indicator ratios; the annual and quarterly constraints",
                       tol="a whole printed digit (0.1), two for the ratios (0.002): the printed inputs are rounded")
def test_two_step_reconciliation_reproduces_examples_6_7_to_6_9():
    ex = FIXTURE["reconciliation"]
    two = ex["two_step"]
    quarters = pd.period_range(ex["first_quarter"], periods=len(ex["total"]), freq="Q", name="time")
    years = pd.period_range(ex["first_year"], periods=2, freq="Y", name="time")
    names = list(ex["components"])
    frame = pd.DataFrame(ex["components"], index=quarters).assign(total=ex["total"])
    frame.loc[frame.index.year == 2011, "total"] *= 119.9 / 119.8  # the printed totals' rounding (see the module notes)
    annual = pd.DataFrame(ex["annual"], index=years)
    # step 1 (Example 6.7): each component benchmarked by univariate proportional Denton
    benchmarked = frame.copy()
    for c in names:
        fit = TemporalDisaggregation(f"{c} ~ x", method="denton").fit(
            Dataset.from_frame(annual[[c]]), Dataset.from_frame(frame[[c]].rename(columns={c: "x"})))
        benchmarked[c] = np.asarray(fit.series, dtype=float)
        _close(benchmarked[c], two["benchmarked"][c], 1, f"Example 6.7, benchmarked {c}", digits=1)
        _close(benchmarked[c] / frame[c], two["bi_ratios"][c], 3, f"Example 6.9, BI ratio {c}", digits=2)
    # step 2 (Example 6.8): relative least squares, min sum ((R - B) / B)^2, to the total and the benchmarks
    rec = reconcile(Dataset.from_frame(benchmarked), names, "total", Dataset.from_frame(annual), method="relative")
    for c in names:
        got = np.asarray(rec.series[c], dtype=float)
        _close(got, two["reconciled"][c], 1, f"Example 6.8, reconciled {c}", digits=1)
        _close(got / benchmarked[c], two["reconciled_to_benchmark"][c], 3, f"Example 6.9, reconciled-to-benchmark {c}", digits=2)
        _close(got / frame[c], two["reconciled_to_indicator"][c], 3, f"Example 6.9, two-step reconciled-to-indicator {c}", digits=2)
        np.testing.assert_allclose(got.reshape(2, 4).sum(axis=1), annual[c], atol=1e-9)
    np.testing.assert_allclose(sum(np.asarray(rec.series[c], dtype=float) for c in names), frame["total"], atol=1e-9)
    # least-squares (a variance proportional to the value, not its square) does not reproduce the Manual's balancing
    other = reconcile(Dataset.from_frame(benchmarked), names, "total", Dataset.from_frame(annual), method="least-squares")
    assert max(float(np.max(np.abs(np.asarray(other.series[c]) / benchmarked[c] - two["reconciled_to_benchmark"][c])))
               for c in names) > 0.02
