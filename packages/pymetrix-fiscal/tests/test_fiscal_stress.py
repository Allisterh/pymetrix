"""Stress tests: the Debt Dynamics Tool's deterministic scenarios (its manual, section VI.A-C) as defined there,
checked input by input against the history's averages and standard deviations computed directly; user scenarios;
and the result's tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix.errors import DataError, SpecificationError
from pymetrix_fiscal import (DSA, Assumptions, ConstantPrimaryBalance, Custom, DebtProfile, HistoricalScenario, Shock,
                             StressTests, layout)


@pytest.fixture(scope="module")
def dsa():
    path = layout.example_file()
    return DSA(DebtProfile.read(path, name="example"), Assumptions.read(path))


@pytest.fixture(scope="module")
def result(dsa):
    return dsa.stress(StressTests.ddt2021())


def test_history_moments_by_hand(dsa):
    """The last 10 years of history: levels over 10 values, depreciation (a change) over 9, sample standard
    deviations (n - 1)."""
    frame = pd.read_csv(layout.example_file()).set_index("year")
    hist = frame.loc[2016:2025]
    means, sds, values = dsa.profile.history_moments(10)
    assert means["growth"] == pytest.approx(hist["growth"].mean(), abs=1e-12)
    assert sds["primary_balance"] == pytest.approx(np.std(hist["primary_balance"], ddof=1), abs=1e-12)
    dep = 100 * (hist["exchange_rate"].to_numpy()[1:] / hist["exchange_rate"].to_numpy()[:-1] - 1)
    assert len(values["depreciation"].dropna()) == 9
    assert means["depreciation"] == pytest.approx(dep.mean(), abs=1e-12)
    assert sds["depreciation"] == pytest.approx(np.std(dep, ddof=1), abs=1e-12)
    residual = dsa.profile.identity()["residual"].loc["2017":"2025"]
    assert means["residual"] == pytest.approx(residual.mean(), abs=1e-12)


def test_the_ddt_preset(result):
    assert list(result.paths) == ["baseline", "Historical", "Constant primary balance", "Primary balance shock",
                                  "Growth shock", "Interest rate shock", "Exchange rate shock"]
    assert result.tests.name == "ddt2021" and "2021/005" in result.tests.source


def _inputs(result, name):
    return result.paths[name].assumptions


def test_shocks_move_one_driver_in_years_two_and_three(dsa, result):
    base = dsa.inputs()
    _, sds, _ = dsa.profile.history_moments(10)
    for name, column in (("Primary balance shock", "primary_balance"), ("Growth shock", "growth"),
                         ("Exchange rate shock", "depreciation")):
        shocked = _inputs(result, name)
        sign = -1 if column in ("primary_balance", "growth") else 1
        diff = shocked[column] - base[column]
        np.testing.assert_allclose(diff.to_numpy(), [0, sign * sds[column], sign * sds[column], 0, 0, 0], atol=1e-12)
        others = [c for c in base.columns if c != column]
        pd.testing.assert_frame_equal(shocked[others], base[others])
    shocked = _inputs(result, "Interest rate shock")
    for column in ("interest_domestic", "interest_foreign"):  # each by its own standard deviation
        np.testing.assert_allclose((shocked[column] - base[column]).to_numpy(), [0, sds[column], sds[column], 0, 0, 0], atol=1e-12)


def test_the_historical_scenario(dsa, result):
    """From the second projection year: growth, inflation, interest rates, depreciation and the primary balance at
    their 10-year averages, other flows at theirs plus the average residual; the first year as the baseline."""
    base = dsa.inputs()
    hist = _inputs(result, "Historical")
    means, _, _ = dsa.profile.history_moments(10)
    pd.testing.assert_series_equal(hist.iloc[0], base.iloc[0])
    for column in ("growth", "inflation", "interest_domestic", "interest_foreign", "depreciation", "primary_balance"):
        np.testing.assert_allclose(hist[column].iloc[1:], means[column], atol=1e-12)
    np.testing.assert_allclose(hist["other_flows"].iloc[1:], means["other_flows"] + means["residual"], atol=1e-12)
    np.testing.assert_allclose(hist["fx_share"], base["fx_share"])


def test_the_constant_primary_balance(dsa, result):
    pb = _inputs(result, "Constant primary balance")["primary_balance"]
    np.testing.assert_allclose(pb.to_numpy(), dsa.inputs()["primary_balance"].iloc[0])


def test_paths_are_projections_with_the_same_identity(dsa, result):
    """Each scenario's path is the baseline's evaluator on its inputs: the same as projecting those inputs directly."""
    for name, path in result.paths.items():
        if name == "baseline":
            continue
        again = DSA(dsa.profile, Assumptions(path.assumptions)).project()
        np.testing.assert_allclose(again.debt, path.debt, atol=1e-12)
        assert path.largest_residual() < 1e-12


def test_a_custom_scenario_and_points(dsa):
    tests = StressTests.custom(Custom("Bail-out", changes={"other_flows": {"2027": 5.0}}, values={"growth": {"2028": -2.0}}),
                               Shock("Rates up 200bp", "interest", 2.0, "points", (1, 6)), ConstantPrimaryBalance(start=3))
    res = dsa.stress(tests)
    base = res.baseline
    bail = res.paths["Bail-out"]
    assert bail.assumptions.loc["2027", "other_flows"] == pytest.approx(dsa.inputs().loc["2027", "other_flows"] + 5.0)
    assert bail.assumptions.loc["2028", "growth"] == -2.0
    # a one-off flow adds to that year's debt one for one, times the stock-flow coefficient mu = 1/(1 - (1 - a) alpha)
    # of the DDT's equation (8): the flow is paid at the average exchange rate, the stock valued at the end-of-year one
    row = dsa.inputs().loc["2027"]
    mu = 1 / (1 - (1 - row["average_to_end"]) * row["fx_share"] / 100)
    assert bail.debt["2027"] - base.debt["2027"] == pytest.approx(5.0 * mu, abs=1e-9)
    rates = res.paths["Rates up 200bp"].assumptions
    np.testing.assert_allclose(rates["interest_domestic"] - dsa.inputs()["interest_domestic"], 2.0)
    table = res.largest()
    assert table.loc["debt", "test"] in res.paths
    assert set(res.indicator("gfn").columns) == set(res.paths)


def test_the_tests_settings_are_checked(dsa):
    with pytest.raises(SpecificationError, match="unit"):
        Shock("x", "growth", 1.0, "percent")
    with pytest.raises(SpecificationError, match="one of"):
        Shock("x", "wages")
    with pytest.raises(SpecificationError, match="its own name"):
        StressTests((Shock("a"), Shock("a")))
    with pytest.raises(SpecificationError, match="projection has 6 years"):
        dsa.stress(StressTests.custom(Shock("late", "growth", -1.0, "sd", (8, 9))))
    with pytest.raises(DataError, match="not a projection year"):
        dsa.stress(StressTests.custom(Custom("old", values={"growth": {"2019": 1.0}})))
    with pytest.raises(SpecificationError, match="year 2 at the earliest"):
        dsa.stress(StressTests.custom(ConstantPrimaryBalance(start=1)))


def test_a_scenario_replaces_assumptions(dsa):
    path = dsa.scenario("Tighter", primary_balance=2.0)
    assert (path.frame["primary_balance"] == 2.0).all()
    assert path.debt.iloc[-1] < dsa.project().debt.iloc[-1]
    assert "scenario 'Tighter'" in str(path.provenance.spec["assumptions"]["sources"]["primary_balance"])


def test_provenance_records_the_tests_and_moments(result):
    prov = result.provenance
    assert prov.resolved["tests"]["name"] == "ddt2021"
    assert [t["kind"] for t in prov.resolved["tests"]["tests"]] == ["HistoricalScenario", "ConstantPrimaryBalance"] + ["Shock"] * 4
    assert prov.resolved["window"] == "2016 to 2025" and "growth" in prov.resolved["historical_sds"]
    assert "historical" in HistoricalScenario().describe()


def test_debt_without_foreign_currency_takes_the_standard_tests_without_an_exchange_rate():
    """A profile with no foreign-currency debt and no exchange-rate history (all debt in local currency, as the
    WEO's debt ratios are given): the historical scenario leaves the exchange rate out, and the depreciation shock is
    not evaluated, rather than drawn as a copy of the baseline that would read as resilience; every view and the
    provenance say why, which differs between a share not supplied and a share of zero. With foreign-currency debt
    and no exchange-rate history it is still an error."""
    frame = pd.read_csv(layout.example_file()).set_index("year")
    local = frame[["debt", "growth", "inflation", "interest_domestic", "primary_balance"]].rename(
        columns={"interest_domestic": "interest"})
    local.index = pd.PeriodIndex(local.index.astype(str), freq="Y", name="year")
    history, future = local.loc[local["debt"].notna()], local.loc[local["debt"].isna()].drop(columns=["debt"])
    dsa = DSA(DebtProfile(history), Assumptions.from_frame(future))
    result = dsa.stress(StressTests.ddt2021())
    assert "Exchange rate shock" not in result.paths and "Exchange rate shock" not in result.indicator("debt")
    why = result.not_evaluated["Exchange rate shock"]
    assert "not supplied" in why and result.provenance.resolved["not_evaluated"] == {"Exchange rate shock": why}
    summary = result.summary()
    assert summary.index[-1] == "Exchange rate shock" and summary.rows[-1][0] == "not evaluated"
    tests = result.tests_table()
    assert tests.rows[-1][-1] == f"not evaluated: {why}" and all(r[-1] == "evaluated" for r in tests.rows[:-1])
    assert "Exchange rate shock: not evaluated." in result.plot().footnote
    hist = result.paths["Historical"].assumptions
    means = dsa.profile.history_moments(10)[0]
    assert hist["growth"].iloc[1:].tolist() == pytest.approx([means["growth"]] * (len(hist) - 1))
    assert "depreciation" not in hist.columns
    zero = DSA(DebtProfile(history.assign(fx_share=0.0)), Assumptions.from_frame(future)).stress(StressTests.ddt2021())
    assert "no foreign-currency part" in zero.not_evaluated["Exchange rate shock"]
    with_fx = DSA(DebtProfile(history.assign(fx_share=10.0)), Assumptions.from_frame(future.assign(fx_share=10.0)))
    with pytest.raises(DataError, match="depreciation"):
        with_fx.stress(StressTests.ddt2021())
