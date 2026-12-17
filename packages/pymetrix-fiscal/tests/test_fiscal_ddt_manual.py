"""The Debt Dynamics Tool manual's own worked example, reproduced from what the manual prints.

Acosta-Ormaechea, S. and L. Martinez (2021), "A Guide and Tool for Projecting Public Debt and Fiscal Adjustment Paths
with Local- and Foreign-Currency Debt", IMF Technical Notes and Manuals 2021/005. Its example country, "Macondo":

- the inputs (p. 15, the table "Baseline Assumptions From 'Input - Data' Sheet", 2020-2025): the foreign-currency
  share, the average and end-of-period exchange rates, the effective rates on local- and foreign-currency debt,
  inflation, growth and other flows, to two decimals;
- the outputs (p. 22, "Macondo Public Sector Debt Dynamics - Baseline Scenario"), to one decimal: gross debt (which
  includes uncalled guarantees, printed on the line below it), the primary deficit, and the contributions of the real
  interest rate, real growth, the exchange rate and the intra-year exchange-rate term (the manual's equation (3),
  the plugin's ``"mac2013"`` decomposition), the effective interest rate, and the debt-stabilising primary balance in
  the first projection year (the "Realism and Fiscal Adjustments" box).

The guarantees have their own path (they bear no interest: the table's note 3/), so the identity runs on debt less
guarantees, 58.9 - 3.3 = 55.6 in 2020, and the primary balance is the printed primary deficit with its sign changed.
No content of the tool's workbook is used: only the numbers the manual prints.

Tolerances. The contributions and the effective rate are each compared with the printed one-decimal number to 0.05
plus 0.02 for the inputs' own rounding (two decimals). The primary deficit is printed to one decimal, so each year
carries up to 0.05 points of rounding into debt; debt less guarantees (both printed to one decimal) is compared to
0.1 plus 0.05 for each year since 2020.
"""

from __future__ import annotations

import pandas as pd
import pytest

from pymetrix_fiscal import DSA, Assumptions, DebtProfile, layout

YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
INPUTS = {  # p. 15
    "fx_share": [60.45, 63.47, 63.47, 60.30, 57.28, 57.28],
    "exchange_rate_avg": [24.58, 25.02, 25.48, 25.97, 26.44, 26.89],
    "exchange_rate": [24.11, 24.30, 24.47, 24.96, 25.46, 25.97],
    "interest_domestic": [10.39, 9.87, 9.38, 9.84, 10.34, 10.34],
    "interest_foreign": [3.60, 3.78, 3.78, 3.59, 3.41, 3.41],
    "inflation": [4.01, 4.04, 3.65, 3.76, 3.74, 3.72],
    "growth": [-8.99, 4.23, 3.75, 3.41, 3.66, 3.84],
    "other_flows": [0.00, 0.90, 0.90, 0.90, 0.90, 0.90],
}
# p. 22, 2020-2025
GROSS_DEBT = [58.9, 61.7, 62.6, 62.8, 63.2, 63.7]
GUARANTEES = [3.3, 2.3, 2.0, 1.8, 1.5, 1.4]
PRIMARY_DEFICIT = [3.5, 4.0, 1.1, -0.5, -0.3, -0.2]
PRINTED = {  # 2021-2025
    "real_interest": [1.0, 1.1, 1.1, 1.3, 1.4],
    "real_growth": [-2.2, -2.1, -1.9, -2.1, -2.2],
    "exchange_rate": [0.3, 0.3, 0.8, 0.8, 0.7],
    "intra_year_fx": [-0.2, -0.1, 0.0, 0.0, -0.1],
    "other_flows": [0.9, 0.9, 0.9, 0.9, 0.9],
}
EFFECTIVE_RATE = [6.3, 5.9, 6.0, 6.3, 6.5]  # 2021-2025, "Effective interest rate (in percent) 4/"
STABILISING_2021 = -0.1


@pytest.fixture(scope="module")
def macondo():
    frame = pd.DataFrame({"year": YEARS, **INPUTS, "primary_balance": [-p for p in PRIMARY_DEFICIT],
                          "debt": [GROSS_DEBT[0] - GUARANTEES[0]] + [None] * 5})
    frame = layout.to_annual(frame)
    profile = DebtProfile(frame.iloc[:1].copy(), name="Macondo (the DDT manual's example)")
    return DSA(profile, Assumptions(frame.iloc[1:]), style="mac2013").project()


@pytest.mark.reference("pymetrix_fiscal.DSA", ref="published (Acosta-Ormaechea and Martinez 2021, IMF Technical Notes and Manuals 2021/005: the Macondo example, inputs p. 15, outputs p. 22)",
                       what="gross debt less guarantees, 2021-2025", tol="0.1 + 0.05 a year (the inputs printed to two decimals)")
def test_debt(macondo):
    for k, year in enumerate(YEARS[1:], start=1):
        printed = GROSS_DEBT[k] - GUARANTEES[k]
        assert macondo.debt[str(year)] == pytest.approx(printed, abs=0.1 + 0.05 * k), year


@pytest.mark.parametrize("component", list(PRINTED))
@pytest.mark.reference("pymetrix_fiscal.DSA", ref="published (Acosta-Ormaechea and Martinez 2021, IMF Technical Notes and Manuals 2021/005: the Macondo example, inputs p. 15, outputs p. 22)",
                       what="contributions to the change in debt (the mac2013 decomposition)", tol="0.07")
def test_contributions(macondo, component):
    ours = macondo.decomposition("mac2013")[component].to_numpy()
    for year, a, b in zip(YEARS[1:], ours, PRINTED[component]):
        assert a == pytest.approx(b, abs=0.05 + 0.02), (component, year)


def test_effective_interest_rate(macondo):
    for year, a, b in zip(YEARS[1:], macondo.frame["interest"], EFFECTIVE_RATE):
        assert a == pytest.approx(b, abs=0.05 + 0.02), year


@pytest.mark.reference("pymetrix_fiscal.DSA", ref="published (Acosta-Ormaechea and Martinez 2021, IMF Technical Notes and Manuals 2021/005: the Macondo example, inputs p. 15, outputs p. 22)",
                       what="the debt-stabilising primary balance in 2021", tol="0.07")
def test_debt_stabilising_primary_balance(macondo):
    """Printed for 2021 (the first projection year): -0.1 (the manual's Appendix IV.A, equation (14))."""
    assert macondo.stabilising_balance["2021"] == pytest.approx(STABILISING_2021, abs=0.05 + 0.02)


def test_the_result_is_labelled_as_pymetrix_s(macondo):
    assert "PyMetrix's implementation" in macondo.provenance.method["label"]
    assert "not an IMF or World Bank product" in macondo.provenance.method["label"]
    assert "PyMetrix's deterministic DSA" in str(macondo.summary())
