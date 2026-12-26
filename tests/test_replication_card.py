"""Replication: Card (1995), college proximity as an instrument for schooling (examples/replications/card_1995.ipynb).

Card's data as shipped with pymetrix (Dataset.example("card")), Wooldridge's specification (Introductory Econometrics,
Example 15.4). OLS and 2SLS coefficients and standard errors on education against the printed three decimals: half a
unit in the last decimal (rounding in print). Against R's output for the same regressions in the ivreg2r vignette
(seven decimals; standard errors without the n / (n - k) factor): 1e-7.
"""

import numpy as np
import pytest

from _replications import compare, gallery
from pymetrix import IV, OLS, Dataset, Equation

CONTROLS = ("exper + expersq + black + smsa + south + smsa66 + reg662 + reg663 + reg664 + reg665 + reg666 + reg667"
            " + reg668 + reg669")


@pytest.fixture(scope="module")
def fits():
    data = Dataset.example("card")
    out = []
    for method in (OLS(), IV(endog=["educ"], instruments=["nearc4"])):
        fit = Equation(f"lwage ~ educ + {CONTROLS}").fit(data, method=method)
        out.append((dict(zip(fit.params.names, fit.params.values)), dict(zip(fit.params.names, np.sqrt(np.diag(fit.params.cov)))),
                    fit.stats["nobs"]))
    return out


@pytest.mark.reference("IV", "OLS", ref="Published: Wooldridge, Introductory Econometrics, Example 15.4 (Card 1995's data)",
                       what="the return to education and its standard error, OLS and 2SLS with nearc4",
                       tol="half a unit in the third, last printed decimal")
def test_wooldridges_example(fits):
    (b_ols, se_ols, _), (b_iv, se_iv, _) = fits
    table = compare("card1995", {"ols_educ": b_ols["educ"], "ols_educ_se": se_ols["educ"], "iv_educ": b_iv["educ"],
                                 "iv_educ_se": se_iv["educ"]})
    assert table["difference"].abs().max() <= 0.0005, table


@pytest.mark.reference("IV", "OLS", ref="Other package: R (ivreg2r vignette on CRAN), Card's data, Wooldridge's specification",
                       what="coefficients and standard errors (without the small-sample factor)", tol="1e-7 (seven printed decimals)")
def test_r_to_seven_decimals(fits):
    (b_ols, se_ols, n), (b_iv, se_iv, _) = fits
    scale = np.sqrt((n - len(b_iv)) / n)
    ours = {"ols_educ": b_ols["educ"], "ols_educ_se": se_ols["educ"] * scale, "iv_educ": b_iv["educ"],
            "iv_educ_se": se_iv["educ"] * scale, "iv_exper": b_iv["exper"], "iv_black": b_iv["black"], "iv_const": b_iv["const"]}
    table = gallery.compare(gallery.published("card1995")["r_ivreg2r"], ours)
    assert table["difference"].abs().max() <= 1e-7, table
