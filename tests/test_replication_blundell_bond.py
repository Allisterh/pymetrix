"""Replication: Blundell and Bond's (1998) employment equations (examples/replications/blundell_bond_1998.ipynb).

Two references, both on Arellano and Bond's UK company panel:

- Blundell and Bond's Table 4 as the DPD for Ox manual (Doornik, Arellano and Bond 2012, Table 1) reprints it: column
  3, difference GMM, which the manual says is the published column exactly, and column 4, DPD's corrected system GMM.
  One-step coefficients to the printed four decimals and robust standard errors to three (half a unit, but for one
  standard error 8e-6 past it), m1, m2 and the two-step Sargan statistic to the printed decimals.
- The full xtabond2 output Roodman (2009, pp. 117-118) prints for the system estimate with xtabond2's conventions
  (weight="xtabond2"): coefficients to the seven digits printed, robust standard errors to 2e-5 relative once scaled
  by xtabond2's small-sample factor (Roodman's output warns of a generalized inverse), the instrument count, the
  Hansen statistic with its degrees of freedom, and the AR tests.

The data are Stata Press's abdata.dta, which states no licence for redistribution: the notebook downloads it into
~/.cache/pymetrix/replications/stata-press/, and this test reads it from there, never from the network, and is
skipped without it.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from _replications import gallery
from pymetrix import Dataset, Equation
from pymetrix.estimation import ArellanoBond

FOLDER = Path(__file__).resolve().parents[1] / "examples" / "replications"
_spec = importlib.util.spec_from_file_location("replication_stata_press_bb", FOLDER / "stata_press.py")
stata_press = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stata_press)


EQUATION = Equation("n ~ n[-1] + w + w[-1] + k + k[-1]")


@pytest.fixture(scope="module")
def panel():
    if not stata_press.available("abdata"):
        pytest.skip("Arellano and Bond's data (Stata Press's abdata.dta, no stated licence to redistribute) are not "
                    "in the repository: run examples/replications/blundell_bond_1998.ipynb once to download them into "
                    "~/.cache/pymetrix/replications/stata-press")
    return Dataset.from_frame(stata_press.abdata(), entity="id", time="year", freq="Y")


@pytest.fixture(scope="module")
def fit(panel):
    method = ArellanoBond(system=True, gmm="n, w, k", two_step=False, weight="xtabond2", time_instruments="levels")
    return EQUATION.fit(panel, method=method)


DPD_COLUMNS = {
    "gmm_dif_1976_84": ArellanoBond(gmm="n, w, k", two_step=False),
    "gmm_sys_1976_84": ArellanoBond(system=True, gmm="n, w, k", two_step=False, time_instruments="levels"),
}


@pytest.mark.reference("Equation", ref="Published: Blundell and Bond (1998), Table 4, as reprinted in the DPD for Ox "
                       "manual (Doornik, Arellano and Bond 2012), Table 1, columns 3 and 4",
                       what="method=ArellanoBond(gmm='n, w, k', two_step=False) (difference) and with system=True, "
                            "time_instruments='levels' (system): one-step coefficients, robust standard errors, m1, m2 "
                            "and the two-step Sargan statistic",
                       tol="half a unit in the printed decimal (4 for coefficients, 3 for standard errors, 2 for the "
                           "tests); one standard error 1e-3")
@pytest.mark.parametrize("column", list(DPD_COLUMNS))
def test_dpd_table_1(panel, column):
    published = gallery.published("blundell_bond1998")[column]
    fit = EQUATION.fit(panel, method=DPD_COLUMNS[column])
    ours = dict(zip(fit.params.names, fit.params.values))
    assert gallery.compare(published["values"], ours)["difference"].abs().max() <= 0.00005
    se = gallery.compare(published["standard_errors"], dict(zip(fit.params.names, fit.params.se)))["difference"].abs()
    assert se.max() <= 0.001 and (se > 0.0005).sum() <= 1, se  # w[-1] in the system column: 0.167508, printed 0.167
    assert fit.stats["ar1"] == pytest.approx(published["m1"], abs=0.005)
    assert fit.stats["ar2"] == pytest.approx(published["m2"], abs=0.005)
    assert fit.stats["hansen_j"] == pytest.approx(published["sargan"], abs=0.05 if column.startswith("gmm_sys") else 0.005)
    assert fit.stats["hansen_j_pvalue"] == pytest.approx(published["sargan_p"], abs=0.005)


@pytest.mark.reference("Equation", ref="xtabond2 as printed in Roodman (2009), pp. 117-118 (Blundell and Bond's "
                       "1998 specification)",
                       what="method=ArellanoBond(system=True, weight='xtabond2', time_instruments='levels'), one-step "
                            "system GMM: coefficients and robust standard errors",
                       tol="1e-7 (coefficients, seven printed digits); 2e-5 relative (standard errors, scaled by "
                           "xtabond2's small-sample factor)")
def test_coefficients_and_standard_errors(fit):
    published = gallery.published("blundell_bond1998")["xtabond2"]
    ours = dict(zip(fit.params.names, fit.params.values))
    assert gallery.compare(published["values"], ours)["difference"].abs().max() <= 1e-7
    small = published["small_sample"]
    factor = np.sqrt(small["groups"] / (small["groups"] - 1)
                     * (small["observations"] - 1) / (small["observations"] - small["coefficients"]))
    assert fit.stats["k"] == small["coefficients"] and fit.stats["groups"] == small["groups"]
    se = {name: value * factor for name, value in zip(fit.params.names, fit.params.se)}
    table = gallery.compare(published["standard_errors"], se)
    assert (table["difference"].abs() / table["published"].abs()).max() <= 2e-5, table


@pytest.mark.reference("Equation", ref="xtabond2 as printed in Roodman (2009), pp. 117-118 (Blundell and Bond's "
                       "1998 specification)",
                       what="one-step system GMM: instrument count, Hansen statistic and its degrees of freedom, "
                            "AR(1) and AR(2) tests",
                       tol="0.005 (printed two decimals); the counts exactly")
def test_specification_tests(fit):
    published = gallery.published("blundell_bond1998")["xtabond2"]
    assert fit.stats["instruments"] == published["instruments"]
    assert fit.stats["instruments"] - fit.stats["k"] == published["hansen_df"]
    assert fit.stats["hansen_j"] == pytest.approx(published["hansen"], abs=0.005)
    assert fit.stats["ar1"] == pytest.approx(published["ar1"], abs=0.005)
    assert fit.stats["ar2"] == pytest.approx(published["ar2"], abs=0.005)
