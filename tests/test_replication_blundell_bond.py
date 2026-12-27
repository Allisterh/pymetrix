"""Replication: Blundell and Bond's (1998) system GMM employment equation against xtabond2
(examples/replications/blundell_bond_1998.ipynb).

One-step system GMM on Arellano and Bond's UK company panel, with xtabond2's conventions (weight="xtabond2",
time_instruments="levels"), against the full xtabond2 output Roodman (2009, pp. 117-118) prints: the coefficients to
the seven digits printed, the robust standard errors to 2e-5 relative once scaled by xtabond2's small-sample factor
(Roodman's output warns of a generalized inverse), the instrument count, the Hansen statistic with its degrees of
freedom, and the AR tests to the printed two decimals. The reference is program output, not Blundell and Bond's
published table (see the JSON file).

The data are Stata Press's abdata.dta, which states no licence for redistribution: the Arellano and Bond notebook (or
this one) downloads it into ~/.cache/pymetrix/replications/stata-press/, and this test reads it from there, never
from the network, and is skipped without it.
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


@pytest.fixture(scope="module")
def fit():
    if not stata_press.available("abdata"):
        pytest.skip("Arellano and Bond's data (Stata Press's abdata.dta, no stated licence to redistribute) are not "
                    "in the repository: run examples/replications/blundell_bond_1998.ipynb once to download them into "
                    "~/.cache/pymetrix/replications/stata-press")
    panel = Dataset.from_frame(stata_press.abdata(), entity="id", time="year", freq="Y")
    method = ArellanoBond(system=True, gmm="n, w, k", two_step=False, weight="xtabond2", time_instruments="levels")
    return Equation("n ~ n[-1] + w + w[-1] + k + k[-1]").fit(panel, method=method)


@pytest.mark.reference("Equation", ref="xtabond2 as printed in Roodman (2009), pp. 117-118 (Blundell and Bond's "
                       "1998 specification)",
                       what="method=ArellanoBond(system=True, weight='xtabond2', time_instruments='levels'), one-step "
                            "system GMM: coefficients and robust standard errors",
                       tol="1e-7 (coefficients, seven printed digits); 2e-5 relative (standard errors, scaled by "
                           "xtabond2's small-sample factor)")
def test_coefficients_and_standard_errors(fit):
    published = gallery.published("blundell_bond1998")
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
    published = gallery.published("blundell_bond1998")
    assert fit.stats["instruments"] == published["instruments"]
    assert fit.stats["instruments"] - fit.stats["k"] == published["hansen_df"]
    assert fit.stats["hansen_j"] == pytest.approx(published["hansen"], abs=0.005)
    assert fit.stats["ar1"] == pytest.approx(published["ar1"], abs=0.005)
    assert fit.stats["ar2"] == pytest.approx(published["ar2"], abs=0.005)
