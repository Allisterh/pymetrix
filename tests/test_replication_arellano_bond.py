"""Replication: Arellano and Bond (1991), UK employment equations (examples/replications/arellano_bond_1991.ipynb).

Difference GMM on their panel of 140 UK companies against Table 4, columns (a1) (one-step) and (a2) (two-step):
every coefficient, the one-step robust standard errors, m2 and the conventional two-step standard errors
(windmeijer=False) to a unit in the printed third decimal (all but two are within half a unit, as printed; the
coefficient on ys and its standard error are 7e-6 and 3e-5 past it), and the two-step Sargan (Hansen J) statistic to
its printed decimal with its degrees of freedom. The two-step m2 is not compared (see the JSON file).

The data are Stata Press's abdata.dta, which states no licence for redistribution: the notebook downloads it into
~/.cache/pymetrix/replications/stata-press/, and this test reads it from there, never from the network, and is
skipped without it.
"""

import importlib.util
from pathlib import Path

import pytest

from _replications import gallery
from pymetrix import Dataset, Equation
from pymetrix.estimation import ArellanoBond

FOLDER = Path(__file__).resolve().parents[1] / "examples" / "replications"
_spec = importlib.util.spec_from_file_location("replication_stata_press", FOLDER / "stata_press.py")
stata_press = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stata_press)

EQUATION = Equation("n ~ n[-1] + n[-2] + w + w[-1] + k + k[-1] + k[-2] + ys + ys[-1] + ys[-2]")
UNIT = 0.001  # a unit in the printed third decimal


@pytest.fixture(scope="module")
def panel():
    if not stata_press.available("abdata"):
        pytest.skip("Arellano and Bond's data (Stata Press's abdata.dta, no stated licence to redistribute) are not "
                    "in the repository: run examples/replications/arellano_bond_1991.ipynb once to download them into "
                    "~/.cache/pymetrix/replications/stata-press")
    return Dataset.from_frame(stata_press.abdata(), entity="id", time="year", freq="Y")


def _differences(fit, published):
    ours = dict(zip(fit.params.names, fit.params.values))
    return gallery.compare(published, ours)["difference"].abs()


@pytest.mark.reference("Equation", ref="Published: Arellano and Bond (1991), Table 4, column (a1)",
                       what="method=ArellanoBond(two_step=False), one-step difference GMM: coefficients, robust "
                            "standard errors and m2",
                       tol="1e-3 (a unit in the printed third decimal)")
def test_one_step_column_a1(panel):
    published = gallery.published("arellano_bond1991")["one_step"]
    fit = EQUATION.fit(panel, method=ArellanoBond(two_step=False))
    assert fit.stats["nobs"] == 611 and fit.stats["groups"] == 140
    assert _differences(fit, published["values"]).max() <= UNIT
    se = dict(zip(fit.params.names, fit.params.se))
    assert gallery.compare(published["standard_errors"], se)["difference"].abs().max() <= UNIT
    assert fit.stats["ar2"] == pytest.approx(published["m2"], abs=0.0005)


@pytest.mark.reference("Equation", ref="Published: Arellano and Bond (1991), Table 4, column (a2)",
                       what="method=ArellanoBond(windmeijer=False), two-step difference GMM: coefficients, the "
                            "conventional standard errors and the Sargan (Hansen J) statistic with its degrees of freedom",
                       tol="1e-3 (coefficients and standard errors); 0.05 (the statistic, one printed decimal)")
def test_two_step_column_a2(panel):
    published = gallery.published("arellano_bond1991")["two_step"]
    fit = EQUATION.fit(panel, method=ArellanoBond(windmeijer=False))
    assert _differences(fit, published["values"]).max() <= UNIT
    se = dict(zip(fit.params.names, fit.params.se))
    assert gallery.compare(published["standard_errors"], se)["difference"].abs().max() <= UNIT
    corrected = EQUATION.fit(panel, method=ArellanoBond())  # the default: the same estimates, larger errors
    assert _differences(corrected, published["values"]).max() <= UNIT
    assert all(corrected.params.se[:10] > fit.params.se[:10])
    assert fit.stats["hansen_j"] == pytest.approx(published["sargan"], abs=0.05)
    assert fit.stats["instruments"] - fit.stats["k"] == published["sargan_df"]
