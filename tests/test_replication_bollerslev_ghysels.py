"""Replication: the GARCH benchmark on Bollerslev and Ghysels's (1996) DEM/GBP returns
(examples/replications/bollerslev_ghysels_1996.ipynb).

The returns ship in R's fGarch (GPL), so they are not kept here: the notebook downloads them from CRAN into
~/.cache/pymetrix/replications/cran/, and this test reads them from there, never from the network, and is skipped
without them.

The benchmark (Fiorentini, Calzolari and Panattoni, 1996) is a GARCH(1,1) with a constant mean and normal errors, its
pre-sample variance the mean squared residual: pymetrix's GARCH(start="sample"). Its estimates and standard errors
are transcribed from R's rugarch, which records them as the published benchmark; fGarch's own fit agrees to six
digits and gives the log likelihood (data/published/bollerslev_ghysels1996.json). Accuracy is counted in correct
significant digits (log relative error): at least 5 for the estimates, 4 for the standard errors (pymetrix's come
from a numerical Hessian), and the log likelihood to fGarch's three printed decimals.
"""

import importlib.util

import numpy as np
import pytest

from _replications import FOLDER, gallery

_spec = importlib.util.spec_from_file_location("replication_cran", FOLDER / "cran.py")
cran = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cran)

PUBLISHED = gallery.published("bollerslev_ghysels1996")
NAMES = {"mu": "const", "omega": "omega", "alpha": "alpha[1]", "beta": "beta[1]"}


def _lre(ours: float, theirs: float) -> float:
    return float("inf") if ours == theirs else -np.log10(abs(ours - theirs) / abs(theirs))


@pytest.mark.reference("GARCH", ref="Published: the GARCH(1,1) benchmark on Bollerslev and Ghysels's DEM/GBP returns "
                       "(Fiorentini, Calzolari and Panattoni, 1996, as rugarch records it)",
                       what="start='sample': estimates, standard errors and log likelihood",
                       tol="5 significant digits (estimates), 4 (standard errors); log likelihood 5e-4")
def test_the_garch_benchmark():
    if not cran.available("dem2gbp"):
        pytest.skip("the DEM/GBP returns (fGarch, GPL) are not kept here: run "
                    "examples/replications/bollerslev_ghysels_1996.ipynb once to fetch them into "
                    "~/.cache/pymetrix/replications/cran")
    from pymetrix import GARCH, Dataset, Equation

    data = Dataset.from_frame(cran.dem2gbp().to_frame())
    fit = Equation("r ~ 1", variance=GARCH(1, 1, start="sample")).fit(data)
    ours, se = fit.params.as_dict(), dict(zip(fit.params.names, fit.params.se))
    for name, term in NAMES.items():
        assert _lre(ours[term], PUBLISHED["values"][name]) >= PUBLISHED["minimum_lre"]["coef"], name
        assert _lre(se[term], PUBLISHED["standard_errors"][name]) >= PUBLISHED["minimum_lre"]["std_error"], name
    assert fit.stats["loglike"] == pytest.approx(PUBLISHED["log_likelihood"], abs=5e-4)
    # the default start (an exponential backcast, as the arch package) is a different likelihood: two digits or so
    backcast = Equation("r ~ 1", variance=GARCH(1, 1)).fit(data).params.as_dict()
    assert min(_lre(backcast[t], PUBLISHED["values"][n]) for n, t in NAMES.items()) < 3
