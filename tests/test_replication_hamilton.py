"""Replication: Hamilton (1989), the Markov-switching AR(4) of US GNP growth (examples/replications/hamilton_1989.ipynb).

Hamilton's own series (as statsmodels ships it: examples/replications/data/hamilton_gnp.csv), the model as he specified
it (the mean switches, the AR coefficients and the variance do not), against Table I's estimates, printed to
three or four decimals (as reproduced in MarkovRegimes.jl's test targets). Tolerance 0.0012: within about a unit
in the last printed decimal, the size of the difference a different optimiser's stopping point makes (Hamilton's
1989 algorithm against statsmodels' BFGS from many starts). Against Hansen's (1992) re-estimate of the same model,
Table II, half a unit in the third decimal, the log likelihood included; and against EViews' recorded fit (in
statsmodels' test suite), 1e-4.
"""

import numpy as np
import pandas as pd
import pytest

from _replications import compare, gallery
from pymetrix import Dataset, MarkovSwitching


@pytest.fixture(scope="module")
def fit():
    frame = pd.read_csv(gallery.DATA / "hamilton_gnp.csv", comment="#")
    data = Dataset.from_frame(frame.set_index(pd.PeriodIndex(frame.pop("quarter"), freq="Q")))
    return MarkovSwitching("g ~ 1", regimes=2, ar=4, backend_options={"model.switching_ar": False}).fit(data)


def _ours(fit):
    c = fit.inference["coef"]
    up = int(c["const[1]"] > c["const[0]"])
    down = 1 - up
    return {"alpha0": c[f"const[{down}]"], "alpha1": c[f"const[{up}]"] - c[f"const[{down}]"],
            "phi1": c["g[-1]"], "phi2": c["g[-2]"], "phi3": c["g[-3]"], "phi4": c["g[-4]"],
            "sigma": np.sqrt(c["sigma2"]), "p": fit.transition.iloc[up, up], "q": fit.transition.iloc[down, down],
            "loglike": fit.stats["loglike"]}


@pytest.mark.reference("MarkovSwitching", ref="Published: Hamilton (1989), Table I",
                       what="regime means, AR(4) coefficients, sigma, p and q on Hamilton's GNP series",
                       tol="0.0012 (Hamilton's 1989 optimiser; within a unit or so of the last printed decimal)")
def test_table_one(fit):
    table = compare("hamilton1989", _ours(fit))
    assert table["difference"].abs().max() <= 0.0012, table


@pytest.mark.reference("MarkovSwitching", ref="Published: Hansen (1992), Table II (Hamilton's model re-estimated)",
                       what="the same estimates and the log likelihood", tol="half a unit in the third, last printed decimal")
def test_hansens_re_estimate(fit):
    table = compare("hansen1992", _ours(fit))
    assert table["difference"].abs().max() <= 0.0005 + 1e-9, table


@pytest.mark.reference("MarkovSwitching", ref="EViews (recorded in statsmodels' test suite), Hamilton's model",
                       what="log likelihood and sample", tol="1e-4")
def test_the_likelihood_and_sample(fit):
    assert fit.stats["loglike"] == pytest.approx(-181.26339, abs=1e-4)
    assert str(fit.smoothed.index[0]) == "1952Q2" and str(fit.smoothed.index[-1]) == "1984Q4"
    assert "4 AR lags" in str(fit.summary())  # not "switching": only the mean switches
