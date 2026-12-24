"""Replication: Durbin and Koopman's local level model of the Nile (examples/replications/durbin_koopman_nile.ipynb).

The variances by exact diffuse maximum likelihood against Durbin and Koopman (2012), Section 2.10.3: 15099 and 1469.1,
printed to the unit and the tenth. Tolerance: half a unit in the last printed decimal, relative to the estimates'
sizes (rounding in print).
"""

import pytest

from _replications import compare
from pymetrix import Dataset, UnobservedComponents


@pytest.mark.reference("UnobservedComponents", ref="Published: Durbin and Koopman (2012), Section 2.10.3, the Nile",
                       what="the local level model's two variances by diffuse maximum likelihood",
                       tol="half a unit in the last printed decimal (0.5 and 0.05)")
def test_the_variances():
    fit = UnobservedComponents("volume", trend="local level", cycle=0).fit(Dataset.example("nile"))
    sd = dict(zip(fit.params.names, fit.params.values))
    table = compare("durbin_koopman_nile", {"var_epsilon": sd["sd_irregular"] ** 2, "var_eta": sd["sd_trend"] ** 2})
    assert abs(table.loc["var_epsilon", "difference"]) <= 0.5, table
    assert abs(table.loc["var_eta", "difference"]) <= 0.05, table
    assert sd["sd_trend"] ** 2 / sd["sd_irregular"] ** 2 == pytest.approx(0.097, abs=5e-4)  # the signal-to-noise ratio
