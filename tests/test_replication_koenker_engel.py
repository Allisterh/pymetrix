"""Replication: quantile regression on Engel's food-expenditure data (examples/replications/koenker_engel.ipynb).

Against the output Koenker's quantreg vignette prints (data/published/koenker_engel.json): the median regression's
coefficients to the seven decimals printed (the exact linear programme) and its Hendricks-Koenker ("nid") standard
errors to the five printed, and the vignette's Table 1, intercepts and slopes at five quantiles with income centred,
to the three printed. Statsmodels' iteratively reweighted solver is checked against the exact one to 1e-4. The data
are public domain and in the repository (data/engel.csv).
"""

import pandas as pd
import pytest

from _replications import gallery
from pymetrix import Dataset, Equation, Quantile


@pytest.fixture(scope="module")
def data():
    frame = pd.read_csv(gallery.DATA / "engel.csv", comment="#")
    frame["xx"] = frame["income"] - frame["income"].mean()
    return Dataset.from_frame(frame, entity="household")


def _within(published: dict, ours: dict, decimals: int) -> float:
    table = gallery.compare(published, ours)
    return float(table["difference"].abs().max()) / 10.0 ** -decimals


@pytest.mark.reference("Quantile", ref="quantreg's vignette (Koenker), the median regression of the Engel data",
                       what="exact median regression coefficients and Hendricks-Koenker (nid) standard errors",
                       tol="half a unit in the printed decimal (7 for coefficients, 5 for standard errors)")
def test_median_regression(data):
    published = gallery.published("koenker_engel")["median"]
    fit = Equation("foodexp ~ income").fit(data, method=Quantile(0.5, vcov="nid"))
    assert _within(published["values"], fit.params.as_dict(), published["decimals"]) <= 0.5
    se = dict(zip(fit.params.names, fit.params.se))
    assert _within(published["standard_errors"], se, published["standard_error_decimals"]) <= 0.5
    approximate = Equation("foodexp ~ income").fit(data, method=Quantile(0.5))  # statsmodels' IRLS
    assert gallery.compare(published["values"], approximate.params.as_dict())["difference"].abs().max() <= 1e-4


@pytest.mark.reference("Quantile", ref="quantreg's vignette (Koenker), Table 1 (Engel's law)",
                       what="intercepts and slopes at quantiles 0.05 to 0.95, income centred, exact solver",
                       tol="half a unit in the third decimal")
@pytest.mark.parametrize("q", ["0.05", "0.25", "0.5", "0.75", "0.95"])
def test_table_1(data, q):
    published = gallery.published("koenker_engel")
    fit = Equation("foodexp ~ xx").fit(data, method=Quantile(float(q), solver="highs"))
    assert _within(published["table_1"][q], fit.params.as_dict(), published["table_1_decimals"]) <= 0.5
