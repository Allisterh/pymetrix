"""Replication: the IMF Quarterly National Accounts Manual (2017), Examples 6.2 (proportional Denton) and 6.3
(proportional Cholette-Dagum with an AR(1) error) (examples/replications/imf_qna_benchmarking.ipynb).

The notebook's comparison: the 16 benchmarked quarters (the back series and 2013, extrapolated) within half the last
printed decimal (0.05; rounding in print), the benchmarks met to 1e-9. tests/test_qna_manual_examples.py checks every
other column of the two tables and the manual's reconciliation and chain-linking examples; this test keeps the
gallery's notebook and its numbers in step.
"""

import json

import numpy as np
import pandas as pd
import pytest

from _replications import gallery
from pymetrix import Dataset, TemporalDisaggregation

EXAMPLES = json.loads(gallery.QNA_EXAMPLES.read_text(encoding="utf-8"))


@pytest.mark.reference("TemporalDisaggregation", ref="Published: IMF QNA Manual 2017, Examples 6.2 and 6.3",
                       what="the benchmarked quarters by proportional Denton and Cholette-Dagum (rho 0.84), the defaults",
                       tol="half the last printed digit (0.05)")
@pytest.mark.parametrize("key, method", [("denton", "denton"), ("cholette_dagum", "cholette-dagum")])
def test_the_benchmarked_series(key, method):
    ex = EXAMPLES[key]
    quarters = pd.period_range(ex["first_quarter"], periods=16, freq="Q", name="time")
    years = pd.period_range(ex["first_year"], periods=3, freq="Y", name="time")
    fit = TemporalDisaggregation("y ~ x", method=method).fit(Dataset.from_frame(pd.DataFrame({"y": ex["annual"]}, index=years)),
                                                             Dataset.from_frame(pd.DataFrame({"x": ex["indicator"]}, index=quarters)))
    got = np.asarray(fit.series, float)
    assert np.abs(got - ex["benchmarked"]).max() <= 0.05
    assert np.abs(got[:12].reshape(3, 4).sum(axis=1) - ex["annual"]).max() <= 1e-9
