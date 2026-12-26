"""Replication: Johansen and Juselius (1990), Danish money demand (examples/replications/johansen_juselius_1990.ipynb).

VECM(lags=1, deterministic="ci", seasons=4) on the paper's data at ranks 0 to 4: the eigenvalues implied by the
maximised likelihoods against the published four decimals, and the first cointegrating vector (normalised on money,
with the restricted constant) against the published three: half a unit in the last printed decimal for the
eigenvalues, a whole unit for the vector (two of its coefficients, -1.0329 and -4.2159, are as transcribed truncated
rather than rounded, -1.032 and -4.215). The published
values' transcription is still to be checked against the article (see the JSON file). The rank test, with the paper's
centred seasonal dummies and restricted constant, gives trace statistics that are compared with those implied by the
published eigenvalues (-T times the sum of ln(1 - lambda), T = 53): rounding the eigenvalues to four decimals moves
them by up to about 0.01.
"""

import numpy as np
import pandas as pd
import pytest

from _replications import compare, gallery
from pymetrix import VECM, Dataset, johansen

VARIABLES = ["lrm", "lry", "ibo", "ide"]


@pytest.fixture(scope="module")
def data():
    frame = pd.read_csv(gallery.DATA / "danish_money.csv", comment="#", index_col="quarter")
    frame.index = pd.PeriodIndex(frame.index, freq="Q")
    return Dataset.from_frame(frame)


@pytest.mark.reference("VECM", ref="Published: Johansen and Juselius (1990), Danish money demand (H1*)",
                       what="eigenvalues (from the likelihoods at each rank) and the normalised cointegrating vector with its constant",
                       tol="5e-5 (eigenvalues, four decimals); 1e-3 (the vector, three decimals, as transcribed)")
def test_the_eigenvalues_and_the_relation(data):
    fits = {r: VECM(VARIABLES, lags=1, rank=r, deterministic="ci", seasons=4).fit(data) for r in range(5)}
    T = fits[1].stats["nobs"]
    loglike = {r: f.stats["loglike"] for r, f in fits.items()}
    ours = {f"eigenvalue{r}": 1 - np.exp(-2 * (loglike[r] - loglike[r - 1]) / T) for r in range(1, 5)}
    beta = fits[1].beta["ce1"]
    ours |= {"beta_lry": beta["lry"], "beta_ibo": beta["ibo"], "beta_ide": beta["ide"],
             "beta_const": float(np.asarray(fits[1].backend_result.det_coef_coint).ravel()[0])}
    table = compare("johansen_juselius1990", ours)
    eig = table.index.str.startswith("eigenvalue")
    assert table.loc[eig, "difference"].abs().max() <= 0.00005, table
    assert table.loc[~eig, "difference"].abs().max() <= 0.001, table
    assert 2 * (loglike[4] - loglike[0]) == pytest.approx(49.14, abs=0.005)  # the trace statistic for r = 0


@pytest.mark.reference("johansen", ref="Published: Johansen and Juselius (1990), Danish money demand (H1*)",
                       what="trace statistics with centred seasonal dummies and a restricted constant, against those implied by the published eigenvalues",
                       tol="0.015 (the eigenvalues' four decimals)")
def test_the_rank_tests_trace_statistics(data):
    result = johansen(data, VARIABLES, lags=1, seasons=4, restricted_constant=True)
    values = gallery.published("johansen_juselius1990")["values"]
    eigenvalues = np.array([values[f"eigenvalue{r}"] for r in range(1, 5)])
    T = 53
    implied = [-T * np.log(1 - eigenvalues[r:]).sum() for r in range(4)]
    ours = result.table.to_frame()["trace"].to_numpy()
    assert np.abs(ours - implied).max() <= 0.015, (ours, implied)
    assert ours[0] == pytest.approx(49.14, abs=0.005)
    # the 5% critical value for r = 0 (Osterwald-Lenum's Table 1*) is 53.12: the trace test does not reject at 5%
    assert result.rank_trace == 0 and result.rank_maxeig == 1


def test_the_rank_test_without_the_papers_terms_is_unchanged(data):
    """With no seasonal dummies and an unrestricted constant (statsmodels' coint_johansen, the default) the statistics
    are not the paper's. Pinned so that a change shows."""
    result = johansen(data, VARIABLES, lags=1, det_order=0)
    assert "0.4482" in str(result) and "Rank at 5%: trace 1" in str(result)
