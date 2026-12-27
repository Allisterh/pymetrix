"""Replication: Johansen and Juselius (1990), Danish money demand (examples/replications/johansen_juselius_1990.ipynb).

VECM(lags=1, deterministic="ci", seasons=4) on the paper's data at ranks 0 to 4, against the article's printed numbers
(data/published/johansen_juselius1990.json, read from Table 2, Table 3 and the text of p. 183): the eigenvalues implied
by the maximised likelihoods (four decimals), the first cointegrating vector normalised on money with its restricted
constant (two decimals), its adjustment weights alpha (three decimals), and the rank test's trace statistics with the
paper's centred seasonal dummies and restricted constant (two decimals), each to half a unit in the last printed
decimal. Two of Table 3's printed maximal-eigenvalue statistics differ by a unit from the values implied by the
eigenvalues printed in Table 2, a documented difference: those are checked to 0.01.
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


@pytest.mark.reference("VECM", ref="Published: Johansen and Juselius (1990), Danish money demand (H1*), Table 2 and p. 183",
                       what="eigenvalues (from the likelihoods at each rank), the normalised cointegrating vector with its "
                            "constant and the adjustment weights",
                       tol="half a unit in the last printed decimal (4, 2 and 3 decimals)")
def test_the_eigenvalues_and_the_relation(data):
    fits = {r: VECM(VARIABLES, lags=1, rank=r, deterministic="ci", seasons=4).fit(data) for r in range(5)}
    T = fits[1].stats["nobs"]
    loglike = {r: f.stats["loglike"] for r, f in fits.items()}
    ours = {f"eigenvalue{r}": 1 - np.exp(-2 * (loglike[r] - loglike[r - 1]) / T) for r in range(1, 5)}
    beta = fits[1].beta["ce1"]
    ours |= {"beta_lry": beta["lry"], "beta_ibo": beta["ibo"], "beta_ide": beta["ide"],
             "beta_const": float(np.asarray(fits[1].backend_result.det_coef_coint).ravel()[0])}
    ours |= {f"alpha_{name}": value for name, value in fits[1].alpha["ce1"].items()}
    table = compare("johansen_juselius1990", ours)
    decimals = gallery.published("johansen_juselius1990")["printed_decimals"]
    for name, row in table.iterrows():
        assert abs(row["difference"]) <= 0.5 * 10.0 ** -decimals[name] + 1e-12, (name, row)


@pytest.mark.reference("johansen", ref="Published: Johansen and Juselius (1990), Danish money demand (H1*), Table 3",
                       what="trace and maximal-eigenvalue statistics with centred seasonal dummies and a restricted "
                            "constant",
                       tol="0.005 (two printed decimals); two max-eigenvalue statistics 0.01 (documented difference)")
def test_the_rank_tests_statistics(data):
    result = johansen(data, VARIABLES, lags=1, seasons=4, restricted_constant=True)
    published = gallery.published("johansen_juselius1990")
    frame = result.table.to_frame()
    assert np.abs(frame["trace"].to_numpy() - published["trace"]).max() <= 0.005, frame["trace"]
    maxeig = frame["max-eig"].to_numpy()
    difference = np.abs(maxeig - published["max_eigenvalue"])
    assert difference[2:].max() <= 0.005 and difference[:2].max() <= 0.01, maxeig
    # for these two, pymetrix's are the values implied by the eigenvalues printed in Table 2
    eigenvalues = np.array([published["values"][f"eigenvalue{r}"] for r in range(1, 3)])
    assert np.allclose(maxeig[:2], -53 * np.log(1 - eigenvalues), atol=0.005)
    # the 5% critical value for r = 0 (Osterwald-Lenum's Table 1*) is 53.12: the trace test does not reject at 5%
    assert result.rank_trace == 0 and result.rank_maxeig == 1


def test_the_rank_test_without_the_papers_terms_is_unchanged(data):
    """With no seasonal dummies and an unrestricted constant (statsmodels' coint_johansen, the default) the statistics
    are not the paper's. Pinned so that a change shows."""
    result = johansen(data, VARIABLES, lags=1, det_order=0)
    assert "0.4482" in str(result) and "Rank at 5%: trace 1" in str(result)
