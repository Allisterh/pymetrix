"""Replication: Bai and Perron (2003), multiple breaks in the US real interest rate
(examples/replications/bai_perron_2003.ipynb).

The data are Bai and Perron's real.dat (Journal of Applied Econometrics data archive, CC BY 4.0), kept in
examples/replications/data/bai_perron_real.csv. The reference is the output of Bai and Perron's own GAUSS program for
their Section 6.1 model, as Zeileis and Kleiber (2005) filed it with their replication files
(data/published/bai_perron2003.json); the printed Table 1 itself was not reached. A mean that may shift, at most five
breaks, segments of at least 15 quarters: the sums of squared residuals for 0 to 5 breaks to the program's eight
printed decimals, the break dates for each number of breaks, the program's BIC from pymetrix's sums of
squares, the number of breaks the BIC chooses (two), and the regime means to the six printed decimals.

pymetrix names a break by the first period of the new regime (1972Q4); Bai and Perron's program and strucchange by
the observation that ends the old one (47, 1972Q3): the test converts.
"""

import numpy as np
import pandas as pd
import pytest

from _replications import FOLDER, gallery

PUBLISHED = gallery.published("bai_perron2003")
T = 103


@pytest.fixture(scope="module")
def breaks():
    from pymetrix import OLS, Dataset, Equation, bai_perron

    frame = pd.read_csv(FOLDER / "data" / "bai_perron_real.csv", comment="#")
    data = Dataset.from_frame(frame.set_index(pd.PeriodIndex(frame.quarter, freq="Q"))[["rate"]])
    return bai_perron(Equation("rate ~ 1").fit(data, method=OLS()), max_breaks=5, trim=0.15)


def _last_of_regime(dates: str, index: pd.PeriodIndex) -> list[int]:
    """pymetrix's dates (first periods of new regimes) as Bai and Perron's observation numbers (1-based, the last
    period of the regime before)."""
    return [index.get_loc(pd.Period(date, freq="Q")) for date in dates.split(", ")] if dates else []


@pytest.mark.reference("bai_perron", ref="Bai and Perron's GAUSS program (brcode.src), their Section 6.1 model, "
                       "output filed by Zeileis and Kleiber (2005)",
                       what="sums of squared residuals and break dates for 0 to 5 breaks, the BIC values and the BIC's "
                            "choice, regime means",
                       tol="5e-9 (eight printed decimals); means 5e-7")
def test_breaks_in_the_real_interest_rate(breaks):
    table, index = breaks.by_count, breaks.index
    ssr = table["SSR"].astype(float).to_numpy()
    assert len(index) == T and str(index[0]) == "1961Q1" and str(index[-1]) == "1986Q3"
    assert np.allclose(ssr[1:], PUBLISHED["ssr"][1:], atol=5e-9, rtol=0)
    assert ssr[0] == pytest.approx(PUBLISHED["ssr"][0], abs=1e-9)
    for m, dates in PUBLISHED["breaks"].items():
        assert _last_of_regime(table.loc[int(m), "dates"], index) == dates, m
    # Bai and Perron's criteria, ln(SSR/T) plus a penalty per break, from pymetrix's sums of squares
    m = np.arange(6)
    bic = np.log(ssr / T) + 2 * m * np.log(T) / T
    assert np.allclose(bic, PUBLISHED["bic"], atol=5e-9, rtol=0)
    assert breaks.chosen == PUBLISHED["chosen_by_bic"] == int(np.argmin(bic))
    means = breaks.segments().to_frame()["coef"].to_numpy()
    assert np.allclose(means, PUBLISHED["regime_means"]["2"], atol=5e-7, rtol=0)


def test_the_three_break_regimes(breaks):
    """With three breaks: the regime means the program prints, from pymetrix's dates."""
    frame = pd.read_csv(FOLDER / "data" / "bai_perron_real.csv", comment="#")
    ends = _last_of_regime(breaks.by_count.loc[3, "dates"], breaks.index)
    regimes = np.searchsorted(np.array(ends), np.arange(1, T + 1), side="left")
    means = frame.rate.groupby(regimes).mean().to_numpy()
    assert np.allclose(means, PUBLISHED["regime_means"]["3"], atol=5e-7, rtol=0)
