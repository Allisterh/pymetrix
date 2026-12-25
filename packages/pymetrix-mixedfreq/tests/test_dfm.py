"""The annual-target dynamic factor model: equal to Chow-Lin and Fernandez where it reduces to them, exact adding-up
and identity in the series and every draw, better quarters than a disaggregation without indicators on a simulated
economy whose GDP was never measured quarterly, partial high-frequency observations, and refusals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pymetrix import Dataset, TemporalDisaggregation
from pymetrix.errors import DataError, NotFoundError, SpecificationError

from pymetrix_mixedfreq import AnnualTargetDFM, example_economy

IND = ["x1", "x2", "x3", "x4"]


@pytest.fixture(scope="module")
def economy():
    return example_economy(years=16, indicators=4, seed=3)


@pytest.fixture(scope="module")
def fitted(economy):
    annual, quarterly, _ = economy
    return AnnualTargetDFM(["cons", "inv", "gov"], IND, total="gdp").fit(annual, quarterly)


@pytest.mark.reference("pymetrix_mixedfreq.AnnualTargetDFM", ref="TemporalDisaggregation (Chow-Lin, Fernandez)",
                       what="series with the factor loading fixed at zero", tol="1e-9")
@pytest.mark.parametrize("rho", [0.0, 0.6])
def test_reduces_to_chow_lin_and_fernandez(economy, rho):
    annual, quarterly, _ = economy
    low = Dataset.from_frame(annual.frame[["gdp"]])
    q = Dataset.from_frame(quarterly.frame.iloc[: 4 * 16])  # no ragged edge: the same quarters as Chow-Lin
    fit = AnnualTargetDFM(["gdp"], IND, form="levels", fixed={"gamma:gdp": 0.0, "rho:gdp": rho}).fit(low, q)
    td = TemporalDisaggregation("gdp ~ 1", rho=rho).fit(low, q)
    scale = float(np.abs(td.series).max())
    assert np.abs(fit.series["gdp"] - td.series.reindex(fit.series.index)).max() < 1e-9 * scale
    assert fit.mu.iloc[0] == pytest.approx(float(td.params[0]), rel=1e-9)
    rw = AnnualTargetDFM(["gdp"], IND, form="differences", errors="white", fixed={"gamma:gdp": 0.0}).fit(low, q)
    fern = TemporalDisaggregation("gdp ~ 1 + obsnum()", method="fernandez").fit(low, q)
    assert np.abs(rw.series["gdp"] - fern.series.reindex(rw.series.index)).max() < 1e-9 * scale


def test_adds_up_and_meets_the_identity(fitted, economy):
    annual, _, truth = economy
    assert fitted.check() < 1e-8
    s = fitted.series
    assert list(s.columns) == ["cons", "inv", "gov", "gdp"]
    years = s.iloc[: 4 * 16].to_numpy().reshape(16, 4, 4).sum(axis=1)
    assert np.allclose(years[:, 3], annual.frame["gdp"].to_numpy(), atol=1e-8)  # gdp in every year
    assert np.allclose(years[5:, 0], annual.frame["cons"].to_numpy()[5:], atol=1e-8)  # cons where it is known
    assert np.allclose(s["gdp"], s[["cons", "inv", "gov"]].sum(axis=1), atol=1e-9)
    paths = fitted.draws(40, seed=2)
    v = paths.values.reshape(40, 4, len(s))
    assert np.allclose(v[:, 3], v[:, :3].sum(axis=1), atol=1e-8)  # every draw meets the identity
    yearly = v[:, 3, : 4 * 16].reshape(40, 16, 4).sum(axis=2)
    assert np.allclose(yearly, annual.frame["gdp"].to_numpy()[None], atol=1e-7)  # and the annual values
    assert v[:, 3].std(axis=0).max() > 0
    assert (fitted.sd["gdp"].iloc[-2:] > fitted.sd["gdp"].iloc[10:50].mean()).all()  # the ragged edge is less sure


def test_better_quarters_than_without_indicators(fitted, economy):
    annual, quarterly, truth = economy
    low = Dataset.from_frame(annual.frame[["gdp"]])
    plain = TemporalDisaggregation("gdp ~ 1 + obsnum()", method="fernandez").fit(low, quarterly)
    true = truth.frame["gdp"].iloc[: 4 * 16].to_numpy()
    ours = fitted.series["gdp"].iloc[: 4 * 16].to_numpy()
    theirs = plain.series.reindex(fitted.series.index[: 4 * 16]).to_numpy()
    corr = lambda a: np.corrcoef(np.diff(a), np.diff(true))[0, 1]  # noqa: E731
    rmse = lambda a: float(np.sqrt(np.mean((np.diff(a) - np.diff(true)) ** 2)))  # noqa: E731
    assert corr(ours) > 0.9 and corr(ours) > corr(theirs)
    assert rmse(ours) < 0.7 * rmse(theirs)  # the quarterly changes, from the indicators
    assert fitted.factors.shape == (len(fitted.series), 1)
    assert np.corrcoef(fitted.factors.iloc[:, 0], quarterly.frame["x1"].reindex(fitted.series.index).fillna(0))[0, 1] > 0.5
    text = str(fitted.summary())
    assert "Experimental" in text and "mu:cons" in text and "used only in years without the full breakdown" in text
    assert fitted.provenance.method["plugin"] == "pymetrix-mixedfreq"
    assert list(fitted.loadings().columns) == ["factor 1", "idiosyncratic variance"]


def test_partly_observed_at_the_high_frequency(economy):
    """GDP measured quarterly in the last four years: the series equals those quarters exactly."""
    annual, quarterly, truth = economy
    frame = quarterly.frame.copy()
    frame["gdp"] = np.nan
    frame.loc[frame.index[48:64], "gdp"] = truth.frame["gdp"].iloc[48:64].to_numpy()
    fit = AnnualTargetDFM(["cons", "inv", "gov"], IND, total="gdp").fit(annual, Dataset.from_frame(frame))
    assert np.allclose(fit.series["gdp"].iloc[48:64], truth.frame["gdp"].iloc[48:64], atol=1e-7)
    assert fit.check() < 1e-7
    bad = frame.copy()
    bad.loc[bad.index[48], "gdp"] += 5.0
    with pytest.raises(DataError, match="do not add up"):
        AnnualTargetDFM(["cons", "inv", "gov"], IND, total="gdp").fit(annual, Dataset.from_frame(bad))


def test_refusals(economy):
    annual, quarterly, _ = economy
    frame = annual.frame.copy()
    frame.loc[frame.index[8], "gdp"] += 1.0
    with pytest.raises(DataError, match="not the sum"):
        AnnualTargetDFM(["cons", "inv", "gov"], IND, total="gdp").fit(Dataset.from_frame(frame), quarterly)
    with pytest.raises(NotFoundError):
        AnnualTargetDFM(["nope"], IND).fit(annual, quarterly)
    with pytest.raises(SpecificationError, match="fixed"):
        AnnualTargetDFM(["gdp"], IND, fixed={"beta": 1.0})
    with pytest.raises(SpecificationError, match="form"):
        AnnualTargetDFM(["gdp"], IND, form="logs")
    with pytest.raises(SpecificationError, match="more factors"):
        AnnualTargetDFM(["gdp"], ["x1"], factors=2)
    short = Dataset.from_frame(annual.frame.iloc[:3])
    with pytest.raises(DataError, match="too few"):
        AnnualTargetDFM(["gdp"], IND).fit(short, quarterly)


def test_refusals_name_the_series_and_the_frequencies(economy):
    """An indicator or a component with no values, and low-frequency data at the indicators' own frequency, are refused
    by name before the optimiser starts (they were "the likelihood could not be evaluated at the starting values")."""
    annual, quarterly, _ = economy
    q = quarterly.frame.copy()
    q["x2"] = np.nan
    with pytest.raises(DataError, match="x2 has no values"):
        AnnualTargetDFM(["cons", "inv", "gov"], IND, total="gdp").fit(annual, Dataset.from_frame(q))
    a = annual.frame.copy()
    a["inv"] = np.nan
    with pytest.raises(DataError, match="inv has no low-frequency value"):
        AnnualTargetDFM(["cons", "inv", "gov"], IND).fit(Dataset.from_frame(a), quarterly)
    same = annual.frame.copy()
    same.index = pd.period_range("2000Q1", periods=len(same), freq="Q", name="time")
    with pytest.raises(SpecificationError, match="lower frequency"):
        AnnualTargetDFM(["gdp"], IND).fit(Dataset.from_frame(same), quarterly)
