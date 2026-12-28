"""Quantile regression, a wrapper of statsmodels' QuantReg."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from statsmodels.regression.quantile_regression import QuantReg  # noqa: E402

from pymetrix import Dataset, Equation, Quantile, quantile_process  # noqa: E402


@pytest.fixture(scope="module")
def data():
    """y = 1 + 2x + (0.5 + x) e: the spread grows with x, so the slope rises with the quantile."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 2, 500)
    y = 1 + 2 * x + (0.5 + x) * rng.normal(size=500)
    return Dataset.from_frame(pd.DataFrame({"i": range(500), "x": x, "y": y}), entity="i")


@pytest.mark.reference("Quantile", ref="statsmodels QuantReg", what="coefficients and standard errors", tol="default")
def test_matches_statsmodels(data):
    for q, cov in ((0.5, "robust"), (0.9, "iid")):
        ours = Equation("y ~ x").fit(data, method=Quantile(q=q, vcov=cov))
        X = np.column_stack([np.ones(500), data["x"].to_numpy()])
        ref = QuantReg(data["y"].to_numpy(), X).fit(q=q, vcov=cov)
        assert np.allclose(ours.params.values, ref.params) and np.allclose(ours.params.se, ref.bse)
        assert ours.stats["pseudo_r2"] == pytest.approx(ref.prsquared) and ours.stats["q"] == q


def test_median_of_a_constant_is_the_median(data):
    fit = Equation("y ~ 1").fit(data, method=Quantile(q=0.5))
    middle = np.sort(data["y"].to_numpy())[249:251]  # with an even count, any value between the middle two is a median
    assert middle[0] - 1e-6 <= fit.params["const"] <= middle[1] + 1e-6


def test_the_process_shows_slopes_rising_with_the_quantile(data):
    pytest.importorskip("matplotlib")
    proc = quantile_process(Equation("y ~ x"), data, quantiles=(0.1, 0.5, 0.9))
    slopes = [f.params["x"] for f in proc.fits.values()]
    assert slopes[0] < slopes[1] < slopes[2] and slopes[0] < 1 < 3 < slopes[2]
    table = proc.table().to_frame()
    assert list(table["quantile"])[-1] == "OLS"
    fig = proc.plot()
    assert [p.title for p in fig.panels] == ["const", "x"]


def test_the_process_band_is_each_fits_interval(data):
    """The plotted band follows the summary's distribution (Student's t on the residual degrees of freedom), as
    params.interval, so the plot and the table agree."""
    pytest.importorskip("matplotlib")
    from scipy import stats

    proc = quantile_process(Equation("y ~ x"), data, quantiles=(0.25, 0.5, 0.75), alpha=0.1)
    fig = proc.plot()
    for panel, name in zip(fig.panels, ["const", "x"]):
        band = panel.layers[0]
        for q, fit in proc.fits.items():
            ci = fit.params.interval(0.1)
            assert band.lower[q] == pytest.approx(ci.loc[name, "lower"], rel=1e-12)
            assert band.upper[q] == pytest.approx(ci.loc[name, "upper"], rel=1e-12)
    fit = proc.fits[0.5]
    i = list(fit.params.names).index("x")
    t = stats.t.ppf(0.95, fit.stats["df_resid"])
    assert band.upper[0.5] - fit.params["x"] == pytest.approx(t * fit.params.se[i], rel=1e-12)
    assert t > stats.norm.ppf(0.95)


def test_requirements(data):
    with pytest.raises(ValueError, match="between 0 and 1"):
        Quantile(q=1.2)
    with pytest.raises(ValueError, match="weights"):
        Equation("y ~ x").fit(data, method=Quantile(), weights="x")


def test_the_estimate_dialog_offers_it(data):
    from pymetrix.commands import FitEquation, Session

    s = Session()
    s.objects["data"] = data
    s.run(FitEquation("y ~ x", method="Quantile regression", method_settings="q=0.25"))
    assert "method=Quantile(q=0.25)" in s.script() and "Quantile 0.25" in str(s["fit"].summary())


def test_nid_standard_errors_follow_the_spread_of_estimates():
    """vcov='nid' (Hendricks and Koenker 1992) estimates each observation's error density, so with errors whose spread
    grows with x its slope standard error tracks the spread of the estimates across samples; it uses the exact solver.
    (The replication tests it against quantreg's printed output on Engel's data.)"""
    rng = np.random.default_rng(1)
    slopes, ses = [], []
    for draw in range(150):
        x = rng.uniform(0, 2, 300)
        y = 1 + 2 * x + (0.2 + x) * rng.normal(size=300)
        panel = Dataset.from_frame(pd.DataFrame({"i": range(300), "x": x, "y": y}), entity="i")
        fit = Equation("y ~ x").fit(panel, method=Quantile(q=0.75, vcov="nid"))
        slopes.append(fit.params.values[1]), ses.append(fit.params.se[1])
        if draw == 0:
            assert "exact linear programme" in fit.extra["notes"][0] and "nid (Hendricks-Koenker" in fit.extra["notes"][0]
    assert np.median(ses) == pytest.approx(np.std(slopes), rel=0.15)
    with pytest.raises(ValueError, match="vcov is"):
        Quantile(vcov="ker")


@pytest.mark.parametrize("solver", ["statsmodels", "highs"])
def test_a_regressor_the_sample_cannot_estimate_is_refused_as_least_squares_refuses_it(solver):
    """A COVID dummy in a regression of US GDP growth estimated to 2019Q4 is 0 in every observation. Least squares
    refuses it ("perfectly collinear"); quantile regression reported its coefficient as 0.0000 with a standard error
    of 0 (and a regressor and twice it split their effect, with finite standard errors). It now refuses the same way."""
    import pandas as pd

    from pymetrix import Dataset, Equation, Quantile
    from pymetrix.errors import SpecificationError

    q = Dataset.example("us_macro").derive(dy="400*dlog(gdpc1)")
    f = q.frame[["dy"]].dropna()
    f["covid"] = ((f.index >= pd.Period("2020Q2")) & (f.index <= pd.Period("2020Q3"))).astype(float)
    f["twice"] = 2 * f["dy"].shift(1)
    data = Dataset.from_frame(f).with_sample(end="2019Q4")
    with pytest.raises(SpecificationError, match="perfectly collinear"):
        Equation("dy ~ dy[-1] + covid").fit(data)
    with pytest.raises(SpecificationError, match="perfectly collinear"):
        Equation("dy ~ dy[-1] + covid").fit(data, method=Quantile(q=0.1, solver=solver))
    with pytest.raises(SpecificationError, match="perfectly collinear"):
        Equation("dy ~ dy[-1] + twice").fit(data, method=Quantile(q=0.5, solver=solver))
    fit = Equation("dy ~ dy[-1]").fit(data, method=Quantile(q=0.1, solver=solver))  # without it, as before
    assert np.isfinite(fit.params.se).all()
