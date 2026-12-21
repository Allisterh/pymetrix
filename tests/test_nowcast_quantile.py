"""Quantile nowcasts and growth at risk from monthly data (pymetrix.nowcast_quantile).

Independent checks: each quantile's coefficients are statsmodels' QuantReg on the quarterly averages (or the quarter's
months, U-MIDAS) built by hand; the skewed t's quantiles equal the fitted quantiles at the four knots (Adrian,
Boyarchenko and Giannone); growth at risk and expected shortfall are the skewed t's quantile and its mean below it by
quadrature; the CRPS is the integral of (F(x) - 1{x >= y})^2 by quadrature; the backtest's pinball losses, coverage and
PITs are recomputed by hand from its quantiles and skewed t."""

import numpy as np
import pandas as pd
import pytest
from scipy import integrate

from pymetrix import Dataset, nowcast_backtest
from pymetrix.errors import PyMetrixError
from pymetrix.stats.predictive import skewt_pdf, skewt_quantiles
from pymetrix.nowcast_backtest import NowcastBacktestError
from pymetrix.nowcast_quantile import QuantileBridge, QuantileNowcast, pinball_loss, skewt_cdf, skewt_crps

LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)
DAY = "2025-02-15"


@pytest.fixture(scope="module")
def growth():
    quarterly = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    monthly = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    return quarterly, monthly


def _months(monthly: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Each indicator's first, second and third month of each quarter, by hand."""
    out = {}
    for n in names:
        for k in (1, 2, 3):
            s = monthly[n][monthly.index.month % 3 == k % 3]
            out[f"{n}_m{k}"] = pd.Series(s.to_numpy(), index=s.index.asfreq("Q"))
    return pd.DataFrame(out)


@pytest.mark.parametrize("form", ["bridge", "umidas"])
@pytest.mark.reference("QuantileBridge", ref="statsmodels QuantReg", what="coefficients at each quantile", tol="1e-8")
def test_each_quantile_is_quantreg(growth, form):
    from statsmodels.regression.quantile_regression import QuantReg

    quarterly, monthly = growth
    feb = monthly.as_of(DAY)
    fit = QuantileBridge("gy ~ gr + gip + pmi", form=form).fit(quarterly, feb)
    m = feb.frame[["gr", "gip", "pmi"]]
    if form == "bridge":
        x = m.groupby(m.index.asfreq("Q")).mean()
        x = x[m.groupby(m.index.asfreq("Q")).count().min(axis=1) == 3]  # complete quarters only (no month filled)
    else:
        x = _months(m, ["gr", "gip", "pmi"])
    both = pd.concat([quarterly.frame["gy"], x], axis=1).dropna()
    X = np.column_stack([np.ones(len(both)), both.drop(columns="gy").to_numpy()])
    for q in LEVELS:
        direct = QuantReg(both["gy"].to_numpy(), X).fit(q=q)
        np.testing.assert_allclose(fit.params[q].to_numpy(), direct.params, rtol=1e-8, atol=1e-8)
    assert list(fit.params.columns) == list(LEVELS)
    if form == "umidas":
        assert list(fit.params.index) == ["const"] + [f"{n}_m{k}" for n in ("gr", "gip", "pmi") for k in (1, 2, 3)]


def test_the_skewed_t_matches_the_quantiles_at_the_knots(growth):
    quarterly, monthly = growth
    feb, q = monthly.as_of(DAY), quarterly.as_of(DAY)
    now = QuantileBridge("gy ~ gr + gip + pmi").fit(q, feb).nowcast_quantiles(q, feb)
    assert isinstance(now, QuantileNowcast) and list(now.predicted.index.astype(str)) == ["2025Q1"]
    row = now.skewt.iloc[0].to_numpy()
    knots = [0.05, 0.25, 0.75, 0.95]
    np.testing.assert_allclose(skewt_quantiles(knots, *row), now.predicted.iloc[0][knots].to_numpy(), atol=1e-4)
    assert 2 < row[3] < 60  # an interior solution: four quantiles, four parameters
    assert np.all(np.diff(now.predicted.to_numpy()) >= 0)  # rearranged
    assert now.knot_gap.iloc[0] < 1e-4
    risk = now.at_risk().iloc[0]
    assert risk["growth at risk"] == pytest.approx(skewt_quantiles([0.05], *row)[0])
    q05 = risk["growth at risk"]
    mass = integrate.quad(lambda x: skewt_pdf(x, *row), -np.inf, q05)[0]
    mean = integrate.quad(lambda x: x * skewt_pdf(x, *row), -np.inf, q05)[0] / mass
    assert mass == pytest.approx(0.05, abs=1e-3) and risk["expected shortfall"] == pytest.approx(mean, rel=1e-6)
    assert risk["expected shortfall"] < risk["growth at risk"] < risk["median"]
    assert now.median.iloc[0] == now.predicted.iloc[0][0.5]
    d = now.density()
    assert integrate.trapezoid(d.to_numpy(), d.index.to_numpy()) == pytest.approx(1, abs=1e-2)
    frame = now.to_frame()
    assert {"q0.05", "xi", "nu", "growth at risk", "expected shortfall"} <= set(frame.columns)


def test_the_point_nowcast_is_the_median_and_the_backtest_takes_it(growth):
    quarterly, monthly = growth
    feb, q = monthly.as_of(DAY), quarterly.as_of(DAY)
    fit = QuantileBridge("gy ~ gr + gip + pmi").fit(q, feb)
    assert fit.nowcast(q, feb).equals(fit.fits[0.5].nowcast(q, feb).rename("gy"))


def test_scores_by_hand():
    row = np.array([1.0, 2.0, -1.5, 6.0])
    y = 0.3
    F = lambda x: skewt_cdf(x, *row)  # noqa: E731
    by_quad = (integrate.quad(lambda x: F(x) ** 2, -np.inf, y, limit=400)[0]
               + integrate.quad(lambda x: (1 - F(x)) ** 2, y, np.inf, limit=400)[0])
    assert skewt_crps(y, *row) == pytest.approx(by_quad, rel=1e-4)
    assert F(skewt_quantiles([0.3], *row)[0]) == pytest.approx(0.3, abs=1e-6)
    assert pinball_loss(2.0, 1.0, 0.1) == pytest.approx(0.1) and pinball_loss(0.0, 1.0, 0.1) == pytest.approx(0.9)
    now = QuantileNowcast("g", pd.DataFrame([skewt_quantiles(LEVELS, *row)], index=pd.PeriodIndex(["2025Q1"], freq="Q"),
                                            columns=list(LEVELS)),
                          pd.DataFrame([row], index=pd.PeriodIndex(["2025Q1"], freq="Q"), columns=["xi", "omega", "alpha", "nu"]))
    s = now.scores(y).iloc[0]
    assert s["CRPS"] == pytest.approx(by_quad, rel=1e-4) and s["PIT"] == pytest.approx(F(y))
    assert s["log score"] == pytest.approx(np.log(skewt_pdf(y, *row)))
    assert s["pinball 0.05"] == pytest.approx(float(pinball_loss(y, now.predicted.iloc[0][0.05], 0.05)))


def test_the_specification_is_checked(growth):
    with pytest.raises(PyMetrixError, match="must include"):
        QuantileBridge("gy ~ gr", quantiles=(0.1, 0.5, 0.9))
    with pytest.raises(PyMetrixError, match="form"):
        QuantileBridge("gy ~ gr", form="midas")
    quarterly, monthly = growth
    with pytest.raises(PyMetrixError, match="plain names"):
        QuantileBridge("gy ~ log(pmi)", form="umidas").fit(quarterly, monthly)


@pytest.fixture(scope="module")
def backtest(growth):
    quarterly, monthly = growth
    return nowcast_backtest(QuantileBridge("gy ~ gr + pmi"), quarterly, monthly, "gy", ("2023Q1", "2024Q4"), days=(-60, 0), step=30,
                            reestimate="year")


def test_the_backtest_scores_quantiles_and_densities(backtest):
    d = backtest.densities
    n = backtest.nowcasts
    assert d is not None and list(d.index) == list(n.index) and backtest.levels == LEVELS
    np.testing.assert_allclose(n["nowcast"].to_numpy(), d["q0.5"].to_numpy())  # the point: the median
    table = backtest.quantile_scores()
    for days, g in n.groupby("days"):
        for q in LEVELS:
            e = g["actual"] - d.loc[g.index, f"q{q:g}"]
            hand = np.mean(np.where(e >= 0, q * e, (q - 1) * e))
            assert table.loc[days, f"pinball {q:g}"] == pytest.approx(hand)
            assert table.loc[days, f"below {q:g}"] == pytest.approx(np.mean(g["actual"] <= d.loc[g.index, f"q{q:g}"]))
    dens = backtest.density_scores()
    pits = [float(skewt_cdf(a, *d.loc[i, ["xi", "omega", "alpha", "nu"]].to_numpy())) for i, a in n["actual"].items()]
    np.testing.assert_allclose(backtest.pit().to_numpy(), pits)
    assert dens["n"].sum() == len(n) and (dens["CRPS"] > 0).all()
    crps = [skewt_crps(a, *d.loc[i, ["xi", "omega", "alpha", "nu"]].to_numpy()) for i, a in n["actual"].items()]
    assert dens["CRPS"].mul(dens["n"]).sum() / dens["n"].sum() == pytest.approx(np.mean(crps))
    assert not backtest.scores().empty


def test_a_point_backtest_has_no_densities(growth):
    from pymetrix import Bridge

    quarterly, monthly = growth
    bt = nowcast_backtest(Bridge("gy ~ gr + pmi"), quarterly, monthly, "gy", ("2024Q1", "2024Q2"), days=(-30, 0), step=30)
    assert bt.densities is None and bt.levels == ()
    with pytest.raises(NowcastBacktestError, match="no densities"):
        bt.quantile_scores()


def test_the_windows_show_the_scores(backtest):
    from pymetrix.views import sections

    tabs = [t for t, _ in sections(backtest)]
    assert "Quantile scores" in tabs and "Density scores" in tabs
