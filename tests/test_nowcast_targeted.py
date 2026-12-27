"""Targeted predictors (Bai and Ng 2008): hard and soft thresholding, then a factor model or a bridge equation.

Independent checks: hard thresholding against a hand loop of statsmodels OLS t-tests (each indicator's quarterly average
with a constant and the target's lags); least angle regression's order of entry against scikit-learn's lars_path and
the elastic net's against scikit-learn's ElasticNet fitted at each penalty of the path (both skipped without the
``[ml]`` extra); the model on the kept series against DynamicFactor and Bridge fitted directly; the backtest's record of
what was kept against the selection run on the data known on each estimation day."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from pymetrix import Bridge, Dataset, DynamicFactor, nowcast_backtest
from pymetrix.errors import PyMetrixError
from pymetrix.nowcast_backtest import NowcastBacktestError
from pymetrix.nowcast_targeted import TargetedPredictors, enet_coefficients, entry_order, lar_order, select_predictors

pytestmark = pytest.mark.filterwarnings("ignore:EM reached maximum number of iterations")
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
CANDIDATES = ("gr", "gip", "gemp", "pmi", "n1", "n2", "n3")
DAY = "2025-02-15"


@pytest.fixture(scope="module")
def growth():
    quarterly = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    monthly = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    rng = np.random.default_rng(11)
    noise = {f"n{k}": pd.Series(rng.normal(0, 1, len(monthly.frame)), index=monthly.frame.index) for k in (1, 2, 3)}
    noise["n3"] = noise["n3"] + 0.02 * monthly.frame["pmi"]  # nearly noise
    return quarterly, monthly.with_series(**noise)


def _design(quarterly, monthly, lags=1):
    m = monthly.frame[list(CANDIDATES)]
    q = m.index.asfreq("Q")
    means = m.groupby(q).mean().where(m.groupby(q).count() == 3)
    y = quarterly.frame["gy"]
    frame = pd.concat([y, *[y.shift(k).rename(f"l{k}") for k in range(1, lags + 1)], means], axis=1).dropna()
    return frame


@pytest.mark.parametrize("lags", [1, 2])
@pytest.mark.reference("select_predictors", ref="statsmodels OLS t-tests in a loop",
                       what="kept series and t statistics", tol="1e-10")
def test_hard_thresholding_is_a_loop_of_t_tests(growth, lags):
    import statsmodels.api as sm

    quarterly, monthly = growth
    table = select_predictors(quarterly, monthly, "gy", CANDIDATES, rule="hard", threshold=1.65, lags=lags)
    frame = _design(quarterly, monthly, lags)
    for name in CANDIDATES:
        X = sm.add_constant(frame[[f"l{k}" for k in range(1, lags + 1)] + [name]])
        res = sm.OLS(frame["gy"], X).fit()
        assert table.loc[name, "t"] == pytest.approx(res.tvalues[name], rel=1e-10)
        assert table.loc[name, "coefficient"] == pytest.approx(res.params[name], rel=1e-10)
        assert bool(table.loc[name, "kept"]) == (abs(res.tvalues[name]) > 1.65)
    assert {"gr", "gip", "gemp", "pmi"} <= set(table.index[table["kept"]])
    assert not table.loc["n1", "kept"] and not table.loc["n2", "kept"]


def _cleared(quarterly, monthly):
    frame = _design(quarterly, monthly)
    W = np.column_stack([np.ones(len(frame)), frame["l1"]])
    X = frame[list(CANDIDATES)].to_numpy()
    X = (X - X.mean(0)) / X.std(0)
    clear = lambda v: v - W @ np.linalg.lstsq(W, v, rcond=None)[0]  # noqa: E731
    return np.column_stack([clear(X[:, j]) for j in range(X.shape[1])]), clear(frame["gy"].to_numpy())


def test_lars_keeps_the_first_to_enter(growth):
    quarterly, monthly = growth
    table = select_predictors(quarterly, monthly, "gy", CANDIDATES, rule="lars", keep=3)
    X, y = _cleared(quarterly, monthly)
    first = int(np.argmax(np.abs(X.T @ y)))  # the first to enter: the most correlated with y
    assert table["entered"].iloc[first] == 1
    assert int(table["kept"].sum()) == 3 and set(table.index[table["kept"]]) == set(table.index[table["entered"] <= 3])


@pytest.mark.skipif(not HAS_SKLEARN, reason="the [ml] extra (scikit-learn) is not installed")
def test_lars_is_scikit_learns_order(growth):
    from sklearn.linear_model import lars_path

    quarterly, monthly = growth
    X, y = _cleared(quarterly, monthly)
    assert lar_order(X, y) == [int(j) for j in lars_path(X, y, method="lar")[1]]
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(60, 10))
    v = Z @ rng.normal(size=10) + rng.normal(size=60)
    Z, v = Z - Z.mean(0), v - v.mean()
    assert lar_order(Z, v) == [int(j) for j in lars_path(Z, v, method="lar")[1]]


@pytest.mark.skipif(not HAS_SKLEARN, reason="the [ml] extra (scikit-learn) is not installed")
@pytest.mark.reference("select_predictors", ref="scikit-learn enet_path",
                       what="selection order and coefficients", tol="1e-8")
def test_the_elastic_net_is_scikit_learns_path(growth):
    from sklearn.linear_model import ElasticNet

    quarterly, monthly = growth
    table = select_predictors(quarterly, monthly, "gy", CANDIDATES, rule="elastic_net", keep=3, l1_ratio=0.5)
    X, y = _cleared(quarterly, monthly)
    top = np.max(np.abs(X.T @ y)) / (len(y) * 0.5)  # the smallest penalty with every coefficient zero
    alphas = np.logspace(np.log10(top), np.log10(top * 1e-3), 100)
    coefs = np.column_stack([ElasticNet(alpha=a, l1_ratio=0.5, fit_intercept=False, tol=1e-12, max_iter=200_000).fit(X, y).coef_
                             for a in alphas])  # ElasticNet fitted at each penalty, by hand
    assert np.all(coefs[:, 0] == 0) and np.all(coefs[:, -1] != 0)
    grid, path = enet_coefficients(X, y, 0.5)
    np.testing.assert_allclose(grid, alphas, rtol=1e-12)
    np.testing.assert_allclose(path, coefs, atol=1e-8)
    order = entry_order(X, y, coefs)
    entered = table["entered"].dropna().sort_values()
    assert [CANDIDATES.index(n) for n in entered.index] == order
    assert set(table.index[table["kept"]]) == {CANDIDATES[j] for j in order[:3]}
    first = [int(np.argmax(np.abs(coefs[j]) > 0)) for j in order]
    assert first == sorted(first)  # in the order of the penalty at which each became non-zero


@pytest.mark.skipif(HAS_SKLEARN, reason="checks the message without the [ml] extra")
def test_the_elastic_net_needs_the_ml_extra(growth):
    quarterly, monthly = growth
    with pytest.raises(ImportError, match=r"pymetrix\[ml\]"):
        select_predictors(quarterly, monthly, "gy", CANDIDATES, rule="elastic_net")


def test_the_model_is_fitted_on_the_kept_series(growth):
    quarterly, monthly = growth
    feb, q = monthly.as_of(DAY), quarterly.as_of(DAY)
    tp = TargetedPredictors("gy", candidates=CANDIDATES, threshold=1.65).fit(q, feb)
    kept = list(tp.kept)
    assert "n1" not in kept and "pmi" in kept
    direct = DynamicFactor(monthly=kept, quarterly=["gy"], factors=1).fit(q, feb)
    np.testing.assert_allclose(tp.model.result.params.to_numpy(), direct.result.params.to_numpy(), rtol=1e-8)
    np.testing.assert_allclose(tp.nowcast(q, feb).to_numpy(), direct.nowcast("gy").to_numpy(), rtol=1e-8)
    bridge = TargetedPredictors("gy", candidates=CANDIDATES, model="bridge").fit(q, feb)
    by_hand = Bridge(f"gy ~ {' + '.join(bridge.kept)}").fit(q, feb)
    assert bridge.nowcast(q, feb).equals(by_hand.nowcast(q, feb))
    assert bridge.nowcast_density(q, feb).forecast.equals(by_hand.nowcast_density(q, feb).forecast)
    assert "kept" in tp.summary().notes[-1]


def test_the_backtest_records_what_was_kept(growth):
    from pymetrix.nowcast import as_of

    quarterly, monthly = growth
    spec = TargetedPredictors("gy", candidates=CANDIDATES, threshold=1.65, model="bridge")
    bt = nowcast_backtest(spec, quarterly, monthly, "gy", ("2023Q1", "2023Q4"), days=(-60, 0), step=30, reestimate="year")
    chosen = bt.selected()
    assert "selected" in bt.nowcasts.columns and len(chosen) == bt.nowcasts["estimated"].nunique()
    for day, row in chosen.iterrows():
        table = spec.select(as_of(quarterly, day), as_of(monthly, day))
        assert row["selected"] == ", ".join(table.index[table["kept"]])
    from pymetrix.views import sections

    assert "Selected" in [t for t, _ in sections(bt)]
    plain = nowcast_backtest(Bridge("gy ~ gr"), quarterly, monthly, "gy", ("2023Q1", "2023Q1"), days=(-30, 0), step=30)
    with pytest.raises(NowcastBacktestError, match="selects no series"):
        plain.selected()


def test_the_specification_is_checked(growth):
    quarterly, monthly = growth
    with pytest.raises(PyMetrixError, match="rule"):
        TargetedPredictors("gy", rule="soft")
    with pytest.raises(PyMetrixError, match="no candidate"):
        TargetedPredictors("gy", candidates=("n1", "n2"), threshold=50).fit(quarterly, monthly)
    with pytest.raises(PyMetrixError, match="no indicator"):
        select_predictors(quarterly, monthly, "gy", ["nope"])
