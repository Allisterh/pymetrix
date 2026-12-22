"""Bounds (an exact quadratic programme), infeasibility reports, truncated draws, and Ando's (2024) smoothness, in
``reconcile``, ``solve_balancing`` and ``Constraints.report``.

The bounded minimum is checked against SciPy's SLSQP (a different algorithm) on seeded random problems, and through
its optimality conditions; the smoothness against Ando's closed form, written out here from the paper."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.filterwarnings("ignore:Singular Jacobian matrix:UserWarning")  # the reference solver's
from scipy import optimize

from pymetrix import Constraints, Dataset, reconcile
from pymetrix._conditional import bounded, relaxation, truncated
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.extension import solve_balancing

SEEDS = (1, 2, 3, 4, 5, 6)


def _slsqp(Q, p, A, b, lo, hi):
    """The reference minimum, by SciPy's trust-region constrained solver (a different algorithm)."""
    obj = lambda y: (y - p) @ Q @ (y - p)  # noqa: E731
    cons = [optimize.LinearConstraint(A, b, b)] if len(b) else []
    res = optimize.minimize(obj, np.clip(p, lo, hi), jac=lambda y: 2 * Q @ (y - p), hess=lambda y: 2 * Q, constraints=cons,
                            bounds=optimize.Bounds(lo, hi), method="trust-constr",
                            options={"gtol": 1e-12, "xtol": 1e-14, "maxiter": 5000})
    return res.x, obj


def _accounts(seed: int = 0, n: int = 24) -> Dataset:
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2015Q1", periods=n, freq="Q")
    cons = 100 + np.cumsum(rng.normal(1, 1, n))
    inv = 20 + rng.normal(0, 3, n)
    stocks = rng.normal(0.3, 1.0, n)  # changes in inventories: legitimately negative
    imports = np.abs(rng.normal(1.0, 0.8, n))
    gdp = cons + inv + stocks - imports + 6 + rng.normal(0, 1, n)  # preliminary components short of GDP
    return Dataset.from_frame(pd.DataFrame({"cons": cons, "inv": inv, "stocks": stocks, "negm": -imports, "gdp": gdp}, index=idx))


# -- the kernel ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_bounded_minimum_matches_slsqp_and_meets_the_optimality_conditions(seed):
    rng = np.random.default_rng(seed)
    n, k = 25, 3
    M = rng.normal(size=(n, n))
    Q = M @ M.T + 0.1 * np.eye(n)
    p = rng.normal(size=n)
    A = rng.normal(size=(k, n))
    b = A @ p + 3 * rng.normal(size=k)
    lo, hi = np.full(n, -0.5), np.full(n, np.inf)
    hi[:4] = 0.3
    out = bounded(Q, p, A, b, lower=lo, upper=hi)
    assert out.feasible and out.miss < 1e-9
    assert np.all(out.y >= lo - 1e-12) and np.all(out.y <= hi + 1e-12)
    ref, obj = _slsqp(Q, p, A, b, lo, hi)
    assert obj(out.y) <= obj(ref) + 1e-7 * max(1.0, obj(ref))
    # KKT: the gradient plus A' mu is zero on the free values, of the right sign at the bounds
    g = 2 * Q @ (out.y - p)
    free = out.active == 0
    mu = np.linalg.lstsq(A[:, free].T, -g[free], rcond=None)[0]
    lam = g + A.T @ mu
    assert np.allclose(lam[free], 0, atol=1e-7 * max(1.0, np.abs(g).max()))
    assert np.all(lam[out.active == -1] >= -1e-7) and np.all(lam[out.active == 1] <= 1e-7)


def test_bounds_that_do_not_bind_leave_the_unbounded_minimum():
    rng = np.random.default_rng(0)
    Q = np.diag(rng.uniform(1, 2, 6))
    p = rng.normal(size=6)
    A, b = np.ones((1, 6)), np.array([p.sum() + 0.1])
    out = bounded(Q, p, A, b, lower=p - 10, upper=p + 10)
    assert out.iterations == 0 and not out.active.any()
    from pymetrix._conditional import minimum

    assert np.allclose(out.y, minimum(Q, p, A, b)[0])


def test_relaxation_is_zero_when_feasible_and_says_where_when_not():
    A, b = np.ones((1, 3)), np.array([3.0])
    down, up = relaxation(A, b, np.zeros(3), np.full(3, 2.0))
    assert down.sum() == pytest.approx(0) and up.sum() == pytest.approx(0)
    down, up = relaxation(A, b, np.zeros(3), np.full(3, 0.5))  # at most 1.5 in all: 1.5 short
    assert up.sum() == pytest.approx(1.5) and down.sum() == pytest.approx(0)


def test_gibbs_and_rejection_draw_the_same_truncated_distribution():
    rng = np.random.default_rng(3)
    S = np.array([[1.0, 0.6, 0.0], [0.6, 1.0, 0.3], [0.0, 0.3, 1.0]])
    m = np.array([0.2, -0.1, 0.4])
    lo, hi = np.array([0.0, np.nan, -0.5]), np.array([np.nan, 0.5, np.nan])
    start = np.array([0.5, 0.0, 0.5])
    a, how_a = truncated(m, S, start, lo, hi, 20000, rng, method="rejection")
    g, how_g = truncated(m, S, start, lo, hi, 20000, np.random.default_rng(4), method="gibbs", thin=3)
    assert "rejection" in how_a and "Gibbs" in how_g
    for x in (a, g):
        assert np.all(x[:, 0] >= 0) and np.all(x[:, 1] <= 0.5) and np.all(x[:, 2] >= -0.5)
    assert np.allclose(a.mean(axis=0), g.mean(axis=0), atol=0.03)
    assert np.allclose(np.cov(a.T), np.cov(g.T), atol=0.04)


# -- reconcile -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["weighted", "least-squares", "relative"])
def test_reconcile_keeps_a_series_within_its_bounds(method):
    ds = _accounts()
    names = ["cons", "inv", "stocks", "negm"]
    w = {"weighted": None, "least-squares": {"negm": 100.0}, "relative": {"negm": 1e4}}[method]  # let the small series move
    free = reconcile(ds, names, "gdp", method=method, weights=w)
    assert free.series["negm"].max() > 0  # imports would turn negative without the bound
    rec = reconcile(ds, names, "gdp", method=method, weights=w, bounds={"negm": (None, 0)})
    assert rec.series["negm"].max() <= 1e-12
    assert rec.check < 1e-9
    assert np.allclose(rec.series.sum(axis=1), ds["gdp"].to_numpy(), atol=1e-9)
    at = rec.binding()
    assert set(at["series"]) == {"negm"} and set(at["bound"]) == {"upper"} and (at["multiplier"] >= 0).all()
    assert len(at) >= int((free.series["negm"] > 0).sum()) - 2
    assert rec.provenance.spec["bounds"] == {"negm": [None, 0.0]}
    assert any("held at a bound" in n for n in rec.summary().notes)


def test_bounded_reconciliation_is_the_quadratic_programmes_minimum():
    ds = _accounts(1, n=12)
    names = ["cons", "inv", "stocks", "negm"]
    rec = reconcile(ds, names, "gdp", method="least-squares", bounds={"negm": (None, 0), "stocks": (-0.5, None)})
    c = rec.constraints
    p = c.vector(rec.preliminary)
    Q = np.diag(1 / np.abs(p))
    lo, hi = np.nan_to_num(rec.lower, nan=-np.inf), np.nan_to_num(rec.upper, nan=np.inf)
    ref, obj = _slsqp(Q, p, c.A, c.b, lo, hi)
    y = c.vector(rec.series)
    assert obj(y) <= obj(ref) + 1e-8 * obj(ref)
    assert np.allclose(y, ref, atol=1e-4)


def test_bounds_that_hold_anyway_change_nothing():
    ds = _accounts()
    names = ["cons", "inv", "stocks", "negm"]
    one = reconcile(ds, names, "gdp", method="weighted")
    two = reconcile(ds, names, "gdp", method="weighted", bounds={"cons": (0, None), "inv": (-1e6, 1e6)})
    assert np.allclose(one.series.to_numpy(), two.series.to_numpy(), atol=1e-10)
    assert two.binding().empty
    assert any("none binds" in n for n in two.summary().notes)


def test_bounds_by_period_and_for_every_series():
    ds = _accounts()
    names = ["cons", "inv", "stocks", "negm"]
    cap = pd.Series(np.full(24, 25.0), index=ds.frame.index)
    cap.iloc[:4] = np.nan  # no bound in the first year
    rec = reconcile(ds, names, "gdp", method="weighted", bounds={"inv": (None, cap)})
    assert (rec.series["inv"].iloc[4:] <= 25 + 1e-12).all()
    allneg = reconcile(ds, ["inv", "cons"], "gdp", method="weighted", bounds=(0, None))
    assert (allneg.series.to_numpy() >= -1e-12).all()


def test_infeasible_bounds_are_reported_with_the_least_relaxation():
    ds = _accounts()
    names = ["cons", "inv", "stocks", "negm"]
    with pytest.raises(SpecificationError, match=r"least relaxation that lets them \(in total [0-9.]+\) moves .*upper bound"):
        reconcile(ds, names, "gdp", method="weighted", bounds={"cons": (None, 50), "inv": (None, 30), "stocks": (None, 5),
                                                               "negm": (None, 0)})
    c = Constraints.from_identities(ds, ["gdp = cons + inv + stocks + negm"])
    assert "values within them can meet" in c.report(bounds={"negm": (None, 0)}).notes[-1]
    note = c.report(bounds={"cons": (None, 50), "inv": (None, 30), "stocks": (None, 5), "negm": (None, 0), "gdp": (200, None)}).notes[-1]
    assert note.startswith("Bounds: the bounds cannot hold") and "cons's upper bound 50" in note


def test_bounds_refuse_bad_input():
    ds = _accounts()
    names = ["cons", "inv", "stocks", "negm"]
    with pytest.raises(NotFoundError, match="bounds names 'x'"):
        reconcile(ds, names, "gdp", bounds={"x": (0, None)})
    with pytest.raises(SpecificationError, match="lower bound is above"):
        reconcile(ds, names, "gdp", method="weighted", bounds={"inv": (5, 1)})
    with pytest.raises(SpecificationError, match="fixed series is outside its bounds"):
        reconcile(ds, names, "gdp", method="weighted", fixed=["cons"], bounds={"cons": (None, 50)})
    with pytest.raises(SpecificationError, match="pair"):
        reconcile(ds, names, "gdp", bounds={"inv": 0})


def test_bounded_covariance_reconciliation_is_the_truncated_mode_and_draws_respect_the_bounds():
    ds = _accounts(2, n=12)
    names = ["cons", "inv", "stocks", "negm"]
    cov = {"cons": 4.0, "inv": 9.0, "stocks": 2.0, "negm": 1.0}
    free = reconcile(ds, names, "gdp", covariance=cov)
    rec = reconcile(ds, names, "gdp", covariance=cov, bounds={"negm": (None, 0)})
    assert free.series["negm"].max() > 0 and rec.series["negm"].max() <= 1e-12 and rec.check < 1e-9
    # the mode: the closest point, in the conditional covariance's metric, within the bounds and its support
    c = rec.constraints
    m = c.vector(free.series)
    C = free.cov
    w, U = np.linalg.eigh(C)
    keep = w > 1e-10 * w[-1]
    Q = (U[:, keep] / w[keep]) @ U[:, keep].T
    U0 = U[:, ~keep].T
    lo, hi = np.nan_to_num(rec.lower, nan=-np.inf), np.nan_to_num(rec.upper, nan=np.inf)
    ref, obj = _slsqp(Q, m, U0, U0 @ m, lo, hi)
    assert obj(c.vector(rec.series)) <= obj(ref) + 1e-7
    paths = rec.draws(400, seed=1)
    v = paths.values
    assert paths.check() < 1e-8
    assert (v[:, c.positions("negm")] <= 1e-12).all()
    assert any("truncated" in n for n in paths.notes)


def test_reordering_series_and_identities_gives_the_same_bounded_result():
    ds = _accounts(3)
    one = reconcile(ds, ["cons", "inv", "stocks", "negm"], "gdp", method="least-squares", bounds={"negm": (None, 0)})
    two = reconcile(ds, ["negm", "stocks", "cons", "inv"], "gdp", method="least-squares", bounds={"negm": (None, 0)})
    assert np.allclose(one.series[two.series.columns].to_numpy(), two.series.to_numpy(), atol=1e-8)


# -- solve_balancing -------------------------------------------------------------------------------------------------


def test_balancing_with_non_negative_cells():
    table = np.array([[5.0, 3.0, 0.5], [2.0, 4.0, 1.0]])
    free = solve_balancing("weighted", {"rows": [3, 10], "columns": [6, 5, 2]}, table)
    assert free.min() < 0
    out = solve_balancing("weighted", {"rows": [3, 10], "columns": [6, 5, 2]}, table, bounds=(0, None))
    assert out.min() >= -1e-12
    assert np.allclose(out.sum(axis=1), [3, 10]) and np.allclose(out.sum(axis=0), [6, 5, 2])
    G = np.vstack([np.kron(np.eye(2), np.ones(3)), np.kron(np.ones(2), np.eye(3))])
    ref, obj = _slsqp(np.eye(6), table.ravel(), G, np.array([3, 10, 6, 5, 2.0]), np.zeros(6), np.full(6, np.inf))
    assert obj(out.ravel()) <= obj(ref) + 1e-9
    frame = pd.DataFrame(table, index=["a", "b"], columns=["x", "y", "z"])
    with pytest.raises(SpecificationError, match=r"cell \(b, x\)'s upper bound 1 up by 4"):
        solve_balancing("weighted", {"rows": [3, 10], "columns": [6, 5, 2]}, frame, bounds=(0, 1))


def test_balancing_bounds_with_a_covariance():
    table = np.array([[5.0, 3.0, 0.5], [2.0, 4.0, 1.0]])
    S = np.diag(table.ravel())
    out = solve_balancing(None, {"rows": [3, 10], "columns": [6, 5, 2]}, table, covariance=S, bounds=(0.2, None))
    assert out.min() >= 0.2 - 1e-12
    assert np.allclose(out.sum(axis=1), [3, 10]) and np.allclose(out.sum(axis=0), [6, 5, 2])


# -- smoothness (Ando, 2024) -----------------------------------------------------------------------------------------


def _hp(m: int) -> np.ndarray:
    D2 = (np.eye(m) - 2 * np.eye(m, k=1) + np.eye(m, k=2))[: m - 2]
    return D2.T @ D2


def _ando(yhat: np.ndarray, W: np.ndarray, C: np.ndarray, d: np.ndarray, lam: list[float], sizes: list[int]) -> np.ndarray:
    """Ando (2024, equation 8): y = (I - D C'(C D C')^-1 C) D W^-1 yhat + D C'(C D C')^-1 d, D = (W^-1 + Phi)^-1, Phi
    block diagonal, lambda_i / min diag(W_i) times the Hodrick-Prescott matrix."""
    from scipy import linalg

    blocks, at = [], 0
    for lm, m in zip(lam, sizes, strict=True):
        blocks.append(lm / np.diag(W)[at : at + m].min() * _hp(m))
        at += m
    Phi = linalg.block_diag(*blocks)
    Wi = np.linalg.inv(W)
    D = np.linalg.inv(Wi + Phi)
    K = D @ C.T @ np.linalg.inv(C @ D @ C.T)
    return (np.eye(len(yhat)) - K @ C) @ D @ Wi @ yhat + K @ d


@pytest.mark.parametrize("lam", [10.0, 1600.0])
def test_smoothness_with_a_covariance_is_andos_closed_form(lam):
    ds = _accounts(4, n=16)
    names = ["cons", "inv", "negm"]
    rng = np.random.default_rng(5)
    blocks = {}
    for nm, sd in zip(names, (2.0, 3.0, 1.0), strict=True):
        L = rng.normal(size=(16, 16)) * 0.1
        blocks[nm] = sd**2 * (np.eye(16) + L @ L.T)
    rec = reconcile(ds, names, "gdp", covariance=blocks, smoothness={"cons": lam, "inv": lam / 4, "negm": lam})
    from scipy import linalg

    W = linalg.block_diag(*[blocks[n] for n in names])
    c = rec.constraints
    want = _ando(c.vector(rec.preliminary), W, c.A, c.b, [lam, lam / 4, lam], [16, 16, 16])
    assert np.allclose(c.vector(rec.series), want, atol=1e-8 * np.abs(want).max())
    assert rec.smoothness == {"cons": lam, "inv": lam / 4, "negm": lam}
    assert rec.provenance.spec["smoothness"] == rec.smoothness


def test_smoothness_with_a_criterion_is_andos_form_with_its_inverse():
    ds = _accounts(5, n=12)
    names = ["cons", "inv", "negm"]
    rec = reconcile(ds, names, "gdp", method="weighted", weights={"inv": 4.0}, smoothness=100.0)
    W = np.diag(np.concatenate([np.ones(12), 4 * np.ones(12), np.ones(12)]))
    c = rec.constraints
    want = _ando(c.vector(rec.preliminary), W, c.A, c.b, [100.0] * 3, [12] * 3)
    assert np.allclose(c.vector(rec.series), want, atol=1e-9 * np.abs(want).max())


def test_more_smoothness_gives_smoother_series_and_zero_changes_nothing():
    ds = _accounts(6)
    names = ["cons", "inv", "stocks", "negm"]
    base = reconcile(ds, names, "gdp", method="weighted")
    zero = reconcile(ds, names, "gdp", method="weighted", smoothness=0)
    assert np.allclose(base.series.to_numpy(), zero.series.to_numpy()) and not zero.smoothness
    rough = [float(np.sum(np.diff(reconcile(ds, names, "gdp", method="weighted", smoothness=lm).series["inv"], 2) ** 2))
             for lm in (1.0, 100.0, 10000.0)]
    assert rough[0] > rough[1] > rough[2]
    assert np.allclose(reconcile(ds, names, "gdp", method="weighted", smoothness=1e4).series.sum(axis=1), ds["gdp"].to_numpy())


def test_smoothness_with_bounds_and_fixed_series():
    ds = _accounts(7)
    names = ["cons", "inv", "stocks", "negm"]
    rec = reconcile(ds, names, "gdp", method="weighted", fixed=["cons"], smoothness={"inv": 1600.0}, bounds={"negm": (None, 0)})
    assert rec.check < 1e-9 and rec.series["negm"].max() <= 1e-12
    assert np.allclose(rec.series["cons"], ds["cons"].to_numpy())
    with pytest.raises(SpecificationError, match="fixed, so it cannot be smoothed"):
        reconcile(ds, names, "gdp", method="weighted", fixed=["cons"], smoothness={"cons": 10.0})
    with pytest.raises(SpecificationError, match="zero or more"):
        reconcile(ds, names, "gdp", smoothness=-1)
