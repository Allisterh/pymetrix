"""Forecast reconciliation: MinT's shrinkage covariance, reconcile with covariances, fixed series and bounds checked
against R's FoReco (recorded output: tests/fixtures/reference/foreco_reconciliation.R), and reconcile_paths on
simulated draws (each draw reconciled the same way; with a covariance, Matheron's rule)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Constraints, Dataset, reconcile
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.paths import Paths
from pymetrix.reconciliation import reconcile_paths, shrinkage_covariance

REF = json.loads((Path(__file__).parent / "fixtures" / "reference" / "foreco_reconciliation.json").read_text())
NAMES = REF["names"]
BASE = np.array(REF["base"])  # horizons by series
RES = np.array(REF["res"])
H = BASE.shape[0]
IDX = pd.period_range("2026Q1", periods=H, freq="Q")
IDENTITIES = ["total = A + B", "A = AA + AB"]


def _data() -> Dataset:
    return Dataset.from_frame(pd.DataFrame(BASE, index=IDX, columns=NAMES))


def _stacked(W: np.ndarray, order: tuple[str, ...] | None = None) -> np.ndarray:
    """FoReco's n by n covariance for pymetrix's stacking: series after series (in ``order``), each over the horizons."""
    at = [NAMES.index(n) for n in (order or _order())]
    return np.kron(W[np.ix_(at, at)], np.eye(H))


def _in_c(values: np.ndarray) -> np.ndarray:
    """Paths' columns (series in NAMES order) in the constraints' stacking."""
    cols = np.concatenate([np.arange(NAMES.index(n) * H, (NAMES.index(n) + 1) * H) for n in _order()])
    return values[..., cols]


def _order() -> tuple[str, ...]:
    return Constraints.from_identities(_data(), IDENTITIES).names


def _frame(rec) -> np.ndarray:
    return rec.series[NAMES].to_numpy()


@pytest.mark.reference("shrinkage_covariance", ref="R FoReco 1.3.1 (shrink_estim)", what="lambda and the shrunk covariance",
                       tol="1e-12")
def test_shrinkage_covariance_matches_foreco():
    cov, lam = shrinkage_covariance(RES)
    assert lam == pytest.approx(REF["shrink"]["lambda"], rel=1e-12)
    assert np.allclose(cov, np.array(REF["shrink"]["cov"]), rtol=1e-12, atol=1e-14)
    frame, lam2 = shrinkage_covariance(pd.DataFrame(RES, columns=NAMES))
    assert lam2 == lam and list(frame.columns) == NAMES


def test_shrinkage_is_schafer_and_strimmer_and_bounded():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4)) @ np.array([[1, 0.8, 0, 0], [0, 0.6, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    cov, lam = shrinkage_covariance(X, centred=True)
    assert 0 <= lam < 0.2  # strong correlation, many observations: little shrinkage
    S = np.cov(X.T)
    assert np.allclose(np.diag(cov), np.diag(S)) and np.allclose(cov[0, 1], (1 - lam) * S[0, 1])
    wide = rng.normal(size=(8, 20))  # more series than observations: the sample covariance is singular, this is not
    shrunk, lam = shrinkage_covariance(wide)
    assert np.linalg.eigvalsh(shrunk).min() > 0 and 0 < lam <= 1
    _, one = shrinkage_covariance(wide[:3])
    assert one == 1.0  # too few observations to estimate it: the diagonal
    with pytest.raises(SpecificationError, match="observations by series"):
        shrinkage_covariance(np.ones(5))


@pytest.mark.reference("reconcile", ref="R FoReco 1.3.1 (csrec: ols, wls, sam, shr)",
                       what="minimum-trace reconciled forecasts of a two-level hierarchy, four horizons", tol="1e-10")
@pytest.mark.parametrize("comb", ["ols", "wls", "sam", "shr"])
def test_minimum_trace_reconciliation_matches_foreco(comb):
    ds = _data()
    c = Constraints.from_identities(ds, IDENTITIES)
    W = {"ols": np.eye(5), "wls": np.diag(np.mean(RES**2, axis=0)), "sam": RES.T @ RES / len(RES),
         "shr": shrinkage_covariance(RES)[0]}[comb]
    rec = reconcile(ds, constraints=c, covariance=_stacked(W))
    assert np.allclose(_frame(rec), np.array(REF[comb]), rtol=1e-10, atol=1e-10)
    if comb == "ols":  # the identity covariance is the weighted criterion with equal weights
        assert np.allclose(_frame(reconcile(ds, constraints=c, method="weighted")), np.array(REF["ols"]), atol=1e-10)


@pytest.mark.reference("reconcile", ref="R FoReco 1.3.1 (csrec, immutable)", what="MinT(Shrink) with the total held",
                       tol="1e-9")
def test_immutable_forecasts_match_foreco():
    ds = _data()
    c = Constraints.from_identities(ds, IDENTITIES)
    rec = reconcile(ds, constraints=c, covariance=_stacked(shrinkage_covariance(RES)[0]), fixed=["total"])
    assert np.allclose(_frame(rec), np.array(REF["shr_immutable_total"]), rtol=1e-9, atol=1e-9)


@pytest.mark.reference("reconcile", ref="R FoReco 1.3.1 (csrec, nn = \"bpv\": block principal pivoting)",
                       what="non-negative MinT with the sample covariance (bounds)", tol="1e-8")
def test_non_negative_reconciliation_matches_foreco_block_pivoting():
    ds = _data()
    c = Constraints.from_identities(ds, IDENTITIES)
    S = RES.T @ RES / len(RES)
    free = reconcile(ds, constraints=c, covariance=_stacked(S))
    assert free.series["AB"].min() < 0
    rec = reconcile(ds, constraints=c, covariance=_stacked(S), bounds=(0, None))
    assert np.allclose(_frame(rec), np.array(REF["sam_nonnegative"]), atol=1e-8)
    assert set(rec.binding()["series"]) == {"AB"}


@pytest.mark.reference("reconcile", ref="R FoReco 1.3.1 (csrec with bounds, OSQP at 1e-10)",
                       what="MinT(Shrink) with lower bounds on two series", tol="1e-7")
def test_bounded_reconciliation_matches_foreco_osqp():
    ds = _data()
    c = Constraints.from_identities(ds, IDENTITIES)
    rec = reconcile(ds, constraints=c, covariance=_stacked(shrinkage_covariance(RES)[0]), bounds={"B": (7.6, None), "AB": (0.1, None)})
    assert np.allclose(_frame(rec), np.array(REF["shr_bounds"]), atol=1e-7)  # OSQP's tolerance, set at 1e-10
    assert rec.series["B"].min() >= 7.6 - 1e-12 and rec.series["AB"].min() >= 0.1 - 1e-12


# -- reconcile_paths -------------------------------------------------------------------------------------------------


def _paths(draws: int = 400, seed: int = 0, scale: float = 1.0) -> tuple[Paths, np.ndarray]:
    rng = np.random.default_rng(seed)
    W = shrinkage_covariance(RES)[0] * scale
    S = _stacked(W, tuple(NAMES))
    point = BASE.T.ravel()
    values = point + rng.multivariate_normal(np.zeros(len(point)), S, size=draws)
    blocks = {n: values[:, i * H : (i + 1) * H] for i, n in enumerate(NAMES)}
    paths = Paths.from_draws(blocks, IDX, point={n: BASE[:, i] for i, n in enumerate(NAMES)}, seed=seed)
    return paths, _stacked(W)  # the covariance in the constraints' order, as reconcile_paths takes it


@pytest.mark.reference("reconcile_paths", ref="R FoReco 1.3.1 (csrec, shr)", what="the reconciled point of simulated paths",
                       tol="1e-9")
def test_reconciled_paths_meet_the_constraints_and_the_point_is_reconciled():
    paths, S = _paths()
    c = Constraints.from_identities(_data(), IDENTITIES)
    rec = reconcile_paths(paths, c, covariance=S)
    assert rec.check() < 1e-9
    assert np.allclose(rec.point.reshape(5, H).T, np.array(REF["shr"]), atol=1e-9)  # the point is FoReco's MinT(Shrink)
    assert any("Reconciled" in n for n in rec.notes)


def test_each_reconciled_draw_is_the_draw_reconciled_on_its_own():
    paths, S = _paths(draws=5)
    ds = _data()
    c = Constraints.from_identities(ds, IDENTITIES)
    for method, cov in (("weighted", None), ("least-squares", None), (None, S)):
        kw = {"covariance": cov} if cov is not None else {"method": method}
        rec = reconcile_paths(paths, c, **kw)
        for i in (0, 3):
            one = ds.with_series(**{n: pd.Series(paths.values[i, j * H : (j + 1) * H], index=IDX) for j, n in enumerate(NAMES)})
            if method == "least-squares":  # the paths' criterion is built from their point, the same for every draw
                continue
            alone = reconcile(one, constraints=c, **kw)
            assert np.allclose(_in_c(rec.values[i]), c.vector(alone.series), atol=1e-9)


def test_reconciled_draws_follow_the_conditional_distribution():
    """With draws from N(point, S) and the covariance S, each reconciled draw is a conditional draw (Matheron)."""
    paths, S = _paths(draws=6000, seed=2)
    c = Constraints.from_identities(_data(), IDENTITIES)
    rec = reconcile_paths(paths, c, covariance=S)
    want = reconcile(_data(), constraints=c, covariance=S).cov
    got = np.cov(_in_c(rec.values).T)
    assert np.allclose(got, want, atol=0.08 * np.abs(want).max())
    assert np.trace(got) < np.trace(np.cov(paths.values.T))  # reconciliation reduces the total variance (MinT)


def test_soft_rows_draw_their_noise():
    """A soft row is an observation with noise: each draw is conditioned on its own noisy target (Matheron), so the
    reconciled draws' covariance is still the conditional one; with the target held, the draws were too narrow."""
    paths, S = _paths(draws=6000, seed=2)
    c = Constraints.from_identities(_data(), IDENTITIES).soft({"A = AA + AB": 2.0})
    rec = reconcile_paths(paths, c, covariance=S)
    want = reconcile(_data(), constraints=c, covariance=S).cov
    got = np.cov(_in_c(rec.values).T)
    assert np.allclose(got, want, atol=0.08 * np.abs(want).max())
    G = c.G[~c.hard]  # along the soft rows: 0.71 wanted; with the target held, 0.58
    assert np.allclose(np.var(_in_c(rec.values) @ G.T, axis=0), np.diag(G @ want @ G.T), rtol=0.05)
    again = reconcile_paths(paths, c, covariance=S)
    assert np.array_equal(again.values, rec.values)  # the noise follows the paths' seed


def test_sample_and_shrunk_covariances_from_the_draws():
    paths, _ = _paths(draws=300, seed=4)
    c = Constraints.from_identities(_data(), IDENTITIES)
    E = _in_c(paths.values - paths.point)
    for name, cov in (("sample", E.T @ E / len(E)), ("shrink", shrinkage_covariance(E)[0])):
        rec = reconcile_paths(paths, c, covariance=name)
        direct = reconcile_paths(paths, c, covariance=cov)
        assert np.allclose(rec.values, direct.values, atol=1e-9)
        assert any(f"covariance ({name})" in n for n in rec.notes)


def test_weighted_draws_give_weighted_sample_and_shrunk_covariances():
    from dataclasses import replace

    paths, _ = _paths(draws=300, seed=4)
    c = Constraints.from_identities(_data(), IDENTITIES)
    E = _in_c(paths.values - paths.point)
    w = np.random.default_rng(8).uniform(0.1, 1.0, paths.draws)
    w /= w.sum()
    weighted = replace(paths, weights=w)
    sample = E.T @ (w[:, None] * E)  # the weighted second moment about the point
    shrunk, lam = shrinkage_covariance(E, weights=w)
    np.testing.assert_allclose(np.diag(shrunk), np.diag(sample), rtol=1e-12)
    off = ~np.eye(len(sample), dtype=bool)
    np.testing.assert_allclose(shrunk[off], (1 - lam) * sample[off], rtol=1e-12)
    assert 0 <= lam <= 1
    for name, cov in (("sample", sample), ("shrink", shrunk)):
        rec = reconcile_paths(weighted, c, covariance=name)
        direct = reconcile_paths(weighted, c, covariance=cov)
        assert np.allclose(rec.values, direct.values, atol=1e-9)
        assert any(f"covariance ({name}, weighted by the draws' weights)" in n for n in rec.notes)
        np.testing.assert_array_equal(rec.weights, w)
    # equal weights give the unweighted covariances exactly
    equal = replace(paths, weights=np.full(paths.draws, 1 / paths.draws))
    for name in ("sample", "shrink"):
        np.testing.assert_allclose(reconcile_paths(equal, c, covariance=name).values,
                                   reconcile_paths(paths, c, covariance=name).values, atol=1e-10)
    cov_eq, lam_eq = shrinkage_covariance(E, weights=np.ones(len(E)))
    cov_un, lam_un = shrinkage_covariance(E)
    assert lam_eq == pytest.approx(lam_un, rel=1e-10) and np.allclose(cov_eq, cov_un, rtol=1e-10, atol=1e-14)
    # a failed draw is left out, the rest's weights scaled to one
    values = paths.values.copy()
    values[5] = np.nan
    failed = replace(paths, values=values, status=tuple("failed" if k == 5 else "ok" for k in range(paths.draws)), weights=w)
    keep = np.arange(paths.draws) != 5
    wk = w[keep] / w[keep].sum()
    direct = reconcile_paths(failed, c, covariance=E[keep].T @ (wk[:, None] * E[keep]))
    assert np.allclose(reconcile_paths(failed, c, covariance="sample").values[keep], direct.values[keep], atol=1e-9)
    with pytest.raises(SpecificationError, match="non-negative"):
        shrinkage_covariance(E, weights=-w)


def test_weighted_shrinkage_about_the_mean():
    rng = np.random.default_rng(12)
    X = rng.multivariate_normal([1.0, -2.0, 0.5], [[1, 0.6, 0.2], [0.6, 2, 0.3], [0.2, 0.3, 0.5]], size=60)
    # equal weights: the unweighted centred estimate, lambda and all
    cov_eq, lam_eq = shrinkage_covariance(X, centred=True, weights=np.ones(len(X)))
    cov_un, lam_un = shrinkage_covariance(X, centred=True)
    assert lam_eq == pytest.approx(lam_un, rel=1e-10) and np.allclose(cov_eq, cov_un, rtol=1e-10, atol=1e-14)
    # unequal weights: the reliability-weighted covariance (np.cov with aweights) on the diagonal, its off-diagonal
    # entries times 1 - lambda, lambda from the formula written out
    w = rng.uniform(0.2, 1.0, len(X))
    cov, lam = shrinkage_covariance(X, centred=True, weights=w)
    S = np.cov(X, rowvar=False, aweights=w)
    np.testing.assert_allclose(np.diag(cov), np.diag(S), rtol=1e-12)
    off = ~np.eye(3, dtype=bool)
    np.testing.assert_allclose(cov[off], (1 - lam) * S[off], rtol=1e-12)
    wn = w / w.sum()
    sw2 = np.sum(wn**2)
    Z = (X - wn @ X) / np.sqrt(np.diag(S))
    num, den = 0.0, 0.0
    for i in range(3):
        for j in range(3):
            if i != j:
                u = Z[:, i] * Z[:, j]
                num += sw2 * (wn @ u**2 - (wn @ u) ** 2) / (1 - sw2) ** 3
                den += ((wn @ u) / (1 - sw2)) ** 2
    assert lam == pytest.approx(min(max(num / den, 0.0), 1.0), rel=1e-12)
    # a shift of every observation changes nothing about the mean
    shifted, lam_shift = shrinkage_covariance(X + 10.0, centred=True, weights=w)
    assert lam_shift == pytest.approx(lam, rel=1e-9) and np.allclose(shifted, cov, rtol=1e-9)


def test_fixed_series_keep_each_draws_values_and_bounds_hold_in_every_draw():
    paths, S = _paths(draws=50, seed=5, scale=4.0)
    c = Constraints.from_identities(_data(), IDENTITIES)
    rec = reconcile_paths(paths, c, covariance=S, fixed=["total"], bounds={"AB": (0, None)})
    at = slice(0, H)
    assert np.allclose(rec.values[:, at], paths.values[:, at])
    ab = slice(3 * H, 4 * H)
    assert (rec.values[:, ab] >= -1e-12).all() and (paths.values[:, ab] < 0).any()
    assert rec.check() < 1e-8


def test_reconcile_paths_with_series_outside_the_constraints_and_smoothness():
    paths, _ = _paths(draws=20)
    c = Constraints.from_identities(_data(), ["A = AA + AB"])  # total and B not constrained: left as drawn
    rec = reconcile_paths(paths, c, method="weighted", smoothness={"AA": 100.0})
    assert np.allclose(rec.values[:, :H], paths.values[:, :H])
    assert rec.check() < 1e-9


def test_reconcile_paths_refuses_bad_input():
    paths, _ = _paths(draws=3)
    c = Constraints.from_identities(_data(), IDENTITIES)
    with pytest.raises(SpecificationError, match="paths is a Paths"):
        reconcile_paths(np.zeros((3, 20)), c)
    with pytest.raises(SpecificationError, match="'sample' or 'shrink'"):
        reconcile_paths(paths, c, covariance="mint")
    other = Constraints.from_identities(_data().select(span=(IDX[0], IDX[2])), IDENTITIES)
    with pytest.raises(SpecificationError, match="same periods"):
        reconcile_paths(paths, other)
    extra = _data().with_series(C=pd.Series(np.ones(H), index=IDX))
    with pytest.raises(NotFoundError, match="no series 'C'"):
        reconcile_paths(paths, Constraints.from_identities(extra, ["total = A + B + C"]))
    with pytest.raises(SpecificationError, match="index"):
        Paths.from_draws({"a": np.zeros((3, 4))})
    with pytest.raises(SpecificationError, match="same number of draws"):
        Paths.from_draws({"a": np.zeros((3, 4)), "b": np.zeros((2, 4))}, IDX)


def test_reconcile_paths_keeps_the_draw_labels_and_each_draws_pairing():
    """Labelled draws given in another order are reconciled draw by draw: the labels stay, and each label's
    reconciled total is its own a plus its own b."""
    rng = np.random.default_rng(5)
    q = pd.period_range("2026Q1", periods=3, freq="Q")
    labels = ["s3", "s1", "s2", "s0"]
    a = pd.DataFrame(rng.normal(10, 1, (4, 3)), index=labels, columns=q)
    b = pd.DataFrame(rng.normal(5, 1, (4, 3)), index=labels, columns=q)
    total = a + b + rng.normal(0, 0.5, (4, 3))
    paths = Paths.from_draws({"a": a, "b": b.iloc[::-1, ::-1], "total": total})
    c = Constraints.from_identities(Dataset.from_frame(paths.mean()), ["total = a + b"])
    rec = reconcile_paths(paths, c)
    assert rec.draw_labels == tuple(labels)
    gap = rec.frame("total") - rec.frame("a") - rec.frame("b")
    assert float(gap.abs().to_numpy().max()) < 1e-12
    for label in labels:  # each labelled draw, reconciled alone, is that label's reconciled draw
        one = Dataset.from_frame(pd.DataFrame({"a": a.loc[label], "b": b.loc[label], "total": total.loc[label]}, index=q))
        alone = reconcile(one, constraints=c, method="weighted")
        for name in ("a", "b", "total"):
            np.testing.assert_allclose(rec.frame(name)[label].to_numpy(), alone.series[name].to_numpy(), atol=1e-9)
