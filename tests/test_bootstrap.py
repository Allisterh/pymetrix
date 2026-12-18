"""One bootstrap interface for VAR and VECM bands (pymetrix.bootstrap; docs/design/bootstrap.md).

- The residual bootstrap's draws equal a hand-written recursive-design loop; the defaults give the bands they gave
  before, bit for bit (the parametric VAR bootstrap, the VECM's residual one).
- Monte Carlo coverage of 90% intervals near nominal for residual and wild on a small stable VAR, and for a VECM on a
  simulated cointegrated system, every draw keeping the rank; Kilian's correction moves a near-unit-root estimate up.
- Failures are counted and redrawn; workers give the same draws; the report is on the result, in its provenance,
  its table's notes and a view; the dialogs record Bootstrap(...) and replay."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pymetrix import VAR, Bootstrap, Cholesky, Dataset
from pymetrix.bootstrap import (BootstrapError, block_indices, default_block_length, interval, kilian_bias, resolve, run_draws,
                                var_draws, wild_multipliers)
from pymetrix.errors import PyMetrixError, SpecificationError


def _frame(Y, names):
    return Dataset.from_frame(pd.DataFrame(Y, columns=names, index=pd.period_range("1980Q1", periods=len(Y), freq="Q")))


A1 = np.array([[0.5, 0.1], [0.2, 0.4]])
CHOL = np.array([[1.0, 0.0], [0.3, 0.8]])


def _var_data(rng, T=100, garch=False):
    Y = np.zeros((T + 50, 2))
    h = np.ones(T + 50)
    e = rng.standard_normal((T + 50, 2))
    for t in range(1, T + 50):
        if garch:  # a common GARCH(1, 1) scale: conditional heteroskedasticity the residual bootstrap ignores
            h[t] = 0.05 + 0.25 * (e[t - 1] @ e[t - 1] / 2) * h[t - 1] + 0.7 * h[t - 1]
        Y[t] = A1 @ Y[t - 1] + np.sqrt(h[t]) * (CHOL @ e[t])
    return _frame(Y[50:], ["a", "b"])


def _true_irf(h=4):
    phi = [np.eye(2)]
    for _ in range(h):
        phi.append(A1 @ phi[-1])
    return np.stack(phi) @ CHOL


@pytest.fixture(scope="module")
def macro():
    return Dataset.example("sample_macro").derive(dy="400*dlog(y)", dc="400*dlog(c)", di="400*dlog(i)")


@pytest.fixture(scope="module")
def var(macro):
    return VAR(["dy", "dc", "di"], lags=2).fit(macro)


# the engine against hand-written loops, and the defaults


def test_residual_draws_equal_a_hand_written_recursive_loop(var):
    got, report = var_draws(var, Bootstrap("residual", draws=15, seed=11))
    a, e = var.arrays, var.estimate
    T, K = a.Y.shape
    p, d = var.lags, a.D.shape[1]
    rng = np.random.default_rng(11)
    U = e.U - e.U.mean(axis=0)
    for A_got, S_got, Bd_got in got:
        E = U[rng.integers(0, T, T)]
        hist = [a.L[0, K * (l - 1) : K * l] for l in range(p, 0, -1)]  # y[t0-p], ..., y[t0-1]
        Y = np.zeros((T, K))
        for t in range(T):
            Y[t] = e.B[:d].T @ a.D[t] + sum(e.B[d + (l - 1) * K : d + l * K].T @ hist[-l] for l in range(1, p + 1)) + E[t]
            hist.append(Y[t])
        H = np.vstack([a.L[0, : K * p].reshape(p, K)[::-1], Y])
        Z = np.column_stack([a.D, *[H[p - l : p - l + T] for l in range(1, p + 1)]])
        B = np.linalg.lstsq(Z, Y, rcond=None)[0]
        resid = Y - Z @ B
        np.testing.assert_allclose(A_got, np.stack([B[d + l * K : d + (l + 1) * K].T for l in range(p)]), atol=1e-12, rtol=0)
        np.testing.assert_allclose(Bd_got, B[:d], atol=1e-12, rtol=0)
        np.testing.assert_allclose(S_got, resid.T @ resid / (T - Z.shape[1]), atol=1e-12, rtol=0)
    assert report.succeeded == report.requested == 15 and report.failed == 0


def test_default_bands_are_unchanged_bit_for_bit(var):
    irf = var.irf(8, draws=40, seed=5)
    old = np.stack([var._responses(A, S, 8, True, False) for A, S in var._bootstrap(40, 5)])  # the bootstrap as it was
    lo, hi = np.quantile(old, [0.025, 0.975], axis=0)
    assert np.array_equal(irf.lower, lo) and np.array_equal(irf.upper, hi)
    g = var.girf(6, draws=30, seed=2)
    old = np.stack([var._generalised(A, S, 6, False) for A, S in var._bootstrap(30, 2)])
    assert np.array_equal(g.lower, np.quantile(old, 0.025, axis=0))
    assert var.fevd(8).lower is None and var.fevd(8).bootstrap is None  # no bands unless asked, as before
    explicit = var.irf(8, draws=40, seed=5, bootstrap=Bootstrap("parametric"))
    assert np.array_equal(explicit.lower, irf.lower)  # draws and seed fill a Bootstrap that leaves them out
    assert irf.bootstrap.kind == "parametric" and irf.table().notes[1].endswith("(parametric bootstrap)")


def test_a_vecm_default_is_unchanged_and_every_draw_keeps_the_rank(macro):
    pytest.importorskip("statsmodels")
    from pymetrix import VECM
    from pymetrix.vecm import _unit_roots

    data = macro.derive(ly="log(y)", lc="log(c)", li="log(i)")
    v = VECM(["ly", "lc", "li"], lags=1, rank=1).fit(data)
    irf = v.irf(8, draws=30, seed=3)
    old = np.stack([v._responses(A, S, 8, True, False) for A, S in v._bootstrap(30, 3)])
    assert np.array_equal(irf.lower, np.quantile(old, 0.025, axis=0)) and irf.identification.endswith("residual bootstrap, 30 draws")
    for kind in ("wild", "block", "parametric"):
        got, report = v._boot_draws(resolve(Bootstrap(kind, draws=20, seed=1), 0, 0, "residual"))
        assert report.rank == 1 and report.rank_kept == report.succeeded == 20
        assert all(_unit_roots(A) == 2 for A, _ in got)
    with pytest.raises(SpecificationError, match="cointegrated"):
        v.irf(4, bootstrap="pairs")
    with pytest.raises(SpecificationError, match="VARs"):
        v.irf(4, bootstrap=Bootstrap("residual", bias_correct=True))


# coverage by Monte Carlo


def _coverage(kind, reps, garch=False, seed=0):
    rng = np.random.default_rng(seed)
    truth = _true_irf(4)[1:]
    hits = []
    for r in range(reps):
        fit = VAR(["a", "b"], lags=1).fit(_var_data(rng, garch=garch))
        irf = fit.irf(4, draws=99, coverage=0.9, seed=r, bootstrap=kind)
        hits.append(((irf.lower[1:] <= truth) & (truth <= irf.upper[1:])).mean())
    return float(np.mean(hits))


def test_residual_and_wild_intervals_cover_near_nominal():
    for kind in ("residual", "wild"):
        assert 0.78 < _coverage(kind, 40) < 0.98, kind


def test_vecm_bands_cover_on_a_simulated_cointegrated_system():
    pytest.importorskip("statsmodels")
    from pymetrix import VECM

    alpha, beta = np.array([[-0.2], [0.1]]), np.array([[1.0], [-1.0]])
    Pi = alpha @ beta.T
    A = np.stack([np.eye(2) + Pi])  # levels VAR(1)
    chol = np.array([[1.0, 0.0], [0.4, 0.9]])
    phi = [np.eye(2)]
    for _ in range(4):
        phi.append(A[0] @ phi[-1])
    truth = (np.stack(phi) @ chol)[1:]
    rng = np.random.default_rng(4)
    hits = []
    for r in range(30):
        Y = np.zeros((150, 2))
        for t in range(1, 150):
            Y[t] = A[0] @ Y[t - 1] + chol @ rng.standard_normal(2)
        fit = VECM(["a", "b"], lags=0, rank=1, deterministic="n").fit(_frame(Y, ["a", "b"]))
        irf = fit.irf(4, coverage=0.9, bootstrap=Bootstrap("residual", draws=99, seed=r))
        assert irf.bootstrap.rank_kept == irf.bootstrap.succeeded
        hits.append(((irf.lower[1:] <= truth) & (truth <= irf.upper[1:])).mean())
    assert 0.75 < np.mean(hits) < 0.99


def test_kilian_correction_moves_a_near_unit_root_estimate_up():
    rng = np.random.default_rng(2)
    ols, corrected = [], []
    for r in range(12):
        y = np.zeros(110)
        for t in range(1, 110):
            y[t] = 0.95 * y[t - 1] + rng.standard_normal()
        fit = VAR(["y"], lags=1).fit(_frame(y[30:, None], ["y"]))
        A, bias, delta = kilian_bias(fit, Bootstrap("residual", draws=200, seed=r))
        assert bias[0, 0, 0] < 0 and 0 <= delta <= 1 and abs(A[0, 0, 0]) < 1
        ols.append(fit.coefs[0, 0, 0])
        corrected.append(A[0, 0, 0])
    assert np.mean(corrected) > np.mean(ols)  # least squares is biased down near a unit root
    assert abs(np.mean(corrected) - 0.95) < abs(np.mean(ols) - 0.95)
    fit = VAR(["y"], lags=1).fit(_frame(y[30:, None], ["y"]))
    irf = fit.irf(4, bootstrap=Bootstrap("residual", draws=50, bias_correct=True))
    assert irf.bootstrap.bias_correct and irf.bootstrap.bias_shrink is not None
    with pytest.raises(SpecificationError, match="recursive"):
        fit.irf(4, bootstrap=Bootstrap("wild", design="fixed", bias_correct=True))


# kinds, intervals, failures, workers


def test_every_kind_gives_bands_and_says_what_it_did(var):
    for setting in (Bootstrap("wild", wild_dist="mammen"), Bootstrap("block"), Bootstrap("block", block_type="stationary", block_length=6),
                    Bootstrap("pairs"), Bootstrap("wild", design="fixed"), Bootstrap("residual", interval="hall")):
        irf = var.irf(6, draws=30, bootstrap=setting)
        assert np.all(irf.lower <= irf.upper + 1e-12)
        assert irf.bootstrap.succeeded == 30 and irf.bootstrap.kind == setting.kind
        assert irf.bootstrap.procedure.split()[0] in irf.table().notes[-1]
    assert var.irf(6, draws=30, bootstrap="block").bootstrap.block_length == default_block_length(len(var.arrays.Y))
    fevd = var.fevd(6, bootstrap=Bootstrap("wild", draws=30), coverage=0.68)
    assert fevd.has_bands and fevd.coverage == pytest.approx(0.68) and np.all((fevd.lower >= 0) & (fevd.upper <= 1))
    hd = var.historical_decomposition(bootstrap=Bootstrap("residual", draws=20))
    assert hd.has_bands and hd.bootstrap.succeeded == 20 and "residual bootstrap" in hd.band_source


def test_hall_intervals_reflect_the_percentiles():
    point, sims = np.array([1.0]), np.arange(101.0)[:, None] / 100 + 0.5
    lo, hi = interval(point, sims, 0.1, "percentile")
    hlo, hhi = interval(point, sims, 0.1, "hall")
    assert hlo == pytest.approx(2 - hi) and hhi == pytest.approx(2 - lo)


def test_resampling_schemes():
    rng = np.random.default_rng(0)
    for dist in ("rademacher", "mammen", "normal"):
        w = wild_multipliers(rng, 200_000, dist)
        assert abs(w.mean()) < 0.01 and abs(w.var() - 1) < 0.02
    idx = block_indices(100, 10, rng)
    assert len(idx) == 100 and np.all(np.diff(idx)[np.arange(99) % 10 != 9] == 1)
    idx = block_indices(100, 10, rng, stationary=True)
    assert len(idx) == 100 and idx.min() >= 0 and idx.max() < 100


def test_failed_fits_are_counted_and_redrawn():
    counter = iter(range(1000))

    def job(inputs):
        return [f"LinAlgError: singular {i}" if next(counter) % 3 == 0 else (i,) for i in inputs]

    kept, report = run_draws(Bootstrap(draws=9), job, (), lambda n: list(range(n)))
    assert report.requested == 9 and report.failed >= 3 and report.succeeded == len(kept) and report.redrawn == report.failed
    assert "redrawn" in report.handling and report.messages[0].startswith("LinAlgError")
    with pytest.raises(BootstrapError) as err:
        run_draws(Bootstrap(draws=3), lambda inputs: ["fails"] * len(inputs), (), lambda n: [0] * n)
    assert isinstance(err.value, PyMetrixError)
    numbers = iter(range(1000))
    kept, report = run_draws(Bootstrap(draws=4, explosive="redraw"), lambda xs: [(x,) for x in xs], (),
                             lambda n: [next(numbers) for _ in range(n)], explosive=lambda out: out[0] == 0)
    assert report.explosive >= 1 and len(kept) == 4 and all(k[0] != 0 for k in kept)


def test_workers_give_the_same_draws(var):
    from _helpers import assert_close_to_rounding
    one = var.irf(4, draws=12, bootstrap=Bootstrap("wild", seed=3))
    two = var.irf(4, draws=12, bootstrap=Bootstrap("wild", seed=3, workers=2))
    # the same draws in every process; each process's own BLAS may round the refits differently in the last bits (macOS)
    assert_close_to_rounding(two.lower, one.lower)
    assert two.bootstrap.workers == 2


def test_settings_are_checked(var):
    with pytest.raises(SpecificationError):
        Bootstrap("jackknife")
    with pytest.raises(SpecificationError):
        Bootstrap("wild", wild_dist="uniform")
    with pytest.raises(SpecificationError):
        Bootstrap(block_length=0)
    assert resolve(None, 0, 0, "parametric") is None and resolve(Bootstrap(draws=0), 100, 0, "residual") is None
    assert resolve("wild", 0, 4, "parametric") == Bootstrap("wild", draws=500, seed=4)
    with pytest.warns(DeprecationWarning, match="pymetrix.Bootstrap"):
        from pymetrix.simulation import Bootstrap as Old  # deprecated: the new settings, reps as draws

    assert resolve(Old("block", reps=99, block_length=5), 0, 0, "residual") == Bootstrap("block", draws=99, block_length=5, seed=0)
    signs = var.identify(__import__("pymetrix").SignRestrictions({"s": {"dy": "+", "dc": "+"}}, rotations=20))
    with pytest.raises(SpecificationError, match="percentile"):
        signs.irf(4, draws=10, bootstrap=Bootstrap(interval="hall"))
    assert signs.irf(4, draws=10, bootstrap="wild").bootstrap.kind == "wild"


# reporting


def test_the_report_is_in_provenance_the_notes_and_a_view(var):
    from pymetrix.codec import decode, encode
    from pymetrix.views import view_sections

    irf = var.irf(6, draws=25, bootstrap=Bootstrap("wild", seed=9))
    record = irf.provenance.method["bootstrap"]
    assert record["kind"] == "wild" and record["succeeded"] == 25 and record["coverage"] == pytest.approx(0.95)
    assert irf.provenance.seed == 9 and irf.provenance.sample == var.provenance.sample
    assert "25 of 25 draws used" in irf.table().notes[-1]
    names = [name for name, _ in view_sections(irf)]
    assert "Bootstrap" in names
    assert decode(encode(Bootstrap("block", block_length=4))) == Bootstrap("block", block_length=4)


def test_the_dialogs_record_the_bootstrap_and_replay(macro):
    from pymetrix.commands import HistoricalDecomposition, ImpulseResponse, Session, VarianceDecomposition
    from pymetrix.commands.builtin import FitVAR

    s = Session()
    s.objects["data"] = macro
    s.run(FitVAR("dy, dc, di", lags="2", name="var"))
    s.run(ImpulseResponse("var", periods=6, draws=30, bootstrap_kind="wild", wild_dist="mammen", name="irf"))
    s.run(VarianceDecomposition("var", periods=6, draws=30, bootstrap_kind="residual", name="fevd"))
    s.run(HistoricalDecomposition("var", draws=20, bootstrap_kind="block", block_length=5, name="hd"))
    s.run(ImpulseResponse("var", periods=6, draws=30, name="plain"))
    script = s.script()
    assert "bootstrap=Bootstrap('wild', wild_dist='mammen')" in script
    assert "fevd(periods=6, bootstrap=Bootstrap(draws=30))" in script  # Coverage empty: the VAR's own 0.95
    assert "plain = var.irf(periods=6, draws=30)\n" in script  # the defaults record nothing new
    ref = s["var"].irf(6, draws=30, bootstrap=Bootstrap("wild", wild_dist="mammen"))
    assert np.array_equal(s["irf"].lower, ref.lower) and s["irf"].bootstrap.wild_dist == "mammen"
    assert s["fevd"].has_bands and s["hd"].bootstrap.block_length == 5
    ns = {"data": macro}
    exec(script, ns)  # noqa: S102
    assert np.array_equal(ns["irf"].lower, s["irf"].lower) and np.array_equal(ns["fevd"].upper, s["fevd"].upper)
    problems = HistoricalDecomposition("var", draws=20, bias_correct=True, bootstrap_design="fixed").validate(s)
    assert any("recursive" in p for p in problems)
