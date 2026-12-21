"""Constraints, the conditioning kernel, and reconcile / solve_balancing with constraints= and covariance=.

Property checks use seeded random problems (several seeds each) rather than a property-testing library."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Constraints, Dataset, reconcile
from pymetrix._conditional import condition, draw, independent_rows, minimum
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.extension import solve_balancing

SEEDS = (1, 2, 3, 4, 5)


def _problem(seed: int, n: int = 7, m: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    L = rng.standard_normal((n, n))
    S = L @ L.T + 0.5 * np.eye(n)
    mean = rng.standard_normal(n)
    A = rng.standard_normal((m, n))
    b = rng.standard_normal(m)
    return mean, S, A, b


# -- the kernel ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_conditioning_is_the_criterion_form_with_the_inverse_covariance(seed):
    mean, S, A, b = _problem(seed)
    out = condition(mean, S, A, b)
    y, miss = minimum(np.linalg.inv(S), mean, A, b)
    assert miss < 1e-10 and out.miss < 1e-10
    assert np.allclose(out.mean, y, atol=1e-9)
    assert np.allclose(A @ out.mean, b, atol=1e-10)
    # the conditional covariance is the inverse criterion restricted to the constraints' null space
    from scipy import linalg

    N = linalg.null_space(A)
    assert np.allclose(out.cov, N @ np.linalg.inv(N.T @ np.linalg.inv(S) @ N) @ N.T, atol=1e-9)
    assert np.allclose(A @ out.cov, 0, atol=1e-9)
    assert np.linalg.eigvalsh(out.cov).min() > -1e-9


@pytest.mark.parametrize("seed", SEEDS)
def test_redundant_rows_change_nothing(seed):
    mean, S, A, b = _problem(seed)
    rng = np.random.default_rng(seed + 100)
    w = rng.standard_normal(A.shape[0])
    A2, b2 = np.vstack([A, A[:1], w @ A]), np.concatenate([b, b[:1], [w @ b]])
    one, two = condition(mean, S, A, b), condition(mean, S, A2, b2)
    assert np.allclose(one.mean, two.mean, atol=1e-9) and np.allclose(one.cov, two.cov, atol=1e-9)
    assert one.rank == two.rank == A.shape[0]
    assert np.allclose(minimum(np.linalg.inv(S), mean, A2, b2)[0], one.mean, atol=1e-9)
    keep, rest = independent_rows(A2)
    assert keep == [0, 1, 2] and rest == [3, 4]


@pytest.mark.parametrize("seed", SEEDS)
def test_a_singular_covariance_moves_only_where_it_has_variance(seed):
    rng = np.random.default_rng(seed)
    n, r = 6, 4
    L = rng.standard_normal((n, r))
    S = L @ L.T  # rank 4
    mean = rng.standard_normal(n)
    A = rng.standard_normal((2, n))
    b = A @ (mean + L @ rng.standard_normal(r))  # reachable through S's range
    out = condition(mean, S, A, b)
    assert out.miss < 1e-9
    move = out.mean - mean
    assert np.allclose(L @ np.linalg.lstsq(L, move, rcond=None)[0], move, atol=1e-9)  # within S's range
    # a value with no variance does not move, even when the constraint touches it
    S0 = np.diag([1.0, 1.0, 0.0])
    held = condition(np.array([1.0, 2.0, 3.0]), S0, np.array([[1.0, 1.0, 1.0]]), np.array([9.0]))
    assert held.mean[2] == pytest.approx(3.0) and held.mean[:2].sum() == pytest.approx(6.0)
    # and constraints only it could meet are missed, for the caller to refuse
    stuck = condition(np.array([1.0, 2.0, 3.0]), S0, np.array([[0.0, 0.0, 1.0]]), np.array([5.0]))
    assert stuck.miss == pytest.approx(2.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_soft_rows_tend_to_hard_ones_and_to_nothing(seed):
    mean, S, A, b = _problem(seed)
    hard = condition(mean, S, A, b)
    tight = condition(mean, S, H=A, d=b, R=1e-12 * np.eye(len(b)))
    loose = condition(mean, S, H=A, d=b, R=1e12 * np.eye(len(b)))
    assert np.allclose(tight.mean, hard.mean, atol=1e-5)
    assert np.allclose(loose.mean, mean, atol=1e-5)
    # the criterion form's penalty is the same thing
    R = np.diag([0.3, 1.0, 2.0])
    soft = condition(mean, S, H=A, d=b, R=R)
    assert np.allclose(minimum(np.linalg.inv(S), mean, H=A, d=b, R=R)[0], soft.mean, atol=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_soft_then_hard_is_the_joint_answer(seed):
    mean, S, A, b = _problem(seed, n=8, m=4)
    H, d, A1, b1 = A[:2], b[:2], A[2:], b[2:]
    R = np.diag([0.5, 2.0])
    seq = condition(mean, S, A1, b1, H, d, R)
    joint = condition(mean, S, H=np.vstack([H, A1]), d=np.concatenate([d, b1]), R=np.diag([0.5, 2.0, 0.0, 0.0]))
    assert np.allclose(seq.mean, joint.mean, atol=1e-8) and np.allclose(seq.cov, joint.cov, atol=1e-8)
    # with soft rows the criterion form agrees too
    y, _ = minimum(np.linalg.inv(S), mean, A1, b1, H, d, R)
    assert np.allclose(y, seq.mean, atol=1e-8)


def test_draws_meet_the_hard_rows_and_have_the_conditional_moments():
    mean, S, A, b = _problem(7, n=4, m=1)
    H, d, R = np.array([[1.0, -1.0, 0.0, 0.0]]), np.array([0.5]), np.array([[0.2]])
    out = condition(mean, S, A, b, H, d, R)
    Y = draw(mean, S, A, b, H, d, R, draws=40000, rng=np.random.default_rng(11))
    assert np.max(np.abs(Y @ A.T - b)) < 1e-9
    assert np.allclose(Y.mean(axis=0), out.mean, atol=0.05)
    assert np.allclose(np.cov(Y.T), out.cov, atol=0.08)
    singular = draw(np.zeros(3), np.diag([1.0, 1.0, 0.0]), np.array([[1.0, 1.0, 1.0]]), np.array([3.0]), draws=50,
                    rng=np.random.default_rng(1))
    assert np.allclose(singular[:, 2], 0) and np.allclose(singular.sum(axis=1), 3)


def test_the_sparse_path_matches_the_dense_one():
    rng = np.random.default_rng(3)
    k, n = 4, 60
    x = 50 + rng.random((k, n)).cumsum(axis=1)
    D = (np.eye(n) - np.eye(n, k=-1))[1:]
    from scipy import linalg

    Q = linalg.block_diag(*[(D @ np.diag(1 / xi)).T @ (D @ np.diag(1 / xi)) for xi in x])
    p = x.ravel()
    total = np.hstack([np.eye(n)] * k)
    C = np.kron(np.eye(n // 4), np.ones(4))
    year = np.hstack([C, np.zeros((n // 4, (k - 1) * n))])
    G = np.vstack([total, year, total[:3]])  # three repeated rows
    g = np.concatenate([p.reshape(k, n).sum(axis=0) * 1.01, C @ x[0] * 0.99, (p.reshape(k, n).sum(axis=0) * 1.01)[:3]])
    dense, m1 = minimum(Q, p, G, g, use_sparse=False)
    sparse_, m2 = minimum(Q, p, G, g, use_sparse=True)
    assert m1 < 1e-8 and m2 < 1e-8
    assert np.allclose(dense, sparse_, rtol=1e-9, atol=1e-8)


def test_minimum_without_constraints_or_with_contradictions():
    p = np.array([1.0, 2.0])
    assert np.allclose(minimum(np.eye(2), p)[0], p)
    y, miss = minimum(np.eye(2), p, np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([3.0, 4.0]))
    assert miss > 0.1
    y, miss = minimum(np.eye(2), p, np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([3.0, 4.0]), use_sparse=True)
    assert miss > 0.1  # the sparse path falls back and reports it


# -- Constraints --------------------------------------------------------------------------------------------------


def _accounts(seed: int = 0, n: int = 12) -> tuple[Dataset, Dataset]:
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2018Q1", periods=n, freq="Q")
    cons = 60 + rng.random(n).cumsum()
    inv = 20 + rng.random(n).cumsum()
    gov = 25 + rng.random(n).cumsum()
    gdp = (cons + inv + gov) * (1 + 0.01 * rng.standard_normal(n))
    q = Dataset.from_frame(pd.DataFrame({"gdp": gdp, "cons": cons, "inv": inv, "gov": gov}, index=idx))
    years = pd.period_range("2018", periods=n // 4, freq="Y")
    a = Dataset.from_frame(pd.DataFrame({"cons": cons.reshape(-1, 4).sum(axis=1) * 1.02,
                                         "inv": inv.reshape(-1, 4).sum(axis=1) * 0.97}, index=years))
    return q, a


def _with(ds: Dataset, name: str, **kw) -> Dataset:
    from dataclasses import replace

    from pymetrix.metadata import Variable

    variables = dict(ds.variables)
    variables[name] = replace(variables[name], **kw) if name in variables else Variable(name, **kw)
    return Dataset(ds.frame, ds.axes, variables)


def test_identities_parse_to_rows_with_labels():
    q, a = _accounts()
    c = Constraints.from_identities(q, "gdp = cons + inv + gov", low=a)
    assert c.names == ("gdp", "cons", "inv", "gov") and len(c.index) == 12
    assert len(c) == 12 + 3 + 3 and c.hard.all()
    assert c.labels[0] == "gdp = cons + inv + gov [2018Q1]" and c.labels[12] == "cons [2018, sum]"
    assert c.G[0, [0, 12, 24, 36]].tolist() == [1, -1, -1, -1]
    assert "sum (the default: cons has no measure)" in c.conversions["cons"]
    weighted = Constraints.from_identities(q, "gdp = 0.5 * cons + inv / 4 + 2 * (gov - 1)")
    assert weighted.G[0, [0, 12, 24, 36]].tolist() == [1, -0.5, -0.25, -2] and weighted.g[0] == pytest.approx(-2)
    for bad, said in (("gdp = cons * inv", "not linear"), ("gdp = log(cons)", "not linear"), ("gdp = cons[-1] + inv", "lag"),
                      ("gdp ~ cons", "'='"), ("gdp = gdp", "no series left")):
        with pytest.raises(SpecificationError, match=said):
            Constraints.from_identities(q, bad)
    with pytest.raises(NotFoundError):
        Constraints.from_identities(q, "gdp = cons + exports")


def test_the_measure_sets_the_low_frequency_conversion():
    from pymetrix.metadata import Measure

    q, a = _accounts()
    a = _with(a, "inv", measure=Measure.STOCK)
    c = Constraints.from_identities(q, "gdp = cons + inv + gov", low=a)
    assert c.conversions["inv"].startswith("last (inv's measure is stock)")
    assert Constraints.from_identities(q, "gdp = cons + inv + gov", low=a, conversion={"inv": "sum"}).conversions["inv"] == "sum"


def test_chain_linked_volumes_are_refused():
    q, a = _accounts()
    from pymetrix.metadata import Prices

    chained = _with(q, "cons", prices=Prices.CHAINED)
    with pytest.raises(SpecificationError, match="chain-linked"):
        Constraints.from_identities(chained, "gdp = cons + inv + gov")
    with pytest.raises(SpecificationError, match="chain-linked"):
        reconcile(chained, ["cons", "inv", "gov"], "gdp")
    assert len(Constraints.from_identities(q, "gdp = cons + inv + gov"))  # current prices pass


def test_soft_join_and_report():
    q, a = _accounts()
    c = Constraints.from_identities(q, "gdp = cons + inv + gov", low=a)
    s = c.soft({"cons": 0.5})
    assert int((~s.hard).sum()) == 3 and np.allclose(s.R, 0.25 * np.eye(3))
    assert s.soft({"cons": 0}).hard.all()
    with pytest.raises(NotFoundError, match="the groups are"):
        c.soft({"exports": 1.0})
    twice = c + c
    report = twice.report(q)
    assert report.rows[0][2] == 12 and report.rows[1][2] == 3  # the second copy's rows are redundant
    assert any("consistent" in note for note in report.notes)
    bad = c + Constraints(c.G[:1], c.g[:1] + 5, c.names, c.index, ("off",), ("off",))
    assert any("contradict" in note for note in bad.report().notes)
    only = Constraints.from_identities(q, "gdp = cons + inv")
    loose = Constraints(np.zeros((1, only.size)), [0.0], only.names, only.index)
    assert "gov" not in only.names
    assert any("No row touches" in note for note in loose.report().notes)
    with pytest.raises(SpecificationError, match="same series"):
        c + only


# -- reconcile with constraints= and covariance= ------------------------------------------------------------------


@pytest.mark.parametrize("method", ["denton", "denton-additive", "least-squares", "relative", "weighted"])
def test_constraints_reproduce_the_components_and_total_call(method):
    q, a = _accounts()
    old = reconcile(q, ["cons", "inv", "gov"], "gdp", a, method=method)
    c = Constraints.from_identities(q, "gdp = cons + inv + gov", low=a, conversion="sum")
    new = reconcile(q, constraints=c, fixed="gdp", method=method)
    pd.testing.assert_frame_equal(new.series[["cons", "inv", "gov"]], old.series, rtol=1e-10)
    assert new.check < 1e-8 and new.total is None
    assert old.constraints is not None and old.check < 1e-8


@pytest.mark.parametrize("seed", SEEDS[:3])
def test_reconciliation_is_invariant_to_order_scale_and_repeated_rows(seed):
    q, a = _accounts(seed)
    c = Constraints.from_identities(q, "gdp = cons + inv + gov", low=a)
    base = reconcile(q, constraints=c, fixed="gdp")
    reordered = reconcile(q, constraints=Constraints.from_identities(q, "gov + inv + cons = gdp", low=a), fixed="gdp")
    pd.testing.assert_frame_equal(reordered.series[list(base.series.columns)], base.series, rtol=1e-9)
    repeated = reconcile(q, constraints=c + c, fixed="gdp")
    pd.testing.assert_frame_equal(repeated.series, base.series, rtol=1e-9)
    scaled_q = Dataset.from_frame(q.frame * 1000.0)
    scaled_a = Dataset.from_frame(a.frame * 1000.0)
    scaled = reconcile(scaled_q, constraints=Constraints.from_identities(scaled_q, "gdp = cons + inv + gov", low=scaled_a), fixed="gdp")
    pd.testing.assert_frame_equal(scaled.series / 1000.0, base.series, rtol=1e-9)


def test_a_covariance_gives_the_conditional_mean_and_covariance():
    q, a = _accounts()
    n = 12
    weighted = reconcile(q, ["cons", "inv", "gov"], "gdp", a, method="weighted", weights={"cons": 2.0})
    cov = reconcile(q, ["cons", "inv", "gov"], "gdp", a, covariance={"cons": 2.0 * np.eye(n), "inv": np.eye(n), "gov": 1.0})
    pd.testing.assert_frame_equal(cov.series, weighted.series, rtol=1e-9)
    assert cov.method == "covariance" and cov.provenance.spec["covariance"] == "given (36 by 36)"
    C = cov.covariance()
    assert C.shape == (36, 36) and C.index.names == ["series", "period"]
    hard = cov.constraints.A
    assert np.allclose(hard @ C.to_numpy(), 0, atol=1e-9)
    # a series with no variance does not move: as if fixed
    still = reconcile(q, ["cons", "inv", "gov"], "gdp", covariance={"cons": np.eye(n), "inv": np.eye(n), "gov": np.zeros((n, n))})
    held = reconcile(q, ["cons", "inv", "gov"], "gdp", fixed="gov", method="weighted")
    pd.testing.assert_frame_equal(still.series, held.series, rtol=1e-9)
    # correlated errors: a fixed series informs the others (Schur complement) without moving
    rng = np.random.default_rng(2)
    L = rng.standard_normal((36, 36))
    S = L @ L.T / 36 + np.eye(36)
    full = reconcile(q, ["cons", "inv", "gov"], "gdp", fixed="gov", covariance=S)
    assert np.allclose(full.series["gov"], q["gov"]) and full.check < 1e-8
    with pytest.raises(SpecificationError, match="weights"):
        reconcile(q, ["cons", "inv", "gov"], "gdp", covariance=S, weights={"cons": 2.0})
    with pytest.raises(SpecificationError, match="36 by 36"):
        reconcile(q, ["cons", "inv", "gov"], "gdp", covariance=np.eye(5))
    with pytest.raises(SpecificationError, match="no matrix for 'gov'"):
        reconcile(q, ["cons", "inv", "gov"], "gdp", covariance={"cons": np.eye(n), "inv": np.eye(n)})
    with pytest.raises(NotFoundError, match="not given"):
        weighted.covariance()


def test_soft_constraints_are_met_to_about_their_standard_deviation():
    q, a = _accounts()
    c = Constraints.from_identities(q, "gdp = cons + inv + gov", low=a)
    hard = reconcile(q, constraints=c, fixed="gdp", method="weighted")
    tight = reconcile(q, constraints=c.soft({"cons": 1e-5}), fixed="gdp", method="weighted")  # (much tighter is ill-conditioned)
    loose = reconcile(q, constraints=c.soft({"cons": 1e6}), fixed="gdp", method="weighted")
    # a soft row with standard deviation 1e-5 is met to about that: 1.04e-5 on one Windows runner, under 1e-5 elsewhere
    assert np.max(np.abs((tight.series - hard.series).to_numpy())) < 2e-5
    gaps = loose.gaps()
    assert np.max(np.abs(gaps[[lab for lab in gaps.index if lab.startswith("cons [")]])) > 1.0
    assert loose.check < 1e-8  # the hard rows still hold
    assert loose.provenance.spec["soft"] == {"cons": [1e6]}
    assert any("Soft constraints" in note for note in loose.summary().notes)
    with pytest.raises(SpecificationError, match="not both"):
        reconcile(q, ["cons", "inv"], "gdp", constraints=c)
    with pytest.raises(SpecificationError, match="contradict"):
        reconcile(q, constraints=c, fixed=["gdp", "cons", "inv"], method="weighted")


def test_the_constraint_result_has_a_summary_and_views():
    from pymetrix.ui.render import view_sections

    q, a = _accounts()
    rec = reconcile(q, constraints=Constraints.from_identities(q, "gdp = cons + inv + gov", low=a), fixed="gdp")
    t = rec.diagnostics()
    assert t.index[-3:] == ["gdp = cons + inv + gov", "cons", "inv"]
    assert rec.summary().title.startswith("Reconciliation of gdp, cons, inv, gov to 3 constraints")
    assert "constraints" in repr(rec)
    assert [title for title, _ in view_sections(rec)][:1] == ["Summary"]
    with pytest.raises(NotFoundError, match="gaps"):
        rec.total_gaps()


def test_a_large_reconciliation_takes_the_sparse_path(monkeypatch):
    import pymetrix._conditional as kernel

    rng = np.random.default_rng(5)
    n = 240
    idx = pd.period_range("2000-01", periods=n, freq="M")
    comps = {f"c{i}": 10 + rng.random(n).cumsum() for i in range(8)}
    frame = pd.DataFrame(comps, index=idx)
    frame["total"] = frame.sum(axis=1) * 1.01
    q = Dataset.from_frame(frame)
    sparse_ = reconcile(q, list(comps), "total")  # 1920 unknowns: sparse
    monkeypatch.setattr(kernel, "SPARSE_FROM", 10**9)
    dense = reconcile(q, list(comps), "total")
    pd.testing.assert_frame_equal(sparse_.series, dense.series, rtol=1e-8)


def test_solve_balancing_takes_constraints_and_a_covariance():
    p = np.array([[1.0, 2.0], [3.0, 4.0]])
    rows = Constraints.from_matrix([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0]], [4.0, 6.0, 5.0])
    named = solve_balancing("weighted", {"rows": [4.0, 6.0], "columns": [5.0, np.nan]}, p)
    assert np.allclose(solve_balancing("weighted", rows, p), named)
    S = np.diag([1.0, 2.0, 3.0, 4.0])
    assert np.allclose(solve_balancing(None, rows, p, covariance=S), solve_balancing(np.linalg.inv(S), rows, p))
    held = solve_balancing(None, rows, p, covariance=S, fixed=np.array([[True, False], [False, False]]))
    assert held[0, 0] == 1.0 and np.allclose(held.sum(axis=1), [4, 6])
    soft = solve_balancing("weighted", rows.soft({"row 3": 1e6}), p)
    assert np.allclose(soft.sum(axis=1), [4, 6]) and abs(soft[:, 0].sum() - 5.0) > 0.5
    with pytest.raises(SpecificationError, match="not both"):
        solve_balancing("weighted", rows, p, covariance=S)
    with pytest.raises(SpecificationError, match="a criterion"):
        solve_balancing(None, rows, p)
    with pytest.raises(SpecificationError, match="4 cells"):
        solve_balancing("weighted", Constraints.from_matrix([[1, 1, 1]], [1.0]), p)


def test_a_session_replays_constraints_from_a_saved_project(tmp_path):
    from pymetrix.commands import RunCode, Session, load_project, save_project

    q, a = _accounts()
    s = Session()
    s.objects["q"], s.objects["a"] = q, a
    s.run(RunCode('c = Constraints.from_identities(q, "gdp = cons + inv + gov", low=a).soft({"cons": 0.5})\n'
                  'rec = reconcile(q, constraints=c, fixed="gdp", covariance={"cons": 1.0, "inv": 1.0, "gov": 1.0})'))
    reopened = load_project(save_project(s, tmp_path / "c.pymx"))
    pd.testing.assert_frame_equal(reopened["rec"].series, s["rec"].series)
    assert reopened["rec"].cov is not None and reopened["rec"].constraints.groups == s["rec"].constraints.groups
