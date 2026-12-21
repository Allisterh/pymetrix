"""Linear constraints on a Gaussian vector, and the least-change problem they share: the kernel behind ``reconcile``,
``solve_balancing`` and (later) disaggregation's intervals and draws.

Two forms of the same problem:

- **Covariance form** (``condition``, ``draw``): ``y ~ N(m, S)``, hard constraints ``A y = b`` and soft ones
  ``H y = d + e``, ``e ~ N(0, R)``. The conditional mean and covariance, by the update

      K = S A' (A S A')^+,   m* = m + K (b - A m),   S* = S - K A S,

  soft rows first (with ``H S H' + R``), then hard ones; in either order the answer is the joint one. ``S`` may be
  singular (a covariance from an earlier exact fit is singular in the directions it already met), and hard rows may
  repeat one another: the pseudo-inverse is taken on the eigenvalues above a relative tolerance, so redundant rows do
  nothing and directions with no variance do not move. Hard rows ``S`` cannot meet (the only way to meet them moves a
  value with no variance) show as a ``miss`` above zero, for the caller to refuse.
  ``draw`` uses Matheron's rule: an unconditional draw, moved by the same update, is a conditional draw, and meets the
  hard rows exactly.
- **Criterion form** (``minimum``): the ``y`` minimising ``(y - p)' Q (y - p) + (H y - d)' R^-1 (H y - d)`` subject to
  ``A y = b``. With ``Q = S^-1`` it is the covariance form's mean; it also takes criteria with no covariance (Denton's
  is singular), provided ``Q`` is positive definite on the constraints' null space. Small problems are solved densely,
  through the null space of ``A``; large ones through the sparse KKT system, with a dense fall-back.
- **Bounds** (``bounded``): the criterion form with ``lower <= y <= upper`` as well, a convex quadratic programme,
  solved exactly by a primal active-set method (Nocedal and Wright, 2006, algorithm 16.3) over the same equality
  solver: a feasible start from a linear programme (SciPy's HiGHS) as close as it can be to the unbounded minimum,
  then bounds added when a step hits them and dropped when their multiplier has the wrong sign. The hard rows hold to
  rounding error and the bounds exactly. ``relaxation`` says, when no values meet the rows and the bounds together,
  the least total by which the bounds must give way, and where (an elastic linear programme).

Private: the public faces are ``reconcile``, ``solve_balancing`` and ``Constraints``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as splinalg

from .errors import SpecificationError

__all__ = ["Bounded", "Conditioned", "SPARSE_FROM", "bounded", "condition", "draw", "independent_rows", "minimum", "minimum_many", "condition_many", "onto", "relaxation", "truncated"]

SPARSE_FROM = 300  # unknowns from which ``minimum`` solves the sparse KKT system rather than the dense null space
_RTOL = 1e-10  # eigenvalues (and pivots) below this share of the largest count as zero


@dataclass(frozen=True)
class Conditioned:
    """The conditional mean and covariance; ``rank``: of the hard rows given the covariance; ``miss``: the largest gap
    left in the hard rows (zero to rounding when they can be met)."""

    mean: np.ndarray
    cov: np.ndarray
    rank: int
    miss: float


def _pinv_psd(M: np.ndarray) -> tuple[np.ndarray, int]:
    """The pseudo-inverse of a symmetric positive semi-definite matrix, and its rank."""
    M = (M + M.T) / 2
    w, V = linalg.eigh(M)
    top = float(np.max(np.abs(w))) if w.size else 0.0
    keep = w > _RTOL * max(top, np.finfo(float).tiny)
    Vk = V[:, keep]
    return (Vk / w[keep]) @ Vk.T, int(keep.sum())


def _gain(S: np.ndarray, A: np.ndarray, extra: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """``S A' (A S A' + extra)^+`` and the rank of the bracket."""
    SA = S @ A.T
    M = A @ SA if extra is None else A @ SA + extra
    P, rank = _pinv_psd(M)
    return SA @ P, rank


def _check(cov: np.ndarray, n: int, what: str) -> np.ndarray:
    C = np.asarray(cov, dtype=float)
    if C.shape != (n, n):
        raise SpecificationError(f"{what} is {n} by {n}, not {C.shape}")
    if not np.allclose(C, C.T, rtol=1e-10, atol=1e-12 * max(1.0, float(np.abs(C).max()) if C.size else 1.0)):
        raise SpecificationError(f"{what} must be symmetric")
    return (C + C.T) / 2


def _rows(G: np.ndarray | None, g: np.ndarray | None, n: int) -> tuple[np.ndarray, np.ndarray]:
    if G is None:
        return np.zeros((0, n)), np.zeros(0)
    G = np.atleast_2d(np.asarray(G, dtype=float))
    g = np.atleast_1d(np.asarray(g, dtype=float)).ravel()
    if G.shape != (g.size, n):
        raise SpecificationError(f"the constraints' matrix is {g.size} by {n}, not {G.shape}")
    return G, g


def condition(mean: np.ndarray, cov: np.ndarray, A: np.ndarray | None = None, b: np.ndarray | None = None,
              H: np.ndarray | None = None, d: np.ndarray | None = None, R: np.ndarray | None = None) -> Conditioned:
    """``y ~ N(mean, cov)`` given ``A y = b`` exactly and ``H y = d + e``, ``e ~ N(0, R)``: soft rows first, then hard."""
    m = np.asarray(mean, dtype=float).ravel()
    n = m.size
    S = _check(cov, n, "the covariance")
    A, b = _rows(A, b, n)
    H, d = _rows(H, d, n)
    if len(d):
        Rm = _check(R if R is not None else np.zeros((len(d), len(d))), len(d), "the soft rows' covariance R")
        K, _ = _gain(S, H, Rm)
        m = m + K @ (d - H @ m)
        S = S - K @ H @ S
        S = (S + S.T) / 2
    rank = 0
    if len(b):
        K, rank = _gain(S, A)
        m = m + K @ (b - A @ m)
        S = S - K @ A @ S
        S = (S + S.T) / 2
    miss = float(np.max(np.abs(A @ m - b))) if len(b) else 0.0
    return Conditioned(m, S, rank, miss)


def _factor(S: np.ndarray) -> np.ndarray:
    """``L`` with ``L L' = S`` for a positive semi-definite ``S`` (negative rounding clipped)."""
    w, V = linalg.eigh((S + S.T) / 2)
    return V * np.sqrt(np.clip(w, 0.0, None))


def onto(deviations: np.ndarray, A: np.ndarray) -> np.ndarray:
    """``deviations`` (one per row) projected onto the null space of ``A``: a draw from a covariance that already
    lives there is unchanged but for the rounding that leaks into ``A``'s directions, which this removes."""
    A = np.asarray(A, dtype=float)
    if not A.size:
        return deviations
    Q, R, _ = linalg.qr(A.T, mode="economic", pivoting=True)
    d = np.abs(np.diag(R))
    Q = Q[:, : int(np.sum(d > _RTOL * max(float(d.max()) if d.size else 0.0, np.finfo(float).tiny)))]
    return deviations - (deviations @ Q) @ Q.T


def draw(mean: np.ndarray, cov: np.ndarray, A: np.ndarray | None = None, b: np.ndarray | None = None,
         H: np.ndarray | None = None, d: np.ndarray | None = None, R: np.ndarray | None = None, *, draws: int,
         rng: np.random.Generator) -> np.ndarray:
    """``draws`` rows, each a draw of ``y`` given the constraints (Matheron's rule): each meets ``A y = b`` exactly."""
    m = np.asarray(mean, dtype=float).ravel()
    n = m.size
    S = _check(cov, n, "the covariance")
    A, b = _rows(A, b, n)
    H, d = _rows(H, d, n)
    Y = m + rng.standard_normal((draws, n)) @ _factor(S).T
    if len(d):
        Rm = _check(R if R is not None else np.zeros((len(d), len(d))), len(d), "the soft rows' covariance R")
        K, _ = _gain(S, H, Rm)
        e = rng.standard_normal((draws, len(d))) @ _factor(Rm).T
        Y = Y + (d - Y @ H.T - e) @ K.T
        S = S - K @ H @ S
        S = (S + S.T) / 2
    if len(b):
        K, _ = _gain(S, A)
        Y = Y + (b - Y @ A.T) @ K.T
    return Y


def independent_rows(G: np.ndarray) -> tuple[list[int], list[int]]:
    """Rows of ``G`` that are linearly independent of the ones before them, and the rest (redundant), by QR with
    column pivoting on ``G'`` (in the rows' order where it can)."""
    G = np.asarray(G, dtype=float)
    if not G.shape[0]:
        return [], []
    keep: list[int] = []
    basis = np.zeros((G.shape[1], 0))
    scale = float(np.abs(G).max()) or 1.0
    for i, row in enumerate(G):
        r = row - basis @ (basis.T @ row) if basis.shape[1] else row.copy()
        r = r - basis @ (basis.T @ r) if basis.shape[1] else r  # twice is enough (Kahan-Parlett)
        norm = float(np.linalg.norm(r))
        if norm > 1e-9 * scale * max(1.0, np.sqrt(G.shape[1]) * 1e-3):
            basis = np.hstack([basis, (r / norm)[:, None]])
            keep.append(i)
    rest = [i for i in range(G.shape[0]) if i not in set(keep)]
    return keep, rest


def _dense(Q: np.ndarray, A: np.ndarray, r: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, float]:
    """The change ``x`` minimising ``x' Q x / 2 - f' x`` subject to ``A x = r``, through ``A``'s null space."""
    if not len(r):
        return linalg.lstsq(Q, f)[0], 0.0
    x0 = linalg.lstsq(A, r)[0]
    miss = float(np.max(np.abs(A @ x0 - r)))
    N = linalg.null_space(A)
    if N.size:
        v = linalg.lstsq(N.T @ Q @ N, N.T @ (f - Q @ x0))[0]
        x0 = x0 + N @ v
    return x0, miss


def _kkt(Q: sparse.spmatrix, f: np.ndarray, A: sparse.spmatrix, r: np.ndarray) -> np.ndarray | None:
    """The KKT system ``[Q A'; A -eps I] [x; l] = [f; r]``, factored once and refined; None when it fails. The small
    ``eps`` lets repeated rows through (they share the multiplier); refinement removes its bias."""
    n, k = Q.shape[0], A.shape[0]
    scale = max(float(abs(Q).max()), 1e-300)
    eps = 1e-12 * scale
    K = sparse.bmat([[Q, A.T], [A, -eps * sparse.identity(k)]], format="csc")
    try:
        lu = splinalg.splu(K)
    except RuntimeError:
        return None
    rhs = np.concatenate([f, r])
    x = lu.solve(rhs)
    Kexact = sparse.bmat([[Q, A.T], [A, None]], format="csr")
    for _ in range(8):
        res = rhs - Kexact @ x
        if not np.all(np.isfinite(res)):
            return None
        x = x + lu.solve(res)
    y = x[:n]
    return y if np.all(np.isfinite(y)) else None


def minimum(Q: np.ndarray | sparse.spmatrix, p: np.ndarray, A: np.ndarray | sparse.spmatrix | None = None,
            b: np.ndarray | None = None, H: np.ndarray | None = None, d: np.ndarray | None = None,
            R: np.ndarray | None = None, *, use_sparse: bool | None = None) -> tuple[np.ndarray, float]:
    """The ``y`` minimising ``(y - p)' Q (y - p) + (H y - d)' R^-1 (H y - d)`` subject to ``A y = b``, and the largest
    gap left in ``A y = b`` (zero to rounding when the rows are consistent). ``use_sparse``: None chooses by size.

    Solved for the change ``x = y - p``, so the gaps ``b - A p`` and ``d - H p`` are formed once and very tight soft
    rows (a large ``R^-1``) lose no precision to cancellation."""
    p = np.asarray(p, dtype=float).ravel()
    n = p.size
    if A is None:
        A, b = np.zeros((0, n)), np.zeros(0)
    b = np.atleast_1d(np.asarray(b, dtype=float)).ravel()
    soft = H is not None and d is not None and len(np.atleast_1d(d)) > 0
    large = n >= SPARSE_FROM if use_sparse is None else use_sparse
    if large:
        Qs = sparse.csr_matrix(Q)
        As = sparse.csr_matrix(A)
        f = np.zeros(n)
        if soft:
            Hs = sparse.csr_matrix(H)
            Rinv = sparse.csr_matrix(np.linalg.inv(np.atleast_2d(R)))
            Qs = Qs + Hs.T @ Rinv @ Hs
            f = Hs.T @ (Rinv @ (np.asarray(d, dtype=float) - Hs @ p))
        r = b - As @ p
        if As.shape[0]:
            x = _kkt(Qs, f, As, r)
            if x is not None:
                miss = float(np.max(np.abs(As @ x - r)))
                if miss <= 1e-8 * max(1.0, float(np.max(np.abs(b)))):
                    return p + x, miss
        else:
            try:
                return p + splinalg.spsolve(Qs.tocsc(), f), 0.0
            except RuntimeError:
                pass
        Qd, Ad = Qs.toarray(), As.toarray()  # fall back: inconsistent rows, or a singular system
    else:
        Qd = Q.toarray() if sparse.issparse(Q) else np.asarray(Q, dtype=float)
        Ad = A.toarray() if sparse.issparse(A) else np.asarray(A, dtype=float)
        f = np.zeros(n)
        if soft:
            Hd = np.asarray(H, dtype=float)
            Rinv = np.linalg.inv(np.atleast_2d(np.asarray(R, dtype=float)))
            Qd = Qd + Hd.T @ Rinv @ Hd
            f = Hd.T @ (Rinv @ (np.asarray(d, dtype=float) - Hd @ p))
        r = b - Ad @ p
    x, miss = _dense(np.asarray(Qd), np.asarray(Ad), np.asarray(r), np.asarray(f))
    return p + x, miss


@dataclass(frozen=True)
class Bounded:
    """The bounded minimum: ``y``; ``miss``: the largest gap left in the hard rows; ``active``: per value, -1 held at
    its lower bound, +1 at its upper bound, 0 free; ``multipliers``: the bounds' Lagrange multipliers (the criterion's
    rate of increase per unit the bound is tightened; 0 when free); ``feasible``: False when no values meet the rows
    and the bounds together (``y`` is then the unbounded minimum); ``iterations``."""

    y: np.ndarray
    miss: float
    active: np.ndarray
    multipliers: np.ndarray
    feasible: bool
    iterations: int


def _absorbed(Q: np.ndarray | sparse.spmatrix, p: np.ndarray, H: np.ndarray | None, d: np.ndarray | None,
              R: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """The soft rows folded into the criterion: ``(Q + H' R^-1 H, H' R^-1 (d - H p))`` for the change ``x = y - p``."""
    Qd = Q.toarray() if sparse.issparse(Q) else np.array(Q, dtype=float)
    f = np.zeros(p.size)
    if H is not None and d is not None and len(np.atleast_1d(d)):
        Hd = H.toarray() if sparse.issparse(H) else np.asarray(H, dtype=float)
        Rinv = np.linalg.inv(np.atleast_2d(np.asarray(R, dtype=float)))
        Qd = Qd + Hd.T @ Rinv @ Hd
        f = Hd.T @ (Rinv @ (np.asarray(d, dtype=float) - Hd @ p))
    return (Qd + Qd.T) / 2, f


def _feasible_near(A: np.ndarray, r: np.ndarray, lo: np.ndarray, hi: np.ndarray, x: np.ndarray) -> np.ndarray | None:
    """A point meeting ``A z = r`` and ``lo <= z <= hi`` with the least sum of absolute distances from ``x`` (a linear
    programme), or None when there is none."""
    from scipy import optimize

    n = x.size
    c = np.concatenate([np.zeros(n), np.ones(n)])
    eye = sparse.identity(n, format="csr")
    A_ub = sparse.vstack([sparse.hstack([eye, -eye]), sparse.hstack([-eye, -eye])], format="csr")
    b_ub = np.concatenate([x, -x])
    A_eq = sparse.hstack([sparse.csr_matrix(A), sparse.csr_matrix((A.shape[0], n))], format="csr") if A.shape[0] else None
    bounds = [(None if not np.isfinite(a) else a, None if not np.isfinite(b) else b) for a, b in zip(lo, hi, strict=True)]
    bounds += [(0, None)] * n
    res = optimize.linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=r if A.shape[0] else None, bounds=bounds, method="highs")
    return res.x[:n] if res.status == 0 else None


def relaxation(A: np.ndarray, b: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The least total relaxation of the bounds that lets ``A y = b`` and ``lower <= y <= upper`` hold together: per
    value, how far its lower bound must come down and its upper bound go up (both zero where the bound is not in the
    way). None when the rows contradict each other whatever the bounds."""
    from scipy import optimize

    A = np.asarray(A, dtype=float)
    n = A.shape[1]
    lo_at, hi_at = np.flatnonzero(np.isfinite(lower)), np.flatnonzero(np.isfinite(upper))
    nl, nh = lo_at.size, hi_at.size
    # variables: y (free), s_lo >= 0, s_hi >= 0;  -y_i - s_lo <= -lower_i;  y_i - s_hi <= upper_i
    c = np.concatenate([np.zeros(n), np.ones(nl + nh)])
    rows = []
    if nl:
        rows.append(sparse.hstack([-sparse.identity(n, format="csr")[lo_at], -sparse.identity(nl), sparse.csr_matrix((nl, nh))]))
    if nh:
        rows.append(sparse.hstack([sparse.identity(n, format="csr")[hi_at], sparse.csr_matrix((nh, nl)), -sparse.identity(nh)]))
    A_ub = sparse.vstack(rows, format="csr") if rows else None
    b_ub = np.concatenate([-lower[lo_at], upper[hi_at]]) if rows else None
    A_eq = sparse.hstack([sparse.csr_matrix(A), sparse.csr_matrix((A.shape[0], nl + nh))], format="csr") if A.shape[0] else None
    bounds = [(None, None)] * n + [(0, None)] * (nl + nh)
    res = optimize.linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b if A.shape[0] else None, bounds=bounds, method="highs")
    if res.status != 0:
        return None
    down, up = np.zeros(n), np.zeros(n)
    down[lo_at] = res.x[n : n + nl]
    up[hi_at] = res.x[n + nl :]
    return down, up


def bounded(Q: np.ndarray | sparse.spmatrix, p: np.ndarray, A: np.ndarray | None = None, b: np.ndarray | None = None,
            H: np.ndarray | None = None, d: np.ndarray | None = None, R: np.ndarray | None = None, *,
            lower: np.ndarray | None = None, upper: np.ndarray | None = None, max_iterations: int | None = None) -> Bounded:
    """The ``y`` minimising ``(y - p)' Q (y - p) + (H y - d)' R^-1 (H y - d)`` subject to ``A y = b`` and
    ``lower <= y <= upper`` (NaN or infinite: no bound), by a primal active-set method (see the module docstring).
    ``Q`` (with the soft rows) must be positive definite on the null space of the hard rows and the bounds that bind;
    when it is only semi-definite there, one of the minima is returned."""
    p = np.asarray(p, dtype=float).ravel()
    n = p.size
    A = np.zeros((0, n)) if A is None else (A.toarray() if sparse.issparse(A) else np.asarray(A, dtype=float))
    b = np.zeros(0) if b is None else np.atleast_1d(np.asarray(b, dtype=float)).ravel()
    lo = np.full(n, -np.inf) if lower is None else np.where(np.isnan(lower), -np.inf, np.asarray(lower, dtype=float).ravel())
    hi = np.full(n, np.inf) if upper is None else np.where(np.isnan(upper), np.inf, np.asarray(upper, dtype=float).ravel())
    if np.any(lo > hi):
        raise SpecificationError("a lower bound is above its upper bound")
    Qd, f = _absorbed(Q, p, H, d, R)
    r = b - A @ p
    lo, hi = lo - p, hi - p  # bounds on the change x = y - p
    scale = max(1.0, float(np.max(np.abs(p))) if n else 1.0, float(np.max(np.abs(b))) if b.size else 1.0)
    tol = 1e-9 * scale
    x, miss = _dense(Qd, A, r, f)
    none = np.zeros(n)
    if miss > 1e-8 * max(1.0, float(np.max(np.abs(b))) if b.size else 1.0):
        return Bounded(p + x, miss, np.zeros(n, dtype=int), none, True, 0)  # the rows contradict each other: the caller says so
    if np.all(x >= lo - tol) and np.all(x <= hi + tol):
        return Bounded(p + np.clip(x, lo, hi), miss, np.zeros(n, dtype=int), none, True, 0)
    start = _feasible_near(A, r, lo, hi, x)
    if start is None:
        return Bounded(p + x, miss, np.zeros(n, dtype=int), none, False, 0)
    x = np.clip(start, lo, hi)
    active = np.where(np.isfinite(lo) & (x <= lo + tol), -1, np.where(np.isfinite(hi) & (x >= hi - tol), 1, 0))
    x = np.where(active == -1, lo, np.where(active == 1, hi, x))
    limit = max_iterations or 50 + 10 * n
    lam = np.zeros(n)
    for it in range(1, limit + 1):
        W = active != 0
        F = ~W
        xw = x[W]
        target, _ = _dense(Qd[np.ix_(F, F)], A[:, F], r - A[:, W] @ xw, f[F] - Qd[np.ix_(F, W)] @ xw)
        step = target - x[F]
        if not F.any() or float(np.max(np.abs(step), initial=0.0)) <= 1e-12 * scale:
            g = Qd @ x - f
            mu = linalg.lstsq(A[:, F].T, -g[F])[0] if A.shape[0] and F.any() else np.zeros(A.shape[0])
            lam = np.where(W, g + A.T @ mu, 0.0)
            gscale = max(1e-300, float(np.max(np.abs(g))), float(np.max(np.abs(f))) if f.size else 0.0)
            wrong = np.where(active == -1, -lam, np.where(active == 1, lam, 0.0))
            worst = int(np.argmax(wrong)) if n else 0
            if not n or wrong[worst] <= 1e-9 * gscale:
                y = p + x
                return Bounded(y, float(np.max(np.abs(A @ x - r))) if A.shape[0] else 0.0, active, np.abs(lam), True, it)
            active[worst] = 0
            continue
        free = np.flatnonzero(F)
        alpha, block = 1.0, -1
        down = step < 0
        up = step > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(down, (lo[free] - x[free]) / step, np.where(up, (hi[free] - x[free]) / step, np.inf))
        ratio = np.where(np.isfinite(ratio), np.maximum(ratio, 0.0), np.inf)
        if ratio.size and ratio.min() < 1.0:
            j = int(np.argmin(ratio))
            alpha, block = float(ratio[j]), int(free[j])
        x[free] = x[free] + alpha * step
        if block >= 0:
            active[block] = -1 if step[np.searchsorted(free, block)] < 0 else 1
            x[block] = lo[block] if active[block] == -1 else hi[block]
    raise SpecificationError(f"the bounded reconciliation did not settle in {limit} steps (the problem may be degenerate)")


def _truncnorm(a: float, b: float, u: float) -> float:
    """A standard normal truncated to ``[a, b]``, by inverting its distribution function at ``u`` (in the upper tail
    through the survival function, so far tails keep their precision)."""
    from scipy import special

    if a >= 0:  # upper tail: work with -x
        pa, pb = special.ndtr(-a), special.ndtr(-b)
        return float(-special.ndtri(pa - u * (pa - pb))) if pa > pb else float(a)
    if b <= 0:
        pa, pb = special.ndtr(a), special.ndtr(b)
        return float(special.ndtri(pa + u * (pb - pa))) if pb > pa else float(b)
    pa, pb = special.ndtr(a), special.ndtr(b)
    return float(special.ndtri(pa + u * (pb - pa)))


def truncated(center: np.ndarray, cov: np.ndarray, start: np.ndarray, lower: np.ndarray, upper: np.ndarray, draws: int,
              rng: np.random.Generator, *, burn: int = 200, thin: int = 2, method: str = "auto") -> tuple[np.ndarray, str]:
    """``draws`` draws from ``N(center, cov)`` (``cov`` possibly singular) truncated to ``lower <= y <= upper``
    (NaN: no bound), and how they were drawn. By rejection when at least a fifth of a pilot falls within the bounds
    (independent draws); otherwise by the Gibbs sampler of Rodriguez-Yam, Davis and Scharf (2004) on the
    covariance's factor ``y = center + L z``, each ``z_j`` a standard normal truncated to the interval the bounds
    leave given the others, from ``start`` (a point within the bounds, such as the bounded mode), after ``burn``
    sweeps, keeping every ``thin``-th (``method``: "auto", "rejection" or "gibbs"). Every draw keeps to the covariance's support, so meets the hard rows that it
    has no variance across."""
    lo = np.where(np.isnan(lower), -np.inf, lower)
    hi = np.where(np.isnan(upper), np.inf, upper)
    L = _factor(cov)
    keep = np.linalg.norm(L, axis=0) > 1e-10 * max(float(np.linalg.norm(L)), 1e-300)
    L = L[:, keep]
    tol = 1e-9 * max(1.0, float(np.max(np.abs(center))))
    pilot = center + rng.standard_normal((1000, L.shape[1])) @ L.T
    ok = np.all((pilot >= lo - tol) & (pilot <= hi + tol), axis=1)
    if method == "rejection" or (method == "auto" and ok.mean() >= 0.2):
        out = [pilot[ok]]
        while sum(len(o) for o in out) < draws:
            v = center + rng.standard_normal((max(draws, 1000), L.shape[1])) @ L.T
            out.append(v[np.all((v >= lo - tol) & (v <= hi + tol), axis=1)])
        return np.clip(np.vstack(out)[:draws], lo, hi), f"by rejection ({ok.mean():.0%} of a pilot kept)"
    rows = np.flatnonzero(np.isfinite(lo) | np.isfinite(hi))
    Lb, lob, hib = L[rows], lo[rows] - center[rows], hi[rows] - center[rows]  # bounds on L z = y - center
    z = linalg.lstsq(L, start - center)[0]
    level = Lb @ z
    r = L.shape[1]
    total = burn + draws * thin
    out = np.empty((draws, center.size))
    u = rng.random((total, r))
    for sweep in range(total):
        for j in range(r):
            col = Lb[:, j]
            rest = level - col * z[j]  # the bounded rows' values without z_j
            a, b = -np.inf, np.inf
            pos, neg = col > 1e-14, col < -1e-14
            with np.errstate(invalid="ignore"):
                if pos.any():
                    a = max(a, float(np.max((lob[pos] - rest[pos]) / col[pos])))
                    b = min(b, float(np.min((hib[pos] - rest[pos]) / col[pos])))
                if neg.any():
                    a = max(a, float(np.max((hib[neg] - rest[neg]) / col[neg])))
                    b = min(b, float(np.min((lob[neg] - rest[neg]) / col[neg])))
            if a > b:  # rounding at a bound: stay put
                continue
            z[j] = _truncnorm(a, b, u[sweep, j])
            level = rest + col * z[j]
        if sweep >= burn and (sweep - burn) % thin == thin - 1:
            out[(sweep - burn) // thin] = center + L @ z
    return np.clip(out, lo, hi), f"by Gibbs sampling (Rodriguez-Yam, Davis and Scharf, 2004; {burn} sweeps discarded, every {thin} kept)"


def _columns(v: np.ndarray | None, rows: int, D: int) -> np.ndarray:
    """A right-hand side as ``rows`` by ``D``: a vector repeated, or a matrix as it is."""
    if v is None:
        return np.zeros((rows, D))
    v = np.asarray(v, dtype=float)
    return np.repeat(v.reshape(-1, 1), D, axis=1) if v.ndim == 1 else v


def minimum_many(Q: np.ndarray | sparse.spmatrix, P: np.ndarray, A: np.ndarray | None = None, B: np.ndarray | None = None,
                 H: np.ndarray | None = None, Dv: np.ndarray | None = None, R: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """``minimum`` for many starting points at once: ``P`` is n by D (one per column), ``B`` and ``Dv`` vectors or
    matrices with a column per point. The same criterion for all, so the work is one factorisation."""
    P = np.asarray(P, dtype=float)
    n, D = P.shape
    Qd = Q.toarray() if sparse.issparse(Q) else np.asarray(Q, dtype=float)
    A = np.zeros((0, n)) if A is None else (A.toarray() if sparse.issparse(A) else np.asarray(A, dtype=float))
    F = np.zeros((n, D))
    if H is not None and Dv is not None and len(np.atleast_1d(Dv)):
        Hd = np.asarray(H, dtype=float)
        Rinv = np.linalg.inv(np.atleast_2d(np.asarray(R, dtype=float)))
        Qd = Qd + Hd.T @ Rinv @ Hd
        F = Hd.T @ (Rinv @ (_columns(Dv, Hd.shape[0], D) - Hd @ P))
    r = _columns(B, A.shape[0], D) - A @ P
    if not A.shape[0]:
        return P + linalg.lstsq(Qd, F)[0], 0.0
    x0 = linalg.lstsq(A, r)[0]
    miss = float(np.max(np.abs(A @ x0 - r)))
    N = linalg.null_space(A)
    if N.size:
        x0 = x0 + N @ linalg.lstsq(N.T @ Qd @ N, N.T @ (F - Qd @ x0))[0]
    return P + x0, miss


def condition_many(M: np.ndarray, cov: np.ndarray, A: np.ndarray | None = None, B: np.ndarray | None = None,
                   H: np.ndarray | None = None, Dv: np.ndarray | None = None, R: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """The conditional mean of ``condition`` for many prior means at once (``M`` n by D, a column each; ``B``, ``Dv``
    vectors or matrices with a column each): applied to draws from ``N(m, cov)`` it is Matheron's rule, so the
    results are draws from the conditional distribution. Returns them and the largest gap left in the hard rows."""
    M = np.asarray(M, dtype=float)
    n, D = M.shape
    S = _check(cov, n, "the covariance")
    A, _ = _rows(A, np.zeros(0 if A is None else np.atleast_2d(A).shape[0]), n) if A is not None else (np.zeros((0, n)), None)
    if H is not None and Dv is not None and len(np.atleast_1d(Dv)):
        H = np.asarray(H, dtype=float)
        K, _ = _gain(S, H, np.atleast_2d(np.asarray(R, dtype=float)))
        M = M + K @ (_columns(Dv, H.shape[0], D) - H @ M)
        S = S - K @ H @ S
        S = (S + S.T) / 2
    miss = 0.0
    if A.shape[0]:
        K, _ = _gain(S, A)
        Bm = _columns(B, A.shape[0], D)
        M = M + K @ (Bm - A @ M)
        miss = float(np.max(np.abs(A @ M - Bm)))
    return M, miss
