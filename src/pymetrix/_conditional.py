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

Private: the public faces are ``reconcile``, ``solve_balancing`` and ``Constraints``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as splinalg

from .errors import SpecificationError

__all__ = ["Conditioned", "SPARSE_FROM", "condition", "draw", "independent_rows", "minimum", "onto"]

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
