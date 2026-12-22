"""Penalised GLS for temporal disaggregation: ridge, lasso and elastic net on the whitened low-frequency regression.

The low-frequency regression is Y = C X b + C u with u ~ (0, s2 Sigma(rho)), so V = C Sigma C'. With V = L L', the
whitened regression t = L^-1 Y on Z = L^-1 C X has spherical errors, and the penalised estimate minimises

    (1 / 2m) ||t - Z b||^2 + alpha sum_j w_j (l1_ratio |b_j| + (1 - l1_ratio) / 2 b_j^2)

(glmnet's and scikit-learn's parameterisation), over the columns of Z standardised to unit root mean square (so the
penalty treats indicators measured in different units alike) unless ``standardize=False``. Columns with weight 0 (the
constant and deterministic terms by default) are not penalised: they are partialled out first (Frisch-Waugh-Lovell),
so the penalty does not shrink them. The series is then X b + Sigma C' V^-1 (Y - C X b), as with GLS, and meets the
low-frequency values exactly.

Degrees of freedom: the unpenalised columns plus, over the active set, tr(A (A'A + m alpha (1 - l1_ratio) W)^-1 A')
(Zou, Hastie and Tibshirani 2007; the number of non-zero coefficients for the lasso). Criteria: BIC = -2 loglik +
df log m and AIC = -2 loglik + 2 df, with the GLS log likelihood at sigma2 = t'r / m. ``rolling`` scores expanding-
window one-step predictions of the next low-frequency value: fitted on the first k values, the prediction is
C_k X b + V[k, :k] V[:k, :k]^-1 (Y[:k] - C[:k] X b), the best linear predictor of the next total given the earlier
ones. That validates low-frequency prediction, not the high-frequency path, which no criterion on low-frequency data
can (pseudo_disaggregation does, where the high-frequency series is observed).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import linalg

from .errors import SpecificationError

__all__ = ["PenalisedFit", "elastic_net", "penalised_gls", "sparse_td", "tune"]

N_ALPHAS = 50
ALPHA_RATIO = 1e-4  # the smallest alpha on a path, relative to the largest
TOL = 1e-10


def elastic_net(A: np.ndarray, t: np.ndarray, alpha: float, l1_ratio: float, w: np.ndarray, beta0: np.ndarray | None = None,
                max_iter: int = 100_000, tol: float = TOL, gram: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Coordinate descent for (1/2m)||t - A b||^2 + alpha sum w_j (l1 |b_j| + (1 - l1)/2 b_j^2), no intercept: sweeps
    over the active set until it settles, then a full sweep to check no other coefficient enters (glmnet's
    strategy). ``gram``: A'A/m and A't/m, computed once for a path."""
    m, p = A.shape
    b = np.zeros(p) if beta0 is None else beta0.astype(float).copy()
    if p == 0:
        return b
    G, c = gram if gram is not None else (A.T @ A / m, A.T @ t / m)
    l1 = alpha * l1_ratio * w
    l2 = alpha * (1 - l1_ratio) * w
    d = np.diag(G)
    if l1_ratio == 0:  # ridge: closed form
        return np.linalg.solve(G + np.diag(l2), c)
    grad = c - G @ b  # (1/m) A'(t - A b)
    scale = max(float(np.max(np.abs(c))), 1e-300)
    usable = d > 0
    sweeps = 0

    def sweep(js: np.ndarray) -> float:
        delta = 0.0
        for j in js:
            old = b[j]
            z = grad[j] + d[j] * old
            new = np.sign(z) * max(abs(z) - l1[j], 0.0) / (d[j] + l2[j])
            if new != old:
                grad[:] -= G[:, j] * (new - old)
                b[j] = new
                delta = max(delta, abs(new - old) * d[j])
        return delta

    every = np.flatnonzero(usable)
    while sweeps < max_iter:
        sweeps += 1
        if sweep(every) <= tol * scale:
            break
        while sweeps < max_iter:
            active = np.flatnonzero((b != 0) & usable)
            sweeps += 1
            if not len(active) or sweep(active) <= tol * scale:
                break
    return b


def lars_lasso(A: np.ndarray, t: np.ndarray, w: np.ndarray, max_df: int, m: int | None = None) -> list[tuple[float, np.ndarray]]:
    """The exact lasso path of (1/2m)||t - A b||^2 + alpha sum w_j |b_j| (LARS with the lasso modification, Efron,
    Hastie, Johnstone and Tibshirani 2004), as (alpha, b) at each breakpoint from alpha_max down, stopped once
    ``max_df`` coefficients are non-zero or the fit is exact. Between breakpoints b is linear in alpha. ``m``: the
    divisor of the sum of squares (A's rows by default; the original rows for augmented data)."""
    p = A.shape[1]
    m = A.shape[0] if m is None else m
    scale = np.where(w > 0, 1.0 / np.where(w > 0, w, 1.0), 0.0)
    B = A * scale  # the weighted lasso is the plain lasso on A_j / w_j (b~_j = w_j b_j)
    beta = np.zeros(p)
    active: list[int] = []
    corr = B.T @ t
    C = float(np.max(np.abs(corr))) if p else 0.0
    path = [(C / m, beta * scale)]
    eps = 1e-12 * max(C, 1e-300)
    dropped: int | None = None
    for _ in range(8 * max(p, 1)):
        corr = B.T @ (t - B @ beta)
        inactive = [j for j in range(p) if j not in active and scale[j] > 0 and j != dropped]
        if not active:
            j = int(np.argmax(np.abs(corr)))
            active.append(j)
            inactive.remove(j)
        C = float(np.max(np.abs(corr[active])))
        if C <= eps:
            break
        signs = np.sign(corr[active])
        Ba = B[:, active] * signs
        G = Ba.T @ Ba
        try:
            Gi1 = np.linalg.solve(G, np.ones(len(active)))
        except np.linalg.LinAlgError:
            break
        Aa = 1.0 / np.sqrt(float(np.sum(Gi1)))
        wv = Aa * Gi1
        u = Ba @ wv
        a = B.T @ u
        gamma = C / Aa  # to the least-squares fit on the active set
        join = None
        for j in inactive:
            for g in ((C - corr[j]) / (Aa - a[j]) if Aa - a[j] > 1e-15 else np.inf,
                      (C + corr[j]) / (Aa + a[j]) if Aa + a[j] > 1e-15 else np.inf):
                if 1e-15 < g < gamma:
                    gamma, join = g, j
        d = signs * wv
        drop = None
        for i, j in enumerate(active):
            if d[i] != 0:
                g = -beta[j] / d[i]
                if 1e-15 < g < gamma:
                    gamma, join, drop = g, None, j
        beta[active] = beta[active] + gamma * d
        dropped = None
        if drop is not None:
            beta[drop] = 0.0
            active.remove(drop)
            dropped = drop
        elif join is not None:
            active.append(join)
        path.append(((C - gamma * Aa) / m, beta * scale))
        if (join is None and drop is None) or len(active) > max_df:
            break
    return path


def _on_path(path: list[tuple[float, np.ndarray]], alpha: float) -> np.ndarray:
    """The lasso coefficients at ``alpha``, interpolated linearly between the path's breakpoints."""
    if alpha >= path[0][0]:
        return np.zeros_like(path[0][1])
    for (a0, b0), (a1, b1) in zip(path, path[1:], strict=False):
        if a1 <= alpha <= a0:
            f = 0.0 if a0 == a1 else (a0 - alpha) / (a0 - a1)
            return b0 + f * (b1 - b0)
    return path[-1][1]


@dataclass
class PenalisedFit:
    beta: np.ndarray
    y: np.ndarray
    rho: float
    alpha: float
    df: float
    loglike: float
    sigma2: float
    rss: float
    wrss: float
    criterion: float = float("nan")
    path: dict[str, Any] = field(default_factory=dict)


class _Whitened:
    """The whitened regression at one rho, with the unpenalised columns partialled out and the penalised ones
    standardised, ready for a path of alphas."""

    def __init__(self, y_low: np.ndarray, X: np.ndarray, C: np.ndarray, SC: np.ndarray, w: np.ndarray, standardize: bool,
                 rows: slice | np.ndarray | None = None) -> None:
        if rows is not None:
            C, y_low, SC = C[rows], y_low[rows], SC[:, rows]
        self.y_low, self.X, self.C, self.SC = y_low, X, C, SC
        V = C @ SC
        self.V = (V + V.T) / 2
        self.L = linalg.cholesky(self.V, lower=True)
        Z = linalg.solve_triangular(self.L, C @ X, lower=True)
        t = linalg.solve_triangular(self.L, y_low, lower=True)
        self.free = w == 0
        self.pen = ~self.free
        self.Zu, self.Zp, self.t = Z[:, self.free], Z[:, self.pen], t
        if self.Zu.shape[1]:
            self.Qu = np.linalg.pinv(self.Zu)
            Zp_r = self.Zp - self.Zu @ (self.Qu @ self.Zp)
            t_r = t - self.Zu @ (self.Qu @ t)
        else:
            self.Qu = np.zeros((0, len(t)))
            Zp_r, t_r = self.Zp, t
        m = len(t)
        s = np.sqrt(np.mean(Zp_r ** 2, axis=0)) if standardize else np.ones(Zp_r.shape[1])
        s[s <= 1e-12] = np.inf  # a column the unpenalised ones explain: its coefficient is 0
        self.s, self.A, self.tr, self.m, self.w = s, Zp_r / s, t_r, m, w[self.pen]
        self.logdet = 2 * float(np.sum(np.log(np.abs(np.diag(self.L)))))

    def alpha_max(self, l1_ratio: float) -> float:
        if not self.A.shape[1]:
            return 0.0
        grad = np.abs(self.A.T @ self.tr) / self.m
        wpos = np.where(self.w > 0, self.w, np.inf)
        return float(np.max(grad / wpos) / max(l1_ratio, 1e-3))

    def coefficients(self, b_std: np.ndarray) -> np.ndarray:
        beta = np.zeros(len(self.free))
        bp = np.where(np.isfinite(self.s), b_std / self.s, 0.0)
        beta[self.pen] = bp
        if self.free.any():
            beta[self.free] = self.Qu @ (self.t - self.Zp @ bp)
        return beta

    def df(self, b_std: np.ndarray, alpha: float, l1_ratio: float) -> float:
        active = np.flatnonzero(b_std != 0)
        k = float(self.free.sum())
        if not len(active):
            return k
        Aa = self.A[:, active]
        ridge = self.m * alpha * (1 - l1_ratio) * self.w[active]
        H = Aa @ np.linalg.solve(Aa.T @ Aa + np.diag(ridge), Aa.T)
        return k + float(np.trace(H))


def _finish(W: _Whitened, b_std: np.ndarray, alpha: float, l1_ratio: float, rho: float, X: np.ndarray, C: np.ndarray,
            SC: np.ndarray, y_low: np.ndarray) -> PenalisedFit:
    beta = W.coefficients(b_std)
    u = y_low - C @ X @ beta
    Vi_u = linalg.cho_solve((W.L, True), u)
    wrss = float(u @ Vi_u)
    m = len(y_low)
    sigma2 = wrss / m
    loglike = -m / 2 * (np.log(2 * np.pi * max(sigma2, 1e-300)) + 1) - W.logdet / 2
    y = X @ beta + SC @ Vi_u
    return PenalisedFit(beta, y, rho, alpha, W.df(b_std, alpha, l1_ratio), float(loglike), sigma2, float(u @ u), wrss)


def _path(W: _Whitened, l1_ratio: float, alphas: np.ndarray | None) -> list[tuple[float, np.ndarray]]:
    """The fits along a decreasing path of alphas, warm-started, stopped once the fit uses all but two of the
    low-frequency values' degrees of freedom (beyond that the residual variance, and so any criterion, degenerates)."""
    limit = W.m - 2
    if l1_ratio == 1:  # the lasso: LARS, exact, at its breakpoints (or at the alphas asked for)
        lars = lars_lasso(W.A, W.tr, W.w, limit)
        if alphas is None:
            return [(a, b) for a, b in lars if W.df(b, a, 1.0) <= limit or a == lars[0][0]]
        return [(float(a), _on_path(lars, float(a))) for a in alphas]
    if alphas is None and l1_ratio == 0:  # ridge: no alpha zeroes everything; the standardised columns' Gram has a unit
        alphas = np.logspace(2, -6, 2 * N_ALPHAS)  # diagonal, so alpha runs from far above to far below it
    elif alphas is None:
        top = W.alpha_max(l1_ratio)
        alphas = top * np.logspace(0, np.log10(ALPHA_RATIO), N_ALPHAS) if top > 0 else np.array([0.0])
    out = []
    for a in alphas:
        b = _elastic_net_at(W, float(a), l1_ratio)
        if out and W.df(b, float(a), l1_ratio) > limit:
            break
        out.append((float(a), b))
    return out


def _elastic_net_at(W: _Whitened, alpha: float, l1_ratio: float) -> np.ndarray:
    """Elastic net at one alpha as a lasso on augmented data (Zou and Hastie 2005): rows sqrt(m alpha (1 - l1) w_j)
    added below A carry the ridge part, which also makes the problem well conditioned; LARS then solves it exactly."""
    if l1_ratio == 0:
        return elastic_net(W.A, W.tr, alpha, 0.0, W.w)
    p = W.A.shape[1]
    aug = np.vstack([W.A, np.diag(np.sqrt(W.m * alpha * (1 - l1_ratio) * W.w))])
    t = np.concatenate([W.tr, np.zeros(p)])
    lars = lars_lasso(aug, t, W.w, p, m=W.m)
    return _on_path(lars, alpha * l1_ratio)


def _path_all(W: _Whitened, l1_ratio: float, alphas: np.ndarray) -> list[tuple[float, np.ndarray]]:
    """The fits at every one of ``alphas`` (no early stop: a validation scores them all)."""
    if l1_ratio == 1:
        lars = lars_lasso(W.A, W.tr, W.w, W.A.shape[1])
        return [(float(a), _on_path(lars, float(a))) for a in alphas]
    return [(float(a), _elastic_net_at(W, float(a), l1_ratio)) for a in alphas]


def _rolling(y_low: np.ndarray, X: np.ndarray, C: np.ndarray, SC: np.ndarray, w: np.ndarray, standardize: bool,
             l1_ratio: float, alphas: np.ndarray, first: int) -> np.ndarray:
    """Mean squared one-step prediction error of the next low-frequency value, for each alpha, over origins first..m-1."""
    m = len(y_low)
    errors = np.zeros((m - first, len(alphas)))
    for i, k in enumerate(range(first, m)):
        W = _Whitened(y_low, X, C, SC, w, standardize, rows=np.arange(k))
        Vk = C[:k] @ SC[:, :k]
        cross = C[k] @ SC[:, :k]
        fits = dict(_path_all(W, l1_ratio, alphas))
        for j, a in enumerate(alphas):
            beta = W.coefficients(fits[float(a)])
            r = y_low[:k] - C[:k] @ X @ beta
            pred = C[k] @ X @ beta + cross @ np.linalg.solve(Vk, r)
            errors[i, j] = y_low[k] - pred
    return np.mean(errors ** 2, axis=0)


def penalised_gls(y_low: np.ndarray, X: np.ndarray, C: np.ndarray, SC: np.ndarray, rho: float, *, l1_ratio: float,
                  w: np.ndarray, standardize: bool, alpha: float | None, tuning: str) -> PenalisedFit:
    """The penalised fit at one rho: at ``alpha``, or at the alpha on a path that minimises ``tuning`` (bic, aic or
    rolling)."""
    W = _Whitened(y_low, X, C, SC, w, standardize)
    if alpha is not None:
        b = _path_all(W, l1_ratio, np.array([float(alpha)]))[0][1]
        fit = _finish(W, b, float(alpha), l1_ratio, rho, X, C, SC, y_low)
        fit.criterion = _criterion(fit, len(y_low), "bic" if tuning == "rolling" else tuning)
        return fit
    path = _path(W, l1_ratio, None)
    if tuning == "rolling":
        m = len(y_low)
        first = max(W.free.sum() + 2, m // 2)
        if first >= m:
            raise SpecificationError(f"rolling tuning needs more low-frequency values than {m}: use tuning='bic'")
        alphas = np.array([a for a, _ in path])
        mse = _rolling(y_low, X, C, SC, w, standardize, l1_ratio, alphas, int(first))
        j = int(np.argmin(mse))
        fit = _finish(W, path[j][1], path[j][0], l1_ratio, rho, X, C, SC, y_low)
        fit.criterion = float(mse[j])
        fit.path = {"alpha": alphas, "rolling_mse": mse, "origins": m - int(first)}
        return fit
    fits = [_finish(W, b, a, l1_ratio, rho, X, C, SC, y_low) for a, b in path]
    crit = np.array([_criterion(f, len(y_low), tuning) for f in fits])
    j = int(np.argmin(crit))
    best = fits[j]
    best.criterion = float(crit[j])
    best.path = {"alpha": np.array([f.alpha for f in fits]), tuning: crit,
                 "nonzero": np.array([int(np.sum(f.beta[W.pen] != 0)) for f in fits])}
    return best


def _criterion(fit: PenalisedFit, m: int, tuning: str) -> float:
    if tuning == "aic":
        return -2 * fit.loglike + 2 * fit.df
    return -2 * fit.loglike + np.log(m) * fit.df


def tune(fit_at: Callable[[float], PenalisedFit], grid: np.ndarray) -> PenalisedFit:
    """The fit over a grid of rho with the smallest criterion (each rho's own best alpha)."""
    fits = [fit_at(float(r)) for r in grid]
    best = fits[int(np.argmin([f.criterion for f in fits]))]
    best.path = {**best.path, "rho_grid": np.asarray(grid, float), "rho_criterion": np.array([f.criterion for f in fits])}
    return best


# ---------------------------------------------------------------------------------------------------------------------
# the published sparse temporal disaggregation estimator (Mosley, Eckley and Gibberd 2022; DisaggregateTS's spTD)


def _post_lasso_bic(Z: np.ndarray, t: np.ndarray, logdet: float, beta: np.ndarray) -> tuple[float, np.ndarray]:
    """BIC of the least-squares refit on ``beta``'s support: -2 log L + s log m, with log L evaluated at the residual
    variance RSS / (m - s) (the estimator's own form, the support s counted as the degrees of freedom)."""
    m = len(t)
    support = np.flatnonzero(beta != 0)
    refit = np.zeros_like(beta)
    if len(support):
        refit[support] = np.linalg.lstsq(Z[:, support], t, rcond=None)[0]
    s = len(support)
    rss = float(np.sum((t - Z @ refit) ** 2))
    loglike = -(m - s) / 2 - m / 2 * np.log(2 * np.pi / (m - s) * max(rss, 1e-300)) - logdet / 2
    return -2 * loglike + np.log(m) * s, refit


def _sparse_path(Z: np.ndarray, t: np.ndarray, logdet: float, scale: np.ndarray | None = None) -> tuple[float, np.ndarray, float]:
    """The lasso path (on Z times ``scale``, for the adaptive lasso), cut at the first step with more than m/2
    non-zero coefficients (included), each step refitted by least squares on its support; the smallest BIC, its refit
    and the step's alpha."""
    m, p = Z.shape
    Zs = Z if scale is None else Z * scale
    path = lars_lasso(Zs, t, np.ones(p), m // 2)
    best = (np.inf, np.zeros(p), path[0][0])
    for i, (a, b) in enumerate(path):
        coef = b if scale is None else b * scale
        bic, refit = _post_lasso_bic(Z, t, logdet, coef)  # the empty model refits to itself
        if bic < best[0]:
            best = (bic, refit, a)
        if np.sum(coef != 0) > m / 2:
            break
    return best


def sparse_td(y_low: np.ndarray, X: np.ndarray, C: np.ndarray, SC: np.ndarray, rho: float, adaptive: bool) -> PenalisedFit:
    """Sparse temporal disaggregation at one rho: every column penalised, none standardised, the lasso path's steps
    refitted by least squares and the step with the smallest BIC kept (its refit is the estimate). Adaptive: a second
    path on the columns scaled by the first estimate's absolute coefficients (columns it dropped stay out)."""
    V = C @ SC
    V = (V + V.T) / 2
    L = linalg.cholesky(V, lower=True)
    Z = linalg.solve_triangular(L, C @ X, lower=True)
    t = linalg.solve_triangular(L, y_low, lower=True)
    logdet = 2 * float(np.sum(np.log(np.abs(np.diag(L)))))
    bic, beta, alpha = _sparse_path(Z, t, logdet)
    if adaptive:
        bic, beta, alpha = _sparse_path(Z, t, logdet, np.abs(beta))
    u = y_low - C @ X @ beta
    Vi_u = linalg.cho_solve((L, True), u)
    m = len(y_low)
    s = int(np.sum(beta != 0))
    wrss = float(u @ Vi_u)
    sigma2 = wrss / max(m - s, 1)
    loglike = -m / 2 * (np.log(2 * np.pi * wrss / m) + 1) - logdet / 2
    y = X @ beta + SC @ Vi_u
    return PenalisedFit(beta, y, rho, float(alpha), float(s), float(loglike), sigma2, float(u @ u), wrss, float(bic))
