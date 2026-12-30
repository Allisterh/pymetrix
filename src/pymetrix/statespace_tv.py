"""Time-varying linear Gaussian state space, with an exact diffuse start, output masks and a simulation smoother: the
engine behind state-space temporal disaggregation (and mixed-frequency models built on it).

    y[t]   = d[t] + Z[t] a[t] + eps[t],      eps[t] ~ N(0, H[t])
    a[t+1] = c[t] + T[t] a[t] + eta[t],      eta[t] ~ N(0, RQR[t])
    a[0]   = a0 + A delta + e0,              e0 ~ N(0, P0),  delta diffuse (unknown, flat)

Each system array is given once (constant) or with a leading period axis; ``y`` has NaN where unobserved (whole rows
or single series). ``RQR`` is the state disturbance's covariance as it enters the transition (``R Q R'``).

The diffuse part is handled by de Jong's (1991) augmented filter: the filter runs on the known part, carrying the
effect of ``delta`` as extra columns; at the end ``delta`` is estimated by generalised least squares (``S^-1 s``) and
the smoother adds its uncertainty (``G S^-1 G'``). Two likelihoods: ``profile`` (delta at its estimate, as GLS
estimates regression coefficients: a temporal disaggregation's Chow-Lin likelihood) and ``diffuse`` (delta
integrated out, de Jong's diffuse likelihood, which adds ``-1/2 log |S|``; with log(2 pi) counted for every
observation, it is Durbin and Koopman's exact diffuse likelihood as statsmodels computes it). Both are exact; neither
uses a large initial variance. The state smoother is Durbin and Koopman's (2012, section 4.4) backward recursion, applied to the
mean and to the diffuse columns. ``outputs`` (a matrix per period, or constant) selects linear combinations of the
states to return, so that only what is wanted is kept: their smoothed means, variances and (``cross=True``) their
covariances across periods. The simulation smoother is Durbin and Koopman's (2002) mean-corrected one, with
``delta`` drawn from its distribution given the data first.

Private: public through ``TemporalDisaggregation(engine='state-space')``. ``disaggregation_system`` builds the
Chow-Lin and Fernandez templates, whose estimates equal the GLS engine's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import linalg

from ._conditional import _factor
from .errors import SpecificationError

__all__ = ["Smoothed", "TimeVaryingSystem", "disaggregation_data", "disaggregation_outputs", "disaggregation_system"]

_LOG2PI = float(np.log(2 * np.pi))


def _per_period(x: Any, n: int, shape: tuple[int, ...], name: str) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.shape == shape:
        return np.broadcast_to(a, (n, *shape))
    if a.shape == (n, *shape):
        return a
    raise SpecificationError(f"{name} is {shape} or ({n}, {', '.join(map(str, shape))}), not {a.shape}")


@dataclass(frozen=True, eq=False)
class _Pass:
    """The augmented filter's output: per period, the predicted mean block (state by 1 + q: the mean, then the diffuse
    columns), its variance, the observed series, the innovations block, F's Cholesky factor, the gain; and S, s, the
    profile terms (sum log |F|, the innovations' quadratic form) and the number of observations."""

    M: np.ndarray
    P: np.ndarray
    seen: list[np.ndarray]
    E: list[np.ndarray]
    L: list[np.ndarray]
    K: list[np.ndarray]
    S: np.ndarray
    s: np.ndarray
    logdet: float
    quad: float
    nobs: int


@dataclass(frozen=True, eq=False)
class Smoothed:
    """Smoothed outputs: ``mean`` (periods by outputs), ``var`` (periods by outputs by outputs), ``cov`` (with
    ``cross=True``: every output in every period against every other, stacked period by period; else None), ``delta``
    and ``delta_cov`` (the diffuse part's estimate and covariance), ``loglike`` (as asked), ``nobs``, ``wrss`` (the
    innovations' quadratic form at delta's estimate: the GLS-weighted residual sum of squares) and ``logdet`` (the sum
    of the innovation variances' log determinants)."""

    mean: np.ndarray
    var: np.ndarray
    cov: np.ndarray | None
    delta: np.ndarray
    delta_cov: np.ndarray
    loglike: float
    nobs: int
    wrss: float
    logdet: float


@dataclass(frozen=True, eq=False)
class TimeVaryingSystem:
    """A time-varying state-space system over ``n`` periods (see the module docstring). ``A``: the state's loading on
    the diffuse ``delta`` (states by q; zero columns for none)."""

    d: np.ndarray
    Z: np.ndarray
    H: np.ndarray
    c: np.ndarray
    T: np.ndarray
    RQR: np.ndarray
    a0: np.ndarray
    P0: np.ndarray
    A: np.ndarray
    n: int

    @classmethod
    def build(cls, n: int, *, Z: Any, T: Any, RQR: Any, d: Any = None, H: Any = None, c: Any = None, a0: Any = None,
              P0: Any = None, A: Any = None) -> TimeVaryingSystem:
        """The system from its arrays, each constant or by period (a leading axis of ``n``)."""
        Z = np.asarray(Z, dtype=float)
        p, m = Z.shape[-2:]
        a0 = np.zeros(m) if a0 is None else np.asarray(a0, dtype=float).ravel()
        P0 = np.zeros((m, m)) if P0 is None else np.asarray(P0, dtype=float)
        A = np.zeros((m, 0)) if A is None else np.asarray(A, dtype=float).reshape(m, -1)
        return cls(_per_period(np.zeros(p) if d is None else d, n, (p,), "d"), _per_period(Z, n, (p, m), "Z"),
                   _per_period(np.zeros((p, p)) if H is None else H, n, (p, p), "H"),
                   _per_period(np.zeros(m) if c is None else c, n, (m,), "c"), _per_period(T, n, (m, m), "T"),
                   _per_period(RQR, n, (m, m), "RQR"), a0, P0, A, n)

    @property
    def shape(self) -> tuple[int, int, int]:
        """Observables, states, diffuse elements."""
        return self.Z.shape[1], self.Z.shape[2], self.A.shape[1]

    def _y(self, y: Any) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        if y.shape != (self.n, self.shape[0]):
            raise SpecificationError(f"the data are {self.n} periods by {self.shape[0]} series, not {y.shape}")
        return y

    def _filter(self, y: np.ndarray, sims: np.ndarray | None = None) -> _Pass:
        """The augmented filter. ``sims``: more data sets (sets by periods by series) with the same missing values,
        filtered alongside as extra columns (the gains do not depend on the data): the simulation smoother's."""
        p, m, q = self.shape
        n = self.n
        R = 0 if sims is None else sims.shape[0]
        M = np.empty((n, m, 1 + R + q))
        Pp = np.empty((n, m, m))
        seen_l, E_l, L_l, K_l = [], [], [], []
        S, s = np.zeros((q, q)), np.zeros(q)
        logdet = quad = 0.0
        nobs = 0
        mean = np.column_stack([self.a0, np.repeat(self.a0[:, None], R, axis=1), self.A])
        P = self.P0.copy()
        for t in range(n):
            M[t], Pp[t] = mean, P
            seen = np.flatnonzero(~np.isnan(y[t]))
            seen_l.append(seen)
            if seen.size:
                Zt = self.Z[t][seen]
                Ft = Zt @ P @ Zt.T + self.H[t][np.ix_(seen, seen)]
                Ft = (Ft + Ft.T) / 2
                try:
                    Lc = np.linalg.cholesky(Ft)
                except np.linalg.LinAlgError:
                    raise SpecificationError(f"the innovation variance is not positive definite in period {t}: an observation "
                                             "the model already pins down exactly, or one with no variance at all") from None
                lead = y[t, seen] - self.d[t][seen]
                data = lead[:, None] if sims is None else np.column_stack([lead, (sims[:, t][:, seen] - self.d[t][seen]).T])
                Et = np.column_stack([data, np.zeros((seen.size, q))]) - Zt @ mean  # innovations: the data's, then -Z A
                W = np.linalg.solve(Lc, Et)  # L^-1 E
                PZ = P @ Zt.T
                Kt = linalg.cho_solve((Lc, True), PZ.T).T  # P Z' F^-1
                mean = mean + Kt @ Et
                P = P - Kt @ PZ.T
                P = (P + P.T) / 2
                logdet += 2 * float(np.sum(np.log(np.diag(Lc))))
                quad += float(W[:, 0] @ W[:, 0])
                if q:
                    Wd = -W[:, 1 + R :]  # L^-1 V, V = Z A
                    S += Wd.T @ Wd
                    s += Wd.T @ W[:, 0]
                nobs += seen.size
                E_l.append(Et)
                L_l.append(Lc)
                K_l.append(Kt)
            else:
                E_l.append(np.zeros((0, 1 + R + q)))
                L_l.append(np.zeros((0, 0)))
                K_l.append(np.zeros((m, 0)))
            mean = self.T[t] @ mean
            mean[:, : 1 + R] += self.c[t][:, None]
            P = self.T[t] @ P @ self.T[t].T + self.RQR[t]
        return _Pass(M, Pp, seen_l, E_l, L_l, K_l, S, s, logdet, quad, nobs)

    def _delta(self, f: _Pass) -> tuple[np.ndarray, np.ndarray]:
        q = self.shape[2]
        if not q:
            return np.zeros(0), np.zeros((0, 0))
        try:
            cf = linalg.cho_factor(f.S)
        except linalg.LinAlgError:
            raise SpecificationError("the data do not pin down the diffuse part (its information matrix is singular): too few "
                                     "observations, or regressors that are collinear once aggregated") from None
        return linalg.cho_solve(cf, f.s), linalg.cho_solve(cf, np.eye(q))

    def loglike(self, y: Any, kind: str = "profile") -> float:
        """The log likelihood: ``profile`` (delta at its GLS estimate) or ``diffuse`` (delta integrated out with a flat
        prior: de Jong's diffuse likelihood)."""
        f = self._filter(self._y(y))
        return self._loglike(f, kind)

    def _loglike(self, f: _Pass, kind: str) -> float:
        if kind not in ("profile", "diffuse"):
            raise SpecificationError(f"kind is 'profile' or 'diffuse', not {kind!r}")
        delta, _ = self._delta(f)
        q = self.shape[2]
        quad = f.quad - (float(f.s @ delta) if q else 0.0)
        ll = -0.5 * (f.nobs * _LOG2PI + f.logdet + quad)
        if kind == "diffuse" and q:
            ll -= 0.5 * float(np.linalg.slogdet(f.S)[1])  # with log(2 pi) for every observation, as statsmodels counts
        return ll

    def generalised_rss(self, y: Any) -> tuple[float, int]:
        """The innovations' quadratic form at delta's estimate (the GLS-weighted residual sum of squares) and the number
        of observations: with every variance scaled by sigma^2, its estimate is this over the observations."""
        f = self._filter(self._y(y))
        delta, _ = self._delta(f)
        return f.quad - (float(f.s @ delta) if self.shape[2] else 0.0), f.nobs

    def profile_terms(self, y: Any) -> tuple[float, float, int]:
        """The terms of the likelihood concentrated over delta and a common scale: the innovations' quadratic form at
        delta's estimate, the sum of the innovation variances' log determinants, and the number of observations. With
        every variance scaled by sigma^2, the concentrated log likelihood is
        -n/2 (log(2 pi wrss/n) + 1) - logdet/2 (a filter pass only, no smoother)."""
        y = self._y(y)
        if self._diagonal_H:
            quad, logdet, nobs, S, s = self._univariate(y)
            f = _Pass(np.zeros(0), np.zeros(0), [], [], [], [], S, s, logdet, quad, nobs)
        else:
            f = self._filter(y)
        delta, _ = self._delta(f)
        return f.quad - (float(f.s @ delta) if self.shape[2] else 0.0), f.logdet, f.nobs

    @property
    def _diagonal_H(self) -> bool:
        H = self.H
        return bool(np.all(H == np.einsum("tij,ij->tij", H, np.eye(H.shape[1]))))

    def _univariate(self, y: np.ndarray) -> tuple[float, float, int, np.ndarray, np.ndarray]:
        """The augmented filter's likelihood terms with the observations taken one at a time (exact when H is
        diagonal: Durbin and Koopman 2012, section 6.4): scalar innovation variances, no factorisations."""
        p, m, q = self.shape
        mean = np.column_stack([self.a0, self.A])
        P = self.P0.copy()
        S, s = np.zeros((q, q)), np.zeros(q)
        quad = logdet = 0.0
        nobs = 0
        observed = ~np.isnan(y)
        lead = np.zeros(1 + q)
        for t in range(self.n):
            Zt, Ht, dt = self.Z[t], self.H[t], self.d[t]
            for i in np.flatnonzero(observed[t]):
                z = Zt[i]
                Pz = P @ z
                f = float(z @ Pz) + Ht[i, i]
                if not f > 0:
                    raise SpecificationError(f"the innovation variance is not positive in period {t}: an observation the "
                                             "model already pins down exactly, or one with no variance at all")
                lead[0] = y[t, i] - dt[i]
                v = lead - z @ mean
                k = Pz / f
                mean += k[:, None] * v  # np.outer's products, without its overhead in this inner loop
                P -= k[:, None] * Pz
                logdet += np.log(f)
                quad += v[0] * v[0] / f
                if q:
                    vd = v[1:]
                    S += vd[:, None] * vd / f
                    s -= vd * v[0] / f
                nobs += 1
            Tt = self.T[t]
            mean = Tt @ mean
            mean[:, 0] += self.c[t]
            P = Tt @ P @ Tt.T + self.RQR[t]
        return quad, logdet, nobs, S, s

    def _outputs(self, outputs: Any) -> np.ndarray:
        m = self.shape[1]
        if outputs is None:
            return np.broadcast_to(np.eye(m), (self.n, m, m))
        W = np.asarray(outputs, dtype=float)
        if W.ndim == 1:
            W = W[None, :]
        return _per_period(W, self.n, (W.shape[-2], m), "outputs")

    def smooth(self, y: Any, outputs: Any = None, *, cross: bool = False, kind: str = "profile") -> Smoothed:
        """The smoothed outputs (``outputs``: a matrix per period or one for all, rows the combinations of states to
        keep; None: every state) given the data, their variances and, with ``cross``, their covariances across
        periods; delta's estimate and covariance; the log likelihood (``kind``)."""
        y = self._y(y)
        f = self._filter(y)
        delta, delta_cov = self._delta(f)
        W = self._outputs(outputs)
        n, (_, m, q) = self.n, self.shape
        o = W.shape[1]
        r = np.zeros((m, 1 + q))  # r_{t} for the mean and the diffuse columns
        N = np.zeros((m, m))
        mean = np.empty((n, o))
        var = np.empty((n, o, o))
        G = np.empty((n, m, q))
        Ls: list[np.ndarray] = [np.zeros(0)] * n  # L_t = T_t (I - K_t Z_t), kept for the cross-period covariances
        Ns: list[np.ndarray] = [np.zeros(0)] * n
        for t in range(n - 1, -1, -1):
            seen = f.seen[t]
            Tt = self.T[t]
            if seen.size:
                Zt = self.Z[t][seen]
                Lt = Tt @ (np.eye(m) - f.K[t] @ Zt)
                Finv_E = linalg.cho_solve((f.L[t], True), f.E[t])
                Finv_Z = linalg.cho_solve((f.L[t], True), Zt)
                r = Zt.T @ Finv_E + Lt.T @ r
                N = Zt.T @ Finv_Z + Lt.T @ N @ Lt
            else:
                Lt = Tt
                r = Tt.T @ r
                N = Tt.T @ N @ Tt
            N = (N + N.T) / 2
            Ls[t], Ns[t] = Lt, N.copy()
            Pt = f.P[t]
            block = f.M[t] + Pt @ r  # smoothed: the mean column, then the diffuse columns G_t
            G[t] = block[:, 1:]
            state = block[:, 0] + (G[t] @ delta if q else 0.0)
            V = Pt - Pt @ N @ Pt + (G[t] @ delta_cov @ G[t].T if q else 0.0)
            mean[t] = W[t] @ state
            var[t] = W[t] @ V @ W[t].T
        cov = self._cross(f, W, Ls, Ns, G, delta_cov) if cross else None
        wrss = f.quad - (float(f.s @ delta) if q else 0.0)
        return Smoothed(mean, var, cov, delta, delta_cov, self._loglike(f, kind), f.nobs, wrss, f.logdet)

    def _cross(self, f: _Pass, W: np.ndarray, Ls: list[np.ndarray], Ns: list[np.ndarray], G: np.ndarray,
               delta_cov: np.ndarray) -> np.ndarray:
        """Cov(w_t, w_j | y) for every pair of periods (Durbin and Koopman 2012, section 4.7: for j > t,
        P_t L_t' ... L_{j-1}' (I - N_{j-1} P_j)), plus the diffuse part's G_t S^-1 G_j'."""
        n, (_, m, q) = self.n, self.shape
        o = W.shape[1]
        out = np.zeros((n * o, n * o))
        for t in range(n):
            Pt = f.P[t]
            Nprev_t = Ns[t]  # N_{t-1} in Durbin and Koopman's count: the N after processing period t
            Vt = Pt - Pt @ Nprev_t @ Pt
            out[t * o : (t + 1) * o, t * o : (t + 1) * o] = W[t] @ Vt @ W[t].T
            chain = Pt  # P_t L_t' L_{t+1}' ...
            for j in range(t + 1, n):
                chain = chain @ Ls[j - 1].T
                C = chain @ (np.eye(m) - Ns[j] @ f.P[j])
                block = W[t] @ C @ W[j].T
                out[t * o : (t + 1) * o, j * o : (j + 1) * o] = block
                out[j * o : (j + 1) * o, t * o : (t + 1) * o] = block.T
        if q:
            Gw = np.concatenate([W[t] @ G[t] for t in range(n)], axis=0)
            out += Gw @ delta_cov @ Gw.T
        return (out + out.T) / 2

    def simulate(self, draws: int, rng: np.random.Generator, delta: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """``draws`` unconditional draws of the states (draws by periods by states) and observations, with the diffuse
        part at ``delta`` (zero by default; one for all draws, or draws by q)."""
        n, (p, m, q) = self.n, self.shape
        dl = np.zeros(q) if delta is None else np.asarray(delta, dtype=float)
        start = self.a0 + dl @ self.A.T

        F0 = _factor(self.P0)
        a = start + rng.standard_normal((draws, m)) @ F0.T
        states = np.empty((draws, n, m))
        obs = np.empty((draws, n, p))
        for t in range(n):
            states[:, t] = a
            Fh = _factor(self.H[t])
            obs[:, t] = self.d[t] + a @ self.Z[t].T + rng.standard_normal((draws, p)) @ Fh.T
            Fq = _factor(self.RQR[t])
            a = self.c[t] + a @ self.T[t].T + rng.standard_normal((draws, m)) @ Fq.T
        return states, obs

    def simulation_smoother(self, y: Any, draws: int, rng: np.random.Generator, outputs: Any = None,
                            draw_delta: bool = True) -> np.ndarray:
        """``draws`` draws of the outputs (draws by periods by outputs) from their distribution given the data (Durbin
        and Koopman's 2002 mean-corrected simulation smoother): delta drawn from N(its estimate, S^-1) first
        (``draw_delta``; else held at its estimate), the states and observations simulated given it, and each draw
        moved by the smoothed difference between the data and its simulated observations."""
        y = self._y(y)
        f = self._filter(y)
        delta, delta_cov = self._delta(f)
        W = self._outputs(outputs)
        q = self.shape[2]
        out = np.empty((draws, self.n, W.shape[1]))

        Fd = _factor(delta_cov) if q else np.zeros((0, 0))
        mask = np.isnan(y)
        dl = delta + (rng.standard_normal((draws, q)) @ Fd.T if (q and draw_delta) else np.zeros((draws, q)))
        states, obs = self.simulate(draws, rng, dl)
        # E[a | y, delta] = base + G delta, and G does not depend on the data, so with the same delta for a draw and its
        # simulated data, a+ - E[a+ | y+] + E[a | y] needs only the smoothed means with delta at zero
        means = self._smooth_mean(y, np.where(mask, np.nan, obs))
        draw = states - np.moveaxis(means[..., 1:], -1, 0) + means[None, ..., 0]
        out[:] = np.einsum("tom,dtm->dto", W, draw)
        return out

    def _smooth_mean(self, y: np.ndarray, sims: np.ndarray) -> np.ndarray:
        """Smoothed state means with the diffuse part at zero, E[a | y, delta] less G delta, for the data and each
        simulated set (periods by states by 1 + sets)."""
        f = self._filter(y, sims)
        n, (_, m, q) = self.n, self.shape
        R = sims.shape[0]
        r = np.zeros((m, 1 + R + q))  # the diffuse columns ride along; only the data's are kept
        base = np.empty((n, m, 1 + R))
        for t in range(n - 1, -1, -1):
            seen = f.seen[t]
            if seen.size:
                Zt = self.Z[t][seen]
                Lt = self.T[t] @ (np.eye(m) - f.K[t] @ Zt)
                r = Zt.T @ linalg.cho_solve((f.L[t], True), f.E[t]) + Lt.T @ r
            else:
                r = self.T[t].T @ r
            base[t] = f.M[t][:, : 1 + R] + f.P[t] @ r[:, : 1 + R]
        return base


def _spans(C: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For an aggregation matrix whose rows weight contiguous, non-overlapping spans: each period's weight, whether it
    starts a span (the cumulator restarts), and the period each row is observed in (its span's last)."""
    n = C.shape[1]
    w, start, end = np.zeros(n), np.zeros(n, bool), []
    taken = np.zeros(n, bool)
    for i, row in enumerate(C):
        where = np.flatnonzero(row)
        if not where.size:
            raise SpecificationError(f"row {i} of the aggregation matrix weights no period")
        a, b = int(where[0]), int(where[-1])
        if taken[a : b + 1].any():
            raise SpecificationError("the state-space form needs an aggregation matrix whose rows cover separate spans: two "
                                     "rows share periods (use the GLS engine for overlapping constraints)")
        taken[a : b + 1] = True
        w[a : b + 1] = row[a : b + 1]
        start[a] = True
        end.append(b)
    return w, start, np.asarray(end)


def disaggregation_system(X: Any, C: Any, method: str, rho: float = 0.0) -> TimeVaryingSystem:
    """The state-space form of Chow-Lin (``method='chow-lin'``, an AR(1) residual started from its stationary
    distribution) or Fernandez (a random walk started at zero) with indicators ``X`` (periods by terms) and aggregation
    matrix ``C`` (Proietti 2006): the state is the residual, the coefficients (constant: diffuse) and a cumulator,
    which adds each period's weighted value to the span's running total and restarts with the next span; the
    low-frequency value is the cumulator at the span's last period, observed without error. Unit innovation variance:
    the profile likelihood's quadratic form over the observations estimates sigma^2."""
    X = np.asarray(X, dtype=float)
    C = np.asarray(C, dtype=float)
    n, k = X.shape
    if C.shape[1] != n:
        raise SpecificationError(f"the aggregation matrix has {C.shape[1]} columns for {n} periods")
    if method == "chow-lin":
        if not -1 < rho < 1:
            raise SpecificationError(f"Chow-Lin's rho is between -1 and 1, not {rho!r}")
        phi, v0 = float(rho), 1 / (1 - rho * rho)
    elif method == "fernandez":
        phi, v0 = 1.0, 1.0
    else:
        raise SpecificationError(f"the state-space templates are chow-lin and fernandez, not {method!r}")
    w, start, _ = _spans(C)
    m = k + 2  # residual, coefficients, cumulator
    Ts = np.eye(k + 1)
    Ts[0, 0] = phi
    Qs = np.zeros((k + 1, k + 1))
    Qs[0, 0] = 1.0
    z = np.column_stack([np.ones(n), X])  # y_t = z_t s_t
    T = np.zeros((n, m, m))
    RQR = np.zeros((n, m, m))
    for t in range(n):  # the transition from t to t + 1 (the last one is not used)
        u = t + 1 if t + 1 < n else t
        g = w[u] * z[u]
        T[t, : k + 1, : k + 1] = Ts
        T[t, -1, : k + 1] = g @ Ts
        T[t, -1, -1] = 0.0 if start[u] else 1.0
        Q = np.zeros((m, m))
        Q[: k + 1, : k + 1] = Qs
        Q[-1, : k + 1] = Q[: k + 1, -1] = g @ Qs
        Q[-1, -1] = g @ Qs @ g
        RQR[t] = Q
    Z = np.zeros((1, m))
    Z[0, -1] = 1.0
    A = np.zeros((m, k))
    A[1 : k + 1] = np.eye(k)
    A[-1] = w[0] * X[0]
    P0 = np.zeros((m, m))
    P0[0, 0] = v0
    P0[0, -1] = P0[-1, 0] = w[0] * v0
    P0[-1, -1] = w[0] ** 2 * v0
    return TimeVaryingSystem.build(n, Z=Z, T=T, RQR=RQR, P0=P0, A=A)


def disaggregation_data(C: Any, y_low: Any) -> np.ndarray:
    """The low-frequency values on the high-frequency calendar: each at its span's last period, NaN elsewhere."""
    C = np.asarray(C, dtype=float)
    _, _, end = _spans(C)
    y = np.full(C.shape[1], np.nan)
    y[end] = np.asarray(y_low, dtype=float)
    return y


def disaggregation_outputs(X: Any) -> np.ndarray:
    """The output matrix per period that returns the high-frequency series, X_t b + u_t."""
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    W = np.zeros((n, 1, k + 2))
    W[:, 0, 0] = 1.0
    W[:, 0, 1 : k + 1] = X
    return W
