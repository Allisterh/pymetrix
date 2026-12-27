"""A mixed-frequency Bayesian VAR (Schorfheide and Song 2015): a monthly VAR in which the quarterly variables are
monthly series nobody observes, tied to the quarterly figures by an aggregation constraint, estimated by Gibbs sampling.

    mf = MixedFrequencyBVAR(monthly=["gr", "pmi"], quarterly=["gy"], lags=3, prior=Minnesota(own_mean=0)).fit(q, m)
    mf.nowcast()                 # the posterior predictive mean of each quarter after the last GDP figure
    mf.nowcast_density()         # with its standard deviation and a 90% interval (from the draws)
    mf.predictive_draws("gy")    # the draws themselves, quarter by quarter
    mf.monthly("gy")             # the monthly GDP growth the model infers (posterior mean and 90% band)

**The model.** z_t = c + A_1 z_(t-1) + ... + A_p z_(t-p) + e_t, e_t ~ N(0, Sigma), where z_t holds the monthly
variables and a monthly version of each quarterly variable. A quarterly figure is the average of its months:
``aggregation="mean"``, y_q = (z_t + z_(t-1) + z_(t-2)) / 3 for the quarter's three months (levels, or rates such
as unemployment), or ``aggregation="growth"``, y_q = (z_t + 2 z_(t-1) + 3 z_(t-2) + 2 z_(t-3) + z_(t-4)) / 9, Mariano and
Murasawa's weights for growth rates (the monthly series in the quarterly series' units). The monthly variables are
observed without error where they have data; their missing months (the ragged edge) and every month of the
quarterly variables are unknown.

**The prior** is the Minnesota prior in its conjugate normal-inverse-Wishart form, as ``VAR(...).fit(method=Bayes(
prior=Minnesota(...)))`` uses (``pymetrix.bvar``): fixed hyperparameters, or with ``optimize=True`` chosen by the
marginal likelihood (Giannone, Lenza and Primiceri 2015) of the monthly data completed by the burn-in draws' mean, then
kept fixed. The months before the first p are given a loose normal prior around the data's means.

**The sampler.** Each sweep draws (B, Sigma) from their conjugate posterior given the completed monthly data, then
every unknown month at once from its distribution given the data, the parameters and the aggregation constraints: the
VAR makes the monthly path jointly normal with a banded precision matrix, so the draw is a precision-based simulation
smoother (Chan and Jeliazkov 2009; it draws from the same distribution as the Kalman filter's simulation smoother of
Durbin and Koopman), and the constraints are imposed exactly by conditioning the draw on them (each draw's months
average to the quarterly figures to rounding error). Months after the data, through the quarter to nowcast, are
drawn the same way, so the nowcast's draws are posterior predictive draws.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from scipy import linalg, sparse

from pymetrix._lazy import stats

from ._api import api, renamed_arguments, renamed_call
from ._random import generator as make_rng
from .bvar import Minnesota, _niw, _prior, _Setup
from .errors import DataError, SpecificationError
from .output import Table
from typing import ClassVar
from ._positional import positional

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["FittedMixedFrequencyBVAR", "MixedFrequencyBVAR", "MixedFrequencyBVARError", "SteadyStatePrior", "aggregation_weights"]

AGGREGATIONS = ("mean", "sum", "growth")
_HIGH = {"M": "month", "Q": "quarter"}  # the frequencies the VAR runs at
_LOW = {"Q": "quarter", "Y": "year", "A": "year"}  # and those of the low-frequency figures


def aggregation_weights(aggregation: str, k: int) -> np.ndarray:
    """The weights, lag 0 first, that make a low-frequency figure from the last high-frequency periods: ``mean`` (the
    k periods averaged), ``sum`` (added: flows such as annual GDP from quarterly), ``growth`` (Mariano and Murasawa's
    triangle 1, 2, ..., k, ..., 2, 1 over 2k - 1 periods, divided by k^2: the low-frequency growth of an average level
    from high-frequency growth rates, both in the same units, such as annualised rates)."""
    if aggregation == "mean":
        return np.full(k, 1.0 / k)
    if aggregation == "sum":
        return np.ones(k)
    if aggregation == "growth":
        return np.concatenate([np.arange(1, k + 1), np.arange(k - 1, 0, -1)]).astype(float) / k**2
    raise SpecificationError(f"aggregation is one of {', '.join(AGGREGATIONS)}, not {aggregation!r}")


def _code(freqstr: str) -> str:
    """'M', 'Q' or 'Y' from a pandas frequency string ('Q-DEC', 'Y-DEC', 'A-DEC', 'M', 'ME')."""
    head = freqstr.split("-")[0].upper()
    return {"A": "Y", "AS": "Y", "YS": "Y", "QS": "Q", "MS": "M", "ME": "M", "QE": "Q", "YE": "Y"}.get(head, head)


class MixedFrequencyBVARError(DataError):  # so a PyMetrixError and a ValueError, as before
    """A mixed-frequency BVAR that cannot be estimated as asked (no common sample, a variable in neither dataset)."""


@dataclass(frozen=True, eq=False)
class _Panel:
    """The high-frequency panel (months, or quarters): values (T, K) with NaN where unknown, and the aggregation
    constraints."""

    index: pd.PeriodIndex  # months (or quarters)
    values: np.ndarray  # (T, K): monthly variables, then the quarterly variables' months (all NaN)
    names: tuple[str, ...]
    rows: np.ndarray  # constraints: for each, the flat positions (t * K + k) and weights
    positions: list[np.ndarray]
    weights: list[np.ndarray]
    targets: np.ndarray  # the quarterly figures
    quarters: dict[str, pd.PeriodIndex]  # quarters to nowcast, by quarterly variable
    high: str = "M"  # the frequencies: of the VAR (months, or quarters) and of the figures (quarters, or years)
    low: str = "Q"
    w: Any = None  # the aggregation's weights, lag 0 first


def _panel(spec: MixedFrequencyBVAR, low: Dataset | None, high: Dataset, through: Any) -> _Panel:
    monthly, quarterly = list(spec.monthly), list(spec.quarterly)
    missing = [n for n in monthly if n not in high.names] + [n for n in quarterly if low is None or n not in low.names]
    if missing:
        raise MixedFrequencyBVARError(f"{', '.join(missing)} not in the data (monthly series in the monthly data, quarterly in the quarterly)")
    from .data.sample import active_frame, history_frame
    from .nowcast import historical

    low, high, _ = historical(low, high, quarterly, through)  # a historical sample: the months through the quarter after it

    m = active_frame(high, monthly).astype(float)  # each dataset's active sample, as if trimmed to it
    history, begins = history_frame(high, monthly)  # the same, with the months before the sample's start kept
    mindex = pd.PeriodIndex(m.index)
    hf = _code(mindex.freqstr)
    if hf not in _HIGH:
        raise MixedFrequencyBVARError(f"the high-frequency data are by {mindex.freqstr}: give monthly data (or quarterly, "
                                      "with annual low-frequency data)")
    unit = _HIGH[hf]
    complete = m.notna().all(axis=1).to_numpy()
    if not complete.any():
        empty = [c for c in monthly if not m[c].notna().any()]
        raise MixedFrequencyBVARError(f"no {unit} in which every high-frequency series is observed"
                                      + (f": {', '.join(empty)} has no values in the sample" if empty else ""))
    start = mindex[np.flatnonzero(complete)[0]]
    last = max(m[c].last_valid_index() for c in monthly)
    q = None
    lf = "Q" if hf == "M" else "Y"
    if quarterly:
        q = active_frame(low, quarterly).astype(float)
        qindex = pd.PeriodIndex(q.index)
        lf = _code(qindex.freqstr)
        if lf not in _LOW or lf == hf or (hf, lf) not in (("M", "Q"), ("M", "Y"), ("Q", "Y")):
            raise MixedFrequencyBVARError(f"the low-frequency data are by {qindex.freqstr} and the high-frequency by "
                                          f"{mindex.freqstr}: give months with quarters or years, or quarters with years")
        observed = q.notna().all(axis=1).to_numpy()
        if not observed.any():
            empty = [c for c in quarterly if not q[c].notna().any()]
            raise MixedFrequencyBVARError(f"no {_LOW[lf]} in which every low-frequency series is observed"
                                          + (f": {', '.join(empty)} has no values in the sample" if empty else ""))
        first_q = qindex[np.flatnonzero(observed)[0]]
        start = max(start, first_q.asfreq(hf, "s"))
        own = start.asfreq(lf)
        start = own.asfreq(hf, "s") if own.asfreq(hf, "s") == start else (own + 1).asfreq(hf, "s")
    end = last
    if through is not None:
        end = max(end, pd.Period(str(through), freq=lf).asfreq(hf, "e"))
    elif quarterly:
        end = max(end, last.asfreq(lf).asfreq(hf, "e"))  # through the low-frequency period of the latest month
    index = pd.period_range(start, end, freq=hf)
    if len(index) < spec.lags + 12:
        raise MixedFrequencyBVARError(f"only {len(index)} {unit}s in the common sample")
    if begins is not None:
        # lag history: the VAR's first equation is for the sample's first month (``start``), its lags the p months
        # before it, from the data before the sample where there are any (as Bridge keeps them); without such months
        # the first p months of the sample are the initial conditions, as before
        earliest = pd.PeriodIndex(history.index)[0]
        lead = max(start - int(spec.lags), earliest)
        if lead < begins:
            index = pd.period_range(lead, end, freq=hf)
    K = len(monthly) + len(quarterly)
    values = np.full((len(index), K), np.nan)
    values[:, : len(monthly)] = (history.astype(float) if begins is not None else m).reindex(index).to_numpy()
    k_ratio = len(pd.period_range(index[-1].asfreq(lf).asfreq(hf, "s"), index[-1].asfreq(lf).asfreq(hf, "e"), freq=hf))
    w = aggregation_weights(spec.aggregation, k_ratio)
    positions, weights, targets, quarters = [], [], [], {}
    month_of = {p: i for i, p in enumerate(index)}
    for j, name in enumerate(quarterly):
        k = len(monthly) + j
        series = q[name]
        known = series.dropna()
        known = known[(known.index >= index[0].asfreq(lf)) & (known.index <= index[-1].asfreq(lf))]
        for period, value in known.items():
            t = month_of[period.asfreq(hf, "e")]
            if t - (len(w) - 1) < 0:
                continue  # the window starts before the sample
            positions.append(np.array([(t - lag) * K + k for lag in range(len(w))]))
            weights.append(w)
            targets.append(float(value))
        after = series.last_valid_index()
        first = (after + 1) if after is not None else index[0].asfreq(lf)
        quarters[name] = pd.period_range(max(first, index[0].asfreq(lf)), index[-1].asfreq(lf), freq=lf)
    return _Panel(index, values, tuple(monthly + quarterly), np.arange(len(targets)), positions, weights,
                  np.asarray(targets), quarters, hf, lf, w)


def _lagged(Z: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Y (T - p, K) and X = [1, z_(t-1), ..., z_(t-p)] (lag-major, as pymetrix.var)."""
    T = len(Z)
    X = np.column_stack([np.ones(T - p)] + [Z[p - l : T - l] for l in range(1, p + 1)])
    return Z[p:], X


def _scales(Z: np.ndarray, p: int, lags: int) -> np.ndarray:
    """Residual variances of each variable's AR(lags) with a constant, on the VAR's sample (as pymetrix.bvar)."""
    Y, X = _lagged(Z, p)
    K = Z.shape[1]
    out = np.empty(K)
    for j in range(K):
        W = np.column_stack([np.ones(len(Y))] + [X[:, 1 + l * K + j] for l in range(lags)])
        u = Y[:, j] - W @ np.linalg.lstsq(W, Y[:, j], rcond=None)[0]
        out[j] = u @ u / (len(Y) - W.shape[1])
    return out


def _setup(Z: np.ndarray, p: int, prior: Minnesota, K: int, psi: np.ndarray | None = None,
           ybar: np.ndarray | None = None) -> _Setup:
    """The regression on the completed panel; ``ybar`` (the dummy-observation priors' presample means) held fixed
    across sweeps when given, so the prior does not move with the drawn months."""
    Y, X = _lagged(Z, p)
    mean = np.full(K, float(prior.own_mean)) if not isinstance(prior.own_mean, dict) else None
    if mean is None:
        raise SpecificationError("own_mean is one number for a mixed-frequency BVAR")
    if ybar is None:
        ybar = X[0, 1 : 1 + K * p].reshape(p, K).mean(axis=0)
    return _Setup(Y, X, _scales(Z, p, prior.scale_lags) if psi is None else psi, ybar, mean, ["const"], p)


@positional()
@dataclass(frozen=True)
class SteadyStatePrior:
    """Villani's (2009) steady-state prior for a mixed-frequency BVAR: the VAR in deviations from its steady state mu,
    z_t - mu = A_1 (z_(t-1) - mu) + ... + e_t, with a normal prior on mu itself (``mean`` and ``sd``, each a number
    for every variable or a dict by variable), the Minnesota prior on the A's in its independent form (``tightness``,
    ``cross_tightness``, ``decay``, ``own_mean``, as ``NormalWishart``) and Sigma inverse Wishart with mean
    diag(psi). Where the long-run level is known better than the dynamics (an inflation target, potential growth),
    this is what the data cannot pin down in a short sample; Ankargren, Unosson and Yang (2020) use it for
    mixed-frequency VARs. Sampled by Gibbs: Sigma, then the A's, then mu, each given the others and the completed
    data."""
    maturity: ClassVar[str] = "beta"

    mean: float | Mapping[str, float]
    sd: float | Mapping[str, float] = 1.0
    tightness: float = 0.2
    cross_tightness: float = 0.5
    decay: float = 2.0
    own_mean: float = 0.0
    scale_lags: int = 1

    def __post_init__(self) -> None:
        sds = self.sd.values() if isinstance(self.sd, Mapping) else [self.sd]
        if not all(float(v) > 0 for v in sds):
            raise SpecificationError("the steady state's prior sd must be positive")
        for name in ("tightness", "cross_tightness"):
            if not getattr(self, name) > 0:
                raise SpecificationError(f"{name} must be positive")

    def values(self, names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """The prior mean and sd of each variable's steady state, in the model's order."""
        out = []
        for what in (self.mean, self.sd):
            if isinstance(what, Mapping):
                missing = [n for n in names if n not in what]
                unknown = [n for n in what if n not in names]
                if missing or unknown:
                    raise SpecificationError(f"the steady-state prior gives every variable ({', '.join(names)}); "
                                             + (f"missing {', '.join(missing)}" if missing else f"unknown {', '.join(unknown)}"))
                out.append(np.array([float(what[n]) for n in names]))
            else:
                out.append(np.full(len(names), float(what)))
        return out[0], out[1]


@dataclass(frozen=True, eq=False)
class _SteadyStateParts:
    """The steady-state prior's pieces: the A's prior mean b and variances V (rows lag-major, no constant), Sigma's
    IW(Psi, d), and mu's normal prior."""

    b: np.ndarray
    V: np.ndarray
    Psi: np.ndarray
    d: float
    mu0: np.ndarray
    mu_var: np.ndarray


def _steady_state_parts(prior: SteadyStatePrior, names: Sequence[str], psi: np.ndarray, p: int) -> _SteadyStateParts:
    from .bvar import NormalWishart, _independent_prior

    K = len(names)
    nw = NormalWishart(tightness=prior.tightness, cross_tightness=prior.cross_tightness, decay=prior.decay,
                       own_mean=prior.own_mean, scale_lags=prior.scale_lags)
    s = _Setup(np.zeros((1, K)), np.zeros((1, K * p)), psi, np.zeros(K), np.full(K, float(prior.own_mean)), [], p)
    b, V, Psi, d, _ = _independent_prior(s, nw)
    mu0, sd = prior.values(names)
    return _SteadyStateParts(b, V, Psi, d, mu0, sd**2)


def _steady_state_sweep(Z: np.ndarray, p: int, parts: _SteadyStateParts, A: np.ndarray, mu: np.ndarray,
                        rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One Gibbs sweep of the steady-state VAR given the completed data Z: Sigma | A, mu; A | Sigma, mu (both by
    ``bvar._gibbs_step`` on the data in deviations from mu); mu | A, Sigma. Returns A (lag-major rows, K * p by K),
    Sigma and mu."""
    from .bvar import _gibbs_step

    K = Z.shape[1]
    Y, X = _lagged(Z - mu, p)
    A, Sigma = _gibbs_step(Y, X[:, 1:], parts.b, parts.V, parts.Psi, parts.d, A, rng)
    # z_t - sum_l A_l' z_(t-l) = U mu + e_t, U = I - sum_l A_l' (each lag's block transposed: z_t = A_l' z_(t-l))
    Yr, Xr = _lagged(Z, p)
    y = Yr - Xr[:, 1:] @ A
    U = np.eye(K) - sum(A[l * K : (l + 1) * K].T for l in range(p))
    Si = np.linalg.inv(Sigma)
    prec = np.diag(1.0 / parts.mu_var) + len(y) * U.T @ Si @ U
    rhs = parts.mu0 / parts.mu_var + U.T @ Si @ y.sum(axis=0)
    c = linalg.cho_factor(prec)
    mu = linalg.cho_solve(c, rhs) + linalg.solve_triangular(c[0], rng.standard_normal(K), lower=c[1])
    return A, Sigma, mu


def _with_constant(A: np.ndarray, mu: np.ndarray, p: int) -> np.ndarray:
    """The VAR's coefficients with the constant first, c = (I - sum_l A_l') mu."""
    K = len(mu)
    U = np.eye(K) - sum(A[l * K : (l + 1) * K].T for l in range(p))
    return np.vstack([(U @ mu)[None, :], A])


def _draw_parameters(s: _Setup, prior: Minnesota, hyper: dict[str, float], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, Any]:
    """(B, Sigma) from the conjugate posterior given the completed data (pymetrix.bvar's prior and posterior)."""
    b, omega, Psi, d, dummies = _prior(s, prior, hyper["tightness"], hyper.get("sum_of_coefficients"), hyper.get("initial_observation"))
    Y, X = (np.vstack([dummies[0], s.Y]), np.vstack([dummies[1], s.X])) if dummies is not None else (s.Y, s.X)
    post = _niw(Y, X, b, omega, Psi, d)
    K = s.Y.shape[1]
    Sigma = stats.invwishart.rvs(df=post.df, scale=post.Psi, random_state=rng).reshape(K, K)
    B = post.B + np.linalg.cholesky(post.Omega) @ rng.standard_normal(post.B.shape) @ np.linalg.cholesky(Sigma).T
    return B, Sigma, post


def _draw_states(panel: _Panel, B: np.ndarray, Sigma: np.ndarray, p: int, m0: np.ndarray, v0: np.ndarray,
                 rng: np.random.Generator) -> np.ndarray:
    """Every unknown month at once given the data, (B, Sigma) and the aggregation constraints (see the module notes)."""
    T, K = panel.values.shape
    n = T * K
    if not np.isnan(panel.values).any():  # nothing unknown: every month observed
        return panel.values.copy()
    A = [B[1 + l * K : 1 + (l + 1) * K].T for l in range(p)]
    c = B[0]
    r = np.arange(T - p)[:, None, None]  # e_t = z_t - c - sum_l A_l z_(t-l): row block t - p, column blocks t, t - l
    i, j = np.arange(K)[None, :, None], np.arange(K)[None, None, :]
    rows = [np.broadcast_to(r * K + i, (T - p, K, 1)).ravel()]
    cols = [np.broadcast_to((r + p) * K + i, (T - p, K, 1)).ravel()]
    data = [np.ones((T - p) * K)]
    for l in range(1, p + 1):
        shape = (T - p, K, K)
        rows.append(np.broadcast_to(r * K + i, shape).ravel())
        cols.append(np.broadcast_to((r + p - l) * K + j, shape).ravel())
        data.append(np.broadcast_to(-A[l - 1][None], shape).ravel())
    H = sparse.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=((T - p) * K, n))
    Si = np.linalg.inv(Sigma)
    S = sparse.kron(sparse.identity(T - p, format="csr"), sparse.csr_matrix(Si), format="csr")
    prior = np.zeros(n)
    prior[: p * K] = 1.0 / np.tile(v0, p)  # the first p months: a loose normal prior around the means
    Q = (H.T @ S @ H + sparse.diags(prior)).tocsr()
    rhs = H.T @ (S @ np.tile(c, T - p)) + prior * np.concatenate([np.tile(m0, p), np.zeros(n - p * K)])
    flat = panel.values.reshape(-1)
    unknown = np.flatnonzero(np.isnan(flat))
    known = np.flatnonzero(~np.isnan(flat))
    Quu = Q[unknown][:, unknown].tocoo()
    b = rhs[unknown] - Q[unknown][:, known] @ flat[known]
    # the unknowns are in time order, so Quu is banded: Cholesky in banded storage, Quu = U'U
    u = int(np.max(np.abs(Quu.row - Quu.col))) if Quu.nnz else 0
    upper = Quu.row <= Quu.col
    band = np.zeros((u + 1, len(unknown)))
    band[u + Quu.row[upper] - Quu.col[upper], Quu.col[upper]] = Quu.data[upper]
    U = linalg.cholesky_banded(band, lower=False)
    mean = linalg.cho_solve_banded((U, False), b)
    draw = mean + linalg.solve_banded((0, u), U, rng.standard_normal(len(unknown)))  # U^-1 e: covariance Quu^-1
    if len(panel.targets):
        where = {pos: i for i, pos in enumerate(unknown)}
        C = np.zeros((len(panel.targets), len(unknown)))
        for r, (pos, w) in enumerate(zip(panel.positions, panel.weights)):
            for q, wt in zip(pos, w):
                C[r, where[q]] += wt
        V = linalg.cho_solve_banded((U, False), C.T)  # Quu^-1 C'
        gap = C @ draw - panel.targets
        draw = draw - V @ np.linalg.solve(C @ V, gap)
    out = flat.copy()
    out[unknown] = draw
    return out.reshape(T, K)


def _initial(panel: _Panel, quarterly: Sequence[str], low: Dataset | None, monthly_count: int) -> np.ndarray:
    """A first completed panel: each monthly series' missing months carried forward (back), each quarterly variable's
    months its quarter's figure (the last one after it)."""
    from .data.sample import active_frame

    Z = pd.DataFrame(panel.values).ffill().bfill().to_numpy(copy=True)
    for j, name in enumerate(quarterly):
        series = active_frame(low, [name])[name].astype(float).ffill().bfill()  # the figures the sampler is given, no later ones
        quarter = panel.index.asfreq(panel.low)
        Z[:, monthly_count + j] = series.reindex(quarter).ffill().bfill().to_numpy()
    return Z


@positional()
@dataclass(frozen=True)
class MixedFrequencyBVAR:
    """A monthly VAR of ``monthly`` series and monthly versions of the ``quarterly`` ones, under a Minnesota prior,
    estimated by Gibbs sampling with a simulation smoother (see the module notes).

    The frequencies come from the data: monthly with quarterly (the usual case), monthly with annual, or quarterly
    with annual figures. ``monthly`` names the high-frequency series and ``quarterly`` the low-frequency ones in
    each case (so with quarterly and annual data, ``monthly`` takes the quarterly indicators).

    ``lags``: the VAR's lags, in its own periods; ``prior``: a ``Minnesota`` prior (own_mean 0 for growth rates, the
    default here; ``optimize=True`` chooses its hyperparameters by the marginal likelihood; ``sum_of_coefficients`` and
    ``initial_observation`` add the dummy-observation priors, their presample means taken from the first completed
    panel and held fixed) or a ``SteadyStatePrior`` (a normal prior on each variable's long-run mean, Villani 2009);
    ``aggregation``: "mean" (the low-frequency period's months averaged), "sum" (added: flows such as annual GDP from
    quarterly) or "growth" (Mariano and Murasawa's triangle weights for growth rates); ``draws`` kept after ``burn``;
    ``seed`` for the sampler (the same seed, the same draws)."""
    maturity: ClassVar[str] = "beta"

    monthly: tuple[str, ...]
    quarterly: tuple[str, ...] = ()
    lags: int = 3
    prior: Minnesota | SteadyStatePrior = field(default_factory=lambda: Minnesota(own_mean=0.0))
    aggregation: Literal["mean", "sum", "growth"] = "mean"
    draws: int = 1000
    burn: int = 500
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("monthly", "quarterly"):
            value = getattr(self, name)
            object.__setattr__(self, name, (value,) if isinstance(value, str) else tuple(value))
        if not self.monthly:
            raise SpecificationError("a mixed-frequency BVAR needs at least one monthly series")
        if self.lags < 1 or self.draws < 1 or self.burn < 0:
            raise SpecificationError("lags and draws are 1 or more, burn 0 or more")
        if self.aggregation not in AGGREGATIONS:
            raise SpecificationError(f"aggregation is one of {', '.join(AGGREGATIONS)}, not {self.aggregation!r}")
        if not isinstance(self.prior, (Minnesota, SteadyStatePrior)):
            raise SpecificationError(f"a mixed-frequency BVAR takes a Minnesota or SteadyStatePrior prior, not {type(self.prior).__name__}")
        if isinstance(self.prior, SteadyStatePrior):
            self.prior.values([*self.monthly, *self.quarterly])  # every variable has a steady state

    @api("pymetrix:mixed_frequency_bvar.fit")
    def fit(self, low: Dataset | None, high: Dataset, through: Any = None) -> FittedMixedFrequencyBVAR:
        """Gibbs sampling on the quarterly data ``low`` and the monthly data ``high``, the months through the quarter of
        the latest month (or ``through``, a quarter); each dataset over its active sample, the same as trimming it,
        except that the p months before the monthly sample's start, where the data have them, are the first equation's
        lags (lag history, as ``Bridge`` keeps it; without them the sample's first p months are the lags). When
        the quarterly sample ends before the quarterly figures do, the months run through the quarter after its end (or
        ``through``) only, so that quarter is the one nowcast (the provenance's ``method["nowcast"]`` says so); for a
        strict real-time exercise use data as of a day (``as_of``)."""
        from .bvar import _choose
        from .progress import report

        panel = _panel(self, low, high, through)
        p, K = int(self.lags), len(panel.names)
        rng = make_rng(self.seed)
        Z = _initial(panel, self.quarterly, low, len(self.monthly))
        m0, v0 = np.nanmean(Z, axis=0), 10.0 * np.var(Z, axis=0) + 1e-6
        psi = _scales(Z, p, self.prior.scale_lags)
        total = int(self.burn) + int(self.draws)
        Bs, Ss = np.empty((self.draws, 1 + K * p, K)), np.empty((self.draws, K, K))
        Zs = np.empty((self.draws, *Z.shape))
        mus = None
        if isinstance(self.prior, SteadyStatePrior):
            parts = _steady_state_parts(self.prior, panel.names, psi, p)
            hyper = {"tightness": self.prior.tightness, "cross_tightness": self.prior.cross_tightness}
            A, mu = parts.b.copy(), parts.mu0.copy()
            mus = np.empty((self.draws, K))
            for i in range(total):
                if i % 100 == 0:
                    report(i / total, f"mixed-frequency BVAR: draw {i} of {total}")
                A, Sigma, mu = _steady_state_sweep(Z, p, parts, A, mu, rng)
                B = _with_constant(A, mu, p)
                Z = _draw_states(panel, B, Sigma, p, m0, v0, rng)
                if i >= self.burn:
                    j = i - self.burn
                    Bs[j], Ss[j], Zs[j], mus[j] = B, Sigma, Z, mu
        else:
            ybar = Z[:p].mean(axis=0)  # the dummy priors' presample means: from the first completed panel, then fixed
            hyper = {"tightness": self.prior.tightness}
            for name in ("sum_of_coefficients", "initial_observation"):
                if getattr(self.prior, name) is not None:
                    hyper[name] = float(getattr(self.prior, name))
            burned = []
            for i in range(total):
                if i % 100 == 0:
                    report(i / total, f"mixed-frequency BVAR: draw {i} of {total}")
                if self.prior.optimize and i == int(self.burn):
                    completed = np.mean(burned, axis=0) if burned else Z
                    hyper, _ = _choose(_setup(completed, p, self.prior, K, psi, ybar), self.prior)
                    hyper = {k: float(v) for k, v in hyper.items()}
                s = _setup(Z, p, self.prior, K, psi, ybar)
                B, Sigma, _ = _draw_parameters(s, self.prior, hyper, rng)
                Z = _draw_states(panel, B, Sigma, p, m0, v0, rng)
                if i >= self.burn:
                    Bs[i - self.burn], Ss[i - self.burn], Zs[i - self.burn] = B, Sigma, Z
                elif self.prior.optimize and i >= self.burn // 2:
                    burned.append(Z)
        prov = _provenance(self, low, high, panel, hyper)
        from .nowcast import historical

        note = historical(low, high, list(self.quarterly), through)[2]
        if note:
            prov = replace(prov, method={**prov.method, "nowcast": note})
        return FittedMixedFrequencyBVAR(self, panel, Bs, Ss, Zs, hyper, (m0, v0), prov, mus)


def _provenance(spec: MixedFrequencyBVAR, low: Dataset | None, high: Dataset, panel: _Panel, hyper: dict[str, float]) -> Any:
    from ._serial import to_jsonable
    from ._version import __version__
    from .metadata import Provenance

    vintages = {n: high.variables[n].vintage for n in spec.monthly if n in high.variables}
    if low is not None:
        vintages.update({n: low.variables[n].vintage for n in spec.quarterly if n in low.variables})
    return Provenance(data_vintages=vintages, spec=to_jsonable(spec),
                      method={"type": "mixed-frequency BVAR (Gibbs sampler, precision-based simulation smoother)", "hyperparameters": hyper,
                              "aggregation": spec.aggregation, "constraints": int(len(panel.targets))},
                      sample=(str(panel.index[0]), str(panel.index[-1])), nobs=len(panel.index), dropped=0,
                      package_version=__version__, seed=spec.seed)


@dataclass(frozen=True, eq=False)
class FittedMixedFrequencyBVAR:
    """A mixed-frequency BVAR's posterior draws: coefficients ``draws_B`` (draw, regressor, equation: constant first,
    then lag 1 of each variable, lag 2...), covariances ``draws_sigma`` and the completed monthly panel ``draws_z``."""

    spec: MixedFrequencyBVAR
    panel: _Panel = field(repr=False)
    draws_B: np.ndarray = field(repr=False)
    draws_sigma: np.ndarray = field(repr=False)
    draws_z: np.ndarray = field(repr=False)
    hyperparameters: dict[str, float] = field(default_factory=dict)
    initial: tuple[np.ndarray, np.ndarray] = field(default=(np.zeros(0), np.zeros(0)), repr=False)
    provenance: Any = None
    draws_mean: np.ndarray | None = field(default=None, repr=False)  # the steady states' draws (a SteadyStatePrior prior)

    def steady_state(self, coverage: float = 0.9) -> pd.DataFrame:
        """Each variable's steady state (long-run mean): its draws under a ``SteadyStatePrior`` prior, else the mean the
        drawn coefficients imply, (I - A_1 - ... - A_p)^-1 c, from the draws that are stationary. Posterior mean,
        median and the central ``coverage`` band; ``stationary``: the share of draws used."""
        from ._api import check_coverage

        check_coverage(coverage)
        K, p = len(self.names), self.spec.lags
        if self.draws_mean is not None:
            mu, used = self.draws_mean, np.ones(len(self.draws_mean), dtype=bool)
        else:
            rows = []
            used = np.zeros(len(self.draws_B), dtype=bool)
            for i, B in enumerate(self.draws_B):
                A = [B[1 + l * K : 1 + (l + 1) * K].T for l in range(p)]
                top = np.hstack(A)
                comp = np.vstack([top, np.eye(K * (p - 1), K * p)]) if p > 1 else top
                if np.max(np.abs(np.linalg.eigvals(comp))) < 1:
                    rows.append(np.linalg.solve(np.eye(K) - sum(A), B[0]))
                    used[i] = True
            mu = np.array(rows).reshape(-1, K)
        if not len(mu):
            raise SpecificationError("no draw is stationary: the steady state is not defined")
        lo, hi = np.quantile(mu, [(1 - coverage) / 2, (1 + coverage) / 2], axis=0)
        return pd.DataFrame({"mean": mu.mean(axis=0), "median": np.median(mu, axis=0), "lower": lo, "upper": hi,
                             "stationary": float(used.mean())}, index=pd.Index(list(self.names), name="variable"))

    @property
    def names(self) -> tuple[str, ...]:
        return self.panel.names

    @property
    def params(self) -> pd.DataFrame:
        """The posterior mean of the coefficients: rows the regressors, columns the equations."""
        K = len(self.names)
        rows = ["const"] + [f"{n}[-{l}]" for l in range(1, self.spec.lags + 1) for n in self.names]
        del K
        return pd.DataFrame(self.draws_B.mean(axis=0), index=rows, columns=list(self.names))

    @property
    def sigma(self) -> pd.DataFrame:
        return pd.DataFrame(self.draws_sigma.mean(axis=0), index=list(self.names), columns=list(self.names))

    def _variable(self, variable: str | None) -> str:
        if variable is None:
            if not self.spec.quarterly:
                raise SpecificationError("this model has no quarterly variable to nowcast; name a monthly one")
            return self.spec.quarterly[0]
        if variable not in self.names:
            raise SpecificationError(f"{variable!r} is not a variable of the model ({', '.join(self.names)})")
        return variable

    @renamed_arguments(level="coverage")
    def monthly(self, variable: str | None = None, coverage: float = 0.9) -> pd.DataFrame:
        """A variable's monthly path: the posterior mean and the central ``coverage`` band of the draws, by month (for a
        quarterly variable, the monthly series the model infers)."""
        from ._api import check_coverage

        check_coverage(coverage)
        k = self.names.index(self._variable(variable))
        x = self.draws_z[:, :, k]
        lo, hi = np.quantile(x, [(1 - coverage) / 2, (1 + coverage) / 2], axis=0)
        return pd.DataFrame({"mean": x.mean(axis=0), "lower": lo, "upper": hi}, index=self.panel.index)

    def _states(self, low: Dataset | None, high: Dataset | None, through: Any) -> tuple[_Panel, np.ndarray]:
        """The completed panels: the fit's own draws (no data given), or new data put through the parameter draws."""
        if low is None and high is None and through is None:
            return self.panel, self.draws_z
        if high is None:
            raise SpecificationError("give the monthly data (and the quarterly data) to nowcast on new data")
        panel = _panel(self.spec, low, high, through)
        if (panel.index.equals(self.panel.index) and np.array_equal(panel.values, self.panel.values, equal_nan=True)
                and np.array_equal(panel.targets, self.panel.targets)):
            return self.panel, self.draws_z
        rng = make_rng(self.spec.seed)
        m0, v0 = self.initial
        Zs = np.stack([_draw_states(panel, B, S, self.spec.lags, m0, v0, rng) for B, S in zip(self.draws_B, self.draws_sigma)])
        return panel, Zs

    @api("pymetrix:fitted_mixed_frequency_bvar.predictive_draws")
    def predictive_draws(self, variable: str | None = None, low: Dataset | None = None, high: Dataset | None = None,
                         through: Any = None) -> pd.DataFrame:
        """The posterior predictive draws of each quarter to nowcast (columns; rows the draws): the variable's monthly
        draws aggregated to quarters. With data, the parameters' draws are kept and the months drawn on these data."""
        name = self._variable(variable)
        panel, Zs = self._states(low, high, through)
        if name not in self.spec.quarterly:
            raise SpecificationError(f"{name} is monthly; its months are in monthly()")
        k = panel.names.index(name)
        w = panel.w
        position = {m: i for i, m in enumerate(panel.index)}
        out = {}
        for quarter in panel.quarters[name]:
            t = position.get(quarter.asfreq(panel.high, "e"))
            if t is None or t - (len(w) - 1) < 0:
                continue
            out[quarter] = sum(w[lag] * Zs[:, t - lag, k] for lag in range(len(w)))
        frame = pd.DataFrame(out)
        frame.columns = pd.PeriodIndex(list(out), freq=panel.low)
        return frame

    @api("pymetrix:fitted_mixed_frequency_bvar.nowcast")
    def nowcast(self, low: Dataset | None = None, high: Dataset | None = None, through: Any = None, variable: str | None = None) -> pd.Series:
        """The posterior predictive mean of each quarter after the variable's last figure (default: the first quarterly
        variable). With data, the parameters' draws are kept and only the months are drawn again."""
        draws = self.predictive_draws(variable, low, high, through=through)
        return pd.Series(draws.mean(axis=0).to_numpy(float), index=draws.columns, name=self._variable(variable))

    @renamed_arguments(level="coverage")
    @api("pymetrix:fitted_mixed_frequency_bvar.nowcast_density", version=2)
    def nowcast_density(self, low: Dataset | None = None, high: Dataset | None = None, through: Any = None, coverage: float = 0.9,
                        variable: str | None = None) -> Any:
        """The nowcast with the posterior predictive standard deviation, as a ``NowcastDensity`` (its interval normal;
        ``predictive_draws`` has the draws for quantiles and sample-based scores)."""
        from ._api import check_coverage

        check_coverage(coverage)
        from .nowcast import NowcastDensity

        draws = self.predictive_draws(variable, low, high, through=through)
        name = self._variable(variable)
        from .nowcast import density_provenance

        source = f"the posterior predictive draws of a mixed-frequency BVAR ({len(draws)} draws): mean and standard deviation"
        return NowcastDensity(name, pd.Series(draws.mean(axis=0).to_numpy(float), index=draws.columns, name=name),
                              pd.Series(draws.std(axis=0, ddof=1).to_numpy(float), index=draws.columns, name="se"), coverage,
                              source, density_provenance(self, source, coverage))

    def summary(self) -> Table:
        frame = self.params
        rows = frame.to_numpy(float).tolist()
        hyper = ", ".join(f"{k} {v:.4g}" for k, v in self.hyperparameters.items())
        prior = self.spec.prior
        if isinstance(prior, SteadyStatePrior):
            ss = self.steady_state()
            described = (f"steady-state prior ({hyper}, own_mean {prior.own_mean:g}); steady states (posterior mean): "
                         + ", ".join(f"{n} {v:.3f}" for n, v in ss["mean"].items()))
        else:
            described = (f"Minnesota prior ({hyper}{', chosen by the marginal likelihood' if prior.optimize else ''}), "
                         f"own_mean {prior.own_mean:g}")
        unit = {"M": "months", "Q": "quarters"}[self.panel.high]
        figures = {"Q": "quarterly", "Y": "annual"}[self.panel.low]
        notes = [f"Posterior means; {self.spec.draws} draws after {self.spec.burn} (seed {self.spec.seed}); {described}",
                 f"{len(self.panel.index)} {unit}, {self.panel.index[0]} to {self.panel.index[-1]}; {len(self.panel.targets)} {figures} "
                 f"figures as constraints ({self.spec.aggregation})"]
        for name in self.spec.quarterly:
            try:
                now = self.nowcast(variable=name)
            except SpecificationError:
                continue
            if len(now):
                notes.append(f"Nowcast of {name}: " + ", ".join(f"{q} {v:.3f}" for q, v in now.items()))
        return Table(list(frame.columns), rows, index=list(frame.index), index_name="", title="Mixed-frequency BVAR", notes=notes)

    def plot(self) -> Any:
        from .figures import Band, Figure, Line, Panel

        name = self.spec.quarterly[0] if self.spec.quarterly else self.spec.monthly[0]
        path = self.monthly(name)
        return Figure((Panel((Band(path["lower"], path["upper"], "90% band"), Line(path["mean"], f"{name}, monthly (posterior mean)")),
                             title=f"{name} by month, as the mixed-frequency BVAR infers it"),))

    def __repr__(self) -> str:
        return f"<FittedMixedFrequencyBVAR {', '.join(self.names)}: {self.spec.lags} lags, {self.spec.draws} draws>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


renamed_call("pymetrix:fitted_mixed_frequency_bvar.nowcast_density", 1, level="coverage")
