"""Markov chain Monte Carlo shared by pymetrix's samplers: diagnostics, the adaptive random-walk Metropolis-Hastings
chain, and the starting metric of the No-U-Turn sampler for bounded parameters.

    from pymetrix.mcmc import ess, rhat, hpd, mcse, monte_carlo_errors
    rhat(chains); ess(chains)          # chains[chain, draw] of one parameter: split R-hat, effective sample size
    hpd(draws, 0.9)                    # the shortest interval holding 90% of the draws
    monte_carlo_errors(draws, names)   # draws[chain, draw, parameter]: means, ESS, MCSEs of the mean and quantiles

Used by the posterior of a linearised model (``pymetrix.models.bayes``, ``pymetrix.models.bayes_nuts``), Bayesian
equations (``pymetrix.estimation.bayes_equation``) and Bayesian VARs (``pymetrix.bvar``); the No-U-Turn sampler itself
is ``pymetrix.nuts``. Moved here from ``pymetrix.models.bayes`` and ``pymetrix.models.bayes_nuts``, which still export
them (docs/design/plugin-split.md, "`pymetrix-macro`: a staged plan", stage 1).

Diagnostics follow Gelman et al. (2013) and Stan: split R-hat, and effective sample sizes from the chains'
autocorrelations summed in pairs while positive (Geyer's initial monotone sequence). HPD intervals are the shortest
intervals holding the stated share of the draws. Monte Carlo standard errors are the posterior standard deviation over
the square root of the effective sample size for means (or batch means, Flegal and Jones 2010), and for quantiles the
indicator's standard error mapped through the draws' quantile function (Flegal and Jones 2011).

The random-walk chain (``_chain``) proposes a normal step with covariance ``c**2`` times a factor's square (the
inverse Hessian at the mode: ``_proposal_factor``), tunes ``c`` towards an acceptance rate of about 0.3 during burn-in,
adapts the factor to the burn-in draws halfway through (``_adapted``), and may jump between modes; see
``pymetrix.models.bayes``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ._random import generator as make_rng
from .errors import SpecificationError

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["METRICS", "ess", "ess_quantile", "hpd", "mcse", "mcse_batch", "mcse_quantile", "monte_carlo_errors", "rhat",
           "start_metric"]

# public as pymetrix.extension.MCMC_TARGET (provisional: may change in a minor version)
_TARGET = 0.3  # acceptance rate aimed at while tuning


# --- diagnostics ------------------------------------------------------------------------------------------------

# public as pymetrix.extension.mcmc_autocovariance (provisional: may change in a minor version)
def _autocovariance(x: np.ndarray) -> np.ndarray:
    """Autocovariances of one chain at every lag (by FFT), divided by n."""
    n = len(x)
    centred = x - x.mean()
    size = 2 ** int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(centred, size)
    return np.fft.irfft(f * np.conjugate(f), size)[:n] / n


def ess(chains: np.ndarray) -> float:
    """Effective sample size of one parameter's draws, ``chains[chain, draw]``: Stan's estimator (Geyer's initial
    monotone sequence on the autocorrelations combined across chains)."""
    x = np.atleast_2d(np.asarray(chains, dtype=float))
    m, n = x.shape
    if n < 4:
        return float("nan")
    acov = np.array([_autocovariance(c) for c in x])
    chain_var = acov[:, 0] * n / (n - 1)
    w = chain_var.mean()
    var_plus = w * (n - 1) / n + (x.mean(axis=1).var(ddof=1) if m > 1 else 0.0)
    if var_plus <= 0:
        return float("nan")
    rho = 1 - (w - acov.mean(axis=0)) / var_plus
    rho[0] = 1.0
    pairs = []
    previous = np.inf
    for t in range(0, n - 1, 2):
        p = rho[t] + rho[t + 1]
        if p <= 0:
            break
        p = min(p, previous)  # monotone
        pairs.append(p)
        previous = p
    tau = -1 + 2 * float(np.sum(pairs))
    return float(m * n / max(tau, 1.0 / np.log10(max(m * n, 10))))


def mcse(chains: np.ndarray) -> float:
    """Monte Carlo standard error of the posterior mean of one parameter's draws, ``chains[chain, draw]``: the
    standard deviation of all the draws over the square root of their effective sample size (``ess``), as Stan and
    ArviZ (``method="mean"``) report it. How far the mean of these draws may be from the posterior mean itself."""
    x = np.atleast_2d(np.asarray(chains, dtype=float))
    e = ess(x)
    if not np.isfinite(e) or e <= 0 or x.size < 2:
        return float("nan")
    return float(x.std(ddof=1) / np.sqrt(e))


def mcse_batch(chains: np.ndarray, size: int | None = None) -> float:
    """Monte Carlo standard error of the posterior mean by batch means (Flegal and Jones 2010): each chain cut into
    batches of ``size`` draws (default the square root of its length), the error the spread of the batch means times
    sqrt(size / N). A check on ``mcse``, which reads the same long-run variance off the autocorrelations."""
    x = np.atleast_2d(np.asarray(chains, dtype=float))
    m, n = x.shape
    b = int(size) if size else max(int(np.floor(np.sqrt(n))), 1)
    a = n // b
    if a < 2:
        return float("nan")
    means = x[:, n - a * b :].reshape(m, a, b).mean(axis=2)  # the first draws left over are dropped
    means -= means.mean(axis=1, keepdims=True) - x.mean()  # each chain's own centre: between-chain spread is R-hat's
    return float(np.sqrt(b * np.sum((means - x.mean()) ** 2) / (m * (a - 1)) / (m * a * b)))


def ess_quantile(chains: np.ndarray, q: float) -> float:
    """Effective sample size for the posterior ``q`` quantile: that of the indicator of the draws at or below the
    draws' own ``q`` quantile (Stan's and ArviZ's ``ess`` of a quantile)."""
    x = np.atleast_2d(np.asarray(chains, dtype=float))
    return ess((x <= np.quantile(x, q)).astype(float))


def mcse_quantile(chains: np.ndarray, q: float, method: str = "ess") -> float:
    """Monte Carlo standard error of the posterior ``q`` quantile (Flegal and Jones 2011): the standard error of the
    share of draws below the quantile, from the indicator's effective sample size (``method="ess"``) or its batch
    means (``"batch"``), times the derivative of the draws' quantile function there (1 / density: the delta method),
    from their quantiles over Bofinger's bandwidth either side."""
    x = np.atleast_2d(np.asarray(chains, dtype=float))
    if not 0 < q < 1 or x.size < 4:
        return float("nan")
    indicator = (x <= np.quantile(x, q)).astype(float)
    if method == "ess":
        e = ess(indicator)
        se = np.sqrt(q * (1 - q) / e) if np.isfinite(e) and e > 0 else float("nan")
    elif method == "batch":
        se = mcse_batch(indicator)
    else:
        raise SpecificationError(f"method is 'ess' or 'batch', not {method!r}")
    if not np.isfinite(se):
        return float("nan")
    return float(se * _sparsity(x, q))


# public as pymetrix.extension.mcmc_sparsity (provisional: may change in a minor version)
def _sparsity(x: np.ndarray, q: float) -> float:
    """The derivative of the draws' quantile function at q (1 / density), by a difference of their quantiles over
    Bofinger's bandwidth (Koenker 2005, section 3.4), within (0, 1)."""
    from scipy import stats as sps

    z = sps.norm.ppf(q)
    h = x.size ** (-0.2) * (4.5 * sps.norm.pdf(z) ** 4 / (2 * z**2 + 1) ** 2) ** 0.2
    h = min(h, q * 0.99, (1 - q) * 0.99)
    low, high = np.quantile(x, [q - h, q + h])
    return float((high - low) / (2 * h))


def monte_carlo_errors(draws: np.ndarray, names: Sequence[str], quantiles: Sequence[float] = (0.05, 0.5, 0.95),
                       method: str = "ess", effective: Sequence[float] | None = None) -> pd.DataFrame:
    """Each parameter's posterior mean and standard deviation, its effective sample size, and the Monte Carlo
    standard errors of its mean (``mcse``, or batch means with ``method="batch"``) and of its ``quantiles``
    (``mcse_quantile``). ``draws`` are ``[chain, draw, parameter]``; ``effective`` sizes, when given (sequential Monte
    Carlo's particles, which are not chains), replace the chains' for the mean and every quantile."""
    import pandas as pd

    x = np.asarray(draws, dtype=float)
    if x.ndim == 2:
        x = x[None]
    rows = {}
    for j, name in enumerate(names):
        c = x[:, :, j]
        sd = float(c.std(ddof=1))
        row: dict[str, float] = {"mean": float(c.mean()), "s.d.": sd}
        if effective is not None:
            e = float(effective[j])
            row.update({"ESS": e, "MCSE mean": sd / np.sqrt(e)})
        else:
            row.update({"ESS": ess(c), "MCSE mean": mcse(c) if method == "ess" else mcse_batch(c)})
        for q in quantiles:
            label = f"{100 * q:g}%"
            row[label] = float(np.quantile(c, q))
            if effective is not None:
                row[f"MCSE {label}"] = float(np.sqrt(q * (1 - q) / float(effective[j])) * _sparsity(c, q))
            else:
                row[f"MCSE {label}"] = mcse_quantile(c, q, method)
        rows[name] = row
    return pd.DataFrame(rows).T


def rhat(chains: np.ndarray) -> float:
    """Split R-hat of one parameter's draws, ``chains[chain, draw]``: near 1 when the chains agree."""
    x = np.atleast_2d(np.asarray(chains, dtype=float))
    half = x.shape[1] // 2
    if half < 2:
        return float("nan")
    split = np.vstack([x[:, :half], x[:, -half:]])
    n = split.shape[1]
    w = split.var(axis=1, ddof=1).mean()
    b = n * split.mean(axis=1).var(ddof=1)
    if w <= 0:
        return float("nan")
    return float(np.sqrt(((n - 1) / n * w + b / n) / w))


def hpd(draws: np.ndarray, coverage: float = 0.9) -> tuple[float, float]:
    """The shortest interval holding ``coverage`` of the draws."""
    from ._api import check_coverage

    check_coverage(coverage)
    x = np.sort(np.asarray(draws, dtype=float).ravel())
    k = int(np.ceil(coverage * len(x)))
    if k >= len(x):
        return float(x[0]), float(x[-1])
    widths = x[k:] - x[:len(x) - k]
    i = int(np.argmin(widths))
    return float(x[i]), float(x[i + k])


# --- the adaptive random-walk Metropolis-Hastings chain ----------------------------------------------------------

# public as pymetrix.extension.mcmc_proposal_factor (provisional: may change in a minor version)
def _proposal_factor(cov: Any, mode: np.ndarray) -> np.ndarray:
    """Cholesky factor of the proposal covariance: the inverse Hessian at the mode, or a diagonal guess."""
    k = len(mode)
    if cov is not None and np.all(np.isfinite(cov)):
        c = 0.5 * (np.asarray(cov, dtype=float) + np.asarray(cov, dtype=float).T)
        for jitter in (0.0, 1e-10, 1e-8, 1e-6):
            try:
                return np.linalg.cholesky(c + jitter * np.eye(k) * max(1.0, float(np.max(np.abs(np.diag(c))))))
            except np.linalg.LinAlgError:
                continue
    sd = np.where(np.isfinite(np.diag(cov)), np.sqrt(np.abs(np.diag(cov))), np.nan) if cov is not None else np.full(k, np.nan)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 0.1 * np.maximum(np.abs(mode), 0.1))
    return np.diag(sd)


# public as pymetrix.extension.mcmc_chain (provisional: may change in a minor version)
def _chain(logpost: Callable[[np.ndarray], float], mode: np.ndarray, factor: np.ndarray, c0: float, scale: float | None,
           burn: int, draws: int, seed: np.random.SeedSequence, adapt: bool = True, modes: np.ndarray | None = None,
           jump: float = 0.0, start: int = 0, progress: Callable[[int], Any] | None = None
           ) -> tuple[np.ndarray, np.ndarray, float, float, tuple[int, int]]:
    """One chain: the kept draws, their log posteriors, the random walk's acceptance rate, the final proposal scale,
    and the mode jumps proposed and accepted among the kept draws. With ``modes`` (several), a share ``jump`` of the
    steps proposes ``x + (modes[j] - modes[i])`` instead, for a random ordered pair; the chain starts around
    ``modes[start]``.

    With ``adapt``, halfway through burn-in the proposal's covariance becomes that of the chain's own burn-in draws
    (from a quarter of the way in), shrunk a tenth towards the inverse Hessian, and its scale is tuned again: on a
    long curved ridge (Smets-Wouters' risk-premium shock and habit) the curvature at the mode is a poor guide, and a
    chain that starts away from the mode would otherwise crawl. Nothing adapts while draws are kept, so the kept
    draws are a Metropolis-Hastings chain with one fixed proposal."""
    owner = getattr(logpost, "__self__", logpost)  # a bound log posterior's likelihood, or a pseudo-marginal one itself
    if hasattr(owner, "forget"):
        owner.forget()  # no solution carried over from elsewhere: the same draws here or in another process
    k = len(mode)
    rng = make_rng(seed)
    kept, kept_lp = np.empty((draws, k)), np.empty(draws)
    shifts = [] if modes is None or len(modes) < 2 else [modes[j] - modes[i] for i in range(len(modes)) for j in range(len(modes)) if i != j]
    centre = mode if not shifts else np.asarray(modes[start % len(modes)], dtype=float)
    x, lp = centre.copy(), logpost(centre)
    for _ in range(100):  # an overdispersed start, as Dynare's mh_init_scale
        trial = centre + 2 * c0 * factor @ rng.standard_normal(k)
        trial_lp = logpost(trial)
        if np.isfinite(trial_lp):
            x, lp = trial, trial_lp
            break
    if not np.isfinite(lp):
        from .models.solvers import ModelError

        raise ModelError("the log posterior is not finite at the mode")
    c = c0
    window_accepts = window_steps = 0
    accepts = steps = 0
    tried = made = 0
    offset = np.zeros(k)  # the sum of the jumps made: draws less this are around the starting mode (for adapting)
    adapt_at = burn // 2 if adapt and scale is None and burn >= 400 else -1
    history = np.empty((max(adapt_at, 0), k))
    for i in range(burn + draws):
        if i == adapt_at:
            factor, c = _adapted(history[adapt_at // 2:], factor, c0)
        if shifts and rng.uniform() < jump:  # a jump between modes: symmetric, as the reverse shift is as likely
            shift = shifts[int(rng.integers(len(shifts)))]
            trial = x + shift
            trial_lp = logpost(trial)
            tried += i >= burn
            if np.isfinite(trial_lp) and np.log(rng.uniform()) < trial_lp - lp:
                x, lp = trial, trial_lp
                offset += shift
                made += i >= burn
        else:
            trial = x + c * factor @ rng.standard_normal(k)
            trial_lp = logpost(trial)
            moved = bool(np.isfinite(trial_lp) and np.log(rng.uniform()) < trial_lp - lp)
            if moved:
                x, lp = trial, trial_lp
            if i >= burn:
                steps += 1
                accepts += moved
            else:
                window_steps += 1
                window_accepts += moved
            if i < burn and scale is None and window_steps == 100:  # tune towards the target acceptance rate
                rate = window_accepts / 100
                c *= float(np.exp(2.0 * (rate - _TARGET)))
                window_accepts = window_steps = 0
        if i < adapt_at:
            history[i] = x - offset
        if i >= burn:
            kept[i - burn] = x
            kept_lp[i - burn] = lp
        if progress is not None and (i + 1) % 200 == 0:
            progress(200)
    return kept, kept_lp, accepts / max(steps, 1), c, (tried, made)


# public as pymetrix.extension.mcmc_adapted (provisional: may change in a minor version)
def _adapted(history: np.ndarray, factor: np.ndarray, c0: float) -> tuple[np.ndarray, float]:
    """The proposal's Cholesky factor from burn-in draws (shrunk a tenth towards the old one) and the starting scale;
    the old ones when the draws moved too little to say anything."""
    k = history.shape[1]
    if len(np.unique(history, axis=0)) <= 2 * k:
        return factor, c0
    old = factor @ factor.T
    cov = 0.9 * np.cov(history, rowvar=False) + 0.1 * old
    try:
        return np.linalg.cholesky(0.5 * (cov + cov.T)), c0
    except np.linalg.LinAlgError:
        return factor, c0


# --- the No-U-Turn sampler's starting metric for parameters mapped off their bounds ----------------------------------

METRICS = ("diag", "dense", "mode")


def start_metric(metric: str, cov: Any, dx_dz: np.ndarray, var_z: np.ndarray) -> np.ndarray:
    """The starting inverse metric in the unconstrained parameters: the mode's variances (``"diag"``), or its whole
    covariance, the inverse Hessian, carried through the transform (``"dense"``, ``"mode"``: ``D^-1 cov D^-1`` with
    ``D`` the transform's derivatives), its eigenvalues kept above a millionth of the largest so that it is positive
    definite; the variances alone where the estimate has no covariance."""
    if metric not in METRICS:
        raise SpecificationError(f"metric is 'diag', 'dense' or 'mode', not {metric!r}")
    if metric == "diag":
        return var_z
    C = np.asarray(cov, dtype=float) if cov is not None else None
    if C is None or C.shape != (len(var_z), len(var_z)) or not np.all(np.isfinite(C)):
        if metric == "mode":
            from .models.solvers import ModelError

            raise ModelError("metric='mode' needs the inverse Hessian at the mode: estimate with a covariance (cov='hessian')")
        return np.diag(var_z)
    C = C / np.outer(dx_dz, dx_dz)
    vals, vecs = np.linalg.eigh(0.5 * (C + C.T))
    top = float(vals.max()) if vals.size else 1.0
    if not top > 0:
        if metric == "mode":
            from .models.solvers import ModelError

            raise ModelError("metric='mode' needs a positive definite inverse Hessian at the mode")
        return np.diag(var_z)
    vals = np.maximum(vals, 1e-6 * top)
    return (vecs * vals) @ vecs.T
