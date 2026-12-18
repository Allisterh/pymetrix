"""Proxy SVARs: one structural shock identified by an external instrument (Stock and Watson 2012, 2018; Mertens and
Ravn 2013), with moving-block bootstrap bands (Jentsch and Lunsford 2019).

    var = VAR(["ff", "ip", "cpi"], lags=12).fit(data)
    psvar = var.proxy_svar(data, "ff4", normalise_on="ff", periods=36)   # the high-frequency surprise instruments ff's shock
    psvar.impact; psvar.irf.plot(); psvar.first_stage

A proxy z_t correlated with the target shock and uncorrelated with the others identifies that shock's impact column
up to scale: b is proportional to Cov(u_t, z_t), u the VAR's residuals. Scaled so the target variable moves by one on
impact (``scale="unit"``), b_j = Cov(u_j, z) / Cov(u_target, z); scaled to a one-standard-deviation shock (the
default), b is that times sigma, sigma^2 = 1 / (b' Sigma^-1 b). The responses are the VAR's moving-average
coefficients times b. The first-stage F of u_target on z (with a constant) says whether the proxy is strong: the
classic F (to set against Stock and Yogo's 16.38 for one instrument), and the HAC-robust F (Newey-West, automatic
lags in calendar periods), which with one instrument is Montiel Olea and Pflueger's effective F. When the robust F is
below 23.1, their conservative critical value, the result carries a "Weak instruments: ..." caution: Montiel Olea,
Stock and Watson (2021) show that a weak proxy leaves the impact and responses badly estimated and the usual bands
unreliable, and propose weak-instrument-robust confidence sets for them (not computed here).

Bands: the residuals and the proxy are resampled together in moving blocks, the data rebuilt from the VAR, and the
VAR and the proxy's impact estimated again (Jentsch and Lunsford's moving-block bootstrap, which is valid for the
proxy's weak and conditionally heteroskedastic relations, as the wild bootstrap is not).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from pymetrix._lazy import stats as sps

from ._api import api, complement, renamed_arguments, renamed_call
from ._random import generator as make_rng
from .errors import SpecificationError
from .metadata import labels_of
from .output import Table
from .results import deprecated_alias

if TYPE_CHECKING:
    from .data import Dataset
    from .var import FittedVAR


@renamed_arguments(target="normalise_on")
def proxy_impact(U: np.ndarray, z: np.ndarray, normalise_on: int, sigma: np.ndarray, scale: str = "sd") -> np.ndarray:
    """The impact column identified by the proxy z from residuals U (T, K)."""
    zc = z - z.mean()
    cov = (U - U.mean(axis=0)).T @ zc / len(z)
    if abs(cov[normalise_on]) < 1e-14:
        raise SpecificationError("the proxy is uncorrelated with the residual of the variable it normalises on: it identifies nothing")
    b = cov / cov[normalise_on]
    if scale == "unit":
        return b
    return b / np.sqrt(b @ np.linalg.solve(sigma, b))


def robust_first_stage(u: np.ndarray, z: np.ndarray, positions: np.ndarray | None = None) -> tuple[float, int]:
    """The HAC-robust F (and its Newey-West lags) of the target's residual ``u`` on the proxy ``z``, with a constant:
    the squared t statistic of z with a Bartlett (Newey-West) covariance, n / (n - 2) corrected, lags 4 (T / 100)^(2/9)
    in calendar periods (``positions``). With one instrument it is Montiel Olea and Pflueger's effective F."""
    from .estimation.covariance import covariance, hac_lag_choice

    X = np.column_stack([np.ones(len(z)), z])
    beta, *_ = np.linalg.lstsq(X, u, rcond=None)
    lags = hac_lag_choice(None, len(u), positions)
    V = covariance("hac", X, u - X @ beta, len(u) - 2, hac_lags=lags, positions=positions)
    return float(beta[1] ** 2 / V[1, 1]), int(lags)


def first_stage(u: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """The F statistic (and p-value) of the target's residual on the proxy, with a constant."""
    X = np.column_stack([np.ones(len(z)), z])
    beta, *_ = np.linalg.lstsq(X, u, rcond=None)
    e = u - X @ beta
    r = u - u.mean()
    F = ((r @ r - e @ e) / 1) / (e @ e / (len(u) - 2))
    return float(F), float(sps.f.sf(F, 1, len(u) - 2))


@dataclass(frozen=True, eq=False)
class ProxySVAR:
    """A VAR's shock identified by an external instrument: its impact, responses with bands, and the first stage."""

    var: Any = field(repr=False)
    instrument: str = ""
    normalise_on: str = ""  # was target
    scale: str = "sd"
    impact: pd.Series = field(default=None)  # by variable
    irf: Any = field(default=None, repr=False)
    first_stage: tuple[float, float] = (np.nan, np.nan)
    nobs: int = 0
    z: Any = field(default=None, repr=False)  # the proxy over the VAR's sample (NaN where missing): for the bootstrap
    block: int | None = None  # the bootstrap's block length (None: Jentsch and Lunsford's rule)
    provenance: Any = field(default=None, repr=False)  # the VAR's, with the proxy and the bands' bootstrap
    first_stage_robust: float = float("nan")  # HAC-robust first-stage F (Newey-West): the effective F with one proxy
    first_stage_lags: int | None = None  # its Newey-West lags

    stage = "estimate"

    def summary(self) -> Table:
        F, p = self.first_stage
        rows = [[float(v)] for v in self.impact]
        unit = "a one-standard-deviation shock" if self.scale == "sd" else f"a shock moving {self.normalise_on} by one on impact"
        return Table(["impact"], rows, index=list(self.impact.index), index_name="variable",
                     title=f"Proxy SVAR: the {self.normalise_on} shock, instrumented by {self.instrument}",
                     notes=(*self._result_cautions(), f"Impact of {unit}; {self.nobs} periods with the proxy.",
                            f"First stage: F = {F:.2f} (p = {p:.4f}) for {self.normalise_on}'s residual on {self.instrument}"
                            + (f"; HAC-robust F = {self.first_stage_robust:.2f} (Newey-West, {self.first_stage_lags} lags; "
                               "the effective F with one proxy)." if np.isfinite(self.first_stage_robust) else "."),
                            "Stock-Yogo critical values (maximal size 10%/15%/20%/25%, for the classic F): 16.38 / 8.96 / 6.66 / 5.53; "
                            "for the robust F, 23.1 (Montiel Olea-Pflueger, conservative).",
                            "Bands: moving-block bootstrap of the residuals and the proxy together (Jentsch and Lunsford)."))

    def _result_cautions(self) -> tuple[str, ...]:
        """"Weak instruments: ..." when the HAC-robust first-stage F is below 23.1 (Montiel Olea and Pflueger's
        conservative critical value; with one proxy the robust F is their effective F)."""
        from .estimation.fitted import WEAK_INSTRUMENTS
        from .estimation.weak_iv import MONTIEL_OLEA_PFLUEGER

        F = self.first_stage_robust
        if not F < MONTIEL_OLEA_PFLUEGER:  # NaN (saved before it was computed): nothing to say
            return ()
        return (f"{WEAK_INSTRUMENTS}the proxy {self.instrument} may be weak: the HAC-robust first-stage F of "
                f"{self.normalise_on}'s VAR residual on it is {F:.2f} (Newey-West, {self.first_stage_lags} lags), below "
                f"{MONTIEL_OLEA_PFLUEGER:g}, Montiel Olea and Pflueger's conservative critical value for one instrument (the "
                "robust F is then their effective F). With a weak proxy the impact and responses can be badly estimated and "
                "the bootstrap bands unreliable (Montiel Olea, Stock and Watson 2021, who propose weak-instrument-robust "
                "confidence sets, not computed here): read the responses with care.",)

    def plot(self) -> Any:
        return self.irf.plot()

    @renamed_arguments(alpha=("coverage", complement))
    @api(version=2)
    def historical_decomposition(self, draws: int = 0, coverage: float = 0.95, seed: int = 0) -> Any:
        """Each variable over the VAR's sample, split into the identified shock's contribution, the other shocks'
        contribution combined, and the baseline (the path from the first observations and the deterministic terms,
        with no shocks). The parts add up to the data exactly.

        The identified shock is ``e(t) = b' Sigma^-1 u(t) / (b' Sigma^-1 b)``, the part of the residuals along the
        impact column b, whatever its scale; its contribution propagates ``b e(t)`` through the VAR, the other shocks'
        propagates ``u(t) - b e(t)``. The other shocks are not identified one by one, so they are shown together.

        With ``draws``, ``coverage`` bands: quantiles over the decompositions of the data under Jentsch and
        Lunsford's moving-block bootstrap draws (the residuals and the proxy resampled together, the VAR and the
        impact column estimated again), the draws the impulse-response bands use for the same ``seed``. Returns a
        ``Decomposition``."""
        alpha = complement(coverage)
        from .historical_extra import proxy_historical

        return proxy_historical(self, draws, alpha, seed)

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.irf.to_frame()

    def __repr__(self) -> str:
        return f"<ProxySVAR: {self.normalise_on} shock by {self.instrument}, first-stage F {self.first_stage[0]:.1f}>"

    def __setstate__(self, state: dict[str, Any]) -> None:  # results cached in projects saved before the rename
        if "target" in state:
            state["normalise_on"] = state.pop("target")
        self.__dict__.update(state)

    target = deprecated_alias("normalise_on", "target", why="the variable the shock moves by one; target is its old name")


@renamed_arguments(alpha=("coverage", complement))
def proxy_svar(var: FittedVAR, data: Dataset, instrument: str, normalise_on: str | None = None, periods: int = 20, scale: Literal["sd", "unit"] = "sd",
               draws: int = 500, block: int | None = None, coverage: float = 0.95, seed: int = 0) -> ProxySVAR:
    alpha = complement(coverage)
    from .var import IRF, _ma

    variables = list(var.variables)
    target = normalise_on or variables[0]
    if target not in variables:
        raise SpecificationError(f"{target!r} is not one of the VAR's variables ({', '.join(variables)})")
    if scale not in ("sd", "unit"):
        raise SpecificationError("scale is 'sd' (a one-standard-deviation shock) or 'unit' (normalise_on moves by one)")
    if var.arrays.D.shape[1] != (1 if var.spec.trend == "c" else 2 if var.spec.trend == "ct" else 0) or var.spec.exog:
        raise SpecificationError("proxy SVARs here take VARs without exogenous variables")
    z_all = data.eval(instrument).reindex(var.arrays.index).to_numpy(float)
    ok = np.isfinite(z_all)
    if ok.sum() < 20:
        raise SpecificationError(f"{instrument} has {int(ok.sum())} periods within the VAR's sample: too few")
    i = variables.index(target)
    U = var.estimate.U
    sigma = var.estimate.sigma
    b = proxy_impact(U[ok], z_all[ok], i, sigma, scale)
    values = _ma(var.coefs, periods) @ b[:, None]
    lower = upper = None
    if draws:
        sims = [_ma(A, periods) @ bs[:, None] for A, _, _, bs in bootstrap_draws(var, z_all, i, scale, draws, block, seed)]
        if sims:
            lower, upper = np.quantile(np.stack(sims), [alpha / 2, 1 - alpha / 2], axis=0)
    shock = f"{target} shock ({instrument})"
    irf = IRF(values, tuple(variables), (shock,), lower, upper, False, f"proxy SVAR ({instrument})", 1 - alpha, labels=labels_of(var))
    prov = _proxy_provenance(var, data, instrument, target, scale, draws, block, 1 - alpha, seed)
    from ._calendar import calendar_positions

    robust, lags = robust_first_stage(U[ok, i], z_all[ok], calendar_positions(var.arrays.index[ok]))
    return ProxySVAR(var, instrument, target, scale, pd.Series(b, index=variables, name="impact"), irf, first_stage(U[ok, i], z_all[ok]),
                     int(ok.sum()), z_all, block, prov, robust, lags)


def _proxy_provenance(var: Any, data: Dataset, instrument: str, target: str, scale: str, draws: int, block: int | None,
                      coverage: float, seed: int) -> Any:
    """The VAR's provenance, with the proxy's vintage, the identification and the bands' bootstrap under its method."""
    from dataclasses import replace

    from ._capture import derived_provenance, names_in

    band = ({"bootstrap": "moving block, residuals and proxy together (Jentsch and Lunsford)", "draws": int(draws),
             "block": block, "coverage": coverage} if draws else None)
    out = derived_provenance(getattr(var, "provenance", None), identification={"type": "proxy SVAR", "instrument": instrument,
                             "normalise_on": target, "scale": scale}, band=band)
    if out is None:
        return None
    vintages = {**dict(out.data_vintages), **{n: data.variables[n].vintage for n in names_in(data, instrument) if n in data.variables}}
    return replace(out, data_vintages=vintages, seed=int(seed) if draws else out.seed, random_generator=None)


def bootstrap_draws(var: FittedVAR, z_all: np.ndarray, i: int, scale: str, draws: int, block: int | None, seed: int) -> Any:
    """Jentsch and Lunsford's moving-block bootstrap: for each draw, the residuals and the proxy resampled together in
    blocks, the data rebuilt from the VAR, the VAR and the proxy's impact estimated again. Yields (A, Bd, sigma, b):
    the lag matrices, the deterministic coefficients, the residual covariance and the impact column of each draw
    (draws whose proxy identifies nothing are skipped)."""
    from .progress import report
    from .var import _lag_matrices, _reestimate

    a = var.arrays
    T, K = a.Y.shape
    p, d = var.lags, a.D.shape[1]
    A = var.coefs
    Bd = var.estimate.B[:d]
    length = int(block or max(2, round(5.03 * T ** 0.25)))  # Jentsch and Lunsford's rule
    starts = np.arange(T - length + 1)
    U = var.estimate.U
    Uc = U - U.mean(axis=0)
    zc = np.where(np.isfinite(z_all), z_all, np.nan)
    rng = make_rng(seed)
    start_lags = a.L[0, : K * p].reshape(p, K)
    for k in range(draws):
        report(k / draws, f"bootstrap draw {k + 1} of {draws}")
        picks = np.concatenate([np.arange(s, s + length) for s in rng.choice(starts, int(np.ceil(T / length)))])[:T]
        Ustar, zstar = Uc[picks], zc[picks]
        history = list(start_lags[::-1])
        Y = np.empty((T, K))
        for t in range(T):
            y = a.D[t] @ Bd + Ustar[t]
            for l in range(1, p + 1):
                y = y + A[l - 1] @ history[-l]
            Y[t] = y
            history.append(y)
        hist = np.vstack([start_lags[::-1], Y])
        L = np.hstack([hist[p - l: p - l + T] for l in range(1, p + 1)])
        est = _reestimate(var, a, p, Y, L)
        keep = np.isfinite(zstar)
        try:
            bs = proxy_impact(est.U[keep], zstar[keep], i, est.sigma, scale)
        except SpecificationError:
            continue
        yield _lag_matrices(est.B, d, K, p), est.B[:d], est.sigma, bs


renamed_call("pymetrix:proxy_svar.historical_decomposition", 1, alpha=("coverage", complement))
