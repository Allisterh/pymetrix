"""How pymetrix defines its fit statistics: one function per definition, and a registry naming each one.

Every result computes its statistics with these functions, so a number called ``aic`` means the same thing on
every result. Where a result follows another convention by design (a VAR's lag-selection criteria) its key says
so through ``definitions(result)``; where a library's value differs and is kept for comparison it is stored
under ``<key>_backend`` with its own definition. ``docs/design/definitions.md`` has the formulas and what each
matches in other packages.

    definitions(fit)          # {"aic": "aic.total", "bic": "bic.total", "r2": "r2.centred", ...}
    DEFINITIONS["aic.total"]  # Definition(name, formula, matches, notes)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["DEFINITIONS", "Definition", "aic", "bic", "definitions", "durbin_watson", "gaussian_loglike", "hq", "per_observation", "r2", "r2_adjusted",
           "se_regression", "weight_log_jacobian"]


@dataclass(frozen=True)
class Definition:
    id: str
    name: str
    formula: str
    matches: str = ""  # packages that report the same number
    notes: str = ""


def _defs(*items: Definition) -> dict[str, Definition]:
    return {d.id: d for d in items}


DEFINITIONS: dict[str, Definition] = _defs(
    Definition("loglike.gaussian", "Gaussian log likelihood (concentrated)", "-n/2 · (ln 2π + ln(SSR/n) + 1)",
               "statsmodels OLS llf, Stata e(ll), R logLik(lm), EViews"),
    Definition("loglike.gaussian_weighted", "Gaussian log likelihood (concentrated, weighted)",
               "-n/2 · (ln 2π + ln(SSR_w/n) + 1) + ½ Σ ln w, SSR_w = Σ w·u²",
               "statsmodels WLS llf", "Weights are relative inverse variances (Var(u_i) = σ²/w_i): the likelihood is of "
               "the observations in their own units, so it, AIC, BIC and HQ do not change when every weight is "
               "multiplied by a constant (the weighted residual scale, se_regression, does). Observations with zero "
               "weight are left out of ½ Σ ln w."),
    Definition("loglike.exact", "log likelihood", "the model's own log likelihood at the estimates",
               "statsmodels llf, arch loglikelihood"),
    Definition("k.estimated", "parameters", "the number of estimated parameters reported in params; for least squares the "
               "coefficients, not the error variance (concentrated out)", "statsmodels df_model + const, Stata e(rank)",
               "R's AIC(lm) also counts the error variance (k + 1)."),
    Definition("aic.total", "Akaike information criterion", "-2 · loglike + 2k", "statsmodels, Stata estat ic",
               "Totals, not per observation. EViews reports aic/n; R's AIC(lm) uses k + 1."),
    Definition("bic.total", "Schwarz (Bayesian) information criterion", "-2 · loglike + k · ln n", "statsmodels, Stata estat ic",
               "EViews reports bic/n."),
    Definition("hq.total", "Hannan-Quinn criterion", "-2 · loglike + 2k · ln ln n", "", "EViews reports hq/n."),
    Definition("aic.per_observation", "Akaike criterion per observation", "(-2 · loglike + 2k) / n", "EViews"),
    Definition("aic.lutkepohl", "Akaike criterion (Lütkepohl)", "ln|Σ_ml| + 2 · K · m / T, m regressors per equation",
               "statsmodels VAR, EViews and Stata varsoc lag selection", "Ranks lag orders as aic.total does for a fixed T: "
               "aic.total / T = aic.lutkepohl + K(1 + ln 2π)."),
    Definition("bic.lutkepohl", "Schwarz criterion (Lütkepohl)", "ln|Σ_ml| + ln T · K · m / T", "statsmodels VAR"),
    Definition("hq.lutkepohl", "Hannan-Quinn criterion (Lütkepohl)", "ln|Σ_ml| + 2 ln ln T · K · m / T", "statsmodels VAR"),
    Definition("fpe.lutkepohl", "final prediction error", "((T + m) / (T − m))^K · |Σ_ml|", "statsmodels VAR"),
    Definition("aic.k_plus_variance", "Akaike criterion counting the error variance", "-2 · loglike + 2(k + 1)",
               "statsmodels ARDL and ETS", "Kept as aic_backend for comparison: it is aic.total + 2."),
    Definition("bic.k_plus_variance", "Schwarz criterion counting the error variance", "-2 · loglike + (k + 1) · ln n",
               "statsmodels ARDL and ETS", "Kept as bic_backend: it is bic.total + ln n."),
    Definition("aic.gaussian_quasi", "information criterion of a Gaussian quasi-likelihood", "-2 · loglike.gaussian + 2k (AIC) or + k ln n (BIC)",
               "", "For estimators that are not Gaussian maximum likelihood (quantile regression): useful only to compare "
               "fits of the same estimator."),
    Definition("r2.centred", "R-squared", "1 − SSR / Σ(y − ȳ)² (weighted when weights are given)", "statsmodels rsquared, Stata, EViews",
               "When the equation has a constant."),
    Definition("r2.uncentred", "uncentred R-squared", "1 − SSR / Σy²", "statsmodels rsquared without a constant",
               "When the equation has no constant."),
    Definition("r2.within", "within R-squared", "1 − SSR / Σ(y − ȳ_entity)²", "Stata xtreg fe (within), linearmodels rsquared_within"),
    Definition("r2.pseudo_mcfadden", "McFadden's pseudo R-squared", "1 − loglike / loglike_null", "statsmodels prsquared, Stata"),
    Definition("r2.adjusted", "adjusted R-squared", "1 − (n − c) / df_resid · (1 − R²), c = 1 with a constant, 0 without",
               "statsmodels rsquared_adj, Stata, EViews"),
    Definition("df_resid", "residual degrees of freedom", "n − k (less the fixed effects absorbed)", "statsmodels df_resid"),
    Definition("se_regression", "standard error of the regression", "√(SSR / df_resid)", "EViews S.E. of regression, Stata root MSE"),
    Definition("durbin_watson", "Durbin-Watson statistic", "Σ(u_t − u_{t−1})² / Σu_t², the differences over pairs of consecutive "
               "calendar periods (a pair straddling a gap or an omitted period is left out), the denominator over every residual; "
               "weighted: of √w·u, zero weights left out as gaps",
               "statsmodels durbin_watson (WLS: of wresid), EViews (samples without gaps)"),
    Definition("ssr", "sum of squared residuals", "Σ w·u²"),
    Definition("nobs", "observations", "the rows estimated on, after missing values, lags and any presample"),
    Definition("backend", "as reported by the library", "the library's own value; see the result's provenance.backend"),
)

# a key's definition unless the result says otherwise (results set ``stat_definitions``)
DEFAULT_KEYS: dict[str, str] = {
    "loglike": "loglike.exact", "k": "k.estimated", "aic": "aic.total", "bic": "bic.total", "hq": "hq.total", "r2": "r2.centred",
    "r2_adj": "r2.adjusted", "r2_within": "r2.within", "pseudo_r2": "r2.pseudo_mcfadden", "df_resid": "df_resid",
    "se_regression": "se_regression", "durbin_watson": "durbin_watson", "ssr": "ssr", "nobs": "nobs",
    "aic_total": "aic.total", "bic_total": "bic.total", "hq_total": "hq.total",
    "aic_backend": "aic.k_plus_variance", "bic_backend": "bic.k_plus_variance",
}


def gaussian_loglike(ssr: float, n: int) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):  # an exact fit has ssr = 0
        return float(-n / 2 * (np.log(2 * np.pi) + np.log(ssr / n) + 1))


def weight_log_jacobian(w: Any) -> float:
    """½ Σ ln w over the positively weighted observations: what the weighted Gaussian likelihood adds for relative
    inverse-variance weights (Var(u_i) = σ²/w_i), so that it is the likelihood of the observations in their own
    units, as statsmodels' WLS (``loglike.gaussian_weighted``)."""
    w = np.asarray(w, dtype=float)
    return float(0.5 * np.sum(np.log(w[w > 0])))


def aic(loglike: float, k: float) -> float:
    """``aic.total``: -2 · loglike + 2k."""
    return float(-2 * loglike + 2 * k)


def bic(loglike: float, k: float, n: float) -> float:
    """``bic.total``: -2 · loglike + k · ln n."""
    return float(-2 * loglike + k * np.log(n))


def hq(loglike: float, k: float, n: float) -> float:
    """``hq.total``: -2 · loglike + 2k · ln ln n."""
    return float(-2 * loglike + 2 * k * np.log(np.log(n)))


def per_observation(value: float, n: float) -> float:
    """A criterion per observation, as EViews reports it."""
    return float(value / n)


def r2(ssr: float, tss: float) -> float:
    return float(1 - ssr / tss) if tss > 0 else float("nan")


def r2_adjusted(r2_value: float, n: float, df_resid: float, centred: bool) -> float:
    """Missing with no residual degrees of freedom (a penalised fit keeping as many coefficients as observations)."""
    return float(1 - (n - (1 if centred else 0)) / df_resid * (1 - r2_value)) if df_resid > 0 else float("nan")


def se_regression(ssr: float, df_resid: float) -> float:
    """Missing with no residual degrees of freedom."""
    return float(np.sqrt(ssr / df_resid)) if df_resid > 0 else float("nan")


def durbin_watson(u: np.ndarray, positions: np.ndarray | None = None, w: np.ndarray | None = None) -> float:
    """Σ(u_t − u_{t−1})² / Σu_t². ``positions``: each residual's calendar period (``_calendar.calendar_positions``);
    then only differences between consecutive calendar periods count, a pair straddling a gap (an omitted or blank
    period, or rows left out by ``where``) being dropped, as HAC lags are counted in calendar periods; the sum of
    squares is over every residual. Without positions, or without a gap, rows in order: statsmodels' number.

    ``w``: least-squares weights; the statistic is then of the transformed model's residuals sqrt(w_t) u_t
    (statsmodels WLS ``durbin_watson(wresid)``), rows with a zero weight left out, as gaps: a difference across
    one is not counted."""
    u = np.asarray(u, dtype=float)
    if w is not None:
        w = np.asarray(w, dtype=float)
        keep = np.isfinite(w) & (w > 0)
        positions = np.arange(len(u)) if positions is None else np.asarray(positions)
        u, positions = u[keep] * np.sqrt(w[keep]), positions[keep]
    d = np.diff(u)
    if positions is not None and len(positions) == len(u) and len(u) > 1:
        order = np.argsort(positions, kind="stable")
        d = np.diff(u[order])[np.diff(np.asarray(positions)[order]) == 1]
    with np.errstate(divide="ignore", invalid="ignore"):  # an exact fit has ssr = 0
        return float(np.sum(d**2) / np.sum(u**2))


def definitions(result: Any) -> dict[str, str]:
    """The definition each of ``result.stats``' keys follows (``DEFINITIONS`` explains them)."""
    stats = getattr(result, "stats", None)
    if not isinstance(stats, Mapping):
        return {}
    own = dict(getattr(type(result), "stat_definitions", {}) or {})
    out = {}
    for key in stats:
        if key in own:
            out[key] = own[key]
        elif key in DEFAULT_KEYS:
            out[key] = DEFAULT_KEYS[key]
    if "r2" in out and out["r2"] == "r2.centred" and not _centred(result):
        out["r2"] = "r2.uncentred"
    if "loglike" in stats and out.get("loglike") == "loglike.exact" and _least_squares(result):
        out["loglike"] = "loglike.gaussian_weighted" if getattr(result, "weights", None) else "loglike.gaussian"
    if _quasi(result):  # quantile, robust regression and shrinkage: a Gaussian quasi-likelihood of their residuals
        for key, value in (("loglike", "loglike.gaussian"), ("aic", "aic.gaussian_quasi"), ("bic", "aic.gaussian_quasi")):
            if key in out:
                out[key] = value
    return out


def _quasi(result: Any) -> bool:
    return getattr(getattr(result, "method", None), "kind", "") in ("quantile", "robust", "shrinkage")


def _centred(result: Any) -> bool:
    eq = getattr(result, "equation", None)
    return bool(getattr(eq, "intercept", True)) if eq is not None else True


def _least_squares(result: Any) -> bool:
    return getattr(getattr(result, "method", None), "kind", "") in ("ls", "iv")
