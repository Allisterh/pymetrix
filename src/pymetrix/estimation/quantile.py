"""Quantile regression (Koenker and Bassett 1978), computed by statsmodels' QuantReg or as an exact linear programme.

    Equation("wage ~ educ + exper").fit(data, method=Quantile(q=0.9))     # the 90th percentile
    Equation("y ~ a + b").fit(data, method=Quantile(q=0.05, restrictions="a + b = 1", bounds={"a": (0, 1)}))
    quantile_process(Equation("wage ~ educ + exper"), data).plot()         # coefficients across quantiles

Least squares models the conditional mean; quantile regression models a conditional quantile,
by minimising the sum of absolute residuals weighted q above and 1 - q below the line. It is
robust to outliers in the dependent variable and shows whether a regressor matters more at
the top or the bottom of the distribution (for example, whether downside risks to growth
depend on financial conditions: "growth at risk"). Standard errors are statsmodels' robust
sandwich by default (one kernel density estimate at zero, with each observation weighted by
the sign of its residual), or the iid form, or ``vcov="nid"``: Hendricks and Koenker's (1992)
sandwich, with each observation's error density estimated from the fitted quantiles at q - h
and q + h (quantreg's ``se="nid"``; it uses the exact solver).

``solver="highs"`` solves the linear programme min q 1'u + (1 - q) 1'v subject to X b + u - v = y, u, v >= 0 exactly,
with sparse constraint blocks, by SciPy's HiGHS; it is the solver whenever ``restrictions`` (linear equalities in the
coefficients, in the text form least squares takes: "a + b = 1") or ``bounds`` (a box for each coefficient named) are
given, as Koenker and Ng (2005) impose them. Its standard errors are the same kernel sandwich, not adjusted for the
constraints (a note says so); a bootstrap is the honest band under constraints.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

import numpy as np
import pandas as pd

from .._api import api
from ..errors import SpecificationError
from ..adapters import require
from ..adapters import statsmodels as statsmodels_adapter
from ..adapters.base import AdapterSpec, BackendOptions, check_backend_options, with_backend
from ..forms import Widget
from ..errors import ModelError
from .._maturity import maturity
from .._positional import positional

if TYPE_CHECKING:
    from ..data import Dataset
    from .equation import Equation
    from .fitted import FittedEquation

__all__ = ["Quantile", "QuantileProcess", "quantile_lp", "quantile_process", "quantile_vcov"]


def quantile_lp(y: Any, X: Any, q: float, R: Any = None, r: Any = None, bounds: Any = None,
                penalty: Any = None) -> tuple[np.ndarray, float]:
    """``(b, objective)``: argmin_b sum_t rho_q(y_t - x_t'b) + sum_j penalty_j |b_j| subject to R b = r and
    lower <= b <= upper (``bounds``: one (lower, upper) pair per coefficient, None for no bound), as the linear programme
    min q 1'u + (1 - q) 1'v + penalty's = s.t. X b + u - v = y, -s <= b <= s, u, v, s >= 0, with sparse blocks, solved
    by HiGHS. ``penalty`` (one weight per coefficient, 0 for none) is Koenker's (2004) L1 penalty, as quantreg's
    ``rq.fit.lasso`` with a vector lambda; the objective returned includes it. ``X`` may be a SciPy sparse matrix."""
    from scipy import optimize, sparse

    y = np.asarray(y, float)
    Xs = sparse.csr_matrix(X) if sparse.issparse(X) else sparse.csr_matrix(np.asarray(X, float))
    n, k = Xs.shape
    lam = np.zeros(k) if penalty is None else np.asarray(penalty, float).ravel()
    if lam.shape != (k,) or np.any(lam < 0):
        raise SpecificationError("penalty is one weight, 0 or more, per coefficient")
    pen = np.flatnonzero(lam > 0)
    m = len(pen)
    c = np.r_[np.zeros(k), np.full(n, q), np.full(n, 1 - q), lam[pen]]
    eye = sparse.identity(n, format="csr")
    A = sparse.hstack([Xs, eye, -eye, sparse.csr_matrix((n, m))], format="csr")
    b = y
    if R is not None and len(R):
        R = np.atleast_2d(np.asarray(R, float))
        A = sparse.vstack([A, sparse.hstack([sparse.csr_matrix(R), sparse.csr_matrix((len(R), 2 * n + m))])], format="csr")
        b = np.r_[y, np.asarray(r, float)]
    A_ub = b_ub = None
    if m:  # b_j - s_j <= 0 and -b_j - s_j <= 0: s_j >= |b_j|
        sel = sparse.csr_matrix((np.ones(m), (np.arange(m), pen)), shape=(m, k))
        s = sparse.identity(m, format="csr")
        gap = sparse.csr_matrix((m, 2 * n))
        A_ub = sparse.vstack([sparse.hstack([sel, gap, -s]), sparse.hstack([-sel, gap, -s])], format="csr")
        b_ub = np.zeros(2 * m)
    box = list(bounds) if bounds is not None else [(None, None)] * k
    res = optimize.linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A, b_eq=b, bounds=box + [(0, None)] * (2 * n + m), method="highs")
    if not res.success:
        raise ModelError(f"the quantile regression's linear programme failed: {res.message}")
    return np.asarray(res.x[:k], float), float(res.fun)


PANEL_EFFECTS = ("dummies", "canay")


def canay_effects(y: Any, X: Any, groups: Any) -> np.ndarray:
    """Canay's (2011) first step: each group's fixed effect from the within (mean) regression, ybar_i - xbar_i'b."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    g = np.asarray(groups, int)
    N = int(g.max()) + 1
    count = np.maximum(np.bincount(g, minlength=N), 1).astype(float)  # an absent group: 0 / 1, masked by the caller
    ym = np.bincount(g, y, minlength=N) / count
    Xm = np.column_stack([np.bincount(g, X[:, j], minlength=N) for j in range(X.shape[1])]) / count[:, None] if X.shape[1] else np.zeros((N, 0))
    if X.shape[1]:
        beta = np.linalg.lstsq(X - Xm[g], y - ym[g], rcond=None)[0]
    else:
        beta = np.zeros(0)
    return ym - Xm @ beta


def panel_quantile_lp(y: Any, X: Any, groups: Any, q: float, fixed_effects: str = "dummies", penalty: float = 0.0,
                      R: Any = None, r: Any = None, bounds: Any = None, shift: Any = None,
                      n_groups: int | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """``(b, effects, objective)``: a panel quantile regression y_it = a_i(q) + x_it'b(q) + u at quantile ``q``, with
    ``groups`` the entity of each row (0, 1, ...). ``fixed_effects`` "dummies" solves one linear programme with a dummy
    per entity (Koenker 2004 with no penalty, as quantreg's ``rq`` with ``factor(entity)``); with ``penalty`` > 0 the
    design has a constant and every dummy, and the dummies' coefficients are shrunk towards zero by
    ``penalty * sum_i |a_i|`` (Koenker 2004; ``rq.fit.lasso``). "canay" subtracts each entity's mean effect (Canay 2011's
    first step, ``canay_effects``, or ``shift`` when given) and runs a pooled quantile regression with a constant.
    ``effects`` are each entity's intercept at ``q`` (NaN for an entity with no rows, when ``n_groups`` counts it);
    ``R b = r`` and ``bounds`` constrain ``b`` alone. quantreg's ``rq.fit.lasso`` minimises twice the check loss, so
    its ``lambda`` is twice ``penalty``."""

    y = np.asarray(y, float)
    X = np.asarray(X, float)
    g = np.asarray(groups, int)
    n, k = X.shape
    N = int(g.max()) + 1 if n_groups is None else int(n_groups)
    present = np.bincount(g, minlength=N) > 0
    b, a, obj = _panel_lp(y, X, g, N, q, fixed_effects, penalty, R, r, bounds, shift)
    return b, np.where(present, a, np.nan), obj


def _panel_lp(y: np.ndarray, X: np.ndarray, g: np.ndarray, N: int, q: float, fixed_effects: str, penalty: float, R: Any,
              r: Any, bounds: Any, shift: Any) -> tuple[np.ndarray, np.ndarray, float]:
    from scipy import sparse

    n, k = X.shape
    if fixed_effects not in PANEL_EFFECTS:
        raise SpecificationError(f"fixed_effects is one of {', '.join(PANEL_EFFECTS)}; got {fixed_effects!r}")
    D = sparse.csr_matrix((np.ones(n), (np.arange(n), g)), shape=(n, N))
    Rk = None if R is None or not len(R) else np.atleast_2d(np.asarray(R, float))
    box = list(bounds) if bounds is not None else [(None, None)] * k
    if fixed_effects == "canay":
        a = np.zeros(N)
        if shift is None:
            a[: int(g.max()) + 1] = canay_effects(y, X, g)
        else:
            a = np.asarray(shift, float)
        Z = np.column_stack([np.ones(n), X])
        RR = None if Rk is None else np.hstack([np.zeros((len(Rk), 1)), Rk])
        coef, obj = quantile_lp(y - a[g], Z, q, RR, r, [(None, None), *box])
        return coef[1:], coef[0] + a, obj
    if penalty and penalty > 0:
        Z = sparse.hstack([sparse.csr_matrix(np.column_stack([np.ones(n), X])), D], format="csr")
        RR = None if Rk is None else np.hstack([np.zeros((len(Rk), 1)), Rk, np.zeros((len(Rk), N))])
        lam = np.r_[np.zeros(1 + k), np.full(N, float(penalty))]
        coef, obj = quantile_lp(y, Z, q, RR, r, [(None, None), *box, *[(None, None)] * N], penalty=lam)
        return coef[1:1 + k], coef[0] + coef[1 + k:], obj
    Z = sparse.hstack([sparse.csr_matrix(X), D], format="csr")
    RR = None if Rk is None else np.hstack([Rk, np.zeros((len(Rk), N))])
    coef, obj = quantile_lp(y, Z, q, RR, r, [*box, *[(None, None)] * N])
    return coef[:k], coef[k:], obj


def quantile_vcov(y: np.ndarray, X: np.ndarray, beta: np.ndarray, q: float, vcov: str = "robust", kernel: str = "epa",
                  bandwidth: str = "hsheather") -> np.ndarray:
    """The covariance statsmodels' QuantReg reports for coefficients ``beta``: the robust sandwich (or the iid form),
    with the error density at zero from a kernel estimate (Hall-Sheather, Bofinger or Chamberlain bandwidth)."""
    qr = require("statsmodels.regression.quantile_regression")
    from scipy import stats as sps

    n = len(y)
    e = y - X @ beta
    iqre = np.percentile(e, 75) - np.percentile(e, 25)
    h = {"hsheather": qr.hall_sheather, "bofinger": qr.bofinger, "chamberlain": qr.chamberlain}[bandwidth](n, q)
    h = min(np.std(y), iqre / 1.34) * (sps.norm.ppf(q + h) - sps.norm.ppf(q - h))
    fhat0 = 1.0 / (n * h) * np.sum(qr.kernels[kernel](e / h))
    xtxi = np.linalg.pinv(X.T @ X)
    if vcov == "robust":
        d = np.where(e > 0, (q / fhat0) ** 2, ((1 - q) / fhat0) ** 2)
        return xtxi @ ((X.T * d) @ X) @ xtxi
    return (1.0 / fhat0) ** 2 * q * (1 - q) * xtxi


def quantile_nid_vcov(y: np.ndarray, X: np.ndarray, q: float, bandwidth: str = "hsheather", R: Any = None, r: Any = None,
                      bounds: Any = None) -> tuple[np.ndarray, int]:
    """Hendricks and Koenker's (1992) sandwich q (1 - q) (X'FX)^-1 X'X (X'FX)^-1 (Koenker 2005, section 3.4), where F
    holds each observation's error density at its q-th quantile, estimated as 2h over the difference of its fitted
    values at quantiles q + h and q - h (both fitted exactly; h by the bandwidth rule, in quantile units, halved until
    q - h and q + h lie inside (0, 1)). Where the two fitted quantiles cross the density is set to zero. Returns the
    covariance and the number of observations whose density was set to zero."""
    qr = require("statsmodels.regression.quantile_regression")
    n = len(y)
    h = float({"hsheather": qr.hall_sheather, "bofinger": qr.bofinger, "chamberlain": qr.chamberlain}[bandwidth](n, q))
    while q - h <= 0 or q + h >= 1:
        h /= 2
    upper, _ = quantile_lp(y, X, q + h, R, r, bounds)
    lower, _ = quantile_lp(y, X, q - h, R, r, bounds)
    spread = X @ (upper - lower)
    density = np.maximum(0.0, 2 * h / (spread - np.sqrt(np.finfo(float).eps)))  # the small shift keeps a zero spread finite
    fxx_inv = np.linalg.pinv((X.T * density) @ X)
    return q * (1 - q) * fxx_inv @ (X.T @ X) @ fxx_inv, int(np.sum(spread <= 0))


@positional()
@dataclass(frozen=True)
class Quantile:
    """Quantile regression at quantile ``q`` (0.5: median regression).

    A coefficient is the regressor's effect on the q-th quantile of the outcome given the regressors, not on its
    mean; estimating several quantiles (``quantile_process``) shows whether a regressor shifts the whole
    distribution or stretches one tail. The estimates are robust to outliers in the dependent variable, not to
    outliers in the regressors. The standard errors rest on an estimate of the errors' density at the quantile:
    the kernel and the bandwidth rule set that estimate and change the standard errors only, which become less
    reliable at extreme quantiles in small samples, where few observations lie beyond the line. The pseudo
    R-squared is one minus the ratio of the check loss to that of the quantile alone; it is not comparable with
    a least-squares R-squared.
    """

    maturity: ClassVar[str] = "stable"
    example: ClassVar[str] = """
        from pymetrix import Dataset, Equation, Quantile

        card = Dataset.example("card")
        eq = Equation("lwage ~ educ + exper + black")
        print(eq.fit(card, method=Quantile()).summary())         # median regression: effects on the median log wage
        print(eq.fit(card, method=Quantile(q=0.9)).summary())    # on the 90th percentile: compare educ and black with the median
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("coef, std err, t", ("effects on the q-th conditional quantile of the outcome; compare them across q to see "
                              "which part of the distribution a regressor moves")),
        ("Quantile q; standard errors", ("the note gives q and how the standard errors were made: robust or iid, with "
                                         "the kernel and bandwidth of the density estimate")),
        ("Pseudo R-squared", ("one minus the check loss relative to that of the quantile alone; not comparable with a "
                              "least-squares R-squared")),
        ("Log likelihood, criteria", ("Gaussian values from the residuals, as for least squares; they are not the "
                                      "quantile objective, so do not choose q or models by them")),
        ("fit.stats", "q, pseudo_r2, ssr, se_regression, loglike, aic, bic, hq, nobs and df_resid"),
    )

    label: ClassVar[str] = "Quantile regression"
    kind: ClassVar[str] = "quantile"
    topics: ClassVar[tuple[str, ...]] = ("quantile-regression",)
    references: ClassVar[tuple[str, ...]] = (
        "Koenker, R. and Bassett, G. (1978). Regression quantiles. Econometrica 46(1), 33-50. doi:10.2307/1913643",
    )
    requires: ClassVar[tuple[str, ...]] = ("statsmodels",)
    wraps: ClassVar[str] = "statsmodels.regression.quantile_regression.QuantReg"

    q: Annotated[float, Widget("number", min=0.01, max=0.99, step=0.05, help="the quantile, e.g. 0.5 for the median")] = 0.5
    vcov: Annotated[Literal["robust", "iid", "nid"], Widget("choice", help="robust: sandwich weighting each residual by its sign; iid: assumes identically distributed errors; nid: Hendricks-Koenker sandwich, each observation's error density from the fitted quantiles at q - h and q + h (as quantreg's se='nid')")] = "robust"
    kernel: Annotated[Literal["epa", "gau", "cos", "par"], Widget("choice", advanced=True, help="kernel of the error-density estimate behind the standard errors: Epanechnikov, Gaussian, cosine, Parzen")] = "epa"
    bandwidth: Annotated[Literal["hsheather", "bofinger", "chamberlain"], Widget("choice", advanced=True, help="bandwidth rule of that density estimate (Hall-Sheather, Bofinger or Chamberlain); affects the standard errors only")] = "hsheather"
    backend_options: Annotated[BackendOptions, Widget("", advanced=True, help="other statsmodels arguments; model.x for the constructor")] = field(default_factory=dict)
    solver: Annotated[Literal["statsmodels", "highs"], Widget("choice", advanced=True, help="statsmodels: QuantReg's iteratively reweighted least squares; highs: the exact linear programme (needed for restrictions and bounds)")] = "statsmodels"
    restrictions: Annotated[tuple[str, ...], Widget("text", advanced=True, help="linear equalities in the coefficients, e.g. a + b = 1 (solved as a linear programme)")] = ()
    bounds: Annotated[Any, Widget("hidden", advanced=True, help="a box for coefficients: {name: (lower, upper)}, None for no bound")] = None

    adapter_spec: ClassVar[AdapterSpec] = statsmodels_adapter.QUANTREG

    def __post_init__(self) -> None:
        check_backend_options(self)
        if not 0 < self.q < 1:
            raise SpecificationError("q must be between 0 and 1")
        if self.solver not in ("statsmodels", "highs"):
            raise SpecificationError(f"solver is 'statsmodels' or 'highs'; got {self.solver!r}")
        if self.vcov not in ("robust", "iid", "nid"):
            raise SpecificationError(f"vcov is 'robust', 'iid' or 'nid'; got {self.vcov!r}")
        if isinstance(self.restrictions, str):
            object.__setattr__(self, "restrictions", (self.restrictions,))
        else:
            object.__setattr__(self, "restrictions", tuple(self.restrictions or ()))
        if self.bounds is not None:
            object.__setattr__(self, "bounds", {str(k): tuple(v) for k, v in dict(self.bounds).items()})

    @property
    def exact(self) -> bool:
        """Whether the fit is the linear programme (asked for, or needed by restrictions, bounds or nid errors)."""
        return self.solver == "highs" or bool(self.restrictions) or bool(self.bounds) or self.vcov == "nid"

    def estimate(self, eq: Equation, data: Dataset, *, span: Any = None, where: str | None = None, weights: str | None = None,
                 missing: str = "drop") -> FittedEquation:
        from .design import linear_design, ls_stats, provenance
        from .fitted import FittedEquation
        from .params import point

        if weights:
            raise SpecificationError("quantile regression does not take weights")
        if eq.form != "linear" or eq.fixed_effects:
            raise SpecificationError("quantile regression needs a linear-form equation without fe()")
        qr = require("statsmodels.regression.quantile_regression")
        d = linear_design(eq, data, span, where, None, missing)
        from .methods import _check_rank

        _check_rank(d.X, d.names, "regressors")  # as least squares: a dummy that is 0 over the sample has no estimate
        if self.exact:
            return self._exact(eq, data, d)
        with statsmodels_adapter.ADAPTER.run(self.adapter_spec, self) as run:
            model = run.call("model", qr.QuantReg, d.y, d.X)
            res = run.call("fit", model.fit, q=self.q, vcov=self.vcov, kernel=self.kernel, bandwidth=self.bandwidth)
        beta = np.asarray(res.params, float)
        u = d.y - d.X @ beta
        n, k = d.X.shape
        stats = ls_stats(d.y, u, None, k, n - k, eq.intercept, data.kind == "time_series", False, d.index)
        stats.pop("r2", None), stats.pop("r2_adj", None)
        stats.update({"q": self.q, "pseudo_r2": float(res.prsquared), "df_resid": float(n - k)})
        prov = with_backend(provenance(eq, self, data, d.index, d.dropped), run.record)
        return FittedEquation(eq, point(d.names, beta, np.asarray(res.cov_params(), float)), self,
                              resid=pd.Series(u, index=d.index, name="resid"), fitted=pd.Series(d.y - u, index=d.index, name="fitted"),
                              stats=stats, provenance=prov, design=pd.DataFrame(d.X, index=d.index, columns=d.names),
                              extra={"notes": [f"Quantile {self.q:g}; standard errors {self.vcov} ({self.kernel} kernel, {self.bandwidth} bandwidth)"]})


    def _exact(self, eq: Equation, data: Dataset, d: Any) -> FittedEquation:
        from .design import ls_stats, provenance
        from .fitted import FittedEquation
        from .params import point
        from .restrictions import linear_restrictions

        names = list(d.names)
        R, r, texts = linear_restrictions(list(self.restrictions), names) if self.restrictions else (None, None, [])
        box = [(None, None)] * len(names)
        for name, (lo, hi) in (self.bounds or {}).items():
            if name not in names:
                raise SpecificationError(f"bounds name {name!r}, which is not a coefficient; coefficients are {names}")
            if lo is not None and hi is not None and lo > hi:
                raise SpecificationError(f"the bounds of {name} are ({lo}, {hi}): the lower is above the upper")
            box[names.index(name)] = (lo, hi)
        beta, objective = quantile_lp(d.y, d.X, self.q, R, r, box)
        crossed = 0
        if self.vcov == "nid":
            cov, crossed = quantile_nid_vcov(d.y, d.X, self.q, self.bandwidth, R, r, box)
        else:
            cov = quantile_vcov(d.y, d.X, beta, self.q, self.vcov, self.kernel, self.bandwidth)
        u = d.y - d.X @ beta
        n, k = d.X.shape
        stats = ls_stats(d.y, u, None, k, n - k, eq.intercept, data.kind == "time_series", False, d.index)
        stats.pop("r2", None), stats.pop("r2_adj", None)
        qy = np.quantile(d.y, self.q, method="inverted_cdf") if eq.intercept else 0.0
        base = float(np.sum(np.where(d.y - qy >= 0, self.q, self.q - 1) * (d.y - qy)))
        stats.update({"q": self.q, "pseudo_r2": float(1 - objective / base) if base > 0 else np.nan, "df_resid": float(n - k),
                      "objective": objective})
        how = (f"nid (Hendricks-Koenker, {self.bandwidth} bandwidth)" if self.vcov == "nid"
               else f"{self.vcov} ({self.kernel} kernel, {self.bandwidth} bandwidth)")
        notes = [f"Quantile {self.q:g}; exact linear programme (HiGHS); standard errors {how}"]
        if crossed:
            notes.append(f"{crossed} observations' fitted quantiles at q - h and q + h crossed: their densities were set to zero")
        if texts or self.bounds:
            held = [*texts, *(f"{lo if lo is not None else '-inf'} <= {n_} <= {hi if hi is not None else 'inf'}" for n_, (lo, hi) in (self.bounds or {}).items())]
            notes.append(f"Constrained: {'; '.join(held)}; the standard errors are not adjusted for the constraints (bootstrap for bands)")
        prov = provenance(eq, self, data, d.index, d.dropped)
        return FittedEquation(eq, point(d.names, beta, cov), self,
                              resid=pd.Series(u, index=d.index, name="resid"), fitted=pd.Series(d.y - u, index=d.index, name="fitted"),
                              stats=stats, provenance=prov, design=pd.DataFrame(d.X, index=d.index, columns=d.names),
                              extra={"notes": notes})


@dataclass(frozen=True, eq=False)
class QuantileProcess:
    """Coefficients across quantiles, with OLS for comparison."""

    fits: dict[float, Any]
    ols: Any
    alpha: float = 0.1

    def table(self) -> Any:
        from ..output import Table

        names = list(self.ols.params.names)
        rows = []
        for q, fit in self.fits.items():
            rows.append([q, *[fit.params[n] for n in names]])
        rows.append(["OLS", *[self.ols.params[n] for n in names]])
        return Table(["quantile", *names], rows, title="Coefficients by quantile")

    def plot(self, coefficients: Sequence[str] | None = None) -> Any:
        """Each coefficient across quantiles with a (1 - alpha) band, and the OLS estimate as a dashed line. The band
        at each quantile is that fit's ``params.interval(alpha)``: Student's t on the residual degrees of freedom, as
        the quantile regression's summary, so the plot and the table agree."""
        from ..figures import Band, Figure, Line, Panel, Rule

        names = list(coefficients) if coefficients else list(self.ols.params.names)
        qs = pd.Index(list(self.fits), name="quantile")
        bounds = [f.params.interval(self.alpha) for f in self.fits.values()]
        panels = []
        for n in names:
            est = pd.Series([f.params[n] for f in self.fits.values()], index=qs)
            lower = pd.Series([b.loc[n, "lower"] for b in bounds], index=qs)
            upper = pd.Series([b.loc[n, "upper"] for b in bounds], index=qs)
            panels.append(Panel((Band(lower, upper, f"{1 - self.alpha:.0%}"), Line(est, "quantile regression"),
                                 Rule(float(self.ols.params[n]), style="--", color="#D55E00")), title=n, xlabel="quantile"))
        return Figure(tuple(panels), columns=2 if len(panels) > 1 else 1)

    @property
    def provenance(self) -> Any:
        """Least squares' provenance (every quantile is fitted on the same sample), with the quantiles as the method and
        each fit's warnings, once, with the quantiles where they arose."""
        from dataclasses import replace

        prov = self.ols.provenance
        if prov is None:
            return None
        where: dict[str, list[str]] = {}
        for q, fit in self.fits.items():
            for text in (fit.provenance.warnings if fit.provenance is not None else ()):
                where.setdefault(text, []).append(f"{q:g}")
        first = next(iter(self.fits.values()), None)
        return replace(prov, method={"type": "quantile process", "quantiles": [float(q) for q in self.fits],
                                     **({"refit": {k: v for k, v in first.provenance.method.items() if k != "q"}}
                                        if first is not None and first.provenance else {})},
                       warnings=(*prov.warnings, *(f"{t} (quantile{'s' if len(qs) > 1 else ''} {', '.join(qs)})" for t, qs in where.items())))

    def __repr__(self) -> str:
        return f"<QuantileProcess {len(self.fits)} quantiles: {self.ols.equation.text}>"


@maturity("beta")
@api("pymetrix:quantile_process")
def quantile_process(eq: Equation, data: Dataset, quantiles: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
                     span: Any = None, vcov: str = "robust", alpha: float = 0.1) -> QuantileProcess:
    """Quantile regressions at each of ``quantiles``, with least squares for comparison."""
    from .methods import OLS

    fits = {float(q): eq.fit(data, span=span, method=Quantile(q=q, vcov=vcov)) for q in quantiles}  # type: ignore[arg-type]
    return QuantileProcess(fits, eq.fit(data, span=span, method=OLS()), alpha)


def _register() -> None:
    from ..plugins import register

    register("methods", Quantile, name="quantile")


_register()
