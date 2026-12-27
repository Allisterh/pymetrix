"""General-to-specific model selection (GETS) and indicator saturation (IIS, SIS).

    sel = gets("y ~ y[-1] + y[-2] + x + x[-1] + z + z[-1]", data)            # from a general unrestricted model
    sel.fit                     # the final model: a FittedEquation, refitted on the GUM's sample
    sel.summary()               # what was kept and why
    sel.paths()                 # each path's deletions, in order, with the test that allowed or blocked each one
    sel.terminals()             # the terminal models with their information criteria; the one chosen
    sat = isat("y ~ y[-1] + x", data, iis=True, sis=True, t_pval=0.01)       # outliers and breaks
    sat.indicators()            # the retained impulse and step indicators: dates and coefficients

The search follows Hendry and Doornik's Autometrics and Pretis, Reade and Sucarrat's R package ``gets``. From the GUM
(least squares), each insignificant term (two-sided t-test p-value above ``t_pval``) starts a path; along a path the
least significant remaining term is deleted, one at a time, as long as the reduced model passes the checks:

- the encompassing (backtesting) test against the GUM: the F test that the coefficients of every term deleted so far
  are zero, on the GUM's estimates (the Wald test a restricted least-squares fit reports), at ``wald_pval``;
- the diagnostic battery at ``diag_pval``: Breusch-Godfrey's F form (``"autocorrelation"``), Engle's ARCH LM
  (``"arch"``), Jarque-Bera (``"normality"``), White (``"white"``), Breusch-Pagan (``"breusch_pagan"``) and RESET
  (``"reset"``), each the test of ``pymetrix.stats`` run on the reduced model.

A deletion that fails a check is undone and that term is kept on the path (backtracking); the next least significant
is tried. A path ends when every remaining term is significant, kept (``keep``) or blocked: its model is terminal. A
path that reaches a model an earlier path went through ends there too, with that path's terminal (as ``gets`` does).
The empty model (only the kept terms) is tried first and is a terminal if it passes. The terminal models' union is
reported, and the final model is the terminal with the smallest information criterion (``ic``). If the GUM itself
fails a diagnostic, that check is dropped from the search with a warning, as ``gets`` does. Everything is
deterministic: ties are broken by the terms' order in the GUM.

Indicator saturation (Hendry, Johansen and Santos 2008; Castle, Doornik, Hendry and Pretis 2015) adds an impulse
indicator ``pulse("date")`` for every observation (IIS) and/or a step indicator ``step("date")`` for every date but
the first (SIS), more indicators than observations. They are split into blocks (``blocks``, two by default: the
split-half approach), GETS selects among each block's indicators with the GUM's regressors kept, and a final GETS
selects among the union of the indicators each block retained. Under the null of no outliers or breaks a share close
to ``t_pval`` of the indicators is retained (the gauge; Johansen and Nielsen 2009). The final model is an equation
with the retained indicators written as terms, so it can be refitted, forecast and reported as any other.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from pymetrix._lazy import stats as sps

from ._api import api
from .errors import SpecificationError
from .output import Table
from ._maturity import maturity

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["DIAGNOSTICS", "GetsSelection", "IndicatorSaturation", "gets", "isat"]

# the diagnostic checks GETS can run on each reduced model: name -> (description, which p-value)
DIAGNOSTICS: dict[str, str] = {
    "autocorrelation": "Breusch-Godfrey (F form)",
    "arch": "ARCH LM",
    "normality": "Jarque-Bera",
    "white": "White",
    "breusch_pagan": "Breusch-Pagan",
    "reset": "RESET",
}
_ALIASES = {"heteroskedasticity": "white", "ar": "autocorrelation", "serial_correlation": "autocorrelation",
            "jarque_bera": "normality", "breusch_godfrey": "autocorrelation"}
_IC = ("bic", "aic", "hq")


def _special() -> Any:
    import scipy.special

    return scipy.special


class GetsWarning(UserWarning):
    """A note about the search: a diagnostic the GUM fails, dropped from the battery."""


def _diagnostic_names(diagnostics: Any) -> tuple[str, ...]:
    if diagnostics is None:
        return ()
    if isinstance(diagnostics, str):
        diagnostics = [d.strip() for d in diagnostics.split(",") if d.strip()]
    out = []
    for d in diagnostics:
        name = _ALIASES.get(str(d).lower(), str(d).lower())
        if name not in DIAGNOSTICS:
            raise SpecificationError(f"unknown diagnostic {d!r}; use {', '.join(DIAGNOSTICS)}")
        if name not in out:
            out.append(name)
    return tuple(out)


def _run_diagnostic(name: str, fit: Any, ar_lags: int, arch_lags: int) -> tuple[float, float]:
    """(statistic, p-value) of diagnostic ``name`` on ``fit``: the test of ``pymetrix.stats`` run on the fit."""
    from .stats import ARCH, RESET, BreuschGodfrey, BreuschPagan, JarqueBera, White

    if name == "autocorrelation":
        r = BreuschGodfrey(lags=ar_lags).run(fit)
        return float(r.details["F"]), float(r.details["F p-value"])
    test = {"arch": ARCH(lags=arch_lags), "normality": JarqueBera(), "white": White(), "breusch_pagan": BreuschPagan(),
            "reset": RESET()}[name]
    r = test.run(fit)
    return float(r.statistic), float(r.p_value)


# -- the search ---------------------------------------------------------------------------------------------------------

class _Search:
    """The GUM's data and every reduced model's fit and checks, cached by the set of columns kept."""

    def __init__(self, y: np.ndarray, X: np.ndarray, names: Sequence[str], index: pd.Index, keep: set[int], t_pval: float,
                 wald_pval: float, diag_pval: float, diagnostics: Sequence[str], ar_lags: int, arch_lags: int, ic: str) -> None:
        self.y, self.X, self.names, self.index = y, X, list(names), index
        self.keep, self.t_pval, self.wald_pval, self.diag_pval = keep, t_pval, wald_pval, diag_pval
        self.diagnostics, self.ar_lags, self.arch_lags, self.ic = list(diagnostics), ar_lags, arch_lags, ic
        self.n, self.K = X.shape
        self._fits: dict[frozenset[int], dict[str, Any]] = {}
        self._checks: dict[frozenset[int], dict[str, float]] = {}
        scale = np.sqrt(np.sum(X**2, axis=0))
        self._scale = np.where(scale > 0, scale, 1.0)
        self._Xs = X / self._scale
        self._xtx, self._xty, self._yy = self._Xs.T @ self._Xs, self._Xs.T @ y, float(y @ y)
        gum = self.ols(frozenset(range(self.K)))
        beta = np.linalg.lstsq(X, y, rcond=None)[0]  # the GUM exactly, for the encompassing test
        u = y - X @ beta
        self.beta_gum, self.df_gum = beta, gum["df"]
        self.cov_gum = float(u @ u) / gum["df"] * np.linalg.pinv(X.T @ X)
        self.fits_run = 0

    def ols(self, cols: frozenset[int]) -> dict[str, Any]:
        """Least squares on the columns ``cols``: coefficients, classic covariance, t-test p-values and criteria."""
        found = self._fits.get(cols)
        if found is not None:
            return found
        from .estimation import criteria

        idx = sorted(cols)
        n = self.n
        if not idx:
            ssr = float(self.y @ self.y)
            out = {"cols": idx, "beta": np.zeros(0), "cov": np.zeros((0, 0)), "p": np.zeros(0), "t": np.zeros(0), "ssr": ssr, "df": n}
        else:
            df = n - len(idx)
            if df <= 0:
                raise SpecificationError(f"the GUM has {len(idx)} regressors and only {n} observations")
            # the cross products, computed once, scaled to unit diagonal (the search only ranks and tests terms; the
            # final model is refitted by Equation.fit)
            A = self._xtx[np.ix_(idx, idx)]
            try:
                inv = np.linalg.inv(A)
                beta = inv @ self._xty[idx]
            except np.linalg.LinAlgError:
                inv = np.linalg.pinv(A)
                beta = inv @ self._xty[idx]
            ssr = max(float(self._yy - beta @ self._xty[idx]), 0.0)
            if ssr <= 1e-10 * self._yy:  # cancellation: the exact residuals
                u = self.y - self._Xs[:, idx] @ beta
                ssr = float(u @ u)
            beta = beta / self._scale[idx]
            cov = ssr / df * inv / np.outer(self._scale[idx], self._scale[idx])
            with np.errstate(divide="ignore", invalid="ignore"):
                t = beta / np.sqrt(np.diag(cov))
            p = 2 * _special().stdtr(df, -np.abs(t))
            out = {"cols": idx, "beta": beta, "cov": cov, "p": np.nan_to_num(p, nan=1.0), "t": t, "ssr": ssr, "df": df}
        loglike = criteria.gaussian_loglike(out["ssr"], n)
        k = len(idx)
        out.update(loglike=loglike, aic=criteria.aic(loglike, k), bic=criteria.bic(loglike, k, n), hq=criteria.hq(loglike, k, n))
        self._fits[cols] = out
        return out

    def pvalues(self, cols: frozenset[int]) -> dict[int, float]:
        f = self.ols(cols)
        return dict(zip(f["cols"], map(float, f["p"])))

    def fit_object(self, cols: frozenset[int]) -> Any:
        """The reduced model as a ``FittedEquation`` (``pymetrix.ols`` on the columns), for the diagnostic tests."""
        from .estimation.direct import ols

        idx = sorted(cols)
        X = pd.DataFrame(self.X[:, idx], index=self.index, columns=[f"x{j}" for j in idx])
        return ols(pd.Series(self.y, index=self.index, name="y"), X, constant=False)

    def encompassing(self, cols: frozenset[int]) -> float:
        """The p-value of the F test, on the GUM, that the coefficients of the columns not in ``cols`` are zero."""
        from .estimation.methods import restriction_test

        gone = [j for j in range(self.K) if j not in cols]
        if not gone:
            return 1.0
        R = np.zeros((len(gone), self.K))
        R[np.arange(len(gone)), gone] = 1.0
        test = restriction_test((R, np.zeros(len(gone)), []), self.beta_gum, self.cov_gum, self.df_gum)
        return float(test.get("restrictions_f_pvalue", 0.0))

    def checks(self, cols: frozenset[int], gum: bool = False) -> dict[str, float]:
        """p-values of the encompassing test and of each diagnostic on the model of ``cols`` (computed in order, and
        stopping at the first that fails, unless ``gum``)."""
        found = self._checks.get(cols)
        if found is not None:
            return found
        out: dict[str, float] = {}
        if not gum:
            out["encompassing"] = self.encompassing(cols)
            if out["encompassing"] < self.wald_pval:
                self._checks[cols] = out
                return out
        if self.diagnostics and cols:
            fit = self.fit_object(cols)
            self.fits_run += 1
            for name in self.diagnostics:
                try:
                    out[name] = _run_diagnostic(name, fit, self.ar_lags, self.arch_lags)[1]
                except (SpecificationError, np.linalg.LinAlgError, ValueError):
                    out[name] = np.nan
                if not gum and out[name] < self.diag_pval:
                    break
        self._checks[cols] = out
        return out

    def failed(self, checks: dict[str, float]) -> tuple[str, float] | None:
        for name, p in checks.items():
            level = self.wald_pval if name == "encompassing" else self.diag_pval
            if p < level:
                return name, p
        return None


def _search(S: _Search, start: frozenset[int], max_paths: int | None, label: str = "") -> tuple[list[dict[str, Any]], list[frozenset[int]]]:
    """The multi-path search from the model ``start``: the steps taken (rows of the record) and the terminal models."""
    steps: list[dict[str, Any]] = []
    pv = S.pvalues(start)
    insig = sorted((j for j in start if j not in S.keep and pv[j] > S.t_pval), key=lambda j: (-pv[j], j))
    terminals: list[frozenset[int]] = []
    if not insig:
        steps.append({"path": f"{label}1", "step": 0, "term": "", "t p-value": np.nan, "action": "terminal: every term significant or kept",
                      "test": "", "test p-value": np.nan, "k": len(start)})
        return steps, [start]
    empty = frozenset(j for j in start if j in S.keep)
    if empty != start:  # the empty model first: if it passes, it is a terminal
        checks = S.checks(empty)
        bad = S.failed(checks)
        steps.append({"path": f"{label}0", "step": 0, "term": "(every term not kept)", "t p-value": np.nan,
                      "action": "terminal: the empty model passes" if bad is None else "empty model rejected",
                      "test": bad[0] if bad else _passed(checks), "test p-value": bad[1] if bad else _min_p(checks), "k": len(empty)})
        if bad is None:
            terminals.append(empty)
    visited: dict[frozenset[int], tuple[str, frozenset[int]]] = {}
    paths = insig if max_paths is None else insig[: max(int(max_paths), 1)]
    for number, first in enumerate(paths, start=1):
        path = f"{label}{number}"
        current, blocked, step, forced = start, set(), 0, first
        seen: list[frozenset[int]] = []
        while True:
            if current in visited and step > 0:
                other, terminal = visited[current]
                steps.append({"path": path, "step": step + 1, "term": "", "t p-value": np.nan, "action": f"joins path {other}",
                              "test": "", "test p-value": np.nan, "k": len(current)})
                break
            seen.append(current)
            pv = S.pvalues(current)
            cands = sorted((j for j in current if j not in S.keep and j not in blocked and pv[j] > S.t_pval), key=lambda j: (-pv[j], j))
            if forced is not None:
                cands = [forced] + [j for j in cands if j != forced]
                forced = None
            if not cands:
                terminal = current
                steps.append({"path": path, "step": step + 1, "term": "", "t p-value": np.nan, "action": "terminal",
                              "test": "", "test p-value": np.nan, "k": len(current)})
                break
            j = cands[0]
            step += 1
            reduced = current - {j}
            checks = S.checks(reduced)
            bad = S.failed(checks)
            steps.append({"path": path, "step": step, "term": S.names[j], "t p-value": pv[j],
                          "action": "deleted" if bad is None else "kept (deletion failed)",
                          "test": bad[0] if bad else _passed(checks), "test p-value": bad[1] if bad else _min_p(checks),
                          "k": len(reduced) if bad is None else len(current)})
            if bad is None:
                current = reduced
            else:
                blocked.add(j)
        for s in seen:
            visited.setdefault(s, (path, terminal))
        if terminal not in terminals:
            terminals.append(terminal)
    return steps, terminals


def _passed(checks: dict[str, float]) -> str:
    return "passed: " + ", ".join(checks) if checks else "t-test only"


def _min_p(checks: dict[str, float]) -> float:
    values = [p for p in checks.values() if np.isfinite(p)]
    return float(min(values)) if values else np.nan


# -- the GUM ------------------------------------------------------------------------------------------------------------

def _gum(model: Any, data: Any, span: Any) -> tuple[Any, Any]:
    """The GUM's equation and its least-squares fit. A fitted equation's own specification is kept
    (``FitSpecification``: its sample rule, row condition, weights and covariance settings); ``span`` then replaces
    only its time window."""
    from .estimation import OLS, Equation, FittedEquation
    from .estimation.specification import FitSpecification

    spec = None
    if isinstance(model, FittedEquation):  # the fitted equation's own specification, unless a span is given
        if type(model.method).__name__ != "OLS":
            raise SpecificationError(f"GETS selects by least squares: the GUM is estimated by {model.method.label}; give a "
                                     "least-squares fit (OLS, with any covariance) or the equation")
        spec = FitSpecification.from_fit(model)
        model = model.equation
    eq = Equation(model) if isinstance(model, str) else model
    if not isinstance(eq, Equation):
        raise SpecificationError("give the GUM as an Equation, a formula or a fitted equation")
    if eq.form != "linear" or eq.fixed_effects or eq.categoricals or eq.has_error_model or eq.rhs.calls("seasonal"):
        raise SpecificationError("GETS needs a linear-form least-squares equation without fe(), C(), seasonal() or an error "
                                 "model: every term one regressor that can be deleted")
    if data is None:
        raise SpecificationError("GETS needs the data the GUM is estimated on")
    if data.kind != "time_series":
        raise SpecificationError("GETS and indicator saturation need a single time series")
    if spec is None:
        spec = FitSpecification.of(eq, OLS(), span=span)
        span = None
    fit = spec.refit(data, span=span)
    return eq, fit


def _weighted(fit: Any) -> tuple[np.ndarray, np.ndarray]:
    """The GUM's regressand and regressors for the search, multiplied by the square roots of the weights when the GUM
    is weighted: least squares on them is the weighted fit, so its t tests are those of the weighted model."""
    X = fit.design.to_numpy(float)
    y = (fit.fitted + fit.resid).to_numpy(float)
    if fit.weights:
        from .estimation.fitted import weight_values

        w = weight_values(fit)
        if w is None or not np.all(np.isfinite(w)):
            raise SpecificationError(f"GETS needs the weights {fit.weights!r} on every row of the GUM's sample")
        root = np.sqrt(w.to_numpy(float))
        X, y = X * root[:, None], y * root
    return y, X


def _term_texts(eq: Any) -> dict[str, str]:
    """Each design column's term as written in a formula; ``const`` for the intercept."""
    out = {"const": "const"} if eq.intercept else {}
    for term in eq.terms:
        out[term.label] = str(term.expr)
    return out


def _formula(eq: Any, columns: Sequence[str], texts: dict[str, str]) -> str:
    lhs = str(eq.lhs)
    terms = [texts[c] for c in columns if c != "const"]
    if "const" in columns:
        return f"{lhs} ~ {' + '.join(terms)}" if terms else f"{lhs} ~ 1"
    if not terms:
        raise SpecificationError("every term was deleted, the constant too: keep at least one term (keep=['const'])")
    return f"{lhs} ~ {' + '.join(terms)} - 1"


def _refit(eq: Any, columns: Sequence[str], texts: dict[str, str], data: Any, gum: Any) -> Any:
    """The model of ``columns`` refitted on the GUM's rows, as a FittedEquation: the GUM's specification
    (``FitSpecification``: weights, row condition, covariance settings) with only its terms changed."""
    from .estimation import Equation

    return _rows_refit(gum, data, Equation(_formula(eq, columns, texts)))


def _rows_refit(gum: Any, data: Any, model: Any) -> Any:
    """``model`` estimated with the GUM's specification on the GUM's rows (a shorter model would otherwise use more)."""
    from .estimation import OLS
    from .estimation.specification import FitSpecification

    spec = FitSpecification.from_fit(gum)
    if spec.combined is not None:  # a GUM on given rows (indicator saturation's): its own specification, on its rows
        spec = replace(spec, combined=None)
    if not spec.kind:
        spec = FitSpecification.of(model, OLS())
    index = gum.resid.index
    return spec.refit(data, span=(str(index[0]), str(index[-1])), rows=index, model=model)


def _keep_columns(keep: Any, columns: Sequence[str]) -> set[int]:
    if keep is None:
        keep = ()
    if isinstance(keep, str):
        keep = [k.strip() for k in keep.split(",") if k.strip()]
    found = set()
    for k in keep:
        name = str(k)
        if name not in columns:
            norm = {c.replace(" ", ""): i for i, c in enumerate(columns)}
            if name.replace(" ", "") in norm:
                found.add(norm[name.replace(" ", "")])
                continue
            if name == "const":
                continue  # no constant in the GUM: nothing to keep
            raise SpecificationError(f"keep: {name!r} is not a term of the GUM ({', '.join(columns)})")
        found.add(list(columns).index(name))
    return found


def _check_options(t_pval: float, diag_pval: float, wald_pval: float, ic: str, max_paths: Any) -> None:
    for label, p in (("t_pval", t_pval), ("diag_pval", diag_pval), ("wald_pval", wald_pval)):
        if not 0 < p < 1:
            raise SpecificationError(f"{label} is a significance level between 0 and 1, not {p}")
    if ic not in _IC:
        raise SpecificationError(f"ic must be one of {', '.join(_IC)}, not {ic!r}")
    if max_paths is not None and int(max_paths) < 1:
        raise SpecificationError("max_paths is at least 1 (or None: a path for every insignificant term)")


def _gum_diagnostics(S: _Search, gum_fit: Any) -> tuple[pd.DataFrame, list[str]]:
    """The diagnostics on the GUM (the tests of pymetrix.stats on its fit), and the battery kept for the search."""
    rows, used = [], []
    for name in S.diagnostics:
        try:
            stat, p = _run_diagnostic(name, gum_fit, S.ar_lags, S.arch_lags)
        except (SpecificationError, np.linalg.LinAlgError, ValueError) as e:
            warnings.warn(f"GETS: {DIAGNOSTICS[name]} cannot be computed on the GUM ({e}); the search goes on without it",
                          GetsWarning, stacklevel=3)
            rows.append([DIAGNOSTICS[name], np.nan, np.nan, "cannot be computed", "no"])
            continue
        ok = p >= S.diag_pval
        if not ok:
            warnings.warn(f"GETS: the GUM fails the {DIAGNOSTICS[name]} test (p = {p:.4f} < {S.diag_pval}); the search goes on "
                          "without that check, as gets does", GetsWarning, stacklevel=3)
        else:
            used.append(name)
        rows.append([DIAGNOSTICS[name], stat, p, "passes" if ok else "fails", "yes" if ok else "no (the GUM fails it)"])
    frame = pd.DataFrame(rows, columns=["test", "statistic", "p-value", "GUM", "used in the search"],
                         index=pd.Index([r[0] for r in rows], name="test")).drop(columns="test")
    return frame, used


# -- results ------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class GetsSelection:
    """General-to-specific selection: the final model (``fit``), the GUM, and the record of the search: each path's
    deletions in order with the test that allowed or blocked each one (``steps``), the terminal models with their
    information criteria (``terminal``), and the diagnostics of the GUM (``gum_diagnostics``)."""

    fit: Any  # FittedEquation: the final model, refitted on the GUM's sample
    gum: Any  # FittedEquation: the general unrestricted model
    steps: pd.DataFrame = field(repr=False)
    terminal: pd.DataFrame = field(repr=False)
    gum_diagnostics: pd.DataFrame = field(repr=False)
    kept: tuple[str, ...] = ()
    deleted: tuple[str, ...] = ()
    union: tuple[str, ...] = ()
    settings: dict[str, Any] = field(default_factory=dict)
    provenance: Any = None

    @property
    def params(self) -> Any:
        return self.fit.params

    @property
    def resid(self) -> pd.Series:
        return self.fit.resid

    @property
    def fitted(self) -> pd.Series:
        return self.fit.fitted

    @property
    def stats(self) -> dict[str, float]:
        """The final model's statistics, with the search's: terminal models, paths, the GUM's size."""
        paths = self.steps["path"].astype(str)
        return {**dict(self.fit.stats), "gum_k": float(len(self.gum.params)), "final_k": float(len(self.fit.params)),
                "paths": float(paths[paths != "0"].nunique()), "terminal_models": float(len(self.terminal)),
                "t_pval": float(self.settings.get("t_pval", np.nan))}

    def _reason(self, term: str) -> str:
        if term in self.settings.get("keep_resolved", ()):
            return "kept: never deleted (keep)"
        rows = self.steps[self.steps["term"] == term]
        blocked = rows[rows["action"].str.startswith("kept")]
        if len(blocked):
            r = blocked.iloc[0]
            return f"kept: deleting it failed {r['test']} (p = {r['test p-value']:.4g}) on path {r['path']}"
        return f"kept: significant (p <= {self.settings.get('t_pval')}) in the final model"

    def summary(self) -> Table:
        """The final model, each term with why it was kept; then the terms deleted, and the search in brief."""
        p = self.fit.params
        se = p.se
        with np.errstate(divide="ignore", invalid="ignore"):
            t = p.values / se
        df = self.fit.stats.get("df_resid") or 1
        rows = [[float(v), float(e), float(tt), float(2 * sps.t.sf(abs(tt), df)), self._reason(n)]
                for n, v, e, tt in zip(p.names, p.values, se, t)]
        s = self.settings
        ic = s.get("ic", "bic")
        chosen = self.terminal[self.terminal["chosen"] == "yes"]
        notes = [f"General-to-specific selection from a GUM of {len(self.gum.params)} terms to {len(p)}; target size (t_pval) "
                 f"{s.get('t_pval')}, encompassing test at {s.get('wald_pval')}, diagnostics at {s.get('diag_pval')}: "
                 f"{', '.join(DIAGNOSTICS[d] for d in s.get('diagnostics_used', ())) or 'none'}.",
                 f"Deleted: {', '.join(self.deleted) if self.deleted else 'nothing'}.",
                 f"{len(self.terminal)} terminal model{'s' * (len(self.terminal) != 1)}; the final one has the smallest "
                 f"{ic.upper()} ({float(chosen[ic].iloc[0]):.4f})." if len(chosen) else "",
                 f"Union of the terminal models: {', '.join(self.union)}." if len(self.terminal) > 1 else ""]
        dropped = [d for d in s.get("diagnostics", ()) if d not in s.get("diagnostics_used", ())]
        if dropped:
            notes.append(f"The GUM fails {', '.join(DIAGNOSTICS[d] for d in dropped)}: left out of the battery (a warning was given).")
        notes.append(f"Final model: {self.fit.equation.text}, on the GUM's sample ({int(self.fit.stats['nobs'])} observations).")
        from ._capture import with_status
        from .estimation.fitted import _covariance_note, weight_notes

        cov = _covariance_note(self.fit.method, self.fit.stats.get("nobs"), self.fit.stats.get("hac_lags"),
                               (getattr(self.fit.provenance, "resolved", None) or {}).get("clusters")).lstrip("; ")
        weighted = weight_notes(self.fit)[:1]
        notes.append(f"Standard errors of the final model: {cov or 'classic'}; the search's t tests are classic"
                     + (" (on the weighted model)." if weighted else "."))
        notes += weighted
        notes = with_status(notes, self.fit.provenance)
        return Table(["estimate", "std err", "t", "p-value", "why"], rows, index=list(p.names), index_name="term",
                     title=f"GETS: final model for {self.fit.dependent}", notes=tuple(n for n in notes if n))

    def paths(self) -> Table:
        """Each path's deletions in order: the term, its t-test p-value, whether it was deleted, and the test that
        allowed (every check passed) or blocked (the first that failed, with its p-value) the deletion."""
        frame = self.steps.copy()
        frame.index = [f"{p}.{s}" for p, s in zip(frame["path"], frame["step"])]
        frame.index.name = "path.step"
        return Table.from_frame(frame, title="GETS search paths",
                                notes=("Path 0 tries the empty model (only the kept terms). Along each path the least "
                                       "significant term is deleted if the reduced model passes the encompassing test "
                                       "against the GUM and the diagnostics; otherwise it stays (backtracking).",))

    def terminals(self) -> Table:
        """The terminal models: their terms, size, log likelihood and information criteria; the one chosen."""
        return Table.from_frame(self.terminal, title="Terminal models",
                                notes=(f"The final model has the smallest {self.settings.get('ic', 'bic').upper()}.",))

    def diagnostics(self) -> Table:
        """The diagnostic tests on the GUM and on the final model (the tests of pymetrix.stats)."""
        s = self.settings
        rows = []
        for name in s.get("diagnostics", ()):
            gum = self.gum_diagnostics.loc[DIAGNOSTICS[name]]
            try:
                stat, p = _run_diagnostic(name, self.fit, s.get("ar_lags", 4), s.get("arch_lags", 4))
            except (SpecificationError, np.linalg.LinAlgError, ValueError):
                stat, p = np.nan, np.nan
            rows.append([float(gum["statistic"]), float(gum["p-value"]), stat, p, gum["used in the search"]])
        return Table(["GUM statistic", "GUM p-value", "final statistic", "final p-value", "used in the search"], rows,
                     index=[DIAGNOSTICS[d] for d in s.get("diagnostics", ())], index_name="test", title="Diagnostics",
                     notes=(f"Level {s.get('diag_pval')}; autocorrelation is Breusch-Godfrey's F form with {s.get('ar_lags')} lags, "
                            f"ARCH with {s.get('arch_lags')} lags.",))

    def plot(self) -> Any:
        """Actual, fitted and residuals of the final model."""
        return self.fit.plot()

    def __repr__(self) -> str:
        return f"<GetsSelection {self.fit.equation.text!r}: {len(self.gum.params)} terms to {len(self.fit.params)}>"


def _terminal_frame(S: _Search, terminals: list[frozenset[int]], ic: str) -> tuple[pd.DataFrame, frozenset[int]]:
    rows = []
    for i, cols in enumerate(terminals, start=1):
        f = S.ols(cols)
        rows.append({"model": i, "terms": ", ".join(S.names[j] for j in sorted(cols)), "k": len(cols), "loglike": f["loglike"],
                     "aic": f["aic"], "bic": f["bic"], "hq": f["hq"]})
    frame = pd.DataFrame(rows).set_index("model")
    best = int(np.argmin(frame[ic].to_numpy()))  # the first of equal values: the order found
    frame["chosen"] = ["yes" if i == best else "" for i in range(len(frame))]
    return frame, terminals[best]


@maturity("experimental")
@api("pymetrix:gets")
def gets(model: Any, data: Dataset, t_pval: float = 0.05, diagnostics: Sequence[str] | str | None = ("autocorrelation", "arch"),
         diag_pval: float = 0.025, keep: Sequence[str] | str | None = ("const",), ic: Literal["bic", "aic", "hq"] = "bic",
         max_paths: int | None = None, wald_pval: float | None = None, ar_lags: int = 4, arch_lags: int = 4,
         span: Any = None) -> GetsSelection:
    """General-to-specific selection from the general unrestricted model ``model`` (an Equation, a formula, or a fitted equation whose sample is then used; linear in
    its coefficients, estimated by least squares on ``data``): a multi-path search that deletes insignificant terms
    (t-test at ``t_pval``, the target size) while each reduced model passes the encompassing test against the GUM (at
    ``wald_pval``, ``t_pval`` unless given) and the ``diagnostics`` (at ``diag_pval``), backtracking when a deletion
    fails; the final model is the terminal model with the smallest ``ic``. ``keep`` names terms never deleted
    (the constant by default); ``max_paths`` limits the paths (None: one for each insignificant term of the GUM).
    ``ar_lags`` and ``arch_lags`` are the lags of the Breusch-Godfrey and ARCH tests. Returns a ``GetsSelection``:
    ``.fit`` is the final model (a FittedEquation on the GUM's sample), with the record of the search."""
    from ._capture import capture

    wald_pval = t_pval if wald_pval is None else wald_pval
    _check_options(t_pval, diag_pval, wald_pval, ic, max_paths)
    names_d = _diagnostic_names(diagnostics)
    eq, gum_fit = _gum(model, data, span)
    with capture() as caught:
        sel = _select(eq, gum_fit, data, keep, t_pval, names_d, diag_pval, ic, max_paths, wald_pval, ar_lags, arch_lags)
    return _with_provenance(sel, caught)


def _with_provenance(sel: Any, caught: list[str]) -> Any:
    from dataclasses import replace

    prov = sel.fit.provenance
    if prov is not None:
        prov = replace(prov, warnings=tuple(dict.fromkeys([*prov.warnings, *caught])),
                       resolved={**(prov.resolved or {}), "selected": sel.fit.equation.text,
                                 "terminal_models": len(sel.terminal)})
    object.__setattr__(sel, "provenance", prov)
    return sel


def _select(eq: Any, gum_fit: Any, data: Any, keep: Any, t_pval: float, diagnostics: Sequence[str], diag_pval: float, ic: str,
            max_paths: Any, wald_pval: float, ar_lags: int, arch_lags: int, cls: type = GetsSelection, extra: Any = None) -> Any:
    columns = list(gum_fit.params.names)
    texts = _term_texts(eq)
    keep_idx = _keep_columns(keep, columns)
    y, X = _weighted(gum_fit)
    S = _Search(y, X, columns, gum_fit.resid.index, keep_idx, t_pval, wald_pval, diag_pval, diagnostics, ar_lags, arch_lags, ic)
    gum_diag, used = _gum_diagnostics(S, gum_fit)
    S.diagnostics = used
    steps, terminals = _search(S, frozenset(range(S.K)), max_paths)
    terminal, best = _terminal_frame(S, terminals, ic)
    union = sorted(set().union(*terminals))
    chosen = [columns[j] for j in sorted(best)]
    fit = _refit(eq, chosen, texts, data, gum_fit)
    settings = {"t_pval": t_pval, "wald_pval": wald_pval, "diag_pval": diag_pval, "diagnostics": tuple(diagnostics),
                "diagnostics_used": tuple(used), "keep": tuple(columns[j] for j in sorted(keep_idx)),
                "keep_resolved": tuple(columns[j] for j in sorted(keep_idx)), "ic": ic, "max_paths": max_paths,
                "ar_lags": ar_lags, "arch_lags": arch_lags}
    kwargs = dict(fit=fit, gum=gum_fit, steps=pd.DataFrame(steps, columns=["path", "step", "term", "t p-value", "action", "test",
                                                                             "test p-value", "k"]),
                  terminal=terminal, gum_diagnostics=gum_diag, kept=tuple(chosen),
                  deleted=tuple(c for c in columns if c not in chosen), union=tuple(columns[j] for j in union), settings=settings)
    if extra:
        kwargs.update(extra)
    return cls(**kwargs)


# -- indicator saturation -----------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class IndicatorSaturation(GetsSelection):
    """Indicator saturation: the final model with the retained impulse (outliers) and step (breaks) indicators as
    terms; ``blocks`` records each block's search, ``retained`` the indicators kept by the final search."""

    blocks: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)
    retained: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)
    candidates: int = 0

    @property
    def stats(self) -> dict[str, float]:
        out = super().stats
        out.update({"indicators_tried": float(self.candidates), "indicators_retained": float(len(self.retained)),
                    "retained_share": float(len(self.retained) / self.candidates) if self.candidates else np.nan})
        return out

    def indicators(self) -> Table:
        """The retained indicators: kind (impulse: an outlier; step: a break in the level), date, coefficient,
        standard error, t and p-value in the final model."""
        return Table.from_frame(self.retained, title=f"Retained indicators ({len(self.retained)} of {self.candidates} tried)",
                                notes=("Impulse: an outlier in that period only. Step: a shift in the level from that period on "
                                       "(the coefficient is the size of the shift).",))

    def block_record(self) -> Table:
        """Each block's search: its indicators, how many it retained and which."""
        return Table.from_frame(self.blocks, title="Blocks")

    def plot(self) -> Any:
        """The series with the final model's fitted values, the retained breaks marked by vertical lines and the
        outliers by points."""
        from .figures import Figure, Line, Panel, Rule

        y = self.fit.fitted + self.fit.resid
        dep = self.fit.dependent
        layers: list[Any] = [Line(y, dep, color="#222222"), Line(self.fit.fitted, "fitted", style="--")]
        for _, r in self.retained.iterrows():
            if r["kind"] == "step":
                layers.append(Rule(str(pd.Period(r["date"], freq=y.index.freq)), style=":", color="#b2182b", vertical=True))
        impulses = [str(r["date"]) for _, r in self.retained.iterrows() if r["kind"] == "impulse"]
        if impulses:
            at = {str(pd.Period(d, freq=y.index.freq)) for d in impulses}
            marked = y.where([str(p) in at for p in y.index])
            layers.append(Line(marked, "outliers", color="#b2182b", style="o"))
        breaks = ", ".join(str(r["date"]) for _, r in self.retained.iterrows() if r["kind"] == "step")
        return Figure((Panel(tuple(layers), title=f"Indicator saturation: {dep}" + (f" (breaks: {breaks})" if breaks else "")),))

    def __repr__(self) -> str:
        return f"<IndicatorSaturation {self.fit.equation.text!r}: {len(self.retained)} of {self.candidates} indicators retained>"


def _indicator_table(fit: Any) -> pd.DataFrame:
    from .expr import parse_expression
    from .expr.nodes import Text, is_intervention

    p = fit.params
    se = p.se
    df = fit.stats.get("df_resid") or 1
    rows = []
    for name, v, e in zip(p.names, p.values, se):
        try:
            node = parse_expression(name)
        except Exception:  # noqa: BLE001 - not an indicator
            continue
        if is_intervention(node) and node.fn in ("pulse", "step") and isinstance(node.args[0], Text):
            t = float(v / e) if e else np.nan
            rows.append({"term": name, "kind": "impulse" if node.fn == "pulse" else "step", "date": node.args[0].id,
                         "coefficient": float(v), "std err": float(e), "t": t, "p-value": float(2 * sps.t.sf(abs(t), df))})
    frame = pd.DataFrame(rows, columns=["term", "kind", "date", "coefficient", "std err", "t", "p-value"])
    return frame.set_index("term")


@maturity("experimental")
@api("pymetrix:isat")
def isat(model: Any, data: Dataset, iis: bool = True, sis: bool = False, t_pval: float = 0.001, blocks: int = 2,
         diagnostics: Sequence[str] | str | None = None, diag_pval: float = 0.025, ic: Literal["bic", "aic", "hq"] = "bic",
         max_paths: int | None = None, wald_pval: float | None = None, ar_lags: int = 4, arch_lags: int = 4,
         span: Any = None) -> IndicatorSaturation:
    """Indicator saturation: impulse indicators ``pulse("date")`` for every observation (``iis``) and/or step
    indicators ``step("date")`` for every date but the first (``sis``), added to the equation ``model`` and selected
    by GETS at ``t_pval`` in ``blocks`` blocks (two: split-half), then across the blocks' retained indicators; the
    equation's own terms are kept. Returns an ``IndicatorSaturation``: ``.fit`` is the final equation with the
    retained indicators as terms, ``.indicators()`` lists them (detected outliers and breaks, with dates and
    coefficients) and ``.plot()`` shows the series, the fit and the breaks. Diagnostics are off by default, as in
    ``gets``' isat; ``t_pval`` 0.001 as there (about 1/T is a common choice: one indicator retained by chance)."""
    from ._capture import capture
    from .estimation import Equation

    wald_pval = t_pval if wald_pval is None else wald_pval
    _check_options(t_pval, diag_pval, wald_pval, ic, max_paths)
    if not (iis or sis):
        raise SpecificationError("choose impulse indicators (iis=True), step indicators (sis=True) or both")
    if int(blocks) < 1:
        raise SpecificationError("blocks is at least 1")
    names_d = _diagnostic_names(diagnostics)
    eq, base = _gum(model, data, span)
    index = base.resid.index
    cand: list[str] = []
    if iis:
        cand += [f'pulse("{p}")' for p in index]
    if sis:
        cand += [f'step("{p}")' for p in index[1:]]
    with capture() as caught:
        base_cols = list(base.params.names)
        texts = _term_texts(eq)
        y, Xb = _weighted(base)
        ind = _indicator_matrix(cand, index)
        if base.weights:  # the search is on the weighted model (see _weighted): the indicators are weighted too
            from .estimation.fitted import weight_values

            ind = ind * np.sqrt(weight_values(base).to_numpy(float))[:, None]
        n_blocks = int(blocks)
        kinds = [("impulse", [c for c in cand if c.startswith("pulse")]), ("step", [c for c in cand if c.startswith("step")])]
        block_rows, survivors = [], []
        for kind, names in kinds:
            if not names:
                continue
            for b, chunk in enumerate(np.array_split(np.arange(len(names)), min(n_blocks, len(names))), start=1):
                cols = [names[i] for i in chunk]
                X = np.column_stack([Xb, ind[:, [cand.index(c) for c in cols]]])
                S = _Search(y, X, base_cols + cols, index, set(range(len(base_cols))), t_pval, wald_pval, diag_pval, [],
                            ar_lags, arch_lags, ic)
                _, terminals = _search(S, frozenset(range(S.K)), max_paths)
                _, best = _terminal_frame(S, terminals, ic)
                kept = [S.names[j] for j in sorted(best) if j >= len(base_cols)]
                survivors += kept
                block_rows.append({"block": f"{kind} {b}", "indicators": len(cols), "from": _date(cols[0]), "to": _date(cols[-1]),
                                   "retained": len(kept), "which": ", ".join(_date(k) for k in kept)})
        survivors = [c for c in cand if c in set(survivors)]  # in time order, impulses first
        survivors, collinear = _independent(Xb, ind, cand, survivors)
        aug = eq
        if survivors:
            aug = Equation(_formula(eq, base_cols, texts) .replace(" - 1", "") + " + " + " + ".join(survivors)
                           + ("" if "const" in base_cols else " - 1"))
        gum_fit = _rows_refit(base, data, aug)
        sel = _select(aug, gum_fit, data, base_cols, t_pval, names_d, diag_pval, ic, max_paths, wald_pval, ar_lags, arch_lags,
                      cls=IndicatorSaturation,
                      extra={"blocks": pd.DataFrame(block_rows).set_index("block") if block_rows else pd.DataFrame(),
                             "candidates": len(cand)})
        object.__setattr__(sel, "retained", _indicator_table(sel.fit))
        sel.settings.update({"iis": iis, "sis": sis, "blocks": n_blocks, "equation": eq.text, "union_gum": aug.text,
                             "collinear_dropped": tuple(collinear)})
    return _with_provenance(sel, caught)


def _independent(Xb: np.ndarray, ind: np.ndarray, cand: Sequence[str], survivors: Sequence[str]) -> tuple[list[str], list[str]]:
    """The blocks' retained indicators without those that are linear combinations of the regressors and the indicators
    before them (a pulse and two adjacent steps): in order, impulses first; the others are dropped from the final GUM."""
    kept, dropped = [], []
    current = Xb
    rank = np.linalg.matrix_rank(current)
    for c in survivors:
        trial = np.column_stack([current, ind[:, cand.index(c)]])
        r = np.linalg.matrix_rank(trial)
        if r > rank:
            kept.append(c)
            current, rank = trial, r
        else:
            dropped.append(c)
    return kept, dropped


def _date(indicator: str) -> str:
    """The date of an indicator's term: ``pulse("2001Q3")`` -> ``2001Q3``."""
    return indicator.split('"')[1]


def _indicator_matrix(cand: Sequence[str], index: pd.PeriodIndex) -> np.ndarray:
    """The candidate indicators' values on ``index``: a column each."""
    from .expr.rows import intervention_values

    out = np.empty((len(index), len(cand)))
    for i, c in enumerate(cand):
        fn, date = c.split("(", 1)
        out[:, i] = intervention_values(fn, [date.strip(')"')], index)
    return out
