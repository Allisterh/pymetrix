"""How stable is a lasso's (or an elastic net's) selection? Refit it on bootstrap samples and count.

    st = selection_stability(fit)                               # a lasso fit: 500 draws, 10-fold CV in each
    st = selection_stability(Equation("dy ~ x1 + ... + x40 + c1 + c2"), data, ElasticNet(l1_ratio=0.99),
                             controls=["c1", "c2"], seed=1)     # c1, c2 in every model, unpenalised
    st.summary()                                                # selection frequency and coefficients by regressor
    st.adj_r2                                                   # post-lasso OLS adjusted R-squared, one per draw

Among correlated regressors the lasso keeps one and drops the rest somewhat arbitrarily, and cross-validation can
pick very different penalties when the data move a little. Byrne, Goodhead, McMahon and Parle (2023, section 4.1)
summarise a selection by a nonparametric bootstrap: draw the observations with replacement, choose the penalty again
by 10-fold cross-validation in each draw, and keep the coefficients; then, in each draw, re-estimate by least squares
on the regressors the lasso kept ("post-lasso OLS") and record its adjusted R-squared. This does that:

- the draws are rows of the estimation sample drawn with replacement (``bootstrap="pairs"``), or blocks of consecutive
  rows for time series (``Bootstrap("pairs", block_length=8)``, moving or stationary), from pymetrix's bootstrap
  engine (``pymetrix.bootstrap``): one random stream from ``seed``, the same with any number of ``workers``;
- in each draw the penalty is chosen by cross-validation over a grid from the largest useful penalty down to 1e-4 of it:
  k random folds (``cv="kfold"``, as glmnet's ``cv.glmnet``) or expanding windows (``cv="time_series"``, as the
  ``Lasso`` method itself), at the smallest mean squared error (``rule="min"``) or the largest penalty within one
  standard error of it (``"1se"``);
- regressors standardized within each fit, so the penalty treats them alike; the constant and ``controls`` are in every
  model and not penalised (glmnet's ``penalty.factor = 0``), by partialling them out of the others first;
- the penalty is scikit-learn's (and pymetrix's ``Lasso`` and ``ElasticNet``'s), on the outcome as it is. R's glmnet
  divides the outcome by its standard deviation first, which changes an elastic net's ridge part (not the lasso):
  ``scale_outcome=True`` does the same, to match glmnet's selections.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pandas as pd

from ._api import api
from ._random import generator as make_rng
from .adapters import require
from .errors import SpecificationError
from .output import Table
from ._maturity import maturity
from ._positional import positional

__all__ = ["SelectionStability", "selection_stability"]

GRID = 40  # penalties on the grid, from the largest useful one down to RATIO of it
RATIO = 1e-4
_TOL, _MAX_ITER = 1e-8, 100_000


@dataclass(frozen=True, eq=False)
class SelectionStability:
    """A lasso's or elastic net's selection over bootstrap draws: in each draw (rows) the ``coefficients`` of the
    penalised regressors (``names``; 0 when dropped), the ``penalty`` chosen by cross-validation, and the adjusted
    R-squared of least squares on the regressors kept (``adj_r2``); the same in the full sample; and the ``bootstrap``
    report (the procedure, the draws, the seed)."""

    names: tuple[str, ...]
    coefficients: np.ndarray = field(repr=False)  # draws x regressors, on the regressors' own scale
    penalty: np.ndarray = field(repr=False)  # the penalty chosen in each draw (scikit-learn's alpha, glmnet's lambda)
    adj_r2: np.ndarray = field(repr=False)  # post-lasso OLS adjusted R-squared in each draw
    full_coefficients: np.ndarray = field(repr=False)
    full_penalty: float = float("nan")
    full_adj_r2: float = float("nan")
    controls: tuple[str, ...] = ()  # in every model, unpenalised
    intercept: bool = True
    method: str = "Lasso"
    l1_ratio: float = 1.0
    folds: int = 10
    cv: str = "kfold"
    rule: str = "min"
    scale_outcome: bool = False  # the outcome divided by its standard deviation in each fit (glmnet's convention)
    nobs: int = 0
    bootstrap: Any = None  # pymetrix.bootstrap.BootstrapReport
    seed: int = 0
    title: str = ""
    provenance: Any = field(default=None, repr=False)

    stage = "estimate"

    @property
    def draws(self) -> int:
        return len(self.penalty)

    @property
    def selected(self) -> np.ndarray:
        """draws x regressors: True where the regressor was kept (a nonzero coefficient)."""
        return self.coefficients != 0

    @property
    def frequency(self) -> pd.Series:
        """Each penalised regressor's selection frequency (the share of draws that kept it), highest first."""
        return pd.Series(self.selected.mean(axis=0), index=list(self.names), name="frequency").sort_values(ascending=False, kind="stable")

    @property
    def frame(self) -> pd.DataFrame:
        """By regressor: selection frequency, the coefficient's mean, standard deviation and 5%, 50% and 95% quantiles over
        the draws (0 when dropped), its mean when kept, and whether the full sample keeps it and with what coefficient."""
        B = self.coefficients
        kept = self.selected
        with np.errstate(invalid="ignore"):
            when = np.where(kept.any(axis=0), np.nansum(np.where(kept, B, np.nan), axis=0) / np.maximum(kept.sum(axis=0), 1), np.nan)
        q = np.quantile(B, [0.05, 0.5, 0.95], axis=0) if len(B) else np.full((3, len(self.names)), np.nan)
        out = pd.DataFrame({"frequency": kept.mean(axis=0), "mean": B.mean(axis=0), "sd": B.std(axis=0, ddof=1) if len(B) > 1 else np.nan,
                            "5%": q[0], "median": q[1], "95%": q[2], "mean when kept": when,
                            "full sample": self.full_coefficients, "kept in full sample": self.full_coefficients != 0},
                           index=pd.Index(list(self.names), name="regressor"))
        return out.sort_values("frequency", ascending=False, kind="stable")

    def draws_frame(self) -> pd.DataFrame:
        """One row per draw: the penalty, the regressors kept, the post-lasso adjusted R-squared, and each coefficient."""
        out = pd.DataFrame(self.coefficients, columns=list(self.names))
        out.insert(0, "adjusted R-squared", self.adj_r2)
        out.insert(0, "kept", self.selected.sum(axis=1))
        out.insert(0, "penalty", self.penalty)
        out.index = pd.RangeIndex(1, len(out) + 1, name="draw")
        return out

    def adj_r2_table(self) -> Table:
        """The distribution of the post-lasso OLS adjusted R-squared, and of the number kept and the penalty, over the draws."""
        rows = []
        for label, x in (("post-lasso adjusted R-squared", self.adj_r2), ("regressors kept", self.selected.sum(axis=1).astype(float)),
                         ("penalty", self.penalty)):
            x = np.asarray(x, float)
            q = np.quantile(x, [0.05, 0.5, 0.95]) if len(x) else [np.nan] * 3
            rows.append([float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else np.nan, *map(float, q)])
        full = [self.full_adj_r2, float(np.sum(self.full_coefficients != 0)), self.full_penalty]
        rows = [r + [f] for r, f in zip(rows, full)]
        return Table(["mean", "sd", "5%", "median", "95%", "full sample"], rows,
                     index=["post-lasso adjusted R-squared", "regressors kept", "penalty"], index_name="",
                     title="Over the bootstrap draws",
                     notes=("Post-lasso: least squares in each draw on the constant, the controls and the regressors the lasso kept there; "
                            "its adjusted R-squared on that draw's rows.",))

    def summary(self) -> Table:
        f = self.frame
        cols = ["frequency", "mean", "sd", "5%", "median", "95%", "mean when kept", "full sample"]
        rows = [[float(f.at[n, c]) for c in cols] for n in f.index]
        a = np.asarray(self.adj_r2, float)
        how = (f"{self.method} (l1_ratio {self.l1_ratio:g})" if self.method != "Lasso" else "Lasso")
        cv = (f"{self.folds}-fold cross-validation (random folds)" if self.cv == "kfold" else
              f"time-series cross-validation ({self.folds} expanding windows)")
        rule = "smallest mean squared error" if self.rule == "min" else "largest penalty within one standard error of the smallest"
        notes = [f"{how}: the penalty chosen in each draw by {cv}, {rule}; regressors standardized"
                 + ("; the outcome scaled to unit standard deviation in each fit (as glmnet)" if self.scale_outcome else "")
                 + (f"; held unpenalised in every model: {', '.join(self.controls)}" if self.controls else "") + ".",
                 (self.bootstrap.line if self.bootstrap is not None else f"{self.draws} draws") + f"; seed {self.seed}; {self.nobs} observations.",
                 "frequency: the share of draws keeping the regressor; mean ... 95%: its coefficient over the draws (0 when dropped); "
                 "full sample: the same procedure on the data as they are.",
                 f"Post-lasso OLS adjusted R-squared over the draws: mean {np.mean(a):.4g}, 5% to 95% {np.quantile(a, 0.05):.4g} to "
                 f"{np.quantile(a, 0.95):.4g} (full sample {self.full_adj_r2:.4g})." if len(a) else "No draws."]
        return Table(cols, rows, index=[str(n) for n in f.index], index_name="regressor",
                     title=f"Selection stability: {self.title}" if self.title else "Selection stability", notes=tuple(notes))

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """By regressor (``frame``); or one of the result's views by name."""
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.frame

    def plot(self) -> Any:
        from .figures import Bars, Figure, Histogram, Panel

        freq = self.frequency.iloc[::-1]
        freq = pd.Series(freq.to_numpy(), index=[str(i) for i in freq.index])
        return Figure((Panel((Bars(freq, "selection frequency", horizontal=True),), title="Selection frequency", legend=False),
                       Panel((Histogram(pd.Series(self.adj_r2, name="adjusted R-squared"), normal=False, label="adjusted R-squared"),),
                             title="Post-lasso OLS adjusted R-squared over the draws", legend=False)),
                      title=f"Selection stability: {self.title}" if self.title else "Selection stability")

    def __repr__(self) -> str:
        return f"<SelectionStability {self.method}: {self.draws} draws, {len(self.names)} penalised regressors>"


# -- one fit ------------------------------------------------------------------------------------------------------------


def _residualize(W: np.ndarray, *blocks: np.ndarray, on: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
    """Each block less its projection on W (coefficients from the rows ``on`` of W and the block, all rows by default)."""
    if W.shape[1] == 0:
        return blocks
    rows = slice(None) if on is None else on
    out = []
    for B in blocks:
        coef = np.linalg.lstsq(W[rows], B[rows], rcond=None)[0]
        out.append(B - W @ coef)
    return tuple(out)


def _grid(Z: np.ndarray, y: np.ndarray, l1: float) -> np.ndarray:
    n = len(y)
    top = float(np.max(np.abs(Z.T @ y))) / (n * max(l1, 1e-3))
    if not np.isfinite(top) or top <= 0:
        top = 1.0
    return top * np.logspace(0, np.log10(RATIO), GRID)


def _path(lm: Any, Z: np.ndarray, y: np.ndarray, l1: float, alphas: np.ndarray, sy: float = 1.0) -> np.ndarray:
    """Coefficients (columns of Z x penalties) along the path, by coordinate descent with warm starts. ``sy``: the
    outcome is divided by it, and the penalties too, before the fit (glmnet's scaling of the outcome); the
    coefficients are scaled back."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence warnings at the smallest penalties: the CV error judges them
        _, coefs, _ = lm.enet_path(Z, y / sy, l1_ratio=l1, alphas=alphas / sy, max_iter=_MAX_ITER, tol=_TOL)
    return np.asarray(coefs) * sy


def _sy(y: np.ndarray, scale_outcome: bool) -> float:
    """The outcome's standard deviation (divisor n, as glmnet) when it is scaled, else 1."""
    if not scale_outcome:
        return 1.0
    s = float(np.std(y))
    return s if s > 0 else 1.0


def _standard(X: np.ndarray) -> np.ndarray:
    sd = X.std(axis=0)
    return np.where(sd > 0, sd, 1.0)


def _cv_splits(n: int, folds: int, cv: str, rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
    if cv == "time_series":
        from .ext.sklearn import time_series_folds

        return time_series_folds(n, folds)
    labels = rng.permutation(np.arange(n) % folds)
    return [(np.flatnonzero(labels != k), np.flatnonzero(labels == k)) for k in range(folds)]


def _one(y: np.ndarray, X: np.ndarray, W: np.ndarray, opts: tuple[float, int, str, str, bool],
         rng: np.random.Generator) -> tuple[np.ndarray, float, float]:
    """Penalised coefficients (original scale), the penalty chosen by cross-validation, and the post-lasso OLS adjusted
    R-squared, for one sample: y on W (unpenalised, with the constant) and X (penalised)."""
    lm = require("sklearn.linear_model")
    l1, folds, cv, rule, scale_outcome = opts
    n, k = X.shape
    sd = _standard(X)
    yr, Zr = _residualize(W, y, X / sd)
    alphas = _grid(Zr, yr, l1)
    splits = _cv_splits(n, folds, cv, rng)
    errors = np.zeros((len(alphas), len(splits)))
    sizes = np.array([len(test) for _, test in splits], float)
    for f, (train, test) in enumerate(splits):
        s = _standard(X[train])
        ytr, Ztr = _residualize(W, y, X / s, on=train)
        B = _path(lm, Ztr[train], ytr[train], l1, alphas, _sy(y[train], scale_outcome))
        e = ytr[test][:, None] - Ztr[test] @ B
        errors[:, f] = np.mean(e**2, axis=0)
    mse = errors @ sizes / sizes.sum()  # as cv.glmnet: every validation observation's squared error, averaged
    best = int(np.argmin(mse))
    if rule == "1se":  # cv.glmnet's standard error of the mean over the folds
        se = np.sqrt(((errors - mse[:, None]) ** 2) @ sizes / sizes.sum() / max(len(splits) - 1, 1))
        best = int(np.flatnonzero(mse <= mse[best] + se[best])[0])  # the grid runs from the largest penalty down
    penalty = float(alphas[best])
    beta = _path(lm, Zr, yr, l1, alphas[: best + 1], _sy(y, scale_outcome))[:, -1] / sd  # warm-started down the grid to the chosen penalty
    keep = beta != 0
    D = np.column_stack([W, X[:, keep]])
    b = np.linalg.lstsq(D, y, rcond=None)[0]
    u = y - D @ b
    centered = W.shape[1] and np.allclose(W[:, 0], 1.0)
    tss = float(np.sum((y - y.mean()) ** 2)) if centered else float(y @ y)
    p = D.shape[1]
    adj = 1 - (float(u @ u) / (n - p)) / (tss / (n - 1 if centered else n)) if n > p and tss > 0 else float("nan")
    return beta, penalty, float(adj)


def _chunk(y: np.ndarray, X: np.ndarray, W: np.ndarray, opts: tuple[float, int, str, str, bool], inputs: Sequence[Any]) -> list[Any]:
    """Re-estimates for each draw (its rows and the seed of its folds): (coefficients, penalty, adjusted R-squared), or
    the error's message."""
    out: list[Any] = []
    for rows, fold_seed in inputs:
        try:
            Xb, Wb = X[rows], W[rows]
            if np.linalg.matrix_rank(Wb) < Wb.shape[1]:
                raise np.linalg.LinAlgError("the controls are collinear in this draw")
            out.append(_one(y[rows], Xb, Wb, opts, make_rng(int(fold_seed))))
        except Exception as exc:  # noqa: BLE001 - a failed draw is counted and replaced, not fatal
            out.append(f"{type(exc).__name__}: {exc}")
    return out


# -- the call -----------------------------------------------------------------------------------------------------------


def _sample(model: Any, data: Any, method: Any) -> tuple[Any, Any, np.ndarray, np.ndarray, list[str], Any, Any]:
    """The equation, method, y, the design and its column names, its rows' index, and the provenance to build on."""
    from .estimation.equation import Equation
    from .estimation.fitted import FittedEquation
    from .ext.sklearn import ElasticNet, Lasso

    if isinstance(model, FittedEquation):
        if method is not None or data is not None:
            raise SpecificationError("give a lasso fit alone, or an equation with its data and method")
        method = model.method
        if not isinstance(method, (Lasso, ElasticNet)) or model.design is None:
            raise SpecificationError(f"selection stability is for a lasso or an elastic net; this fit is {getattr(method, 'label', type(method).__name__)}")
        y = model.fitted.to_numpy(float) + model.resid.to_numpy(float)
        return model.equation, method, y, model.design.to_numpy(float), [str(c) for c in model.design.columns], model.design.index, model.provenance
    if isinstance(model, str):
        model = Equation(model)
    if not isinstance(model, Equation):
        raise SpecificationError(f"selection stability takes a lasso fit, or an Equation with data; got {type(model).__name__}")
    if data is None:
        raise SpecificationError("give the data the equation is estimated on")
    method = Lasso() if method is None else method
    if not isinstance(method, (Lasso, ElasticNet)):
        raise SpecificationError(f"the method is Lasso() or ElasticNet(...); got {type(method).__name__}")
    from .estimation.design import linear_design, provenance
    from .ext.sklearn import _check

    _check(model, method.label)
    d = linear_design(model, data, None, None, None, "drop")
    return model, method, d.y, d.X, list(d.names), d.index, provenance(model, method, data, d.index, d.dropped)


@maturity("beta")
@positional(2)
@api("pymetrix:selection_stability")
def selection_stability(model: Any, data: Any = None, method: Any = None, controls: Sequence[str] = (), draws: int = 500,
                        folds: int = 10, cv: Literal["kfold", "time_series"] = "kfold", rule: Literal["min", "1se"] = "min",
                        scale_outcome: bool = False, bootstrap: Any = "pairs", seed: int = 0, workers: int | None = None) -> SelectionStability:
    """Bootstrap selection stability of a lasso or elastic net: refit on ``draws`` bootstrap samples, choosing the
    penalty by cross-validation in each, and report each regressor's selection frequency and coefficients, and the
    post-lasso OLS adjusted R-squared of each draw (Byrne, Goodhead, McMahon and Parle 2023, section 4.1).

    ``model``: a fit by ``Lasso`` or ``ElasticNet`` (its sample and method), or an ``Equation`` with its ``data`` and
    ``method`` (``Lasso()`` by default; ``ElasticNet(l1_ratio=0.99)`` is the paper's). ``controls``: regressors kept in
    every model, unpenalised. ``folds`` and ``cv``: k random folds (``"kfold"``) or expanding windows
    (``"time_series"``); ``rule``: the penalty with the smallest cross-validated error (``"min"``) or the largest within
    one standard error of it (``"1se"``). ``scale_outcome``: divide the outcome by its standard deviation in each fit
    before penalising, as R's glmnet does, so an elastic net matches glmnet's (the lasso is unchanged). ``bootstrap``: ``"pairs"`` (rows drawn with replacement) or a
    ``Bootstrap("pairs", block_length=..., block_type=...)`` for blocks of consecutive rows. ``seed`` makes the draws
    and folds; ``workers`` runs the draws in other processes, with the same numbers."""
    from .bootstrap import _row_draw, resolve, run_draws

    eq, method, y, D, names, index, base_prov = _sample(model, data, method)
    if cv not in ("kfold", "time_series"):
        raise SpecificationError(f"cv is 'kfold' or 'time_series'; got {cv!r}")
    if rule not in ("min", "1se"):
        raise SpecificationError(f"rule is 'min' or '1se'; got {rule!r}")
    if int(folds) < 2:
        raise SpecificationError(f"folds is 2 or more; got {folds}")
    if int(draws) < 1:
        raise SpecificationError(f"draws is 1 or more; got {draws}")
    setting = resolve(bootstrap, int(draws), int(seed), "pairs")
    if setting is None or setting.kind != "pairs":
        raise SpecificationError("the selection bootstrap draws rows of the data: bootstrap='pairs', or Bootstrap('pairs', block_length=...) "
                                 "for blocks of consecutive rows")
    if workers is not None:
        setting = replace(setting, workers=int(workers))
    intercept = "const" in names
    held = []
    for c in controls:
        if str(c) not in names or str(c) == "const":
            raise SpecificationError(f"{c!r} is not a regressor of the equation; its regressors: {', '.join(n for n in names if n != 'const')}")
        held.append(str(c))
    unpen = (["const"] if intercept else []) + held
    free = [n for n in names if n not in unpen]
    if not free:
        raise SpecificationError("every regressor is a control: nothing for the lasso to select")
    W = D[:, [names.index(n) for n in unpen]] if unpen else np.empty((len(y), 0))
    X = D[:, [names.index(n) for n in free]]
    n = len(y)
    if n < 2 * int(folds):
        raise SpecificationError(f"{n} observations: too few for {folds}-fold cross-validation")
    l1 = float(getattr(method, "l1_ratio", 1.0))
    rng = make_rng(setting.seed)
    length = int(setting.block_length or 1) if setting.block_length else 1
    make = lambda k: [(_row_draw(n, setting, rng, length), int(rng.integers(0, 2**31 - 1))) for _ in range(k)]  # noqa: E731
    opts = (l1, int(folds), cv, rule, bool(scale_outcome))
    full_beta, full_penalty, full_adj = _one(y, X, W, opts, make_rng(setting.seed))
    outs, report = run_draws(replace(setting, design="fixed"), _chunk, (y, X, W, opts), make,
                             block_length=length if length > 1 else None)
    procedure = ("pairs bootstrap (rows of the data drawn with replacement)" if length <= 1 else
                 f"pairs bootstrap ({setting.block_type} blocks of {length} rows of the data)")
    report = replace(report, procedure=procedure, block_length=length if length > 1 else None)
    B = np.array([o[0] for o in outs]) + 0.0  # no negative zeros
    pen = np.array([o[1] for o in outs])
    adj = np.array([o[2] for o in outs])
    from ._capture import derived_provenance, replace_seed

    prov = derived_provenance(base_prov, stability={
        "type": "bootstrap selection stability", "method": method.label, "l1_ratio": l1, "folds": int(folds), "cv": cv, "rule": rule,
        "controls": held, "scale_outcome": bool(scale_outcome), "grid": f"{GRID} penalties from the largest useful one to {RATIO:g} of it"},
        bootstrap=report.to_dict())
    prov = replace_seed(prov, setting.seed)
    return SelectionStability(tuple(free), B, pen, adj, full_beta + 0.0, full_penalty, full_adj, controls=tuple(held), intercept=intercept,
                              method=method.label, l1_ratio=l1, folds=int(folds), cv=cv, rule=rule, scale_outcome=bool(scale_outcome),
                              nobs=n, bootstrap=report, seed=int(setting.seed), title=getattr(eq, "text", ""), provenance=prov)
