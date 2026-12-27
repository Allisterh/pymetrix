"""Double/debiased machine learning (Chernozhukov, Chetverikov, Demirer, Duflo, Hansen, Newey and Robins 2018).

    double_ml(data, "y", "d", ["x1", "x2", ...])                          # partially linear regression, OLS learners
    double_ml(data, "y", "d", controls, learner="forest", folds=5, repeats=5)
    double_ml(data, "y", "d", controls, model="pliv", instrument="z")     # partially linear IV
    double_ml(data, "y", "d", controls, model="irm", score="ATTE")        # interactive model: ATE or ATT (doubly robust)
    double_ml(data, "y", "d", controls, score="IV-type", cluster=["firm", "year"])  # the IV-type score, two-way clusters
    dml_sensitivity(fit, cf_y=0.03, cf_d=0.03, benchmark=["x1"], data=data)  # omitted confounding: bounds, robustness values

The models and their Neyman-orthogonal scores psi = psi_a theta + psi_b:

- PLR, Y = D theta + g(X) + U, D = m(X) + V: partialling out, psi = (Y - l(X) - theta (D - m(X))) (D - m(X)),
  with l(X) = E[Y|X] and m(X) = E[D|X];
- PLIV, Y = D theta + g(X) + U, Z = m(X) + V, E[U|Z, X] = 0: psi = (Y - l(X) - theta (D - r(X))) (Z - m(X)),
  with r(X) = E[D|X] and m(X) = E[Z|X];
- the IV-type score of both (``score="IV-type"``): psi = (Y - g(X) - theta D)(D - m(X)), or (Z - m(X)) for PLIV, with
  g(X) = E[Y - theta D|X] learned on Y - theta0 D, theta0 the partialling-out estimate from the same folds (DoubleML's
  two steps);
- IRM, Y = g(D, X) + U, D binary with propensity m(X): the doubly robust (AIPW) scores, for the ATE
  psi = g(1,X) - g(0,X) + D (Y - g(1,X)) / m(X) - (1 - D)(Y - g(0,X)) / (1 - m(X)) - theta, and for the ATT
  psi = D (Y - g(0,X)) / p - m(X) (1 - D)(Y - g(0,X)) / (p (1 - m(X))) - theta D / p, p = P(D = 1).

Nuisance functions are learned by K-fold cross-fitting: each fold's predictions come from learners fitted on the
other folds. theta solves the score averaged over all observations (the paper's DML2). Its variance is
mean(psi^2) / (n J^2), J = mean(psi_a); with ``cluster`` the folds keep each cluster whole and the variance sums psi
within clusters (times G / (G - 1)); with two (``cluster=["firm", "year"]``) the folds are the product of each
dimension's K-fold split of its clusters, a test fold's learners trained on observations sharing neither of its
clusters' folds, and the variance is Chiang, Kato, Ma and Sasaki's (2022) multiway estimator, as DoubleML's. With ``repeats`` > 1 the sample is split again and the estimates are aggregated
by their median, the standard error by sqrt(median(se_s^2 + (theta_s - theta)^2)) (the paper's section 3.4).

``dml_sensitivity`` (``fit.sensitivity()``) bounds the estimate under omitted confounding (Chernozhukov, Cinelli, Newey,
Sharma and Syrgkanis 2022), for the PLR and IRM, as DoubleML's ``sensitivity_analysis`` and ``sensitivity_benchmark``.
Its confidence bounds use each bound's influence function, IF_theta -+ c IF_S; DoubleML's scaled score has the opposite
sign to IF_theta, which swaps its lower and upper standard errors (the bounds and robustness values are unaffected).

Learners: ``"ols"`` (least squares; a logit for the propensity score) needs nothing more; ``"lasso"``, ``"forest"``
and ``"boosting"`` (and pymetrix's ``Lasso()``, ``RandomForest()`` and ``GradientBoosting()`` with their settings)
need scikit-learn (``pip install "pymetrix[ml]"``); ``"lightgbm"`` and ``"xgboost"`` (and ``LightGBM()``, ``XGBoost()``)
need LightGBM or XGBoost (``pip install "pymetrix[lightgbm]"``, ``"pymetrix[xgboost]"``).
"""

from __future__ import annotations

import warnings

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from pymetrix._lazy import stats as sps

from . import _micro
from ._api import api, complement, renamed_arguments, renamed_call
from ._random import generator as make_rng
from .errors import SpecificationError
from .output import Table
from ._maturity import maturity

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["DoubleMLSensitivity", "FittedDoubleML", "dml_learner", "dml_sensitivity", "double_ml"]

LEARNERS = ("ols", "lasso", "forest", "boosting", "lightgbm", "xgboost")


# -- learners ---------------------------------------------------------------------------------------------------------

def _ols_fit(X: np.ndarray, y: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    A = np.column_stack([np.ones(len(X)), X])
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    return lambda Xn: np.column_stack([np.ones(len(Xn)), Xn]) @ b


def _logit_fit(X: np.ndarray, y: np.ndarray, max_iter: int = 100) -> Callable[[np.ndarray], np.ndarray]:
    """A logit by Newton's method, with a tiny ridge so that separated samples still give finite coefficients."""
    A = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(A.shape[1])
    b[0] = np.log(max(y.mean(), 1e-6) / max(1 - y.mean(), 1e-6))
    ridge = 1e-6 * len(y) * np.eye(len(b))
    ridge[0, 0] = 0.0
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-np.clip(A @ b, -35, 35)))
        g = A.T @ (y - p) - ridge @ b
        H = (A * (p * (1 - p))[:, None]).T @ A + ridge
        step = np.linalg.solve(H, g)
        b = b + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return lambda Xn: 1 / (1 + np.exp(-np.clip(np.column_stack([np.ones(len(Xn)), Xn]) @ b, -35, 35)))


def dml_learner(spec: Any, classifier: bool, seed: int) -> tuple[str, Callable[[np.ndarray, np.ndarray], Callable[[np.ndarray], np.ndarray]]]:
    """(label, fit) for a learner given by name (``"ols"``, ``"lasso"``, ``"forest"``, ``"boosting"``, ``"lightgbm"``,
    ``"xgboost"``) or as one of pymetrix's learners; ``fit(X, y)`` returns a predictor (of probabilities, for a classifier)."""
    kind = type(spec).__name__ if not isinstance(spec, str) else spec.lower()
    if kind == "ols":
        return ("logit" if classifier else "least squares"), (_logit_fit if classifier else _ols_fit)
    names = {"lasso": "Lasso", "forest": "RandomForest", "boosting": "GradientBoosting", "lightgbm": "LightGBM", "xgboost": "XGBoost"}
    kind = {v: v for v in names.values()}.get(kind, names.get(kind, kind))
    if kind not in names.values():
        raise SpecificationError(f"a learner is one of {', '.join(map(repr, LEARNERS))} or Lasso(), RandomForest(), GradientBoosting(), "
                                 f"LightGBM(), XGBoost(); not {spec!r}")
    from .adapters import require

    if kind in ("LightGBM", "XGBoost"):  # their own classes give the library's estimator, with pymetrix's fixed settings
        from .ext import boosting

        method = getattr(boosting, kind)() if isinstance(spec, str) else spec
        boosted = method.estimator(classifier, seed=int(method.seed) + seed)

        def fit_boosted(X: np.ndarray, y: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
            m = require("sklearn.base").clone(boosted)
            if classifier:
                m.fit(X, y.astype(int))
                return lambda Xn: m.predict_proba(Xn)[:, 1]
            m.fit(X, y)
            return m.predict

        return f"{method.label} ({method.trees} rounds)", fit_boosted

    def opt(name: str, default: Any) -> Any:
        return default if isinstance(spec, str) else getattr(spec, name, default)

    rs = int(opt("seed", 0)) + seed
    if kind == "Lasso":
        lm, pipe, prep = require("sklearn.linear_model"), require("sklearn.pipeline"), require("sklearn.preprocessing")
        alpha = float(opt("alpha", 0.0))
        cv = int(opt("folds", 5))
        if classifier:
            import inspect

            modern = "use_legacy_attributes" in inspect.signature(lm.LogisticRegressionCV).parameters  # scikit-learn 1.8 on
            l1 = {"l1_ratio": 1.0} if modern else {"penalty": "l1"}
            l1s = {"l1_ratios": (1.0,), "scoring": "neg_log_loss", "use_legacy_attributes": False} if modern else {"penalty": "l1"}
            model = (lm.LogisticRegression(C=1 / alpha, solver="liblinear", random_state=rs, **l1) if alpha > 0
                     else lm.LogisticRegressionCV(cv=cv, solver="liblinear", random_state=rs, **l1s))
            label = "l1-penalised logit"
        else:
            model = lm.Lasso(alpha=alpha, max_iter=100_000) if alpha > 0 else lm.LassoCV(cv=cv, max_iter=100_000, random_state=rs)
            label = "lasso"
        label += f" (penalty {alpha:g})" if alpha > 0 else " (penalty by cross-validation)"
        make = lambda: pipe.make_pipeline(prep.StandardScaler(), model)  # noqa: E731
    elif kind == "RandomForest":
        ens = require("sklearn.ensemble")
        args = dict(n_estimators=int(opt("trees", 500)), min_samples_leaf=int(opt("min_leaf", 5)), max_features=float(opt("max_features", 0.5)),
                    max_depth=opt("max_depth", None), random_state=rs)
        model = ens.RandomForestClassifier(**args) if classifier else ens.RandomForestRegressor(**args)
        label = f"random forest ({args['n_estimators']} trees)"
        make = lambda: model  # noqa: E731
    else:
        ens = require("sklearn.ensemble")
        args = dict(n_estimators=int(opt("trees", 300)), learning_rate=float(opt("learning_rate", 0.05)), max_depth=int(opt("depth", 2)),
                    subsample=float(opt("subsample", 0.8)), random_state=rs)
        model = ens.GradientBoostingClassifier(**args) if classifier else ens.GradientBoostingRegressor(**args)
        label = f"boosted trees ({args['n_estimators']} rounds)"
        make = lambda: model  # noqa: E731

    def fit(X: np.ndarray, y: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        m = require("sklearn.base").clone(make())
        if classifier:
            m.fit(X, y.astype(int))
            return lambda Xn: m.predict_proba(Xn)[:, 1]
        m.fit(X, y)
        return m.predict

    return label, fit


# -- folds and scores -------------------------------------------------------------------------------------------------

def _folds(n: int, k: int, rng: np.random.Generator, groups: np.ndarray | None) -> np.ndarray:
    """A fold number for each observation (0 .. k-1); clusters are kept whole. With two-way ``groups`` (an (n, 2)
    array) each dimension's clusters are split into k folds and an observation's fold is the pair, numbered
    first * k + second (0 .. k^2 - 1): the product of the splits, as Chiang, Kato, Ma and Sasaki (2022)."""
    if groups is not None and groups.ndim == 2:
        out = np.zeros(n, dtype=int)
        for j in range(groups.shape[1]):
            out = out * k + (_folds(n, k, rng, groups[:, j]) if k > 1 else 0)
        return out
    if k == 1:
        return np.zeros(n, dtype=int)
    if groups is None:
        out = np.empty(n, dtype=int)
        out[rng.permutation(n)] = np.arange(n) % k
        return out
    labels, inverse = np.unique(groups, return_inverse=True)
    if len(labels) < k:
        raise SpecificationError(f"{len(labels)} clusters: too few for {k} folds")
    which = np.empty(len(labels), dtype=int)
    which[rng.permutation(len(labels))] = np.arange(len(labels)) % k
    return which[inverse]


def _digits(folds: np.ndarray, per: int, ways: int) -> np.ndarray:
    """Each dimension's fold, (n, ways), from the product fold numbers ``_folds`` gives for multiway clusters."""
    out = np.empty((len(folds), ways), dtype=int)
    rest = np.asarray(folds)
    for j in range(ways - 1, -1, -1):
        out[:, j] = rest % per
        rest = rest // per
    return out


def _cross_fit(fit: Callable, X: np.ndarray, y: np.ndarray, folds: np.ndarray, subset: np.ndarray | None = None,
               per: int | None = None) -> np.ndarray:
    """Out-of-fold predictions of y from X; a learner fitted on the training folds (only rows in ``subset``). With
    ``per`` (two-way clusters: ``folds`` numbers pairs of per-dimension folds, ``per`` in each dimension) a test
    fold's learner is trained only on observations that share neither of its folds."""
    pred = np.empty(len(y))
    digits = _digits(folds, per, 2) if per else None
    for f in np.unique(folds):
        test = folds == f
        if len(np.unique(folds)) == 1:
            train = np.ones(len(y), bool)  # one fold: no cross-fitting
        elif digits is not None:
            train = (digits != digits[test][0]).all(axis=1)
        else:
            train = ~test
        if subset is not None:
            train = train & subset
        if train.sum() < 2:
            raise SpecificationError("a training fold has too few observations for the learner")
        pred[test] = fit(X[train], y[train])(X[test])
    return pred


def _scores(model: str, score: str, y: np.ndarray, d: np.ndarray, z: np.ndarray | None, X: np.ndarray, folds: np.ndarray,
            learners: dict[str, tuple[str, Callable]], trim: float) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """(psi_a, psi_b, out-of-fold RMSE of each nuisance function)."""
    psi_a, psi_b, fits, _ = _scores_and_nuisances(model, score, y, d, z, X, folds, learners, trim)
    return psi_a, psi_b, fits


def _scores_and_nuisances(model: str, score: str, y: np.ndarray, d: np.ndarray, z: np.ndarray | None, X: np.ndarray, folds: np.ndarray,
                          learners: dict[str, tuple[str, Callable]], trim: float, per: int | None = None
                          ) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, np.ndarray]]:
    """(psi_a, psi_b, out-of-fold RMSE of each nuisance function, the out-of-fold nuisance predictions). ``score``
    "IV-type" (partially linear models) adds g(X) = E[Y - theta D|X], learned on Y - theta0 D with theta0 the
    partialling-out estimate from the same folds, as DoubleML does."""
    rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))  # noqa: E731

    def cf(key: str, target: np.ndarray, subset: np.ndarray | None = None) -> np.ndarray:
        return _cross_fit(learners[key][1], X, target, folds, subset, per)

    if model in ("plr", "pliv"):
        l_hat = cf("l", y)
        if model == "plr":
            m_hat = r_hat = cf("m", d)
            v = w = d - m_hat
            fits = {"l(X) = E[Y|X]": rmse(y, l_hat), "m(X) = E[D|X]": rmse(d, m_hat)}
        else:
            assert z is not None
            m_hat, r_hat = cf("m", z), cf("r", d)
            v, w = z - m_hat, d - r_hat
            fits = {"l(X) = E[Y|X]": rmse(y, l_hat), "m(X) = E[Z|X]": rmse(z, m_hat), "r(X) = E[D|X]": rmse(d, r_hat)}
        nuis = {"l": l_hat, "m": m_hat, "r": r_hat}
        if score != "IV-type":
            return -w * v, (y - l_hat) * v, fits, nuis
        theta0 = np.mean((y - l_hat) * v) / np.mean(w * v)
        g_hat = cf("g", y - theta0 * d)
        fits["g(X) = E[Y - theta D|X]"] = rmse(y - theta0 * d, g_hat)
        return -d * v, (y - g_hat) * v, fits, {**nuis, "g": g_hat}
    treated = d == 1
    g0 = cf("g", y, ~treated)
    try:  # the ATT's score does not use g(1,X); its sensitivity analysis does
        g1 = cf("g", y, treated)
    except SpecificationError:
        if score == "ATE":
            raise
        g1 = np.full(len(y), np.nan)
    m = np.clip(cf("m", d), trim, 1 - trim)
    fits = {"g(0,X) = E[Y|D=0,X]": rmse(y[~treated], g0[~treated]), "m(X) = P(D=1|X)": rmse(d, m)}
    nuis = {"g0": g0, "g1": g1, "m": m}
    if score == "ATE":
        fits["g(1,X) = E[Y|D=1,X]"] = rmse(y[treated], g1[treated])
        psi_b = g1 - g0 + d * (y - g1) / m - (1 - d) * (y - g0) / (1 - m)
        return -np.ones(len(y)), psi_b, fits, nuis
    p = d.mean()
    psi_b = d * (y - g0) / p - m * (1 - d) * (y - g0) / (p * (1 - m))
    return -d / p, psi_b, fits, nuis


def _multiway_cells(folds: np.ndarray, groups: np.ndarray, per: int) -> list[tuple[np.ndarray, list[int]]]:
    """For each product fold: its observations and, per dimension, how many clusters that dimension's fold holds."""
    digits = _digits(folds, per, groups.shape[1])
    out = []
    for f in np.unique(folds):
        test = folds == f
        sizes = [len(np.unique(groups[digits[:, j] == digits[test][0, j], j])) for j in range(groups.shape[1])]
        out.append((test, sizes))
    return out


def _covariance(cols: np.ndarray, psi_a: np.ndarray, groups: np.ndarray | None, folds: np.ndarray | None = None,
                per: int | None = None) -> np.ndarray:
    """The variance matrix of the estimates whose scores are the columns of ``cols`` (n, p) and whose derivative is
    ``psi_a``: sum(psi psi') / (n^2 J^2), J = mean(psi_a), without clusters; G / (G - 1) sum_g s_g s_g' / (n^2 J^2)
    with one-way clusters (s_g: the cluster's sum); with two-way clusters (``groups`` (n, 2), ``folds`` the product
    folds, ``per`` folds in each dimension) Chiang, Kato, Ma and Sasaki's (2022) estimator as DoubleML computes it:
    within each product fold, the outer products of the sums by each dimension's clusters, weighted by
    min(|I|, |J|) / (|I| |J|)^2 (|I|, |J|: the clusters in each dimension's fold) and averaged over the K^2 folds,
    over min(C1, C2) J^2, where J is psi_a summed within each fold over |I| |J| and averaged over the folds."""
    cols = np.asarray(cols, float).reshape(len(psi_a), -1)
    n = len(psi_a)
    if groups is None:
        return cols.T @ cols / (n**2 * psi_a.mean() ** 2)
    if groups.ndim == 1:
        sums = pd.DataFrame(cols).groupby(groups).sum().to_numpy()
        G = len(sums)
        return G / (G - 1) * sums.T @ sums / (n**2 * psi_a.mean() ** 2)
    assert folds is not None and per is not None
    ways = groups.shape[1]
    gamma, j_hat = np.zeros((cols.shape[1], cols.shape[1])), 0.0
    for test, sizes in _multiway_cells(folds, groups, per):
        const = min(sizes) / np.prod(sizes) ** 2
        for j in range(ways):
            sums = pd.DataFrame(cols[test]).groupby(groups[test, j]).sum().to_numpy()
            gamma += const * sums.T @ sums
        j_hat += psi_a[test].sum() / np.prod(sizes)
    J = j_hat / per**ways
    smallest = min(len(np.unique(groups[:, j])) for j in range(ways))
    return gamma / per**ways / (smallest * J**2)


def _solve(psi_a: np.ndarray, psi_b: np.ndarray, groups: np.ndarray | None, folds: np.ndarray | None = None,
           per: int | None = None) -> tuple[float, float]:
    """theta and its standard error from the stacked scores. With two-way clusters, theta is the root of the scores
    summed within each product fold and weighted by 1 / (|I| |J|) (DoubleML's DML2 for clustered data)."""
    if groups is not None and groups.ndim == 2:
        assert folds is not None and per is not None
        weights = np.empty(len(psi_a))
        for test, sizes in _multiway_cells(folds, groups, per):
            weights[test] = 1.0 / np.prod(sizes)
        theta = -(weights * psi_b).sum() / (weights * psi_a).sum()
    else:
        theta = -psi_b.sum() / psi_a.sum()
    psi = psi_a * theta + psi_b
    var = _covariance(psi, psi_a, groups, folds, per)[0, 0]
    return float(theta), float(np.sqrt(var))


def _sensitivity_elements(model: str, score: str, theta: float, y: np.ndarray, d: np.ndarray, nuis: dict[str, np.ndarray]
                          ) -> tuple[float, float, np.ndarray, np.ndarray]:
    """(sigma2, nu2, psi_sigma2, psi_nu2): the outcome's residual variance, the Riesz representer's second moment and
    their influence functions (Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis 2022), as DoubleML computes them."""
    if model == "plr":
        resid = y - nuis["g"] - theta * d if score == "IV-type" else y - nuis["l"] - theta * (d - nuis["m"])
        v = d - nuis["m"]
        nu2 = float(1.0 / np.mean(v**2))
        psi_nu2 = nu2 - v**2 * nu2**2
    else:  # irm
        m, g0, g1 = nuis["m"], nuis["g0"], nuis["g1"]
        resid = y - d * g1 - (1 - d) * g0
        if score == "ATE":
            weights = weights_bar = np.ones(len(y))
        else:
            p = d.mean()
            weights, weights_bar = d / p, m / p
        m_alpha = weights * weights_bar * (1 / m + 1 / (1 - m))
        rr = weights_bar * (d / m - (1 - d) / (1 - m))
        element = 2 * m_alpha - rr**2
        nu2 = float(np.mean(element))
        psi_nu2 = element - nu2
        if nu2 <= 0:  # the orthogonal estimate can be negative in a small sample: the plain one instead (as DoubleML)
            nu2 = float(np.mean(rr**2))
            psi_nu2 = rr**2 - nu2
    sigma2 = float(np.mean(resid**2))
    return sigma2, nu2, resid**2 - sigma2, psi_nu2


# -- the result -------------------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class FittedDoubleML:
    """A double/debiased machine-learning estimate: the causal parameter, its standard error, and each split's estimate."""

    model: str  # "plr", "pliv" or "irm"
    score: str  # "partialling out", "IV-type", "ATE" or "ATTE"
    outcome: str
    treatment: str
    instrument: str | None
    controls: tuple[str, ...]
    theta: float
    se: float
    thetas: np.ndarray = field(repr=False)  # one estimate per repetition of the sample split
    ses: np.ndarray = field(repr=False)
    learners: dict[str, str] = field(repr=False)  # nuisance function -> learner
    nuisance_rmse: pd.DataFrame = field(repr=False)  # out-of-fold RMSE of each nuisance function, by repetition
    folds: int = 5
    repeats: int = 1
    nobs: int = 0
    clusters: int | None = None  # two-way: the smaller dimension's number of clusters (it sets the rate)
    cluster: str | None = None  # two-way: the two names, "firm, year"
    splits: np.ndarray = field(default=None, repr=False)  # (n, repeats) fold of each observation in each repetition
    alpha: float = 0.05
    provenance: Any = field(default=None, repr=False)
    cluster_counts: tuple[int, ...] = ()  # the number of clusters in each dimension (one or two)
    sensitivity_elements: dict[str, Any] | None = field(default=None, repr=False)  # for sensitivity(): see there
    settings: dict[str, Any] | None = field(default=None, repr=False)  # double_ml's arguments, to refit for a benchmark

    stage = "estimate"
    next_steps = (("Sensitivity analysis…", "DoubleMLSensitivityAnalysis", "fit", "estimate"),)

    @property
    def params(self) -> Any:
        from .estimation.params import PointEstimate

        return PointEstimate((self.treatment,), np.array([self.theta]), np.array([[self.se**2]]))

    @property
    def stats(self) -> dict[str, float]:
        out: dict[str, float] = {"nobs": float(self.nobs), "folds": float(self.folds), "repeats": float(self.repeats)}
        if self.clusters:
            out["clusters"] = float(self.clusters)
        return out

    def interval(self, alpha: float | None = None) -> tuple[float, float]:
        q = sps.norm.ppf(1 - (self.alpha if alpha is None else alpha) / 2)
        return self.theta - q * self.se, self.theta + q * self.se

    def summary(self) -> Table:
        label = {"plr": "Partially linear regression", "pliv": "Partially linear IV", "irm": "Interactive regression model"}[self.model]
        what = {"partialling out": "the effect", "IV-type": "the effect (IV-type score)", "ATE": "the average effect (ATE)",
                "ATTE": "the average effect on the treated (ATT)"}[self.score]
        two_way = len(self.cluster_counts) == 2
        if self.folds == 1:
            split = "no cross-fitting (nuisances fitted on the whole sample)"
        elif two_way:
            split = f"{self.folds} x {self.folds} cross-fitting (each cluster dimension split in {self.folds})"
        else:
            split = f"{self.folds}-fold cross-fitting"
        if two_way:
            a, b = (self.cluster or ", ").split(", ", 1)
            errors = (f"Standard errors clustered two ways, by {a} ({self.cluster_counts[0]} clusters) and {b} "
                      f"({self.cluster_counts[1]}): Chiang, Kato, Ma and Sasaki (2022).")
        elif self.cluster:
            errors = f"Standard errors clustered by {self.cluster} ({self.clusters} clusters)."
        else:
            errors = "Heteroskedasticity-robust standard errors from the score."
        notes = [f"{label}: {what} of {self.treatment} on {self.outcome}"
                 + (f", instrument {self.instrument}" if self.instrument else "") + f"; {len(self.controls)} controls, {self.nobs} observations.",
                 f"{split}, {self.repeats} repetition(s)" + (", median aggregation." if self.repeats > 1 else "."),
                 "Learners: " + "; ".join(f"{k}: {v}" for k, v in self.learners.items()) + ".",
                 errors]
        return _micro.coefficient_table([self.treatment], [self.theta], [self.se], f"Double machine learning: {self.outcome}", notes,
                                        index_name="parameter")

    def splits_table(self) -> pd.DataFrame:
        q = sps.norm.ppf(1 - self.alpha / 2)
        frame = pd.DataFrame({"estimate": self.thetas, "std err": self.ses, "lower": self.thetas - q * self.ses,
                              "upper": self.thetas + q * self.ses}, index=pd.Index([f"split {i + 1}" for i in range(len(self.thetas))], name="repetition"))
        return frame

    def plot(self) -> Any:
        from .figures import Estimates, Figure, Panel

        t = self.splits_table()
        lo, hi = self.interval()
        est = pd.concat([t["estimate"], pd.Series([self.theta], index=["aggregate"])])
        lower = pd.concat([t["lower"], pd.Series([lo], index=["aggregate"])])
        upper = pd.concat([t["upper"], pd.Series([hi], index=["aggregate"])])
        return Figure((Panel((Estimates(est, lower, upper, f"{self.treatment}"),), title=f"Double ML: {self.treatment} on {self.outcome}, by sample split"),))

    @renamed_arguments(level=("alpha", complement))
    def sensitivity(self, cf_y: float = 0.03, cf_d: float = 0.03, rho: float = 1.0, alpha: float = 0.05, null: float = 0.0,
                    benchmark: Sequence[str] | None = None, data: Dataset | None = None) -> DoubleMLSensitivity:
        """Sensitivity of the estimate to omitted confounding (Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis
        2022): ``dml_sensitivity``."""
        return dml_sensitivity(self, cf_y=cf_y, cf_d=cf_d, rho=rho, alpha=alpha, null=null, benchmark=benchmark, data=data)

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.summary().to_frame()

    def __repr__(self) -> str:
        return f"<FittedDoubleML {self.model} {self.treatment} on {self.outcome}: {self.theta:.4g} (s.e. {self.se:.3g})>"


@maturity("beta")
@api("pymetrix:double_ml")
def double_ml(data: Dataset, outcome: str, treatment: str, controls: Sequence[str], model: Literal["plr", "pliv", "irm"] = "plr",
              instrument: str | None = None, score: Literal["ATE", "ATTE", "partialling out", "IV-type"] = "ATE", learner: Any = "ols",
              learner_treatment: Any = None, folds: int = 5, repeats: int = 1, cluster: str | Sequence[str] | None = None, trim: float = 0.01,
              seed: int = 0) -> FittedDoubleML:
    """Double/debiased machine learning of the effect of ``treatment`` on ``outcome`` given ``controls``: ``model``
    ``"plr"`` (partially linear), ``"pliv"`` (partially linear IV, with ``instrument``) or ``"irm"`` (interactive, a
    0/1 treatment). ``score``: for the interactive model ``"ATE"`` or ``"ATTE"``; for the partially linear models
    ``"partialling out"`` (the default) or ``"IV-type"``. ``learner`` learns the outcome's nuisance functions and
    ``learner_treatment`` (default: the same) the treatment's and instrument's; ``folds`` for cross-fitting (1: none),
    ``repeats`` sample splits aggregated by the median; ``cluster`` a series or axis for clustered errors and folds, or
    two of them for two-way clustering."""
    controls = _micro.names(controls)
    model = str(model).lower()  # type: ignore[assignment]
    if model not in ("plr", "pliv", "irm"):
        raise SpecificationError(f"model is 'plr', 'pliv' or 'irm', not {model!r}")
    if not controls:
        raise SpecificationError("double machine learning needs controls (the X the nuisance functions depend on)")
    if model == "pliv" and not instrument:
        raise SpecificationError("the partially linear IV model needs an instrument")
    if model != "pliv" and instrument:
        raise SpecificationError("an instrument goes with model='pliv'")
    if score not in ("ATE", "ATTE", "partialling out", "IV-type"):
        raise SpecificationError(f"score is 'ATE' or 'ATTE' (interactive model), 'partialling out' or 'IV-type' (partially linear), not {score!r}")
    if model == "irm" and score not in ("ATE", "ATTE"):
        raise SpecificationError(f"the interactive model's score is 'ATE' or 'ATTE', not {score!r}")
    if folds < 1 or repeats < 1:
        raise SpecificationError("folds and repeats must be at least 1")
    if not 0 <= trim < 0.5:
        raise SpecificationError("trim is between 0 and 0.5")
    clusters_by = _micro.names(cluster) if cluster else []
    if len(clusters_by) > 2:
        raise SpecificationError(f"clusters in one or two dimensions, not {len(clusters_by)}")
    if len(set(clusters_by)) < len(clusters_by):
        raise SpecificationError("two-way clusters need two different series or axes")
    from ._capture import capture

    wanted = [outcome, treatment, *([instrument] if instrument else []), *controls, *clusters_by]
    frame = _micro.columns(data, wanted, "double machine learning")
    numeric = [outcome, treatment, *([instrument] if instrument else []), *controls]
    y, d = _micro.numeric(frame, [outcome], "double ML")[:, 0], _micro.numeric(frame, [treatment], "double ML")[:, 0]
    z = _micro.numeric(frame, [instrument], "double ML")[:, 0] if instrument else None
    X = _micro.numeric(frame, controls, "double ML")
    n = len(y)
    if n < 2 * max(folds, 2) + X.shape[1]:
        raise SpecificationError(f"{n} observations: too few for {folds} folds and {X.shape[1]} controls")
    if model == "irm" and not np.isin(d, (0.0, 1.0)).all():
        raise SpecificationError(f"the interactive model needs a 0/1 treatment; {treatment} takes other values")
    if model == "irm" and (d.min() == d.max()):
        raise SpecificationError(f"{treatment} must have both treated and untreated observations")
    if len(clusters_by) == 2:
        groups: np.ndarray | None = np.column_stack([pd.factorize(frame[c])[0] for c in clusters_by])
        per: int | None = folds
    else:
        groups, per = (frame[clusters_by[0]].to_numpy() if clusters_by else None), None
    score_name = score if model == "irm" else ("IV-type" if score == "IV-type" else "partialling out")
    lt = learner if learner_treatment is None else learner_treatment
    rng = make_rng(seed)
    thetas, ses, fits, splits, used = [], [], [], [], {}
    sens: dict[str, list[Any]] = {"S": [], "V": [], "sigma2": [], "nu2": []}
    with capture() as caught:
        for r in range(repeats):
            sub = int(rng.integers(0, 2**31 - 1))
            if model == "plr":
                learners = {"l": dml_learner(learner, False, sub), "m": dml_learner(lt, False, sub)}
                labels = {"l(X) = E[Y|X]": learners["l"][0], "m(X) = E[D|X]": learners["m"][0]}
            elif model == "pliv":
                learners = {"l": dml_learner(learner, False, sub), "m": dml_learner(lt, False, sub), "r": dml_learner(lt, False, sub)}
                labels = {"l(X) = E[Y|X]": learners["l"][0], "m(X) = E[Z|X]": learners["m"][0], "r(X) = E[D|X]": learners["r"][0]}
            else:
                learners = {"g": dml_learner(learner, False, sub), "m": dml_learner(lt, True, sub)}
                labels = {"g(D,X) = E[Y|D,X]": learners["g"][0], "m(X) = P(D=1|X)": learners["m"][0]}
            if score_name == "IV-type":
                learners["g"] = dml_learner(learner, False, sub)
                labels["g(X) = E[Y - theta D|X]"] = learners["g"][0]
            used = labels
            f = _folds(n, folds, rng, groups)
            psi_a, psi_b, rmse, nuis = _scores_and_nuisances(model, score_name, y, d, z, X, f, learners, trim, per)
            if not np.isfinite(psi_a).all() or abs(psi_a.sum()) < 1e-12:
                raise SpecificationError("the score's derivative is zero: the treatment (or instrument) has no variation left given the controls")
            t, s = _solve(psi_a, psi_b, groups, f, per)
            thetas.append(t)
            ses.append(s)
            fits.append(rmse)
            splits.append(f)
            if model != "pliv" and all(np.isfinite(v).all() for v in nuis.values()):
                sigma2, nu2, psi_sigma2, psi_nu2 = _sensitivity_elements(model, score_name, t, y, d, nuis)
                S = np.sqrt(sigma2 * nu2)
                influence = -(psi_a * t + psi_b) / psi_a.mean()
                psi_S = (sigma2 * psi_nu2 + nu2 * psi_sigma2) / (2 * S)
                sens["V"].append(_covariance(np.column_stack([influence, psi_S]), np.ones(n), groups, f, per))
                sens["S"].append(S)
                sens["sigma2"].append(sigma2)
                sens["nu2"].append(nu2)
    thetas_a, ses_a = np.array(thetas), np.array(ses)
    theta = float(np.median(thetas_a))
    se = float(np.sqrt(np.median(ses_a**2 + (thetas_a - theta) ** 2))) if repeats > 1 else float(ses_a[0])
    nuisance = pd.DataFrame(fits, index=pd.Index([f"split {i + 1}" for i in range(repeats)], name="repetition"))
    elements = ({key: np.array(value) for key, value in sens.items()} | {"var_y": float(np.var(y))}) if len(sens["S"]) == repeats else None
    spec = {"outcome": outcome, "treatment": treatment, "controls": controls, "model": model, "instrument": instrument, "score": score_name,
            "learner": str(learner), "learner_treatment": str(lt), "folds": folds, "repeats": repeats,
            "cluster": (clusters_by if len(clusters_by) == 2 else cluster), "trim": trim}
    prov = _micro.provenance(spec, data, frame, numeric, caught, {"type": "double machine learning", "model": model, "score": score_name,
                                                                  "learners": dict(used)}, seed=seed)
    settings = {"outcome": outcome, "treatment": treatment, "controls": tuple(controls), "model": model, "instrument": instrument,
                "score": score, "learner": learner, "learner_treatment": learner_treatment, "folds": folds, "repeats": repeats,
                "cluster": clusters_by or None, "trim": trim, "seed": seed}
    counts = tuple(len(np.unique(frame[c].to_numpy() if len(clusters_by) == 1 else groups[:, j])) for j, c in enumerate(clusters_by))  # type: ignore[index]
    return FittedDoubleML(model, score_name, outcome, treatment, instrument, tuple(controls), theta, se, thetas_a, ses_a, dict(used), nuisance,
                          folds, repeats, n, min(counts) if counts else None, ", ".join(clusters_by) or None, np.column_stack(splits), 0.05, prov,
                          counts, elements, settings)


# -- sensitivity to omitted confounding -------------------------------------------------------------------------------

def _strength(cf_y: float, cf_d: float, rho: float) -> float:
    """|rho| sqrt(cf_y cf_d / (1 - cf_d)): the multiple of S = sqrt(sigma^2 nu^2) the confounder can move theta by."""
    return abs(rho) * float(np.sqrt(cf_y * cf_d / (1 - cf_d)))


def _bounds(elements: dict[str, Any], thetas: np.ndarray, strength: float, level: float) -> dict[str, float]:
    """The bounds on theta and their one-sided confidence bounds for one confounding strength, aggregated over the
    sample splits by the median (DoubleML's aggregation: the standard errors back out of the medians of the
    estimates plus 1.96 standard errors)."""
    S, V = elements["S"], elements["V"]
    lo, hi = thetas - strength * S, thetas + strength * S
    se_lo = np.sqrt(np.maximum(V[:, 0, 0] - 2 * strength * V[:, 0, 1] + strength**2 * V[:, 1, 1], 0))
    se_hi = np.sqrt(np.maximum(V[:, 0, 0] + 2 * strength * V[:, 0, 1] + strength**2 * V[:, 1, 1], 0))
    q = sps.norm.ppf(level)
    agg = lambda t, s: (float(np.median(t)), float((np.median(t + 1.96 * s) - np.median(t)) / 1.96))  # noqa: E731
    (t_lo, s_lo), (t_hi, s_hi) = agg(lo, se_lo), agg(hi, se_hi)
    return {"theta lower": t_lo, "theta upper": t_hi, "se lower": s_lo, "se upper": s_hi,
            "ci lower": float(np.median(lo - q * se_lo)), "ci upper": float(np.median(hi + q * se_hi))}


def _robustness(elements: dict[str, Any], thetas: np.ndarray, theta: float, rho: float, level: float, null: float) -> tuple[float, float]:
    """The robustness values: the confounding strength cf_y = cf_d at which the bound (RV) or its confidence bound
    (RVa) nearest the null reaches it; 0 if it already does with no confounding, 1 if no strength below 1 does."""
    from scipy.optimize import brentq

    side = "upper" if null > theta else "lower"

    def gap(value: float, key: str) -> float:
        b = _bounds(elements, thetas, _strength(value, value, rho), level)[f"{key} {side}"]
        return (b - null) if side == "lower" else (null - b)

    out = []
    for key in ("theta", "ci"):
        top = 1 - 1e-9
        if gap(0.0, key) <= 0:
            out.append(0.0)
        elif rho == 0 or gap(top, key) > 0:
            out.append(1.0)
        else:
            out.append(float(brentq(gap, 0.0, top, args=(key,), xtol=1e-12)))
    return out[0], out[1]


def _gain(long: FittedDoubleML, short: FittedDoubleML) -> dict[str, float]:
    """DoubleML's gain statistics: the cf_y, cf_d and rho that dropping the benchmark covariates implies."""
    el, es = long.sensitivity_elements, short.sensitivity_elements
    assert el is not None and es is not None
    r2_long, r2_short = 1 - el["sigma2"] / el["var_y"], 1 - es["sigma2"] / el["var_y"]
    r2_riesz = es["nu2"] / el["nu2"]
    cf_y = np.clip((r2_long - r2_short) / (1 - r2_long), 0, 1)
    cf_d = np.clip((1 - r2_riesz) / r2_riesz, 0, 1)
    delta = short.thetas - long.thetas
    var_g, var_riesz = es["sigma2"] - el["sigma2"], el["nu2"] - es["nu2"]
    ok = (var_g > 0) & (var_riesz > 0)
    denom = np.sqrt(np.where(ok, var_g * var_riesz, 1.0))
    rho = np.where(ok, np.clip(np.abs(delta) / np.where(ok, denom, 1.0), 0, 1), 1.0) * np.sign(delta)
    return {"cf_y": float(np.median(cf_y)), "cf_d": float(np.median(cf_d)), "rho": float(np.median(rho)), "delta theta": float(np.median(delta))}


@dataclass(frozen=True, eq=False)
class DoubleMLSensitivity:
    """Bounds on a double ML estimate under omitted confounding (Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis
    2022, "Long Story Short"): with a confounder that explains a share ``cf_y`` of the outcome's residual variation
    and raises the Riesz representer's variation by a share ``cf_d``, correlated ``rho``, theta lies within
    theta +- |rho| sqrt(cf_y cf_d / (1 - cf_d)) S, S = sqrt(sigma^2 nu^2); with one-sided confidence bounds at
    ``level``, and the robustness values RV and RVa: the strength cf_y = cf_d that moves the bound (or its confidence
    bound) to ``null``."""

    fit: FittedDoubleML = field(repr=False)
    cf_y: float
    cf_d: float
    rho: float
    alpha: float
    null: float
    bounds: dict[str, float]
    rv: float
    rva: float
    benchmark: pd.DataFrame | None = field(default=None, repr=False)  # one row per benchmark set: cf_y, cf_d, rho, delta theta
    provenance: Any = field(default=None, repr=False)

    @property
    def level(self) -> Any:  # the old name, as it read: 1 - alpha
        warnings.warn(f"{type(self).__name__}.level is deprecated; use .alpha (= 1 - level)", DeprecationWarning, stacklevel=2)
        return complement(self.alpha)

    @property
    def _level(self) -> float:  # the bounds' confidence level, 1 - alpha
        return complement(self.alpha)

    def __setstate__(self, state: dict[str, Any]) -> None:  # pickled (in a project's cache) before the rename
        if "level" in state:
            state["alpha"] = complement(state.pop("level"))
        self.__dict__.update(state)

    stage = "estimate"

    def table(self) -> pd.DataFrame:
        b = self.bounds
        return pd.DataFrame({"estimate": [self.fit.theta] * 2, "bound": [b["theta lower"], b["theta upper"]],
                             "std err": [b["se lower"], b["se upper"]], "confidence bound": [b["ci lower"], b["ci upper"]]},
                            index=pd.Index(["lower", "upper"], name="side"))

    def summary(self) -> Table:
        f, b = self.fit, self.bounds
        rows = [["theta", f.theta], ["lower bound", b["theta lower"]], ["upper bound", b["theta upper"]],
                [f"lower confidence bound ({self._level:.0%})", b["ci lower"]], [f"upper confidence bound ({self._level:.0%})", b["ci upper"]],
                [f"robustness value RV (null {self.null:g})", self.rv], [f"robustness value RVa (null {self.null:g}, {self._level:.0%})", self.rva]]
        notes = [f"A confounder explaining {self.cf_y:.1%} of {f.outcome}'s residual variation (cf_y) and {self.cf_d:.1%} of the Riesz "
                 f"representer's (cf_d), with |rho| = {abs(self.rho):g}, could move the estimate by at most "
                 f"{b['theta upper'] - f.theta:.4g}.",
                 "RV: the strength (cf_y = cf_d) at which the bound nearest the null reaches it; RVa: the same for its confidence bound.",
                 "Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis (2022); confidence bounds one-sided at the level."]
        if self.benchmark is not None:
            for name, row in self.benchmark.iterrows():
                notes.append(f"Benchmark {name}: cf_y {row['cf_y']:.4g}, cf_d {row['cf_d']:.4g}, rho {row['rho']:.3g} "
                             f"(dropping it moves theta by {row['delta theta']:.4g}).")
        return Table(["value"], [[v] for _, v in rows], index=[k for k, _ in rows], index_name="", title=f"Sensitivity to omitted confounding: {f.treatment} on {f.outcome}", notes=notes)

    def grid(self, cf_y: Sequence[float] | None = None, cf_d: Sequence[float] | None = None, value: Literal["theta", "ci"] = "theta") -> pd.DataFrame:
        """The bound nearest the null (or its confidence bound, ``value="ci"``) over a grid: cf_y down the rows, cf_d
        across the columns; by default from 0 to 0.15, or past the benchmarks."""
        top = 0.15
        if self.benchmark is not None and len(self.benchmark):
            top = max(top, 1.1 * float(self.benchmark[["cf_y", "cf_d"]].to_numpy().max()))
        top = min(top, 0.99)
        ys = np.linspace(0, top, 31) if cf_y is None else np.asarray(cf_y, float)
        ds = np.linspace(0, top, 31) if cf_d is None else np.asarray(cf_d, float)
        el = self.fit.sensitivity_elements
        side = "upper" if self.null > self.fit.theta else "lower"
        cells = [[_bounds(el, self.fit.thetas, _strength(a, b, self.rho), self._level)[f"{value} {side}"] for b in ds] for a in ys]  # type: ignore[arg-type]
        return pd.DataFrame(cells, index=pd.Index(np.round(ys, 6), name="cf_y"), columns=pd.Index(np.round(ds, 6), name="cf_d"))

    def plot(self, value: Literal["theta", "ci"] = "theta") -> Any:
        from .figures import Contour, Figure, Panel, Scatter

        grid = self.grid(value=value)
        layers: list[Any] = [Contour(grid, label="bound" if value == "theta" else "confidence bound"),
                             Contour(grid, levels=(self.null,), filled=False, clabel=True, color="black", colorbar=False),
                             Scatter(pd.Series([self.cf_d]), pd.Series([self.cf_y]), label=f"scenario: cf_y {self.cf_y:g}, cf_d {self.cf_d:g}")]
        if self.benchmark is not None:
            for name, row in self.benchmark.iterrows():
                layers.append(Scatter(pd.Series([row["cf_d"]]), pd.Series([row["cf_y"]]), label=f"benchmark: {name}"))
        side = "upper" if self.null > self.fit.theta else "lower"
        what = "bound" if value == "theta" else f"{self._level:.0%} confidence bound"
        return Figure((Panel(tuple(layers), title=f"Sensitivity of {self.fit.treatment}'s effect: the {side} {what}, |rho| = {abs(self.rho):g}",
                             xlabel="cf_d (Riesz representer)", ylabel="cf_y (outcome)"),))

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.table()

    def __repr__(self) -> str:
        b = self.bounds
        return f"<DoubleMLSensitivity {self.fit.treatment}: [{b['theta lower']:.4g}, {b['theta upper']:.4g}], RV {self.rv:.3g}>"


DoubleMLSensitivity.__init__ = renamed_arguments(level=("alpha", complement))(DoubleMLSensitivity.__init__)  # type: ignore[method-assign]


@maturity("beta")
@renamed_arguments(level=("alpha", complement))
@api("pymetrix:dml_sensitivity", version=2)
def dml_sensitivity(fit: FittedDoubleML, cf_y: float = 0.03, cf_d: float = 0.03, rho: float = 1.0, alpha: float = 0.05, null: float = 0.0,
                    benchmark: Sequence[str] | None = None, data: Dataset | None = None) -> DoubleMLSensitivity:
    """Sensitivity of a double ML estimate (partially linear regression, or the interactive model's ATE or ATT) to an
    omitted confounder (Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis 2022), as DoubleML's
    ``sensitivity_analysis``: the bounds on theta when the confounder explains a share ``cf_y`` of the outcome's
    residual variation and ``cf_d`` of the Riesz representer's, correlated ``rho``, their one-sided confidence bounds
    at ``1 - alpha`` and the robustness values for ``null``. ``benchmark``: observed controls to judge the strengths by,
    the model refitted on ``data`` without each (comma-separated names in one string drop together), with the same
    folds and learners (DoubleML's ``sensitivity_benchmark``)."""
    level = complement(alpha)
    if not isinstance(fit, FittedDoubleML):
        raise SpecificationError("a sensitivity analysis needs a double ML fit (double_ml)")
    if fit.model == "pliv":
        raise SpecificationError("the sensitivity analysis covers the partially linear regression and the interactive model, not the IV model")
    if fit.sensitivity_elements is None:
        raise SpecificationError("this fit has no sensitivity elements (a nuisance function could not be learned on every fold)")
    if not (0 <= cf_y < 1 and 0 <= cf_d < 1):
        raise SpecificationError("cf_y and cf_d are shares, in [0, 1)")
    if not -1 <= rho <= 1:
        raise SpecificationError("rho is a correlation, in [-1, 1]")
    if not 0 < level < 1:
        raise SpecificationError(f"alpha is between 0 and 1, e.g. 0.05 for 95% bounds; got {alpha}")
    el = fit.sensitivity_elements
    bounds = _bounds(el, fit.thetas, _strength(cf_y, cf_d, rho), level)
    rv, rva = _robustness(el, fit.thetas, fit.theta, rho, level, null)
    table = None
    sets = [_micro.names(b) for b in ([benchmark] if isinstance(benchmark, str) else (benchmark or []))]
    if sets:
        if data is None:
            raise SpecificationError("a benchmark refits the model: give the data")
        if fit.settings is None:
            raise SpecificationError("this fit does not record its settings, so it cannot be refitted for a benchmark")
        rows = {}
        for names in sets:
            unknown = [c for c in names if c not in fit.controls]
            if unknown:
                raise SpecificationError(f"a benchmark is among the controls; {', '.join(unknown)} is not")
            kept = [c for c in fit.controls if c not in names]
            if not kept:
                raise SpecificationError("a benchmark cannot drop every control")
            short = double_ml(data, **{**fit.settings, "controls": kept})
            rows[", ".join(names)] = _gain(fit, short)
        table = pd.DataFrame.from_dict(rows, orient="index")
        table.index.name = "benchmark"
    prov = None
    if fit.provenance is not None:
        import dataclasses

        prov = dataclasses.replace(fit.provenance, spec={**dict(fit.provenance.spec), "sensitivity": {
            "cf_y": cf_y, "cf_d": cf_d, "rho": rho, "level": level, "null": null, "benchmark": [", ".join(s) for s in sets]}})
    return DoubleMLSensitivity(fit, float(cf_y), float(cf_d), float(rho), float(alpha), float(null), bounds, rv, rva, table, prov)


renamed_call("pymetrix:dml_sensitivity", 1, level=("alpha", complement))
