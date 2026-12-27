"""Causal forests: heterogeneous treatment effects by honest, generalized random forests (Wager and Athey 2018;
Athey, Tibshirani and Wager 2019), next to double machine learning.

    cf = causal_forest(data, "y", "d", ["x1", "x2", "x3"])                     # CATE per observation, ATE, ATT
    cf = causal_forest(data, "y", "d", modifiers, confounders=["w1", "w2"], cluster="school")
    cf.summary(); cf.cate; cf.importance; cf.blp(["x1"]); cf.calibration()
    cf.predict(new_data)                                                       # effects at other covariate values

The model is Y = theta(X) D + g(X, W) + U with E[U | D, X, W] = 0: the effect theta(X) of the treatment D varies with
the controls X (the effect modifiers, which also confound), and W are confounders that do not modify the effect.
D is binary (a 0/1 treatment: theta(X) is the conditional average treatment effect) or continuous (the conditional
average partial effect).

**Local centering.** The outcome's and the treatment's conditional means l(X, W) = E[Y|X, W] and m(X, W) = E[D|X, W]
(the propensity score for a 0/1 treatment) are learned by K-fold cross-fitting with double ML's learners (``"forest"``
by default; ``"ols"``, ``"lasso"``, ``"boosting"``, LightGBM, XGBoost), and the forest works on the residuals
Y~ = Y - l, D~ = D - m (Robinson's transformation; the R-learner).

**The forest.** Trees come in little bags of ``group_size``: each bag draws a half-sample of the observations (of
whole clusters, with ``cluster``), and each of its trees takes a ``sample_fraction`` subsample of the whole data from
that half-sample and splits it in two halves (honesty): one grows the tree, the other estimates its leaves. A tree
is grown by CART (scikit-learn's ``DecisionTreeRegressor``, ``min_leaf`` and ``max_features`` as given) on GRF's
gradient pseudo-outcomes rho_i = (D~_i - mean D~)(Y~_i - mean Y~ - theta (D~_i - mean D~)) / var(D~), computed once
on the growing half (GRF recomputes them at every parent node; here the CART criterion on the root's
pseudo-outcomes is its first-order approximation). The forest's weights alpha_i(x) average, over the trees, 1 /
|leaf| for the estimation-half observations sharing x's leaf, and theta(x) solves the locally weighted, locally
centred moment: theta(x) = cov_alpha(D~, Y~) / var_alpha(D~).

**Inference.** theta(x)'s variance is estimated by the bootstrap of little bags (Sexton and Laake 2009; Athey,
Tibshirani and Wager 2019, section 4): the variance between bags of each bag's average score, less the within-bag
part, divided by var_alpha(D~)^2 (when the difference is negative, the between-bag variance alone, conservatively).
Each observation's own effect is estimated out of bag: from the bags whose half-sample does not contain it (or its
cluster). The average effects use the doubly robust scores Gamma_i = theta(X_i) + D~_i (Y~_i - theta(X_i) D~_i) /
sigma^2(X_i), with sigma^2 = m (1 - m) for a 0/1 treatment (Gamma is then exactly the AIPW score, with
mu_d = l + (d - m) theta) and a cross-fitted E[D~^2 | X, W] for a continuous one: the ATE (the average partial
effect) is their mean, with the score's standard error (clustered with ``cluster``); the ATT, for a 0/1 treatment,
solves the ATT score of double ML's interactive model with g0 = l - m theta. ``blp(covariates)`` is the best linear
projection of the effect on chosen covariates (the scores regressed on them, HC3 or cluster-robust errors), and
``calibration()`` the Chernozhukov et al. / GRF calibration test: Y~ regressed on mean(theta) D~ and (theta(X) -
mean(theta)) D~; a coefficient of 1 on the first says the average is right, one significantly above 0 on the second
(one-sided) that the forest finds real heterogeneity. Variable importance is GRF's: the share of splits on each
variable at depth k (up to 4), weighted by k^-2.

Written natively on scikit-learn's trees (the ``[ml]`` extra) rather than wrapping EconML: EconML's forests are
compiled against a capped range of scikit-learn versions and bring numba, shap and sparse with them, and pymetrix
keeps its estimators on its core stack; the nuisance learners, folds and scores are double ML's (``pymetrix.dml``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from pymetrix._lazy import stats as sps

from . import _micro
from ._api import api
from ._random import generator as make_rng
from .dml import _cross_fit, _folds, _solve, dml_learner
from .errors import SpecificationError
from .output import Table
from ._maturity import maturity

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["FittedCausalForest", "causal_forest"]


# -- the forest -------------------------------------------------------------------------------------------------------

@dataclass(eq=False)
class _Forest:
    """Fitted honest trees: each tree's leaf moments from its estimation half, and the bag it belongs to."""

    trees: list[Any]
    tables: list[np.ndarray]  # per tree: (leaves, 5) count, sum D~, sum Y~, sum D~Y~, sum D~^2 by leaf id
    bags: np.ndarray  # bag of each tree
    in_half: np.ndarray  # (bags, n) bool: observation in the bag's half-sample
    group_size: int

    def moments(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(m, valid): per tree and point the leaf means (T, n, 4) of D~, Y~, D~Y~, D~^2 and whether usable."""
        T, n = len(self.trees), len(X)
        mom = np.zeros((T, n, 4))
        valid = np.zeros((T, n), bool)
        for t, (tree, table) in enumerate(zip(self.trees, self.tables)):
            leaf = tree.apply(X)
            row = table[leaf]
            ok = row[:, 0] > 0
            mom[t, ok] = row[ok, 1:] / row[ok, :1]
            valid[t] = ok
        return mom, valid


def _grow(dt: np.ndarray, yt: np.ndarray, X: np.ndarray, groups: np.ndarray | None, trees: int, group_size: int, sample_fraction: float,
          min_leaf: int, max_features: int, rng: np.random.Generator) -> _Forest:
    from .adapters import require

    tree_mod = require("sklearn.tree")
    n = len(dt)
    units, inverse = (np.unique(groups, return_inverse=True) if groups is not None else (np.arange(n), np.arange(n)))
    G = len(units)
    bags = int(np.ceil(trees / group_size))
    size = max(int(sample_fraction * n), 4)
    out_trees, tables, bag_of, in_half = [], [], [], np.zeros((bags, n), bool)
    for b in range(bags):
        half_units = rng.permutation(G)[: G // 2]
        member = np.isin(inverse, half_units)
        in_half[b] = member
        pool = np.flatnonzero(member)
        for _ in range(group_size):
            sub = rng.permutation(pool)[: min(size, len(pool))]
            grow, est = sub[: len(sub) // 2], sub[len(sub) // 2:]
            d, y = dt[grow], yt[grow]
            dc, yc = d - d.mean(), y - y.mean()
            v = np.mean(dc**2)
            if v <= 1e-12:
                continue
            theta = np.mean(dc * yc) / v
            rho = dc * (yc - theta * dc) / v
            tree = tree_mod.DecisionTreeRegressor(min_samples_leaf=min_leaf, max_features=max_features,
                                                  random_state=int(rng.integers(0, 2**31 - 1)))
            tree.fit(X[grow], rho)
            leaf = tree.apply(X[est])
            de, ye = dt[est], yt[est]
            K = tree.tree_.node_count
            table = np.column_stack([np.bincount(leaf, minlength=K), np.bincount(leaf, de, K), np.bincount(leaf, ye, K),
                                     np.bincount(leaf, de * ye, K), np.bincount(leaf, de * de, K)]).astype(float)
            out_trees.append(tree)
            tables.append(table)
            bag_of.append(b)
    if not out_trees:
        raise SpecificationError("the treatment has no variation left in the subsamples: no tree could be grown")
    return _Forest(out_trees, tables, np.array(bag_of), in_half, group_size)


def _estimate(forest: _Forest, X: np.ndarray, oob: bool, chunk: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """theta(x) and its standard error (bootstrap of little bags) at each row of X."""
    thetas, ses = np.full(len(X), np.nan), np.full(len(X), np.nan)
    bag_ids = np.unique(forest.bags)
    which = np.searchsorted(bag_ids, forest.bags)
    for start in range(0, len(X), chunk):
        sl = slice(start, start + chunk)
        mom, valid = forest.moments(X[sl])
        if oob:  # only the trees of bags whose half-sample excludes the point
            valid = valid & ~forest.in_half[forest.bags][:, start:start + chunk]
        w = valid.astype(float)
        cnt = w.sum(0)
        avg = np.einsum("tn,tnk->nk", w, mom) / np.where(cnt > 0, cnt, 1)[:, None]
        Dbar, Ybar, DY, DD = avg.T
        J = DD - Dbar**2
        theta = np.where(J > 1e-12, (DY - Dbar * Ybar) / np.where(J > 1e-12, J, 1), np.nan)
        # each tree's average score at x: mean over its leaf of (D~ - Dbar)(Y~ - Ybar - theta (D~ - Dbar))
        d, y, dy, dd = (mom[..., k] for k in range(4))
        psi = dy - Dbar * y - Ybar * d + Dbar * Ybar - theta * (dd - 2 * Dbar * d + Dbar**2)
        nb = len(bag_ids)
        bag_w = np.zeros((nb, psi.shape[1]))
        bag_s = np.zeros_like(bag_w)
        bag_ss = np.zeros_like(bag_w)
        np.add.at(bag_w, which, w)
        np.add.at(bag_s, which, w * psi)
        np.add.at(bag_ss, which, w * psi**2)
        use = bag_w > 0
        bag_mean = np.where(use, bag_s / np.where(use, bag_w, 1), 0.0)
        nuse = use.sum(0)
        grand = np.where(nuse > 0, (bag_mean * use).sum(0) / np.maximum(nuse, 1), 0.0)
        between = ((bag_mean - grand) ** 2 * use).sum(0) / np.maximum(nuse - 1, 1)
        two = bag_w > 1
        within_b = np.where(two, (bag_ss - bag_w * bag_mean**2) / np.maximum(bag_w - 1, 1), 0.0)
        ntwo = two.sum(0)
        within = np.where(ntwo > 0, (within_b * two).sum(0) / np.maximum(ntwo, 1), 0.0)
        size = np.where(ntwo > 0, (bag_w * two).sum(0) / np.maximum(ntwo, 1), forest.group_size)
        var = between - within / size
        var = np.where(var > 0, var, between)
        se = np.sqrt(var) / np.where(J > 1e-12, J, np.nan)
        se = np.where(nuse > 1, se, np.nan)
        thetas[sl], ses[sl] = theta, se
    return thetas, ses


def _importance(forest: _Forest, names: Sequence[str], max_depth: int = 4) -> pd.Series:
    """GRF's variable importance: split frequencies by depth, weighted by depth^-2."""
    p = len(names)
    counts = np.zeros((max_depth, p))
    for tree in forest.trees:
        t = tree.tree_
        depth = np.zeros(t.node_count, int)
        for node in range(t.node_count):  # children always follow their parent in scikit-learn's node order
            for child in (t.children_left[node], t.children_right[node]):
                if child >= 0:
                    depth[child] = depth[node] + 1
        split = (t.children_left >= 0) & (depth < max_depth)
        np.add.at(counts, (depth[split], t.feature[split]), 1)
    totals = counts.sum(1, keepdims=True)
    share = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
    weights = np.arange(1, max_depth + 1, dtype=float) ** -2.0
    weights = weights * (totals[:, 0] > 0)
    imp = (share * weights[:, None]).sum(0) / max(weights.sum(), 1e-300)
    return pd.Series(imp, index=pd.Index(list(names), name="variable"), name="importance")


def _robust_ols(y: np.ndarray, Z: np.ndarray, groups: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Least squares with HC3 errors, or CR1 errors by ``groups``."""
    n, k = Z.shape
    ZtZi = np.linalg.pinv(Z.T @ Z)
    b = ZtZi @ Z.T @ y
    e = y - Z @ b
    if groups is None:
        h = np.einsum("ij,jk,ik->i", Z, ZtZi, Z)
        u = Z * (e / np.clip(1 - h, 1e-8, None))[:, None]
        meat = u.T @ u
    else:
        sums = pd.DataFrame(Z * e[:, None]).groupby(groups).sum().to_numpy()
        G = len(sums)
        meat = sums.T @ sums * G / (G - 1) * (n - 1) / (n - k)
    V = ZtZi @ meat @ ZtZi
    return b, np.sqrt(np.clip(np.diag(V), 0, None))


# -- the result -------------------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class FittedCausalForest:
    """A causal forest: each observation's effect with its interval, the average effects, variable importance, and
    the heterogeneity checks (best linear projection, calibration test)."""

    outcome: str
    treatment: str
    controls: tuple[str, ...]  # X: the effect modifiers (they confound, too)
    confounders: tuple[str, ...]  # W: confounders only
    binary: bool
    cate: pd.DataFrame = field(repr=False)  # per observation (out of bag): estimate, std err, lower, upper
    ate: float = np.nan
    ate_se: float = np.nan
    att: float | None = None
    att_se: float | None = None
    importance: pd.Series = field(default=None, repr=False)
    scores: pd.DataFrame = field(default=None, repr=False)  # residuals, propensities and the doubly robust scores
    learners: dict[str, str] = field(default_factory=dict, repr=False)
    nuisance_rmse: dict[str, float] = field(default_factory=dict, repr=False)
    trees: int = 0
    min_leaf: int = 5
    max_features: int = 0
    sample_fraction: float = 0.5
    group_size: int = 2
    folds: int = 5
    nobs: int = 0
    clusters: int | None = None
    cluster: str | None = None
    groups: np.ndarray | None = field(default=None, repr=False)
    alpha: float = 0.05
    forest: Any = field(default=None, repr=False)
    provenance: Any = field(default=None, repr=False)

    stage = "estimate"

    @property
    def effect(self) -> str:
        return "treatment effect" if self.binary else "partial effect"

    @property
    def params(self) -> Any:
        from .estimation.params import PointEstimate

        names, values, ses = ["ATE"], [self.ate], [self.ate_se]
        if self.att is not None:
            names.append("ATT")
            values.append(self.att)
            ses.append(float(self.att_se))
        return PointEstimate(tuple(names), np.array(values), np.diag(np.array(ses) ** 2))

    @property
    def stats(self) -> dict[str, float]:
        out = {"nobs": float(self.nobs), "trees": float(self.trees), "folds": float(self.folds)}
        if self.clusters:
            out["clusters"] = float(self.clusters)
        return out

    def average_effects(self) -> Table:
        """The ATE (average partial effect for a continuous treatment) and, for a 0/1 treatment, the ATT."""
        names = ["ATE" if self.binary else "average partial effect"] + (["ATT"] if self.att is not None else [])
        values = [self.ate] + ([self.att] if self.att is not None else [])
        ses = [self.ate_se] + ([self.att_se] if self.att is not None else [])
        return _micro.coefficient_table(names, values, ses, f"Causal forest: average effects of {self.treatment} on {self.outcome}",
                                        index_name="effect")

    def summary(self) -> Table:
        c = self.cate["estimate"]
        clusters = f" Standard errors clustered by {self.cluster} ({self.clusters} clusters)." if self.cluster else ""
        notes = [f"Effect of {self.treatment} ({'0/1' if self.binary else 'continuous'}) on {self.outcome}, heterogeneous in "
                 f"{len(self.controls)} modifier(s)" + (f", {len(self.confounders)} further confounder(s)" if self.confounders else "")
                 + f"; {self.nobs} observations.",
                 f"Honest forest: {self.trees} trees in bags of {self.group_size}, subsample {self.sample_fraction:g}, minimum leaf "
                 f"{self.min_leaf}, {self.max_features} variable(s) tried per split; nuisances by {self.folds}-fold cross-fitting.",
                 "Learners: " + "; ".join(f"{k}: {v}" for k, v in self.learners.items()) + ".",
                 f"Each observation's {self.effect} (out of bag): mean {c.mean():.4g}, sd {c.std():.4g}, quartiles "
                 f"{c.quantile(0.25):.4g} and {c.quantile(0.75):.4g}.",
                 "Average effects from the doubly robust scores." + clusters]
        rows = _micro.estimate_rows([self.ate] + ([self.att] if self.att is not None else []),
                                    [self.ate_se] + ([float(self.att_se)] if self.att is not None else []), self.alpha)
        names = ["ATE" if self.binary else "average partial effect"] + (["ATT"] if self.att is not None else [])
        return Table(_micro.interval_columns(self.alpha), rows, index=names, index_name="effect",
                     title=f"Causal forest: {self.treatment} on {self.outcome}", notes=tuple(notes))

    def cate_table(self) -> pd.DataFrame:
        """Each observation's effect with its standard error and interval (out of bag)."""
        return self.cate

    def importance_table(self) -> pd.DataFrame:
        return self.importance.sort_values(ascending=False).to_frame()

    def blp(self, covariates: str | Sequence[str] | None = None) -> Table:
        """The best linear projection of the effect on ``covariates`` (default: every modifier): the doubly robust
        scores regressed on a constant and them, with HC3 (or clustered) standard errors."""
        cov = _micro.names(covariates) if covariates is not None else list(self.controls)
        missing = [c for c in cov if c not in self.scores.columns]
        if missing:
            raise SpecificationError(f"the best linear projection takes the forest's modifiers and confounders, not {', '.join(missing)}")
        Z = np.column_stack([np.ones(len(self.scores)), *(self.scores[c].to_numpy(float) for c in cov)])
        b, se = _robust_ols(self.scores["score"].to_numpy(), Z, self.groups)
        notes = ["The doubly robust scores regressed on the covariates: the best linear approximation to the effect in them; "
                 "the constant is the effect where every covariate is 0.",
                 "Cluster-robust standard errors." if self.groups is not None else "HC3 standard errors."]
        return _micro.coefficient_table(["constant", *cov], b, se, f"Best linear projection of the {self.effect} of {self.treatment}", notes,
                                        index_name="covariate")

    def calibration(self) -> Table:
        """The calibration test: Y~ on mean(theta) D~ and (theta(X) - mean(theta)) D~. The second coefficient's
        p-value is one-sided (heterogeneity: greater than 0)."""
        s = self.scores
        tau = self.cate["estimate"].to_numpy()
        ok = np.isfinite(tau)
        tbar = tau[ok].mean()
        Z = np.column_stack([tbar * s["treatment residual"].to_numpy(), (tau - tbar) * s["treatment residual"].to_numpy()])[ok]
        b, se = _robust_ols(s["outcome residual"].to_numpy()[ok], Z, None if self.groups is None else self.groups[ok])
        rows = _micro.estimate_rows(b, se, self.alpha)
        z = (b - 1) / se
        rows[0][2], rows[0][3] = float(z[0]), float(2 * sps.norm.sf(abs(z[0])))  # H0: coefficient 1
        rows[1][3] = float(sps.norm.sf(b[1] / se[1]))  # one-sided H0: no heterogeneity
        notes = ["Mean forest prediction: z and p test a coefficient of 1 (the average effect is right).",
                 "Differential forest prediction: z and p (one-sided) test 0 against more than 0: a significant coefficient says the "
                 "forest finds real heterogeneity; near 1 says its spread is right."]
        return Table(_micro.COLUMNS, rows, index=["mean forest prediction", "differential forest prediction"], index_name="term",
                     title="Calibration test of the causal forest", notes=tuple(notes))

    def predict(self, data: Dataset | pd.DataFrame, alpha: float | None = None) -> pd.DataFrame:
        """The effect, its standard error and interval at the modifiers' values in ``data`` (every tree)."""
        frame = data.frame if hasattr(data, "frame") else data
        missing = [c for c in self.controls if c not in frame.columns]
        if missing:
            raise SpecificationError(f"predict needs the modifiers {', '.join(missing)}")
        X = frame[list(self.controls)].to_numpy(float)
        theta, se = _estimate(self.forest, X, oob=False)
        return _cate_frame(theta, se, frame.index, self.alpha if alpha is None else alpha)

    def plot(self) -> Any:
        from .figures import Bars, Figure, Histogram, Panel

        c = self.cate["estimate"].dropna()
        return Figure((Panel((Histogram(c, normal=False, label=self.effect),), title=f"Effects of {self.treatment} on {self.outcome} (out of bag)",
                             xlabel=self.effect, legend=False),
                       Panel((Bars(self.importance.sort_values(), "importance", horizontal=True),), title="Variable importance", legend=False)))

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.cate

    def __repr__(self) -> str:
        return f"<FittedCausalForest {self.treatment} on {self.outcome}: ATE {self.ate:.4g} (s.e. {self.ate_se:.3g}), {self.nobs} obs>"


def _cate_frame(theta: np.ndarray, se: np.ndarray, index: pd.Index, alpha: float) -> pd.DataFrame:
    q = sps.norm.ppf(1 - alpha / 2)
    return pd.DataFrame({"estimate": theta, "std err": se, "lower": theta - q * se, "upper": theta + q * se}, index=index)


@maturity("experimental")
@api("pymetrix:causal_forest")
def causal_forest(data: Dataset, outcome: str, treatment: str, controls: Sequence[str], confounders: Sequence[str] = (), trees: int = 2000,
                  min_leaf: int = 5, max_features: int | None = None, sample_fraction: float = 0.5, group_size: int = 2, learner: Any = "forest",
                  learner_treatment: Any = None, folds: int = 5, cluster: str | None = None, trim: float = 0.01, alpha: float = 0.05,
                  seed: int = 0) -> FittedCausalForest:
    """A causal forest of the effect of ``treatment`` on ``outcome``, heterogeneous in ``controls`` (X, the effect
    modifiers, which also confound), with ``confounders`` (W) that confound without modifying it. ``trees`` honest
    trees in bags of ``group_size`` (for the variance), each on a ``sample_fraction`` subsample split in halves to grow
    and to estimate, leaves of at least ``min_leaf``, ``max_features`` variables tried per split (default GRF's
    min(sqrt(p) + 20, p)); the outcome's and treatment's conditional means by ``learner`` (``learner_treatment``) with
    ``folds``-fold cross-fitting; ``cluster`` keeps clusters whole in folds and half-samples and clusters the errors."""
    controls, confounders = _micro.names(controls), _micro.names(confounders)
    if not controls:
        raise SpecificationError("a causal forest needs controls: the variables X the effect may vary with")
    both = set(controls) & set(confounders)
    if both:
        raise SpecificationError(f"{', '.join(sorted(both))} is among both the modifiers and the confounders")
    if trees < 2 or group_size < 2 or trees < group_size:
        raise SpecificationError("a causal forest needs at least 2 trees and bags of at least 2 trees (group_size) for its variance")
    if not 0 < sample_fraction <= 0.5:
        raise SpecificationError("sample_fraction is above 0 and at most 0.5 (each tree's subsample comes from a half-sample)")
    if min_leaf < 1 or folds < 2:
        raise SpecificationError("min_leaf must be at least 1 and folds at least 2")
    if not 0 <= trim < 0.5:
        raise SpecificationError("trim is between 0 and 0.5")
    if not 0 < alpha < 1:
        raise SpecificationError("alpha is between 0 and 1")
    from ._capture import capture

    wanted = [outcome, treatment, *controls, *confounders, *([cluster] if cluster else [])]
    frame = _micro.columns(data, wanted, "causal forest")
    numeric = [outcome, treatment, *controls, *confounders]
    y = _micro.numeric(frame, [outcome], "causal forest")[:, 0]
    d = _micro.numeric(frame, [treatment], "causal forest")[:, 0]
    X = _micro.numeric(frame, controls, "causal forest")
    XW = _micro.numeric(frame, [*controls, *confounders], "causal forest")
    n, p = X.shape
    if n < 4 * max(folds, 2 * min_leaf) + XW.shape[1]:
        raise SpecificationError(f"{n} observations: too few for a causal forest with {folds} folds and leaves of {min_leaf}")
    if d.min() == d.max():
        raise SpecificationError(f"{treatment} does not vary")
    binary = bool(np.isin(d, (0.0, 1.0)).all())
    mtry = int(max_features) if max_features else min(int(np.ceil(np.sqrt(p) + 20)), p)
    if not 1 <= mtry <= p:
        raise SpecificationError(f"max_features is between 1 and the number of modifiers ({p})")
    groups = frame[cluster].to_numpy() if cluster else None
    lt = learner if learner_treatment is None else learner_treatment
    rng = make_rng(seed)
    with capture() as caught:
        sub = int(rng.integers(0, 2**31 - 1))
        ly, lm = dml_learner(learner, False, sub), dml_learner(lt, binary, sub)
        f = _folds(n, folds, rng, groups)
        l_hat = _cross_fit(ly[1], XW, y, f)
        m_hat = _cross_fit(lm[1], XW, d, f)
        if binary:
            m_hat = np.clip(m_hat, trim, 1 - trim)
        yt, dt = y - l_hat, d - m_hat
        if binary:
            sigma2 = m_hat * (1 - m_hat)
        else:
            sigma2 = _cross_fit(dml_learner(lt, False, sub)[1], XW, dt**2, f)
            sigma2 = np.maximum(sigma2, 0.05 * np.mean(dt**2))
        forest = _grow(dt, yt, X, groups, trees, group_size, sample_fraction, min_leaf, mtry, rng)
        theta, se = _estimate(forest, X, oob=True)
        if np.isnan(theta).any():  # a point outside every usable out-of-bag tree: all trees
            gap = np.isnan(theta)
            theta[gap], se[gap] = _estimate(forest, X[gap], oob=False)
        gamma = theta + dt * (yt - theta * dt) / sigma2
        ate, ate_se = _solve(-np.ones(n), gamma, groups)
        att = att_se = None
        if binary:
            pt = d.mean()
            resid0 = yt + m_hat * theta  # Y - g0, g0 = l - m theta
            psi_b = d * resid0 / pt - m_hat * (1 - d) * resid0 / (pt * (1 - m_hat))
            att, att_se = _solve(-d / pt, psi_b, groups)
        importance = _importance(forest, controls)
    rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))  # noqa: E731
    m_name = "m(X,W) = P(D=1|X,W)" if binary else "m(X,W) = E[D|X,W]"
    learners = {"l(X,W) = E[Y|X,W]": ly[0], m_name: lm[0]}
    fits = {"l(X,W) = E[Y|X,W]": rmse(y, l_hat), m_name: rmse(d, m_hat)}
    scores = pd.DataFrame({"outcome residual": yt, "treatment residual": dt, "propensity" if binary else "treatment mean": m_hat,
                           "score": gamma}, index=frame.index)
    for c in (*controls, *confounders):
        scores[c] = frame[c].to_numpy(float)
    spec = {"outcome": outcome, "treatment": treatment, "controls": controls, "confounders": confounders, "trees": trees, "min_leaf": min_leaf,
            "max_features": max_features, "sample_fraction": sample_fraction, "group_size": group_size, "learner": str(learner),
            "learner_treatment": str(lt), "folds": folds, "cluster": cluster, "trim": trim, "alpha": alpha}
    prov = _micro.provenance(spec, data, frame, numeric, caught, {"type": "causal forest", "treatment": "binary" if binary else "continuous",
                                                                  "learners": dict(learners), "backend": "scikit-learn trees (native)"},
                             seed=seed, resolved={"max_features": mtry, "trees grown": len(forest.trees)})
    return FittedCausalForest(outcome, treatment, tuple(controls), tuple(confounders), binary, _cate_frame(theta, se, frame.index, alpha), float(ate),
                              float(ate_se), None if att is None else float(att), None if att_se is None else float(att_se), importance, scores,
                              learners, fits, len(forest.trees), min_leaf, mtry, sample_fraction, group_size, folds, n,
                              len(np.unique(groups)) if cluster else None, cluster, groups, alpha, forest, prov)
