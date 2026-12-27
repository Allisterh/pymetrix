"""A settings search for a machine-learning method: every combination of a grid of settings judged by the same
cross-validation (expanding windows, or a circular block bootstrap), the best one refitted on the whole sample.

    tuned = tune_learner("dlog(c) ~ dlog(y) + dlog(c)[-1]", data, RandomForest(seed=1), {"min_leaf": [2, 5, 10], "max_features": [0.3, 0.6]})
    tuned.summary()        # each combination's cross-validated error, best first
    tuned.fit              # the chosen settings, fitted on every period (a FittedLearner)
    tune_learner("recession ~ spread[-1] + pmi[-1]", data, GradientBoostingClassifier(), {"depth": [1, 2, 3]}, score="brier")

Every candidate is fitted exactly as ``Equation(formula).fit(data, method=candidate)`` would fit it: the same
``folds`` expanding windows (each trained on the periods before it and scored on its own later periods), the same
seed, so the cross-validated error in the table is the one that candidate's own summary gives. Regression learners
are ranked by the cross-validated RMSE; classifiers by the log loss (default), the Brier score or the ROC area.

With ``cv="block_bootstrap"`` every candidate is instead judged on the same ``draws`` bootstrap samples of the
periods (``block_bootstrap_splits``): each draws circular blocks of ``block`` consecutive periods with replacement
until it has as many periods as the sample, trains on them, and is scored on the periods it did not draw (out of
bag); the score is the mean over the draws, with its standard error. It uses every period for scoring and gives a
spread, but the out-of-bag periods sit between training blocks, so with persistent errors it scores interpolation
rather than forecasting and flatters flexible learners more than the expanding windows do.

With ``cv="block_holdout"`` each draw holds out the first min(``block``, ``held_out``) periods of one circular
block, removes every block that touches them, and trains on blocks drawn with replacement from the rest
(``block_holdout_splits``): no training block reaches into the scored periods, though some come after them. This is
the resampling of IMFNow, the IMF's nowcasting framework in R (Abdel-Latif, Centorrino and Dovi 2026, appendix A).

For both, ``block="auto"`` chooses the block length from the dependent variable by the rule of Politis and White
(2004), as corrected by Patton, Politis and White (2009), as IMFNow does, rounded and kept between 1 and the rule's
own cap; ``block="imfnow"`` then keeps it at least 4 and at most n/4 (rounded down), as IMFNow's ``cv_plan_custom``
does (the cap wins below 16 periods).

The chosen error is optimistic: it is the smallest of several noisy estimates, so it understates the error of the
chosen settings on new periods, the more so the larger the grid. Judge a tuned learner on periods the search did
not see (``backtest``, or a sample held back with ``span``).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from ._api import api
from .errors import SpecificationError
from .output import Table
from ._maturity import maturity
from ._positional import positional

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["LearnerTuning", "block_bootstrap_splits", "block_holdout_splits", "tune_learner"]

MAX_CANDIDATES = 500
_SCORES = {"rmse": ("cross-validated RMSE", "min"), "log_loss": ("cross-validated log loss", "min"),
           "brier": ("cross-validated Brier score", "min"), "auc": ("cross-validated ROC area", "max")}


@dataclass(frozen=True, eq=False)
class LearnerTuning:
    """A settings search: each combination's cross-validated scores, the one chosen, and its fit on the whole sample."""

    results: pd.DataFrame  # one row per combination: its settings, then its cross-validated scores, and its rank
    best: dict[str, Any]  # the chosen combination's settings
    method: Any  # the chosen settings, as the method
    fit: Any = field(repr=False)  # the chosen settings fitted on every period of the sample
    score: str = "rmse"
    grid: dict[str, list[Any]] = field(default_factory=dict)
    title: str = ""
    provenance: Any = field(default=None, repr=False)
    cv: str = "expanding"
    resampling: dict[str, Any] = field(default_factory=dict)  # block_bootstrap: draws, block, seed, the draws used

    stage = "estimate"

    @property
    def column(self) -> str:
        return _SCORES[self.score][0]

    def table(self) -> Table:
        """Every combination, best first."""
        frame = self.results.sort_values("rank", kind="stable").set_index("rank")
        return Table(list(frame.columns), [list(row) for row in frame.astype(object).itertuples(index=False, name=None)],
                     index=[str(i) for i in frame.index], index_name="rank", title=f"Settings search: {self.title}", notes=self._notes())

    def summary(self) -> Table:
        return self.table()

    def _notes(self) -> tuple[str, ...]:
        chosen = ", ".join(f"{k}={v!r}" for k, v in self.best.items())
        how = "smallest" if _SCORES[self.score][1] == "min" else "largest"
        folds = getattr(self.method, "folds", None)
        seed = getattr(self.method, "seed", None)
        if self.cv in ("block_bootstrap", "block_holdout"):
            r = self.resampling
            blocks = f"blocks of {r['block']} periods{', by the ' + r['rule'] + ' rule' if r.get('rule') else ''}, seed {r['seed']}"
            if self.cv == "block_holdout":
                judged = (f"{len(self.results)} combinations of {', '.join(self.grid)}, each judged on the same {r['used']} held-out "
                          f"windows of {r['held out']} periods ({blocks}), each trained on circular blocks drawn from those "
                          f"that do not touch it; ranked by the {how} mean {self.column} over the windows.")
                caveat = ("Training blocks can come after the held-out window: the score is not a forecast's, so check the "
                          "choice with a backtest.")
            else:
                judged = (f"{len(self.results)} combinations of {', '.join(self.grid)}, each judged on the same {r['used']} circular block "
                          f"bootstrap samples ({blocks}), scored on the periods each left out; "
                          f"ranked by the {how} mean {self.column} over the samples.")
                caveat = ("Out-of-bag periods sit between training blocks: with persistent errors the score flatters flexible "
                          "learners; check the choice with a backtest.")
            return (judged, f"Chosen: {chosen}, refitted on every period of the sample (the fit).", caveat)
        return (f"{len(self.results)} combinations of {', '.join(self.grid)}, each judged on the same {folds} expanding windows"
                + (f" with seed {seed}" if seed is not None else "") + f"; ranked by the {how} {self.column}.",
                f"Chosen: {chosen}, refitted on every period of the sample (the fit).",
                "The chosen error is the best of several noisy estimates, so it understates the error on new periods: "
                "judge the tuned learner on periods the search did not see.")

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.results

    def plot(self) -> Any:
        from .figures import Bars, Figure, Panel

        frame = self.results.sort_values("rank", kind="stable", ascending=False)
        labels = [", ".join(f"{k}={row[k]}" for k in self.grid) for _, row in frame.iterrows()]
        bars = pd.Series(frame[self.column].to_numpy(float), index=labels)
        return Figure((Panel((Bars(bars, self.column, horizontal=True),), title=f"{self.column} by settings", legend=False),),
                      title=f"Settings search: {self.title}")

    def __repr__(self) -> str:
        value = float(self.results.loc[self.results["rank"] == 1, self.column].iloc[0])
        return f"<LearnerTuning {type(self.method).__name__}: {len(self.results)} combinations, best {self.column} {value:.4g}>"


def _candidates(method: Any, grid: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(grid, dict) or not grid:
        raise SpecificationError("give the grid as settings and their values to try, e.g. {'min_leaf': [2, 5, 10]}")
    names = {f.name for f in fields(method) if f.init}
    unknown = [k for k in grid if k not in names]
    if unknown:
        raise SpecificationError(f"{type(method).__name__} has no setting {', '.join(map(repr, unknown))}; its settings: {', '.join(sorted(names))}")
    if "folds" in grid:
        raise SpecificationError("folds sets the windows every combination is judged on: set it on the method, not in the grid")
    values = {k: list(v) if isinstance(v, (list, tuple, range, np.ndarray)) else [v] for k, v in grid.items()}
    if any(not v for v in values.values()):
        raise SpecificationError("each setting in the grid needs at least one value")
    combos = [dict(zip(values, combo)) for combo in itertools.product(*values.values())]
    if len(combos) > MAX_CANDIDATES:
        raise SpecificationError(f"{len(combos)} combinations: at most {MAX_CANDIDATES}; search a smaller grid")
    return combos


def _circular_block_length(y: np.ndarray) -> float:
    """The automatic circular block length of Politis and White (2004), as corrected by Patton, Politis and White
    (2009), with the constants of the authors' ``b.star`` (R package np): autocorrelations up to ceil(sqrt(n)) + K,
    K = max(5, ceil(log10 n)); m the first lag from which K autocorrelations in a row are inside
    +-1.96 sqrt(log10(n) / n) (else the last outside, else 1); the flat-top kernel over M = min(2m, the largest lag);
    b = (2 G^2 / D)^(1/3) n^(1/3) with D = 4/3 (the long-run variance)^2, at most ceil(min(3 sqrt(n), n / 3)).
    Not rounded."""
    y = np.asarray(y, float)
    n = len(y)
    kn = max(5, int(np.ceil(np.log10(n))))
    mmax = min(int(np.ceil(np.sqrt(n))) + kn, n - 1)
    bmax = float(np.ceil(min(3 * np.sqrt(n), n / 3)))
    e = y - y.mean()
    acv = np.array([e[k:] @ e[: n - k] / n for k in range(mmax + 1)])
    if acv[0] <= 0:
        raise SpecificationError("the series is constant: it has no block length")
    rho = np.abs(acv[1:] / acv[0])
    crit = 1.959963984540054 * np.sqrt(np.log10(n) / n)
    inside = rho < crit
    starts = [j for j in range(len(rho) - kn + 1) if inside[j:j + kn].all()]
    if starts:
        m = starts[0] + 1
    elif (~inside).any():
        m = int(np.flatnonzero(~inside)[-1]) + 1
    else:
        m = 1
    big_m = min(2 * m, mmax)
    k = np.arange(1, big_m + 1)
    lam = np.where(k / big_m <= 0.5, 1.0, 2 * (1 - k / big_m))
    g = 2 * np.sum(lam * k * acv[1:big_m + 1])
    long_run = acv[0] + 2 * np.sum(lam * acv[1:big_m + 1])
    b = (2 * g**2 / (4 / 3 * long_run**2)) ** (1 / 3) * n ** (1 / 3)
    return float(min(b, bmax))


@maturity("beta")
@positional()
def block_bootstrap_splits(n: int, draws: int = 50, block: int | None = None, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Circular block bootstrap samples of ``n`` ordered periods, as (train, out-of-bag) index arrays: each draw picks
    ceil(n / block) starting periods uniformly (from the random generator of ``seed``, of the kind chosen by
    ``set_random_generator``: NumPy's PCG64 unless changed; one draw after another), takes the ``block`` periods from
    each start, wrapping past the last period to the first, and keeps the first ``n``; the
    out-of-bag periods are those never drawn, in order. ``block`` defaults to round(n^(1/3)), at least 1. A draw that
    leaves fewer than two periods out is skipped, so fewer than ``draws`` samples can come back."""
    n = int(n)
    if isinstance(draws, bool) or int(draws) != draws or int(draws) < 2:
        raise SpecificationError(f"draws is a whole number, at least 2; not {draws!r}")
    block = max(1, round(n ** (1 / 3))) if block is None else block
    if isinstance(block, bool) or int(block) != block or not 1 <= int(block) < n:
        raise SpecificationError(f"the block is a whole number of periods from 1 to {n - 1}; not {block!r}")
    block = int(block)
    from ._random import generator

    rng = generator(seed)
    k = -(-n // block)
    out = []
    for _ in range(int(draws)):
        starts = rng.integers(0, n, size=k)
        train = ((starts[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        oob = np.setdiff1d(np.arange(n), train)
        if len(oob) >= 2:
            out.append((train, oob))
    return out


@maturity("beta")
@positional()
def block_holdout_splits(n: int, draws: int = 50, block: int | None = None, held_out: int = 4,
                         seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Held-out block samples of ``n`` ordered periods, as (train, held-out) index arrays, the resampling of IMFNow
    (Abdel-Latif, Centorrino and Dovi 2026, appendix A): a circular block of ``block`` periods starts at every period;
    each draw picks one block uniformly and holds out its first a = min(``block``, ``held_out``) periods, removes every
    block that contains any of them, and trains on blocks drawn uniformly with replacement from the rest, ceil((n - a)
    / ``block``) of them, keeping the first n - a periods (from the random generator of ``seed``: the held-out block,
    then the training blocks, one draw after another). No training period is a held-out one, but training periods can
    come after the held-out ones. ``block`` defaults to round(n^(1/3)), at least 1."""
    n = int(n)
    if isinstance(draws, bool) or int(draws) != draws or int(draws) < 2:
        raise SpecificationError(f"draws is a whole number, at least 2; not {draws!r}")
    block = max(1, round(n ** (1 / 3))) if block is None else block
    if isinstance(block, bool) or int(block) != block or int(block) < 1:
        raise SpecificationError(f"the block is a whole number of periods, at least 1; not {block!r}")
    if isinstance(held_out, bool) or int(held_out) != held_out or int(held_out) < 1:
        raise SpecificationError(f"held_out is a whole number of periods, at least 1; not {held_out!r}")
    block, a = int(block), min(int(block), int(held_out))
    if n - (a + block - 1) < 1 or n - a < 2:
        raise SpecificationError(f"{n} periods are too few for blocks of {block} with {a} held out: no block is left to train on")
    from ._random import generator

    rng = generator(seed)
    k = -(-(n - a) // block)
    offsets = np.arange(block)
    out = []
    for _ in range(int(draws)):
        first = int(rng.integers(0, n))
        test = (first + np.arange(a)) % n
        # a block starting at s touches the held-out periods when s is within block - 1 periods before one of them
        touching = {(t - j) % n for t in test for j in range(block)}
        pool = np.array([s for s in range(n) if s not in touching])
        starts = pool[rng.integers(0, len(pool), size=k)]
        train = ((starts[:, None] + offsets[None, :]) % n).ravel()[: n - a]
        out.append((train, np.sort(test)))
    return out


def _bootstrap_scores(fit: Any, method: Any, splits: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    """A candidate's block bootstrap scores: the mean over the samples of each one's out-of-bag RMSE (and its standard
    error) and R-squared."""
    from .ext.sklearn import refit_errors

    X, y = fit.X.to_numpy(float), fit.y.to_numpy(float)
    errors = refit_errors(method, X, y, splits)
    rmse = np.array([np.sqrt(np.mean(e**2)) for e in errors])
    r2 = np.array([1 - e @ e / np.sum((y[test] - y[test].mean()) ** 2) for e, (_, test) in zip(errors, splits)])
    return {"cross-validated RMSE": float(rmse.mean()), "cross-validated RMSE se": float(rmse.std(ddof=1) / np.sqrt(len(rmse))),
            "cross-validated R-squared": float(np.mean(r2)), "in-sample RMSE": fit.stats["rmse"]}


def _refit_scores(eq: Any, data: Dataset, where: str | None, method: Any, fit: Any) -> dict[str, float]:
    """A penalised regression's expanding-window cross-validation, by refitting: the sample's periods split as the
    learners' are (``time_series_folds`` with the method's ``folds``), each window estimated on the periods before it
    (a penalty left to cross-validation chosen again there) and predicting its own periods from their regressors."""
    from .ext.sklearn import time_series_folds

    periods = fit.resid.index
    y = (fit.resid + fit.fitted).to_numpy(float)
    errors, outcomes = [], []
    for train, test in time_series_folds(len(periods), int(method.folds)):
        sub = eq.fit(data, span=(str(periods[train[0]]), str(periods[train[-1]])), where=where, method=method)
        p = sub.predict(data, span=(str(periods[test[0]]), str(periods[test[-1]]))).reindex(periods[test]).to_numpy(float)
        errors.append(y[test] - p)
        outcomes.append(y[test])
    e, o = np.concatenate(errors), np.concatenate(outcomes)
    ok = np.isfinite(e)
    rmse = float(np.sqrt(np.mean(e[ok] ** 2))) if ok.any() else float("nan")
    r2 = float(1 - e[ok] @ e[ok] / np.sum((o[ok] - o[ok].mean()) ** 2)) if ok.sum() > 1 else float("nan")
    u = fit.resid.to_numpy(float)
    return {"cross-validated RMSE": rmse, "cross-validated R-squared": r2, "in-sample RMSE": float(np.sqrt(np.mean(u**2)))}


def _best_settings(formula: Any, data: Dataset, method: Any, grid: dict[str, Any], span: tuple[Any, Any] | None, cv: str,
                   seed: int, **options: Any) -> dict[str, Any]:
    """The settings ``tune_learner`` would choose, for a regression learner on expanding windows found without fitting
    every combination on the whole sample (only the cross-validation's fits, the same ones, in the same order): what
    the learner race needs at each origin. Anything else is ``tune_learner``'s own search (with ``options``: draws,
    block, held_out)."""
    from .estimation import Equation
    from .ext.sklearn import _design, refit_errors, time_series_folds

    if getattr(method, "kind", "") != "learner" or not hasattr(method, "_model") or cv != "expanding":
        return dict(tune_learner(formula, data, method, grid, span=span, cv=cv, seed=seed, **options).best)
    eq = formula if isinstance(formula, Equation) else Equation(formula)
    combos = _candidates(method, grid)
    d, regressors = _design(eq, data, span, None, None, "drop", method.label)
    X, y = d.X[:, regressors], d.y
    splits = time_series_folds(len(y), method.folds)
    keys = []
    for combo in combos:
        errors = refit_errors(replace(method, **combo), X, y, splits)
        e = np.concatenate(errors)
        keys.append(float(np.sqrt(np.mean(e**2))))
    key = np.where(np.isnan(keys), np.inf, keys)
    best = int(np.argsort(key, kind="stable")[0])
    if not np.isfinite(key[best]):
        raise SpecificationError("no combination has a cross-validated RMSE")
    return dict(combos[best])


@maturity("beta")
@api("pymetrix:tune_learner")
def tune_learner(formula: Any, data: Dataset, method: Any, grid: dict[str, Any], span: tuple[Any, Any] | None = None,
                 where: str | None = None, score: Literal["auto", "rmse", "log_loss", "brier", "auc"] = "auto",
                 cv: Literal["expanding", "block_bootstrap", "block_holdout"] = "expanding", draws: int = 50,
                 block: int | str | None = None, seed: int = 0, held_out: int = 4) -> LearnerTuning:
    """Fit ``method`` with every combination of the settings in ``grid`` (each setting's values to try), judge each by
    its expanding-window cross-validation (the method's ``folds`` and ``seed``, the same for every combination), and
    refit the best on the whole sample. ``formula`` is the equation (text or an ``Equation``); ``span`` and ``where``
    choose the sample as for ``Equation.fit``. ``score``: ``"rmse"`` for a regression learner (``"auto"``), and for a
    classifier ``"log_loss"`` (``"auto"``), ``"brier"`` or ``"auc"`` (largest best). ``cv="block_bootstrap"`` judges a
    regression learner instead on ``draws`` circular block bootstrap samples (blocks of ``block`` periods, by default
    round(n^(1/3)); ``"auto"``: the Politis-White length of the dependent variable, rounded; ``"imfnow"``: that, at
    least 4 and at most n/4, as IMFNow; ``seed``), each scored on the periods it left out (``block_bootstrap_splits``). ``cv="block_holdout"`` is IMFNow's
    resampling instead: each draw holds out the first min(``block``, ``held_out``) periods of one block, removes every
    block that touches them and trains on blocks drawn from the rest (``block_holdout_splits``). A penalised
    regression (``Ridge``, ``Lasso``, ``ElasticNet``) is judged by refitting on the same expanding windows, each window
    estimated on the periods before it and predicting its own (expanding windows only). Returns a ``LearnerTuning``."""
    from .estimation.equation import Equation
    from .ext.classifiers import FittedClassifier

    eq = Equation(formula) if isinstance(formula, str) else formula
    kind = getattr(method, "kind", "")
    shrinkage = kind == "shrinkage" and hasattr(method, "folds")
    if not shrinkage and (kind not in ("learner", "classifier") or not hasattr(method, "_model")):
        raise SpecificationError(f"the settings search is for machine-learning methods (random forests, boosted trees, classifiers, ...) "
                                 f"and penalised regressions (Ridge, Lasso, ElasticNet), not {type(method).__name__}")
    if shrinkage and cv != "expanding":
        raise SpecificationError("a penalised regression is judged on expanding windows: the block bootstrap and held-out blocks are for learners")
    classify = kind == "classifier"
    score = ("log_loss" if classify else "rmse") if score == "auto" else score
    if score not in _SCORES or (score == "rmse") == classify:
        allowed = "'log_loss', 'brier' or 'auc'" if classify else "'rmse'"
        raise SpecificationError(f"a {'classifier' if classify else 'regression learner'} is ranked by {allowed}, not {score!r}")
    if cv not in ("expanding", "block_bootstrap", "block_holdout"):
        raise SpecificationError(f"cv is 'expanding' or 'block_bootstrap', not {cv!r}")
    if cv != "expanding" and classify:
        raise SpecificationError("the block bootstrap and held-out blocks are for regression learners: a classifier is judged on expanding windows")
    combos = _candidates(method, grid)
    rows, fits = [], []
    splits: list[tuple[np.ndarray, np.ndarray]] | None = None
    resampling: dict[str, Any] = {}
    for combo in combos:
        candidate = replace(method, **combo)
        fit = eq.fit(data, span=span, where=where, method=candidate)
        if classify:
            assert isinstance(fit, FittedClassifier)
            s = fit.scores_of("cv")
            values = {"cross-validated log loss": s["log_loss"], "cross-validated Brier score": s["brier"],
                      "cross-validated ROC area": s["auc"], "cross-validated accuracy": s["accuracy"], "in-sample log loss": fit.scores_of("in-sample")["log_loss"]}
        elif cv in ("block_bootstrap", "block_holdout"):
            if splits is None:  # the same samples for every candidate: the sample's periods do not depend on the settings
                n = len(fit.y)
                rule = ""
                if block in ("auto", "imfnow"):
                    if n < 8:
                        raise SpecificationError(f"{n} periods are too few to choose the block length (at least 8)")
                    b = max(1, min(n - 1, round(_circular_block_length(fit.y.to_numpy(float)))))
                    rule = "Politis-White"
                    if block == "imfnow":  # IMFNow's: at least 4, then at most a quarter of the periods
                        b = min(max(b, 4), n // 4)
                        rule = "Politis-White, as IMFNow (at least 4, at most n/4)"
                elif isinstance(block, str):
                    raise SpecificationError(f"block is a whole number of periods, 'auto' or 'imfnow'; not {block!r}")
                else:
                    b = max(1, round(n ** (1 / 3))) if block is None else block
                if cv == "block_holdout":
                    splits = block_holdout_splits(n, draws=draws, block=b, held_out=held_out, seed=seed)
                else:
                    splits = block_bootstrap_splits(n, draws=draws, block=b, seed=seed)
                if len(splits) < 2:
                    raise SpecificationError(f"{n} periods in blocks of {b}: the bootstrap samples leave too few periods out to score")
                resampling = {"draws": int(draws), "block": int(b), "seed": seed, "used": len(splits), **({"rule": rule} if rule else {}),
                              **({"held out": min(int(b), int(held_out))} if cv == "block_holdout" else {})}
            values = _bootstrap_scores(fit, candidate, splits)
        elif shrinkage:
            values = _refit_scores(eq, data, where, candidate, fit)
        else:
            st = fit.stats
            values = {"cross-validated RMSE": st["cv_rmse"], "cross-validated R-squared": st["cv_r2"], "in-sample RMSE": st["rmse"]}
        rows.append({**combo, **values})
        fits.append(fit)
    results = pd.DataFrame(rows)
    results.index.name = "combination"  # one row per combination, in the grid's order
    column, way = _SCORES[score]
    key = results[column].to_numpy(float)
    key = np.where(np.isnan(key), np.inf, key if way == "min" else -key)
    order = np.argsort(key, kind="stable")
    rank = np.empty(len(order), int)
    rank[order] = np.arange(1, len(order) + 1)
    results.insert(0, "rank", rank)
    best_at = int(order[0])
    if not np.isfinite(key[best_at]):
        raise SpecificationError(f"no combination has a {column}")
    best = combos[best_at]
    chosen = fits[best_at]
    title = f"{eq.text}, {getattr(method, 'label', type(method).__name__)}"
    return LearnerTuning(results, best, chosen.method, chosen, score, {k: list(v) if isinstance(v, (list, tuple, range, np.ndarray)) else [v]
                                                                       for k, v in grid.items()}, title,
                        _provenance(chosen, grid, score, len(combos), best, cv, resampling), cv, resampling)


def _provenance(fit: Any, grid: dict[str, Any], score: str, n: int, best: dict[str, Any], cv: str = "expanding",
                resampling: dict[str, Any] | None = None) -> Any:
    """The chosen fit's provenance, with the search (grid, score, combinations, the choice) under its method."""
    from ._capture import derived_provenance

    def plain(v: Any) -> Any:
        return v.item() if isinstance(v, np.generic) else v

    return derived_provenance(getattr(fit, "provenance", None), tuning={
        "grid": {k: [plain(x) for x in (v if isinstance(v, (list, tuple, range, np.ndarray)) else [v])] for k, v in grid.items()},
        "score": score, "combinations": n, "chosen": {k: plain(v) for k, v in best.items()},
        **({"cv": cv, "resampling": dict(resampling or {})} if cv != "expanding" else {})})
