"""A horse race of learners on one equation: each fitted, backtested in real time, ranked on the same targets, tested
for equal accuracy, and pooled.

    race = learner_race("gc ~ gc[-1] + gy[-1] + gi[-1]", data, origins=("2014Q1", "2024Q3"))
    race.summary()                  # each learner's RMSE, MAE, ratio to the benchmark, rank, near ties, the confidence set
    race.best; race.fits["random forest"]; race.backtests["ols"]
    race.combination                # the pooled backtest (combine_forecasts), a backtest like the others
    race.predict(data, ("2025Q1", "2025Q2"))   # each learner's prediction and the pooled one, with the latest weights
    race.shap()                     # SHAP values of the leading learners (the shap package)
    learner_race(formula, data, origins, learners={"ols": None, "lasso": Lasso(), "forest": RandomForest(seed=1)},
                 combine="inverse_mse", anchor="ols", guard_loss=3)
    learner_race(formula, data, origins, tune={"elastic net": {"alpha": [0.01, 0.1, 1], "l1_ratio": [0.2, 0.8]}})
    race.settings["elastic net"]    # the settings chosen at each origin, on the data up to it only
    learner_race("gdp ~ ...", data, origins, learners={**default_learners(), "AR(1)": SARIMA(series="gdp")},
                 benchmark="AR(1)", anchor="AR(1)")   # an AR(1) by maximum likelihood as benchmark and anchor

**The race.** Each learner (a name and an estimation method; None is least squares) is fitted on ``data`` with the
same equation, then backtested over ``origins`` (``backtest``: re-estimated at each origin on the periods up to it,
then forecasting ``horizon`` periods ahead; with ``window``, on the last ``window`` periods). Each origin's
re-estimation runs the learner afresh, so settings the method chooses for itself (a penalty left to cross-validation)
are chosen again on that origin's periods: the record is what the learner would have forecast at the time, given the
data as they are now (pseudo-real time; ``backtest`` with ``vintages`` is the real-time form, one learner at a time).

**Forecasting models** join the race beside the learners: an entry with its own ``fit(data, span)`` (``SARIMA``,
exponential smoothing, the theta method) is fitted to the series the equation explains, which must then be the
equation's left-hand side as written, and backtested on the same origins. ``SARIMA(series=...)`` with its default
order (1, 0, 0) is the AR(1) with a constant by exact maximum likelihood, the usual benchmark and anchor (IMFNow's is
R's ``arima`` of the same model). A model's settings are not searched, and ``predict`` gives its one-step
predictions within its sample.

**The ranking** is by RMSE at ``horizon`` over the targets every learner forecast, so all are judged on the same
outcomes; with ``score="crps"`` or ``"log_score"`` it is by the mean CRPS (lower better) or log score (higher better)
of the forecast densities instead, which judges the spread as well as the centre (each learner's normal density,
BART's posterior predictive draws, the combination's pool; both means are in the table whenever every entry has a
density), and the near ties and the model confidence set follow the same score. A learner is a **near tie** with the best when its RMSE is within one standard error of the best one's (the
one-standard-error rule of Hastie, Tibshirani and Friedman; the standard error by the delta method, sd(e^2) /
(2 RMSE sqrt(n)), treating the squared errors as independent, which overlapping multi-step errors are not). With the
arch package, the **model confidence set** (Hansen, Lunde and Nason 2011, ``forecast_confidence_set``) at level
``alpha`` is run on the squared errors of every learner and the combination: the learners it keeps cannot be told
from the best. The benchmark (``benchmark``, default least squares when it runs, else the first learner) is the
denominator of the relative RMSE.

**The combination** is ``combine_forecasts`` of every learner's backtest: ``combine`` weights estimated in real time,
with ``anchor`` (shrinkage towards one learner, typically the benchmark) and the guards ``guard_loss`` and
``guard_spread`` as there. It is ranked beside the learners. ``predict`` pools the learners' predictions with the
weights of the latest origin.

**Tuning** (``tune``): a learner's settings searched by ``tune_learner`` again at every origin, on the periods up to
it only, so its record is what it would have forecast with settings chosen at the time. IMFNow instead chooses each
model's settings once on the whole sample and uses them in its out-of-sample refits, which lets later data into its
record. The cost is the grid's size times the origins.

A learner that fails to fit or to backtest is reported (``failed``) and left out, rather than stopping the race. This
is IMFNow's design (the IMF's nowcasting framework in R; Abdel-Latif, Centorrino and Dovi 2026) on pymetrix's
backtests: IMFNow ranks by block-bootstrap cross-validation and selects one model; here every score is a real-time
forecast error, and the race reports a ranking and a pool rather than a single winner.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._api import api
from .errors import NotSupportedError, SpecificationError
from .output import Table
from ._maturity import maturity
from ._positional import positional

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["LearnerRace", "default_learners", "learner_race"]


@maturity("beta")
@positional()
def default_learners(seed: int = 0) -> dict[str, Any]:
    """The default field: least squares, the elastic net (penalty by cross-validation), a random forest, boosted trees
    and nearest neighbours, with their own defaults and ``seed``. Needs scikit-learn (the ``[ml]`` extra)."""
    from .ext.sklearn import ElasticNet, GradientBoosting, NearestNeighbours, RandomForest

    return {"ols": None, "elastic net": ElasticNet(), "random forest": RandomForest(seed=seed), "boosted trees": GradientBoosting(seed=seed),
            "nearest neighbours": NearestNeighbours()}


def _prediction(fit: Any, data: Dataset, span: tuple[Any, Any]) -> pd.Series:
    """A race entry's predictions over ``span``: an equation's with the regressors as observed; a forecasting model's
    one-step-ahead predictions within its sample (``fitted``), missing beyond it and for a model without them."""
    if hasattr(fit, "spec") and not hasattr(fit, "equation"):
        freq = data.frame.index.freq
        periods = pd.period_range(pd.Period(str(span[0]), freq=freq), pd.Period(str(span[1]), freq=freq), freq=freq)
        try:
            fitted = pd.Series(fit.fitted)
        except NotSupportedError:
            return pd.Series(np.nan, index=periods)
        return fitted.reindex(periods)
    return fit.predict(data, span)


_SCORE_COLUMNS = {"rmse": ("RMSE", True), "crps": ("CRPS", True), "log_score": ("log score", False)}
_MCS_LOSS = {"rmse": "squared", "crps": "crps", "log_score": "log score"}


def _rmse_se(errors: np.ndarray) -> tuple[float, float]:
    """RMSE and its delta-method standard error, sd(e^2) / (2 RMSE sqrt(n))."""
    sq = errors**2
    n = len(sq)
    rmse = float(np.sqrt(sq.mean()))
    se = float(sq.std(ddof=1) / (2 * rmse * math.sqrt(n))) if n > 1 and rmse > 0 else float("nan")
    return rmse, se


@dataclass(frozen=True, eq=False)
class LearnerRace:
    """Learners fitted to one equation, backtested on the same origins, ranked and pooled (``learner_race``)."""

    formula: str
    variable: str
    horizon: int
    table: pd.DataFrame  # by learner and "combination": n, RMSE, MAE, mean error, relative RMSE, rank, near tie, MCS p-value, in set
    fits: dict[str, Any] = field(repr=False)
    backtests: dict[str, Any] = field(repr=False)
    combination: Any = field(repr=False)  # the pooled Backtest (None with fewer than two learners)
    failed: dict[str, str] = field(default_factory=dict)  # learner: why it was left out
    benchmark: str = ""
    targets: tuple[str, str] = ("", "")  # the first and last common target
    provenance: Any = field(default=None, repr=False)
    settings: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)  # tuned learners: the settings chosen at each origin
    tuning: dict[str, Any] = field(default_factory=dict, repr=False)  # tuned learners: the search on the whole sample (LearnerTuning)
    score: str = "rmse"  # what ranks them: "rmse", "crps" or "log_score"

    stage = "forecast"

    @property
    def best(self) -> str:
        """The best learner on the common targets by the race's ``score`` (the combination aside)."""
        learners = self.table.drop(index="combination", errors="ignore")
        column, lower = _SCORE_COLUMNS[self.score]
        return str(learners[column].idxmin() if lower else learners[column].idxmax())

    @property
    def ranking(self) -> list[str]:
        """The learners and the combination, best first by the race's ``score``."""
        return [str(n) for n in self.table.sort_values("rank", kind="stable").index]

    def predict(self, data: Dataset, span: tuple[Any, Any]) -> pd.DataFrame:
        """Each learner's prediction over ``span`` (its fit on the whole sample, the regressors as observed) and the
        combination's: the learners' predictions with the weights of the latest origin at ``horizon``."""
        frame = pd.DataFrame({name: _prediction(fit, data, span) for name, fit in self.fits.items()})
        if self.combination is not None and self.combination.weights is not None and len(self.combination.weights):
            w = self.combination.weights
            w = w[(w["variable"] == self.variable) & (w["horizon"] == self.horizon)]
            last = w[w["origin"] == w["origin"].iloc[-1]].set_index("member")["weight"]
            frame["combination"] = frame[list(last.index)].to_numpy(float) @ last.to_numpy(float)
        return frame

    def shap(self, learners: Any = None, top: int = 3, data: Any = None, span: Any = None) -> dict[str, Any]:
        """SHAP values (``shap_values``) of the ``top`` best-ranked learners that are machine-learning fits, or of the
        ``learners`` named; least squares and shrinkage have none (their contribution is b (x - mean x))."""
        from .ext.sklearn import FittedLearner
        from .ml_explain import shap_values

        names = [learners] if isinstance(learners, str) else list(learners) if learners is not None else \
            [n for n in self.ranking if n in self.fits and isinstance(self.fits[n], FittedLearner)][:top]
        out = {}
        for name in names:
            if not isinstance(self.fits.get(name), FittedLearner):
                raise SpecificationError(f"{name!r} is not a machine-learning fit: SHAP values are for learners such as forests and boosted trees")
            out[name] = shap_values(self.fits[name], data, span=span) if data is not None else shap_values(self.fits[name])
        return out

    def summary(self) -> Table:
        t = self.table.copy()
        t["near tie"] = t["near tie"].map({True: "yes", False: ""})
        if "in set" in t.columns:
            t["in set"] = t["in set"].map({True: "yes", False: "", None: ""}).fillna("")
        notes = [f"{self.variable} at horizon {self.horizon}: {int(t['n'].iloc[0])} common targets, {self.targets[0]} to {self.targets[1]}; "
                 f"each learner re-estimated at every origin. Best: {self.best}.",
                 f"relative RMSE: to {self.benchmark}. " + (
                     "Near tie: RMSE within one standard error of the best learner's (delta method, errors taken as independent)."
                     if self.score == "rmse" else
                     f"Ranked by the mean {_SCORE_COLUMNS[self.score][0]} of the forecast densities "
                     f"({'lower' if self.score == 'crps' else 'higher'} is better). Near tie: within one standard error of the "
                     "best learner's (scores taken as independent).")]
        if "CRPS" in t.columns and self.score == "rmse":
            notes.append("CRPS and log score: the mean scores of the forecast densities (normal, from draws, or the pool's).")
        if "n (densities)" in t.columns:
            notes.append(f"CRPS and log score on the {int(t['n (densities)'].iloc[0])} targets where every entry has a forecast "
                         "density (some have none at this horizon).")
        if "MCS p-value" in t.columns:
            lost = {"rmse": "squared errors", "crps": "CRPS", "log_score": "negative log scores"}[self.score]
            notes.append(f"MCS: the model confidence set of the {lost} (Hansen, Lunde and Nason 2011); 'in set' cannot be told from the best.")
        else:
            why = (self.provenance.method.get("race", {}).get("model confidence set") or "") if self.provenance is not None else ""
            notes.append("No model confidence set: not requested (mcs=False)." if "not requested" in why
                         else "No model confidence set: it needs the arch package, and at least two entries.")
        for name, chosen in self.settings.items():
            grid = self.tuning[name].grid if name in self.tuning else {}
            counts = "; ".join(f"{k}: " + ", ".join(f"{v} ({n})" for v, n in chosen[k].astype(str).value_counts().items())
                               for k in chosen.columns)
            by = (self.provenance.method.get("race", {}).get("tuned by") or {}).get(name, "expanding") if self.provenance is not None else "expanding"
            how = {"expanding": "expanding-window cross-validation", "block_bootstrap": "the circular block bootstrap",
                   "block_holdout": "held-out blocks"}.get(by, by)
            notes.append(f"Tuned: {name}, its settings ({', '.join(grid) or ', '.join(chosen.columns)}) chosen again at every origin "
                         f"by {how} on the periods up to it; chosen (origins): {counts}.")
        if self.combination is not None:
            notes.append(f"combination: {self.combination.label}, weights estimated in real time (combine_forecasts).")
        for name, why in self.failed.items():
            notes.append(f"Left out: {name} ({why}).")
        from ._capture import with_status

        return Table.from_frame(t, title=f"Learner race: {self.formula}", notes=tuple(with_status(notes, self.provenance)))

    def plot(self) -> Any:
        """The best learner's, the benchmark's and the combination's forecasts against the outturns."""
        from .forecasting import backtest_figure

        shown = {n: self.backtests[n] for n in dict.fromkeys([self.best, self.benchmark]) if n in self.backtests}
        if self.combination is not None:
            shown["combination"] = self.combination
        return backtest_figure(shown, self.variable, horizon=self.horizon, title=f"Learner race: {self.variable}")

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.table

    def __repr__(self) -> str:
        return f"<LearnerRace {self.variable} h={self.horizon}: {len(self.fits)} learners, best {self.best}>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


@maturity("beta")
@api("pymetrix:learner_race")
def learner_race(formula: str, data: Dataset, origins: tuple[Any, Any], learners: Mapping[str, Any] | None = None, horizon: int = 1,
                 window: int | None = None, benchmark: str | None = None, combine: str = "inverse_mse", min_history: int = 4,
                 anchor: str | None = None, guard_loss: float | None = None, guard_spread: float | None = None, alpha: float = 0.1,
                 mcs: bool = True, span: tuple[Any, Any] | None = None, seed: int = 0,
                 tune: Mapping[str, Mapping[str, Any]] | None = None, tune_cv: str = "expanding", retune_every: int = 1,
                 workers: int = 1, score: str = "rmse", tune_block: int | str | None = None, tune_held_out: int = 4,
                 tune_draws: int = 50) -> LearnerRace:
    """Fit each of ``learners`` (name: method; None is least squares; or a forecasting model such as ``SARIMA`` of the
    equation's outcome; default ``default_learners(seed)``) to ``formula`` on ``data`` (over ``span``), backtest each over ``origins`` at up to ``horizon`` periods ahead
    (``window``: a rolling estimation window), rank them by RMSE at ``horizon`` on the targets all forecast, flag near
    ties (within one standard error of the best), run the model confidence set at ``alpha`` (``mcs``, needs arch), and
    pool them with ``combine_forecasts`` (``combine``, ``min_history``, ``anchor``, ``guard_loss``, ``guard_spread``).
    ``benchmark`` names the learner whose RMSE the others are compared to. ``score``: what ranks them, ``"rmse"``,
    or the mean ``"crps"`` or ``"log_score"`` of the forecast densities (every learner must have them). A learner that fails is reported and left
    out; one whose library is not installed raises the ``ImportError`` that says which extra to install.

    ``tune`` (learner name: grid, as for ``tune_learner``, e.g. ``{"elastic net": {"alpha": [0.01, 0.1, 1]}}``):
    those learners' settings are searched again at every origin, by ``tune_learner`` (``cv=tune_cv``, ``seed``) on the
    periods up to it only (the last ``window`` with a rolling window), so the record never uses settings chosen with
    later data; the settings in the method are the rest. Their fits on the whole sample are tuned the same way. With
    ``tune_cv="block_bootstrap"`` or ``"block_holdout"`` the learners' searches use ``tune_draws`` samples of blocks of
    ``tune_block`` periods (a number; ``"auto"``, the Politis-White length of the outcome over each search's periods;
    ``"imfnow"``, that kept at least 4 and at most a quarter of the periods, as IMFNow;
    None, about the cube root of their number), ``tune_held_out`` periods held out with ``"block_holdout"``; a
    penalised regression (Ridge, Lasso, ElasticNet) is still searched on expanding windows, as ``tune_learner``
    requires, and ``provenance`` records each learner's.
    ``settings`` gives the choice at each origin, ``tuning`` the whole-sample searches. ``retune_every=k`` searches at
    every k-th origin only (the first, the (k + 1)-th, ...) and refits with the latest choice in between: still from
    past data only, about k times less searching. ``workers``: run the searches in that many processes (the results are
    the same as with one)."""
    from .estimation import Equation
    from .forecasting import backtest, combine_forecasts, forecast_confidence_set
    if learners is None:
        learners = default_learners(seed=seed)
    learners = dict(learners)
    if len(learners) < 2:
        raise SpecificationError("a race needs at least two learners")
    if isinstance(horizon, bool) or int(horizon) != horizon or int(horizon) < 1:
        raise SpecificationError(f"horizon is a whole number of periods, at least 1; not {horizon!r}")
    horizon = int(horizon)
    if not 0 < float(alpha) < 1:
        raise SpecificationError("alpha is between 0 and 1")
    if score not in _SCORE_COLUMNS:
        raise SpecificationError(f"score is 'rmse', 'crps' or 'log_score'; not {score!r}")
    if benchmark is not None and benchmark not in learners:
        raise SpecificationError(f"the benchmark must be one of the learners ({', '.join(learners)}); not {benchmark!r}")
    if anchor is not None and anchor not in learners:
        raise SpecificationError(f"the anchor must be one of the learners ({', '.join(learners)}); not {anchor!r}")
    grids = _tune_grids(tune, learners)
    if tune_cv not in ("expanding", "block_bootstrap", "block_holdout"):
        raise SpecificationError(f"tune_cv is 'expanding', 'block_bootstrap' or 'block_holdout'; not {tune_cv!r}")
    for value, what in ((retune_every, "retune_every"), (workers, "workers"), (tune_held_out, "tune_held_out"), (tune_draws, "tune_draws")):
        if isinstance(value, bool) or int(value) != value or int(value) < 1:
            raise SpecificationError(f"{what} is a whole number, at least 1; not {value!r}")
    if tune_block is not None and tune_block not in ("auto", "imfnow") and (isinstance(tune_block, bool) or not isinstance(tune_block, (int, np.integer))
                                                            or int(tune_block) < 1):
        raise SpecificationError(f"tune_block is a whole number of periods, at least 1, 'auto' (Politis-White) or 'imfnow' "
                                 f"(Politis-White, at least 4, at most n/4); not {tune_block!r}")
    if tune_cv == "expanding" and (tune_block is not None or int(tune_held_out) != 4 or int(tune_draws) != 50):
        raise SpecificationError("tune_block, tune_held_out and tune_draws are for tune_cv='block_bootstrap' or 'block_holdout'")
    if tune_cv == "block_bootstrap" and int(tune_held_out) != 4:
        raise SpecificationError("tune_held_out is for tune_cv='block_holdout'")
    options: dict[str, Any] = {}
    if tune_cv != "expanding":
        options = {"draws": int(tune_draws), "block": tune_block if tune_block in (None, "auto", "imfnow") else int(tune_block),
                   **({"held_out": int(tune_held_out)} if tune_cv == "block_holdout" else {})}
    cv_of = {name: _learner_cv(learners[name], tune_cv) for name in grids}
    found = _run_searches(formula, data, learners, grids, origins, span, window, cv_of, seed, int(retune_every), int(workers), options)
    fits, tests, failed, chosen, searches = {}, {}, {}, {}, {}
    for name, method in learners.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # each learner's warnings are in its fit's provenance
                kw = {"span": span} if span is not None else {}
                if name in grids:
                    if isinstance(found[name], Exception):
                        raise found[name]
                    search, by_origin = found[name]
                    fit, searches[name] = search.fit, search
                    picks: dict[str, dict[str, Any]] = {}
                    refit = _tuned_refit(formula, method, by_origin, span, window, data, picks)
                    tests[name] = backtest(refit, data, origins, horizon=horizon, label=name)
                    chosen[name] = pd.DataFrame.from_dict(picks, orient="index").rename_axis("origin")
                elif _is_model(method):
                    fit = method.fit(data, **kw)
                    _check_model_target(formula, name, fit)
                    tests[name] = backtest(fit, data, origins, horizon=horizon, window=window, label=name)
                else:
                    fit = Equation(formula).fit(data, **kw) if method is None else Equation(formula).fit(data, method=method, **kw)
                    tests[name] = backtest(fit, data, origins, horizon=horizon, window=window, label=name)
            fits[name] = fit
        except Exception as exc:  # noqa: BLE001 - one learner's failure is reported, the race goes on
            if isinstance(exc, ImportError) and 'pip install "pymetrix[' in str(exc):
                raise  # a library not installed is the setup's, not the learner's: say what to install
            failed[name] = f"{type(exc).__name__}: {exc}"
            tests.pop(name, None)
            chosen.pop(name, None)
            searches.pop(name, None)
    if len(fits) < 2:
        raise SpecificationError("fewer than two learners could be backtested: " + "; ".join(f"{n}: {w}" for n, w in failed.items()))
    if anchor is not None and anchor not in fits:
        raise SpecificationError(f"the anchor {anchor!r} could not be backtested: {failed[anchor]}")
    variable = str(next(iter(tests.values())).errors["variable"].iloc[0])
    pooled = combine_forecasts(tests, method=combine, min_history=min_history, anchor=anchor, guard_loss=guard_loss,
                               guard_spread=guard_spread)
    entries = {**tests, "combination": pooled}
    errors = pd.concat({n: bt._rows(variable, horizon)["error"] for n, bt in entries.items()}, axis=1, join="inner").dropna()
    if errors.empty:
        raise SpecificationError(f"the learners have no forecasts of {variable} at horizon {horizon} in common")
    rows = {}
    for name in entries:
        e = errors[name].to_numpy(float)
        rmse, se = _rmse_se(e)
        rows[name] = {"n": len(e), "RMSE": rmse, "se (RMSE)": se, "MAE": float(np.abs(e).mean()), "mean error": float(e.mean())}
    table = pd.DataFrame.from_dict(rows, orient="index")
    dense = {n: bt._has_density() for n, bt in entries.items()}
    lacking = [n for n, d in dense.items() if not d]
    if not lacking:
        # a learner can have densities at one step but not beyond (a dynamic forecast without standard errors), so
        # the scores are compared on the targets where every entry has both, as the errors are
        scored = {key: pd.concat({n: bt._rows(variable, horizon)[key] for n, bt in entries.items()}, axis=1).reindex(errors.index)
                  for key in ("crps", "log score")}
        common = scored["crps"].notna().all(axis=1) & scored["log score"].notna().all(axis=1)
        if common.any():
            for column, key in (("CRPS", "crps"), ("log score", "log score")):
                values = scored[key][common]
                table[column] = values.mean()
                if _SCORE_COLUMNS[score][0] == column:
                    table[f"se ({column})"] = values.std(ddof=1) / np.sqrt(values.count())
            if not common.all():
                table["n (densities)"] = int(common.sum())
        else:
            lacking = [n for n in entries if scored["crps"][n].isna().any() or scored["log score"][n].isna().any()]
    if lacking and score != "rmse":
        raise SpecificationError(f"ranking by {score} needs every learner's forecast densities at horizon {horizon}; none for "
                                 f"{', '.join(lacking)} (no standard errors or draws there): use score='rmse'")
    bench = benchmark if benchmark is not None else ("ols" if "ols" in fits else next(iter(fits)))
    if bench not in fits:
        raise SpecificationError(f"the benchmark {bench!r} could not be backtested: {failed.get(bench, '')}")
    table["relative RMSE"] = table["RMSE"] / table.loc[bench, "RMSE"]
    column, lower = _SCORE_COLUMNS[score]
    table["rank"] = table[column].rank(method="min", ascending=lower).astype(int)
    learners_only = table.drop(index="combination")
    best = learners_only[column].idxmin() if lower else learners_only[column].idxmax()
    margin = table.loc[best, f"se ({column})"]
    near = table[column] <= table.loc[best, column] + margin if lower else table[column] >= table.loc[best, column] - margin
    table["near tie"] = near & (table.index != best)
    mcs_note = None if mcs else "not requested (mcs=False)"
    if mcs:
        try:
            set_table = forecast_confidence_set(entries, variable, horizon=horizon, loss=_MCS_LOSS[score], alpha=alpha, seed=seed)
            frame = set_table.to_frame() if hasattr(set_table, "to_frame") else None
            if frame is not None:
                table["MCS p-value"] = frame["MCS p-value"].reindex(table.index).astype(float)
                table["in set"] = table["MCS p-value"] >= float(alpha)
        except ImportError as exc:
            mcs_note = str(exc)
    table.index.name = "learner"
    targets = (str(errors.index[0]), str(errors.index[-1]))
    from ._capture import derived_provenance

    base = getattr(fits[best], "provenance", None)
    prov = derived_provenance(base, race={"formula": formula, "learners": {n: (type(m).__name__ if m is not None else "least squares")
                                                                         for n, m in learners.items()},
                                          "origins": [str(o) for o in origins], "horizon": horizon, "window": window,
                                          "tuned": {n: {k: list(v) for k, v in g.items()} for n, g in grids.items()} or None,
                                          "tune_cv": tune_cv if grids else None,
                                          "tuned by": dict(cv_of) or None,
                                          "tune options": dict(options) or None,
                                          "retune_every": int(retune_every) if grids else None,
                                          "common targets": list(targets), "benchmark": bench, "best": str(best),
                                          "score": score,
                                          "combination": pooled.label, "failed": dict(failed) or None,
                                          "model confidence set": None if mcs_note is None else f"not run: {mcs_note}"})
    return LearnerRace(formula, variable, horizon, table, fits, tests, pooled, failed, bench, targets, prov, chosen, searches, score)


def _is_model(method: Any) -> bool:
    """Whether a race entry is a forecasting model specification with its own ``fit(data, span)`` (``SARIMA``,
    exponential smoothing, ...) rather than a method for the race's equation."""
    return method is not None and callable(getattr(method, "fit", None))


def _check_model_target(formula: str, name: str, fit: Any) -> None:
    """A model in the race must forecast what the equation explains: the equation's left-hand side is that series."""
    from .estimation import Equation

    lhs = Equation(formula).lhs
    series = getattr(fit, "dependent", None)
    if getattr(lhs, "id", None) != series or getattr(lhs, "lag", 0) != 0:
        raise SpecificationError(f"{name!r} forecasts {series!r}, but the race's equation explains {formula.split('~')[0].strip()!r}: "
                                 "a model joins the race when the equation's left-hand side is its series (derive a "
                                 "transformed series first)")


def _tune_grids(tune: Mapping[str, Mapping[str, Any]] | None, learners: Mapping[str, Any]) -> dict[str, dict[str, list[Any]]]:
    """The grids of the learners to tune, checked: each a learner of the race with a method (not least squares), each
    setting with at least one value."""
    out: dict[str, dict[str, list[Any]]] = {}
    for name, grid in dict(tune or {}).items():
        if name not in learners:
            raise SpecificationError(f"tune names a learner that is not in the race: {name!r} (the learners: {', '.join(learners)})")
        if learners[name] is None:
            raise SpecificationError(f"{name!r} is least squares: it has no settings to tune")
        if _is_model(learners[name]):
            raise SpecificationError(f"{name!r} is a forecasting model ({type(learners[name]).__name__}), not a learner: "
                                     "its settings are not searched in the race")
        if not isinstance(grid, Mapping) or not grid:
            raise SpecificationError(f"tune[{name!r}] is a grid: each setting with its values, e.g. {{'alpha': [0.1, 1.0]}}")
        values = {str(k): list(v) if isinstance(v, (list, tuple, range, np.ndarray)) else [v] for k, v in grid.items()}
        empty = [k for k, v in values.items() if not v]
        if empty:
            raise SpecificationError(f"tune[{name!r}]: give at least one value for {', '.join(empty)}")
        out[name] = values
    return out


def _learner_cv(method: Any, cv: str) -> str:
    """The resampling a race searches a learner's settings by: ``cv``, but expanding windows for a penalised
    regression, which ``tune_learner`` judges only on those."""
    return "expanding" if getattr(method, "kind", "") == "shrinkage" else cv


def _search(formula: str, data: Dataset, kind: str, name: str, key: str, method: Any, grid: dict[str, list[Any]],
            span: tuple[Any, Any] | None, cv: str, seed: int, options: dict[str, Any] | None = None) -> tuple[str, str, Any]:
    """One search of a race, in a worker process or here: ``kind="whole"`` the whole-sample ``tune_learner``,
    ``"origin"`` the settings chosen on the periods up to an origin; an error is returned as text, to be reported."""
    from .ml_tuning import _best_settings, tune_learner

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if kind == "whole":
                return name, key, tune_learner(formula, data, method, grid, span=span, cv=cv, seed=seed, **(options or {}))
            return name, key, _best_settings(formula, data, method, grid, span, cv, seed, **(options or {}))
    except Exception as exc:  # noqa: BLE001 - reported as the learner's failure
        return name, key, f"{type(exc).__name__}: {exc}"


def _run_searches(formula: str, data: Dataset, learners: Mapping[str, Any], grids: dict[str, dict[str, list[Any]]],
                  origins: tuple[Any, Any], span: tuple[Any, Any] | None, window: int | None, cv: Mapping[str, str], seed: int,
                  every: int, workers: int, options: dict[str, Any] | None = None) -> dict[str, Any]:
    """Every search the tuned learners need: on the whole sample, and at every ``every``-th origin on the periods up to
    it (the last ``window`` with a rolling window), in ``workers`` processes (``pymetrix._processes``, which needs no
    ``if __name__ == "__main__":`` in the calling script; here when the learners cannot be sent to one, and here, with
    a warning, for the searches not finished when a process dies: each search is seeded, so the choice is the same). learner -> (the whole-sample search, {origin:
    the settings chosen there}); a learner whose search failed -> the error, raised when its backtest runs. ``cv``:
    each learner's resampling; ``options`` (draws, block, held out) go to the block resamplings only."""
    if not grids:
        return {}
    freq = data.frame.index.freq
    points = pd.period_range(pd.Period(str(origins[0]), freq=freq), pd.Period(str(origins[1]), freq=freq), freq=freq)[::every]
    first = str(span[0]) if span is not None and span[0] is not None else str(data.frame.index[0])
    tasks = []
    for name, grid in grids.items():
        extra = dict(options or {}) if cv[name] != "expanding" else {}
        tasks.append(("whole", name, "", learners[name], grid, span, cv[name], seed, extra))
        for origin in points:
            start = str(origin - (int(window) - 1)) if window else first
            tasks.append(("origin", name, str(origin), learners[name], grid, (start, str(origin)), cv[name], seed, extra))
    results = None
    if workers > 1 and len(tasks) > 1:
        from ._processes import ProcessError, run_in_pool

        finished: dict[int, Any] = {}
        try:
            results = run_in_pool([(_search, task) for task in tasks], min(workers, len(tasks)), finished.__setitem__,
                                  what="settings search", shared=(formula, data))
        except ProcessError as exc:  # a process died (out of memory, a library's crash): the rest run here
            warnings.warn(f"{exc}; the {len(tasks) - len(finished)} searches not finished ran in this process instead",
                          RuntimeWarning, stacklevel=3)
            results = [finished[i] if i in finished else _search(formula, data, *task) for i, task in enumerate(tasks)]
    if results is None:
        results = [_search(formula, data, *task) for task in tasks]
    out: dict[str, Any] = {name: [None, {}] for name in grids}
    for name, key, value in results:
        if isinstance(value, str):
            out[name] = SpecificationError(f"the settings search{' at ' + key if key else ''} failed: {value}")
        elif not isinstance(out[name], Exception):
            if key:
                out[name][1][key] = value
            else:
                out[name][0] = value
    return out


def _tuned_refit(formula: str, method: Any, by_origin: dict[str, dict[str, Any]], span: tuple[Any, Any] | None,
                 window: int | None, data: Dataset, picks: dict[str, dict[str, Any]]) -> Any:
    """A backtest's refit for a tuned learner: at each origin the settings of the latest search at or before it
    (``by_origin``), fitted on the periods up to the origin (the last ``window`` with a rolling window): the fit the
    search's own refit gives. Each origin's settings in ``picks``."""
    from dataclasses import replace

    from .estimation import Equation

    first = str(span[0]) if span is not None and span[0] is not None else str(data.frame.index[0])
    searched = sorted(by_origin, key=lambda o: pd.Period(o))

    def refit(d: Dataset, origin: Any) -> Any:
        latest = [o for o in searched if pd.Period(o) <= origin]
        if not latest:
            raise SpecificationError(f"no settings were searched at or before {origin}")
        best = by_origin[latest[-1]]
        start = str(origin - (int(window) - 1)) if window else first
        picks[str(origin)] = dict(best)
        return Equation(formula).fit(d, span=(start, str(origin)), method=replace(method, **best))
    return refit
