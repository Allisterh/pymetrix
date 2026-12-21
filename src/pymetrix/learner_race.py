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

**The race.** Each learner (a name and an estimation method; None is least squares) is fitted on ``data`` with the
same equation, then backtested over ``origins`` (``backtest``: re-estimated at each origin on the periods up to it,
then forecasting ``horizon`` periods ahead; with ``window``, on the last ``window`` periods). Each origin's
re-estimation runs the learner afresh, so settings the method chooses for itself (a penalty left to cross-validation)
are chosen again on that origin's periods: the record is what the learner would have forecast at the time, given the
data as they are now (pseudo-real time; ``backtest`` with ``vintages`` is the real-time form, one learner at a time).

**The ranking** is by RMSE at ``horizon`` over the targets every learner forecast, so all are judged on the same
outcomes. A learner is a **near tie** with the best when its RMSE is within one standard error of the best one's (the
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
from .errors import SpecificationError
from .output import Table

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["LearnerRace", "default_learners", "learner_race"]


def default_learners(seed: int = 0) -> dict[str, Any]:
    """The default field: least squares, the elastic net (penalty by cross-validation), a random forest, boosted trees
    and nearest neighbours, with their own defaults and ``seed``. Needs scikit-learn (the ``[ml]`` extra)."""
    from .ext.sklearn import ElasticNet, GradientBoosting, NearestNeighbours, RandomForest

    return {"ols": None, "elastic net": ElasticNet(), "random forest": RandomForest(seed=seed), "boosted trees": GradientBoosting(seed=seed),
            "nearest neighbours": NearestNeighbours()}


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

    stage = "forecast"

    @property
    def best(self) -> str:
        """The learner with the smallest RMSE on the common targets (the combination aside)."""
        learners = self.table.drop(index="combination", errors="ignore")
        return str(learners["RMSE"].idxmin())

    @property
    def ranking(self) -> list[str]:
        """The learners and the combination, best first."""
        return [str(n) for n in self.table.sort_values("RMSE").index]

    def predict(self, data: Dataset, span: tuple[Any, Any]) -> pd.DataFrame:
        """Each learner's prediction over ``span`` (its fit on the whole sample, the regressors as observed) and the
        combination's: the learners' predictions with the weights of the latest origin at ``horizon``."""
        frame = pd.DataFrame({name: fit.predict(data, span) for name, fit in self.fits.items()})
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
            out[name] = shap_values(self.fits[name], data, span) if data is not None else shap_values(self.fits[name])
        return out

    def summary(self) -> Table:
        t = self.table.copy()
        t["near tie"] = t["near tie"].map({True: "yes", False: ""})
        if "in set" in t.columns:
            t["in set"] = t["in set"].map({True: "yes", False: "", None: ""}).fillna("")
        notes = [f"{self.variable} at horizon {self.horizon}: {int(t['n'].iloc[0])} common targets, {self.targets[0]} to {self.targets[1]}; "
                 f"each learner re-estimated at every origin. Best: {self.best}.",
                 f"relative RMSE: to {self.benchmark}. Near tie: RMSE within one standard error of the best learner's "
                 "(delta method, errors taken as independent)."]
        if "MCS p-value" in t.columns:
            notes.append("MCS: the model confidence set of the squared errors (Hansen, Lunde and Nason 2011); 'in set' cannot be told from the best.")
        else:
            notes.append("No model confidence set: it needs the arch package, and at least two entries.")
        for name, chosen in self.settings.items():
            grid = self.tuning[name].grid if name in self.tuning else {}
            counts = "; ".join(f"{k}: " + ", ".join(f"{v} ({n})" for v, n in chosen[k].astype(str).value_counts().items())
                               for k in chosen.columns)
            notes.append(f"Tuned: {name}, its settings ({', '.join(grid) or ', '.join(chosen.columns)}) chosen again at every origin "
                         f"by cross-validation on the periods up to it; chosen (origins): {counts}.")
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
        return backtest_figure(shown, self.variable, self.horizon, title=f"Learner race: {self.variable}")

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.table

    def __repr__(self) -> str:
        return f"<LearnerRace {self.variable} h={self.horizon}: {len(self.fits)} learners, best {self.best}>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


@api("pymetrix:learner_race")
def learner_race(formula: str, data: Dataset, origins: tuple[Any, Any], learners: Mapping[str, Any] | None = None, horizon: int = 1,
                 window: int | None = None, benchmark: str | None = None, combine: str = "inverse_mse", min_history: int = 4,
                 anchor: str | None = None, guard_loss: float | None = None, guard_spread: float | None = None, alpha: float = 0.1,
                 mcs: bool = True, span: tuple[Any, Any] | None = None, seed: int = 0,
                 tune: Mapping[str, Mapping[str, Any]] | None = None, tune_cv: str = "expanding", retune_every: int = 1,
                 jobs: int = 1) -> LearnerRace:
    """Fit each of ``learners`` (name: method; None is least squares; default ``default_learners(seed)``) to
    ``formula`` on ``data`` (over ``span``), backtest each over ``origins`` at up to ``horizon`` periods ahead
    (``window``: a rolling estimation window), rank them by RMSE at ``horizon`` on the targets all forecast, flag near
    ties (within one standard error of the best), run the model confidence set at ``alpha`` (``mcs``, needs arch), and
    pool them with ``combine_forecasts`` (``combine``, ``min_history``, ``anchor``, ``guard_loss``, ``guard_spread``).
    ``benchmark`` names the learner whose RMSE the others are compared to. A learner that fails is reported and left
    out.

    ``tune`` (learner name: grid, as for ``tune_learner``, e.g. ``{"elastic net": {"alpha": [0.01, 0.1, 1]}}``):
    those learners' settings are searched again at every origin, by ``tune_learner`` (``cv=tune_cv``, ``seed``) on the
    periods up to it only (the last ``window`` with a rolling window), so the record never uses settings chosen with
    later data; the settings in the method are the rest. Their fits on the whole sample are tuned the same way.
    ``settings`` gives the choice at each origin, ``tuning`` the whole-sample searches. ``retune_every=k`` searches at
    every k-th origin only (the first, the (k + 1)-th, ...) and refits with the latest choice in between: still from
    past data only, about k times less searching. ``jobs``: run the searches in that many processes (the results are
    the same as with one). The processes are started fresh, so a script that sets ``jobs`` above 1 must call the race
    under ``if __name__ == "__main__":``."""
    from .estimation import Equation
    from .forecasting import backtest, combine_forecasts, forecast_confidence_set
    if learners is None:
        learners = default_learners(seed)
    learners = dict(learners)
    if len(learners) < 2:
        raise SpecificationError("a race needs at least two learners")
    if isinstance(horizon, bool) or int(horizon) != horizon or int(horizon) < 1:
        raise SpecificationError(f"horizon is a whole number of periods, at least 1; not {horizon!r}")
    horizon = int(horizon)
    if not 0 < float(alpha) < 1:
        raise SpecificationError("alpha is between 0 and 1")
    if benchmark is not None and benchmark not in learners:
        raise SpecificationError(f"the benchmark must be one of the learners ({', '.join(learners)}); not {benchmark!r}")
    if anchor is not None and anchor not in learners:
        raise SpecificationError(f"the anchor must be one of the learners ({', '.join(learners)}); not {anchor!r}")
    grids = _tune_grids(tune, learners)
    if tune_cv not in ("expanding", "block_bootstrap"):
        raise SpecificationError(f"tune_cv is 'expanding' or 'block_bootstrap'; not {tune_cv!r}")
    for value, what in ((retune_every, "retune_every"), (jobs, "jobs")):
        if isinstance(value, bool) or int(value) != value or int(value) < 1:
            raise SpecificationError(f"{what} is a whole number, at least 1; not {value!r}")
    found = _run_searches(formula, data, learners, grids, origins, span, window, tune_cv, seed, int(retune_every), int(jobs))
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
                else:
                    fit = Equation(formula).fit(data, **kw) if method is None else Equation(formula).fit(data, method=method, **kw)
                    tests[name] = backtest(fit, data, origins, horizon=horizon, window=window, label=name)
            fits[name] = fit
        except Exception as exc:  # noqa: BLE001 - one learner's failure is reported, the race goes on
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
    bench = benchmark if benchmark is not None else ("ols" if "ols" in fits else next(iter(fits)))
    if bench not in fits:
        raise SpecificationError(f"the benchmark {bench!r} could not be backtested: {failed.get(bench, '')}")
    table["relative RMSE"] = table["RMSE"] / table.loc[bench, "RMSE"]
    table["rank"] = table["RMSE"].rank(method="min").astype(int)
    learners_only = table.drop(index="combination")
    best = learners_only["RMSE"].idxmin()
    table["near tie"] = (table["RMSE"] <= table.loc[best, "RMSE"] + table.loc[best, "se (RMSE)"]) & (table.index != best)
    mcs_note = None
    if mcs:
        try:
            set_table = forecast_confidence_set(entries, variable, horizon, alpha=alpha, seed=seed)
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
                                          "retune_every": int(retune_every) if grids else None,
                                          "common targets": list(targets), "benchmark": bench, "best": str(best),
                                          "combination": pooled.label, "failed": dict(failed) or None,
                                          "model confidence set": None if mcs_note is None else f"not run: {mcs_note}"})
    return LearnerRace(formula, variable, horizon, table, fits, tests, pooled, failed, bench, targets, prov, chosen, searches)


def _tune_grids(tune: Mapping[str, Mapping[str, Any]] | None, learners: Mapping[str, Any]) -> dict[str, dict[str, list[Any]]]:
    """The grids of the learners to tune, checked: each a learner of the race with a method (not least squares), each
    setting with at least one value."""
    out: dict[str, dict[str, list[Any]]] = {}
    for name, grid in dict(tune or {}).items():
        if name not in learners:
            raise SpecificationError(f"tune names a learner that is not in the race: {name!r} (the learners: {', '.join(learners)})")
        if learners[name] is None:
            raise SpecificationError(f"{name!r} is least squares: it has no settings to tune")
        if not isinstance(grid, Mapping) or not grid:
            raise SpecificationError(f"tune[{name!r}] is a grid: each setting with its values, e.g. {{'alpha': [0.1, 1.0]}}")
        values = {str(k): list(v) if isinstance(v, (list, tuple, range, np.ndarray)) else [v] for k, v in grid.items()}
        empty = [k for k, v in values.items() if not v]
        if empty:
            raise SpecificationError(f"tune[{name!r}]: give at least one value for {', '.join(empty)}")
        out[name] = values
    return out


def _search(task: tuple[Any, ...]) -> tuple[str, str, Any]:
    """One search of a race, in a worker or here: ``("whole", ...)`` the whole-sample ``tune_learner``, ``("origin",
    ...)`` the settings chosen on the periods up to an origin; an error is returned as text, to be reported."""
    from .ml_tuning import _best_settings, tune_learner

    kind, name, key, formula, data, method, grid, span, cv, seed = task
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if kind == "whole":
                return name, key, tune_learner(formula, data, method, grid, span=span, cv=cv, seed=seed)
            return name, key, _best_settings(formula, data, method, grid, span, cv, seed)
    except Exception as exc:  # noqa: BLE001 - reported as the learner's failure
        return name, key, f"{type(exc).__name__}: {exc}"


def _run_searches(formula: str, data: Dataset, learners: Mapping[str, Any], grids: dict[str, dict[str, list[Any]]],
                  origins: tuple[Any, Any], span: tuple[Any, Any] | None, window: int | None, cv: str, seed: int, every: int,
                  jobs: int) -> dict[str, Any]:
    """Every search the tuned learners need: on the whole sample, and at every ``every``-th origin on the periods up to
    it (the last ``window`` with a rolling window), in ``jobs`` processes. learner -> (the whole-sample search, {origin:
    the settings chosen there}); a learner whose search failed -> the error, raised when its backtest runs."""
    if not grids:
        return {}
    freq = data.frame.index.freq
    points = pd.period_range(pd.Period(str(origins[0]), freq=freq), pd.Period(str(origins[1]), freq=freq), freq=freq)[::every]
    first = str(span[0]) if span is not None and span[0] is not None else str(data.frame.index[0])
    tasks = []
    for name, grid in grids.items():
        tasks.append(("whole", name, "", formula, data, learners[name], grid, span, cv, seed))
        for origin in points:
            start = str(origin - (int(window) - 1)) if window else first
            tasks.append(("origin", name, str(origin), formula, data, learners[name], grid, (start, str(origin)), cv, seed))
    if jobs > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        from concurrent.futures.process import BrokenProcessPool

        try:
            with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
                results = list(pool.map(_search, tasks))
        except BrokenProcessPool as error:
            raise SpecificationError(
                f"the settings searches in {jobs} processes stopped: a process ended early. The processes start fresh "
                "and re-import the script that called the race, so a script must call it under "
                "'if __name__ == \"__main__\":'; or use jobs=1") from error
    else:
        results = [_search(task) for task in tasks]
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
