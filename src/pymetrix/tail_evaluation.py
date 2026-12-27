"""Benchmarking tail forecasts on a panel against simpler baselines, and joint tail frequencies of simulated draws
(issue #33: a research tool, not a new estimator).

    ev = evaluate_tail_models(panel, "g", ["nfci"], origins=("2005Q1", "2019Q4"), horizons=(1, 4), level=0.05,
                              penalties=(0, 1, 10), release_lags={"JP": 1})
    ev.losses()          # mean quantile loss by model and horizon on the matched cells, with bootstrap bands
    ev.decision()        # each model against the simplest (historical): adopt only if the gain's band excludes zero
    ev.coverage()        # hit rates against the level, with Kupiec's test
    ev.pooling()         # the pooled model's loss by penalty: how much pooling strength matters
    ev.joint()           # how often several countries breach together, against independence
    ev.exclusions        # cells left out, by country and reason; ev.matched: the matched sample by horizon

    jf = joint_tail_frequencies(draws, {"gdp": -2.0, "credit": -5.0})   # draws by variable: each breach, all together

**The models.** At each origin and horizon, each model forecasts each country's ``level`` quantile of the target
(``future``: the outcome's average over the next h periods, its value h ahead, or its change), from data known then:

- ``"historical"``: the country's own past targets' empirical quantile (no regressors);
- ``"pooled historical"``: every country's past targets together;
- ``"country"``: a quantile regression on ``regressors`` for the country alone (Koenker and Bassett);
- ``"pooled"``: one quantile regression for all countries, common slopes and a fixed effect per country, the panel
  regression ``at_risk`` fits on a panel (``panel_quantile_lp``); ``penalties`` adds one per penalty, the fixed
  effects shrunk towards a common intercept by Koenker's (2004) L1 penalty: the pooling strength.

**Past only.** A country's row t enters training at origin o only if its target (which ends at t + h) is known by
then: t + h <= o - lag, with ``release_lags={country: lag}`` periods for a country whose data come out late. The
forecast conditions on the country's latest released regressors (period o - lag) and is scored on that period's target.
A forecast never uses a value released after its origin: replacing every later value leaves it unchanged.

**Common cells.** Losses, coverage and the decision use only the (country, origin, horizon) cells where every model
made a forecast and the outcome is known: the matched sample (``matched``). Every other cell is listed in
``exclusions`` by country and reason: no outcome yet, regressors missing at the origin, too little history (fewer
than ``min_obs`` targets), or a model's fit failed.

**Uncertainty and the decision.** Origins are resampled in moving blocks (all countries and horizons of an origin
together, so cross-country dependence is kept), ``draws`` times with ``seed``: the bootstrap standard error and 90%
band of each model's mean loss and of its difference from ``reference`` (the historical quantile by default). A model
is called an improvement only when its whole band of differences lies below zero; otherwise the simpler reference is
kept. That is the rule ``decision()`` applies; it is a screening rule on one sample, not a test across samples.

**Joint tails.** A set of marginal at-risk quantiles does not say how likely they are together. ``joint()`` counts,
at each origin and horizon, how many countries' outcomes fell below their forecast quantile, and compares how often
at least k did with the binomial frequency independent breaches would give. ``joint_tail_frequencies`` does the same
for simulated draws of several variables: each one's breach frequency, all of them together, and the product of the
marginals that independence would give, with binomial standard errors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from ._api import api
from ._maturity import maturity
from ._positional import positional
from .errors import DataError, NotFoundError, SpecificationError
from .output import Table

__all__ = ["JointTailFrequencies", "MODELS", "TailModelEvaluation", "evaluate_tail_models", "joint_tail_frequencies"]

MODELS = ("historical", "pooled historical", "country", "pooled")
_REASONS = ("no outcome", "regressors missing", "too little history", "model failed")


def _pinball(y: np.ndarray, q: np.ndarray, level: float) -> np.ndarray:
    u = y - q
    return u * (level - (u < 0))


@dataclass(frozen=True, eq=False)
class TailModelEvaluation:
    """Tail forecasts of several models on a panel, scored on common cells: see ``pymetrix.tail_evaluation``.
    ``forecasts``: a row per (entity, origin, horizon, model) with the forecast quantile, the outcome, whether it was a
    breach, the quantile loss and whether the cell is in the matched sample. ``exclusions``: cells left out, by entity
    and reason. ``matched``: matched cells by horizon."""

    maturity: ClassVar[str] = "experimental"

    forecasts: pd.DataFrame
    exclusions: pd.DataFrame
    matched: pd.Series
    level: float
    models: tuple[str, ...]
    reference: str
    horizons: tuple[int, ...]
    draws: int
    block: int
    seed: int
    _boot: Mapping[str, Any] = field(default_factory=dict, repr=False)
    provenance: Any = field(default=None, repr=False)

    def _cells(self) -> pd.DataFrame:
        return self.forecasts[self.forecasts["matched"]]

    def losses(self) -> pd.DataFrame:
        """By horizon and model: matched cells, the mean quantile loss, its bootstrap standard error and 90% band, and
        the difference from the reference with its band."""
        return self._boot["losses"].copy()

    def decision(self) -> pd.DataFrame:
        """Each model against the reference, by horizon: the mean loss difference (negative: the model is better), its
        90% band, and the verdict: "improves" only when the whole band is below zero, otherwise "keep <reference>"."""
        t = self.losses()
        t = t[t["model"] != self.reference].copy()
        t["verdict"] = np.where(t["difference 95%"] < 0, "improves", f"keep {self.reference}")
        return t[["horizon", "model", "cells", "difference", "difference 5%", "difference 95%", "verdict"]].reset_index(drop=True)

    def coverage(self) -> pd.DataFrame:
        """By horizon and model on the matched cells: the share of outcomes below the forecast quantile, against
        ``level``, its binomial standard error and Kupiec's (1995) likelihood-ratio p-value."""
        from scipy import stats

        rows = []
        for (h, m), g in self._cells().groupby(["horizon", "model"], sort=False):
            n, x = len(g), int(g["breach"].sum())
            p = x / n if n else np.nan
            ll0 = x * np.log(self.level) + (n - x) * np.log(1 - self.level)
            ll1 = (x * np.log(p) if x else 0.0) + ((n - x) * np.log(1 - p) if n - x else 0.0)
            lr = max(0.0, -2 * (ll0 - ll1))
            rows.append({"horizon": h, "model": m, "cells": n, "breaches": x, "hit rate": p,
                         "std error": np.sqrt(self.level * (1 - self.level) / n) if n else np.nan,
                         "kupiec p": float(stats.chi2.sf(lr, 1))})
        return pd.DataFrame(rows)

    def by_entity(self, horizon: int | None = None) -> pd.DataFrame:
        """Mean quantile loss by entity (rows) and model (columns) on the matched cells."""
        c = self._cells()
        if horizon is not None:
            c = c[c["horizon"] == int(horizon)]
        return c.pivot_table(index="entity", columns="model", values="loss", aggfunc="mean")[list(self.models)]

    def pooling(self) -> pd.DataFrame:
        """The pooled models (one per penalty) beside the country model and the historical ones: how the loss moves
        with pooling strength."""
        t = self.losses()
        keep = (t["model"] == "country") | (t["model"].str.startswith("pooled") & (t["model"] != "pooled historical"))
        return t[keep].reset_index(drop=True)

    def joint(self, model: str | None = None) -> pd.DataFrame:
        """For ``model`` (the first by default), by horizon and k: the share of origins at which at least k entities
        breached their forecast quantile, against the share independent breaches at ``level`` would give (binomial,
        with each origin's number of entities)."""
        from scipy import stats

        model = model or self.models[0]
        if model not in self.models:
            raise NotFoundError(f"no model {model!r}; the models are {', '.join(self.models)}")
        c = self._cells()
        c = c[c["model"] == model]
        rows = []
        for h, g in c.groupby("horizon"):
            per = g.groupby("origin")["breach"].agg(["sum", "size"])
            for k in range(1, int(per["size"].max()) + 1):
                observed = float((per["sum"] >= k).mean())
                expected = float(np.mean([stats.binom.sf(k - 1, n, self.level) for n in per["size"]]))
                rows.append({"horizon": h, "at least": k, "origins": len(per), "observed": observed,
                             "independent": expected, "ratio": observed / expected if expected > 0 else np.nan})
        return pd.DataFrame(rows)

    def to_frame(self, view: str = "losses") -> pd.DataFrame:
        """``"losses"``, ``"decision"``, ``"coverage"``, ``"pooling"``, ``"joint"``, ``"forecasts"`` or ``"exclusions"``."""
        views = {"losses": self.losses, "decision": self.decision, "coverage": self.coverage, "pooling": self.pooling,
                 "joint": self.joint, "forecasts": lambda: self.forecasts.copy(), "exclusions": lambda: self.exclusions.copy()}
        if view not in views:
            raise SpecificationError(f"view is one of {', '.join(views)}, not {view!r}")
        return views[view]()

    def summary(self) -> Table:
        t = self.losses()
        rows = [[int(r["horizon"]), r["model"], int(r["cells"]), r["mean loss"], r["std error"], r["difference"],
                 r["difference 5%"], r["difference 95%"]] for _, r in t.iterrows()]
        d = self.decision()
        better = d[d["verdict"] == "improves"]
        notes = [f"Quantile loss at level {self.level:g} on the matched cells (every model forecast, outcome known); "
                 f"bands from {self.draws} moving-block bootstraps of the origins (blocks of {self.block}, seed {self.seed})",
                 "Improves on " + self.reference + ": " + (", ".join(f"{m} (h={h})" for h, m in zip(better["horizon"], better["model"]))
                                                           if len(better) else "none: the simpler reference is kept"),
                 "Excluded cells: " + (", ".join(f"{r}: {int(n)}" for r, n in self.exclusions.sum().items() if n) or "none")]
        return Table(["horizon", "model", "cells", "mean loss", "std error", "difference", "5%", "95%"], rows,
                     title="Tail models against simpler baselines", notes=notes)

    def __repr__(self) -> str:
        return (f"<TailModelEvaluation: {len(self.models)} models, horizons {', '.join(map(str, self.horizons))}, "
                f"{int(self.matched.sum())} matched cells>")

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def _panel_series(data: Any, outcome: str, regressors: Sequence[str]) -> tuple[pd.Series, pd.DataFrame]:
    from .quantile_risk import _safe_names

    if getattr(data, "kind", "") != "panel" or not getattr(data, "entity_axes", None) or data.time_axis is None:
        raise SpecificationError("the data are a panel: entities observed over time (Dataset.from_frame(frame, time=, entity=))")
    y = data.eval(outcome)
    safe = _safe_names(regressors)
    X = pd.DataFrame({s: data.eval(r) for s, r in zip(safe, regressors)}, index=y.index)
    order = [data.entity_axes[0].name, data.time_axis.name]
    if list(y.index.names) != order:
        y, X = y.reorder_levels(order).sort_index(), X.reorder_levels(order).sort_index()
    return y.astype(float), X.astype(float)


def _model_list(models: Sequence[str], penalties: Sequence[float]) -> list[tuple[str, str, float]]:
    out = []
    for m in models:
        if m not in MODELS:
            raise SpecificationError(f"a model is one of {', '.join(MODELS)}, not {m!r}")
        if m == "pooled":
            out.append(("pooled", "pooled", 0.0))
        else:
            out.append((m, m, 0.0))
    for p in penalties:
        if float(p) < 0:
            raise SpecificationError("a penalty is zero or positive")
        if float(p) > 0:
            out.append((f"pooled, penalty {float(p):g}", "pooled", float(p)))
    names = [n for n, _, _ in out]
    if len(set(names)) != len(names):
        raise SpecificationError("each model once")
    return out


@maturity("experimental")
@positional(3)
@api("pymetrix:evaluate_tail_models")
def evaluate_tail_models(data: Any, outcome: str, regressors: Sequence[str] = (), *, origins: Any,
                         horizons: Sequence[int] = (1,), level: float = 0.05, models: Sequence[str] = MODELS,
                         penalties: Sequence[float] = (), future: str = "average", window: int | None = None,
                         release_lags: Mapping[str, int] | None = None, min_obs: int = 20, reference: str = "historical",
                         draws: int = 999, block: int | None = None, seed: int = 0) -> TailModelEvaluation:
    """Tail forecasts (the ``level`` quantile of ``outcome``'s target) of simple and pooled models on a panel, from
    past-only rolling ``origins`` (first, last), scored on the cells every model forecast: see
    ``pymetrix.tail_evaluation``."""
    from ._api import check_coverage
    from ._random import generator
    from .estimation.quantile import panel_quantile_lp, quantile_lp
    from .progress import report
    from .quantile_risk import FUTURES, _future_panel, _safe_names

    level = check_coverage(level, "level")
    if future not in FUTURES:
        raise SpecificationError(f"future is one of {', '.join(FUTURES)}; got {future!r}")
    regressors = [regressors] if isinstance(regressors, str) else list(regressors)
    spec_models = _model_list(models, penalties)
    names = [n for n, _, _ in spec_models]
    if reference not in names:
        raise SpecificationError(f"the reference {reference!r} is not one of the models ({', '.join(names)})")
    if any(kind in ("country", "pooled") for _, kind, _ in spec_models) and not regressors:
        raise SpecificationError("the country and pooled models need regressors; for the historical models alone, "
                                 "models=('historical', 'pooled historical')")
    hs = tuple(dict.fromkeys(int(h) for h in horizons))
    if any(h < 1 for h in hs):
        raise SpecificationError("horizons are 1 or more")
    y, X = _panel_series(data, outcome, regressors)
    safe = _safe_names(regressors)
    entities = list(dict.fromkeys(y.index.get_level_values(0)))
    lags = {e: 0 for e in entities}
    for e, lag in (release_lags or {}).items():
        if e not in lags:
            raise NotFoundError(f"release_lags names {e!r}, which is not an entity of the data")
        if int(lag) < 0:
            raise SpecificationError("a release lag is 0 or more periods")
        lags[e] = int(lag)
    if not isinstance(origins, (tuple, list)) or len(origins) != 2:
        raise SpecificationError("origins is (first, last): the periods the forecasts are made from")
    freq = pd.PeriodIndex(y.index.get_level_values(1)).freq
    first, last = (pd.Period(str(o), freq=freq) for o in origins)
    points = list(pd.period_range(first, last, freq=freq))
    if not points:
        raise SpecificationError(f"no origin between {first} and {last}")
    k = len(safe)
    need = max(int(min_obs), k + 3)
    code = {e: i for i, e in enumerate(entities)}
    by_e_X = {e: X.xs(e, level=0) for e in entities}
    rows: list[dict[str, Any]] = []
    excluded: dict[tuple[Any, str], int] = {}
    total, step = len(points) * len(hs), 0
    for h in hs:
        ahead = _future_panel(y, h, future)
        ahead_e = {e: ahead.xs(e, level=0) for e in entities}
        for o in points:
            report(step / total, f"origin {o}, horizon {h}")
            step += 1
            train: dict[Any, tuple[np.ndarray, np.ndarray]] = {}
            cond: dict[Any, tuple[Any, float, np.ndarray | None]] = {}
            for e in entities:
                c = o - lags[e]
                target = ahead_e[e]
                t_idx = pd.PeriodIndex(target.index)
                frame = pd.concat([target.rename("future"), by_e_X[e]], axis=1)
                ok = frame["future"].notna() & frame[safe].notna().all(axis=1) if safe else frame["future"].notna()
                known = ok & (t_idx + h <= c)  # the target of t ends at t + h: released by o if t + h <= o - lag
                tr = frame[known]
                if window is not None:
                    tr = tr.iloc[-int(window):]
                train[e] = (tr["future"].to_numpy(float), tr[safe].to_numpy(float) if safe else np.zeros((len(tr), 0)))
                actual = float(target.get(c, np.nan)) if c in target.index else np.nan
                x_c = by_e_X[e].loc[c].to_numpy(float) if (safe and c in by_e_X[e].index) else (np.zeros(0) if not safe else None)
                cond[e] = (c, actual, x_c)
            pooled_y = np.concatenate([train[e][0] for e in entities])
            pooled_X = np.vstack([train[e][1] for e in entities])
            groups = np.concatenate([np.full(len(train[e][0]), code[e]) for e in entities])
            pooled_fits: dict[float, tuple[np.ndarray, np.ndarray] | None] = {}
            for name, kind, pen in spec_models:
                if kind == "pooled" and pen not in pooled_fits:
                    try:
                        b, a, _ = panel_quantile_lp(pooled_y, pooled_X, groups, level, "dummies", pen, n_groups=len(entities))
                        pooled_fits[pen] = (b, a)
                    except Exception:  # noqa: BLE001 - recorded as a failed fit for every entity
                        pooled_fits[pen] = None
            for e in entities:
                c, actual, x_c = cond[e]
                ye, Xe = train[e]
                reason = None
                if np.isnan(actual):
                    reason = "no outcome"
                elif safe and (x_c is None or np.isnan(x_c).any()):
                    reason = "regressors missing"
                elif len(ye) < need:
                    reason = "too little history"
                forecasts: dict[str, float] = {}
                for name, kind, pen in spec_models:
                    q = np.nan
                    try:
                        if kind == "historical" and len(ye) >= need:
                            q = float(np.quantile(ye, level, method="inverted_cdf"))
                        elif kind == "pooled historical" and len(pooled_y) >= need:
                            q = float(np.quantile(pooled_y, level, method="inverted_cdf"))
                        elif kind == "country" and len(ye) >= need and x_c is not None and not np.isnan(x_c).any():
                            beta = quantile_lp(ye, np.column_stack([np.ones(len(ye)), Xe]), level)[0]
                            q = float(np.r_[1.0, x_c] @ beta)
                        elif kind == "pooled" and len(ye) >= need and x_c is not None and not np.isnan(x_c).any():
                            fit = pooled_fits.get(pen)
                            if fit is None:
                                raise DataError("the pooled fit failed")
                            b, a = fit
                            q = float(a[code[e]] + x_c @ b)
                    except Exception:  # noqa: BLE001 - a model that fails is left out of this cell, and said
                        q = np.nan
                        if reason is None:
                            reason = "model failed"
                    forecasts[name] = q
                if reason is None and any(np.isnan(v) for v in forecasts.values()):
                    reason = "model failed"
                if reason is not None:
                    excluded[(e, reason)] = excluded.get((e, reason), 0) + 1
                for name, q in forecasts.items():
                    breach = bool(actual < q) if not (np.isnan(actual) or np.isnan(q)) else False
                    rows.append({"entity": e, "origin": o, "period": c, "horizon": h, "model": name, "forecast": q,
                                 "actual": actual, "breach": breach,
                                 "loss": float(_pinball(np.array([actual]), np.array([q]), level)[0]) if not (np.isnan(actual) or np.isnan(q)) else np.nan,
                                 "training": len(ye) if "pooled" not in name else len(pooled_y), "matched": reason is None})
    forecasts = pd.DataFrame(rows)
    exclusions = pd.DataFrame(0, index=pd.Index(entities, name="entity"), columns=list(_REASONS))
    for (e, r), n in excluded.items():
        exclusions.loc[e, r] = n
    cells = forecasts[forecasts["matched"] & (forecasts["model"] == names[0])]
    matched = cells.groupby("horizon").size().reindex(list(hs), fill_value=0).rename("matched cells")
    if matched.sum() == 0:
        raise DataError("no cell has every model's forecast and a known outcome: widen the origins or lower min_obs")
    block = int(block) if block is not None else max(hs)
    boot = _bootstrap(forecasts[forecasts["matched"]], names, reference, hs, int(draws), block, generator(seed))
    from ._capture import data_fingerprint
    from ._version import __version__
    from .metadata import Provenance

    spec = {"outcome": outcome, "regressors": regressors, "origins": [str(first), str(last)], "horizons": list(hs),
            "level": level, "models": names, "penalties": [float(p) for p in penalties], "future": future, "window": window,
            "release_lags": {str(k): v for k, v in lags.items() if v}, "min_obs": int(min_obs), "reference": reference,
            "draws": int(draws), "block": block}
    try:
        fingerprint = data_fingerprint(data, [outcome, *[r for r in regressors if r in data]], None)
    except Exception:  # noqa: BLE001 - a fingerprint is a convenience; its absence is no failure
        fingerprint = ""
    prov = Provenance({}, spec, {"type": "tail model evaluation", "method": "past-only rolling origins, matched cells, "
                                 "moving-block bootstrap of origins"}, (str(first), str(last)), int(matched.sum()),
                      int(exclusions.to_numpy().sum()), seed=seed, package_version=__version__, data_fingerprint=fingerprint)
    return TailModelEvaluation(forecasts, exclusions, matched, level, tuple(names), reference, hs, int(draws), block, seed,
                               boot, prov)


def _bootstrap(cells: pd.DataFrame, names: list[str], reference: str, hs: tuple[int, ...], draws: int, block: int,
               rng: np.random.Generator) -> dict[str, Any]:
    rows = []
    for h in hs:
        c = cells[cells["horizon"] == h]
        if c.empty:
            continue
        table = c.pivot_table(index="origin", columns="model", values="loss", aggfunc="sum")[names]
        counts = c[c["model"] == names[0]].groupby("origin").size().reindex(table.index)
        sums, n = table.to_numpy(float), counts.to_numpy(float)
        T = len(table)
        b = max(1, min(block, T))
        starts = np.arange(T - b + 1)
        means = np.empty((draws, len(names)))
        for d in range(draws):
            pick = np.concatenate([np.arange(s, s + b) for s in rng.choice(starts, size=int(np.ceil(T / b)))])[:T]
            means[d] = sums[pick].sum(axis=0) / n[pick].sum()
        point = sums.sum(axis=0) / n.sum()
        ref = names.index(reference)
        for j, m in enumerate(names):
            diff = means[:, j] - means[:, ref]
            rows.append({"horizon": h, "model": m, "cells": int(n.sum()), "origins": T, "mean loss": float(point[j]),
                         "std error": float(means[:, j].std(ddof=1)) if draws > 1 else np.nan,
                         "5%": float(np.quantile(means[:, j], 0.05)), "95%": float(np.quantile(means[:, j], 0.95)),
                         "difference": float(point[j] - point[ref]),
                         "difference 5%": float(np.quantile(diff, 0.05)), "difference 95%": float(np.quantile(diff, 0.95))})
    return {"losses": pd.DataFrame(rows)}


# -- joint tails of simulated draws -----------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class JointTailFrequencies:
    """How often simulated draws breach thresholds, one variable at a time and all together: see
    ``pymetrix.tail_evaluation``."""

    maturity: ClassVar[str] = "experimental"

    marginal: pd.DataFrame  # by variable: threshold, frequency, std error
    joint: float
    joint_se: float
    independent: float
    pairs: pd.DataFrame  # variable x variable: the frequency both breach
    draws: int
    side: str
    hits: pd.DataFrame | None = field(default=None, kw_only=True, repr=False)  # each draw's breaches, by draw ID
    weights: np.ndarray | None = field(default=None, kw_only=True, repr=False)  # the draws' weights (None: equal)
    failed: tuple[str, ...] = field(default=(), kw_only=True)  # IDs of draws left out because they failed
    valid_weight: float = field(default=1.0, kw_only=True)  # the weight the draws used had before scaling to one

    @property
    def draw_ids(self) -> tuple[str, ...]:
        """The IDs of the draws counted, in order."""
        return tuple(self.hits.index) if self.hits is not None else tuple(f"draw {i + 1}" for i in range(self.draws))

    @property
    def effective_draws(self) -> float:
        """The draws' effective number, 1 / sum(w^2) of the weights scaled to one: the standard errors' n."""
        if self.weights is None:
            return float(self.draws)
        return float(1.0 / np.sum(self.weights ** 2))

    @property
    def ratio(self) -> float:
        """The joint frequency over the product of the marginals: 1 under independence, above 1 when breaches cluster."""
        return self.joint / self.independent if self.independent > 0 else np.nan

    def to_frame(self, view: str = "marginal") -> pd.DataFrame:
        """``"marginal"``: each variable's threshold, frequency and standard error; ``"pairs"``: each pair's joint
        frequency; ``"hits"``: each draw's breaches by draw ID, with its weight."""
        if view == "marginal":
            return self.marginal.copy()
        if view == "pairs":
            return self.pairs.copy()
        if view == "hits":
            if self.hits is None:
                raise SpecificationError("these frequencies kept no draw-by-draw breaches")
            out = self.hits.copy()
            out["all"] = out.all(axis=1)
            out["weight"] = self.weights if self.weights is not None else 1.0 / max(self.draws, 1)
            return out
        raise SpecificationError(f"view is 'marginal', 'pairs' or 'hits', not {view!r}")

    def summary(self) -> Table:
        rows = [[float(r["threshold"]), float(r["frequency"]), float(r["std error"])] for _, r in self.marginal.iterrows()]
        notes = [f"{self.draws} draws; outcomes {'below' if self.side == 'below' else 'above'} their thresholds",
                 *([f"Draws weighted: effective number {self.effective_draws:.4g}, the standard errors' n"]
                   if self.weights is not None else []),
                 *([f"{len(self.failed)} failed draws left out ({', '.join(self.failed[:3])}"
                    f"{', ...' if len(self.failed) > 3 else ''}); the draws used weigh {self.valid_weight:.4g}"]
                   if self.failed else []),
                 f"All together: {self.joint:.4g} (std error {self.joint_se:.2g}); independent breaches would give "
                 f"{self.independent:.4g} (ratio {self.ratio:.3g})",
                 "Marginal tail probabilities alone do not give the joint one: it depends on how the variables move together"]
        return Table(["threshold", "frequency", "std error"], rows, index=list(self.marginal.index), title="Joint tail frequencies",
                     notes=notes)

    def __repr__(self) -> str:
        return f"<JointTailFrequencies: joint {self.joint:.4g}, independent {self.independent:.4g}, {self.draws} draws>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


@maturity("experimental")
@positional(2)
@api("pymetrix:joint_tail_frequencies", as_dataset=False)
def joint_tail_frequencies(draws: Any, thresholds: Mapping[str, float] | None = None, *,
                           levels: Mapping[str, float] | None = None, side: str = "below",
                           weights: Any = None) -> JointTailFrequencies:
    """Breach frequencies of simulated ``draws`` (a DataFrame, draws by variable; or a ``Paths`` at one period):
    each variable's, all together's, and each pair's, with the product of the marginals beside the joint one.
    ``thresholds``: ``{variable: value}``; or ``levels``: ``{variable: probability}``, the threshold then that
    variable's own quantile in the draws (identical margins give identical marginal frequencies). ``side``:
    ``"below"`` or ``"above"``. See ``pymetrix.tail_evaluation``.

    **Draw IDs and weights.** Each draw keeps its ID: a ``Paths``' ``draw_ids``, or the DataFrame's row labels (as
    text, each once). The draws are weighted by a ``Paths``' ``weights``, or ``weights`` (one per row, summing to
    one) for a DataFrame; the frequencies are weighted means of the breaches, the levels' thresholds weighted
    quantiles, and the standard errors use the effective number of draws, 1 / sum(w^2). A ``Paths``' failed draws
    are left out, named in ``failed``, and the weights of the rest scaled to one (``valid_weight``: the weight they
    had). ``to_frame("hits")`` gives each draw's breaches by ID, to pair with other results. Equal weights give the
    unweighted frequencies exactly."""
    from ._weighted import checked_weights, weighted_quantile
    from .paths import Paths

    failed: tuple[str, ...] = ()
    valid = 1.0
    if isinstance(draws, Paths):
        if len(draws.index) != 1:
            raise SpecificationError("give the draws at one period: paths.select(span=(period, period))")
        if weights is not None:
            raise SpecificationError("the paths carry their own weights: leave out weights=")
        failed, valid = draws.failed, draws.valid_weight
        ok = draws.select(status="ok") if failed else draws
        if not ok.draws:
            raise DataError("every draw failed: there is nothing to count")
        frame = pd.DataFrame({n: ok.frame(n).iloc[0].to_numpy() for n in ok.names}, index=pd.Index(ok.draw_ids, name="draw"))
        w = ok.weights
    else:
        frame = pd.DataFrame(draws).astype(float)
        ids = pd.Index([str(i) for i in frame.index], name="draw")
        if ids.has_duplicates:
            twice = sorted(set(ids[ids.duplicated()]))[:3]
            raise SpecificationError(f"each draw (row) has its own ID; {', '.join(twice)} repeat")
        frame.index = ids
        w = checked_weights(weights, len(frame))
    frame = frame.astype(float)
    if side not in ("below", "above"):
        raise SpecificationError(f"side is 'below' or 'above', not {side!r}")
    if (thresholds is None) == (levels is None):
        raise SpecificationError("give thresholds ({variable: value}) or levels ({variable: probability}), one of them")
    given = thresholds if thresholds is not None else levels
    unknown = [v for v in given if v not in frame.columns]
    if unknown:
        raise NotFoundError(f"no variable {unknown[0]!r} in the draws ({', '.join(map(str, frame.columns))})")
    names = list(given)
    if frame[names].isna().any().any():
        raise DataError("the draws have missing values")
    if levels is not None:
        cut = {v: float(weighted_quantile(frame[[v]].to_numpy(), float(p) if side == "below" else 1 - float(p), w)[0])
               for v, p in levels.items()}
    else:
        cut = {v: float(t) for v, t in thresholds.items()}
    hit = pd.DataFrame({v: (frame[v] < cut[v]) if side == "below" else (frame[v] > cut[v]) for v in names})
    n = len(frame)
    share = np.full(n, 1.0 / n) if w is None else w
    n_eff = float(n) if w is None else float(1.0 / np.sum(w ** 2))

    def mean(x: Any) -> float:
        return float(x.mean()) if w is None else float(share @ np.asarray(x, dtype=float))

    freq = pd.Series({v: mean(hit[v]) for v in names})
    marginal = pd.DataFrame({"threshold": pd.Series(cut), "frequency": freq, "std error": np.sqrt(freq * (1 - freq) / n_eff)})
    both = mean(hit.all(axis=1))
    pairs = pd.DataFrame({a: {b: mean(hit[a] & hit[b]) for b in names} for a in names})
    return JointTailFrequencies(marginal, float(both), float(np.sqrt(both * (1 - both) / n_eff)), float(np.prod(freq.to_numpy())),
                                pairs, n, side, hits=hit, weights=w, failed=failed, valid_weight=valid)
