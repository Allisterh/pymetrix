"""Scenarios for an at-risk model: the coefficients held, the conditions moved, the predictive distributions refitted
(phase 5 of docs/design/growth-at-risk.md).

    tight = gar.scenario(shift={"nfci": 1.0})                  # conditions one standard deviation tighter, at the latest period
    tight.risk()                                               # by horizon: median, at-risk quantile, shortfall, P(< 0), ...
    tight.change()                                             # the same less the baseline (the conditions as they are)
    tight.plot(4)                                              # the scenario's density over the baseline's
    imf = gar.scenario(scale={"price_of_risk": 0.5})           # the IMF tool's X(1 + s): the index half as large again
    path = gar.scenario(set={"nfci": round_fci})               # the value another model's path has at the period
    mix = gar.scenario(shift={"nfci": 1.0}, covariance="sample", draws=200)   # correlated shocks: a mixture
    s = gar.scenarios({"tight": {"shift": {"nfci": 1}}, "easy": {"shift": {"nfci": -1}}})   # a ScenarioSet
    s.impact(["lower at risk", "P(< 0)"]); s.plot_densities(4)

**The scenario.** At the conditioning ``period`` (the latest by default) each regressor x_j is replaced by
(``set`` or x_j) * (1 + ``scale``) + ``shift``: ``scale`` is the IMF growth-at-risk tool's shock to the partitions,
X(1 + s) (Prasad and others 2019), ``shift`` an additive move (a standard deviation of a standardized index, say) and
``set`` a value (a number, or a series, such as a path from a forecast round or another model, read at the period). A
value can differ by horizon ({horizon: value}). The quantile regressions' coefficients are held, so each horizon's
predicted quantiles move by the coefficients times the change, are put in order where they cross, and the model's
distribution is fitted to them again (``mode`` can hold its mode, as the IMF tool can). With nothing moved, the
scenario is the model's own prediction for the period.

**Correlated shocks.** With ``covariance`` (a matrix or frame over the regressors, standard deviations by name for
independent shocks, or "sample": the regressors' covariance over the periods predicted), ``draws`` shocks drawn from
N(0, covariance) are added to the scenario's conditions, each draw's quantiles are fitted as above, and the scenario's
distribution is their equal-weight mixture (``Mixture``): the uncertainty about where conditions will be, on top of the
uncertainty about growth given them.

**Measures** (``risk``) are the scenario distribution's: the median, the at-risk quantiles and the means beyond them,
the mean, and the probability below ``below`` (0 by default) and above ``above``; ``change`` gives each less the
baseline's. ``scenarios`` runs several at once into a ``ScenarioSet`` (with a scenario named "baseline", the conditions
as they are, added when none is given), whose ``impact``, ``deviations`` and policy brief read the measures by horizon,
and whose Densities view overlays the scenarios' distributions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .errors import NotFoundError, SpecificationError
from .output import Table
from .stats.predictive import Mixture, Predictive

if TYPE_CHECKING:
    from .figures import Figure
    from .quantile_risk import AtRisk
    from .scenario_sets import ScenarioSet

__all__ = ["ScenarioDensity", "parse_scenarios", "run_scenario", "run_scenarios"]

_CHANGES = ("set", "scale", "shift")


@dataclass(frozen=True, eq=False)
class ScenarioDensity:
    """An at-risk model's predictive distributions at one period under moved conditions, beside the baseline's: see
    ``pymetrix.risk_scenarios``."""

    name: str
    dependent: str
    period: Any
    horizons: tuple[int, ...]
    levels: tuple[float, ...]
    regressors: tuple[str, ...]
    conditions: pd.DataFrame  # horizon x regressor: the conditions the scenario sets (before any drawn shocks)
    baseline_conditions: pd.Series  # regressor: the conditions as they are at the period
    quantiles: pd.DataFrame  # horizon x level: the regressions' quantiles at the scenario's conditions (in order)
    predictives: dict[int, Any] = field(repr=False)  # horizon -> Predictive, or Mixture with drawn shocks
    baselines: dict[int, Any] = field(repr=False)  # horizon -> the model's own Predictive at the period
    changes: dict[str, dict[str, Any]] = field(default_factory=dict)  # "set"/"scale"/"shift" -> regressor -> value given
    tail: str = "lower"
    fit: str = "skewt"
    below: float | None = 0.0
    above: float | None = None
    draws: int = 0
    covariance: pd.DataFrame | None = field(default=None, repr=False)
    entity: Any = None
    provenance: Any = field(default=None, repr=False)
    _cache: dict[Any, Any] = field(default_factory=dict, repr=False)  # measures computed once (a ScenarioSet reads them often)

    stage = "forecast"

    # -- measures

    def _measures(self, dists: Mapping[int, Any], level: float) -> pd.DataFrame:
        key = ("measures", id(dists), float(level))
        if key not in self._cache:
            self._cache[key] = self._compute_measures(dists, level)
        return self._cache[key].copy()

    def _compute_measures(self, dists: Mapping[int, Any], level: float) -> pd.DataFrame:
        rows = {}
        for h in self.horizons:
            d = dists[h]
            row = {"median": float(d.quantile(0.5)), "lower at risk": float(d.quantile(level)),
                   "expected shortfall": float(d.shortfall(level)), "upper at risk": float(d.quantile(1 - level)),
                   "expected longrise": float(d.longrise(level)), "mean": float(d.moments()["mean"])}
            if self.below is not None:
                row[f"P(< {self.below:g})"] = float(d.cdf(self.below))
            if self.above is not None:
                row[f"P(> {self.above:g})"] = 1.0 - float(d.cdf(self.above))
            rows[h] = row
        out = pd.DataFrame.from_dict(rows, orient="index")
        out.index.name = "horizon"
        return out

    def risk(self, level: float = 0.05) -> pd.DataFrame:
        """By horizon, the scenario distribution's median, lower and upper at-risk quantiles (``level``, 1 - ``level``),
        expected shortfall and longrise, mean, and the probabilities below ``below`` and above ``above``."""
        return self._measures(self.predictives, level)

    def baseline_risk(self, level: float = 0.05) -> pd.DataFrame:
        """The same measures for the baseline: the model's distribution at the period, the conditions as they are."""
        return self._measures(self.baselines, level)

    def change(self, level: float = 0.05) -> pd.DataFrame:
        """Each measure in the scenario less the baseline's, by horizon."""
        return self.risk(level) - self.baseline_risk(level)

    def probability(self, below: float | None = None, above: float | None = None) -> pd.DataFrame:
        """By horizon, the scenario's and the baseline's probability below ``below`` and above ``above``."""
        if below is None and above is None:
            raise SpecificationError("give below=, above= or both: the thresholds whose probabilities are wanted")
        cols = {}
        for which, dists in (("scenario", self.predictives), ("baseline", self.baselines)):
            if below is not None:
                cols[f"P(< {below:g}), {which}"] = [float(dists[h].cdf(float(below))) for h in self.horizons]
            if above is not None:
                cols[f"P(> {above:g}), {which}"] = [1.0 - float(dists[h].cdf(float(above))) for h in self.horizons]
        return pd.DataFrame(cols, index=pd.Index(self.horizons, name="horizon"))

    @property
    def frame(self) -> pd.DataFrame:
        """A row per horizon: the scenario distribution's quantiles at the levels estimated (q0.05, ...), then its
        measures (``risk``): what a ``ScenarioSet`` compares."""
        if "frame" not in self._cache:
            qs = pd.DataFrame({f"q{q:g}": [float(self.predictives[h].quantile(q)) for h in self.horizons] for q in self.levels},
                              index=pd.Index(self.horizons, name="horizon"))
            self._cache["frame"] = pd.concat([qs, self.risk()], axis=1)
        return self._cache["frame"].copy()

    def predictive(self, horizon: int | None = None) -> Any:
        return self.predictives[self._h(horizon)]

    def _h(self, horizon: int | None) -> int:
        h = self.horizons[-1] if horizon is None else int(horizon)
        if h not in self.horizons:
            raise SpecificationError(f"horizon {h} is not in the scenario; horizons: {', '.join(map(str, self.horizons))}")
        return h

    def density(self, horizon: int | None = None, grid: Any = None) -> pd.DataFrame:
        """The scenario's and the baseline's densities at ``horizon`` (default: the longest) on ``grid`` (default: 400
        points covering both)."""
        h = self._h(horizon)
        s, b = self.predictives[h], self.baselines[h]
        if grid is None:
            lo = min(float(s.quantile(0.001)), float(b.quantile(0.001)))
            hi = max(float(s.quantile(0.999)), float(b.quantile(0.999)))
            pad = 0.1 * (hi - lo)
            grid = np.linspace(lo - pad, hi + pad, 400)
        x = np.asarray(grid, float)
        return pd.DataFrame({"baseline": np.asarray(b.pdf(x), float), self.name: np.asarray(s.pdf(x), float)},
                            index=pd.Index(x, name=self.dependent))

    # -- tables and figures

    def described(self) -> str:
        """The scenario's changes in words."""
        parts = []
        for kind in _CHANGES:
            for r, v in self.changes.get(kind, {}).items():
                text = _value_words(v)
                parts.append({"set": f"{r} set to {text}", "scale": f"{r} times (1 + {text})", "shift": f"{r} {_signed(v)}"}[kind])
        if self.draws:
            parts.append(f"{self.draws} draws of correlated shocks")
        return "; ".join(parts) or "the conditions as they are"

    def summary(self) -> Table:
        frame = self.risk()
        change = self.change()
        cols = [f"h={h}" for h in self.horizons]
        rows, index = [], []
        for c in frame.columns:
            rows.append([float(frame.loc[h, c]) for h in self.horizons])
            index.append(c)
        for c in frame.columns:
            rows.append([float(change.loc[h, c]) for h in self.horizons])
            index.append(f"{c}, less baseline")
        who = f" ({self.entity})" if self.entity is not None else ""
        notes = [f"At {self.period}{who}: {self.described()}. The quantile regressions' coefficients are held and "
                 f"{_FIT[self.fit]} refitted to the moved quantiles" + (", one per draw, pooled as an equal-weight mixture." if self.draws else ".")]
        moved = self.conditions.iloc[-1]
        notes.append("Conditions: " + ", ".join(f"{r} {self.baseline_conditions[r]:.3g} -> {moved[r]:.3g}" for r in self.regressors)
                     + (" (at the longest horizon)" if len(self.conditions) > 1 and not self.conditions.nunique().le(1).all() else "") + ".")
        return Table(cols, rows, index=index, index_name="", title=f"Scenario {self.name}: {self.dependent}{who}", notes=tuple(notes))

    def plot(self, horizon: int | None = None) -> Figure:
        """The scenario's density over the baseline's at ``horizon`` (default: the longest), with each one's at-risk
        quantile marked (dashed: the baseline's; dotted: the scenario's)."""
        from .figures import Figure, Line, Panel, Rule

        h = self._h(horizon)
        d = self.density(h)
        level = 0.05
        upper = self.tail == "upper"
        marks = [Rule(float(dist.quantile(1 - level if upper else level)), style=style, vertical=True)
                 for style, dist in (("--", self.baselines[h]), (":", self.predictives[h]))]
        return Figure((Panel((Line(d["baseline"], "baseline"), Line(d[self.name], self.name), *marks),
                             title=f"{self.dependent}, {h} periods ahead of {self.period}: {self.described()}",
                             xlabel=self.dependent),))

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.frame

    def __repr__(self) -> str:
        who = f", {self.entity}" if self.entity is not None else ""
        return f"<ScenarioDensity {self.name}: {self.dependent}{who} at {self.period}, horizons {self.horizons}; {self.described()}>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


_FIT = {"skewt": "the skewed t", "skewnormal": "the skew normal", "normal": "the normal", "interpolated": "the interpolated distribution"}


def _signed(v: Any) -> str:
    if isinstance(v, Mapping):
        return "moved by " + _value_words(v)
    if isinstance(v, (pd.Series, pd.DataFrame)) or hasattr(v, "frame"):
        return "moved by a path"
    return f"{float(v):+g}"


def _value_words(v: Any) -> str:
    if isinstance(v, Mapping):
        return ", ".join(f"{_value_words(x)} at h={h}" for h, x in v.items())
    if isinstance(v, (pd.Series, pd.DataFrame)) or hasattr(v, "frame"):
        return "a path's value"
    return f"{float(v):g}"


def parse_scenarios(text: str) -> dict[str, dict[str, dict[str, float]]]:
    """The At-risk scenarios dialog's text, scenarios separated by semicolons, each "name: change, change": a change is
    "x + 1" or "x - 1" (shift), "x * 1.5" (multiplied by 1.5: the IMF tool's scale s = 0.5) or "x = 2" (set)."""
    import re

    out: dict[str, dict[str, dict[str, float]]] = {}
    for part in [p.strip() for p in str(text).split(";") if p.strip()]:
        if ":" not in part:
            raise SpecificationError(f"each scenario is 'name: change, change', e.g. 'tight: nfci + 1'; got {part!r}")
        name, body = (t.strip() for t in part.split(":", 1))
        if not name:
            raise SpecificationError(f"a scenario has no name: {part!r}")
        if name in out:
            raise SpecificationError(f"two scenarios are named {name!r}")
        spec: dict[str, dict[str, float]] = {}
        for change in [c.strip() for c in body.split(",") if c.strip()]:
            m = re.fullmatch(r"(.+?)\s*([-+*=])\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", change)
            if m is None:
                raise SpecificationError(f"in {name!r}, {change!r} is not 'x + 1', 'x - 1', 'x * 1.5' or 'x = 2'")
            reg, op, value = m.group(1).strip(), m.group(2), float(m.group(3))
            kind, v = {"+": ("shift", value), "-": ("shift", -value), "*": ("scale", value - 1.0), "=": ("set", value)}[op]
            if reg in spec.get(kind, {}):
                raise SpecificationError(f"in {name!r}, {reg} is {kind} twice")
            spec.setdefault(kind, {})[reg] = v
        out[name] = spec
    if not out:
        raise SpecificationError("give at least one scenario, e.g. 'tight: nfci + 1'")
    return out


# --- building a scenario --------------------------------------------------------------------------------------------


def _key(model: AtRisk, name: str) -> str:
    """The regressor a change names (as given to at_risk, or its safe name x0, x1, ...)."""
    from .quantile_risk import _safe_names

    if name in model.regressors:
        return name
    safe = dict(zip(_safe_names(model.regressors), model.regressors))
    if name in safe:
        return safe[name]
    raise NotFoundError(f"the scenario moves {name!r}, which is not a regressor; the regressors are {', '.join(model.regressors)}")


def _value_at(value: Any, regressor: str, period: Any, h: int, what: str) -> float | None:
    """A change's value at horizon h: a number, {horizon: number} (None where a horizon is not given), or a series (or
    a dataset or solution with the regressor's column) read at the period."""
    if isinstance(value, Mapping):
        found = {int(k): v for k, v in value.items()}
        return None if h not in found else _value_at(found[h], regressor, period, h, what)
    if hasattr(value, "frame") and not isinstance(value, pd.DataFrame):
        frame = value.solved().frame if hasattr(value, "solved") else value.frame
        if regressor not in frame.columns:
            raise NotFoundError(f"{what} for {regressor} is a dataset without a column {regressor!r}")
        value = frame[regressor]
    if isinstance(value, pd.DataFrame):
        if regressor not in value.columns:
            raise NotFoundError(f"{what} for {regressor} is a frame without a column {regressor!r}")
        value = value[regressor]
    if isinstance(value, pd.Series):
        idx = value.index
        key = pd.Period(str(period), freq=idx.freq) if isinstance(idx, pd.PeriodIndex) else period
        if key not in idx or pd.isna(value.loc[key]):
            raise SpecificationError(f"{what} for {regressor} has no value at {period}")
        return float(value.loc[key])
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise SpecificationError(f"{what} for {regressor} is a number, {{horizon: number}} or a series; got {value!r}") from None
    if not np.isfinite(out):
        raise SpecificationError(f"{what} for {regressor} is not a finite number")
    return out


def _covariance(model: AtRisk, covariance: Any) -> pd.DataFrame:
    names = list(model.regressors)
    if isinstance(covariance, str):
        if covariance != "sample":
            raise SpecificationError(f"covariance is 'sample', standard deviations by regressor, or a matrix; got {covariance!r}")
        X = model.design.to_numpy(float)
        cov = np.atleast_2d(np.cov(X, rowvar=False, ddof=1))
        return pd.DataFrame(cov, index=names, columns=names)
    if isinstance(covariance, pd.DataFrame):
        renamed = covariance.rename(index=lambda n: _key(model, str(n)), columns=lambda n: _key(model, str(n)))
        cov = renamed.reindex(index=names, columns=names).fillna(0.0)
    elif isinstance(covariance, Mapping):
        sd = {_key(model, str(k)): float(v) for k, v in covariance.items()}
        cov = pd.DataFrame(np.diag([sd.get(n, 0.0) ** 2 for n in names]), index=names, columns=names)
    else:
        arr = np.atleast_2d(np.asarray(covariance, float))
        if arr.shape != (len(names), len(names)):
            raise SpecificationError(f"the covariance is {len(names)} by {len(names)}, over {', '.join(names)}; got a {arr.shape} array")
        cov = pd.DataFrame(arr, index=names, columns=names)
    arr = cov.to_numpy(float)
    if not np.allclose(arr, arr.T) or np.linalg.eigvalsh((arr + arr.T) / 2).min() < -1e-10 * max(1.0, float(np.abs(arr).max())):
        raise SpecificationError("the covariance is symmetric and positive semi-definite")
    return cov


def run_scenario(model: AtRisk, name: str = "scenario", shift: Mapping[str, Any] | None = None, scale: Mapping[str, Any] | None = None,
                 set: Mapping[str, Any] | None = None, period: Any = None, horizons: Sequence[int] | None = None,  # noqa: A002 - Scenario's word
                 mode: Any = None, draws: int | None = None, covariance: Any = None, seed: int = 0, below: float | None = 0.0,
                 above: float | None = None) -> ScenarioDensity:
    """``AtRisk.scenario`` for a time series or one entity of a panel (see the module docstring)."""
    from ._random import generator
    from .quantile_risk import _FIT_WORDS

    if model.entities:
        raise SpecificationError("a scenario is one entity's: give entity=")
    if model.design is None:
        raise SpecificationError("this result has no regressor values (it predates scenarios): estimate it again")
    hs = model.horizons if horizons is None else tuple(dict.fromkeys(int(h) for h in horizons))
    for h in hs:
        model._h(h)
    design = model.design
    p = model._period(design, period)
    base = design.loc[p].astype(float)
    base.index = list(model.regressors)
    changes: dict[str, dict[str, Any]] = {}
    for kind, given in (("set", set), ("scale", scale), ("shift", shift)):
        if given is None:
            continue
        if not isinstance(given, Mapping):
            raise SpecificationError(f"{kind} is a mapping of regressor to value, e.g. {{'{model.regressors[0]}': 1.0}}")
        changes[kind] = {_key(model, str(k)): v for k, v in given.items()}
    rows = {}
    for h in hs:
        x = base.copy()
        for kind in _CHANGES:
            for r, v in changes.get(kind, {}).items():
                value = _value_at(v, r, p, h, kind)
                if value is None:
                    continue
                x[r] = value if kind == "set" else x[r] * (1 + value) if kind == "scale" else x[r] + value
        rows[h] = x
    conditions = pd.DataFrame(rows).T
    conditions.index.name = "horizon"
    cov = None
    if covariance is not None:
        cov = _covariance(model, covariance)
        draws = 200 if draws is None else int(draws)
        if draws < 2:
            raise SpecificationError("draws is at least 2 for correlated shocks")
    elif draws:
        raise SpecificationError("draws are of correlated shocks: give covariance= (a matrix, standard deviations, or 'sample')")
    draws = int(draws or 0)
    if mode is not None and model.fit == "interpolated":
        raise SpecificationError("a mode can be held for the skewed t, the skew normal and the normal, not the interpolated fit")
    modes = {}
    if mode is not None:
        modes = {int(k): float(v) for k, v in mode.items()} if isinstance(mode, Mapping) else {h: float(mode) for h in hs}
    idx = [model.levels.index(m) for m in model.matched]
    k = len(model.regressors)
    shocks = None
    if draws:
        arr = cov.to_numpy(float)
        shocks = generator(seed).multivariate_normal(np.zeros(k), arr, size=draws, method="eigh")
    quantiles, predictives, baselines = {}, {}, {}
    for h in hs:
        fits = [model.fits[(h, q)] for q in model.levels]
        if model.entity_name is not None:
            B = np.array([np.asarray(f.params.values, float)[:k] for f in fits])
            a = np.array([float(f.effects[model.entity_name]) for f in fits])
        else:
            full = np.array([np.asarray(f.params.values, float) for f in fits])
            a, B = full[:, 0], full[:, 1:k + 1]
        xh = conditions.loc[h, list(model.regressors)].to_numpy(float)
        point = np.sort(a + B @ xh)
        quantiles[h] = point
        i = int(model.predicted[h].index.get_loc(p))
        baselines[h] = model._predictive_row(h, i)
        unchanged = np.array_equal(xh, base.to_numpy(float)) and h not in modes
        if unchanged:
            centre = baselines[h]
        elif model.fit == "interpolated":
            centre = Predictive("interpolated", (), model.levels, tuple(point))
        else:
            start = baselines[h].params
            centre = Predictive.fit(model.matched, point[idx], model.fit, start=start, mode=modes.get(h))
        if shocks is None:
            predictives[h] = centre
            continue
        comps = []
        start = centre.params if model.fit != "interpolated" else None
        for e in shocks:
            qd = np.sort(a + B @ (xh + e))
            comps.append(Predictive("interpolated", (), model.levels, tuple(qd)) if model.fit == "interpolated"
                         else Predictive.fit(model.matched, qd[idx], model.fit, start=start, mode=modes.get(h)))
        predictives[h] = Mixture(tuple(comps))
    qframe = pd.DataFrame([quantiles[h] for h in hs], index=pd.Index(hs, name="horizon"), columns=list(model.levels))
    prov = None
    if model.provenance is not None:
        from ._capture import derived_provenance

        method = {"type": "at-risk scenario: conditions moved, coefficients held, distribution refitted",
                  "period": str(p), "changes": {kk: {r: _value_words(v) for r, v in vv.items()} for kk, vv in changes.items()},
                  "distribution": _FIT_WORDS[model.fit]}
        if draws:
            method["correlated shocks"] = {"draws": draws, "seed": seed, "pooled": "equal-weight mixture",
                                           "covariance": "the regressors' sample covariance" if isinstance(covariance, str) else "given"}
        if modes:
            method["modes held"] = modes
        prov = derived_provenance(model.provenance, scenario=method)
    return ScenarioDensity(name, model.dependent, p, hs, model.levels, model.regressors, conditions, base, qframe, predictives,
                           baselines, changes, model.tail, model.fit, below, above, draws, cov, model.entity_name, prov)


def run_scenarios(model: AtRisk, specs: Mapping[str, Mapping[str, Any]], baseline: str | None = None, **common: Any) -> ScenarioSet:
    """``AtRisk.scenarios``: each named scenario (a mapping of ``scenario``'s arguments) run with ``common`` arguments
    under its own, into a ``ScenarioSet`` with the distributions (a scenario named "baseline", nothing moved, added when
    none is given)."""
    from .scenario_sets import ScenarioSet, _scenarios_provenance

    if not isinstance(specs, Mapping) or not specs:
        raise SpecificationError("give the scenarios as a mapping of name to changes, e.g. {'tight': {'shift': {'nfci': 1.0}}}")
    allowed = {"shift", "scale", "set", "period", "horizons", "mode", "draws", "covariance", "seed", "below", "above"}
    items = dict(specs)
    if baseline is None and "baseline" not in items:
        items = {"baseline": {}, **items}
    results, errors = {}, {}
    for name, spec in items.items():
        spec = dict(spec or {})
        stray = sorted(set(spec) - allowed)
        if stray:
            raise SpecificationError(f"scenario {name!r} has {', '.join(stray)}; a scenario takes {', '.join(sorted(allowed))}")
        results[str(name)] = run_scenario(model, str(name), **{**common, **spec})
        errors[str(name)] = None
    first = next(iter(results.values()))
    out = ScenarioSet(results, errors, baseline=baseline or "", densities={n: dict(r.predictives) for n, r in results.items()})
    shown = ("lower at risk", "expected shortfall", "median") if first.tail != "upper" else ("upper at risk", "expected longrise", "median")
    out = replace(out, shown=shown)
    return replace(out, provenance=_scenarios_provenance(out, model.provenance))
