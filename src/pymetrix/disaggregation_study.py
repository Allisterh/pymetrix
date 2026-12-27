"""How good is a disaggregation, and what does it do to the regressions run on it?

    study = pseudo_disaggregation(quarterly, [TemporalDisaggregation("y ~ c + i"),
                                              TemporalDisaggregation("y ~ c", method="fernandez"),
                                              TemporalDisaggregation("y ~ c", method="denton")],
                                  scenarios=[Scarcity(), Scarcity(years=10), Scarcity(noise=0.02, name="noisy c")],
                                  replications=20, seed=1)
    study.summary()                        # level and growth errors, correlation, volatility, coverage, by method
    study.compare("growth_rmse")           # each method against the first, by scenario
    study.recovery("y ~ g")                # a regression on the reconstructions against the same one on the truth
    indicator_overlap("y ~ c", data)       # does the regression recover the interpolation's own indicator?
    fit.draws(500, parameters=True).propagate("y ~ c + i", quarterly)   # an estimate across simulated histories

**Pseudo-disaggregation** (brief section 12): start from a series observed at the high frequency, aggregate it to
the low frequency (``to``, by the conversion the methods use), withhold the high-frequency values from every method,
reconstruct them, and compare. ``Scarcity`` scenarios vary what the methods are given: fewer years (``years``),
indicators measured with error (``noise``, a standard deviation relative to each indicator, drawn afresh in each
replication) and the last low-frequency values withheld (``withhold``, so those periods are extrapolated: their
errors are forecast errors, and the change once the values are known is the revision). The statistics
(``disaggregation_metrics``): level and growth RMSE and MAE, bias, the correlation and volatility ratio of growth
rates, autocorrelation and cross-correlation distortion, turning points, spectral distortion, the benchmarks' largest
gap, interval coverage and interval score, and the extrapolated periods' errors. Diagnostics that need a long sample
(autocorrelations, spectra, turning points) are left blank on a short one, with a note saying why. Annual fit is not
quarterly accuracy: methods are judged on the withheld high-frequency values only.

**Interpolation-induced relationships** (brief section 13): a reconstructed series carries its indicators with it,
so a regression of reconstructed GDP on an indicator used to build it partly recovers the interpolation, not
behaviour. ``FittedDisaggregation.to_dataset`` and ``Reconciliation.to_dataset`` record what each series was built
from (``Variable.extra["disaggregation"]`` and ``["reconciliation"]``); ``indicator_overlap`` compares that record
with a model's regressors and lists direct, lagged and transformed overlap, indicators shared by the dependent
variable and a regressor, dependence through accounting constraints and through common inputs (a factor, a derived
series). ``Equation.fit`` runs the same check and puts what it finds in the fit's ``provenance.warnings`` (so in its
summary): a caution about possible circularity, not a verdict that the regression is invalid.

**Across simulated histories** (brief section 11.4): ``Paths.propagate`` estimates a model on each drawn history and
reports the estimates' spread between draws next to their own standard errors. Rubin's combining rules are applied
only when the draws include the disaggregation's parameters and every analysis variable was an indicator of the
imputation model; otherwise the result is labelled a sensitivity analysis and no combined standard error is given.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
import pandas as pd

from ._api import api
from .errors import NotFoundError, NotSupportedError, PyMetrixError, SpecificationError
from .output import Table
from ._maturity import maturity
from ._positional import positional

if TYPE_CHECKING:
    from .data import Dataset
    from .paths import Paths

__all__ = ["METRICS", "DisaggregationStudy", "OverlapFinding", "PathSensitivity", "Scarcity", "disaggregation_metrics",
           "indicator_overlap", "overlap_findings", "pseudo_disaggregation"]

OVERLAP_WARNING = "IndicatorOverlapWarning"

# ---------------------------------------------------------------------------------------------------------------------
# indicator overlap


class OverlapFinding(NamedTuple):
    """One way a model's dependent variable and a regressor may share how they were built. ``kind``: ``direct``,
    ``lagged``, ``transformed``, ``shared indicator``, ``accounting`` or ``common input``."""

    kind: str
    series: str  # the model's series that carries the record (the dependent variable, or a regressor)
    regressor: str  # the model's term involved
    through: str  # the indicator, constraint or input they share
    detail: str


KINDS = ("direct", "lagged", "transformed", "shared indicator", "accounting", "common input")


def _equation(model: Any) -> Any:
    from .estimation.equation import Equation

    if isinstance(model, Equation):
        return model
    if isinstance(model, str):
        return Equation(model)
    eq = getattr(model, "equation", None)
    if isinstance(eq, Equation):
        return eq
    raise SpecificationError(f"indicator overlap reads a single-equation model (an Equation, a formula or its fit), not {type(model).__name__}")


def _record(data: Dataset, name: str, key: str) -> Mapping[str, Any] | None:
    v = data.variables.get(name) if name in data.names else None
    extra = getattr(v, "extra", None) or {}
    out = extra.get(key) if isinstance(extra, Mapping) else None
    return out if isinstance(out, Mapping) else None


def _direct_inputs(data: Dataset, name: str) -> set[str]:
    """The series ``name`` is computed from, as its metadata says: a recipe's inputs, ``extra["inputs"]`` (a factor's
    series, say) or the expression in ``derived_from``."""
    v = data.variables.get(name) if name in data.names else None
    if v is None:
        return set()
    out: set[str] = set()
    recipe = getattr(v, "recipe", None)
    if recipe is not None:
        try:
            out |= set(recipe.inputs(data))
        except Exception:  # noqa: BLE001 - a recipe that cannot say: nothing to add
            pass
    extra = v.extra if isinstance(v.extra, Mapping) else {}
    if isinstance(extra.get("inputs"), (list, tuple)):
        out |= {str(i) for i in extra["inputs"]}
    if not out and isinstance(v.derived_from, str):
        from .expr import parse_expression

        try:
            out |= set(parse_expression(v.derived_from).variables())
        except Exception:  # noqa: BLE001 - a description, not an expression
            pass
    out.discard(name)
    return out


def _upstream(data: Dataset, name: str, depth: int = 6) -> set[str]:
    """Every series ``name`` is computed from, through derived series, factors and so on (not itself)."""
    seen: set[str] = set()
    frontier = {name}
    for _ in range(depth):
        nxt: set[str] = set()
        for n in frontier:
            nxt |= _direct_inputs(data, n) - seen - {name}
        if not nxt:
            break
        seen |= nxt
        frontier = nxt
    return seen


def _terms(eq: Any) -> list[tuple[str, dict[str, set[int]], bool]]:
    """Each regressor term: its label, the series it reads with their lags, and whether it transforms them."""
    from .expr.nodes import Name

    out = []
    for t in eq.terms:
        lags: dict[str, set[int]] = {}
        for r in t.expr.refs():
            lags.setdefault(r.id, set()).add(-r.lag)
        out.append((t.label, lags, not isinstance(t.expr, Name)))
    return out


def _against(data: Dataset, carrier: str, other: str, term: str, lags: set[int], transformed: bool,
             record: Mapping[str, Any], role: str) -> list[OverlapFinding]:
    """How ``other`` (read by ``term``) relates to the indicators in ``carrier``'s disaggregation record."""
    out: list[OverlapFinding] = []
    method = record.get("method", "disaggregation")
    used = [t for t in record.get("terms", []) if other in t.get("series", [])]
    if used:
        same_lag = any(set(t.get("lags", [])) & lags for t in used)
        same_term = any(t.get("term") == term for t in used)
        plain = not transformed and not any(t.get("transformed") for t in used)
        built = ", ".join(t["term"] for t in used)
        if same_term or (plain and same_lag):
            kind = "direct"
            text = f"{carrier} was built from {built} ({method}), and {term} is a regressor {role}"
        elif plain:
            kind = "lagged"
            text = f"{carrier} was built from {built} ({method}); {term} is the same indicator at another lag"
        else:
            kind = "transformed"
            text = f"{carrier} was built from {built} ({method}); {term} transforms the same series"
        out.append(OverlapFinding(kind, carrier, term, other, text))
        return out
    indicators = [str(i) for i in record.get("indicators", [])]
    up_other = _upstream(data, other)
    hit = [i for i in indicators if i in up_other]
    if hit:
        out.append(OverlapFinding("transformed", carrier, term, ", ".join(hit),
                                  f"{carrier} was built from {', '.join(hit)} ({method}); {other} is computed from it"))
        return out
    common = sorted({u for i in indicators for u in (_upstream(data, i) & ({other} | up_other))})
    if common:
        via = [i for i in indicators if _upstream(data, i) & ({other} | up_other)]
        out.append(OverlapFinding("common input", carrier, term, ", ".join(common),
                                  f"{carrier} was built from {', '.join(via)}, computed from {', '.join(common)}, "
                                  f"which {term} also reads"))
        return out
    other_record = _record(data, other, "disaggregation")
    if other_record is not None:
        shared = sorted(set(indicators) & {str(i) for i in other_record.get("indicators", [])})
        if shared:
            out.append(OverlapFinding("shared indicator", carrier, term, ", ".join(shared),
                                      f"{carrier} and {other} were both built from {', '.join(shared)}"))
    return out


def overlap_findings(model: Any, data: Dataset) -> list[OverlapFinding]:
    """The indicator overlaps between ``model``'s dependent variable and its regressors in ``data`` (see
    ``indicator_overlap``), as ``OverlapFinding``s; empty when nothing is shared or nothing was reconstructed."""
    eq = _equation(model)
    lhs = sorted(eq.lhs.variables()) if eq.lhs is not None else []
    terms = _terms(eq)
    out: list[OverlapFinding] = []
    seen: set[tuple[str, str, str, str]] = set()

    def add(found: list[OverlapFinding]) -> None:
        for f in found:
            key = (f.kind, f.series, f.regressor, f.through)
            if key not in seen:
                seen.add(key)
                out.append(f)

    for dep in lhs:
        dep_record = _record(data, dep, "disaggregation")
        dep_rec = _record(data, dep, "reconciliation")
        for label, lags, transformed in terms:
            for other, other_lags in lags.items():
                if other == dep:
                    continue  # the dependent variable's own lags
                if dep_record is not None:
                    add(_against(data, dep, other, label, other_lags, transformed, dep_record, f"of {dep}"))
                other_record = _record(data, other, "disaggregation")
                if other_record is not None and dep in {str(i) for i in other_record.get("indicators", [])}:
                    add([OverlapFinding("direct", other, label, dep,
                                        f"{other} was built from {dep} ({other_record.get('method', 'disaggregation')}) and "
                                        f"explains it here")])
                if dep_rec is not None:
                    linked = [str(n) for n in dep_rec.get("linked", [])]
                    if other in linked:
                        add([OverlapFinding("accounting", dep, label, other,
                                            f"{dep} was reconciled with {other} ({', '.join(dep_rec.get('constraints', [])) or 'a constraint'})")])
                    else:
                        for w in linked:
                            rec = _record(data, w, "disaggregation")
                            if rec is not None and other in {str(i) for i in rec.get("indicators", [])}:
                                add([OverlapFinding("accounting", dep, label, w,
                                                    f"{dep} was reconciled with {w}, which was built from {other}")])
    order = {k: i for i, k in enumerate(KINDS)}
    return sorted(out, key=lambda f: (order.get(f.kind, 99), f.series, f.regressor))


def overlap_warnings(model: Any, data: Dataset, limit: int = 6) -> tuple[str, ...]:
    """``overlap_findings`` as provenance warnings ("IndicatorOverlapWarning: ..."), at most ``limit`` and a count of
    the rest. Quick when no series of the model has a record: nothing is looked up."""
    eq = _equation(model)
    names = set(eq.lhs.variables()) if eq.lhs is not None else set()
    for t in eq.terms:
        names |= set(t.expr.variables())
    if not any(_record(data, n, "disaggregation") is not None or _record(data, n, "reconciliation") is not None for n in names):
        return ()
    found = overlap_findings(eq, data)
    if not found:
        return ()
    lines = [f"{OVERLAP_WARNING}: {f.kind} overlap: {f.detail}; the estimate may partly recover the construction, "
             "not behaviour (indicator_overlap)" for f in found[:limit]]
    if len(found) > limit:
        lines.append(f"{OVERLAP_WARNING}: {len(found) - limit} more overlap(s) (indicator_overlap lists them)")
    return tuple(lines)


@maturity("beta")
@api("pymetrix:indicator_overlap")
def indicator_overlap(model: Any, data: Dataset) -> Table:
    """Whether ``model``'s regressors share how its series were built: a row per overlap between the dependent
    variable (or a regressor) reconstructed by temporal disaggregation or reconciliation and the regressors.

    ``model``: an ``Equation``, a formula or a fitted equation; ``data``: the dataset the model is (or would be)
    estimated on, whose series carry the records ``FittedDisaggregation.to_dataset`` and
    ``Reconciliation.to_dataset`` write. Kinds: ``direct`` (an indicator of the dependent variable is a regressor,
    at a lag it was used at; or a regressor was built from the dependent variable), ``lagged`` (the same indicator at
    another lag), ``transformed`` (a transformation of an indicator, in the formula or as a derived series),
    ``shared indicator`` (the dependent variable and a regressor were both built from it), ``accounting`` (the
    dependent variable was reconciled with the regressor, or with a series built from it) and ``common input``
    (an indicator and the regressor are computed from the same series: a factor, a derived series).

    Each row is possible circularity to look at, not proof that the regression is invalid: an indicator may be in
    the model for good reason. To see how much it matters, compare the estimate across methods and indicator sets
    (``pseudo_disaggregation(...).recovery``, ``Paths.propagate``) or estimate at the low frequency."""
    found = overlap_findings(model, data)
    eq = _equation(model)
    rows = [[f.kind, f.series, f.regressor, f.through, f.detail] for f in found]
    notes = [("No overlap: no series of the model was reconstructed from its regressors (as the data's metadata records)"
              if not found else f"{len(found)} overlap(s): possible circularity, not proof that the regression is invalid"),
             "Read from Variable.extra['disaggregation'] and ['reconciliation'] (FittedDisaggregation.to_dataset, "
             "Reconciliation.to_dataset); a series reconstructed elsewhere carries no record"]
    return Table(["kind", "series", "regressor", "through", "detail"], rows, index=[str(i + 1) for i in range(len(rows))],
                 index_name="overlap", title=f"Indicator overlap: {eq.text}", notes=notes)


# ---------------------------------------------------------------------------------------------------------------------
# metrics

METRICS = ("level_rmse", "level_mae", "level_bias", "growth_rmse", "growth_mae", "growth_bias", "growth_correlation",
           "volatility_ratio", "acf_distortion", "ccf_distortion", "direction_agreement", "turning_points_matched",
           "spectral_distortion", "within_year_power_ratio", "benchmark_gap", "coverage", "interval_score",
           "extrapolated_level_rmse", "extrapolated_growth_rmse", "revision_rmse")

MIN_ACF = 20  # growth rates needed for autocorrelations (Box and Jenkins's rule of thumb: n/4 lags of at least 50 is safer)
MIN_SPECTRUM = 40  # growth rates needed for a periodogram worth comparing
MIN_TURNS = 4  # turning points in the actual series needed to score them


def _growth(values: np.ndarray, log: bool | None = None) -> tuple[np.ndarray, str]:
    """Growth rates: 100 x log differences when ``log`` (None: when the series is positive), else first differences.
    Series compared with each other take one rule, so their rates are in the same units."""
    if (np.all(values > 0) if log is None else log):
        return 100 * np.diff(np.log(values)), "100 x log difference"
    return np.diff(values), "first difference (the series is not positive)"


def _acf(x: np.ndarray, lags: int) -> np.ndarray:
    x = x - x.mean()
    d = float(x @ x)
    return np.array([float(x[k:] @ x[:-k]) / d for k in range(1, lags + 1)]) if d > 0 else np.full(lags, np.nan)


def _ccf(x: np.ndarray, z: np.ndarray, lags: int) -> np.ndarray:
    x, z = (x - x.mean()) / (x.std() or np.nan), (z - z.mean()) / (z.std() or np.nan)
    n = len(x)
    return np.array([float(np.mean(x[max(k, 0) : n + min(k, 0)] * z[max(-k, 0) : n - max(k, 0)])) for k in range(-lags, lags + 1)])


def _turns(g: np.ndarray) -> np.ndarray:
    """Where the direction changes: periods whose growth has the other sign from the period before."""
    s = np.sign(g)
    return np.flatnonzero((s[1:] * s[:-1]) < 0) + 1


@maturity("beta")
def disaggregation_metrics(estimate: Any, actual: Any, *, status: Any = None, intervals: pd.DataFrame | None = None,
                           C: np.ndarray | None = None, low: np.ndarray | None = None, indicator: Any = None,
                           season: int = 4, revision: Any = None) -> tuple[pd.Series, list[str]]:
    """How far ``estimate`` is from ``actual`` (two series on the same periods), as a Series of ``METRICS`` and the
    notes on what could not be computed. Growth rates are 100 x log differences (first differences when a series is
    not positive). ``status``: each period's status (``FittedDisaggregation.status``): the ``extrapolated_`` errors
    are over its ``extrapolated`` periods. ``intervals``: ``lower`` and ``upper`` (``FittedDisaggregation.intervals``),
    for ``coverage`` and the mean interval score (Gneiting and Raftery 2007; its coverage in ``attrs``).
    ``C`` and ``low``: the benchmarks the estimate should meet. ``indicator``: a series for cross-correlation
    distortion. ``season``: high-frequency periods per low-frequency one (within-year power is at frequencies above
    1/season). ``revision``: the estimate made once the withheld values are known, for ``revision_rmse``."""
    est = pd.Series(estimate).astype(float)
    act = pd.Series(actual).astype(float).reindex(est.index)
    ok = np.isfinite(act.to_numpy()) & np.isfinite(est.to_numpy())
    e, a = est.to_numpy()[ok], act.to_numpy()[ok]
    out = dict.fromkeys(METRICS, np.nan)
    notes: list[str] = []
    if len(e) < 3:
        notes.append("fewer than three periods with actual values: nothing is scored")
        return pd.Series(out, dtype=float), notes
    err = e - a
    out.update(level_rmse=float(np.sqrt(np.mean(err ** 2))), level_mae=float(np.mean(np.abs(err))), level_bias=float(err.mean()))
    contiguous = bool(ok.all())
    log = bool(np.all(e > 0) and np.all(a > 0))  # one rule for both, or their growth rates are in different units
    ge, how = _growth(e, log)
    ga, _ = _growth(a, log)
    if not contiguous:
        notes.append("the actual series has gaps: growth statistics use the periods with values as consecutive")
    gerr = ge - ga
    out.update(growth_rmse=float(np.sqrt(np.mean(gerr ** 2))), growth_mae=float(np.mean(np.abs(gerr))), growth_bias=float(gerr.mean()))
    if np.std(ge) > 0 and np.std(ga) > 0:
        out["growth_correlation"] = float(np.corrcoef(ge, ga)[0, 1])
        out["volatility_ratio"] = float(np.std(ge, ddof=1) / np.std(ga, ddof=1))
    n = len(ga)
    lags = max(1, min(season, n // 4))
    if n >= MIN_ACF:
        out["acf_distortion"] = float(np.mean(np.abs(_acf(ge, lags) - _acf(ga, lags))))
        if indicator is not None:
            z = pd.Series(indicator).astype(float).reindex(est.index).to_numpy()[ok]
            if np.all(np.isfinite(z)):
                gz, _ = _growth(z)
                out["ccf_distortion"] = float(np.max(np.abs(_ccf(ge, gz, lags) - _ccf(ga, gz, lags))))
    else:
        notes.append(f"{n} growth rates: autocorrelation and cross-correlation distortion need {MIN_ACF} or more")
    out["direction_agreement"] = float(np.mean(np.sign(ge) == np.sign(ga)))
    turns_a, turns_e = _turns(ga), _turns(ge)
    if len(turns_a) >= MIN_TURNS:
        out["turning_points_matched"] = float(np.mean([np.any(np.abs(turns_e - t) <= 1) for t in turns_a]))
    else:
        notes.append(f"{len(turns_a)} turning points in the actual growth rates: matching them needs {MIN_TURNS} or more")
    if n >= MIN_SPECTRUM:
        pe = np.abs(np.fft.rfft(ge - ge.mean())) ** 2
        pa = np.abs(np.fft.rfft(ga - ga.mean())) ** 2
        freq = np.fft.rfftfreq(n)
        out["spectral_distortion"] = float(np.sum(np.abs(pe[1:] - pa[1:])) / np.sum(pa[1:]))
        high = freq > 1.0 / season
        if pa[high].sum() > 0:
            out["within_year_power_ratio"] = float((pe[high].sum() / pe[1:].sum()) / (pa[high].sum() / pa[1:].sum()))
    else:
        notes.append(f"{n} growth rates: spectral distortion needs {MIN_SPECTRUM} or more")
    if C is not None and low is not None and len(low):
        out["benchmark_gap"] = float(np.max(np.abs(C @ est.to_numpy()[: C.shape[1]] - np.asarray(low, float))))
    if intervals is not None:
        lo = intervals["lower"].reindex(est.index).to_numpy()[ok]
        hi = intervals["upper"].reindex(est.index).to_numpy()[ok]
        alpha = 1 - float(intervals.attrs.get("coverage", 0.9))
        out["coverage"] = float(np.mean((a >= lo) & (a <= hi)))
        out["interval_score"] = float(np.mean((hi - lo) + 2 / alpha * (lo - a) * (a < lo) + 2 / alpha * (a - hi) * (a > hi)))
    if status is not None:
        st = pd.Series(status).reindex(est.index).to_numpy()[ok]
        x = st == "extrapolated"
        if x.any():
            out["extrapolated_level_rmse"] = float(np.sqrt(np.mean(err[x] ** 2)))
            gx = x[1:]
            if gx.any():
                out["extrapolated_growth_rmse"] = float(np.sqrt(np.mean(gerr[gx] ** 2)))
    if revision is not None:
        rev = pd.Series(revision).astype(float).reindex(est.index)
        x = np.asarray(pd.Series(status).reindex(est.index) == "extrapolated") if status is not None else np.ones(len(est), bool)
        d = (est - rev).to_numpy()[x]
        d = d[np.isfinite(d)]
        if len(d):
            out["revision_rmse"] = float(np.sqrt(np.mean(d ** 2)))
    if how.startswith("first"):
        notes.append(f"growth rates: {how}")
    return pd.Series(out, dtype=float), notes


# ---------------------------------------------------------------------------------------------------------------------
# pseudo-disaggregation


@positional()
@dataclass(frozen=True)
class Scarcity:
    """What the methods are given in a scenario. ``years``: only the last ``years`` low-frequency values (and the
    indicators from the first of them on). ``noise``: indicator measurement error, a standard deviation relative to
    each indicator series (0.02: 2% of its level for a positive series, 2% of its standard deviation otherwise),
    drawn afresh in each replication. ``withhold``: the last ``withhold`` low-frequency values are kept from the
    methods, so their periods are extrapolated (forecast errors), and the revision once they are known is scored.
    ``name``: the scenario's label (by default, from its settings)."""
    maturity: ClassVar[str] = "beta"

    years: int | None = None
    noise: float = 0.0
    withhold: int = 0
    name: str | None = None

    def __post_init__(self) -> None:
        if self.years is not None and int(self.years) < 3:
            raise SpecificationError(f"years is three or more, not {self.years!r}")
        if not np.isfinite(self.noise) or self.noise < 0:
            raise SpecificationError(f"noise is zero or positive, not {self.noise!r}")
        if int(self.withhold) < 0:
            raise SpecificationError(f"withhold is zero or positive, not {self.withhold!r}")

    @property
    def label(self) -> str:
        if self.name:
            return self.name
        parts = ([f"last {self.years} years"] if self.years else []) + ([f"noise {self.noise:g}"] if self.noise else []) \
            + ([f"{self.withhold} withheld"] if self.withhold else [])
        return ", ".join(parts) or "full information"


def _method_names(methods: Sequence[Any]) -> list[str]:
    raw = [f"{m.method}: {m.formula}" for m in methods]
    return raw if len(set(raw)) == len(raw) else [f"{r} ({i + 1})" for i, r in enumerate(raw)]


def _noisy(high: Dataset, names: Sequence[str], noise: float, rng: np.random.Generator) -> Dataset:
    if not noise:
        return high
    changed = {}
    for n in names:
        s = high[n].astype(float)
        e = rng.standard_normal(len(s))
        changed[n] = s * (1 + noise * e) if bool((s.dropna() > 0).all()) else s + noise * float(s.std()) * e
    return high.with_series(**changed)


@dataclass(frozen=True, eq=False)
class DisaggregationStudy:
    """A pseudo-disaggregation experiment (``pseudo_disaggregation``): ``results`` has a row per method, scenario and
    replication and a column per statistic (``METRICS``); ``fits`` the fits, keyed (method, scenario, replication);
    ``actual`` the withheld high-frequency series."""
    maturity: ClassVar[str] = "beta"

    variable: str
    actual: pd.Series
    methods: tuple[str, ...]
    scenarios: tuple[Scarcity, ...]
    results: pd.DataFrame
    fits: dict[tuple[str, str, int], Any] = field(repr=False)
    data: Any = field(repr=False)
    replications: int = 1
    coverage: float = 0.9
    seed: int | None = 0
    notes: tuple[str, ...] = ()
    provenance: Any = None

    plot_kinds: ClassVar[Mapping[str, str]] = {"comparison": "plot"}  # the charts plot_data gives the numbers of

    def table(self) -> pd.DataFrame:
        """The statistics averaged over replications, a row per (method, scenario)."""
        cols = [c for c in METRICS if c in self.results.columns]
        return self.results.groupby(["method", "scenario"], sort=False)[cols].mean()

    def mcse(self) -> pd.DataFrame:
        """The Monte Carlo standard error of each averaged statistic (its standard deviation over replications over
        the square root of their number); blank with one replication."""
        cols = [c for c in METRICS if c in self.results.columns]
        g = self.results.groupby(["method", "scenario"], sort=False)[cols]
        return g.std(ddof=1) / np.sqrt(g.count())

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """Every replication's statistics (``results``), or the table of the window's ``view``."""
        if view is None:
            return self.results.copy()
        from .views import _views_to_frame

        return _views_to_frame(self, view)

    def summary(self) -> Table:
        """The main statistics by method and scenario, averaged over replications."""
        show = [("level_rmse", "level RMSE"), ("growth_rmse", "growth RMSE"), ("level_bias", "bias"),
                ("growth_correlation", "growth correlation"), ("volatility_ratio", "volatility ratio"),
                ("direction_agreement", "direction agreement"), ("coverage", f"{self.coverage:.0%} coverage"),
                ("interval_score", "interval score"), ("extrapolated_growth_rmse", "extrapolated growth RMSE")]
        t = self.table()
        show = [(k, lab) for k, lab in show if k in t.columns and t[k].notna().any()]
        rows = [[float(r[k]) for k, _ in show] for _, r in t.iterrows()]
        several = len(self.scenarios) > 1
        index = [f"{m} | {s}" if several else str(m) for m, s in t.index]
        notes = [f"Pseudo-disaggregation of {self.variable}: aggregated to the low frequency, its high-frequency values "
                 f"withheld from every method and compared with the reconstruction ({len(self.actual)} periods)",
                 f"{self.replications} replication(s), seed {self.seed}" if self.replications > 1 else "One replication",
                 "Growth rates: 100 x log differences (first differences for a series that is not positive)",
                 *self.notes]
        if self.replications > 1 and "growth_rmse" in t.columns:
            se = self.mcse()["growth_rmse"].dropna()
            if len(se):
                notes.append("Monte Carlo standard error of growth RMSE: " + ", ".join(
                    f"{m}{f' | {s}' if several else ''} {v:.3g}" for (m, s), v in se.items()))
            if any(not sc.noise for sc in self.scenarios):
                notes.append("Scenarios without noise are run once: every replication would be the same")
        elif self.replications == 1 and any(sc.noise for sc in self.scenarios):
            notes.append("A noise scenario with one replication is one draw of the noise: use replications= for an average")
        return Table([lab for _, lab in show], rows, index=index, index_name="method", title=f"Pseudo-disaggregation: {self.variable}",
                     notes=notes)

    def compare(self, metric: str = "growth_rmse", baseline: str | None = None) -> Table:
        """``metric`` by method (rows) and scenario (columns), and each method's ratio to ``baseline`` (the first
        method by default) in the same scenario."""
        if metric not in METRICS:
            raise NotFoundError(f"no statistic {metric!r}; one of {', '.join(METRICS)}")
        t = self.table()[metric].unstack("scenario")
        t = t.reindex(index=list(self.methods), columns=[s.label for s in self.scenarios])
        base = baseline or self.methods[0]
        if base not in t.index:
            raise NotFoundError(f"no method {base!r} in this study; one of {', '.join(self.methods)}")
        columns, rows = [], []
        for s in t.columns:
            columns += [s, f"{s} (ratio)"] if len(t.index) > 1 else [s]
        for m in t.index:
            row = []
            for s in t.columns:
                v = float(t.loc[m, s])
                row += [v, v / float(t.loc[base, s]) if float(t.loc[base, s]) else np.nan] if len(t.index) > 1 else [v]
            rows.append(row)
        return Table(columns, rows, index=list(t.index), index_name="method", title=f"{metric} by method and scenario",
                     notes=[f"Ratios to {base}; below 1 is better for errors and scores"])

    def recovery(self, estimator: Any, scenario: str | None = None) -> Table:
        """A regression estimated on the actual high-frequency data and on each method's reconstruction: a row per
        (method, coefficient) with the estimate on the actual data, the mean on the reconstructions, their difference
        (the interpolation's effect on the estimate), its root mean square over replications and the difference in
        standard errors of the actual-data estimate; and the overlap ``indicator_overlap`` finds in the notes.

        ``estimator``: an ``Equation`` or a formula (estimated with its default method), or a callable taking a
        dataset and returning a fit with ``params``. ``scenario``: which scenario's reconstructions (the first)."""
        label = scenario or self.scenarios[0].label
        if label not in [s.label for s in self.scenarios]:
            raise NotFoundError(f"no scenario {label!r}; one of {', '.join(s.label for s in self.scenarios)}")
        run = _estimator(estimator)
        truth = _params(run(self.data))
        rows, index, notes = [], [], []
        used = 0
        eq = _maybe_equation(estimator)
        for m in self.methods:
            draws = []
            for r in range(self.replications):
                fit = self.fits.get((m, label, r))
                if fit is None:
                    continue
                data = fit.to_dataset(self.data, flags=False)
                draws.append(_params(run(data)))
                if r == 0 and eq is not None:
                    found = overlap_findings(eq, data)
                    if found:
                        notes.append(f"{m}: " + "; ".join(f"{f.kind} ({f.regressor})" for f in found))
            if not draws:
                continue
            used = max(used, len(draws))
            for name, (b, se) in truth.items():
                vals = np.array([d[name][0] for d in draws if name in d])
                if not len(vals):
                    continue
                diff = vals - b
                rows.append([b, float(vals.mean()), float(diff.mean()), float(np.sqrt(np.mean(diff ** 2))),
                             float(diff.mean() / se) if se and np.isfinite(se) and se > 0 else np.nan,
                             float(np.mean([d[name][1] for d in draws if name in d]))])
                index.append(f"{m} | {name}")
        notes = ["Actual: the regression on the withheld high-frequency series; reconstructed: on each method's "
                 f"reconstruction ({label}), averaged over {used} replication(s)",
                 "Difference in standard errors: the mean difference over the actual-data estimate's standard error",
                 *([f"Indicator overlap: {n}" for n in notes] or ["No indicator overlap between the reconstructions and the regressors"])]
        return Table(["actual", "reconstructed (mean)", "difference", "RMS difference", "difference (in std err)",
                      "std err (reconstructed)"], rows, index=index, index_name="method | coefficient",
                     title=f"Parameter recovery: {getattr(eq, 'text', 'the estimator')}", notes=notes)

    def plot(self, scenario: str | None = None, growth: bool = True) -> Any:
        """The actual series against each method's reconstruction (the first replication of ``scenario``, by default
        the first): levels, and growth rates below."""
        from .figures import Figure, Line, Panel

        label = scenario or self.scenarios[0].label
        levels = [Line(self.actual, "actual")]
        shown = [(m, self.fits.get((m, label, 0))) for m in self.methods]
        shown = [(m, f) for m, f in shown if f is not None]
        log = bool((self.actual.dropna() > 0).all()) and all(bool((f.series > 0).all()) for _, f in shown)
        rates = [Line(_rate(self.actual, log), "actual")]
        for m, fit in shown:
            levels.append(Line(fit.series, m, style="--"))
            rates.append(Line(_rate(fit.series, log), m, style="--"))
        panels = [Panel(tuple(levels), title=f"{self.variable}: levels ({label})")]
        if growth:
            panels.append(Panel(tuple(rates), title="Growth rates"))
        return Figure(tuple(panels))

    def plot_data(self, kind: str | None = None, **options: Any) -> Any:
        """The comparison's numbers as drawn, unrounded (``pymetrix.plot_data``; ``scenario=``, ``growth=``): the
        withheld series and each method's reconstruction, in levels and growth rates."""
        from .chart_data import plot_data

        return plot_data(self, kind, **options)

    def _plot_meta(self, kind: str, scenario: str | None = None, **_: Any) -> dict[str, Any]:
        label = scenario or self.scenarios[0].label
        shown = [f for m in self.methods if (f := self.fits.get((m, label, 0))) is not None]
        log = bool((self.actual.dropna() > 0).all()) and all(bool((f.series > 0).all()) for f in shown)
        return {"roles": {"actual": "actual", **{m: "reconstruction" for m in self.methods}},
                "transformations": {"Growth rates": "100 x log difference" if log else "first difference", "*": "level"}}

    def __repr__(self) -> str:
        return (f"<DisaggregationStudy {self.variable}: {len(self.methods)} method(s), {len(self.scenarios)} scenario(s), "
                f"{self.replications} replication(s)>")

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def _rate(s: pd.Series, log: bool) -> pd.Series:
    s = s.astype(float)
    return (100 * np.log(s).diff() if log else s.diff()).dropna()


def _maybe_equation(estimator: Any) -> Any:
    try:
        return _equation(estimator)
    except SpecificationError:
        return None


def _estimator(estimator: Any) -> Callable[[Any], Any]:
    eq = _maybe_equation(estimator)
    if eq is not None:
        return lambda data: eq.fit(data)
    if callable(estimator):
        return estimator
    fit = getattr(estimator, "fit", None)
    if callable(fit):
        return lambda data: estimator.fit(data)
    raise SpecificationError(f"the estimator is an Equation, a formula or a callable taking a dataset, not {type(estimator).__name__}")


def _params(fit: Any) -> dict[str, tuple[float, float]]:
    """A fit's coefficients with their standard errors, by name."""
    p = getattr(fit, "params", None)
    if p is None:
        raise SpecificationError(f"the estimator returned {type(fit).__name__}, which has no params")
    names = getattr(p, "names", None)
    if names is not None:
        se = getattr(p, "se", None)
        se = np.full(len(names), np.nan) if se is None else np.asarray(se, float)
        return {str(n): (float(v), float(s)) for n, v, s in zip(names, np.asarray(p.values, float), se, strict=True)}
    if isinstance(p, pd.Series):
        bse = getattr(fit, "bse", None)
        return {str(k): (float(v), float(bse[k]) if bse is not None and k in bse else np.nan) for k, v in p.items()}
    raise SpecificationError(f"cannot read the coefficients of {type(fit).__name__}")


def _methods(methods: Any) -> list[Any]:
    from .disaggregation import TemporalDisaggregation

    items = [methods] if isinstance(methods, TemporalDisaggregation) else list(methods.values() if isinstance(methods, Mapping) else methods)
    if not items:
        raise SpecificationError("give one or more TemporalDisaggregation specifications")
    for m in items:
        if not isinstance(m, TemporalDisaggregation):
            raise SpecificationError(f"methods are TemporalDisaggregation specifications, not {type(m).__name__}")
    return items


@maturity("beta")
@api("pymetrix:pseudo_disaggregation")
def pseudo_disaggregation(data: Dataset, methods: Any, to: str = "Y", *, scenarios: Any = None, replications: int = 1,
                          conversion: str | None = None, coverage: float = 0.9, seed: int | None = 0) -> DisaggregationStudy:
    """Evaluate disaggregation ``methods`` on a series observed at the high frequency (brief section 12).

    ``data``: a time-series dataset holding the target (the formulas' dependent variable, the same for every
    method) and the indicators at the high frequency. The target is aggregated to ``to`` (``"Y"``, or ``"Q"`` for
    monthly data) by ``conversion`` (None: from its measure, as the methods would, a sum when it has none; a method
    that names another conversion is refused), complete low-frequency periods only. Its high-frequency values are
    withheld from every method, which reconstructs them from the low-frequency values and the indicators, and the
    reconstruction is compared with them (``disaggregation_metrics``). ``methods``: ``TemporalDisaggregation``
    specifications (a list, a dict or one). ``scenarios``: ``Scarcity`` settings (by default full information);
    ``replications``: how many times each scenario is run (with noise, each draws its own; without, every
    replication is the same, so one is used). ``coverage``: the intervals scored (methods with an error model:
    parameters included, ``intervals(parameters=True)``; Denton has none). ``seed``: the noise draws'.

    The withheld values never reach a method: the target is removed from the high-frequency data before fitting, and
    a formula that reads it is refused."""
    from ._capture import data_fingerprint
    from ._random import generator
    from ._version import __version__
    from .aggregation import _conversion_for
    from .estimation.equation import Equation
    from .metadata import Provenance

    specs = _methods(methods)
    targets = {Equation(m.formula).require_dependent() for m in specs}
    if len(targets) != 1:
        raise SpecificationError(f"the methods disaggregate different series ({', '.join(sorted(targets))}): one target per study")
    target = targets.pop()
    if target not in data.names:
        raise NotFoundError(f"no series {target!r} in the data: pseudo-disaggregation needs it at the high frequency")
    if data.time_axis is None or data.kind != "time_series":
        raise SpecificationError("pseudo-disaggregation needs a time-series dataset")
    indicators: set[str] = set()
    for m in specs:
        used = set(Equation(m.formula).variables()) - {target}
        if target in {r for t in Equation(m.formula).terms for r in t.expr.variables()}:
            raise SpecificationError(f"{m.formula!r} reads {target} as an indicator: its high-frequency values are what is withheld")
        indicators |= used
    missing = sorted(i for i in indicators if i not in data.names)
    if missing:
        raise NotFoundError(f"no indicator {missing[0]!r} in the data")
    conv, why = _conversion_for(conversion, data, target)
    for m in specs:
        if m.conversion is not None and m.conversion != conv:
            raise SpecificationError(f"{m.method} ({m.formula}) uses conversion {m.conversion!r}, but the target is aggregated by {conv!r}")
    specs = [m if m.conversion is not None else replace(m, conversion=conv) for m in specs]
    names = _method_names(specs)
    scen = tuple(scenarios) if isinstance(scenarios, (list, tuple)) else ((scenarios,) if scenarios is not None else (Scarcity(),))
    scen = tuple(s if isinstance(s, Scarcity) else Scarcity(**s) for s in scen)
    labels = [s.label for s in scen]
    if len(set(labels)) != len(labels):
        raise SpecificationError("scenarios need different names (name=)")
    if int(replications) < 1:
        raise SpecificationError(f"replications is a positive number, not {replications!r}")
    if not 0 < coverage < 1:
        raise SpecificationError(f"coverage is between 0 and 1, not {coverage!r}")

    actual = data[target].astype(float).dropna()
    hi_index = pd.PeriodIndex(actual.index)
    low_freq = to
    groups = pd.PeriodIndex([p.asfreq(low_freq, how="end") for p in hi_index])
    counts = pd.Series(1, index=groups).groupby(level=0).sum()
    per = int(counts.max())
    complete = counts.index[counts == per]
    if len(complete) < 3:
        raise SpecificationError(f"{target} has {len(complete)} complete {to} periods: three or more are needed")
    from .aggregation import conversion_matrix

    in_complete = np.asarray(groups.isin(complete))
    C_all = conversion_matrix(pd.PeriodIndex(complete), hi_index[in_complete], conv)
    low_values = pd.Series(C_all @ actual.to_numpy()[in_complete], index=pd.PeriodIndex(complete), name=target)
    high = data.drop(target)
    rng = generator(seed)
    rows: list[dict[str, Any]] = []
    fits: dict[tuple[str, str, int], Any] = {}
    notes: list[str] = [f"{target} aggregated to {to} by {conv}" + (f" ({why})" if why else "") +
                        f": {len(complete)} low-frequency values, {complete[0]} to {complete[-1]}"]
    seen_notes: set[str] = set()
    for s in scen:
        reps = int(replications) if s.noise else 1
        lows = low_values
        if s.withhold:
            if s.withhold >= len(lows) - 2:
                raise SpecificationError(f"withhold={s.withhold} leaves fewer than three low-frequency values")
        kept = lows.iloc[: len(lows) - s.withhold] if s.withhold else lows
        if s.years:
            kept = kept.iloc[-int(s.years):]
        start = kept.index[0].asfreq(hi_index.freqstr, how="start")
        sub = high.select(span=(start, hi_index[-1]))
        for r in range(reps):
            noisy = _noisy(sub, sorted(indicators), s.noise, rng)
            low_ds = _low_dataset(kept, data, target)
            full_ds = _low_dataset(lows.loc[lows.index >= kept.index[0]], data, target) if s.withhold else None
            for spec, name in zip(specs, names, strict=True):
                row: dict[str, Any] = {"method": name, "scenario": s.label, "replication": r + 1}
                try:
                    fit = spec.fit(low_ds, noisy)
                except PyMetrixError as exc:
                    key = f"{name} | {s.label}: {exc}"
                    if key not in seen_notes:
                        seen_notes.add(key)
                        notes.append(f"Not fitted: {key}")
                    rows.append(row)
                    continue
                fits[(name, s.label, r)] = fit
                try:
                    iv = fit.intervals(coverage, parameters=True)
                except (NotSupportedError, SpecificationError):
                    iv = None
                revision = None
                if full_ds is not None:
                    try:
                        revision = spec.fit(full_ds, noisy).series
                    except PyMetrixError:
                        revision = None
                ind = _first_indicator(spec, data)
                values, why_not = disaggregation_metrics(fit.series, actual, status=fit.status, intervals=iv, C=fit.C,
                                                         low=fit.low_values, indicator=ind, season=per, revision=revision)
                for w in why_not:
                    if w not in seen_notes:
                        seen_notes.add(w)
                        notes.append(w[0].upper() + w[1:])
                row.update(values.to_dict())
                rows.append(row)
    results = pd.DataFrame(rows, columns=["method", "scenario", "replication", *METRICS])
    prov = Provenance(data_vintages={}, dropped=0, spec={"methods": [f"{m.method}: {m.formula}" for m in specs], "to": to, "conversion": conv,
                            "scenarios": [s.label for s in scen], "replications": int(replications), "coverage": coverage},
                      method={"type": "pseudo-disaggregation"}, sample=(str(hi_index[0]), str(hi_index[-1])), nobs=len(actual),
                      package_version=__version__, seed=seed,
                      data_fingerprint=data_fingerprint(data, [target, *sorted(indicators)], hi_index))
    return DisaggregationStudy(target, actual.rename(target), tuple(names), scen, results, fits, data, int(replications), coverage,
                               seed, tuple(notes), prov)


def _first_indicator(spec: Any, data: Dataset) -> pd.Series | None:
    from .estimation.equation import Equation

    for t in Equation(spec.formula).terms:
        v = sorted(t.expr.variables())
        if v and v[0] in data.names:
            return data[v[0]]
    return None


def _low_dataset(values: pd.Series, data: Dataset, target: str) -> Dataset:
    from .data import Dataset

    variables = {target: data.variables[target]} if target in data.variables else None
    return Dataset.from_frame(values.to_frame(target), variables=variables)


# ---------------------------------------------------------------------------------------------------------------------
# estimates across simulated paths


@dataclass(frozen=True, eq=False)
class PathSensitivity:
    """A model estimated on each of a set of simulated histories (``Paths.propagate``): ``estimates`` (a row per
    draw, a column per statistic), ``se`` (their standard errors, when the estimator reports them), ``point`` (the
    estimate on the point path), and ``inference``: ``"multiple imputation"`` (Rubin's rules apply: ``combined``) or
    ``"sensitivity analysis"`` (they do not, and ``reason`` says why)."""
    maturity: ClassVar[str] = "beta"

    names: tuple[str, ...]
    estimates: np.ndarray
    se: np.ndarray | None
    point: np.ndarray | None
    inference: str
    reason: str
    source: str = ""
    seed: int | None = None
    notes: tuple[str, ...] = ()
    provenance: Any = None

    @property
    def draws(self) -> int:
        return self.estimates.shape[0]

    @property
    def rubin(self) -> bool:
        return self.inference == "multiple imputation"

    def table(self) -> pd.DataFrame:
        """By statistic: the point-path estimate, the mean over draws, the standard deviation between draws, the
        mean standard error within them (when reported), their ratio, and the 5% and 95% quantiles over draws."""
        m = self.estimates
        between = m.std(axis=0, ddof=1) if self.draws > 1 else np.full(m.shape[1], np.nan)
        within = np.sqrt(np.nanmean(self.se ** 2, axis=0)) if self.se is not None else np.full(m.shape[1], np.nan)
        out = pd.DataFrame({"point path": self.point if self.point is not None else np.nan, "mean": m.mean(axis=0),
                            "sd between draws": between, "se within draws": within,
                            "between / within": between / within,
                            "5%": np.quantile(m, 0.05, axis=0), "95%": np.quantile(m, 0.95, axis=0)}, index=list(self.names))
        return out

    def combined(self) -> pd.DataFrame:
        """Rubin's (1987) combination: the mean estimate, the total standard error sqrt(W + (1 + 1/m) B), its degrees
        of freedom and the fraction of missing information. Only for ``multiple imputation``: otherwise refused, with
        the reason."""
        if not self.rubin:
            raise NotSupportedError(f"Rubin's rules do not apply here ({self.reason}): this is a sensitivity analysis; "
                                    "table() gives the spread between and within draws")
        m = self.draws
        q = self.estimates.mean(axis=0)
        B = self.estimates.var(axis=0, ddof=1)
        W = np.nanmean(self.se ** 2, axis=0)
        T = W + (1 + 1 / m) * B
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (1 + 1 / m) * B / W
            df = (m - 1) * (1 + 1 / r) ** 2
        return pd.DataFrame({"estimate": q, "std err": np.sqrt(T), "df": df, "fraction missing information": (1 + 1 / m) * B / T},
                            index=list(self.names))

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The spread between and within draws (``table()``), each draw's estimates (``"draws"``), or the table of
        the window's ``view``."""
        if view is None:
            return self.table()
        if view.lower() == "draws":
            return pd.DataFrame(self.estimates, columns=list(self.names))
        from .views import _views_to_frame

        return _views_to_frame(self, view)

    def summary(self) -> Table:
        t = self.combined() if self.rubin else self.table()
        rows = [[float(v) for v in r] for r in t.to_numpy()]
        notes = [f"{self.draws} simulated histories from {self.source}" + (f", seed {self.seed}" if self.seed is not None else ""),
                 (f"Multiple imputation: Rubin's rules ({self.reason})" if self.rubin
                  else f"Sensitivity analysis, not multiple-imputation inference: {self.reason}"), *self.notes]
        if self.rubin:
            between = self.table()
            notes.append("Between-draw sd: " + ", ".join(f"{n} {v:.3g}" for n, v in between["sd between draws"].items()))
        return Table(list(t.columns), rows, index=list(self.names), index_name="statistic",
                     title="Estimates across simulated histories" + (" (multiple imputation)" if self.rubin else " (sensitivity analysis)"),
                     notes=notes)

    def plot(self) -> Any:
        """Each statistic's distribution over draws, with the point-path estimate."""
        from .figures import Figure, Histogram, Panel

        panels = [Panel((Histogram(pd.Series(self.estimates[:, j]), bins=min(30, max(5, self.draws // 5)), normal=False, label=n),),
                        title=n) for j, n in enumerate(self.names)]
        return Figure(tuple(panels))

    def __repr__(self) -> str:
        return f"<PathSensitivity: {len(self.names)} statistic(s) over {self.draws} draws, {self.inference}>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def propagate(paths: Paths, estimator: Any, data: Dataset, *, draws: int | None = None, statistic: Callable[[Any], Any] | None = None,
              variables: Sequence[str] | None = None) -> PathSensitivity:
    """``Paths.propagate``: the estimator run on each draw's history (see there)."""
    from ._capture import replace_seed

    run = _estimator(estimator)
    k = paths.draws if draws is None else int(draws)
    if not 1 <= k <= paths.draws:
        raise SpecificationError(f"draws is from 1 to {paths.draws}, not {draws!r}")
    eq = _maybe_equation(estimator)
    if variables is not None:
        analysis: set[str] | None = {str(v) for v in variables}
    elif eq is not None:
        analysis = set(eq.variables())
    else:
        analysis = None

    def stats_of(fit: Any) -> tuple[list[str], np.ndarray, np.ndarray | None]:
        if statistic is not None:
            got = statistic(fit)
            s = pd.Series(got, dtype=float) if not isinstance(got, pd.Series) else got.astype(float)
            return [str(i) for i in s.index], s.to_numpy(), None
        p = _params(fit)
        return list(p), np.array([v for v, _ in p.values()]), np.array([e for _, e in p.values()])

    point_names, point, _ = stats_of(run(_point_dataset(paths, data)))
    values, ses = [], []
    for d in range(1, k + 1):
        names, v, se = stats_of(run(paths.to_dataset(data, d)))
        if names != point_names:
            raise SpecificationError("the estimator gave different statistics on different draws")
        values.append(v)
        ses.append(se)
    se_arr = None if statistic is not None or any(s is None for s in ses) else np.vstack(ses)
    imputed = set(paths.names)
    reasons = []
    if not paths.parameters:
        reasons.append("the draws hold the disaggregation's parameters at their estimates")
    if analysis is None:
        reasons.append("the analysis variables are not known (pass variables=)")
    else:
        others = sorted(analysis - imputed)
        outside = [v for v in others if v not in set(paths.indicators)]
        if outside:
            one = len(outside) == 1
            reasons.append(f"{', '.join(outside)} {'is' if one else 'are'} in the analysis but not {'an indicator' if one else 'indicators'} "
                           f"of the imputation model, which attenuates {'its' if one else 'their'} relationship with the drawn series")
    if se_arr is None:
        reasons.append("the statistics have no standard errors (within-draw variance)")
    if k < 2:
        reasons.append("one draw has no between-draw variance")
    rubin = not reasons
    reason = ("the draws include the parameters and every analysis variable was an indicator" if rubin else "; ".join(reasons))
    notes = ("D12: Rubin's rules only when the imputation model holds the analysis variables and its parameters are drawn",)
    return PathSensitivity(tuple(point_names), np.vstack(values), se_arr, point, "multiple imputation" if rubin else "sensitivity analysis",
                           reason, paths.source, paths.seed, notes, replace_seed(paths.provenance, paths.seed))


def _point_dataset(paths: Paths, data: Dataset) -> Dataset:
    n = len(paths.index)
    span = (paths.index[0], paths.index[-1])
    return data.with_series(within=span, **{c: pd.Series(paths.point[j * n : (j + 1) * n], index=paths.index)
                                            for j, c in enumerate(paths.names)})
