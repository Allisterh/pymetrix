"""An average of several temporal disaggregations of the same series (brief section 10.5).

    specs = [TemporalDisaggregation("gdp ~ ip"), TemporalDisaggregation("gdp ~ ip + emp"),
             TemporalDisaggregation("gdp ~ ip", method="fernandez"), TemporalDisaggregation("gdp ~ ip", method="denton")]
    avg = average_disaggregations(specs, annual, quarterly, weights="validation")
    avg.summary(); avg.weights; avg.validation; avg.check; avg.to_dataset(quarterly)

Each specification is fitted on the same low-frequency values; the average is sum_i w_i y_i with weights summing to
one. Every fit meets the low-frequency values exactly (C y_i = Y), so the average does too (C sum w_i y_i = Y): the
benchmarks hold by construction, whatever the weights. Soft fits, which miss them by different amounts, are refused.

Weights: ``equal``; ``validation`` (inversely proportional to each specification's mean squared error in predicting
the next low-frequency value from the earlier ones and the indicators, refitted at each origin: a time-series
validation, nothing from after the origin's period is used); ``bic`` (exp(-BIC/2), for the regression methods,
which have a likelihood); or given (a list in the specifications' order, or ``{name: weight}``). Validation and BIC
judge the low-frequency fit; how well each reconstructs the high-frequency path is a separate question
(``pseudo_disaggregation``), and good annual prediction does not establish it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ._api import api
from .errors import NotFoundError, NotSupportedError, PyMetrixError, SpecificationError
from .output import Table
from ._maturity import maturity
from ._positional import positional

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["DisaggregationAverage", "average_disaggregations"]

WEIGHTS = ("equal", "validation", "bic")


def _names(specs: Sequence[Any]) -> list[str]:
    raw = [f"{s.method}: {s.formula}" + (f" ({s.penalty})" if getattr(s, "penalty", None) else "") for s in specs]
    return raw if len(set(raw)) == len(raw) else [f"{r} ({i + 1})" for i, r in enumerate(raw)]


def _bic(fit: Any) -> float:
    info = fit.info
    if "loglike" not in info:
        raise NotSupportedError(f"{fit.spec.method} has no likelihood, so no BIC: use weights='validation' or 'equal'")
    m = len(fit.low_values)
    if "penalty" in info:
        df = float(info["penalty"]["df"])
    else:
        df = len(fit.params) + (1 if fit.spec.method not in ("fernandez",) and fit.spec.rho is None else 0)
    return -2 * float(info["loglike"]) + np.log(m) * df


def _validation(spec: Any, low: Dataset, high: Dataset, target: str, origins: Sequence[Any],
                used: pd.PeriodIndex, span: Any = None) -> np.ndarray:
    """One-step errors predicting each origin's low-frequency value from the values before it and the indicators:
    only the low-frequency values the averaged fits use (``used``, within their span)."""
    from .aggregation import conversion_matrix

    y = low[target].astype(float).dropna()
    y = y[y.index.isin(used)]
    out = []
    for p in origins:
        before = y.index[y.index < p]
        cut = low.select(span=(before[0], before[-1]))
        try:
            fit = spec.fit(cut, high, span=span)
        except PyMetrixError:
            out.append(np.nan)
            continue
        if fit.conversion is None:
            raise NotSupportedError("validation weights need a conversion (sum, average, first, last), not an aggregation matrix")
        hi = pd.PeriodIndex(fit.series.index)
        inside = [q for q in hi if q.asfreq(p.freqstr, how="end") == p]
        if not inside or len(inside) < int(round(len(hi) / max(len(fit.low_values), 1))) // 2:
            out.append(np.nan)
            continue
        C = conversion_matrix(pd.PeriodIndex([p]), hi, fit.conversion)
        out.append(float(y.loc[p] - (C @ fit.series.to_numpy())[0]))
    return np.array(out)


@positional()
@dataclass(frozen=True, eq=False)
class DisaggregationAverage:
    """An average of disaggregations (``average_disaggregations``): ``series`` (the weighted average), ``weights`` (by
    specification), ``fits`` (each one, by name), ``validation`` (with validation weights: each specification's
    one-step errors by origin)."""
    maturity: ClassVar[str] = "beta"

    series: pd.Series
    weights: pd.Series
    fits: dict[str, Any] = field(repr=False)
    rule: str = "equal"
    validation: pd.DataFrame | None = None
    notes: tuple[str, ...] = ()
    provenance: Any = None

    @property
    def _first(self) -> Any:
        return next(iter(self.fits.values()))

    @property
    def C(self) -> np.ndarray:
        return self._first.C

    @property
    def low_values(self) -> np.ndarray:
        return self._first.low_values

    @property
    def low_index(self) -> pd.Index:
        return self._first.low_index

    @property
    def gaps(self) -> pd.Series:
        """The low-frequency data minus the average aggregated (zero: each fit meets them, so the average does)."""
        return pd.Series(self.low_values - self.C @ self.series.to_numpy(), index=self.low_index, name="gap")

    @property
    def check(self) -> float:
        return float(np.max(np.abs(self.gaps.to_numpy())))

    @property
    def status(self) -> pd.Series:
        return self._first.status

    def frame(self) -> pd.DataFrame:
        """Each specification's series and the average, by period."""
        parts = {n: f.series for n, f in self.fits.items()}
        parts["average"] = self.series
        return pd.DataFrame(parts)

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is None:
            return self.frame()
        from .views import _views_to_frame

        return _views_to_frame(self, view)

    def summary(self) -> Table:
        """By specification: its weight, the root mean square of its difference from the average, and (validation
        weights) its one-step validation RMSE."""
        rows = []
        avg = self.series.to_numpy()
        for n, f in self.fits.items():
            row = [float(self.weights[n]), float(np.sqrt(np.mean((f.series.to_numpy() - avg) ** 2)))]
            if self.validation is not None:
                e = self.validation[n].dropna().to_numpy()
                row.append(float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan)
            rows.append(row)
        columns = ["weight", "RMS difference from the average"] + (["validation RMSE"] if self.validation is not None else [])
        notes = [f"Weights: {self.rule}", f"The average meets the low-frequency data to within {self.check:.2e} (each fit does, and "
                 "the weights sum to one)", *self.notes]
        return Table(columns, rows, index=list(self.fits), index_name="specification",
                     title=f"Average of {len(self.fits)} disaggregations: {self.series.name}", notes=notes)

    def to_dataset(self, high: Dataset, name: str | None = None, *, flags: bool = True) -> Dataset:
        """``high`` with the average written over its periods (as ``name``, by default the target's), flagged as the
        first fit flags them, its ``extra["disaggregation"]`` listing every specification's indicators."""
        from dataclasses import replace

        target = name or str(self.series.name)
        first = self._first
        base = first.to_dataset(high, target, flags=flags)
        out = base.with_series(within=(self.series.index[0], self.series.index[-1]), **{target: self.series})
        records = [f.indicator_record() for f in self.fits.values()]
        record = {**records[0], "method": "average", "formula": "; ".join(r["formula"] for r in records),
                  "indicators": sorted({i for r in records for i in r["indicators"]}),
                  "terms": [t for r in records for t in r["terms"]], "average": {n: float(w) for n, w in self.weights.items()}}
        variables = dict(out.variables)
        v = variables[target]
        variables[target] = replace(v, derived_from=f"average of {len(self.fits)} temporal disaggregations of {records[0]['target']} "
                                                       f"({self.rule} weights)",
                                    extra={**dict(v.extra or {}), "disaggregation": record})
        from .data import Dataset as _Dataset

        return _Dataset(out.frame, out.axes, variables, base.flags, out.meta)

    def plot(self) -> Any:
        """Each specification's series and the average."""
        from .figures import Figure, Line, Panel

        layers = [Line(f.series, n, style="--") for n, f in self.fits.items()]
        layers.append(Line(self.series, "average"))
        return Figure((Panel(tuple(layers), title=str(self.series.name)),))

    plot_kinds: ClassVar[Mapping[str, str]] = {"comparison": "plot"}  # the charts plot_data gives the numbers of

    def plot_data(self, kind: str | None = None, **options: Any) -> Any:
        """The chart's numbers as drawn, unrounded (``pymetrix.plot_data``): each specification's series and the
        average."""
        from .chart_data import plot_data

        return plot_data(self, kind, **options)

    def _plot_meta(self, kind: str, **_: Any) -> dict[str, Any]:
        return {"roles": {"average": "average", **{str(n): "specification" for n in self.fits}},
                "transformations": {"average": f"weighted average ({self.rule} weights)"}}

    def __repr__(self) -> str:
        return f"<DisaggregationAverage {self.series.name}: {len(self.fits)} specifications, {self.rule} weights>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


@maturity("beta")
@api("pymetrix:average_disaggregations")
def average_disaggregations(specs: Any, low: Dataset, high: Dataset, weights: Any = "equal", *, origins: int | Sequence[Any] | None = None,
                            span: Any = None) -> DisaggregationAverage:
    """Fit each ``TemporalDisaggregation`` in ``specs`` (alternative indicators, indicator subsets, residual
    processes, estimators) on ``low`` and ``high`` and average the series: equal, validation or BIC weights, or
    given. The average meets the low-frequency data exactly, as each fit does.

    ``origins``: for validation weights, the low-frequency periods predicted (each from the values before it), or how
    many of the last ones (None: the last third, at least three). ``span``: as ``TemporalDisaggregation.fit``'s.
    Every specification must disaggregate the same series over the same periods with the same benchmarks."""
    from ._capture import data_fingerprint
    from ._version import __version__
    from .disaggregation import TemporalDisaggregation
    from .estimation.equation import Equation
    from .metadata import Provenance

    items = list(specs.values() if isinstance(specs, Mapping) else specs)
    if len(items) < 2:
        raise SpecificationError("an average needs two or more specifications")
    if not all(isinstance(s, TemporalDisaggregation) for s in items):
        raise SpecificationError("specs are TemporalDisaggregation specifications")
    targets = {Equation(s.formula).require_dependent() for s in items}
    if len(targets) != 1:
        raise SpecificationError(f"the specifications disaggregate different series ({', '.join(sorted(targets))})")
    target = targets.pop()
    if any(s.soft is not None for s in items):
        raise SpecificationError("soft fits miss the low-frequency values by different amounts, so their average would not meet them: "
                                 "average exact fits")
    names = list(specs) if isinstance(specs, Mapping) else _names(items)
    names = [str(n) for n in names]
    fits = {n: s.fit(low, high, span=span) for n, s in zip(names, items, strict=True)}
    first = next(iter(fits.values()))
    for n, f in fits.items():
        if not f.series.index.equals(first.series.index):
            raise SpecificationError(f"{n} covers {f.series.index[0]} to {f.series.index[-1]}, {names[0]} {first.series.index[0]} to "
                                     f"{first.series.index[-1]}: give span= or trim the indicators so that every fit covers the same periods")
        if f.C.shape != first.C.shape or not np.allclose(f.C, first.C) or not np.allclose(f.low_values, first.low_values):
            raise SpecificationError(f"{n} uses other low-frequency values than {names[0]}")
    validation = None
    notes: list[str] = []
    if isinstance(weights, str):
        if weights not in WEIGHTS:
            raise SpecificationError(f"weights are {', '.join(WEIGHTS)}, a list or a mapping, not {weights!r}")
        rule = weights
        if weights == "equal":
            w = np.ones(len(items))
        elif weights == "bic":
            bic = np.array([_bic(f) for f in fits.values()])
            w = np.exp(-0.5 * (bic - bic.min()))
            notes.append("BIC: " + ", ".join(f"{n} {b:.2f}" for n, b in zip(names, bic, strict=True)))
        else:
            y = low[target].astype(float).dropna()
            used = pd.PeriodIndex([p for p in y.index if p in set(first.low_index)])
            if origins is None or isinstance(origins, int):
                k = max(3, len(used) // 3) if origins is None else int(origins)
                if k < 1 or k > len(used) - 3:
                    raise SpecificationError(f"validation needs origins with three or more values before them; {len(used)} values allow "
                                             f"up to {max(len(used) - 3, 0)}")
                at = list(used[-k:])
            else:
                at = [pd.Period(p, freq=used.freq) for p in origins]
                for p in at:
                    if p not in set(used) or int((used < p).sum()) < 3:
                        raise SpecificationError(f"origin {p} needs a low-frequency value the fits use, with three or more "
                                                 f"before it (the fits use {used[0]} to {used[-1]})")
            errors = {n: _validation(s, low, high, target, at, used, span) for n, s in zip(names, items, strict=True)}
            validation = pd.DataFrame(errors, index=[str(p) for p in at])
            mse = np.array([np.nanmean(e ** 2) if np.isfinite(e).any() else np.nan for e in errors.values()])
            if not np.isfinite(mse).all() or np.any(mse <= 0):
                raise SpecificationError("a specification has no validation errors to weigh (too few values before the origins)")
            w = 1 / mse
            notes.append(f"Validation: one-step predictions of {len(at)} low-frequency values ({at[0]} to {at[-1]}), each from the "
                         "values before it and the indicators; it judges the low-frequency fit, not the high-frequency path")
    else:
        rule = "given"
        if isinstance(weights, Mapping):
            unknown = [k for k in weights if k not in names]
            if unknown:
                raise NotFoundError(f"weights name {unknown[0]!r}, not one of {', '.join(names)}")
            w = np.array([float(weights.get(n, 0.0)) for n in names])
        else:
            w = np.asarray(list(weights), float)
            if len(w) != len(items):
                raise SpecificationError(f"{len(w)} weights for {len(items)} specifications")
    if not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
        raise SpecificationError("weights are zero or positive, and not all zero")
    w = w / w.sum()
    series = sum(wi * f.series for wi, f in zip(w, fits.values(), strict=True)).rename(target)
    prov = Provenance(data_vintages={}, spec={"specs": names, "weights": rule}, method={"type": "average of temporal disaggregations"},
                      sample=(str(series.index[0]), str(series.index[-1])), nobs=len(first.low_values), dropped=0,
                      package_version=__version__, data_fingerprint=first.provenance.data_fingerprint if first.provenance else
                      data_fingerprint(low, [target], None))
    return DisaggregationAverage(series, pd.Series(w, index=names, name="weight"), fits, rule=rule, validation=validation, notes=tuple(notes), provenance=prov)
