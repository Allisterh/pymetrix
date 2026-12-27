"""Survival analysis: the Kaplan-Meier estimator with the log-rank test across groups, and Cox's proportional hazards
regression, through ``statsmodels.duration`` (``SurvfuncRight``, ``survdiff`` and ``PHReg``).

    km = kaplan_meier(data, "weeks", "arrest", group="fin")         # curves by group, log-rank test
    km.survival_table(); km.plot()
    cox = cox_ph(data, "weeks", "arrest", ["fin", "age", "prio"], ties="efron")
    cox.hazard_ratios(); cox.ph_test()                             # Grambsch-Therneau test of proportional hazards

Data are one row per subject: a duration (time to the event or to censoring), an event indicator (1: the event
happened, 0: censored), and optionally an entry time (left truncation: the subject joins the risk set only after
it, as in delayed entry) and strata.

Kaplan-Meier's product limit S(t) = prod_{t_i <= t} (1 - d_i / n_i) over the event times t_i, with d_i events among
the n_i at risk; Greenwood's standard error; pointwise intervals on the log(-log) scale (Kalbfleisch and Prentice,
as Stata), the log scale (as R's survfit) or the plain scale; and Hall-Wellner simultaneous bands (statsmodels'; 95%
only). The log-rank test compares observed with expected events across groups (optionally within strata), with
Gehan-Breslow (Wilcoxon) and Tarone-Ware weights as alternatives.

Cox's model h(t | x) = h0(t) exp(x'beta) by partial likelihood, with Breslow's or Efron's handling of tied event
times; standard errors from the inverse Hessian, or robust (Lin and Wei's sandwich, each subject its own cluster or
clustered). The baseline cumulative hazard and survival (at every regressor zero, per stratum) are statsmodels'
Breslow-Nelson-Aalen estimates. The proportional-hazards check is Grambsch and Therneau's test from the scaled
Schoenfeld residuals: for each regressor and globally, against a transform of time ("km": 1 - the Kaplan-Meier
estimate, as R's cox.zph did before version 3; "rank", "identity" or "log"), in the approximation R's survival
package used until 2019 and lifelines uses. The Schoenfeld residuals are statsmodels' (Breslow's risk-set averages,
whichever ties).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from pymetrix._lazy import stats as sps

from . import _micro
from ._api import api
from .errors import SpecificationError
from .output import Table
from ._maturity import maturity

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["CoxSurvivalCurves", "FittedCoxPH", "FittedCumulativeIncidence", "FittedKaplanMeier", "cox_ph", "cox_survival_curves",
           "cumulative_incidence", "kaplan_meier"]

_TESTS = {"logrank": None, "wilcoxon": "gb", "tarone-ware": "tw"}
_TEST_NAMES = {"logrank": "Log-rank test", "wilcoxon": "Gehan-Breslow (Wilcoxon) test", "tarone-ware": "Tarone-Ware test"}


def _backend() -> dict[str, str]:
    import statsmodels

    return {"name": "statsmodels", "version": statsmodels.__version__, "wraps": "statsmodels.duration"}


def _read(data: Dataset, duration: str, event: str, others: Sequence[str], what: str) -> pd.DataFrame:
    frame = _micro.columns(data, [duration, event, *[o for o in others if o]], what)
    t = _micro.numeric(frame, [duration], what)[:, 0]
    d = _micro.numeric(frame, [event], what)[:, 0]
    if not np.isin(d, (0.0, 1.0)).all():
        raise SpecificationError(f"{event} must be 1 (the event happened) or 0 (censored)")
    if (t < 0).any():
        raise SpecificationError(f"{duration} must not be negative")
    if not len(frame):
        raise SpecificationError(f"{what}: no rows with {duration} and {event}")
    return frame


def pointwise_interval(S: np.ndarray, se: np.ndarray, alpha: float, interval: str) -> tuple[np.ndarray, np.ndarray]:
    """Pointwise limits for S from its standard error: "log-log" (Kalbfleisch-Prentice), "log" or "plain"."""
    z = float(sps.norm.ppf(1 - alpha / 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        if interval == "log-log":
            w = z * se / (S * np.abs(np.log(S)))
            lo, hi = S ** np.exp(w), S ** np.exp(-w)
        elif interval == "log":
            lo, hi = S * np.exp(-z * se / S), S * np.exp(z * se / S)
        else:
            lo, hi = S - z * se, S + z * se
    lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
    undefined = (S >= 1) | (S <= 0) | ~np.isfinite(se)
    return np.where(undefined & (interval == "log-log"), np.nan, lo), np.where(undefined & (interval == "log-log"), np.nan, hi)


def _step(times: np.ndarray, values: np.ndarray, start: float = 1.0) -> pd.Series:
    """A step function's points, drawn as a step (``Line(step=True)``, ``Band(step=True)``): ``start`` from time 0, then
    each value from its time on. Each time once, so the figure's data line up by time."""
    if len(times) and times[0] == 0.0:
        return pd.Series(np.asarray(values, float), index=pd.Index(times, name="time"))
    return pd.Series(np.r_[start, values], index=pd.Index(np.r_[0.0, times], name="time"))


# -- Kaplan-Meier -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class FittedKaplanMeier:
    """Kaplan-Meier estimates, one curve per group, with the test of equal survival across groups (``test``)."""

    duration: str
    event: str
    table: pd.DataFrame                  # group, time: at risk, events, survival, std err, lower, upper (and band lower, upper)
    groups: pd.DataFrame                 # per group: subjects, events, median and its interval
    group: str | None = None
    test: Any = None                     # TestResult, or None with one group
    alpha: float = 0.05
    interval: str = "log-log"
    bands: bool = False
    entry: str | None = None
    provenance: Any = field(default=None, repr=False)
    hazard: pd.DataFrame | None = None   # group, time: Nelson-Aalen cumulative hazard, std err, lower, upper

    stage = "estimate"

    def cumulative_hazard(self, group: Any = None) -> pd.DataFrame:
        """The Nelson-Aalen cumulative hazard H(t) = sum_{t_i <= t} d_i / n_i at each event time (of one group, or all),
        with Aalen's standard error sqrt(sum d_i / n_i^2) and pointwise intervals on the log scale."""
        if group is None:
            return self.hazard
        return self.hazard.xs(group, level="group")

    def plot_hazard(self) -> Any:
        """The Nelson-Aalen cumulative hazards, by group, with their pointwise intervals (step layers)."""
        from .figures import PALETTE, Band, Figure, Line, Panel

        layers = []
        for i, (gname, part) in enumerate(self.hazard.groupby(level="group", sort=False)):
            t = part.index.get_level_values("time").to_numpy(float)
            color = PALETTE[i % len(PALETTE)]
            layers.append(Band(_step(t, part["lower"].to_numpy(), 0.0), _step(t, part["upper"].to_numpy(), 0.0), color=color, step=True))
            layers.append(Line(_step(t, part["cumulative hazard"].to_numpy(), 0.0), label=str(gname) if self.group else "cumulative hazard",
                               color=color, step=True))
        title = f"Nelson-Aalen cumulative hazard (pointwise {100 * (1 - self.alpha):g}% intervals)"
        return Figure((Panel(tuple(layers), title=title, ylabel="cumulative hazard", xlabel=self.duration),))

    def survival_table(self, group: Any = None) -> pd.DataFrame:
        """The estimates at each event time (of one group, or all)."""
        if group is None:
            return self.table
        return self.table.xs(group, level="group")

    def survival_at(self, times: Sequence[float]) -> pd.DataFrame:
        """S(t) and its interval at chosen times (the step function: the last event time at or before t), by group."""
        out = []
        for g, part in self.table.groupby(level="group", sort=False):
            t = part.index.get_level_values("time").to_numpy(float)
            for x in times:
                k = np.searchsorted(t, float(x), side="right") - 1
                row = part.iloc[k] if k >= 0 else None
                out.append({"group": g, "time": float(x), "survival": 1.0 if row is None else row["survival"],
                            "lower": 1.0 if row is None else row["lower"], "upper": 1.0 if row is None else row["upper"]})
        return pd.DataFrame(out).set_index(["group", "time"])

    def summary(self) -> Table:
        g = self.groups
        level = f"{100 * (1 - self.alpha):g}%"
        notes = [f"Kaplan-Meier estimates of survival in {self.duration} (event: {self.event})"
                 + (f", by {self.group}" if self.group else "") + (f"; entry at {self.entry} (left truncation)" if self.entry else "") + ".",
                 f"Median survival with its {level} interval (statsmodels' quantile_ci, complementary log-log); empty where the curve does not reach 0.5.",
                 f"Pointwise {level} intervals on the {self.interval} scale, Greenwood's standard errors (the survival table)."]
        if self.test is not None:
            t = self.test
            notes.append(f"{t.name}: chi-squared {t.statistic:.4f} on {t.df} df, p = {t.p_value:.4g} (null: {t.null}).")
        rows = g[["subjects", "events", "median", "median lower", "median upper"]].to_numpy(float).tolist()
        return Table(["subjects", "events", "median", "median lower", "median upper"], rows, index=[str(i) for i in g.index],
                     index_name=self.group or "group", title=f"Kaplan-Meier: {self.duration}", notes=tuple(notes))

    def plot(self) -> Any:
        from .figures import PALETTE, Band, Figure, Line, Panel

        layers = []
        for i, (gname, part) in enumerate(self.table.groupby(level="group", sort=False)):
            t = part.index.get_level_values("time").to_numpy(float)
            color = PALETTE[i % len(PALETTE)]
            label = str(gname) if self.group else "survival"
            lo, hi = ("band lower", "band upper") if self.bands else ("lower", "upper")
            layers.append(Band(_step(t, part[lo].to_numpy()), _step(t, part[hi].to_numpy()), color=color, step=True))
            layers.append(Line(_step(t, part["survival"].to_numpy()), label=label, color=color, step=True))
        what = "Hall-Wellner 95% bands" if self.bands else f"pointwise {100 * (1 - self.alpha):g}% intervals"
        return Figure((Panel(tuple(layers), title=f"Kaplan-Meier survival ({what})", ylabel="survival", xlabel=self.duration),))

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.table

    def __repr__(self) -> str:
        return f"<FittedKaplanMeier {self.duration}: {len(self.groups)} group(s)>"


@maturity("beta")
@api("pymetrix:kaplan_meier")
def kaplan_meier(data: Dataset, duration: str, event: str, group: str | None = None, entry: str | None = None, strata: str | None = None,
                 alpha: float = 0.05, interval: Literal["log-log", "log", "plain"] = "log-log", bands: bool = False,
                 test: Literal["logrank", "wilcoxon", "tarone-ware"] = "logrank") -> FittedKaplanMeier:
    """Kaplan-Meier survival curves of ``duration`` (``event`` 1 for the event, 0 censored), one per value of
    ``group``, with the log-rank test of equal survival across groups (``test``: "logrank", "wilcoxon"
    (Gehan-Breslow) or "tarone-ware"; within ``strata`` if given). ``entry``: entry times (left truncation).
    Pointwise intervals on the ``interval`` scale; ``bands``: Hall-Wellner simultaneous bands too (95% only)."""
    from statsmodels.duration.survfunc import SurvfuncRight, survdiff

    from ._capture import capture

    if interval not in ("log-log", "log", "plain"):
        raise SpecificationError(f"interval is 'log-log', 'log' or 'plain', not {interval!r}")
    if test not in _TESTS:
        raise SpecificationError(f"test is 'logrank', 'wilcoxon' or 'tarone-ware', not {test!r}")
    if not 0 < alpha < 1:
        raise SpecificationError("alpha is between 0 and 1")
    if bands and alpha != 0.05:
        raise SpecificationError("Hall-Wellner bands are 95% only (alpha=0.05), as statsmodels gives them")
    if strata and not group:
        raise SpecificationError("strata are for the test across groups: give group= too")
    if strata and entry:
        # statsmodels' survdiff takes each stratum's rows but every subject's entry times, so the two cannot be combined
        raise SpecificationError("the stratified test with entry times is not available: give strata or entry, not both")
    frame = _read(data, duration, event, [group or "", entry or "", strata or ""], "Kaplan-Meier")
    t = frame[duration].to_numpy(float)
    d = frame[event].to_numpy(float)
    e = frame[entry].to_numpy(float) if entry else None
    if e is not None and (e > t).any():
        raise SpecificationError(f"{entry} is after {duration} for some subjects: entry must be at or before the end")
    gv = frame[group].to_numpy(object) if group else np.zeros(len(t), object)
    labels = sorted(pd.unique(gv), key=str) if group else ["all"]
    tables, rows = [], []
    with capture() as caught:
        for lab in labels:
            sel = gv == lab if group else np.ones(len(t), bool)
            sf = SurvfuncRight(t[sel], d[sel], entry=None if e is None else e[sel])
            S, se = np.asarray(sf.surv_prob, float), np.asarray(sf.surv_prob_se, float)
            lo, hi = pointwise_interval(S, se, alpha, interval)
            part = pd.DataFrame({"at risk": sf.n_risk, "events": sf.n_events, "survival": S, "std err": se, "lower": lo, "upper": hi},
                                index=pd.MultiIndex.from_arrays([[lab] * len(S), sf.surv_times], names=["group", "time"]))
            if bands:
                with np.errstate(divide="ignore", invalid="ignore"):
                    blo, bhi = sf.simultaneous_cb(alpha=0.05)
                part["band lower"], part["band upper"] = blo, bhi
            tables.append(part)
            med = float(sf.quantile(0.5)) if (S <= 0.5).any() else np.nan
            try:
                with np.errstate(divide="ignore", invalid="ignore"):
                    mlo, mhi = sf.quantile_ci(0.5, alpha=alpha) if len(S) else (np.nan, np.nan)
            except Exception:  # noqa: BLE001 - no interval where statsmodels finds none
                mlo, mhi = np.nan, np.nan

            def finite(v: Any) -> float:
                return float(v) if v is not None and np.isfinite(v) else np.nan  # inf: the curve stays above 0.5

            rows.append({"group": lab, "subjects": int(sel.sum()), "events": int(d[sel].sum()), "median": med,
                         "median lower": finite(mlo), "median upper": finite(mhi)})
        result_test = None
        if group and len(labels) > 1:
            kw = {} if _TESTS[test] is None else {"weight_type": _TESTS[test]}
            stat, p = survdiff(t, d, gv, strata=frame[strata].to_numpy(object) if strata else None, entry=e, **kw)
            from .stats.base import TestResult

            df_ = len(labels) - 1
            result_test = TestResult(_TEST_NAMES[test] + (f" (stratified by {strata})" if strata else ""),
                                     f"the survival functions are the same in every {group}", float(stat), df_, float(p), f"chi-squared({df_})")
    table = pd.concat(tables)
    hazard = nelson_aalen_table(table, alpha)
    groups = pd.DataFrame(rows).set_index("group")
    spec = {"duration": duration, "event": event, "group": group, "entry": entry, "strata": strata, "alpha": alpha, "interval": interval,
            "bands": bands, "test": test}
    prov = _micro.provenance(spec, data, frame, [duration, event], caught, {"type": "Kaplan-Meier", "estimation": "product limit"})
    import dataclasses

    prov = dataclasses.replace(prov, backend=_backend())
    return FittedKaplanMeier(duration, event, table, groups, group, result_test, alpha, interval, bands, entry, prov, hazard)


def nelson_aalen_table(table: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Nelson-Aalen from a survival table's numbers at risk and events (by group): H(t) = sum d_i / n_i, Aalen's
    variance sum d_i / n_i^2, and the log-scale interval H exp(+-z se / H) (as Stata's sts list, na)."""
    z = float(sps.norm.ppf(1 - alpha / 2))
    parts = []
    for _, part in table.groupby(level="group", sort=False):
        n, dd = part["at risk"].to_numpy(float), part["events"].to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            H = np.cumsum(np.where(n > 0, dd / n, 0.0))
            se = np.sqrt(np.cumsum(np.where(n > 0, dd / n**2, 0.0)))
            f = np.exp(z * se / H)
        parts.append(pd.DataFrame({"at risk": n, "events": dd, "cumulative hazard": H, "std err": se,
                                   "lower": np.where(H > 0, H / f, 0.0), "upper": np.where(H > 0, H * f, 0.0)}, index=part.index))
    return pd.concat(parts)


# -- Cox proportional hazards -----------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class FittedCoxPH:
    """Cox's proportional hazards regression by partial likelihood (statsmodels' PHReg)."""

    duration: str
    event: str
    names: tuple[str, ...]
    values: np.ndarray
    cov: np.ndarray = field(repr=False)
    loglike: float = 0.0
    loglike_null: float = 0.0
    nobs: int = 0
    events: int = 0
    ties: str = "breslow"
    cov_type: str = "hessian"
    cluster: str | None = None
    strata: str | None = None
    entry: str | None = None
    baseline: pd.DataFrame | None = field(default=None, repr=False)        # stratum, time: cumulative hazard, survival
    schoenfeld: pd.DataFrame | None = field(default=None, repr=False)      # rows with events: time and the residuals
    naive_cov: np.ndarray | None = field(default=None, repr=False)         # the inverse Hessian (for the PH test)
    km: pd.Series | None = field(default=None, repr=False)                 # the whole sample's Kaplan-Meier estimate (the "km" transform)
    provenance: Any = field(default=None, repr=False)
    design: dict[str, Any] | None = field(default=None, repr=False)      # time, event, entry (as used), X, strata codes: for the curves
    id: str | None = None                                                # the subject, with counting-process data
    subjects: int = 0

    stage = "estimate"
    next_steps = (("Survival curves…", "CoxCurves", "fit", "estimate"),)

    def survival_curves(self, at: Any = None, alpha: float = 0.05, interval: Literal["log-log", "log", "plain"] = "log-log") -> CoxSurvivalCurves:
        """Survival curves S(t | x) = exp(-H0(t) exp(x'beta)) at covariate profiles, with pointwise intervals by the delta
        method over beta and the baseline hazard (Tsiatis' variance). ``at``: {regressor: value or list of values},
        every combination a profile (``{"age": [40, 60], "treated": [0, 1]}``: four); regressors not given at their
        sample means; None: one profile at the means. Also a DataFrame, a row per profile. See ``cox_survival_curves``."""
        return cox_survival_curves(self, at=at, alpha=alpha, interval=interval)

    @property
    def params(self) -> Any:
        from .estimation.params import PointEstimate

        return PointEstimate(self.names, np.asarray(self.values, float), np.asarray(self.cov, float))

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    @property
    def stats(self) -> dict[str, float]:
        k = len(self.values)
        lr = 2 * (self.loglike - self.loglike_null)
        return {"nobs": float(self.nobs), "events": float(self.events), "loglike": self.loglike, "loglike_null": self.loglike_null,
                "lr": lr, "lr_pvalue": float(sps.chi2.sf(lr, k)), "aic": -2 * self.loglike + 2 * k}

    def hazard_ratios(self, alpha: float = 0.05) -> pd.DataFrame:
        b, s = np.asarray(self.values), self.se
        q = float(sps.norm.ppf(1 - alpha / 2))
        return pd.DataFrame({"hazard ratio": np.exp(b), "lower": np.exp(b - q * s), "upper": np.exp(b + q * s)},
                            index=pd.Index(self.names, name="parameter"))

    def ph_test(self, transform: Literal["km", "rank", "identity", "log"] = "km") -> Table:
        """Grambsch and Therneau's test of proportional hazards for each regressor and globally: the scaled Schoenfeld
        residuals against ``transform`` of the event times (the approximation of R's cox.zph before version 3, and
        lifelines'). A small p-value says the regressor's effect changes over time."""
        if transform not in ("km", "rank", "identity", "log"):
            raise SpecificationError(f"transform is 'km', 'rank', 'identity' or 'log', not {transform!r}")
        r = self.schoenfeld[list(self.names)].to_numpy(float)
        tt = self.schoenfeld["time"].to_numpy(float)
        ok = np.all(np.isfinite(r), axis=1)
        r, tt = r[ok], tt[ok]
        order = np.argsort(tt, kind="stable")
        r, tt = r[order], tt[order]
        if transform == "identity":
            g = tt
        elif transform == "log":
            g = np.log(tt)
        elif transform == "rank":
            g = np.arange(1, len(tt) + 1, dtype=float)
        else:
            g = 1 - self._km_at(tt)
        V = np.asarray(self.naive_cov if self.naive_cov is not None else self.cov, float)
        d = len(tt)
        gc = g - g.mean()
        scaled = d * r @ V + np.asarray(self.values)
        test = gc @ scaled
        stat = test**2 / (d * np.diag(V) * (gc @ gc))
        u = gc @ r
        glob = float(u @ V @ u) * d / (gc @ gc)
        k = len(self.names)
        rows = [[float(s), 1.0, float(sps.chi2.sf(s, 1))] for s in stat] + [[glob, float(k), float(sps.chi2.sf(glob, k))]]
        notes = (f"Grambsch-Therneau tests of proportional hazards: scaled Schoenfeld residuals against {transform} of time "
                 f"({d} events); the approximation R's survival package used before version 3 and lifelines use.",
                 "A small p-value: the regressor's effect on the hazard changes over time.")
        return Table(["chi-squared", "df", "p-value"], rows, index=[*self.names, "global"], index_name="regressor",
                     title=f"Proportional hazards: {self.duration}", notes=notes)

    def _km_at(self, times: np.ndarray) -> np.ndarray:
        """The Kaplan-Meier estimate of the whole sample at ``times`` (right-continuous), for the "km" transform."""
        km = self.km
        k = np.searchsorted(km.index.to_numpy(float), times, side="right") - 1
        return np.where(k >= 0, km.to_numpy(float)[np.maximum(k, 0)], 1.0)

    def summary(self) -> Table:
        st = self.stats
        cov_text = {"hessian": "Standard errors from the inverse Hessian.", "robust": "Robust (sandwich) standard errors, each subject its own cluster.",
                    "cluster": f"Standard errors clustered by {self.cluster}."}[self.cov_type]
        who = f"{self.subjects} subjects in {self.nobs} spells (counting process, by {self.id})" if self.id else f"{self.nobs} subjects"
        if self.id:
            cov_text = cov_text.replace("each subject its own cluster", f"clustered by {self.id}")
        entry = (f"; spells from {self.entry}, at risk in (start, stop]" if self.id
                 else f"; entry at {self.entry} (left truncation), at risk in ({self.entry}, {self.duration}]" if self.entry else "")
        notes = [f"Cox proportional hazards of {self.duration} (event: {self.event}); {who}, {self.events} events; "
                 f"{'Efron' if self.ties == 'efron' else 'Breslow'}'s handling of tied event times"
                 + (f"; strata {self.strata}" if self.strata else "") + entry + ".",
                 f"Log partial likelihood: {self.loglike:.4f} (all zero: {self.loglike_null:.4f}); LR test {st['lr']:.4f} on {len(self.values)} df, "
                 f"p = {st['lr_pvalue']:.4g}.", "exp(coefficient) is the hazard ratio.", cov_text]
        from ._capture import with_status

        notes = with_status(notes, getattr(self, "provenance", None))  # did not converge; warnings
        return _micro.coefficient_table(self.names, self.values, self.se, f"Cox proportional hazards: {self.duration}", notes)

    def plot(self) -> Any:
        from .figures import PALETTE, Figure, Line, Panel

        layers = []
        for i, (s, part) in enumerate(self.baseline.groupby(level="stratum", sort=False)):
            t = part.index.get_level_values("time").to_numpy(float)
            layers.append(Line(_step(t, part["survival"].to_numpy()), label=str(s) if self.strata else "baseline survival",
                               color=PALETTE[i % len(PALETTE)], step=True))
        return Figure((Panel(tuple(layers), title="Baseline survival (every regressor 0)", ylabel="survival", xlabel=self.duration),))

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.summary().to_frame()

    def __repr__(self) -> str:
        return f"<FittedCoxPH {self.duration}: {dict(zip(self.names, np.round(self.values, 4)))}>"


@maturity("beta")
@api("pymetrix:cox_ph")
def cox_ph(data: Dataset, duration: str, event: str, regressors: Sequence[str], entry: str | None = None, strata: str | None = None,
           ties: Literal["breslow", "efron"] = "breslow", cov: Literal["hessian", "robust", "cluster"] = "hessian",
           cluster: str | None = None, id: str | None = None) -> FittedCoxPH:
    """Cox's proportional hazards regression of ``duration`` (``event`` 1 for the event, 0 censored) on
    ``regressors``, by partial likelihood with ``ties`` "breslow" or "efron"; ``entry`` for left truncation and
    ``strata`` for a baseline hazard per stratum. ``cov``: the inverse Hessian, "robust" (each subject its own
    cluster) or "cluster" (by ``cluster``). With ``entry``, a subject is at risk in (entry, duration], as R's coxph and
    Stata's stcox (an entry must be before the end), and robust or clustered errors are Lin and Wei's sandwich from
    those risk sets.

    Time-varying covariates: give the data in counting-process form, a row per subject and spell of constant
    covariates, with ``entry`` the spell's start, ``duration`` its stop and ``event`` 1 only if the event ends it, and
    ``id`` the subject. Each row is at risk in (start, stop], as R's coxph and Stata's stcox (so a spell starting at
    an event time is not at risk then); a subject's spells must not overlap; "robust" clusters on the subject."""
    from statsmodels.duration.hazard_regression import PHReg
    from statsmodels.duration.survfunc import SurvfuncRight

    from ._capture import capture

    regressors = _micro.names(regressors)
    if not regressors:
        raise SpecificationError("the Cox model needs at least one regressor")
    if ties not in ("breslow", "efron"):
        raise SpecificationError(f"ties is 'breslow' or 'efron', not {ties!r}")
    if cov not in ("hessian", "robust", "cluster"):
        raise SpecificationError(f"cov is 'hessian', 'robust' or 'cluster', not {cov!r}")
    if cov == "cluster" and not cluster:
        raise SpecificationError("cov='cluster' needs cluster= (the series whose values are the clusters)")
    if id and not entry:
        raise SpecificationError("id= is for counting-process data (a row per spell): give entry= too, the spells' start times")
    frame = _read(data, duration, event, [*regressors, entry or "", strata or "", cluster or "", id or ""], "Cox model")
    t = frame[duration].to_numpy(float)
    d = frame[event].to_numpy(float)
    X = _micro.numeric(frame, regressors, "Cox model")
    e = frame[entry].to_numpy(float) if entry else None
    subjects = len(t)
    if id:
        e = _counting_process(frame, id, entry, duration, e, t)
        subjects = int(frame[id].nunique())
    elif e is not None:
        if (e >= t).any():
            raise SpecificationError(f"{entry} is at or after {duration} for some subjects: a subject is at risk in "
                                     f"({entry}, {duration}], so entry must be before the end")
        e = _at_risk_after(e)
    if d.sum() == 0:
        raise SpecificationError(f"no events: {event} is 0 for every subject")
    if np.linalg.matrix_rank(X - X.mean(axis=0)) < X.shape[1]:
        raise SpecificationError("the regressors are collinear, or one is constant (the baseline hazard absorbs a constant)")
    st = frame[strata].to_numpy(object) if strata else None
    with capture() as caught:
        model = PHReg(t, X, status=d, entry=e, strata=None if st is None else pd.factorize(st)[0], ties=ties)
        robust_groups = pd.factorize(frame[id])[0] if id else np.arange(len(t))
        groups = None if cov == "hessian" else (robust_groups if cov == "robust" else pd.factorize(frame[cluster])[0])
        res = model.fit(groups=groups)
        naive = model.fit() if groups is not None else res
        beta = np.asarray(res.params, float)
        V = np.asarray(res.cov_params(), float)
        ll, ll0 = float(model.loglike(beta)), float(model.loglike(np.zeros(len(beta))))
        names_s = [str(s) for s in pd.factorize(st)[1]] if st is not None else ["all"]
        parts = []
        for s, (tt, H, S) in zip(names_s, res.baseline_cumulative_hazard):
            parts.append(pd.DataFrame({"cumulative hazard": H, "survival": S},
                                      index=pd.MultiIndex.from_arrays([[s] * len(tt), np.asarray(tt, float)], names=["stratum", "time"])))
        baseline = pd.concat(parts)
        sf = SurvfuncRight(t, d, entry=e)
        km = pd.Series(np.asarray(sf.surv_prob, float), index=np.asarray(sf.surv_times, float))
        sch = np.asarray(res.schoenfeld_residuals, float)
        ev = d == 1
        schoenfeld = pd.DataFrame(sch[ev], columns=regressors, index=frame.index[ev])
        schoenfeld.insert(0, "time", t[ev])
    spec = {"duration": duration, "event": event, "regressors": regressors, "entry": entry, "strata": strata, "ties": ties, "cov": cov,
            "cluster": cluster, "id": id}
    prov = _micro.provenance(spec, data, frame, [duration, event, *regressors], caught,
                             {"type": "Cox proportional hazards", "estimation": "partial likelihood", "ties": ties})
    import dataclasses

    prov = dataclasses.replace(prov, backend=_backend())
    codes = pd.factorize(st)[0] if st is not None else np.zeros(len(t), int)
    design = {"time": t, "event": d, "entry": np.zeros(len(t)) if e is None else e, "X": X, "strata": codes, "stratum_names": names_s}
    if groups is not None and (e is not None or not np.all(np.isfinite(V))):
        # statsmodels' score residuals keep a row in the risk set before its entry time (they never take rows out), so
        # with entry times its sandwich is wrong: Lin and Wei's, from the residuals with the right risk sets (without
        # entry times the two are the same, and statsmodels' is kept, except where it is NaN: a subject censored before
        # its stratum's first event time has an undefined residual there, where it is zero)
        U = score_residuals(design, beta)
        U = pd.DataFrame(U).groupby(groups).sum().to_numpy()
        N = np.asarray(naive.cov_params(), float)
        V = N @ (U.T @ U) @ N
    return FittedCoxPH(duration, event, tuple(regressors), beta, V, ll, ll0, len(t), int(d.sum()), ties, cov, cluster, strata, entry,
                       baseline, schoenfeld, np.asarray(naive.cov_params(), float), km, prov, design, id, subjects)


def score_residuals(design: dict[str, Any], beta: np.ndarray) -> np.ndarray:
    """Each row's score residual sum_j [row at risk at t_j] (x - xbar_j)(dN_j - exp(x'beta) d_j / W_j), Breslow's form
    (as statsmodels' for either ties), the risk set at t_j the rows with entry <= t_j <= stop (entry as fitted), by stratum."""
    t, d, e, X, codes = design["time"], design["event"], design["entry"], design["X"], design["strata"]
    w = np.exp((X - X.mean(axis=0)) @ beta)
    out = np.zeros_like(X)
    for k in np.unique(codes):
        rows = np.flatnonzero(codes == k)
        ts, ds, es, Xs, ws = t[rows], d[rows], e[rows], X[rows], w[rows]
        for tj in np.unique(ts[ds == 1]):
            risk = (es <= tj) & (ts >= tj)
            dead = (ts == tj) & (ds == 1)
            W = ws[risk].sum()
            xbar = ws[risk] @ Xs[risk] / W
            m = dead[risk] - ws[risk] * dead.sum() / W
            out[rows[risk]] += (Xs[risk] - xbar) * m[:, None]
    return out


def _counting_process(frame: pd.DataFrame, id: str, entry: str, duration: str, e: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Checks counting-process rows (start < stop, a subject's spells not overlapping) and gives the entry times to
    pass to statsmodels so that each row is at risk in (start, stop] (``_at_risk_after``)."""
    if (e >= t).any():
        raise SpecificationError(f"each spell needs {entry} before {duration} (a spell of length zero is never at risk)")
    order = np.lexsort((e, pd.factorize(frame[id])[0]))
    ids = pd.factorize(frame[id])[0][order]
    same = ids[1:] == ids[:-1]
    if (e[order][1:][same] < t[order][:-1][same]).any():
        raise SpecificationError(f"a subject's spells overlap: each {entry} must be at or after the {duration} of the subject's spell before")
    return _at_risk_after(e)


def _at_risk_after(e: np.ndarray) -> np.ndarray:
    """Entry times to pass to statsmodels so that a row is at risk in (entry, stop], as R's coxph and Stata's stcox:
    statsmodels counts a row at risk at its entry time, so the entry moves to the next floating-point number above it
    (exactly: at risk at t_j iff entry < t_j)."""
    return np.nextafter(e, np.inf)


# -- Cox survival curves at covariate profiles ------------------------------------------------------------------------

def profiles(at: Any, names: Sequence[str], means: np.ndarray) -> pd.DataFrame:
    """Covariate profiles, a row each: ``at`` {name: value or list}, every combination, the other names at ``means``;
    a DataFrame, a row per profile (missing names at their means); None: the means. Rows are labelled "age=40, treated=1"."""
    import itertools

    names = list(names)
    base = dict(zip(names, np.asarray(means, float)))
    if at is None:
        rows, given = [base], []
    elif isinstance(at, pd.DataFrame):
        given = [str(c) for c in at.columns]
        rows = [{**base, **{str(k): float(v) for k, v in r.items()}} for r in at.to_dict("records")]
    elif isinstance(at, dict):
        given = [str(k) for k in at]
        lists = [list(np.atleast_1d(v)) for v in at.values()]
        if any(not v for v in lists):
            raise SpecificationError("each profile value list needs at least one value")
        rows = [{**base, **dict(zip(given, map(float, combo)))} for combo in itertools.product(*lists)]
    else:
        raise SpecificationError("at is a dict {regressor: value or list of values}, a DataFrame of profiles, or None (the means)")
    unknown = [g for g in given if g not in base]
    if unknown:
        raise SpecificationError(f"at: {', '.join(map(repr, unknown))} not among the regressors ({', '.join(names)})")
    labels = [", ".join(f"{g}={r[g]:g}" for g in given) or "means" for r in rows]
    if len(set(labels)) < len(labels):
        raise SpecificationError("at: the same profile is given twice")
    return pd.DataFrame(rows, index=pd.Index(labels, name="profile"))[names]


def _breslow_increments(fit: FittedCoxPH) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Per stratum: the event times t_j, d_j/W_j, d_j/W_j^2 and d_j xbar_j/W_j (risk-set sums W_j of exp(x'beta), with
    the regressors centred at their means, and the risk set's weighted means xbar_j), and the centre."""
    D = fit.design
    if D is None:
        raise SpecificationError("this Cox fit does not keep its data (it was saved by an older version): fit it again")
    t, d, e, X, codes = D["time"], D["event"], D["entry"], D["X"], D["strata"]
    beta = np.asarray(fit.values, float)
    centre = X.mean(axis=0)
    w = np.exp((X - centre) @ beta)
    out = []
    for k, sname in enumerate(D["stratum_names"]):
        rows = codes == k
        ts, ds, es, Xs, ws = t[rows], d[rows], e[rows], X[rows], w[rows]
        uft = np.unique(ts[ds == 1])
        dH, dV, dQ = np.empty(len(uft)), np.empty(len(uft)), np.empty((len(uft), X.shape[1]))
        for j, tj in enumerate(uft):
            risk = (es <= tj) & (ts >= tj)                       # entry times as fitted: at risk at t_j iff entry <= t_j <= stop
            W = ws[risk].sum()
            dj = float(((ts == tj) & (ds == 1)).sum())
            dH[j], dV[j], dQ[j] = dj / W, dj / W**2, dj / W * (ws[risk] @ Xs[risk]) / W
        out.append((sname, uft, dH, dV, dQ, centre))
    return out


@dataclass(frozen=True, eq=False)
class CoxSurvivalCurves:
    """Survival curves after Cox's model at covariate profiles, with pointwise intervals (the delta method)."""

    duration: str
    profiles: pd.DataFrame                # a row per profile: the regressors' values
    table: pd.DataFrame                   # profile, stratum, time: cumulative hazard, its std err, survival, std err, lower, upper
    alpha: float = 0.05
    interval: str = "log-log"
    strata: str | None = None
    provenance: Any = field(default=None, repr=False)

    stage = "estimate"

    def survival_at(self, times: Sequence[float]) -> pd.DataFrame:
        """S(t | x) and its interval at chosen times (right-continuous steps), by profile and stratum."""
        out = []
        for (p, s), part in self.table.groupby(level=["profile", "stratum"], sort=False):
            tt = part.index.get_level_values("time").to_numpy(float)
            for x in times:
                k = np.searchsorted(tt, float(x), side="right") - 1
                row = part.iloc[k] if k >= 0 else None
                out.append({"profile": p, "stratum": s, "time": float(x), "survival": 1.0 if row is None else row["survival"],
                            "lower": 1.0 if row is None else row["lower"], "upper": 1.0 if row is None else row["upper"]})
        return pd.DataFrame(out).set_index(["profile", "stratum", "time"])

    def medians(self) -> pd.DataFrame:
        """Median survival at each profile (the first time S(t | x) is at or below 0.5) and its interval (where the
        interval's limits reach 0.5); NaN where the curve, or a limit, stays above 0.5."""
        rows = []
        for (p, s), part in self.table.groupby(level=["profile", "stratum"], sort=False):
            tt = part.index.get_level_values("time").to_numpy(float)

            def first(col: str, part: pd.DataFrame = part, tt: np.ndarray = tt) -> float:
                hit = np.nonzero(part[col].to_numpy(float) <= 0.5)[0]
                return float(tt[hit[0]]) if len(hit) else np.nan

            rows.append({"profile": p, "stratum": s, "median": first("survival"), "median lower": first("lower"), "median upper": first("upper")})
        return pd.DataFrame(rows).set_index(["profile", "stratum"])

    def summary(self) -> Table:
        m = self.medians().reset_index("stratum")
        frame = self.profiles.join(m, how="inner")
        cols = [*self.profiles.columns, "median", "median lower", "median upper"]
        level = f"{100 * (1 - self.alpha):g}%"
        notes = ["Survival S(t | x) = exp(-H0(t) exp(x'beta)) after Cox's model, at each profile (regressors not given at their means).",
                 "H0 is Breslow's estimate of the baseline cumulative hazard (whichever ties), right-continuous at the event times.",
                 f"Pointwise {level} intervals on the {self.interval} scale, from the delta method over beta and the baseline hazard "
                 "(Tsiatis' variance).",
                 "Median survival: the first event time with S(t | x) <= 0.5; its interval where the interval's limits reach 0.5."]
        index = [f"{i} ({s})" if self.strata else str(i) for i, s in zip(frame.index, frame["stratum"])]
        rows = frame[cols].to_numpy(float).tolist()
        return Table(cols, rows, index=index, index_name="profile", title=f"Cox survival curves: {self.duration}", notes=tuple(notes))

    def plot(self) -> Any:
        from .figures import PALETTE, Band, Figure, Line, Panel

        layers = []
        for i, ((p, s), part) in enumerate(self.table.groupby(level=["profile", "stratum"], sort=False)):
            t = part.index.get_level_values("time").to_numpy(float)
            color = PALETTE[i % len(PALETTE)]
            label = f"{p} ({s})" if self.strata else str(p)
            layers.append(Band(_step(t, part["lower"].to_numpy()), _step(t, part["upper"].to_numpy()), color=color, step=True))
            layers.append(Line(_step(t, part["survival"].to_numpy()), label=label, color=color, step=True))
        title = f"Cox survival curves (pointwise {100 * (1 - self.alpha):g}% intervals)"
        return Figure((Panel(tuple(layers), title=title, ylabel="survival", xlabel=self.duration),))

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.table

    def __repr__(self) -> str:
        return f"<CoxSurvivalCurves {self.duration}: {len(self.profiles)} profile(s)>"


@maturity("beta")
@api("pymetrix:cox_survival_curves")
def cox_survival_curves(fit: FittedCoxPH, at: Any = None, alpha: float = 0.05,
                        interval: Literal["log-log", "log", "plain"] = "log-log") -> CoxSurvivalCurves:
    """Survival curves after Cox's model at covariate profiles: S(t | x) = exp(-H0(t) exp(x'beta)), H0 Breslow's
    baseline cumulative hazard (right-continuous), with pointwise intervals on the ``interval`` scale from Tsiatis'
    variance of H(t | x) = exp(x'beta) H0(t), which the delta method takes over beta and the baseline hazard:

        Var H(t | x) = exp(2 x'beta) sum_{t_j <= t} d_j / W_j^2 + q(t)' V q(t),
        q(t) = exp(x'beta) sum_{t_j <= t} (x - xbar_j) d_j / W_j,

    W_j the risk set's sum of exp(x_i'beta), xbar_j its weighted mean of x, V the fit's covariance of beta. ``at``:
    {regressor: value or list}, every combination a profile, the others at their sample means; a DataFrame of
    profiles; or None (the means). With strata, a curve per profile and stratum."""
    if not isinstance(fit, FittedCoxPH):
        raise SpecificationError("survival curves are for a Cox fit (cox_ph)")
    if interval not in ("log-log", "log", "plain"):
        raise SpecificationError(f"interval is 'log-log', 'log' or 'plain', not {interval!r}")
    if not 0 < alpha < 1:
        raise SpecificationError("alpha is between 0 and 1")
    increments = _breslow_increments(fit)
    prof = profiles(at, fit.names, fit.design["X"].mean(axis=0))
    beta, V = np.asarray(fit.values, float), np.asarray(fit.cov, float)
    parts = []
    for sname, uft, dH, dV, dQ, centre in increments:
        cH, cV, cQ = np.cumsum(dH), np.cumsum(dV), np.cumsum(dQ, axis=0)
        for label, x in zip(prof.index, prof.to_numpy(float)):
            r = float(np.exp((x - centre) @ beta))
            H = r * cH
            q = r * (np.outer(cH, x) - cQ)                       # exp(x'beta) sum (x - xbar_j) d_j / W_j
            var = r**2 * cV + np.einsum("ij,jk,ik->i", q, V, q)
            S = np.exp(-H)
            se_H = np.sqrt(var)
            lo, hi = pointwise_interval(S, S * se_H, alpha, interval)
            idx = pd.MultiIndex.from_arrays([[label] * len(uft), [sname] * len(uft), uft], names=["profile", "stratum", "time"])
            parts.append(pd.DataFrame({"cumulative hazard": H, "hazard std err": se_H, "survival": S, "std err": S * se_H,
                                       "lower": lo, "upper": hi}, index=idx))
    return CoxSurvivalCurves(fit.duration, prof, pd.concat(parts), alpha, interval, fit.strata, fit.provenance)


# -- Competing risks: Aalen-Johansen cumulative incidence -------------------------------------------------------------

def aalen_johansen(t: np.ndarray, cause: np.ndarray, causes: Sequence[float], entry: np.ndarray | None = None) -> dict[str, Any]:
    """The Aalen-Johansen cumulative incidence of each cause at the distinct event times (any cause), with the
    delta-method (Greenwood-type) variance of Marubini and Valsecchi. At risk at t_j: entry < t_j <= t (as Kaplan-Meier)."""
    e = np.zeros(len(t)) if entry is None else entry
    times = np.unique(t[cause != 0])
    n = np.array([((e < tj) & (t >= tj)).sum() for tj in times], float)
    d = np.array([((t == tj) & (cause != 0)).sum() for tj in times], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.cumprod(1 - d / n)
        lagS = np.r_[1.0, S[:-1]]
        A = np.where(n > d, d / (n * (n - d)), 0.0)                  # n = d: everyone fails, F stops changing after
    out = {"times": times, "at risk": n, "events": d, "survival": S}
    for k in causes:
        dk = np.array([((t == tj) & (cause == k)).sum() for tj in times], float)
        F = np.cumsum(lagS * dk / n)
        B = lagS**2 * dk * (n - dk) / n**3
        C = lagS * dk / n**2
        # sum_{j<=m} (F_m - F_j)^2 A_j + B_j - 2 (F_m - F_j) C_j, by cumulative sums
        var = (F**2 * np.cumsum(A) - 2 * F * np.cumsum(F * A) + np.cumsum(F**2 * A) + np.cumsum(B)
               - 2 * (F * np.cumsum(C) - np.cumsum(F * C)))
        out[k] = (dk, F, np.sqrt(np.maximum(var, 0.0)))
    return out


@dataclass(frozen=True, eq=False)
class FittedCumulativeIncidence:
    """Cumulative incidence functions of competing risks (Aalen-Johansen), by cause and group."""

    duration: str
    event: str
    table: pd.DataFrame                  # group, cause, time: at risk, events (cause), events (all), survival, incidence, std err, lower, upper
    causes: tuple[Any, ...]
    group: str | None = None
    alpha: float = 0.05
    entry: str | None = None
    provenance: Any = field(default=None, repr=False)

    stage = "estimate"

    def incidence_table(self, cause: Any = None, group: Any = None) -> pd.DataFrame:
        """The estimates at each event time, of one cause and group (or all)."""
        out = self.table
        if group is not None:
            out = out.xs(group, level="group", drop_level=False)
        if cause is not None:
            out = out.xs(cause, level="cause", drop_level=False)
        return out

    def incidence_at(self, times: Sequence[float]) -> pd.DataFrame:
        """F_k(t) and its interval at chosen times (right-continuous steps), by group and cause."""
        out = []
        for (g, k), part in self.table.groupby(level=["group", "cause"], sort=False):
            tt = part.index.get_level_values("time").to_numpy(float)
            for x in times:
                j = np.searchsorted(tt, float(x), side="right") - 1
                row = part.iloc[j] if j >= 0 else None
                out.append({"group": g, "cause": k, "time": float(x), "incidence": 0.0 if row is None else row["incidence"],
                            "lower": 0.0 if row is None else row["lower"], "upper": 0.0 if row is None else row["upper"]})
        return pd.DataFrame(out).set_index(["group", "cause", "time"])

    def summary(self) -> Table:
        rows, index = [], []
        for (g, k), part in self.table.groupby(level=["group", "cause"], sort=False):
            last = part.iloc[-1]
            rows.append([float(part["events"].sum()), float(part.index.get_level_values("time")[-1]), float(last["incidence"]),
                         float(last["std err"]), float(last["lower"]), float(last["upper"])])
            index.append(f"{g}: {k}" if self.group else str(k))
        level = f"{100 * (1 - self.alpha):g}%"
        notes = (f"Aalen-Johansen cumulative incidence of each cause of {self.event} in {self.duration} (0: censored)"
                 + (f", by {self.group}" if self.group else "") + (f"; entry at {self.entry} (left truncation)" if self.entry else "") + ".",
                 "F_k(t) = sum_{t_j <= t} S(t_j-) d_kj / n_j: S the Kaplan-Meier estimate of surviving every cause; the causes' incidences and S add to 1.",
                 f"Delta-method (Greenwood-type) standard errors (Marubini and Valsecchi); pointwise {level} intervals on the log(-log) scale.",
                 "Each row: the incidence by the last event time.")
        return Table(["events", "last time", "incidence", "std err", "lower", "upper"], rows, index=index,
                     index_name=f"{self.group}: cause" if self.group else "cause", title=f"Cumulative incidence: {self.duration}", notes=notes)

    def plot(self) -> Any:
        from .figures import PALETTE, Band, Figure, Line, Panel

        panels = []
        for g, gpart in self.table.groupby(level="group", sort=False):
            layers = []
            for i, (k, part) in enumerate(gpart.groupby(level="cause", sort=False)):
                t = part.index.get_level_values("time").to_numpy(float)
                color = PALETTE[i % len(PALETTE)]
                layers.append(Band(_step(t, part["lower"].to_numpy(), 0.0), _step(t, part["upper"].to_numpy(), 0.0), color=color, step=True))
                layers.append(Line(_step(t, part["incidence"].to_numpy(), 0.0), label=f"cause {k}", color=color, step=True))
            title = f"{self.group} = {g}" if self.group else f"Cumulative incidence (pointwise {100 * (1 - self.alpha):g}% intervals)"
            panels.append(Panel(tuple(layers), title=title, ylabel="cumulative incidence", xlabel=self.duration))
        return Figure(tuple(panels), columns=min(2, len(panels)))

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.table

    def __repr__(self) -> str:
        return f"<FittedCumulativeIncidence {self.duration}: causes {', '.join(map(str, self.causes))}>"


@maturity("beta")
@api("pymetrix:cumulative_incidence")
def cumulative_incidence(data: Dataset, duration: str, event: str, group: str | None = None, entry: str | None = None,
                         alpha: float = 0.05) -> FittedCumulativeIncidence:
    """Competing risks: the Aalen-Johansen cumulative incidence function of each cause, F_k(t), the probability of
    failing from cause k by t when other causes compete. ``event`` codes the cause: 0 censored, each other value a
    cause. By ``group``; ``entry`` for left truncation. Delta-method (Greenwood-type) standard errors (Marubini and
    Valsecchi, as Stata's stcompet and lifelines' AalenJohansenFitter) and pointwise log(-log) intervals."""

    from ._capture import capture

    if not 0 < alpha < 1:
        raise SpecificationError("alpha is between 0 and 1")
    frame = _micro.columns(data, [duration, event, *[o for o in (group, entry) if o]], "Cumulative incidence")
    if not len(frame):
        raise SpecificationError(f"Cumulative incidence: no rows with {duration} and {event}")
    t = _micro.numeric(frame, [duration], "Cumulative incidence")[:, 0]
    cause = _micro.numeric(frame, [event], "Cumulative incidence")[:, 0]
    if (t < 0).any():
        raise SpecificationError(f"{duration} must not be negative")
    if (cause < 0).any() or (cause != np.round(cause)).any():
        raise SpecificationError(f"{event} codes the cause: 0 for censored, 1, 2, ... for the causes")
    causes = tuple(int(k) for k in np.unique(cause[cause != 0]))
    if not causes:
        raise SpecificationError(f"no events: {event} is 0 for every subject")
    e = _micro.numeric(frame, [entry], "Cumulative incidence")[:, 0] if entry else None
    if e is not None and (e > t).any():
        raise SpecificationError(f"{entry} is after {duration} for some subjects: entry must be at or before the end")
    gv = frame[group].to_numpy(object) if group else np.full(len(t), "all", object)
    labels = sorted(pd.unique(gv), key=str)
    parts = []
    with capture() as caught:
        for g in labels:
            sel = gv == g
            aj = aalen_johansen(t[sel], cause[sel], causes, None if e is None else e[sel])
            m = len(aj["times"])
            for k in causes:
                dk, F, se = aj[k]
                lo, hi = pointwise_interval(F, se, alpha, "log-log")
                lo, hi = np.where(F <= 0, 0.0, lo), np.where(F <= 0, 0.0, hi)
                idx = pd.MultiIndex.from_arrays([[g] * m, [k] * m, aj["times"]], names=["group", "cause", "time"])
                parts.append(pd.DataFrame({"at risk": aj["at risk"], "events": dk, "events (all)": aj["events"], "survival": aj["survival"],
                                           "incidence": F, "std err": se, "lower": lo, "upper": hi}, index=idx))
    table = pd.concat(parts)
    spec = {"duration": duration, "event": event, "group": group, "entry": entry, "alpha": alpha}
    prov = _micro.provenance(spec, data, frame, [duration, event], caught, {"type": "Cumulative incidence", "estimation": "Aalen-Johansen"})
    return FittedCumulativeIncidence(duration, event, table, causes, group, alpha, entry, prov)
