"""Monetary policy rule benchmarks: the policy rate that simple rules prescribe, period by period, the range across
them and how far the actual rate is from each, as the Federal Reserve's Monetary Policy Report and other central banks
publish them.

    rules = policy_rules(data, rate="ffr", inflation="core_pce4", gap="output_gap", neutral_rate=0.75)
    rules = policy_rules(data, rate="ffr", inflation="core_pce4", unemployment="ur", long_run_unemployment=4.2)
    rules.prescriptions                  # a column per rule
    rules.to_frame()                     # the actual rate, each rule, and the range (low, median, high)
    rules.deviations                     # the actual rate less each rule's prescription
    rules.plot()                         # the actual rate with each rule's line and the shaded range

    filtered = templates.qpm().system().filter(Dataset.example("sample_open_economy"))
    policy_rules(filtered, rate="rs", inflation="pi4", gap="y_gap", inflation_target="pi_tar", neutral_rate="rr_bar")

The rules (R the policy rate, r* the neutral real rate, pi four-quarter inflation, pi* the objective, gap the output gap,
in percent; with the unemployment rate u and its longer-run level u*, the gap is ``okun * (u* - u)``, Okun's law with
the factor 2 the Monetary Policy Report's coefficients imply):

- Taylor (1993):            R = r* + pi + 0.5 (pi - pi*) + 0.5 gap
- balanced approach:        R = r* + pi + 0.5 (pi - pi*) + 1.0 gap
- adjusted Taylor (1993):   R = max(Taylor - Z, ELB), Z the shortfall of accommodation at the lower bound still to make up
- inertial:                 R = 0.85 R[-1] + 0.15 (balanced approach)
- first difference:         R = R[-1] + 0.5 (pi - pi*) + 0.5 (gap - gap four quarters earlier); with the unemployment rate,
                            R[-1] + 0.5 (pi - pi*) - (u - u four quarters earlier)

The first four as the Monetary Policy Report of July 2026 states them (Box 4, Table A; the gap in unemployment terms);
the inertial rule as the Board's *Monetary Policy: Principles and Practice* page "Policy rules and how policymakers use
them" (last updated 8 March 2018) states it, on the balanced-approach prescription. R[-1] is the actual rate a period
earlier: each period's prescription takes the prevailing conditions as given, as the Report's figures do.

Z, the adjusted rule's make-up term (Reifschneider and Williams 2000), is in the Report's words "the cumulative sum of
past deviations of the federal funds rate from the prescriptions of the Taylor (1993) rule when that rule prescribes
setting the federal funds rate below an effective lower bound": from the first period the Taylor rule is below the
bound, Z[t+1] = max(0, Z[t] + R[t] - Taylor[t]), with R the actual rate, until the shortfall has been made up (Z back
to zero). It grows while the rule is below the rate (held at the bound), falls once the rule is above it, and is zero
otherwise.
This reading reproduces the published prescriptions of the Report (July 2026, Figure A) and of the Board's page (March
2018, Figure 1) to their rounding.

Real time: with ``vintages`` (VintageTable, one per series, matched by the series' name), each period's prescription
uses the data as they stood then: by default each figure as first published (the vintage in which period t first
appears, and the earlier periods as that vintage had them), or, with ``vintage_lag`` days, the vintage in force that
many days after the period ended.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from ._api import api
from ._calendar import calendar_grid
from .errors import SpecificationError
from ._maturity import maturity

if TYPE_CHECKING:
    from .figures import Figure
    from .output import Table

__all__ = ["RULES", "PolicyRules", "policy_rules"]

RULES = ("taylor", "balanced_approach", "adjusted_taylor", "inertial", "first_difference")
RULE_LABELS = {"taylor": "Taylor (1993)", "balanced_approach": "Balanced approach", "adjusted_taylor": "Adjusted Taylor (1993)",
               "inertial": "Inertial", "first_difference": "First difference"}
_MPR = "Federal Reserve, Monetary Policy Report, July 2026, Box 4, Table A"
_PRINCIPLES = "Federal Reserve Board, Policy Rules and How Policymakers Use Them (Principles and Practice), 8 March 2018"
_CUSTOM_KEYS = {"inflation": 0.5, "gap": 0.5, "smoothing": 0.0, "difference": False}
# the MPR's colours are not published; these are the house's categorical colours, the actual rate in black
_COLOURS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#999999")


# -- inputs ------------------------------------------------------------------------------------------------------------


def _per_year(index: pd.Index, per_year: int | None) -> int:
    if per_year is not None:
        if int(per_year) < 1:
            raise SpecificationError("per_year is the number of periods in a year (4 for quarterly data), at least 1")
        return int(per_year)
    freq = getattr(index, "freqstr", None) or ""
    kind = freq.split("-")[0].upper()
    for prefix, n in (("Q", 4), ("M", 12), ("A", 1), ("Y", 1)):
        if kind.startswith(prefix):
            return n
    raise SpecificationError(f"the first-difference rule compares with a year earlier: give per_year (the periods in a year) "
                             f"for data of frequency {freq or 'unknown'}")


class _Inputs:
    """Each input as a series on the result's periods, lagged when asked: from the data, a number, or (real time) the
    vintage in force when the period's figure was known."""

    def __init__(self, frame: pd.DataFrame, tables: Mapping[str, Any], vintage_lag: int | None) -> None:
        self.frame = frame
        self.index = frame.index
        self.tables = tables
        self.vintage_lag = vintage_lag
        self.used: dict[str, dict[str, Any]] = {}  # real time: for each series, the vintage used for each period

    def describe(self, x: Any) -> str:
        return f"series {x}" if isinstance(x, str) else f"{float(x):g}"

    def get(self, x: Any, lag: int = 0) -> pd.Series:
        if x is None:
            return pd.Series(np.nan, index=self.index)
        if not isinstance(x, str):
            try:
                return pd.Series(float(x), index=self.index)
            except (TypeError, ValueError):
                raise SpecificationError(f"an input is a series name or a number, not {x!r}") from None
        if x in self.tables:
            return self._real_time(x, lag)
        if x not in self.frame.columns:
            raise SpecificationError(f"the data have no series {x!r}")
        return self.frame[x].astype(float).shift(lag)

    def _real_time(self, name: str, lag: int) -> pd.Series:
        table = self.tables[name]
        if not isinstance(self.index, pd.PeriodIndex):
            raise SpecificationError("real-time prescriptions need data indexed by period (quarters, months)")
        if self.vintage_lag is None:
            first = table.first_release_dates()
            days = {p: first.get(p, pd.NaT) for p in self.index}
        else:
            days = {p: p.end_time.normalize() + pd.Timedelta(days=int(self.vintage_lag)) for p in self.index}
        out = []
        record = self.used.setdefault(name, {})
        cache: dict[Any, pd.Series] = {}
        for p in self.index:
            day = days[p]
            if pd.isna(day):
                out.append(np.nan)
                continue
            vintage = table.vintage_on(day)
            if vintage is None:
                out.append(np.nan)
                continue
            if vintage not in cache:
                cache[vintage] = table.values[vintage]
            record[str(p)] = str(vintage.date())
            value = cache[vintage].get(p - lag, np.nan)
            out.append(float(value) if pd.notna(value) else np.nan)
        return pd.Series(out, index=self.index, dtype=float)


# -- the rules ---------------------------------------------------------------------------------------------------------


def _adjusted(taylor: pd.Series, actual: pd.Series, elb: float) -> tuple[pd.Series, pd.Series]:
    """The adjusted Taylor (1993) prescription, max(Taylor - Z, ELB), and the make-up term Z: the cumulative sum of the
    actual rate's deviations from the Taylor prescription, from the first period the Taylor rule is below the lower
    bound until the shortfall is made up (Z back to zero): Z[t+1] = max(0, Z[t] + R[t] - Taylor[t]) while Taylor[t] < ELB
    or Z[t] > 0, else 0. Where the actual rate is missing, the adjusted prescription stands in for it."""
    z, out, zs = 0.0, [], []
    for value, rate in zip(taylor.to_numpy(float), actual.to_numpy(float)):
        if not np.isfinite(value):
            out.append(np.nan)
            zs.append(z)
            continue
        r = max(value - z, elb)
        out.append(r)
        zs.append(z)
        if value < elb or z > 0:
            z = max(0.0, z + ((rate if np.isfinite(rate) else r) - value))
        else:
            z = 0.0
    return pd.Series(out, index=taylor.index), pd.Series(zs, index=taylor.index)


def _custom(custom: Mapping[str, Mapping[str, Any]] | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name, coefs in (custom or {}).items():
        if not isinstance(coefs, Mapping):
            raise SpecificationError(f"custom rule {name!r}: give its coefficients as a dict, e.g. {{'inflation': 1.0, 'gap': 0.5}}")
        unknown = sorted(set(coefs) - set(_CUSTOM_KEYS))
        if unknown:
            raise SpecificationError(f"custom rule {name!r}: unknown {', '.join(unknown)}; the coefficients are "
                                     f"{', '.join(_CUSTOM_KEYS)}")
        if str(name) in RULES:
            raise SpecificationError(f"custom rule {name!r} has the name of a standard rule: choose another")
        spec = {**_CUSTOM_KEYS, **dict(coefs)}
        if not 0.0 <= float(spec["smoothing"]) < 1.0:
            raise SpecificationError(f"custom rule {name!r}: smoothing is between 0 and 1 (below 1)")
        out[str(name)] = {"inflation": float(spec["inflation"]), "gap": float(spec["gap"]), "smoothing": float(spec["smoothing"]),
                          "difference": bool(spec["difference"])}
    return out


def _formula(name: str, spec: Mapping[str, Any] | None, smoothing: float, elb: float, unemployment: bool, per_year: int) -> tuple[str, str]:
    """(formula, source) of a rule, as written in the result."""
    slack = "okun*(u* - u)" if unemployment else "gap"
    if name == "taylor":
        return f"R = r* + pi + 0.5(pi - pi*) + 0.5 {slack}", _MPR
    if name == "balanced_approach":
        return f"R = r* + pi + 0.5(pi - pi*) + 1.0 {slack}", _MPR
    if name == "adjusted_taylor":
        return (f"R = max(Taylor - Z, {elb:g}); Z[t+1] = max(0, Z[t] + actual[t] - Taylor[t]) from the first Taylor[t] < {elb:g} "
                "until Z is back to 0", _MPR)
    if name == "inertial":
        return f"R = {smoothing:g} R[-1] + {1 - smoothing:.4g} (balanced approach)", _PRINCIPLES
    if name == "first_difference":
        change = f"(u - u[-{per_year}])" if unemployment else f"0.5 (gap - gap[-{per_year}])"
        sign = "-" if unemployment else "+"
        return f"R = R[-1] + 0.5(pi - pi*) {sign} {change}", _MPR
    assert spec is not None
    a, b, rho = spec["inflation"], spec["gap"], spec["smoothing"]
    if spec["difference"]:
        return f"R = R[-1] + {a:g}(pi - pi*) + {b:g} ({slack} - {slack}[-{per_year}])", "custom"
    core = f"r* + pi + {a:g}(pi - pi*) + {b:g} {slack}"
    return (f"R = {rho:g} R[-1] + {1 - rho:.4g} ({core})" if rho else f"R = {core}"), "custom"


# -- the result --------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PolicyRules:
    """The policy rate simple rules prescribe, period by period: ``prescriptions`` (a column per rule, labelled),
    ``actual`` (the policy rate), ``inputs`` (inflation, the objective, the neutral rate, the gap and, for the
    adjusted rule, the make-up term Z), ``rules`` (each rule's formula, source and parameters) and the settings.
    ``range`` is the band across the rules (low, median, high) and ``deviations`` the actual rate less each
    prescription."""

    prescriptions: pd.DataFrame
    actual: pd.Series
    inputs: pd.DataFrame
    rules: pd.DataFrame
    rate: str
    inflation: str
    slack: str
    real_time: str = ""
    provenance: Any = None

    @property
    def range(self) -> pd.DataFrame:
        """Each period's lowest, median and highest prescription across the rules."""
        p = self.prescriptions
        some = p.notna().any(axis=1)
        low = p.min(axis=1).where(some)
        return pd.DataFrame({"low": low, "median": p.median(axis=1).where(some), "high": p.max(axis=1).where(some)})

    @property
    def deviations(self) -> pd.DataFrame:
        """The actual rate less each rule's prescription: positive where policy is tighter than the rule."""
        return self.prescriptions.rsub(self.actual, axis=0)

    @property
    def last(self) -> Any:
        """The last period with a prescription."""
        rows = self.prescriptions.dropna(how="all")
        if rows.empty:
            raise SpecificationError("no period has a prescription: the inputs are missing")
        return rows.index[-1]

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The actual rate, each rule's prescription and the range across them, by period; or the table of a view."""
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return pd.concat([self.actual.rename(self.rate), self.prescriptions, self.range], axis=1)

    def table(self) -> Table:
        from .output import Table

        frame = self.to_frame()
        frame.index = frame.index.astype(str)
        t = Table.from_frame(frame.round(4), title="Policy rule prescriptions",
                             notes=(f"{self.rate}: the actual policy rate. Inflation: {self.inflation}; slack: {self.slack}."
                                    + (f" {self.real_time}" if self.real_time else ""),))
        return Table(t.columns, t.rows, t.index, t.title, t.notes, "period")

    def summary(self) -> Table:
        """The last period: each rule's prescription and the actual rate's deviation from it, and the range."""
        from .output import Table

        when = self.last
        actual = self.actual.get(when, np.nan)
        rows = pd.DataFrame({"prescription": self.prescriptions.loc[when], "actual less rule": actual - self.prescriptions.loc[when]})
        rng = self.range.loc[when]
        for key, label in (("low", "Lowest rule"), ("median", "Median rule"), ("high", "Highest rule")):
            rows.loc[label] = [rng[key], actual - rng[key]]
        rows.loc[f"Actual ({self.rate})"] = [actual, np.nan]
        t = Table.from_frame(rows, title=f"Policy rule prescriptions, {when}",
                             notes=(f"Inflation: {self.inflation}; slack: {self.slack}. Actual less rule: positive where policy is "
                                    "tighter than the rule prescribes." + (f" {self.real_time}" if self.real_time else ""),))
        return Table(t.columns, t.rows, t.index, t.title, t.notes, "rule")

    def rules_table(self) -> Table:
        from .output import Table

        t = Table.from_frame(self.rules, title="Rules", notes=(
            "R: the policy rate; r*: the neutral real rate; pi: inflation; pi*: the objective; gap: the output gap; u, u*: the "
            "unemployment rate and its longer-run level. R[-1] is the actual rate a period earlier.",))
        return Table(t.columns, t.rows, t.index, t.title, t.notes, "rule")

    def inputs_table(self) -> Table:
        from .output import Table

        frame = self.inputs.copy()
        frame.index = frame.index.astype(str)
        t = Table.from_frame(frame.round(4), title="Inputs")
        return Table(t.columns, t.rows, t.index, t.title, t.notes, "period")

    def deviations_table(self) -> Table:
        from .output import Table

        frame = self.deviations.copy()
        frame.index = frame.index.astype(str)
        t = Table.from_frame(frame.round(4), title=f"Actual rate ({self.rate}) less each rule",
                             notes=("Positive: the policy rate above the rule's prescription (tighter).",))
        return Table(t.columns, t.rows, t.index, t.title, t.notes, "period")

    def plot(self, kind: Literal["both", "lines", "range"] = "both", span: tuple[Any, Any] | None = None) -> Figure:
        """The actual rate (black) with each rule's prescription as a line (``"lines"``), the range across the rules
        shaded (``"range"``), or both, as the Monetary Policy Report draws them."""
        from .figures import Band, Figure, Line, Panel, Rule

        if kind not in ("both", "lines", "range"):
            raise SpecificationError(f"kind is 'both', 'lines' or 'range', not {kind!r}")
        layers: list[Any] = []
        if kind in ("both", "range"):
            rng = self.range
            layers.append(Band(rng["low"], rng["high"], "Range of the rules", "#7F7F7F", alpha=0.22))
        if kind in ("both", "lines"):
            for i, col in enumerate(self.prescriptions.columns):
                layers.append(Line(self.prescriptions[col].rename(col), col, _COLOURS[i % len(_COLOURS)], width=1.3))
        layers.append(Line(self.actual.rename(self.rate), f"Actual ({self.rate})", "#000000", width=2.0, step=True))
        layers.append(Rule(0.0, style=":"))
        return Figure((Panel(tuple(layers), ylabel="percent", legend_loc="above"),), title="Policy rule prescriptions",
                      span=span, footnote=f"Inflation: {self.inflation}; slack: {self.slack}." + (f" {self.real_time}" if self.real_time else ""))

    def __repr__(self) -> str:
        when = self.last
        rng = self.range.loc[when]
        return (f"<PolicyRules: {self.prescriptions.shape[1]} rules, {when}: {rng['low']:.2f} to {rng['high']:.2f}; "
                f"actual {self.actual.get(when, np.nan):.2f}>")

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


# -- the function ------------------------------------------------------------------------------------------------------


def _provenance(frame: pd.DataFrame, names: Sequence[str], data: Any, method: Mapping[str, Any], resolved: Mapping[str, Any]) -> Any:
    from ._capture import fingerprint
    from ._version import __version__
    from .metadata import Provenance

    variables = getattr(data, "variables", {}) if data is not None and not isinstance(data, pd.DataFrame) else {}
    index = frame.index
    sample = (str(index.min()), str(index.max())) if len(index) else None
    return Provenance(data_vintages={n: variables[n].vintage for n in names if n in variables},
                      spec={"type": "policy rules", "series": list(names)}, method=dict(method), sample=sample, nobs=len(frame),
                      dropped=0, package_version=__version__, data_fingerprint=fingerprint(frame[list(names)]) if names else "",
                      resolved=dict(resolved),
                      sample_source="active sample of the dataset" if hasattr(data, "in_sample") else "all observations")


@maturity("beta")
@api("pymetrix:policy_rules")
def policy_rules(data: Any, rate: str, inflation: str, gap: str | None = None, unemployment: str | None = None,
                 long_run_unemployment: float | str | None = None, inflation_target: float | str = 2.0,
                 neutral_rate: float | str = 2.0, rules: Sequence[str] = RULES, custom: Mapping[str, Mapping[str, Any]] | None = None,
                 okun: float = 2.0, smoothing: float = 0.85, elb: float = 0.125, per_year: int | None = None,
                 vintages: Any = None, vintage_lag: int | None = None) -> PolicyRules:
    """The policy rate that simple monetary policy rules prescribe, period by period, with the range across them and the
    actual rate's deviation from each: the benchmarks of the Federal Reserve's Monetary Policy Report.

    ``rate`` is the actual policy rate and ``inflation`` four-quarter inflation (the Fed uses core PCE), both in percent;
    slack is the output ``gap`` (percent of potential), or the ``unemployment`` rate with its ``long_run_unemployment``
    (a number or a series), turned into a gap by Okun's law, ``okun * (u* - u)``. ``inflation_target`` (pi*) and
    ``neutral_rate`` (r*, the neutral real rate: a number, or a series such as a Laubach-Williams estimate or a QPM's
    ``rr_bar``) are numbers or series names. ``rules``: any of ``taylor``, ``balanced_approach``, ``adjusted_taylor``,
    ``inertial`` and ``first_difference`` (all by default); ``custom`` adds rules of your own, ``{name: {"inflation": a,
    "gap": b, "smoothing": rho, "difference": False}}``: R = rho R[-1] + (1 - rho)(r* + pi + a (pi - pi*) + b gap), or with
    ``difference=True``, R = R[-1] + a (pi - pi*) + b (gap - gap a year earlier). ``smoothing`` is the inertial rule's
    weight on last period's rate (0.85), ``elb`` the adjusted rule's effective lower bound (0.125, 12.5 basis points),
    ``per_year`` the periods in a year (from the data's frequency when not given). ``vintages`` (VintageTable, one per
    series) make the prescriptions real time: each period's figures as first published, or as they stood
    ``vintage_lag`` days after the period ended.
    """
    from .vintages import as_tables

    if data is None:
        raise SpecificationError("give the data: a dataset holding the policy rate, inflation and the gap")
    frame = data.in_sample() if hasattr(data, "in_sample") else pd.DataFrame(data)
    if isinstance(frame.index, pd.MultiIndex):
        raise SpecificationError("policy rules take one economy's time series, not a panel: slice one entity first")
    if (gap is None) == (unemployment is None):
        raise SpecificationError("give the slack as either gap= (the output gap) or unemployment= (with long_run_unemployment=)")
    if unemployment is not None and long_run_unemployment is None:
        raise SpecificationError("with unemployment=, give long_run_unemployment= (u*: a number or a series)")
    chosen = [str(r) for r in ([rules] if isinstance(rules, str) else rules)]
    unknown = [r for r in chosen if r not in RULES]
    if unknown:
        raise SpecificationError(f"unknown rule {', '.join(map(repr, unknown))}: the rules are {', '.join(RULES)} (and custom=)")
    extra = _custom(custom)
    if not chosen and not extra:
        raise SpecificationError("choose at least one rule")
    if not 0.0 <= float(smoothing) < 1.0:
        raise SpecificationError("smoothing (the inertial rule's weight on last period's rate) is between 0 and 1 (below 1)")
    if vintage_lag is not None and vintages is None:
        raise SpecificationError("vintage_lag says which vintage to use: give the vintages too")
    tables = as_tables(vintages)
    names = [n for n in (rate, inflation, gap, unemployment, long_run_unemployment, inflation_target, neutral_rate) if isinstance(n, str)]
    stray = [t for t in tables if t not in names]
    if stray:
        raise SpecificationError(f"the vintages of {', '.join(stray)} are of no input: the inputs are {', '.join(names)}")
    k = _per_year(frame.index, per_year)
    given = frame.index
    if isinstance(given, pd.PeriodIndex) and len(given) and not given.has_duplicates:
        # on a complete calendar: last period's rate and the year-ago slack are those of the period before and the
        # same period a year before, so a missing period gives no prescription that needs it (not the row before's)
        frame = frame.reindex(calendar_grid(given, named=False))
    src = _Inputs(frame, tables, vintage_lag)

    actual = src.get(rate).rename(rate)
    lagged_rate = frame[rate].astype(float).shift(1) if rate not in tables else src.get(rate, 1)
    pi, pistar, rstar = src.get(inflation), src.get(inflation_target), src.get(neutral_rate)
    if gap is not None:
        slack_now, slack_then = src.get(gap), src.get(gap, k)
        slack_words = f"the output gap, {gap}"
        fd_change = 0.5 * (slack_now - slack_then)
    else:
        u, ustar = src.get(unemployment), src.get(long_run_unemployment)
        slack_now = float(okun) * (ustar - u)
        slack_then = float(okun) * (src.get(long_run_unemployment, k) - src.get(unemployment, k))
        slack_words = f"{okun:g} x ({src.describe(long_run_unemployment)} - {unemployment}) (Okun's law)"
        fd_change = -(okun / 2.0) * (u - src.get(unemployment, k))  # the MPR's rule: the change in u itself (u* left out)
    base = rstar + pi + 0.5 * (pi - pistar)

    out: dict[str, pd.Series] = {}
    z = None
    taylor = base + 0.5 * slack_now
    balanced = base + 1.0 * slack_now
    for name in chosen:
        if name == "taylor":
            out[name] = taylor
        elif name == "balanced_approach":
            out[name] = balanced
        elif name == "adjusted_taylor":
            out[name], z = _adjusted(taylor, actual, float(elb))
        elif name == "inertial":
            out[name] = smoothing * lagged_rate + (1 - smoothing) * balanced
        elif name == "first_difference":
            out[name] = lagged_rate + 0.5 * (pi - pistar) + fd_change
    for name, spec in extra.items():
        a, b, rho = spec["inflation"], spec["gap"], spec["smoothing"]
        if spec["difference"]:
            out[name] = lagged_rate + a * (pi - pistar) + b * (slack_now - slack_then)
        else:
            core = rstar + pi + a * (pi - pistar) + b * slack_now
            out[name] = rho * lagged_rate + (1 - rho) * core if rho else core

    labels = {n: RULE_LABELS.get(n, n) for n in out}
    prescriptions = pd.DataFrame({labels[n]: s for n, s in out.items()}, index=frame.index)
    inputs = pd.DataFrame({"inflation": pi, "inflation target": pistar, "neutral rate": rstar, "gap": slack_now}, index=frame.index)
    if unemployment is not None:
        inputs["unemployment"] = src.get(unemployment)
        inputs["long-run unemployment"] = src.get(long_run_unemployment)
    if z is not None:
        inputs["shortfall Z"] = z
    if len(frame.index) != len(given) or not frame.index.equals(given):  # back to the periods given
        prescriptions, inputs, actual = prescriptions.loc[given], inputs.loc[given], actual.loc[given]
    unemp = unemployment is not None
    rows = []
    for n in out:
        formula, source = _formula(n, extra.get(n), float(smoothing), float(elb), unemp, k)
        params: dict[str, Any] = {}
        if n == "inertial":
            params["smoothing"] = float(smoothing)
        if n == "adjusted_taylor":
            params["elb"] = float(elb)
        if n in extra:
            params.update(extra[n])
        if unemp and n != "first_difference" and (n not in extra or not extra[n]["difference"]):
            params["okun"] = float(okun)
        rows.append({"rule": labels[n], "formula": formula, "source": source,
                     "parameters": ", ".join(f"{p}={v:g}" if isinstance(v, float) else f"{p}={v}" for p, v in params.items())})
    rules_frame = pd.DataFrame(rows).set_index("rule")

    real_time = ""
    if tables:
        real_time = ("Real time: " + ", ".join(sorted(tables)) + (" as first published each period." if vintage_lag is None
                                                                  else f" as they stood {int(vintage_lag)} days after each period ended."))
    method = {"rules": {labels[n]: rules_frame.loc[labels[n], "formula"] for n in out}, "rate": rate, "inflation": inflation,
              "inflation_target": src.describe(inflation_target), "neutral_rate": src.describe(neutral_rate), "slack": slack_words,
              "okun": float(okun) if unemp else None, "smoothing": float(smoothing), "elb": float(elb),
              "vintages": {n: t.source or "vintages" for n, t in tables.items()} or None, "vintage_lag": vintage_lag}
    resolved: dict[str, Any] = {"per_year": k}
    if src.used:
        resolved["vintages_used"] = src.used
    prov = _provenance(frame.loc[given], [n for n in names if n in frame.columns], data, method, resolved)
    return PolicyRules(prescriptions, actual, inputs, rules_frame, rate, inflation, slack_words, real_time, prov)
