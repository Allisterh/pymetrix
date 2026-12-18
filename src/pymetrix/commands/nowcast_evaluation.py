"""Nowcast evaluation dialogs, in Estimate → Mixed frequency (the ragged-edge tools are in Data → Real-time data): a backtest of a nowcasting
model by release day (pymetrix.nowcast_backtest) and the tracking chart of one quarter's nowcast with its news
(pymetrix.nowcast_tracking)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from .nowcast import _RELEASE_LAGS_HELP, _datasets, _names, _release_lag_errors, _release_lags
from .registry import Command, Widget, command

if TYPE_CHECKING:
    from .session import Session

_TOPICS: tuple[str, ...] = ("nowcast-evaluation", "nowcasting")
_MODELS = "FittedBridge,FittedMIDAS,FittedDynamicFactor,FittedComponentBridge"  # a component bridge: tracked by component
_BACKTEST_MODELS = _MODELS + ",FittedQuantileBridge,FittedTargetedPredictors"  # the backtest also scores quantiles and re-selects
_EXAMPLE = """
    from pymetrix import Bridge, Dataset, DynamicFactor, nowcast_backtest, nowcast_tracking

    quarterly = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")      # GDP growth, out 30 days after the quarter
    monthly = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
"""


def _model_errors(session: Session, model: str, variable: str, low: str, high: str, more: bool = False) -> list[str]:
    from ..data import Dataset
    from ..midas import FittedMIDAS
    from ..nowcast import FittedBridge, FittedDynamicFactor
    from ..nowcast_components import FittedComponentBridge
    from ..nowcast_quantile import FittedQuantileBridge
    from ..nowcast_targeted import FittedTargetedPredictors

    if not model:
        return ["choose the nowcasting model (a bridge equation, MIDAS or a dynamic factor model)"]
    obj = session.objects.get(model)
    if obj is None:
        return [f"no model named {model!r}"]
    kinds = (FittedBridge, FittedMIDAS, FittedDynamicFactor, FittedComponentBridge) + ((FittedQuantileBridge, FittedTargetedPredictors) if more else ())
    if not isinstance(obj, kinds):
        extra = ", a quantile bridge equation, targeted predictors" if more else ""
        return [f"{model} is not a bridge equation, a MIDAS regression{extra}, a component bridge or a dynamic factor model"]
    errors = _datasets(session, low, high) if low else ["choose the quarterly data, with the series to nowcast"]
    if errors:
        return errors
    data = session.objects[low]
    if not isinstance(data, Dataset) or variable.strip() not in data.names:
        errors.append(f"no series {variable.strip()!r} in {low}" if variable.strip() else "name the quarterly series to nowcast, e.g. gy")
    return errors


def _quarter_errors(*texts: str) -> list[str]:
    import pandas as pd

    errors = []
    for text in texts:
        try:
            pd.Period(text.strip(), freq="Q")
        except ValueError:
            errors.append(f"a quarter is written like 2024Q4, not {text!r}")
    return errors


def _day_errors(before: int, after: int, step: int) -> list[str]:
    errors = [] if step >= 1 else ["days between nowcasts: 1 or more"]
    if -int(before) > int(after):
        errors.append("the first day comes before the last: days before the quarter's end and days after it cannot both shrink to nothing")
    return errors


def _all_names(session: Session, *datasets: str) -> list[str]:
    return [n for d in datasets if d and d in session.objects for n in getattr(session.objects[d], "names", [])]


_CALENDAR_HELP = ("the actual release day of each figure (Release calendar…); empty = each series' fixed "
                  "publication lag")
_WEEKLY_HELP = ("weekly or daily series, made monthly on each day from what was known then (complete months' means, and "
                "the month so far as name_mtd) and put beside the monthly data; empty = none")


def _vintage_series(obj: Any) -> list[str]:
    """The series a vintage table (one) or an imported archive (each of its tables) holds vintages of."""
    return [obj.variable] if hasattr(obj, "variable") else list(obj)


def _object_errors(session: Session, name: str, kind: Any, what: str) -> list[str]:
    if not name:
        return []
    obj = session.objects.get(name)
    if obj is None:
        return [f"no object named {name!r}"]
    return [] if isinstance(obj, kind) else [f"{name} is not {what}"]


def _real_time_errors(session: Session, calendar: str, weekly: str, vintages: str = "", outturn: str = "latest") -> list[str]:
    """The release calendar, weekly data and vintages exist and are of their kinds; an outturn other than the latest
    data needs vintages to read the releases from."""
    from ..data import Dataset
    from ..release_calendar import ReleaseCalendar
    from ..vintage_files import VintageArchive
    from ..vintages import VintageTable

    errors = _object_errors(session, calendar, ReleaseCalendar, "a release calendar")
    errors += _object_errors(session, weekly, Dataset, "a dataset")
    tables = _names(vintages)
    for n in tables:
        errors += _object_errors(session, n, (VintageTable, VintageArchive), "a table of vintages (Vintages from ALFRED…, or Import vintages…)")
    if not errors and len(tables) > 1:
        seen: dict[str, str] = {}
        for n in tables:
            for series in _vintage_series(session.objects[n]):
                if series in seen:
                    errors.append(f"{seen[series]} and {n} are both vintages of {series}: choose one")
                seen[series] = n
    if outturn != "latest" and not tables:
        errors.append("scoring against the first or a later release reads each quarter's releases from vintages: choose the "
                      "vintages of the series nowcast (or of the quarterly series it is made from), or score against the latest data")
    return errors


def _vintage_name_errors(session: Session, vintages: str, names: list[str]) -> list[str]:
    """Each table of vintages holds a series of the data (checked once the tables are known to be tables)."""
    from ..vintage_files import VintageArchive
    from ..vintages import VintageTable

    tables = [n for n in _names(vintages) if isinstance(session.objects.get(n), (VintageTable, VintageArchive))]
    return [f"{n} holds the vintages of {v}, which is in neither dataset"
            for n in tables for v in _vintage_series(session.objects[n]) if v not in names]


def _real_time_arguments(calendar: str, weekly: str, vintages: str = "") -> dict[str, Any]:
    from ..codec import Ref

    extra: dict[str, Any] = {}
    if calendar.strip():
        extra["calendar"] = Ref(calendar.strip())
    tables = _names(vintages)
    if tables:
        extra["vintages"] = Ref(tables[0]) if len(tables) == 1 else [Ref(n) for n in tables]
    if weekly.strip():
        extra["weekly"] = Ref(weekly.strip())
    return extra


@command(menu="Estimate/Nowcast backtest by release day...")
@dataclass(frozen=True)
class BacktestNowcasts(Command):
    """Evaluate a nowcasting model as it would have performed in real time: each quarter nowcast on days around its
    end, from the data as known on each day, and the errors by days before or after the quarter's end.

    Every day on the grid (Every … days, from Days before to Days after the end of each quarter), the data are cut to
    what had been published (each series' publication lag) and the model is re-estimated on them, or its parameters are
    kept from the last re-estimation. Days before the quarter starts give forecasts, days inside it nowcasts, days
    after it (before the figure is out) backcasts. The result gives RMSE and MAE by days from the quarter's end, which
    should fall as the quarter's figures come out, beside a benchmark (an autoregression of the quarterly series, or
    its mean, as known each day) with a Diebold-Mariano test at each horizon; for a component bridge, each component's
    RMSE too. Values are not revised (a pseudo-real-time
    evaluation), unless Vintages are given. Weekly days are thorough but slow for a factor model re-estimated each day:
    nowcast every 14 or 30 days, or re-estimate once a quarter.

    Advanced settings: a Release calendar dates each figure by its actual release day instead of a fixed lag; Vintages
    (tables of vintages, one per series) make the backtest real time, each day using the vintage published by then;
    Score against chooses the outturn, the latest data or, read from the vintages, each quarter's first or k-th
    release; Weekly data are made monthly on each day (complete months' means and the month so far) and put beside
    the monthly indicators.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = _EXAMPLE + """
    bt = nowcast_backtest(Bridge("gy ~ gr + pmi"), quarterly, monthly, "gy", quarters=("2023Q1", "2024Q4"), step=30)
    print(bt.accuracy())       # RMSE by days from the quarter's end, against an AR(1)
    bt.plot()
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "RMSE, MAE and the benchmark's by days from the quarter's end"),
        ("Graph", "RMSE against the horizon, the model's and the benchmark's"),
        ("Against the benchmark", "the ratio of RMSEs and Diebold-Mariano's test at each horizon"),
        ("Nowcasts", "each quarter's nowcast on each day, with the outturn and the error"),
    )
    topics: ClassVar[tuple[str, ...]] = _TOPICS

    model: Annotated[str, Widget("object", source=_BACKTEST_MODELS, help="a fitted bridge equation, MIDAS regression or dynamic factor model "
                                                                         "(or quantile bridge, targeted predictors, component bridge): its "
                                                                         "specification is re-estimated on each day's data")]
    variable: Annotated[str, Widget("text", help="the quarterly series nowcast, e.g. gy")]
    first: Annotated[str, Widget("period", help="the first quarter to nowcast, e.g. 2019Q1")]
    last: Annotated[str, Widget("period", help="the last quarter to nowcast, e.g. 2024Q4 (its figure must be in the data to score it)")]
    low: Annotated[str, Widget("object", source="Dataset", help="the quarterly data with the series nowcast")] = ""
    high: Annotated[str, Widget("object", source="Dataset", help="the monthly indicators, each with its publication lag")] = "data"
    before: Annotated[int, Widget("number", min=0, max=730, help="start nowcasting this many days before each quarter's end (180: half a year)")] = 180
    after: Annotated[int, Widget("number", min=0, max=365, help="and stop this many days after it (or when its figure comes out)")] = 30
    step: Annotated[int, Widget("number", min=1, max=92, help="days between nowcasts: 7 weekly, 14, 30 about monthly; fewer days run faster")] = 7
    reestimate: Annotated[Literal["each", "quarter", "year", "once"], Widget("choice", help="when to re-estimate the parameters: on each "
                                                                                    "day, once a quarter or a year, or only on the first day")] = "each"
    benchmark: Annotated[Literal["ar", "mean", "none"], Widget("choice", help="what to beat: an AR(1) of the quarterly series, or its mean, "
                                                                              "as known each day")] = "ar"
    name: str = "nowcast_bt"
    release_lags: Annotated[str, Widget("text", advanced=True, help=_RELEASE_LAGS_HELP)] = ""
    workers: Annotated[int, Widget("number", min=1, max=64, advanced=True, help="processes to run the re-estimations in at once")] = 1
    calendar: Annotated[str, Widget("object", source="ReleaseCalendar", advanced=True, empty="fixed publication lags",
                                    help=_CALENDAR_HELP)] = ""
    vintages: Annotated[str, Widget("object", source="VintageTable,VintageArchive", multiple=True, advanced=True,
                                    help="tables of vintages, one per series (Vintages from ALFRED…, or Import vintages…): each day uses the vintage "
                                         "published by then, a real-time backtest; empty = the latest data (pseudo-real time)")] = ""
    outturn: Annotated[Literal["latest", "first", "release"], Widget("choice", advanced=True,
                                                                      help="what the nowcasts are scored against: the latest data, "
                                                                           "each quarter's first release, or its k-th release; a "
                                                                           "release is read from the vintages")] = "latest"
    release: Annotated[int, Widget("number", min=1, max=40, advanced=True, show_if=("outturn", ("release",)),
                                   help="which release to score against: 1 the first, 2 the second...")] = 2
    weekly: Annotated[str, Widget("object", source="Dataset", advanced=True, empty="no weekly data", help=_WEEKLY_HELP)] = ""
    label: Annotated[str, Widget("text", advanced=True, help="the model's name in the backtest's tables and graph, e.g. what "
                                                             "makes the comparison exploratory; empty = model")] = ""

    def validate(self, session: Session) -> list[str]:
        errors = _model_errors(session, self.model, self.variable, self.low, self.high, more=True)
        if errors:
            return errors
        errors = _quarter_errors(self.first, self.last) + _day_errors(self.before, self.after, self.step)
        errors += _real_time_errors(session, self.calendar, self.weekly, self.vintages, self.outturn)
        names = _all_names(session, self.low, self.high)
        if not errors:
            errors += [f"{n} holds the vintages of {v}, which is in neither dataset"
                       for n in _names(self.vintages) for v in _vintage_series(session.objects[n]) if v not in names]
        if self.outturn == "release" and int(self.release) < 1:
            errors.append("the release to score against: 1 or more")
        return errors + _release_lag_errors(self.release_lags, names)

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra: dict[str, Any] = {}
        if self.reestimate != "each":
            extra["reestimate"] = self.reestimate
        if self.benchmark != "ar":
            extra["benchmark"] = None if self.benchmark == "none" else self.benchmark
        if self.release_lags.strip():
            extra["lags"] = _release_lags(self.release_lags)
        if self.workers > 1:
            extra["workers"] = self.workers
        extra.update(_real_time_arguments(self.calendar, self.weekly, self.vintages))
        if self.outturn != "latest":
            extra["outturn"] = "first" if self.outturn == "first" else int(self.release)
        if self.label.strip():
            extra["label"] = self.label.strip()
        return make_call("pymetrix:nowcast_backtest", output=self.name, recorded_by=self.command_id, model=Ref(self.model), low=Ref(self.low),
                         high=Ref(self.high), variable=self.variable.strip(), quarters=(self.first.strip(), self.last.strip()),
                         days=(-int(self.before), int(self.after)), step=int(self.step), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


def _groups(text: str) -> dict[str, list[str]] | None:
    """``"surveys: pmi; real: gr gip"`` -> {"surveys": ["pmi"], "real": ["gr", "gip"]}; empty -> None."""
    out = {}
    for part in [p for p in text.split(";") if p.strip()]:
        group, _, members = part.partition(":")
        out[group.strip()] = [m for m in members.replace(",", " ").split() if m]
    return out or None


def _group_errors(text: str, names: list[str]) -> list[str]:
    errors, seen = [], {}
    for part in [p for p in text.split(";") if p.strip()]:
        group, colon, members = (p.strip() for p in part.partition(":"))
        series = [m for m in members.replace(",", " ").split() if m]
        if not colon or not group or not series:
            errors.append(f"write each group as name: series, e.g. surveys: pmi; real: gr gip; not {part.strip()!r}")
            continue
        for s in series:
            if s not in names:
                errors.append(f"group {group}: no series {s!r} in the data")
            elif s in seen:
                errors.append(f"{s} is in two groups: {seen[s]} and {group}")
            seen[s] = group
    return errors


@command(menu="Estimate/Track a nowcast...")
@dataclass(frozen=True)
class TrackNowcast(Command):
    """Follow one quarter's nowcast through time: its path day by day, and the new figures that moved it.

    On each day the data are cut to what had been published. A dynamic factor model's change from one day to the next
    is split into the news of each new figure (the figure less what the model expected, times its weight), shown as
    stacked bars by series or by group of series (Groups, e.g. surveys: pmi; real: gr gip), the effect of revised
    figures, and the effect of re-estimating the parameters on the days they are re-estimated; the parts add up to the
    change exactly. With the parameters estimated once (the default) every change is news. A bridge equation's or a
    MIDAS regression's news is figure by figure too: its parameters held fixed, each new figure is added in the order it
    was published (by the release calendar when given) and its impact is the change in the nowcast it makes, so an
    impact depends on the figures added before it. Order of releases (under Advanced): as released (the default)
    adds the figures in that order; order-free (Shapley) splits each day's change into each release's (and each revised
    series') Shapley value, its impact averaged over every order the releases could have come in, so no release gains
    or loses by coming first; the parts still add up to the change, and the window's Order-free tab lists them beside
    the impacts in the order published. A factor model's news has no order (every figure at once), so the choice
    changes nothing there. A component bridge's change is split by
    component (the change in each one's contribution), and within each by release: its factor model's news by figure,
    or its new data, re-estimation and changes in the shares. The chart stops when the quarter's figure comes out and
    shows it as the outturn.

    The window's News flow draws the nowcast as steps over each day's change split into its parts, the eight largest
    apart and the rest as other (by indicator and by kind too, where those differ); Waterfall steps from the first
    nowcast to the last, each part's total a floating bar; Contributions table gives the numbers, day by day, with the
    part that moved the nowcast most, the series released and the totals.

    Advanced settings: a Release calendar dates each figure by its actual release day instead of a fixed lag, and
    adds up the news of series in no group by the release they come out in; Weekly data are made monthly on each day
    (complete months' means and the month so far) and put beside the monthly indicators; Vintages (tables of them, one
    per series) make the tracking real time: each day uses the vintage published by then, so each figure is as first
    published and a later revision is news (a revision) on the day it comes out, instead of the data given cut to
    what was published each day (which keeps later revisions).
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = _EXAMPLE + """
    dfm = DynamicFactor(monthly=["gr", "gip", "gemp", "pmi"], quarterly=["gy"])
    track = nowcast_tracking(dfm, quarterly, monthly, "gy", "2024Q4", step=14, groups={"surveys": ["pmi"], "real": ["gr", "gip", "gemp"]})
    print(track.contributions())    # each day's change by group
    track.plot()
    track.plot_news_flow(by="indicator")   # the news flow, each series apart
    track.plot_waterfall()          # from the first nowcast to the last
    print(track.contributions_table())
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "the nowcast on each day, its change, and the parts of the change"),
        ("Graph", "the nowcast as steps over stacked bars of each day's news by group, and the outturn"),
        ("Cumulative news", "the news added up since the first day, against the nowcast's change"),
        ("News flow", "the nowcast as steps over each day's change by group (the eight largest parts apart, the rest as other); "
                      "News flow by indicator and by kind where those differ"),
        ("Waterfall", "from the first nowcast to the last: each part's total as a floating bar, and the outturn"),
        ("Contributions table", "each day's nowcast, change and parts, the part that moved it most, the series released, and the totals"),
        ("News", "each new figure: its group, what was expected, the news, its weight and impact"),
        ("Order-free", "with Order of releases order-free: each day's releases' and revised series' Shapley values beside their "
                       "impacts in the order published"),
    )
    topics: ClassVar[tuple[str, ...]] = _TOPICS

    model: Annotated[str, Widget("object", source=_MODELS, help="a fitted dynamic factor model, bridge equation or MIDAS regression (news "
                                                                "figure by figure), or component bridge (each day's change by component)")]
    variable: Annotated[str, Widget("text", help="the quarterly series nowcast, e.g. gy")]
    quarter: Annotated[str, Widget("period", help="the quarter to follow, e.g. 2024Q4")]
    low: Annotated[str, Widget("object", source="Dataset", help="the quarterly data with the series nowcast")] = ""
    high: Annotated[str, Widget("object", source="Dataset", help="the monthly indicators, each with its publication lag")] = "data"
    groups: Annotated[str, Widget("text", help="name: series for each group, e.g. surveys: pmi; real: gr gip; empty = each series alone")] = ""
    before: Annotated[int, Widget("number", min=0, max=730, help="start this many days before the quarter's end (180: half a year)")] = 180
    after: Annotated[int, Widget("number", min=0, max=365, help="and stop this many days after it, or when its figure comes out")] = 30
    step: Annotated[int, Widget("number", min=0, max=92, help="days between nowcasts: 7 weekly; 0 = on the release calendar's release "
                                                              "days (choose the calendar under Advanced)")] = 7
    reestimate: Annotated[Literal["once", "quarter", "year", "each"], Widget("choice", help="when to re-estimate: only on the first day (every "
                                                                                    "change is then news), once a quarter or a year, or each day")] = "once"
    name: str = "tracking"
    release_lags: Annotated[str, Widget("text", advanced=True, help=_RELEASE_LAGS_HELP)] = ""
    calendar: Annotated[str, Widget("object", source="ReleaseCalendar", advanced=True, empty="fixed publication lags",
                                    help=_CALENDAR_HELP + "; series in no group then have their news added up by release")] = ""
    weekly: Annotated[str, Widget("object", source="Dataset", advanced=True, empty="no weekly data", help=_WEEKLY_HELP)] = ""
    news_order: Annotated[Literal["as released", "order-free (Shapley)"],
                          Widget("choice", advanced=True, label="Order of releases",
                                 help="a bridge equation's or MIDAS model's news: each figure added in the order published, or "
                                      "each release's impact averaged over every order (Shapley values; slower)")] = "as released"
    vintages: Annotated[str, Widget("object", source="VintageTable,VintageArchive", multiple=True, advanced=True,
                                    help="tables of vintages, one per series (Vintages from ALFRED…, or Import vintages…): each day uses "
                                         "the vintage published by then, so figures are as first published and revisions are news "
                                         "when they come out; empty = the data given, cut to what was published each day")] = ""
    title: Annotated[str, Widget("text", advanced=True, help="the charts' title, e.g. the question they answer; empty = the "
                                                             "series and quarter")] = ""

    def validate(self, session: Session) -> list[str]:
        errors = _model_errors(session, self.model, self.variable, self.low, self.high)
        if errors:
            return errors
        if self.news_order != "as released" and type(session.objects.get(self.model)).__name__ == "FittedComponentBridge":
            return ["Order-free news is for a bridge equation or MIDAS model: a component bridge's change is split by component "
                    "(choose Order of releases: as released)"]
        names = _all_names(session, self.low, self.high)
        if int(self.step) == 0:  # on the calendar's release days (the API's step=0)
            days = [] if self.calendar.strip() else ["Every 0 days means on the release calendar's release days: choose a Release "
                                                     "calendar under Advanced, or give the days between nowcasts"]
            days += _day_errors(self.before, self.after, 1)
        else:
            days = _day_errors(self.before, self.after, self.step)
        return (_quarter_errors(self.quarter) + days + _group_errors(self.groups, names)
                + _release_lag_errors(self.release_lags, names) + _real_time_errors(session, self.calendar, self.weekly, self.vintages)
                + _vintage_name_errors(session, self.vintages, names))

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra: dict[str, Any] = {}
        if _groups(self.groups):
            extra["groups"] = _groups(self.groups)
        if self.reestimate != "once":
            extra["reestimate"] = self.reestimate
        if self.release_lags.strip():
            extra["lags"] = _release_lags(self.release_lags)
        extra.update(_real_time_arguments(self.calendar, self.weekly, self.vintages))
        if self.title.strip():
            extra["label"] = self.title.strip()
        if self.news_order != "as released":
            extra["shapley"] = True
        return make_call("pymetrix:nowcast_tracking", output=self.name, recorded_by=self.command_id, model=Ref(self.model), low=Ref(self.low),
                         high=Ref(self.high), variable=self.variable.strip(), quarter=self.quarter.strip(),
                         days=(-int(self.before), int(self.after)), step=int(self.step), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()



_DENSITY_MODELS = "FittedBridge,FittedDynamicFactor,FittedComponentBridge,FittedTargetedPredictors"  # those with a recorded nowcast_density


@command(menu="Estimate/Nowcast with bands...")
@dataclass(frozen=True)
class NowcastBands(Command):
    """A model's nowcast with a band around it: a normal band from the model's standard error, or a band made from the
    errors of its own earlier nowcasts (a backtest), which need not be normal or symmetric.

    Give the data as known on the day (Data → Real-time data → Data as known on a day…); a dynamic factor model
    nowcasts from its own data, so it needs only the series to nowcast. Normal: the nowcast plus and minus the normal
    quantile times the model's standard error. From past errors: the backtest's errors (actual less nowcast) of the
    nowcasts made Days from the quarter's end (the nearest horizon it has), the band running from the nowcast plus the
    k_lo-th smallest error to the nowcast plus the k_hi-th, k_hi = ceil((n + 1)(1 + coverage) / 2) and k_lo = n + 1 -
    k_hi (split-conformal ranks for each tail). If the past errors and the next one are exchangeable, the band covers
    at least Coverage whatever their distribution: fat tails (a recession quarter) and a bias show in it. It needs at
    least 2 / (1 - coverage) - 1 errors: 19 for 90%, 9 for 80%. Back-test the same model, on the same settings, at the
    horizon of the day the nowcast is made.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = _EXAMPLE + """
    bridge = Bridge("gy ~ gr + gip").fit(quarterly, monthly)
    bt = nowcast_backtest(bridge, quarterly, monthly, "gy", quarters=("2015Q1", "2024Q4"), days=(-90, 30), step=30)
    density = bridge.nowcast_density(quarterly, monthly, coverage=0.8).with_past_errors(bt, days=0)
    print(density.summary())   # the nowcast, its band, and how the band was made
    density.plot()
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Nowcast", "each quarter's nowcast, standard error and band, and how the band was made"),
        ("Graph", "the nowcast with its band"),
    )
    topics: ClassVar[tuple[str, ...]] = _TOPICS

    model: Annotated[str, Widget("object", source=_DENSITY_MODELS, help="a fitted bridge equation, dynamic factor model, component bridge or "
                                                                       "targeted predictors")]
    low: Annotated[str, Widget("object", source="Dataset", empty="a dynamic factor model's own data",
                               help="the quarterly data, as known on the day (not for a dynamic factor model)")] = ""
    high: Annotated[str, Widget("object", source="Dataset", help="the monthly indicators, as known on the day (not for a dynamic factor "
                                                                 "model)")] = "data"
    variable: Annotated[str, Widget("text", help="for a dynamic factor model: the quarterly series to nowcast, e.g. gy")] = ""
    bands: Annotated[Literal["past errors", "normal"], Widget("choice", help="how the band is made: from a backtest's errors (no "
                                                                             "normal assumption), or normal from the model's "
                                                                             "standard error")] = "past errors"
    backtest: Annotated[str, Widget("object", source="NowcastBacktest", show_if=("bands", ("past errors",)),
                                    help="a backtest of the same model (Nowcast backtest by release day…): its errors make the band")] = ""
    days: Annotated[int, Widget("number", min=-730, max=365, show_if=("bands", ("past errors",)),
                                help="the errors of nowcasts made this many days from the quarter's end (negative before it "
                                     "ends): as far from it as today; the backtest's nearest horizon is used")] = 0
    coverage: Annotated[float, Widget("number", min=0.5, max=0.99, step=0.05, help="the band's coverage, e.g. 0.9 for 90%; from "
                                                                                   "past errors it needs 2 / (1 - coverage) - 1 "
                                                                                   "errors")] = 0.9
    name: str = "nowcast_bands"
    through: Annotated[str, Widget("period", advanced=True, help="nowcast through this quarter, e.g. 2025Q2; empty = the quarter of the "
                                                                 "latest month")] = ""

    def validate(self, session: Session) -> list[str]:
        from ..errors import PyMetrixError
        from ..nowcast import FittedDynamicFactor, error_band
        from ..nowcast_backtest import NowcastBacktest

        if not self.model:
            return ["choose the nowcasting model"]
        obj = session.objects.get(self.model)
        if obj is None:
            return [f"no model named {self.model!r}"]
        if type(obj).__name__ not in _DENSITY_MODELS.split(","):
            return [f"{self.model} is not a bridge equation, dynamic factor model, component bridge or targeted predictors"]
        if isinstance(obj, FittedDynamicFactor):
            errors = [] if self.variable.strip() in obj.spec.quarterly else [
                f"name the quarterly series to nowcast: one of {', '.join(obj.spec.quarterly)}"]
        else:
            errors = _datasets(session, self.low, self.high) if self.low else ["choose the quarterly data, as known on the day"]
        if self.through.strip():
            errors += _quarter_errors(self.through)
        if not 0.5 <= float(self.coverage) < 1:
            errors.append("the coverage is a probability, e.g. 0.9 for 90%")
        if self.bands == "past errors" and not errors:
            if not self.backtest:
                return ["choose the backtest whose errors make the band (Nowcast backtest by release day…), or a normal band"]
            bt = session.objects.get(self.backtest)
            if not isinstance(bt, NowcastBacktest):
                return [f"{self.backtest} is not a nowcast backtest"]
            try:
                error_band(tuple(bt.errors(int(self.days))), float(self.coverage))
            except (PyMetrixError, ValueError) as exc:  # too few errors for the coverage, or none scored yet
                errors.append(str(exc))
        return errors

    def to_call(self, session: Session | None = None) -> Any:
        from ..calls import make_call, method_call
        from ..codec import Ref
        from ..nowcast import FittedBridge, FittedDynamicFactor

        cls = type(session.objects[self.model]) if session is not None and self.model in session.objects else (
            FittedBridge if self.low else FittedDynamicFactor)  # the recorded code is the same for each kind
        through = {"through": self.through.strip()} if self.through.strip() else {}
        last = {"output": self.name, "recorded_by": self.command_id}
        here = {} if self.bands == "past errors" else last
        if cls is FittedDynamicFactor:
            density = method_call(cls, "nowcast_density", Ref(self.model), variable=self.variable.strip(), coverage=float(self.coverage),
                                  **through, **here)
        else:
            density = method_call(cls, "nowcast_density", Ref(self.model), low=Ref(self.low), high=Ref(self.high),
                                  coverage=float(self.coverage), **through, **here)
        if self.bands != "past errors":
            return density
        return make_call("pymetrix:nowcast_density.with_past_errors", density, errors=Ref(self.backtest), days=int(self.days), **last)

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()
