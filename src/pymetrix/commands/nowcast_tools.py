"""Dialogs for the newer nowcasting tools, in Estimate → Mixed frequency (and, for transformation codes, Data →
Transform): the quantile bridge equation and its growth-at-risk nowcast (pymetrix.QuantileBridge), targeted
predictors (pymetrix.TargetedPredictors), the mixed-frequency BVAR (pymetrix.MixedFrequencyBVAR), weekly data made
monthly (pymetrix.weekly_to_monthly), ALFRED vintages and their revisions (pymetrix.read_vintages,
pymetrix.revision_analysis), a release calendar from a table, from FRED or from rules (pymetrix.ReleaseCalendar.from_table,
from_fred, from_rules) and FRED-MD
transformation codes (pymetrix.apply_tcodes)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from .nowcast import _RELEASE_LAGS_HELP, _datasets, _day_errors, _mask, _mask_errors, _names, _release_lag_errors, _release_lags, _time_series
from .registry import Command, Widget, command, renamed_fields

if TYPE_CHECKING:
    from .session import Session

_MODELS_TOPICS: tuple[str, ...] = ("nowcasting-models", "nowcasting")
_REAL_TIME_TOPICS: tuple[str, ...] = ("real-time-data", "nowcasting")
_MASK_HELP = "periods left out of the estimation sample, e.g. 2020-03 to 2021-06; ranges and periods separated by semicolons; empty = none"


def _numbers(text: str) -> list[float]:
    return [float(x) for x in text.replace(";", ",").replace(" ", ",").split(",") if x.strip()]


def _quarter_errors(text: str, what: str) -> list[str]:
    import pandas as pd

    if not text.strip():
        return []
    try:
        pd.Period(text.strip(), freq="Q")
    except ValueError:
        return [f"{what} is a quarter written like 2025Q1, not {text!r}"]
    return []


def _series_errors(session: Session, dataset: str, names: list[str]) -> list[str]:
    data = session.objects.get(dataset)
    known = set(getattr(data, "names", ()))
    return [f"no series {n!r} in {dataset}" for n in names if n not in known]


def _call(call_id: str, receiver: Any = None, /, **arguments: Any) -> Any:
    from ..calls import make_call

    return make_call(call_id, receiver, **arguments) if receiver is not None else make_call(call_id, **arguments)


class _Runs:
    """run() and to_code() through the dialog's call, as every recorded dialog does."""

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)  # type: ignore[attr-defined]

    def to_code(self) -> str:
        return self.to_call().to_code()  # type: ignore[attr-defined]


# -- quantile nowcasts and growth at risk ---------------------------------------------------------------------------


@command(menu="Estimate/Quantile bridge equation (growth at risk)...")
@dataclass(frozen=True)
class FitQuantileBridge(_Runs, Command):
    """Quantile regressions of a quarterly series on monthly indicators: the quantiles of this quarter's growth, and
    growth at risk, from the months already out.

    As in a bridge equation, each indicator's missing months at the end are forecast by an autoregression, and the
    indicators enter as their quarterly averages (Combine months by), or each month of the quarter apart
    (Form: U-MIDAS, indicators written as plain names). Each quantile is its own quantile regression; the skewed t
    (Azzalini and Capitanio) is matched to the 5%, 25%, 75% and 95% quantiles, as growth at risk does for quarterly
    data. Next ▸ Quantile nowcast and growth at risk gives this quarter's quantiles, growth at risk (the skewed t's
    5% quantile) and expected shortfall; Next ▸ Nowcast backtest scores the quantiles by pinball loss, CRPS and PITs.
    Quantile regressions in the tails need many quarters: with 80 quarters a 5% quantile rests on four below it.

    Masked periods (under Advanced) leave those quarters out of the estimation sample, e.g. 2020-03 to 2021-06 for
    the pandemic (a quarter is masked when any of its months is): ranges and single periods separated by semicolons.
    Their values are still used as lags.
    """

    maturity: ClassVar[str] = "beta"
    topics: ClassVar[tuple[str, ...]] = _MODELS_TOPICS
    results: ClassVar[tuple[tuple[str, str], ...]] = (("Summary", "each quantile's coefficients"),)

    formula: Annotated[str, Widget("formula", help="e.g. gy ~ gr + pmi (the quarterly series on monthly indicators)")]
    low: Annotated[str, Widget("object", source="Dataset", help="the quarterly data with the series in the formula")]
    high: Annotated[str, Widget("object", source="Dataset", help="the monthly indicators; they may end in different months")] = "data"
    form: Annotated[Literal["bridge", "umidas"], Widget("choice", help="bridge: each indicator's quarterly average; umidas: each month "
                                                                       "of the quarter apart (indicators as plain names)")] = "bridge"
    how: Annotated[Literal["mean", "sum", "last"], Widget("choice", help="how three months make a quarter (bridge form): mean for rates "
                                                                         "and indices, sum for flows, last for stocks")] = "mean"
    quantiles: Annotated[str, Widget("text", help="the quantiles estimated, e.g. 0.05, 0.25, 0.5, 0.75, 0.95; they must include 0.05, 0.25, "
                                                  "0.75 and 0.95, which the skewed t is matched to")] = "0.05, 0.25, 0.5, 0.75, 0.95"
    name: str = "qbridge"
    fill_lags: Annotated[int, Widget("number", min=1, max=12, advanced=True, help="lags of the autoregressions that forecast each "
                                                                                 "indicator's missing months")] = 2
    mask: Annotated[str, Widget("text", advanced=True, help=_MASK_HELP)] = ""

    def _spec(self) -> Any:
        from ..nowcast_quantile import LEVELS, QuantileBridge

        more: dict[str, Any] = {}
        levels = tuple(sorted(_numbers(self.quantiles)))
        if levels != LEVELS:
            more["quantiles"] = levels
        if self.form != "bridge":
            more["form"] = self.form
        if self.how != "mean":
            more["how"] = self.how
        if self.fill_lags != 2:
            more["fill_lags"] = int(self.fill_lags)
        if _mask(self.mask):
            more["mask"] = _mask(self.mask)
        return QuantileBridge(self.formula, **more)

    def validate(self, session: Session) -> list[str]:
        from ..errors import SpecificationError

        errors = _datasets(session, self.low, self.high) + _mask_errors(self.mask)
        try:
            self._spec()
        except ValueError as exc:
            errors.append(str(exc) if isinstance(exc, SpecificationError) else f"write the quantiles as numbers, e.g. 0.05, 0.5, 0.95; not {self.quantiles!r}")
        return errors

    def to_call(self) -> Any:
        from ..codec import Ref

        return _call("pymetrix:quantile_bridge.fit", self._spec(), output=self.name, recorded_by=self.command_id, low=Ref(self.low),
                     high=Ref(self.high))


@command(menu="Estimate/Quantile nowcast and growth at risk...")
@dataclass(frozen=True)
class NowcastQuantiles(_Runs, Command):
    """This quarter's quantiles from a quantile bridge equation, the skewed t matched to them, growth at risk and the
    expected shortfall.

    Give the data as known on the day (Data → Real-time data → Data as known on a day…): the quarters after the
    quarterly series' last figure, through the indicators' latest quarter (or Through), are nowcast. Growth at risk
    is the skewed t's 5% quantile, the expected shortfall its mean below it; the window draws the latest quarter's
    density. Where the fitted quantiles cross they are put in order.
    """

    maturity: ClassVar[str] = "beta"
    topics: ClassVar[tuple[str, ...]] = _MODELS_TOPICS
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "each quarter's quantiles, the skewed t's parameters, growth at risk and expected shortfall"),
        ("Graph", "the latest quarter's density, with growth at risk"),
    )

    model: Annotated[str, Widget("object", source="FittedQuantileBridge", help="a fitted quantile bridge equation")]
    low: Annotated[str, Widget("object", source="Dataset", help="the quarterly data, as known on the day")]
    high: Annotated[str, Widget("object", source="Dataset", help="the monthly indicators, as known on the day")] = "data"
    name: str = "quantile_nowcast"
    through: Annotated[str, Widget("period", advanced=True, help="nowcast through this quarter, e.g. 2025Q2; empty = the quarter of the "
                                                                 "latest month")] = ""

    def validate(self, session: Session) -> list[str]:
        from ..nowcast_quantile import FittedQuantileBridge

        if not isinstance(session.objects.get(self.model), FittedQuantileBridge):
            return [f"{self.model or 'the model'} is not a fitted quantile bridge equation (Estimate → Mixed frequency → Quantile bridge equation)"]
        return _datasets(session, self.low, self.high) + _quarter_errors(self.through, "through")

    def to_call(self) -> Any:
        from ..codec import Ref

        return _call("pymetrix:fitted_quantile_bridge.nowcast_quantiles", Ref(self.model), output=self.name, recorded_by=self.command_id,
                     low=Ref(self.low), high=Ref(self.high), through=self.through.strip() or None)


# -- targeted predictors and the mixed-frequency BVAR ---------------------------------------------------------------


@command(menu="Estimate/Targeted predictors...")
@dataclass(frozen=True)
class FitTargetedPredictors(_Runs, Command):
    """Choose the monthly indicators that help predict a quarterly series (Bai and Ng's targeted predictors), then
    nowcast it with a factor model or a bridge equation on those kept.

    Each candidate's quarterly average is tested in a regression of the series on its own lags and that candidate:
    hard thresholding keeps those whose t-statistic passes Threshold; soft thresholding keeps the first few (Keep) to
    enter least angle regression or the elastic net, so an indicator that repeats what others say enters late. The
    window lists every candidate, its t-statistic or the step it entered at, and whether it was kept. Choosing
    again on each day's data is what Nowcast backtest by release day does with the result.
    """

    maturity: ClassVar[str] = "beta"
    topics: ClassVar[tuple[str, ...]] = _MODELS_TOPICS
    results: ClassVar[tuple[tuple[str, str], ...]] = (("Summary", "the indicators kept and the model estimated on them"),
                                                      ("Selection", "each candidate: its statistic or entry step, and whether kept"))

    variable: Annotated[str, Widget("text", help="the quarterly series to nowcast, e.g. gy")]
    low: Annotated[str, Widget("object", source="Dataset", help="the quarterly data with that series")]
    high: Annotated[str, Widget("object", source="Dataset", help="the monthly indicators to choose from")] = "data"
    candidates: Annotated[str, Widget("series", depends_on="high", multiple=True, help="the indicators to choose from; empty = every series")] = ""
    rule: Annotated[Literal["hard", "lars", "elastic_net"], Widget("choice", help="hard: t-tests one at a time; lars or elastic_net: the "
                                                                                  "first to enter, jointly (soft thresholding)")] = "hard"
    threshold: Annotated[float, Widget("number", min=0, max=10, step=0.05, help="hard thresholding: keep indicators whose |t| is above "
                                                                                 "this (1.65: 10% two-sided)")] = 1.65
    keep: Annotated[int, Widget("number", min=1, max=100, help="soft thresholding: how many of the first to enter are kept")] = 5
    lags: Annotated[int, Widget("number", min=0, max=8, help="lags of the series in the selection regressions")] = 1
    model: Annotated[Literal["factor", "bridge"], Widget("choice", help="the model on the indicators kept: a dynamic factor model or a "
                                                                        "bridge equation")] = "factor"
    factors: Annotated[int, Widget("number", min=1, max=5, help="factor model: the number of common factors")] = 1
    name: str = "targeted"
    l1_ratio: Annotated[float, Widget("number", min=0.01, max=1, step=0.05, advanced=True, help="elastic net: the weight on the lasso "
                                                                                                "penalty (1 = the lasso)")] = 0.5

    def _spec(self) -> Any:
        from ..nowcast_targeted import TargetedPredictors

        more: dict[str, Any] = {}
        for field, default in (("rule", "hard"), ("threshold", 1.65), ("keep", 5), ("lags", 1), ("model", "factor"), ("factors", 1),
                               ("l1_ratio", 0.5)):
            if getattr(self, field) != default:
                more[field] = getattr(self, field)
        return TargetedPredictors(self.variable.strip(), candidates=tuple(_names(self.candidates)) or None, **more)

    def validate(self, session: Session) -> list[str]:
        errors = _datasets(session, self.low, self.high)
        if errors:
            return errors
        if not self.variable.strip():
            return ["name the quarterly series to nowcast, e.g. gy"]
        errors = _series_errors(session, self.low, [self.variable.strip()]) + _series_errors(session, self.high, _names(self.candidates))
        if self.rule == "elastic_net":
            import importlib.util

            if importlib.util.find_spec("sklearn") is None:
                errors.append('the elastic net needs scikit-learn (pip install "pymetrix[ml]"); choose lars for soft thresholding without it')
        return errors

    def to_call(self) -> Any:
        from ..codec import Ref

        return _call("pymetrix:targeted_predictors.fit", self._spec(), output=self.name, recorded_by=self.command_id, low=Ref(self.low),
                     high=Ref(self.high))


@command(menu="Estimate/Mixed-frequency BVAR...")
@dataclass(frozen=True)
class FitMixedFrequencyBVAR(_Runs, Command):
    """A monthly VAR in which each quarterly series has unobserved monthly values that average to its quarterly
    figures (Schorfheide and Song), under a Minnesota prior, estimated by Gibbs sampling.

    Each draw takes the coefficients from the Minnesota posterior given the months, then the months not observed
    (the quarterly series' months and the indicators' ragged edge) from their distribution given the data, the
    quarterly averages imposed exactly. The nowcast and its band come from those draws. Use growth rates (own-lag
    prior mean 0); Choose the tightness by the marginal likelihood picks the overall tightness once, after the
    burn-in. A long sample with many series is slow: about 20 ms a draw for three series over 25 years.

    The same model runs on quarterly indicators with annual figures (or monthly with annual): the frequencies come
    from the two datasets. In Python, ``prior=SteadyStatePrior(mean=..., sd=...)`` puts a prior on each variable's
    long-run mean instead (Villani 2009).
    """

    maturity: ClassVar[str] = "beta"
    topics: ClassVar[tuple[str, ...]] = ("nowcasting-models", "bayesian-var")
    results: ClassVar[tuple[tuple[str, str], ...]] = (("Summary", "the nowcast of each quarterly series with its band, and the prior"),
                                                      ("Graph", "the monthly path of a quarterly series with its band"))

    monthly: Annotated[str, Widget("text", help="monthly series, e.g. gr, gip, pmi")]
    quarterly: Annotated[str, Widget("text", help="quarterly series, e.g. gy (each gets monthly values that average to its figures)")] = ""
    high: Annotated[str, Widget("object", source="Dataset", help="the dataset with the monthly series")] = "data"
    low: Annotated[str, Widget("object", source="Dataset", help="the quarterly data (if any quarterly series)")] = ""
    lags: Annotated[int, Widget("number", min=1, max=12, help="the VAR's lags, in months")] = 3
    tightness: Annotated[float, Widget("number", min=1e-4, max=10, step=0.05, help="the Minnesota prior's overall tightness (lambda); "
                                                                                    "smaller shrinks more")] = 0.2
    optimize: Annotated[bool, Widget("checkbox", help="choose the tightness by the marginal likelihood, once, after the burn-in")] = False
    aggregation: Annotated[Literal["mean", "sum", "growth"], Widget("choice", help="mean: the quarter's months averaged; sum: "
                                                                                   "added (flows); growth: Mariano and Murasawa's "
                                                                                   "weights, for growth rates of levels")] = "mean"
    draws: Annotated[int, Widget("number", min=1, max=100000, help="draws kept after the burn-in")] = 1000
    burn: Annotated[int, Widget("number", min=0, max=100000, help="draws discarded at the start")] = 500
    name: str = "mfbvar"
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, help="the sampler's seed: the same seed gives the same draws")] = 0

    def _spec(self) -> Any:
        from ..bvar import Minnesota
        from ..mfbvar import MixedFrequencyBVAR

        more: dict[str, Any] = {}
        if self.tightness != 0.2 or self.optimize:
            more["prior"] = Minnesota(tightness=float(self.tightness), own_mean=0.0, optimize=bool(self.optimize))
        for field, default in (("lags", 3), ("aggregation", "mean"), ("draws", 1000), ("burn", 500), ("seed", 0)):
            if getattr(self, field) != default:
                more[field] = getattr(self, field)
        return MixedFrequencyBVAR(tuple(_names(self.monthly)), quarterly=tuple(_names(self.quarterly)), **more)

    def validate(self, session: Session) -> list[str]:
        errors = _datasets(session, self.high, self.low)
        if errors:
            return errors
        if not _names(self.monthly):
            return ["give the monthly series"]
        if _names(self.quarterly) and not self.low:
            return ["choose the quarterly data for the quarterly series"]
        errors = _series_errors(session, self.high, _names(self.monthly))
        return errors + (_series_errors(session, self.low, _names(self.quarterly)) if self.low else [])

    def to_call(self) -> Any:
        from ..codec import Ref

        return _call("pymetrix:mixed_frequency_bvar.fit", self._spec(), output=self.name, recorded_by=self.command_id,
                     low=Ref(self.low) if self.low else None, high=Ref(self.high))


# -- weekly data ----------------------------------------------------------------------------------------------------


@command(menu="Estimate/Weekly to monthly...")
@dataclass(frozen=True)
class WeeklyToMonthly(_Runs, Command):
    """Weekly or daily series as monthly ones up to the ragged edge: each complete month's mean, and the month so far
    as a series of its own (claims_mtd: the month's weeks up to the same day of the month).

    With a day, only the values published by then are used (each series' publication lag), so the result is what a
    nowcaster had on that day; put it beside the monthly indicators (in code, join_monthly) for a factor model or
    a bridge equation. Month so far: a separate series (the default), filled into the latest month (Fill), or left
    out (Drop). The backtest and the tracking chart do this afresh on each day (weekly=, in code).
    """

    maturity: ClassVar[str] = "beta"
    topics: ClassVar[tuple[str, ...]] = _MODELS_TOPICS

    data: Annotated[str, Widget("object", source="Dataset", help="the weekly or daily series")] = "data"
    when: Annotated[str, Widget("text", label="On the day", help="a date, e.g. 2025-02-15: the data as known then; empty = all the data")] = ""
    series: Annotated[str, Widget("series", depends_on="data", multiple=True, help="the series to make monthly; empty = all")] = ""
    how: Annotated[Literal["mean", "sum", "last"], Widget("choice", help="how a month's values make the month: mean, sum (flows) or the last")] = "mean"
    partial: Annotated[Literal["separate", "fill", "drop"], Widget("choice", help="the month so far: a series of its own (name_mtd), "
                                                                                  "filled into the latest month, or left out")] = "separate"
    name: str = "weekly_monthly"
    suffix: Annotated[str, Widget("text", advanced=True, help="the ending of the month-so-far series' names")] = "_mtd"
    release_lags: Annotated[str, Widget("text", advanced=True, help=_RELEASE_LAGS_HELP)] = ""

    def validate(self, session: Session) -> list[str]:
        data, errors = _time_series(session, self.data)
        if errors:
            return errors
        if data.frame.index.freqstr[0] not in ("W", "D", "B"):
            return [f"{self.data} is by {data.frame.index.freqstr}: choose weekly or daily data"]
        errors = _series_errors(session, self.data, _names(self.series)) + _day_errors(self.when, False)
        if not self.suffix.strip():
            errors.append("give the ending of the month-so-far series' names, e.g. _mtd")
        return errors + _release_lag_errors(self.release_lags, list(data.names))

    def to_call(self) -> Any:
        from ..codec import Ref

        more: dict[str, Any] = {}
        if _names(self.series):
            more["names"] = _names(self.series)
        if self.how != "mean":
            more["how"] = self.how
        if self.partial != "separate":
            more["partial"] = self.partial
        if _release_lags(self.release_lags):
            more["lags"] = _release_lags(self.release_lags)
        if self.suffix.strip() != "_mtd":
            more["suffix"] = self.suffix.strip()
        return _call("pymetrix:weekly_to_monthly", output=self.name, recorded_by=self.command_id, data=Ref(self.data),
                     when=self.when.strip() or None, **more)


# -- real-time data: vintages, revisions, release calendars ---------------------------------------------------------


@command(menu="Data/Vintages from ALFRED...")
@dataclass(frozen=True)
class ReadVintages(_Runs, Command):
    """Every vintage of a FRED series, as ALFRED keeps them: a table of reference periods by vintage date, with each
    period's first, second and latest release.

    ALFRED needs a FRED API key (free from FRED): set FRED_API_KEY, or type it in Data → Get data… (kept for the
    session only, never saved; the step's code does not hold it). Give dates under Vintages for the data as they
    stood on those days only, instead of every vintage. ALFRED's answer is kept on disk (~/.pymetrix/cache/alfred,
    never the key): a day for every vintage, for good for vintages all in the past; Read ALFRED afresh (under Advanced)
    reads it afresh. An address instead of a FRED ID reads another real-time database, with no key: philly://ROUTPUT
    the Philadelphia Fed's, ecb-rtd://Q.S0.S.G_GDPM_TO_C.E the ECB's for the euro area (a series' key in its RTD
    dataflow, listed in Data → Get data… under SDMX, ECB), oecd-rev://USA.Q.B1GQ_Q the OECD's revisions database
    (monthly editions since 1999, each dated its month's last day), bbk-rt://Q.DE.Y.A.AG1.CA010.A.I the Bundesbank's
    for Germany (a series' key in its BBKRT dataflow, without the release), ons-rt://ABMI the ONS's revisions triangle
    for UK GDP growth (MGDP, IOP, UNEMPLOYMENT_RATE and the others in ons_rt.TRIANGLES), boc-rt://GDP the Bank of
    Canada's (its staff projections' history, quarterly since the 1970s and 1980s, five years behind), statcan-rt://GDP Statistics Canada's GDP vintages (every release since 2012, GDP_MONTHLY and the
    others in statcan_rt.SERIES). Next ▸ Revision analysis describes the revisions; the table
    makes a nowcast backtest real-time (vintages=, in code) and its first releases the outturns it is scored against
    (outturn="first").
    """

    maturity: ClassVar[str] = "beta"
    topics: ClassVar[tuple[str, ...]] = ("real-time-data", "data-connectors")
    results: ClassVar[tuple[tuple[str, str], ...]] = (("Summary", "each period's first, second and latest release"),
                                                      ("Graph", "the vintages of the latest periods"))

    series: Annotated[str, Widget("text", help="a FRED series ID, e.g. GDPC1; or philly://ROUTPUT, "
                                               "ecb-rtd://Q.S0.S.G_GDPM_TO_C.E, oecd-rev://USA.Q.B1GQ_Q, "
                                               "bbk-rt://Q.DE.Y.A.AG1.CA010.A.I, ons-rt://ABMI, boc-rt://GDP, statcan-rt://GDP (no key)")]
    vintages: Annotated[str, Widget("text", help="vintage dates, e.g. 2020-01-30, 2020-04-29: the data as they stood on each; "
                                                 "empty = every vintage")] = ""
    start: Annotated[str, Widget("period", help="the first period kept, e.g. 2000Q1; empty = from the start")] = ""
    end: Annotated[str, Widget("period", help="the last period kept; empty = to the latest")] = ""
    name: str = "vintages"
    refresh: Annotated[bool, Widget("checkbox", advanced=True, label="Read ALFRED afresh",
                                    help="read ALFRED rather than the copy of its answer kept on disk (kept a day for every "
                                         "vintage, for good for vintages all in the past)")] = False

    def _dates(self) -> list[str]:
        return _names(self.vintages)

    def validate(self, session: Session) -> list[str]:
        from ..connectors import api_key

        errors = [] if self.series.strip() else ["give a FRED series ID, e.g. GDPC1"]
        for d in self._dates():
            errors += _day_errors(d, True)
        keyless = self.series.strip().lower().startswith(("philly://", "ecb-rtd://", "oecd-rev://", "bbk-rt://", "ons-rt://", "boc-rt://", "statcan-rt://"))  # these need none
        if not keyless and not api_key("fred"):
            errors.append("ALFRED needs a FRED API key: set FRED_API_KEY, or enter it in Data → Get data… (kept for this session only)")
        return errors

    def to_call(self) -> Any:
        return _call("pymetrix:read_vintages", output=self.name, recorded_by=self.command_id, series=self.series.strip(),
                     vintages=self._dates() or None, start=self.start.strip() or None, end=self.end.strip() or None,
                     refresh=bool(self.refresh))


@command(menu="Data/Revision analysis...")
@dataclass(frozen=True)
class AnalyseRevisions(_Runs, Command):
    """Describe a series' revisions from its vintages, and test whether they are news or noise.

    The revisions from each period's first release to its second, third... (up to Releases) and to its final value
    (the latest, or a release number): their mean (and its t-statistic), spread, mean absolute size and size
    relative to the series. Mankiw and Shapiro's regressions test two views of the total revision: news (the first
    release is an efficient forecast, so the revision is unrelated to it) and noise (the first release is the truth
    measured with error, so the revision is unrelated to the final value).
    """

    maturity: ClassVar[str] = "beta"
    topics: ClassVar[tuple[str, ...]] = _REAL_TIME_TOPICS
    results: ClassVar[tuple[tuple[str, str], ...]] = (("Summary", "the revisions to each release and to the final value"),
                                                      ("Tests", "the news and noise regressions"))

    vintages: Annotated[str, Widget("object", source="VintageTable,VintageArchive", help="a table of vintages (Vintages from ALFRED…, or "
                                                                                     "one series from Import vintages…)")]
    releases: Annotated[int, Widget("number", min=1, max=40, help="revisions from the first release to each release up to this one")] = 4
    final: Annotated[str, Widget("text", help="the final value: latest, or a release number, e.g. 8")] = "latest"
    first: Annotated[str, Widget("period", help="the first period used, e.g. 1990Q1; empty = from the start")] = ""
    last: Annotated[str, Widget("period", help="the last period used; empty = to the end")] = ""
    name: str = "revisions"

    def _final(self) -> Any:
        text = self.final.strip() or "latest"
        return int(text) if text.isdigit() else text

    def validate(self, session: Session) -> list[str]:
        from ..vintage_files import VintageArchive
        from ..vintages import VintageTable

        obj = session.objects.get(self.vintages)
        if isinstance(obj, VintageArchive) and len(obj) != 1:
            return [f"{self.vintages} holds the vintages of {len(obj)} series ({', '.join(obj)}): revision analysis takes one; import "
                    "the series alone, or use revision_analysis(archive['name']) in code"]
        if not isinstance(obj, (VintageTable, VintageArchive)):
            return [f"{self.vintages or 'the vintages'} is not a table of vintages (Vintages from ALFRED… or Import vintages…)"]
        final = self._final()
        return [] if final == "latest" or (isinstance(final, int) and final >= 1) else [f"the final value is latest or a release number, not {self.final!r}"]

    def to_call(self) -> Any:
        from ..codec import Ref

        periods = (self.first.strip() or None, self.last.strip() or None)
        return _call("pymetrix:revision_analysis", output=self.name, recorded_by=self.command_id, vintages=Ref(self.vintages),
                     releases=int(self.releases), final=self._final(), periods=periods if any(periods) else None)


def _releases(text: str) -> dict[str, list[str]] | None:
    """``"employment: payrolls, unemp; prices: cpi"`` -> {"employment": ["payrolls", "unemp"], "prices": ["cpi"]}."""
    out = {}
    for part in [p for p in text.split(";") if p.strip()]:
        release, _, members = part.partition(":")
        out[release.strip()] = _names(members.replace(" ", ","))
    return out or None


_SOURCES = ("a table", "FRED", "rules", "vintages")


@command(menu="Data/Release calendar...")
@dataclass(frozen=True)
class ReleaseCalendarFromTable(_Runs, Command):
    """The day each figure was (or will be) published, from the Source chosen: a table, FRED's release calendar, rules
    (a weekday or a day of the month) or vintages.

    A table is a CSV file with a series (or release) column, a period (2025-01, 2025Q1) and the release date. FRED
    gives each series' release days, past and scheduled (it needs an API key). Rules give the days of releases no
    table or provider lists: name: rule; name: rule, each rule one of first (second, third, fourth, last)
    Monday...Sunday, first (2nd, 3rd... last) business day, day 28 or about the 28th, in the month after the period
    (add ", 2 months after" for a later month), skipping weekends and the holidays chosen. Vintages give the day each
    figure was first published: the first vintage in which it has a value. Each source works as its own dialog did
    until 0.1.0a30 (Release calendar from a table, from FRED, from rules and from vintages), and records the same call.

    A row may name a release instead of a series (the Employment Situation, for payrolls, unemployment and hours):
    Releases lists each release's series, e.g. employment: payrolls, unemp; and the row stands for each of them. In
    code, as_of, nowcast_backtest and nowcast_tracking take the calendar (calendar=) and date each figure by its
    release; tracking then adds the news up by release.

    A project keeps the table as read, so opening it dates each figure as when it was saved, whatever the file holds
    by then (a changed file is named, and File > Refresh data... reads it again). Keep linked to the file (under
    Advanced) keeps the project tied to the file instead: opening the project checks the file is there and unchanged
    (its SHA-256 as read) and refuses to open otherwise, until the file is restored or read again.
    """

    maturity: ClassVar[str] = "beta"
    topics: ClassVar[tuple[str, ...]] = (*_REAL_TIME_TOPICS, "data-connectors")
    results: ClassVar[tuple[tuple[str, str], ...]] = (("Summary", "each release, its series and the days it came out"),)
    form_order: ClassVar[tuple[str, ...]] = ("source", "path", "series", "first_day", "last_day", "rules", "first", "last",
                                             "holidays", "vintages", "releases", "name")

    path: Annotated[str, Widget("file", source="Tables (*.csv);;All files (*)", show_if=("source", ("a table",)), required=True,
                                help="a CSV file with series or release, period and date columns")] = ""
    releases: Annotated[str, Widget("text", show_if=("source", ("a table", "rules", "vintages")),
                                    help="release: series; release: series, e.g. employment: payrolls, unemp; empty = each "
                                         "series alone (or, from a table, each row names a series)")] = ""
    name: str = "calendar"
    linked: Annotated[bool, Widget("checkbox", advanced=True, label="Keep linked to the file", show_if=("source", ("a table",)),
                                   help="opening the project checks the file is unchanged and refuses otherwise, rather than "
                                        "using the copy the project keeps; File > Refresh data... reads it again")] = False
    # 0.1.0a30: the other three sources, each as its own dialog had them (steps saved before are of a table)
    source: Annotated[Literal["a table", "FRED", "rules", "vintages"],
                      Widget("choice", label="Source", help="where the days come from: a CSV table, FRED's release calendar, rules by weekday "
                                            "or day of the month, or the first vintage holding each figure")] = "a table"
    series: Annotated[str, Widget("text", show_if=("source", ("FRED",)), required=True,
                                  help="FRED series, each as name=ID, e.g. emp=PAYEMS, gdp=GDPC1; an ID alone is named in lower case")] = ""
    first_day: Annotated[str, Widget("text", show_if=("source", ("FRED",)),
                                     help="the first release day read, e.g. 2015-01-01; empty = every one")] = ""
    last_day: Annotated[str, Widget("text", show_if=("source", ("FRED",)),
                                    help="the last release day read; empty = every scheduled one")] = ""
    rules: Annotated[str, Widget("text", show_if=("source", ("rules",)), required=True,
                                 help="name: rule; name: rule, e.g. pmi: first business day; emp: first Friday; cpi: about the 13th")] = ""
    first: Annotated[str, Widget("period", show_if=("source", ("rules",)), required=True,
                                 help="the first period, e.g. 2024-01 or 2024Q1")] = ""
    last: Annotated[str, Widget("period", show_if=("source", ("rules",)), required=True,
                                help="the last period, e.g. 2026-12 (the same frequency as the first)")] = ""
    holidays: Annotated[Literal["US federal", "England and Wales", "euro area (TARGET)", "none"],
                        Widget("choice", label="Skip holidays", show_if=("source", ("rules",)),
                               help="a release day on one of these holidays moves to the next business day: US federal holidays, "
                                    "bank holidays in England and Wales, the euro area's TARGET2 closing days, or none (weekends "
                                    "only)")] = "US federal"
    vintages: Annotated[str, Widget("object", source="VintageTable,VintageArchive", multiple=True, show_if=("source", ("vintages",)),
                                    required=True, help="tables of vintages, one per series (Vintages from ALFRED…, or Import vintages…)")] = ""

    def _other(self) -> Command | None:
        """The source's own dialog (hidden since 0.1.0a30), which checks and builds the call; None for a table."""
        if self.source == "FRED":
            return ReleaseCalendarFromFred(self.series, start=self.first_day, end=self.last_day, name=self.name)
        if self.source == "rules":
            return ReleaseCalendarFromRules(self.rules, self.first, self.last, holidays=self.holidays, releases=self.releases,
                                            name=self.name)
        if self.source == "vintages":
            return ReleaseCalendarFromVintages(self.vintages, releases=self.releases, name=self.name)
        return None

    def validate(self, session: Session) -> list[str]:
        other = self._other()
        if other is not None:
            return other.validate(session)
        errors = [] if self.path.strip() and session.source_exists(self.path.strip()) else [f"no file {self.path!r}" if self.path.strip() else "choose the CSV file"]
        for part in [p for p in self.releases.split(";") if p.strip()]:
            release, colon, members = (x.strip() for x in part.partition(":"))
            if not colon or not release or not members:
                errors.append(f"write each release as name: series, e.g. employment: payrolls, unemp; not {part.strip()!r}")
        return errors

    def to_call(self) -> Any:
        other = self._other()
        if other is not None:
            from dataclasses import replace

            return replace(other.to_call(), source=self.command_id)  # recorded by this dialog
        return _call("pymetrix:release_calendar.from_table", output=self.name, recorded_by=self.command_id, table=self.path.strip(),
                     releases=_releases(self.releases))

    def run(self, session: Session) -> Any:
        from ..models.source_files import linked_files

        if self.source != "a table":
            return self.to_call().run(session)

        with linked_files(self.linked):  # a linked file is checked against its SHA-256 when a project is opened
            return self.to_call().run(session)


def _pairs(text: str) -> dict[str, str]:
    """``"emp=PAYEMS, gdp=GDPC1"`` -> {"emp": "PAYEMS", "gdp": "GDPC1"}; an ID alone maps to itself."""
    out = {}
    for part in [p for p in text.replace(";", ",").split(",") if p.strip()]:
        name, eq, value = part.partition("=")
        out[name.strip()] = value.strip() if eq else name.strip()
    return out


@command(menu=None)  # Data → Real-time data → Release calendar… (Source: FRED) until 0.1.0a30: a Source of Release calendar…
@dataclass(frozen=True)
class ReleaseCalendarFromFred(_Runs, Command):
    """The day each figure was published, and the days scheduled for those to come, from FRED's release calendar.

    Each series' release (the Employment Situation, Gross Domestic Product...) and its days are read from FRED; each
    day publishes the latest period ended before it, less the series' own delay (from its latest figure), and only a
    period's first day is kept (later days are revised estimates). Name each FRED series as the data name it, e.g.
    emp=PAYEMS, gdp=GDPC1 (an ID alone is named in lower case). Monthly, quarterly and annual series. FRED needs an
    API key (free from FRED): set FRED_API_KEY, or type it in Data → Get data… (kept for the session only, never
    saved; the step's code does not hold it). For releases FRED does not list, Release calendar… (Source: rules) gives the
    days by weekday and holiday rules.
    """

    maturity: ClassVar[str] = "beta"
    topics: ClassVar[tuple[str, ...]] = (*_REAL_TIME_TOPICS, "data-connectors")
    results: ClassVar[tuple[tuple[str, str], ...]] = (("Summary", "each release, its series and the days it came out or will"),)

    series: Annotated[str, Widget("text", help="FRED series, each as name=ID, e.g. emp=PAYEMS, gdp=GDPC1; an ID alone is named in lower case")]
    start: Annotated[str, Widget("text", help="the first release day read, e.g. 2015-01-01; empty = every one")] = ""
    end: Annotated[str, Widget("text", help="the last release day read; empty = every scheduled one")] = ""
    name: str = "calendar"

    def _series(self) -> dict[str, str] | list[str]:
        pairs = _pairs(self.series)
        return list(pairs.values()) if all(k == v for k, v in pairs.items()) else pairs

    def validate(self, session: Session) -> list[str]:
        from ..connectors import api_key

        errors = [] if _pairs(self.series) else ["give FRED series, e.g. emp=PAYEMS, gdp=GDPC1"]
        for d in (self.start.strip(), self.end.strip()):
            if d:
                errors += _day_errors(d, True)
        if not api_key("fred"):
            errors.append("FRED needs an API key: set FRED_API_KEY, or enter it in Data → Get data… (kept for this session only)")
        return errors

    def to_call(self) -> Any:
        return _call("pymetrix:release_calendar.from_fred", output=self.name, recorded_by=self.command_id, series=self._series(),
                     start=self.start.strip() or None, end=self.end.strip() or None)


@command(menu=None)  # Data → Real-time data → Release calendar… (Source: rules) until 0.1.0a30: a Source of Release calendar…
@dataclass(frozen=True)
class ReleaseCalendarFromRules(_Runs, Command):
    """Release days by rule, for releases no table or provider lists: a survey out on the first business day, a
    report on the first Friday, another about the 28th (the next business day when that is not one).

    Rules: name: rule; name: rule, each rule one of first (second, third, fourth, last) Monday...Sunday, first (2nd,
    3rd... last) business day, day 28 or about the 28th, in the month after the period; add ", 2 months after" for a
    later month. Weekends are skipped, and the holidays chosen in Skip holidays: US federal holidays (the default),
    bank holidays in England and Wales (substitute days and one-off royal occasions included), the euro area's TARGET2
    closing days, or none (weekends only). The periods run
    from First period to Last period (months like 2025-01, or quarters like 2025Q1: a quarter's month after is the one
    after its last month). In code, cal.merge(other) puts calendars together.
    """

    maturity: ClassVar[str] = "beta"
    schema_version: ClassVar[int] = 2  # 2: Skip holidays (US, England and Wales, TARGET or none) in place of Skip US federal holidays
    topics: ClassVar[tuple[str, ...]] = _REAL_TIME_TOPICS
    results: ClassVar[tuple[tuple[str, str], ...]] = (("Summary", "each series and the days its figures come out"),)

    rules: Annotated[str, Widget("text", help="name: rule; name: rule, e.g. pmi: first business day; emp: first Friday; cpi: about the 13th")]
    start: Annotated[str, Widget("period", help="the first period, e.g. 2024-01 or 2024Q1")]
    end: Annotated[str, Widget("period", help="the last period, e.g. 2026-12 (the same frequency as the first)")]
    holidays: Annotated[Literal["US federal", "England and Wales", "euro area (TARGET)", "none"],
                        Widget("choice", label="Skip holidays",
                               help="a release day on one of these holidays moves to the next business day: US federal holidays, "
                                    "bank holidays in England and Wales, the euro area's TARGET2 closing days, or none (weekends "
                                    "only)")] = "US federal"
    releases: Annotated[str, Widget("text", help="release: series; release: series, e.g. surveys: pmi, ism; empty = each series alone")] = ""
    name: str = "calendar"

    def _rules(self) -> dict[str, str]:
        out = {}
        for part in [p for p in self.rules.split(";") if p.strip()]:
            series, _, rule = (x.strip() for x in part.partition(":"))
            out[series] = rule
        return out

    def validate(self, session: Session) -> list[str]:
        import pandas as pd

        from ..release_calendar import ReleaseCalendarError, parse_rule

        errors = []
        for part in [p for p in self.rules.split(";") if p.strip()]:
            series, colon, rule = (x.strip() for x in part.partition(":"))
            if not colon or not series or not rule:
                errors.append(f"write each rule as name: rule, e.g. pmi: first business day; not {part.strip()!r}")
                continue
            try:
                parse_rule(rule)
            except ReleaseCalendarError as exc:
                errors.append(str(exc))
        if not self.rules.strip():
            errors.append("give a rule for each series, e.g. pmi: first business day")
        try:
            first, last = pd.Period(self.start.strip()), pd.Period(self.end.strip())
            if first.freqstr != last.freqstr:
                errors.append("the first and last periods are of one frequency, e.g. 2024-01 and 2026-12")
            elif last < first:
                errors.append("the last period is before the first")
        except ValueError:
            errors.append("give the first and last periods, e.g. 2024-01 and 2026-12")
        return errors

    def to_call(self) -> Any:
        return _call("pymetrix:release_calendar.from_rules", output=self.name, recorded_by=self.command_id, rules=self._rules(),
                     start=self.start.strip(), end=self.end.strip(), holidays=_HOLIDAYS[self.holidays],
                     releases=_releases(self.releases))


@command(menu=None)  # Data → Real-time data → Release calendar… (Source: vintages) until 0.1.0a30: a Source of Release calendar…
@dataclass(frozen=True)
class ReleaseCalendarFromVintages(_Runs, Command):
    """The day each figure was first published, read from vintages: each period's release day is the first vintage
    in which it has a value (with ALFRED's vintages, the day the figure came out).

    A vintage that only revised earlier figures dates nothing: the calendar holds each figure's first release, and
    the revisions stay in the vintages (give them to Back-test nowcasts… or Track a nowcast… as well, and a revision
    counts on the day it came out). Releases names sets of series published together, e.g. Employment Situation:
    payems; series in none stand alone. The calendar holds the days of the past only: for those to come, Release
    calendar from rules… or from FRED…, and in code cal.merge(other).
    """

    maturity: ClassVar[str] = "beta"
    topics: ClassVar[tuple[str, ...]] = _REAL_TIME_TOPICS
    results: ClassVar[tuple[tuple[str, str], ...]] = (("Summary", "each series and the days its figures first came out"),)

    vintages: Annotated[str, Widget("object", source="VintageTable,VintageArchive", multiple=True,
                                    help="tables of vintages, one per series (Vintages from ALFRED…, or Import vintages…)")]
    releases: Annotated[str, Widget("text", help="release: series; release: series, e.g. Employment Situation: payems; "
                                                 "empty = each series alone")] = ""
    name: str = "calendar"

    def _tables(self) -> list[str]:
        return [n.strip() for n in self.vintages.replace(";", ",").split(",") if n.strip()]

    def validate(self, session: Session) -> list[str]:
        from ..vintage_files import VintageArchive
        from ..vintages import VintageTable

        tables = self._tables()
        if not tables:
            return ["choose the vintages (Vintages from ALFRED…, or Import vintages…)"]
        return [f"{n} is not a table of vintages (Vintages from ALFRED…, or Import vintages…)" for n in tables
                if not isinstance(session.objects.get(n), (VintageTable, VintageArchive))]

    def to_call(self) -> Any:
        from ..codec import Ref

        tables = self._tables()
        return _call("pymetrix:release_calendar.from_vintages", output=self.name, recorded_by=self.command_id,
                     vintages=Ref(tables[0]) if len(tables) == 1 else [Ref(n) for n in tables], releases=_releases(self.releases))


_HOLIDAYS = {"US federal": "US", "England and Wales": "UK", "euro area (TARGET)": "TARGET", "none": None}  # the choice -> holidays=
renamed_fields(ReleaseCalendarFromRules.command_id, 1, us_holidays=("holidays", lambda on: "US federal" if on else "none"))


# -- your own vintage archive (Data → Real-time data → Import vintages) ----------------------------------------------------------------


_VINTAGE_FILES = "Tables (*.csv *.xlsx *.xls);;All files (*)"
_INFERRED = "empty = found from the headers"


def _vintage_check(blob: bytes, path: str, key: tuple[Any, ...]) -> Any:
    """The file checked (``pymetrix.vintage_files.check``), kept for the last few files and settings: the dialog's
    preview follows each keystroke."""
    hit = _CHECKED.get(key)
    if hit is None:
        from ..vintage_files import check

        kw = dict(key[2:])
        hit = check(blob, path, **kw)
        _CHECKED[key] = hit
        while len(_CHECKED) > 8:
            _CHECKED.pop(next(iter(_CHECKED)))
    return hit


_CHECKED: dict[tuple[Any, ...], Any] = {}


@command(menu="Data/Import vintages (real-time archive)...")
@dataclass(frozen=True)
class ImportVintages(Command):
    """Vintages from your own archive: the figures as each release published them, from a CSV or Excel file that a
    central bank, ministry or statistics office keeps, without ALFRED or an API key.

    The file has a row per series, observation period, release date and value (Layout: long), or is a real-time
    triangle: a row per period and a column per release date, one series per file or sheet (Layout: wide). The four
    columns are found from the headers (series, id or code; period, date or observation; release, vintage or as of;
    value) and can be chosen under Columns; a file without a series column holds one series, named after the file.
    A release may list every period as it then stood or only those it published or revised: each period's value on a
    day is its latest release on or before that day.

    The Philadelphia Fed's Real-Time Data Set for Macroeconomists (RTDSM) files are read as they come (Layout:
    Philadelphia Fed, or told from the headings): the observation date first (1947:Q1, 1965:M01) and a column per
    vintage named like ROUTPUT65Q4 or CPI98M11, one mnemonic per sheet (Sheet: all reads a whole workbook), each series
    named by its mnemonic in lower case. The headings give no day: a quarterly vintage is dated the 15th of the
    quarter's middle month and a monthly one the 15th of its month, the middle of the period, as the Philadelphia Fed
    describes its vintages (Vintage day and Month of the quarter, under Advanced, change it). Years 65-99 are 1965-1999,
    00-64 are 2000-2064. #N/A cells are missing.

    The preview checks the file as you fill the dialog: problems are named with their row (two values for the same
    series, period and release; a period, date or value that cannot be read), with OK held until they are fixed;
    warnings (a release dated before its period ends, an empty value) are listed and the import goes ahead. With a
    day in Preview as of, the table shows the data as they stood that day; give Save the as-of data as to keep that
    dataset too. It is a historical vintage, and its Overview and every result made from it say so, with the file.

    The vintages work wherever vintages are taken: the nowcast backtest's Vintages (a real-time evaluation), Revision
    analysis… (for one series), policy-rule benchmarks, and in code backtest(..., vintages=archive.at_origins(...)).
    Projects keep a copy of the file, as they keep the data a Load data step read, and read the copy on opening.
    """

    maturity: ClassVar[str] = "beta"
    topics: ClassVar[tuple[str, ...]] = ("vintage-archives", "real-time-data")
    results: ClassVar[tuple[tuple[str, str], ...]] = (("Summary", "each series' periods and release dates"),
                                                      ("Report", "the columns used, the counts and the warnings"))

    path: Annotated[str, Widget("file", source=_VINTAGE_FILES, help="a CSV or Excel file of vintages: series, period, release date "
                                                                  "and value, or a real-time triangle")]
    sheet: Annotated[str, Widget("text", help="Excel: the sheet's name; empty = the first; all = every sheet (a triangle per sheet)")] = ""
    layout: Annotated[Literal["auto", "long", "wide", "rtdsm"], Widget("choice", help="long: a row per series, period, release and value; "
                                                                                      "wide: a real-time triangle, a column per release date; "
                                                                                      "Philadelphia Fed: an RTDSM triangle (ROUTPUT65Q4...); "
                                                                                      "auto: told from the headers")] = "auto"
    series: Annotated[str, Widget("column", depends_on="path", group="Columns", help="the series' ID; " + _INFERRED + " (none: one series)")] = ""
    period: Annotated[str, Widget("column", depends_on="path", group="Columns", help="the observation period, e.g. 2024Q1, 2024-01 or "
                                                                                    "2024-03-31; " + _INFERRED)] = ""
    released: Annotated[str, Widget("column", depends_on="path", group="Columns", help="the release (vintage) date; " + _INFERRED)] = ""
    value: Annotated[str, Widget("column", depends_on="path", group="Columns", help="the value as released; " + _INFERRED)] = ""
    freq: Annotated[Literal["", "Q", "M", "Y"], Widget("choice", help="the periods' frequency: quarters, months or years; empty = told "
                                                                      "from the periods")] = ""
    name: str = "vintages"
    when: Annotated[str, Widget("text", label="Preview as of", help="a date, e.g. 2024-05-15: the data as they stood that day (each "
                                                                   "period's latest release by then); empty = the latest release")] = ""
    dataset: Annotated[str, Widget("text", label="Save the as-of data as", help="a name to keep the data as of that day as a "
                                                                              "dataset too; empty = the vintages only")] = ""
    vintage_day: Annotated[int, Widget("number", min=1, max=28, advanced=True, label="Vintage day (Philadelphia Fed files)",
                                       help="the day of the month an RTDSM vintage is dated: the 15th, the middle of the month")] = 15
    vintage_month: Annotated[int, Widget("number", min=1, max=3, advanced=True, label="Month of the quarter (Philadelphia Fed files)",
                                         help="the month of its quarter a quarterly RTDSM vintage is dated in: 2, the middle month")] = 2

    def _kw(self) -> dict[str, Any]:
        """The reader's arguments other than the path, as the call writes them (only those set)."""
        kw: dict[str, Any] = {k: getattr(self, k).strip() for k in ("series", "period", "released", "value") if getattr(self, k).strip()}
        if self.sheet.strip():
            kw["sheet"] = self.sheet.strip()
        if self.freq:
            kw["freq"] = self.freq
        if self.layout != "auto":
            kw["layout"] = self.layout
        if int(self.vintage_day) != 15:
            kw["vintage_day"] = int(self.vintage_day)
        if int(self.vintage_month) != 2:
            kw["vintage_month"] = int(self.vintage_month)
        return kw

    def _blob(self, session: Session | None) -> bytes | None:
        """The file's contents: a project's copy, when it was opened from one; else the file's."""
        from pathlib import Path

        path = self.path.strip()
        kept = session.opened.get(path) if session is not None else None
        if kept is not None:
            return kept
        from ..models.source_files import refuse_outside_read

        if path:
            refuse_outside_read(Path(path))  # opening a project that is not trusted: the file is not read
        return Path(path).read_bytes() if path and Path(path).is_file() else None

    def checked(self, session: Session | None = None) -> tuple[Any, list[str], list[str], dict[str, Any]]:
        """The archive the file gives (None when it has errors), the errors, the warnings and the columns used."""
        import hashlib

        blob = self._blob(session)
        if blob is None:
            return None, ["choose the file of vintages" if not self.path.strip() else f"no file {self.path.strip()!r}"], [], {}
        kw = self._kw()
        key = (self.path.strip(), hashlib.sha256(blob).hexdigest(), *sorted(kw.items()))
        return _vintage_check(blob, self.path.strip(), key)

    @classmethod
    def guess_fields(cls, values: dict[str, Any]) -> dict[str, str]:
        """The columns the file's headers suggest, for the dialog to fill in: series, period, released, value."""
        from pathlib import Path

        from ..vintage_files import _frames, infer_columns

        path = str(values.get("path") or "")
        if not path or not Path(path).is_file():
            return {}
        try:
            frames = _frames(Path(path).read_bytes(), path, str(values.get("sheet") or "").strip() or None)
        except Exception:  # noqa: BLE001 - nothing to suggest
            return {}
        found = infer_columns(frames[0][1].columns) if frames else {}
        if not (found.get("period") and found.get("released") and found.get("value")):
            return {}  # a triangle (a Philadelphia Fed file among them): its columns are not chosen
        return {k: v for k, v in found.items() if v}

    def validate(self, session: Session) -> list[str]:
        errors = [] if self.name.isidentifier() else [f"{self.name!r} is not a valid name"]
        if self.dataset.strip():
            if not self.dataset.strip().isidentifier():
                errors.append(f"{self.dataset.strip()!r} is not a valid name")
            if self.dataset.strip() == self.name:
                errors.append("the vintages and the as-of data need different names")
        errors += _day_errors(self.when, False)
        if errors:
            return errors
        archive, problems, _, _ = self.checked(session)
        if problems:
            return problems
        if self.when.strip() and len({t.periods.freqstr for t in archive.values()}) > 1:
            return ["the series are at different frequencies: the as-of data are made from one frequency; import them apart (a file or "
                    "sheet each), or leave Preview as of empty"]
        return []

    def preview_rows(self, session: Session) -> dict[str, Any] | None:
        """The dialog's preview: the problems found (each with its row), or the data as of the day (or the latest
        release), with the columns used, the counts and the warnings in the summary."""
        if not self.path.strip():
            return None
        archive, problems, warnings, columns = self.checked(session)
        if problems:
            more = f" (and {len(problems) - 50} more)" if len(problems) > 50 else ""
            return {"headings": ["Problem"], "rows": [(p,) for p in problems[:50]], "marks": ["error"] * min(len(problems), 50),
                    "summary": f"{len(problems)} problem{'s' if len(problems) > 1 else ''} in the file{more}: fix them, or choose the "
                               "columns, sheet, layout or frequency", "ok": False}
        mapping = ", ".join(f"{k} ← {v}" for k, v in columns.items() if v)
        counts = archive.provenance.get("counts", {})
        if archive.provenance.get("layout") == "rtdsm":
            mapping = ("Philadelphia Fed real-time triangle (RTDSM), mnemonics "
                       + ", ".join(archive.provenance["rtdsm"]["mnemonics"].values())
                       + f"; quarterly vintages dated day {int(self.vintage_day)} of month {int(self.vintage_month)} of the quarter, "
                       f"monthly ones day {int(self.vintage_day)} of the month")
        parts = [(mapping if mapping.startswith("Philadelphia") else f"Columns: {mapping}") if mapping else "", f"{len(archive)} series ({', '.join(archive.series)}), "
                 f"{counts.get('observations', 0)} values, {len(archive.release_dates)} release dates"]
        if warnings:
            parts.append(f"{len(warnings)} warning{'s' if len(warnings) > 1 else ''}: " + "; ".join(warnings[:3])
                         + ("; …" if len(warnings) > 3 else ""))
        try:
            data = archive.as_of(self.when.strip()) if self.when.strip() else archive.latest()
        except Exception as exc:  # noqa: BLE001 - mixed frequencies: the vintages import, the preview cannot be made
            parts.append(str(exc))
            return {"headings": [], "rows": [], "marks": [], "summary": ". ".join(p for p in parts if p), "ok": not self.when.strip()}
        used = data.meta.vintage.get("vintages", {})
        parts.append(f"As of {data.meta.vintage['date']} (historical vintage): "
                     + ", ".join(f"{n} from the release of {d}" if d else f"{n} not yet released" for n, d in used.items()))
        frame = data.frame
        rows = [(str(p), *[("" if math.isnan(v) else f"{v:g}") for v in row]) for p, row in zip(frame.index, frame.to_numpy(float))]
        return {"headings": ["period", *frame.columns], "rows": rows, "marks": [""] * len(rows),
                "summary": ". ".join(p for p in parts if p), "ok": True}

    def to_call(self) -> Any:
        return _call("pymetrix:read_vintage_file", output=self.name, recorded_by=self.command_id, path=self.path.strip(), **self._kw())

    def _as_of_call(self) -> Any:
        from ..codec import Ref

        return _call("pymetrix:vintage_archive.as_of", Ref(self.name), output=self.dataset.strip(), recorded_by=self.command_id,
                     when=self.when.strip())

    def run(self, session: Session) -> Any:
        from pathlib import Path

        from ..vintage_files import from_bytes

        path = self.path.strip()
        blob = session.opened.get(path)  # a project's copy, when it was opened from one
        if blob is None:
            from ..models.source_files import refuse_outside_read

            refuse_outside_read(Path(path))  # opening a project that is not trusted: the file is not read
            blob = Path(path).read_bytes()
        archive = from_bytes(blob, path, **self._kw())
        session.opened[path] = blob  # projects keep a copy of the file read, as they keep a loaded dataset
        session.objects[self.name] = archive
        if self.dataset.strip():
            session.objects[self.dataset.strip()] = archive.as_of(self.when.strip()) if self.when.strip() else archive.latest()
        return archive

    def to_code(self) -> str:
        code = self.to_call().to_code()
        if self.dataset.strip():
            if self.when.strip():
                code += "\n" + self._as_of_call().to_code()
            else:
                code += f"\n{self.dataset.strip()} = {self.name}.latest()"
        return code


# -- transformation codes (Data → Transform) ------------------------------------------------------------------------


def _codes(text: str) -> dict[str, int]:
    """``"indpro=5, unrate=2"`` -> {"indpro": 5, "unrate": 2}."""
    out = {}
    for part in _names(text):
        series, _, code = part.partition("=")
        out[series.strip()] = int(code.strip())
    return out


@command(menu="Test/Stationarity table...", id="pymetrix:stationarity_table")
@dataclass(frozen=True)
class UnitRootTable(_Runs, Command):
    """ADF and KPSS for each series of a panel, at its level and differences: the order of integration and the transformation code.

    Each series is tested as it is, then differenced once and twice (up to Most differences), until the rule says it
    is stationary: KPSS does not reject (the rule of R's ndiffs, with its Bartlett lags, trunc(3 sqrt(n) / 13)), ADF
    rejects a unit root, or both. Trend sets the
    terms for the levels (ct for trending series); differences are tested with a constant. Series ticked under Log are
    logged first (or every series with positive values). The code is FRED-MD's: 1, 2, 3 for 0, 1, 2 differences, or
    4, 5, 6 when logged; apply them with Data → Transform → Apply transformation codes…, or in code with ``table.apply(data)``.

    Read it as a screen: the tests have low power near a unit root, a break makes ADF fail to reject, and with many
    series some decisions are wrong by chance. Keep the codes, so a later run with more data transforms the same way.
    """

    maturity: ClassVar[str] = "beta"
    topics: ClassVar[tuple[str, ...]] = ("unit-roots", *_REAL_TIME_TOPICS)

    data: Annotated[str, Widget("object", source="Dataset", help="the panel")] = "data"
    series: Annotated[str, Widget("series", depends_on="data", multiple=True, help="the series to test; empty = every numeric series")] = ""
    trend: Annotated[Literal["c", "ct"], Widget("choice", help="the levels' terms: c a constant, ct with a linear trend (trending series)")] = "c"
    rule: Annotated[Literal["kpss", "adf", "both"], Widget("choice", help="stationary when: kpss, KPSS does not reject; adf, ADF rejects a unit root; "
                                                                           "both, ADF rejects and KPSS does not (stricter)")] = "kpss"
    alpha: Annotated[float, Widget("number", min=0.01, max=0.1, step=0.01, help="the tests' level; KPSS's p-value is tabulated from 0.01 to 0.10")] = 0.05
    max_diff: Annotated[int, Widget("number", min=0, max=2, advanced=True, help="the most differences tried")] = 2
    log: Annotated[str, Widget("series", depends_on="data", multiple=True, help="series to log before testing")] = ""
    log_positive: Annotated[bool, Widget("checkbox", help="log every series whose values are all positive (instead of ticking them)")] = False
    name: str = "stationarity"

    def validate(self, session: Session) -> list[str]:
        data = session.objects.get(self.data)
        if data is None or not hasattr(data, "names"):
            return [f"no dataset named {self.data!r}"]
        named = _names(self.series) + _names(self.log)
        errors = [f"no series {s!r} in {self.data}" for s in named if s not in data.names]
        if self.log.strip() and self.log_positive:
            errors.append("tick the series to log, or log every positive series, not both")
        return errors

    def to_call(self) -> Any:
        from ..codec import Ref

        more: dict[str, Any] = {}
        if self.series.strip():
            more["names"] = _names(self.series)
        for key, default in (("trend", "c"), ("alpha", 0.05), ("rule", "kpss"), ("max_diff", 2)):
            if getattr(self, key) != default:
                more[key] = getattr(self, key)
        if self.log_positive:
            more["log"] = True
        elif self.log.strip():
            more["log"] = _names(self.log)
        from ..calls import make_call

        return make_call("pymetrix:stationarity_table", output=self.name, recorded_by=self.command_id, data=Ref(self.data), **more)


@command(menu="Data/Apply transformation codes...")
@dataclass(frozen=True)
class ApplyTransformCodes(_Runs, Command):
    """Transform each series by its FRED-MD transformation code, to make a large monthly panel stationary.

    The codes (McCracken and Ng): 1 the level, 2 the first difference, 3 the second difference, 4 the log, 5 the log
    difference, 6 the second difference of the log, 7 the change in the percent change. Give them series by series
    (indpro=5, unrate=2) or as a FRED-MD CSV file, whose Transform: row holds them; names are matched ignoring case.
    Scale multiplies the results (1200 for annualised monthly log differences). Series without a code are kept as
    they are, or left out (Only the series with a code). Each transformed series records its code.
    """

    maturity: ClassVar[str] = "beta"
    topics: ClassVar[tuple[str, ...]] = _REAL_TIME_TOPICS

    data: Annotated[str, Widget("object", source="Dataset", help="the monthly panel")] = "data"
    codes: Annotated[str, Widget("text", help="series=code, e.g. indpro=5, unrate=2; or give a FRED-MD file")] = ""
    file: Annotated[str, Widget("file", source="FRED-MD files (*.csv);;All files (*)", help="a FRED-MD CSV file whose Transform: row "
                                                                                        "holds the codes; empty = the codes typed")] = ""
    scale: Annotated[float, Widget("number", help="multiply the results by this, e.g. 1200 for annualised monthly log differences")] = 1.0
    drop: Annotated[bool, Widget("checkbox", help="keep only the series with a code")] = False
    name: str = "transformed"

    def validate(self, session: Session) -> list[str]:
        data = session.objects.get(self.data)
        if data is None or not hasattr(data, "names"):
            return [f"no dataset named {self.data!r}"]
        if bool(self.codes.strip()) == bool(self.file.strip()):
            return ["give the codes (series=code) or a FRED-MD file, not both" if self.codes.strip() else "give the codes (series=code) or a FRED-MD file"]
        if self.file.strip():
            return [] if session.source_exists(self.file.strip()) else [f"no file {self.file!r}"]
        errors = []
        for part in _names(self.codes):
            series, eq, code = (x.strip() for x in part.partition("="))
            if not eq or not series or not code.isdigit() or not 1 <= int(code) <= 7:
                errors.append(f"write each code as series=code, a code from 1 to 7 (e.g. indpro=5), not {part!r}")
        lower = {n.lower() for n in data.names}
        return errors or [f"no series {s!r} in {self.data}" for s in _codes(self.codes) if s.lower() not in lower]

    def to_call(self) -> Any:
        from ..codec import Ref

        more: dict[str, Any] = {}
        if self.scale != 1.0:
            more["scale"] = float(self.scale)
        if self.drop:
            more["drop"] = True
        return _call("pymetrix:apply_tcodes", output=self.name, recorded_by=self.command_id, data=Ref(self.data),
                     codes=self.file.strip() or _codes(self.codes), **more)
