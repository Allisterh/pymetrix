"""Forecast-evaluation dialogs beside Compare many forecasts: Hansen's test for superior predictive ability against a
benchmark backtest, the scores of probability forecasts of a 0/1 outcome, the calibration tests and tail-weighted scores
of density forecasts, and the evaluation of early-warning signals of events (crises, recessions)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from .forecasting import _LINEX, _LOSS, _NOWCAST_HORIZON, _TAU, _backtest_ref, _backtests, _names, _outturn_problems
from .registry import Command, Widget, command, renamed_fields
from .._positional import positional

if TYPE_CHECKING:
    from .session import Session

_TOPICS: tuple[str, ...] = ("forecast-workflow",)


@positional()
@command(menu="Forecast/Superior predictive ability...")
@dataclass(frozen=True)
class SuperiorPredictiveAbility(Command):
    """Hansen's test for superior predictive ability: does any of several backtests forecast better than a benchmark?
    Needs the arch package.

    The null is that no model has lower expected loss than the benchmark, at the horizon chosen, on the targets all the
    backtests forecast. The p-value is Hansen's consistent one, from a stationary bootstrap of the loss differentials;
    the lower and upper bounds are in the details (the upper is White's Reality Check, which a poor model in the set
    makes conservative, the problem Hansen's version corrects). A small p-value says at least one model beats the
    benchmark; it does not say which: the details name the one with the lowest average loss, and Compare many forecasts
    (the model confidence set) separates them. Losses are serially correlated at longer horizons, which the block
    bootstrap allows for; the default mean block length is the larger of the horizon and n^(1/3).

    All the backtests must score each target against the same outturn. If one was scored against the first release
    and another against the latest data, the test is refused, naming the first period that differs; choose an Outturn
    dataset to score them all against it (the details record it).
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, Equation, backtest

        data = Dataset.example("sample_macro")
        origins = ("2017Q1", "2022Q4")      # the same origins for every backtest (Forecast > Evaluate > Backtest)
        ar = backtest(Equation("c ~ c[-1]").fit(data), data, origins, horizon=1)                 # the benchmark
        with_y = backtest(Equation("c ~ c[-1] + y[-1]").fit(data), data, origins, horizon=1)
        with_i = backtest(Equation("c ~ c[-1] + i[-1]").fit(data), data, origins, horizon=1)
        result = ar.spa({"with_y": with_y, "with_i": with_i}, "c", horizon=1, draws=500)      # does either beat it?
        result.p_value, result.details["lowest average loss"]
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("statistic, p-value", "the largest studentised loss advantage over the benchmark, and Hansen's consistent p-value"),
        ("p-value, lower and upper", "the bounds of the p-value; the upper is White's Reality Check"),
        ("lowest average loss", "the model with the lowest average loss"),
    )
    topics: ClassVar[tuple[str, ...]] = _TOPICS

    schema_version: ClassVar[int] = 2  # 2: reps became draws

    benchmark: Annotated[str, Widget("object", source="Backtest,NowcastBacktest", help="the backtest to beat, e.g. a random walk or the current model")]
    models: Annotated[str, Widget("object", source="Backtest,NowcastBacktest", multiple=True,
                                  help="the competing backtests, over the same origins (nowcast backtests too)")]
    variable: Annotated[str, Widget("text", help="the variable they all forecast")]
    horizon: Annotated[int, Widget("number", min=1, max=400, help="which horizon to compare; also the shortest default bootstrap block"
                                                                     + _NOWCAST_HORIZON)] = 1
    loss: Annotated[_LOSS, Widget("choice", help="the loss to compare; the CRPS (and its tail-weighted versions) and log score need density forecasts")] = "squared"
    tau: Annotated[float, _TAU] = 0.5
    linex_a: Annotated[float, _LINEX] = 1.0
    name: str = "spa_test"
    draws: Annotated[int, Widget("number", min=100, max=100_000, step=100, advanced=True, help="bootstrap resamples for the p-value")] = 1000
    block: Annotated[int | None, Widget("number", min=1, max=200, advanced=True,
                                        help="the stationary bootstrap's mean block length; empty = automatic")] = None
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, help="random seed for the bootstrap")] = 0
    outturn: Annotated[str, Widget("object", source="Dataset", advanced=True, empty="each backtest's own outturns (they must agree)",
                                   help="a dataset of the outturns to score the benchmark and every model against, when they were scored against different releases")] = ""

    def validate(self, session: Session) -> list[str]:
        problems = _backtests(session, ", ".join([self.benchmark, *_names(self.models)]))
        if self.benchmark in _names(self.models):
            problems.append("the benchmark should not also be among the models")
        return problems + ([] if self.variable else ["name the variable to compare"]) + _outturn_problems(session, self.outturn)

    def to_call(self, session: Session | None = None) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:backtest.spa", _backtest_ref(session, self.benchmark), output=self.name, recorded_by=self.command_id,
                         models={n: _backtest_ref(session, n) for n in _names(self.models)}, variable=self.variable, horizon=self.horizon, loss=self.loss,
                         tau=self.tau, a=self.linex_a, draws=self.draws, block=self.block, seed=self.seed,
                         **({"outturn": Ref(self.outturn)} if self.outturn else {}))

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


renamed_fields("pymetrix:superior_predictive_ability", 1, reps="draws")


@positional()
@command(menu=None)  # Forecast → Binary forecast scores… until 0.1.0a30: Evaluate probability forecasts…, From: series
@dataclass(frozen=True)
class BinaryForecastScores(Command):
    """Scores of probability forecasts of a 0/1 event (a recession, a default): the Brier score and the base rate's,
    the log score, the area under the ROC curve, and the hit rate, false-alarm rate and Kuipers score of forecasting the
    event when the probability reaches a threshold.

    Both series are in one dataset: the forecast probabilities (between 0 and 1) and what happened (0 or 1), over its
    active sample; periods missing either are dropped. The Brier score is lower for better forecasts; compare it with
    the base rate's (always forecasting the share of events), which a useful forecast must beat. The ROC area is the
    chance that an event got a higher probability than a non-event: 0.5 is no skill. The hit and false-alarm rates
    depend on the threshold, and the Kuipers score is their difference.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        import numpy as np
        import pandas as pd
        from pymetrix import Dataset, binary_scores

        rng = np.random.default_rng(0)
        p = rng.uniform(size=80)                                  # forecast probabilities of a recession
        frame = pd.DataFrame({"p_recession": p, "recession": (rng.uniform(size=80) < p).astype(float)},
                             index=pd.period_range("2005Q1", periods=80, freq="Q"))
        data = Dataset.from_frame(frame)
        binary_scores("p_recession", "recession", threshold=0.5, data=data)   # two series of one dataset
        binary_scores(frame["p_recession"], frame["recession"])               # or two pandas series (or arrays)
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Brier score", "lower is better; compare it with the base rate's"),
        ("log score, ROC area", "higher is better; a ROC area of 0.5 is no skill"),
        ("hit rate, false-alarm rate, Kuipers score", "of forecasting the event when the probability reaches the threshold"),
    )
    topics: ClassVar[tuple[str, ...]] = _TOPICS

    probabilities: Annotated[str, Widget("series", depends_on="data", help="the forecast probabilities of the event, between 0 and 1")]
    outcomes: Annotated[str, Widget("series", depends_on="data", help="what happened: 1 for the event, 0 otherwise")]
    data: Annotated[str, Widget("object", source="Dataset", help="the dataset holding both series; its active sample applies")] = "data"
    threshold: Annotated[float, Widget("number", min=0.01, max=0.99, step=0.05,
                                       help="forecast the event when the probability is at least this (hit and false-alarm rates)")] = 0.5
    name: str = "binary_scores_result"

    def validate(self, session: Session) -> list[str]:
        data = session.objects.get(self.data)
        if data is None:
            return [f"no object named {self.data!r}"]
        names = set(getattr(data, "names", ()))
        return [f"{self.data} has no series {n!r}" for n in (self.probabilities, self.outcomes) if n not in names]

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:binary_scores", output=self.name, recorded_by=self.command_id, probabilities=self.probabilities,
                         outcomes=self.outcomes, threshold=self.threshold, data=Ref(self.data))

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Forecast/Evaluate probability forecasts...")
@dataclass(frozen=True)
class EvaluateProbabilityForecasts(Command):
    """Score probability forecasts of a 0/1 event (a recession within a year, a default): a logit or probit backtest's
    at one horizon, as they would have been made at each origin, or two series of a dataset (From: series).

    From series takes the forecast probabilities (between 0 and 1) and what happened (0 or 1), both in one dataset,
    over its active sample (periods missing either are dropped), and gives the Brier score and the base rate's, the log
    score, the ROC area, and the hit rate, false-alarm rate and Kuipers score at the Threshold, as Binary forecast
    scores… did until 0.1.0a30.

    Run Forecast > Evaluate > Backtest on a logit or probit equation first: it is re-estimated at each origin and forecasts the
    probability of the event in each period ahead, from its regressors (lag them by at least the horizon, so that
    they are known at the origin). This scores those forecasts against what happened. The Brier score is the mean
    squared gap between probability and outcome; a useful forecast beats the base rate's (always forecasting the share
    of events, known only afterwards). Murphy's decomposition splits it into reliability (do events happen as often as
    forecast? lower is better), resolution (do the forecasts tell periods of events from others? higher is better) and
    the uncertainty of the outcomes, which no forecast changes. The log score punishes confident misses hardest; the ROC
    area (0.5 no skill, 1 perfect) measures how well the probabilities rank periods, whatever the threshold.

    Forecasting the event when its probability reaches the Threshold gives the hit rate, the false-alarm rate and the
    Kuipers score (their difference), and Pesaran and Timmermann's test that such forecasts are no better than chance.
    Events are rare and come in runs, and forecasts more than one period ahead overlap, so the test overstates the
    evidence: a handful of recessions is a small sample whatever the number of months. The backtest's window adds the
    probabilities against the events (Forecasts and outturns), the ROC curve and the reliability diagram.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        import numpy as np
        import pandas as pd
        from pymetrix import ML, Dataset, Equation, Probit, backtest

        rng = np.random.default_rng(2)
        x = rng.normal(size=200)                                    # a leading indicator
        p = 1 / (1 + np.exp(-(-0.5 + 1.5 * np.r_[0, x[:-1]])))     # the event's chance rises with last quarter's x
        data = Dataset.from_frame(pd.DataFrame({"event": (rng.uniform(size=200) < p).astype(float), "x": x},
                                               index=pd.period_range("1970Q1", periods=200, freq="Q")))
        fit = Equation("event ~ x[-1]", family=Probit()).fit(data, span=("1970Q2", "2005Q4"), method=ML())
        bt = backtest(fit, data, ("2006Q1", "2019Q3"), horizon=1)  # re-estimated at each origin (Forecast > Evaluate > Backtest)
        bt.probability_evaluation("event", horizon=1, threshold=0.5)  # Brier and its decomposition, ROC area, Kuipers, PT
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Brier score, its base rate's and skill score", "lower is better; a skill score above 0 beats the base rate"),
        ("reliability, resolution, uncertainty", "Murphy's decomposition of the Brier score"),
        ("log score, ROC area", "higher is better; a ROC area of 0.5 is no skill"),
        ("hit rate, false-alarm rate, Kuipers score, Pesaran-Timmermann", "of forecasting the event at the threshold"),
    )
    topics: ClassVar[tuple[str, ...]] = _TOPICS

    form_order: ClassVar[tuple[str, ...]] = ("source", "backtest", "data", "probabilities", "outcomes")

    backtest: Annotated[str, Widget("object", source="Backtest", show_if=("source", ("a backtest",)), required=True,
                                    help="a backtest of a logit or probit equation (Forecast > Evaluate > Backtest)")] = ""
    variable: Annotated[str, Widget("text", show_if=("source", ("a backtest",)), help="the 0/1 variable forecast; empty = the backtest's own")] = ""
    horizon: Annotated[int, Widget("number", min=1, max=40, show_if=("source", ("a backtest",)),
                                   help="how far ahead: the forecasts made this many periods before the period they forecast")] = 1
    threshold: Annotated[float, Widget("number", min=0.01, max=0.99, step=0.05,
                                       help="forecast the event when its probability is at least this (hit and false-alarm rates, Kuipers, Pesaran-Timmermann)")] = 0.5
    bins: Annotated[int, Widget("number", min=2, max=50, advanced=True, show_if=("source", ("a backtest",)),
                                help="equal-width bins of probability for Murphy's decomposition")] = 10
    name: str = "probability_scores"
    # 0.1.0a30: two series of a dataset, as Binary forecast scores… had them (steps saved before score a backtest)
    source: Annotated[Literal["a backtest", "series"], Widget("choice", label="From",
                                                              help="a logit or probit backtest's forecasts, or two series of a "
                                                                   "dataset: the probabilities and what happened")] = "a backtest"
    probabilities: Annotated[str, Widget("series", depends_on="data", show_if=("source", ("series",)), required=True,
                                         help="the forecast probabilities of the event, between 0 and 1")] = ""
    outcomes: Annotated[str, Widget("series", depends_on="data", show_if=("source", ("series",)), required=True,
                                    help="what happened: 1 for the event, 0 otherwise")] = ""
    data: Annotated[str, Widget("object", source="Dataset", show_if=("source", ("series",)),
                                help="the dataset holding both series; its active sample applies")] = "data"

    def _series(self) -> BinaryForecastScores:
        return BinaryForecastScores(self.probabilities, self.outcomes, data=self.data, threshold=self.threshold, name=self.name)

    def validate(self, session: Session) -> list[str]:
        if self.source == "series":
            return self._series().validate(session)
        problems = _backtests(session, self.backtest, least=1)
        if problems:
            return problems
        try:
            session[self.backtest].probability_evaluation(self.variable or None, horizon=self.horizon, threshold=self.threshold, bins=self.bins)
        except Exception as exc:  # noqa: BLE001 - said in the dialog: not a probability backtest, no such horizon
            return [str(exc)]
        return []

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        if self.source == "series":
            from dataclasses import replace

            return replace(self._series().to_call(), source=self.command_id)  # recorded by this dialog
        return make_call("pymetrix:backtest.probability_evaluation", Ref(self.backtest), output=self.name, recorded_by=self.command_id,
                         variable=self.variable or None, horizon=self.horizon, threshold=self.threshold, bins=self.bins)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


_INTERVALS = {"the whole unit interval": (0.0, 1.0), "the lower tail (0 to 0.25)": (0.0, 0.25),
              "the centre (0.25 to 0.75)": (0.25, 0.75), "the upper tail (0.75 to 1)": (0.75, 1.0)}


@positional()
@command(menu="Forecast/Density calibration tests...")
@dataclass(frozen=True)
class DensityCalibration(Command):
    """Are a backtest's density forecasts calibrated, and how good are they in the tails? Tests of the probability
    integral transforms (PITs) and tail-weighted scores, by variable and horizon.

    A density forecast is calibrated when outcomes fall where it says they will: below its 10% quantile one time in
    ten, and so on, so that the PITs (the forecast probability of a value at or below what happened) are uniform. The
    Calibration tests table gives p-values of five tests of that: a chi-squared test on the PIT histogram's bins; Rossi
    and Sekhposyan's (2019) Kolmogorov-Smirnov and Cramér-von Mises tests, over the whole unit interval or a part of it
    (the lower tail, to ask whether bad outcomes are as frequent as forecast); Knüppel's (2015) test of the first four
    raw moments of the standardised PITs; and Berkowitz's test. Forecasts more than one step ahead have correlated
    PITs even when the model is right: Rossi and Sekhposyan's critical values then come from a block bootstrap and
    Knüppel's covariance allows for the correlation, while the chi-squared and Berkowitz tests do not and overstate
    the evidence. With a few dozen forecasts every test has little power, and the bootstrapped tests reject somewhat
    too often beyond one step (the help gives the Monte Carlo figures).

    The Weighted CRPS table scores the densities with Gneiting and Ranjan's (2011) quantile-weighted CRPS, which
    weights the quantile scores towards the lower tail, the upper tail, the centre or both tails; with a threshold, it
    adds the threshold-weighted CRPS of outcomes below (or above) it, for normal and skewed-t densities. Compare
    backtests then tests the difference between two models on one of the weighted scores (loss: crps left, ...).

    Nowcast backtests of a quantile bridge are taken through their skewed-t densities, with the horizon the days from
    the quarter's end; their tests allow for the quarters ahead. The backtest window's PIT histogram shades the band a
    calibrated forecast's bars fall in.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, Equation, backtest

        data = Dataset.example("sample_macro")
        bt = backtest(Equation("c ~ c[-1] + y[-1]").fit(data), data, ("2010Q1", "2022Q4"), horizon=4)
        bt.density_calibration(interval=(0, 0.25))      # p-values of the calibration tests, Rossi-Sekhposyan in the lower tail
        bt.weighted_accuracy(threshold=0.0)             # CRPS weighted towards each tail, and below a threshold
        bt.knuppel("c", horizon=4), bt.rossi_sekhposyan("c", horizon=4, statistic="cvm")
        bt.plot_pit(["c"], horizon=1)                   # the PIT histogram with its 90% bands
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("calibration tests", "p-values: chi-squared on the bins, Rossi-Sekhposyan KS and CvM, Knüppel, Berkowitz"),
        ("weighted CRPS", "the CRPS and its left-tail, right-tail, centre and two-tail weighted versions; lower is better"),
    )
    topics: ClassVar[tuple[str, ...]] = ("density-evaluation", "forecast-workflow")

    form_order: ClassVar[tuple[str, ...]] = ("backtest", "table", "variables")

    backtest: Annotated[str, Widget("object", source="Backtest,NowcastBacktest", required=True,
                                    help="a backtest with density forecasts (standard errors, draws, a pool or a quantile bridge's skewed t)")] = ""
    table: Annotated[Literal["calibration tests", "weighted CRPS"], Widget("choice", help="the tests of the PITs, or the tail-weighted scores")] = "calibration tests"
    variables: Annotated[str, Widget("text", help="the variables, separated by commas; empty = all")] = ""
    interval: Annotated[Literal["the whole unit interval", "the lower tail (0 to 0.25)", "the centre (0.25 to 0.75)", "the upper tail (0.75 to 1)"],
                        Widget("choice", show_if=("table", ("calibration tests",)),
                               help="where Rossi and Sekhposyan's tests compare the PITs' distribution with the uniform")] = "the whole unit interval"
    threshold: Annotated[float | None, Widget("number", show_if=("table", ("weighted CRPS",)),
                                              help="also score outcomes beyond this value alone (threshold-weighted CRPS); empty = none")] = None
    tail: Annotated[Literal["lower", "upper"], Widget("choice", show_if=("table", ("weighted CRPS",)),
                                                      help="the threshold-weighted CRPS of outcomes below the threshold, or above it")] = "lower"
    bins: Annotated[int, Widget("number", min=2, max=50, advanced=True, show_if=("table", ("calibration tests",)),
                                help="equal bins of the PITs for the chi-squared test")] = 10
    draws: Annotated[int, Widget("number", min=99, max=100_000, step=100, advanced=True, show_if=("table", ("calibration tests",)),
                                 help="bootstrap draws for Rossi and Sekhposyan's critical values beyond one step or in a part of the interval")] = 999
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, show_if=("table", ("calibration tests",)),
                                help="random seed for the bootstrap")] = 0
    name: str = "density_calibration"

    def _variables(self) -> list[str] | None:
        return _names(self.variables) or None

    def validate(self, session: Session) -> list[str]:
        problems = _backtests(session, self.backtest, least=1)
        if problems:
            return problems
        from .forecasting import _backtest_of

        bt = _backtest_of(session, self.backtest)
        if not bt._has_density():
            return [f"{self.backtest} has no density forecasts: backtest a fit with standard errors or draws, or a quantile bridge"]
        missing = [v for v in self._variables() or [] if v not in set(bt.errors["variable"])]
        return [f"{self.backtest} has no forecasts of {', '.join(missing)}"] if missing else []

    def to_call(self, session: Session | None = None) -> Any:
        from ..calls import make_call

        if self.table == "weighted CRPS":
            return make_call("pymetrix:backtest.weighted_accuracy", _backtest_ref(session, self.backtest), output=self.name,
                             recorded_by=self.command_id, variables=self._variables(), threshold=self.threshold, tail=self.tail)
        return make_call("pymetrix:backtest.density_calibration", _backtest_ref(session, self.backtest), output=self.name,
                         recorded_by=self.command_id, variables=self._variables(), bins=self.bins,
                         interval=list(_INTERVALS[self.interval]), draws=self.draws, seed=self.seed)

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Forecast/Quantile hit tests...")
@dataclass(frozen=True)
class QuantileHitTests(Command):
    """Are an at-risk backtest's quantile forecasts right? The hits of each quantile, by variable and horizon, with
    Kupiec's and Engle and Manganelli's tests.

    A quantile forecast is right when the outturn falls below it as often as its level says: below the 5% quantile
    (growth at risk) one time in twenty. A hit is an outturn below a quantile at or below the median, or above one
    above the median (its tail has probability 1 - q). Kupiec's (1995) proportion-of-failures test asks whether the
    share of hits is the expected one; Engle and Manganelli's (2004) dynamic quantile (DQ) test whether the hits can
    be predicted from their own past (Lags) and the quantile, as they cannot when the quantile is right. Small p-values
    reject the quantile. With a few dozen forecasts and a 5% quantile only a handful of hits are expected, so both
    tests have little power; beyond one step ahead the hits overlap and the DQ test rejects too often.

    The backtest is an at-risk model's (Estimate → VARs and local projections → At-risk backtest…), whose forecasts keep their quantiles; its window
    shows these tests under Hit tests, with every quantile and 4 lags.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, at_risk

        data = Dataset.example("sample_macro")
        gar = at_risk(data, "dlog(y)*400", ["dlog(c)*400"], horizons=[1, 4])
        bt = gar.backtest(data, ("2010Q1", "2022Q4"))
        bt.quantile_hits()                              # hits, Kupiec and DQ tests of every quantile, by horizon
        bt.quantile_hits(quantiles=[0.05], lags=1)      # the 5% quantile (growth at risk) only, one lag of the hits
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("hit tests", "each variable, horizon and quantile: forecasts, hits, hit rate and its expected value, Kupiec's LR and "
                      "the dynamic quantile statistic with their p-values"),
    )
    topics: ClassVar[tuple[str, ...]] = ("at-risk", "forecast-workflow")

    backtest: Annotated[str, Widget("object", source="Backtest", required=True,
                                    help="a backtest whose forecasts keep their quantiles (Estimate → VARs and local projections → At-risk backtest…)")] = ""
    quantiles: Annotated[str, Widget("text", help="the quantiles to test, e.g. 0.05, 0.95; empty = every one the backtest keeps")] = ""
    variables: Annotated[str, Widget("text", advanced=True, help="the variables, separated by commas; empty = all")] = ""
    lags: Annotated[int, Widget("number", min=0, max=12, help="lagged hits in the dynamic quantile test")] = 4
    name: str = "hit_tests"

    def _quantiles(self) -> list[float] | None:
        return [float(q) for q in _names(self.quantiles.replace(";", ","))] or None

    def validate(self, session: Session) -> list[str]:
        problems = _backtests(session, self.backtest, least=1)
        if problems:
            return problems
        bt = session.objects[self.backtest]
        kept = bt._quantile_columns()
        if not kept:
            return [f"{self.backtest} keeps no quantiles: backtest an at-risk model (Estimate → VARs and local projections → At-risk backtest…)"]
        try:
            asked = self._quantiles() or []
        except ValueError:
            return ["the quantiles are numbers between 0 and 1, separated by commas"]
        missing = [q for q in asked if not any(abs(q - k) < 1e-9 for k in kept)]
        problems = [f"{self.backtest} keeps no {', '.join(f'{q:g}' for q in missing)} quantile; it keeps "
                    f"{', '.join(f'{k:g}' for k in kept)}"] if missing else []
        unknown = [v for v in _names(self.variables) if v not in set(bt.errors["variable"])]
        return problems + ([f"{self.backtest} has no forecasts of {', '.join(unknown)}"] if unknown else [])

    def to_call(self, session: Session | None = None) -> Any:
        from ..calls import make_call

        return make_call("pymetrix:backtest.quantile_hits", _backtest_ref(session, self.backtest), output=self.name,
                         recorded_by=self.command_id, variables=_names(self.variables) or None, quantiles=self._quantiles(),
                         lags=int(self.lags))

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


_EW_TOPICS: tuple[str, ...] = ("early-warning-signals", "forecast-workflow")


@positional()
@command(menu="Forecast/Evaluate early-warning signals...")
@dataclass(frozen=True)
class EvaluateEarlyWarning(Command):
    """How well do indicators (or a model's probability) signal coming events, such as banking crises, recessions or
    debt distress? Each candidate is judged by its power to signal the events against its false alarms, and ranked.

    Events is a 0/1 series, 1 in every period of an event. The target is an event starting within the Horizon (8: in
    the next 8 periods); the events' own periods are left out, and the Post-event periods after each one, when
    indicators behave as neither calm nor pre-crisis (Bussiere and Fratzscher's post-crisis bias). In a panel the
    windows are per country. For each indicator: the direction it signals in (high values, low values, or whichever
    discriminates), the area under its ROC curve (AUROC: 0.5 is no skill, 1 perfect) with a DeLong or bootstrap
    interval and DeLong's test against the best, the threshold that maximises the policymaker's usefulness (Sarlin
    2013; Weight on missed events, mu, against false alarms), the Youden index or minimises the noise-to-signal ratio
    (Kaminsky, Lizondo and Reinhart), its hit and false-alarm rates there, the share of events it called, and how many
    periods ahead its first signal came. The window shows the ranking, the ROC curves of the two best with their
    thresholds, the best indicator over time with its threshold and the events, and its trade-off by threshold.

    Under Advanced settings: Thresholds by country (each country's own percentile, KLR); an Early-warning model (a
    logit or probit of the pre-event target, its probability ranked as one more indicator); and Out of sample, where
    each period is scored with the threshold and model chosen from the data before it, an outcome used only once its
    window has passed, recursively (all the data so far) or in a rolling window, and compared with the in-sample
    figures (Alessi and Detken 2011; Holopainen and Sarlin 2017).
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, early_warning

        panel = Dataset.example("crisis_panel")      # 12 countries, 1990Q1-2019Q4, with banking crises
        ew = early_warning(panel, ["credit_gap", "dsr", "house_gap", "reserves", "spread"], "crisis",
                           horizon=8, post=4, mu=0.9)  # an event within 2 years; 4 quarters after each left out
        ew.ranking                                     # AUROC with intervals, thresholds, hit rates, lead times
        ew.classification("credit_gap").rates()        # the 2 x 2 table's rates with Wilson intervals
        ew.signal_plot("credit_gap", entity="C05")     # the indicator, its threshold, the crises and their windows
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Ranking", "each indicator: AUROC with its interval and p-value against the best, threshold, hit and false-alarm rates, "
                    "noise-to-signal ratio, usefulness, share of events called and average lead time"),
        ("ROC curves", "the two best indicators' ROC curves, each threshold marked"),
        ("Signals", "the best indicator over time, its threshold, the events and the pre-event windows"),
        ("Thresholds", "hit rate, specificity and relative usefulness against the threshold"),
        ("Out of sample, Thresholds over time", "with Out of sample set: in-sample against out-of-sample AUROC, hit and false-alarm "
                                                "rates, usefulness and events called; the threshold in force each period"),
        ("Model, Levels", "the early-warning model's coefficients; with thresholds by country, each country's threshold"),
        ("Classification, Counts, Events", "the best indicator's 2 x 2 table and rates, and each event: called or not, lead time"),
    )
    topics: ClassVar[tuple[str, ...]] = _EW_TOPICS

    indicators: Annotated[str, Widget("series", depends_on="data", multiple=True,
                                      help="the candidate indicators, or a model's fitted probability")]
    events: Annotated[str, Widget("series", depends_on="data", help="the events: 1 in every period of a crisis, 0 otherwise")]
    data: Annotated[str, Widget("object", source="Dataset", help="the dataset holding them (a panel: windows per entity)")] = "data"
    horizon: Annotated[int, Widget("number", min=0, max=120, label="Horizon (periods)",
                                   help="an event starting within this many periods is the target (8 quarters, 24 months); "
                                        "0 = the events themselves")] = 8
    post: Annotated[int, Widget("number", min=0, max=120, label="Post-event periods left out",
                                help="periods after each event left out of the evaluation (the post-crisis bias)")] = 0
    direction: Annotated[Literal["auto", "above", "below"], Widget("choice", help="whether high or low values signal; automatic: "
                                                                                  "whichever gives an AUROC above 0.5")] = "auto"
    below: Annotated[str, Widget("series", depends_on="data", multiple=True, label="Low values signal for",
                                 help="indicators that signal when low (reserves, the current account), whatever Direction says")] = ""
    criterion: Annotated[Literal["usefulness", "youden", "noise_to_signal"],
                         Widget("choice", label="Threshold by", help="the policymaker's loss, the Youden index (hit rate less "
                                                                     "false-alarm rate) or KLR's noise-to-signal ratio")] = "usefulness"
    mu: Annotated[float, Widget("number", min=0.0, max=1.0, step=0.05, label="Weight on missed events (mu)",
                                help="the policymaker's weight on missing an event against a false alarm; with rare events "
                                     "signals are useful only when it is high")] = 0.5
    alpha: Annotated[float, Widget("number", min=0.001, max=0.5, step=0.01, help="AUROC intervals at 1 - alpha")] = 0.05
    method: Annotated[Literal["delong", "bootstrap"], Widget("choice", label="AUROC interval", help="DeLong's variance, or the "
                                                                                                  "bootstrap's percentiles")] = "delong"
    name: str = "early_warning_result"
    min_signals: Annotated[float, Widget("number", min=0.0, max=100_000, step=0.05, advanced=True, label="Fewest signals",
                                         help="thresholds must give at least this many signals (a share of the observations if "
                                              "below 1); 0 = automatic: a tenth for the noise-to-signal ratio, none otherwise")] = 0.0
    loss: Annotated[Literal["sarlin", "alessi_detken"], Widget("choice", advanced=True, label="Usefulness",
                                                               help="Sarlin's weighting by the shares of events and calm periods, or "
                                                                    "Alessi and Detken's unweighted loss")] = "sarlin"
    resample: Annotated[Literal["stratified", "cluster", "block"],
                        Widget("choice", advanced=True, show_if=("method", ("bootstrap",)),
                               help="what the bootstrap resamples: events and non-events separately, whole entities, or blocks of "
                                    "consecutive periods")] = "stratified"
    draws: Annotated[int, Widget("number", min=100, max=100_000, step=100, advanced=True, show_if=("method", ("bootstrap",)),
                                 help="bootstrap resamples")] = 2000
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, show_if=("method", ("bootstrap",)),
                                help="random seed for the bootstrap")] = 0
    threshold_by: Annotated[Literal["pooled", "entity"],
                            Widget("choice", advanced=True, label="Thresholds",
                                   help="one threshold for all, or (a panel) each country's own: the same percentile of its own "
                                        "distribution of the indicator (Kaminsky, Lizondo and Reinhart)")] = "pooled"
    model: Annotated[Literal["none", "logit", "probit"],
                     Widget("choice", advanced=True, group="Model", label="Early-warning model",
                            help="also fit a logit or probit of the pre-event target on indicators and rank its probability as one "
                                 "more indicator")] = "none"
    model_indicators: Annotated[str, Widget("series", depends_on="data", multiple=True, advanced=True, group="Model",
                                            show_if=("model", ("logit", "probit")), label="Model's indicators",
                                            help="the model's regressors (empty = all the indicators)")] = ""
    scheme: Annotated[Literal["none", "recursive", "rolling"],
                      Widget("choice", advanced=True, group="Out of sample", label="Out of sample",
                             help="also judge each indicator out of sample: each period scored with the threshold (and model) "
                                  "chosen from the data before it, outcomes used only once their window has passed; recursive: all "
                                  "the data so far, rolling: the last Window periods")] = "none"
    start: Annotated[str, Widget("period", advanced=True, group="Out of sample", show_if=("scheme", ("recursive", "rolling")),
                                 help="the first period scored out of sample (empty = the first with enough events known)")] = ""
    end: Annotated[str, Widget("period", advanced=True, group="Out of sample", show_if=("scheme", ("recursive", "rolling")),
                               help="the last period scored (empty = the last)")] = ""
    window: Annotated[int, Widget("number", min=1, max=10_000, advanced=True, group="Out of sample", show_if=("scheme", ("rolling",)),
                                  label="Window (periods)", help="periods of resolved outcomes each rolling estimate uses")] = 40
    min_events: Annotated[int, Widget("number", min=0, max=1000, advanced=True, group="Out of sample",
                                      show_if=("scheme", ("recursive", "rolling")), label="Fewest events known",
                                      help="a period is scored only once this many events' pre-event windows are known")] = 1

    def validate(self, session: Session) -> list[str]:
        data = session.objects.get(self.data)
        if data is None:
            return [f"no object named {self.data!r}"]
        names = set(getattr(data, "names", ()))
        chosen = _names(self.indicators)
        problems = [] if chosen else ["choose the indicators"]
        problems += [f"{self.data} has no series {n!r}" for n in [*chosen, *_names(self.model_indicators), self.events] if n and n not in names]
        problems += [f"{n!r} (low values signal) is not among the indicators" for n in _names(self.below) if n not in chosen]
        if not self.events:
            problems.append("choose the events series")
        elif self.events in chosen:
            problems.append("the events series is not an indicator of itself")
        return problems

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        chosen = _names(self.indicators)
        low = _names(self.below)
        direction: Any = {n: ("below" if n in low else self.direction) for n in chosen} if low else self.direction
        extra: dict[str, Any] = {}
        if self.min_signals:
            extra["min_signals"] = int(self.min_signals) if self.min_signals >= 1 else self.min_signals
        if self.loss != "sarlin":
            extra["loss"] = self.loss
        if self.method == "bootstrap":
            extra.update(method="bootstrap", resample=self.resample, draws=self.draws, seed=self.seed)
        # the options below are written only when set, so steps saved before they existed replay as they were
        if self.threshold_by != "pooled":
            extra["threshold_by"] = self.threshold_by
        if self.model != "none":
            extra["model"] = self.model
            if _names(self.model_indicators):
                extra["model_indicators"] = _names(self.model_indicators)
        if self.scheme != "none":
            extra["origins"] = (self.start or None, self.end or None)
            if self.scheme == "rolling":
                extra["window"] = self.window
            if self.min_events != 1:
                extra["min_events"] = self.min_events
        return make_call("pymetrix:early_warning", output=self.name, recorded_by=self.command_id, data=Ref(self.data), indicators=chosen,
                         events=self.events, horizon=self.horizon, post=self.post, direction=direction, criterion=self.criterion, mu=self.mu, alpha=self.alpha,
                         **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()
