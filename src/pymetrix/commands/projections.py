"""The local projections dialog."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from .._api import complement
from .registry import Command, Widget, command, renamed_fields
from .._positional import positional

if TYPE_CHECKING:
    from .session import Session


def _names(text: str) -> list[str]:
    return [s.strip() for s in text.split(",") if s.strip()]


@positional()
@command(menu="Estimate/Local projections...")
@dataclass(frozen=True)
class FitLocalProjection(Command):
    """Impulse responses by local projection: one regression of the response at each horizon on the shock.

    The response and shock can be series or expressions (`100*log(gdp)`). Lags of the response, the shock and
    the controls are included; controls dated at the time of the shock put them before it in a recursive
    ordering. Tick Long difference for variables in log levels. Standard errors allow for the overlap between
    horizons (Newey-West with h+1 lags), or use the lag-augmented robust form. A state indicator (0 to 1)
    gives separate responses in each state, with a test of their difference. External instruments for the shock make each
    horizon's regression two-stage least squares (LP-IV), with each horizon's first-stage F.

    The responses are causal only if the shock is: an identified shock series, or a variable made exogenous by the
    controls and the recursive ordering. Local projections are robust to misspecified dynamics, as each horizon has
    its own regression, but they are less efficient than a VAR, so the responses are noisier and become erratic at
    long horizons where the sample per regression also shrinks. Smoothing trades a little bias for much less noise.
    Read the bands (68% and the wider level) horizon by horizon; they are not joint bands for the whole path. With
    LP-IV, a first-stage F well above 10 at each horizon guards against weak instruments.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, LocalProjection

        data = Dataset.example("sample_macro")
        lp = LocalProjection("100*log(y)", "100*dlog(g)", horizons=8, lags=4).fit(data)
        lp.irf          # by horizon: observations, the response, its se, 68% bands and 90% bands (lower, upper)
        LocalProjection("100*log(y)", "100*dlog(g)", horizons=8, lags=4, long_difference=True, cov="white").fit(data)
        # the response as y[t+h] - y[t-1], with lag-augmented robust standard errors
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Responses", ("by horizon: the response, se, 68% bands (lower68, upper68), the wider bands (lower, upper) and "
                       "nobs, which falls as h grows")),
        ("Graph", "the response with its 68% and wider bands; they are pointwise, not joint bands for the whole path"),
        ("Regressions, Statistics", ("each horizon's regression (h=0, h=1, ...): coefficients with standard errors in "
                                     "brackets; nobs, R-squared and criteria")),
        ("first-stage F", ("with instruments (LP-IV): their strength at each horizon; well above 10 guards against weak "
                           "instruments")),
        ("state response, other response, difference p-value", ("with a state: the response in each state, and a test "
                                                                "that the two are equal")),
    )

    topics: ClassVar[tuple[str, ...]] = ("local-projections", "var", "bootstrap-bands")

    response: Annotated[str, Widget("text", help="the response, e.g. 100*log(gdp) or infl")]
    shock: Annotated[str, Widget("text", help="the shock, e.g. an identified monetary surprise or the policy rate")]
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    horizons: Annotated[int, Widget("number", min=0, max=60, help="longest horizon traced; a few years of the data's frequency, as long horizons lose observations and precision")] = 12
    lags: Annotated[int, Widget("number", min=0, max=24, help="lags of the response, the shock and the controls")] = 4
    controls: Annotated[str, Widget("series", depends_on="data", multiple=True, help="variables whose lags are controlled for, to absorb predictable movements in the shock and response")] = ""
    contemporaneous: Annotated[str, Widget("series", depends_on="data", multiple=True,
                                           help="controls dated at the time of the shock (ordered before it)")] = ""
    long_difference: Annotated[bool, Widget("checkbox", help="response y[t+h] - y[t-1], for variables in log levels")] = False
    cov: Annotated[Literal["hac", "white"], Widget("choice", show_if=("smooth", (False,)),
                                                   help="hac: Newey-West with h+1 lags; white: lag-augmented robust")] = "hac"
    start: Annotated[str, Widget("period", group="Sample")] = ""
    end: Annotated[str, Widget("period", group="Sample")] = ""
    name: str = "lp"
    state: Annotated[str, Widget("text", advanced=True, help="state indicator series (0 to 1), dated t-1; empty = none")] = ""
    scale: Annotated[float, Widget("number", min=1e-6, max=1e6, advanced=True, help="size of the shock the responses are scaled to")] = 1.0
    instruments: Annotated[str, Widget("series", depends_on="data", multiple=True, advanced=True,
                                       help="external instruments for the shock (LP-IV); empty = none")] = ""
    smooth: Annotated[bool, Widget("checkbox", advanced=True,
                                   help="a smooth response: a penalised spline in the horizon, the penalty by cross-validation")] = False
    schema_version: ClassVar[int] = 2  # 2: alpha became coverage (1 - alpha)

    coverage: Annotated[float, Widget("number", min=0.5, max=0.99, step=0.01, advanced=True,
                                      help="the wide bands' coverage, e.g. 0.9 for 90% (68% bands are drawn too)")] = 0.9
    penalty: Annotated[float | None, Widget("number", min=0.0, max=1e8, step=1, advanced=True, show_if=("smooth", (True,)),
                                            help="the smoothing penalty; empty = by cross-validation")] = None
    order: Annotated[int, Widget("number", min=1, max=4, advanced=True, show_if=("smooth", (True,)),
                                 help="the penalty's order: 2 shrinks towards a straight line, 1 towards a constant")] = 2
    folds: Annotated[int, Widget("number", min=2, max=20, advanced=True, show_if=("smooth", (True,)), help="blocks of consecutive periods for the cross-validation that sets the smoothing penalty")] = 5
    bootstrap_kind: Annotated[Literal["analytic", "wild", "block", "pairs", "residual"],
                              Widget("choice", advanced=True, group="Bootstrap",
                                     help="how the bands are made: analytic (from the standard errors, as before), or a bootstrap of "
                                          "all horizons together: wild (heteroskedastic errors; with the lag-augmented robust form), "
                                          "block (the overlapping errors), pairs (blocks of periods of the data) or residual (iid)")] = "analytic"
    draws: Annotated[int, Widget("number", min=1, max=100_000, step=100, advanced=True, group="Bootstrap",
                                 show_if=("bootstrap_kind", ("wild", "block", "pairs", "residual")),
                                 help="bootstrap draws for the bands")] = 999
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, group="Bootstrap",
                                show_if=("bootstrap_kind", ("wild", "block", "pairs", "residual")),
                                help="random seed for the bootstrap")] = 0
    block_length: Annotated[int, Widget("number", min=0, max=400, advanced=True, group="Bootstrap",
                                        show_if=("bootstrap_kind", ("block", "pairs")),
                                        help="block and pairs bootstraps: periods in a block; 0 = automatic (5.03 T^(1/4))")] = 0
    block_type: Annotated[Literal["moving", "stationary"], Widget("choice", advanced=True, group="Bootstrap",
                                                                  show_if=("bootstrap_kind", ("block", "pairs")),
                                                                  help="moving blocks of a fixed length, or stationary blocks of random length")] = "moving"
    wild_dist: Annotated[Literal["rademacher", "mammen", "normal"], Widget("choice", advanced=True, group="Bootstrap",
                                                                           show_if=("bootstrap_kind", ("wild",)),
                                                                           help="wild bootstrap: the multipliers, Rademacher (plus or minus one), Mammen's or normal")] = "rademacher"
    band_type: Annotated[Literal["percentile", "hall", "studentized"], Widget("choice", advanced=True, group="Bootstrap",
                                                                              show_if=("bootstrap_kind", ("wild", "block", "pairs", "residual")),
                                                                              help="percentile bands, Hall's (reflected about the estimate) or studentized (from each draw's t statistic)")] = "percentile"

    def _spec(self) -> Any:
        from ..projections import LocalProjection

        return LocalProjection(self.response, self.shock, horizons=self.horizons, lags=self.lags, controls=_names(self.controls), contemporaneous=_names(self.contemporaneous),
                               long_difference=self.long_difference, cov=self.cov, state=self.state or None, scale=self.scale, instruments=_names(self.instruments))

    def _bootstrap(self) -> Any:
        """The Bootstrap group as a ``Bootstrap(...)``; None for the analytic bands (as before)."""
        if self.bootstrap_kind == "analytic":
            return None
        from ..bootstrap import Bootstrap

        return Bootstrap(self.bootstrap_kind, draws=self.draws, block_length=self.block_length or None, wild_dist=self.wild_dist,
                         seed=self.seed, block_type=self.block_type, interval=self.band_type)

    def _span(self) -> tuple[str | None, str | None] | None:
        return (self.start or None, self.end or None) if self.start or self.end else None

    def validate(self, session: Session) -> list[str]:
        try:
            self._spec()
        except ValueError as exc:
            return [str(exc)]
        if self.smooth and (self.state or self.instruments.strip()):
            return ["a smooth response here is for time series, without a state or instruments"]
        if self.bootstrap_kind != "analytic" and (self.smooth or self.instruments.strip()):
            return ["bootstrap bands are for ordinary local projections, without smoothing or instruments: set Bootstrap kind to analytic"]
        return [] if self.data in session.objects else [f"no dataset named {self.data!r}"]

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        call = "pymetrix:local_projection.fit_smooth" if self.smooth else "pymetrix:local_projection.fit"
        changed = (("coverage", 0.9), ("penalty", None), ("order", 2), ("folds", 5)) if self.smooth else (("coverage", 0.9),)
        extra = {k: getattr(self, k) for k, d in changed if getattr(self, k) != d}
        if not self.smooth and self._bootstrap() is not None:
            extra["bootstrap"] = self._bootstrap()
        return make_call(call, self._spec(), output=self.name, recorded_by=self.command_id, data=Ref(self.data), span=self._span(), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


renamed_fields("pymetrix:fit_local_projection", 1, alpha=("coverage", complement))


@command(menu="Estimate/At risk...")
@dataclass(frozen=True)
class FitAtRisk(Command):
    """Any variable at risk: quantile projections of a future outcome on today's conditions, and the distribution they
    imply. Growth at risk is the lower tail of GDP growth; inflation at risk looks at both tails; unemployment at risk
    at the upper one.

    Each horizon's target (the outcome averaged over the next h periods, its value h periods ahead, or its change) is
    regressed on the regressors at its quantiles; each period's predicted quantiles (all but the median) are matched
    by a skewed t (or a skew normal, normal or interpolated fit), whose 5% quantile is the lower "at risk" value and
    whose mean below it is expected shortfall; the upper tail gives the 95% quantile and expected longrise (Adrian,
    Boyarchenko and Giannone 2019; López-Salido and Loria 2020).

    The point is the asymmetry: in the original study, tight financial conditions move the lower quantiles of future
    growth much more than the median or the upper ones, so downside risk varies more than the central forecast. Read
    the quantile regression coefficients across quantiles: a regressor whose coefficients differ across them changes
    the shape of the distribution, not just its location. The tail is suggested from the outcome's name (both for
    inflation and prices, upper for unemployment); check it. Restrictions such as "a + b = 1" and bounds such as
    "a: 0, 1" constrain the coefficients at every quantile, as inflation at risk constrains lagged inflation and
    expectations. With few recessions in a sample the extreme quantiles rest on few observations, so treat the 5%
    quantile and expected shortfall as imprecise: bootstrap draws give bands (999 is the usual number).
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("at-risk",)
    guess_from: ClassVar[tuple[str, ...]] = ("outcome",)
    guess_over_defaults: ClassVar[bool] = True

    outcome: Annotated[str, Widget("text", help="the variable at risk, e.g. dlog(gdp)*400 for annualised growth, pch(cpi, 4) for inflation")]
    regressors: Annotated[str, Widget("series", depends_on="data", multiple=True, help="conditions at t: financial conditions, the outcome itself")]
    data: Annotated[str, Widget("object", source="Dataset", help="the dataset holding the outcome and regressors: a time series, or a panel of entities over time")] = "data"
    horizons: Annotated[str, Widget("text", help="horizons in periods, e.g. 1, 4: one set of quantile regressions for each")] = "1, 4"
    tail: Annotated[Literal["lower", "upper", "both"], Widget("choice", help="the tail at risk: lower for growth and credit, upper for unemployment, both for inflation (suggested from the outcome's name)")] = "lower"
    future: Annotated[Literal["average", "point", "change"], Widget("choice", help="average: the outcome averaged over the next h periods; point: its value h periods ahead; change: y(t+h) - y(t), for rates")] = "average"
    start: Annotated[str, Widget("period", group="Sample")] = ""
    end: Annotated[str, Widget("period", group="Sample")] = ""
    name: str = "gar"
    quantiles: Annotated[str, Widget("text", advanced=True, help="the quantiles estimated, e.g. 0.05, 0.25, 0.5, 0.75, 0.95 (the IMF's country tool: 0.1, 0.25, 0.5, 0.75, 0.9)")] = "0.05, 0.25, 0.5, 0.75, 0.95"
    fit: Annotated[Literal["skewt", "skewnormal", "normal", "interpolated"], Widget("choice", advanced=True, help="the distribution matched to each period's quantiles: skewed t, skew normal, normal, or the quantiles joined by a monotone spline")] = "skewt"
    restrictions: Annotated[str, Widget("text", advanced=True, help="linear equalities in the coefficients, separated by semicolons, e.g. infl_lag + infl_exp = 1")] = ""
    bounds: Annotated[str, Widget("text", advanced=True, help="bounds on coefficients, e.g. infl_lag: 0, 1; infl_exp: 0, 1")] = ""
    draws: Annotated[int, Widget("number", advanced=True, min=0, max=100000, step=100, help="block bootstrap draws for bands (0: none; 999 is the usual number)")] = 0
    fixed_effects: Annotated[Literal["dummies", "canay"], Widget("choice", advanced=True, group="Panel", help="a panel's entity effects: dummies (one per entity, differing by quantile) or canay (Canay's two-step: a location shift)")] = "dummies"
    penalty: Annotated[float, Widget("number", advanced=True, group="Panel", min=0, step=0.5, help="Koenker's penalty shrinking the dummies' effects towards a common intercept (0: none)")] = 0.0
    bayes: Annotated[bool, Widget("checkbox", advanced=True, help="Bayesian quantile regressions (Gibbs sampler, a time series only): posterior means, and bands from the posterior instead of a bootstrap")] = False

    @classmethod
    def guess_fields(cls, values: dict[str, Any]) -> dict[str, str]:
        """The tail the outcome's name suggests (pymetrix.quantile_risk.suggested_tail)."""
        from ..quantile_risk import suggested_tail

        outcome = str(values.get("outcome") or "").strip()
        return {"tail": suggested_tail(outcome)} if outcome else {}

    def _bounds(self) -> dict[str, list[float | None]] | None:
        from ..errors import SpecificationError

        out: dict[str, list[float | None]] = {}
        for part in self.bounds.split(";"):
            if not part.strip():
                continue
            name, sep, rest = part.partition(":")
            values = [v.strip() for v in rest.split(",")]
            if not sep or len(values) != 2:
                raise SpecificationError(f"a bound is name: lower, upper (blank for none), not {part.strip()!r}")
            try:
                out[name.strip()] = [float(v) if v else None for v in values]
            except ValueError:
                raise SpecificationError(f"the bounds of {name.strip()} are numbers, not {rest.strip()!r}") from None
        return out or None

    def to_call(self) -> Any:
        from ..bootstrap import Bootstrap
        from ..calls import make_call
        from ..codec import Ref
        from ..errors import SpecificationError

        try:
            horizons = [int(h) for h in self.horizons.replace(";", ",").split(",") if h.strip()]
        except ValueError:
            raise SpecificationError(f"the horizons are whole numbers separated by commas, not {self.horizons!r}") from None
        try:
            quantiles = [float(q) for q in self.quantiles.replace(";", ",").split(",") if q.strip()]
        except ValueError:
            raise SpecificationError(f"the quantiles are numbers between 0 and 1 separated by commas, not {self.quantiles!r}") from None
        span = (self.start or None, self.end or None) if self.start or self.end else None
        extra: dict[str, Any] = {"quantiles": quantiles} if quantiles != [0.05, 0.25, 0.5, 0.75, 0.95] else {}
        for key, default in (("tail", "lower"), ("future", "average"), ("fit", "skewt")):
            if getattr(self, key) != default:
                extra[key] = getattr(self, key)
        restrictions = [r.strip() for r in self.restrictions.split(";") if r.strip()]
        if restrictions:
            extra["restrictions"] = restrictions
        bounds = self._bounds()
        if bounds:
            extra["bounds"] = bounds
        if int(self.draws):
            extra["bootstrap"] = Bootstrap("block", draws=int(self.draws))
        if self.fixed_effects != "dummies":
            extra["fixed_effects"] = self.fixed_effects
        if float(self.penalty):
            extra["penalty"] = float(self.penalty)
        if self.bayes:
            if int(self.draws):
                raise SpecificationError("Bayesian quantile regressions take their bands from the posterior: set the bootstrap draws to 0")
            extra["bayes"] = True
        return make_call("pymetrix:at_risk", output=self.name, recorded_by=self.command_id, data=Ref(self.data),
                         outcome=self.outcome, regressors=_names(self.regressors), horizons=horizons, span=span, **extra)

    def validate(self, session: Session) -> list[str]:
        from . import _checks

        data, problems = _checks.dataset(session, self.data)
        if data is not None:
            if not self.outcome.strip():
                problems.append("give the outcome, e.g. dlog(gdp)*400")
            problems += _checks.missing_series(data, self.data, [*_checks.formula_series(self.outcome), *_names(self.regressors)])
            problems += _checks.period_problems(data, {"the sample's start": self.start, "the sample's end": self.end})
        if not _names(self.regressors):
            problems.append("choose at least one regressor")
        try:
            self.to_call()  # the horizons, quantiles and bounds can be read
        except Exception as exc:  # noqa: BLE001 - its message is the reason
            return problems + [str(exc)]
        if any(int(h) < 1 for h in self.horizons.replace(";", ",").split(",") if h.strip()):
            problems.append("the horizons are 1 or more periods ahead")
        if any(not 0 < float(q) < 1 for q in self.quantiles.replace(";", ",").split(",") if q.strip()):
            problems.append("the quantiles are between 0 and 1")
        return problems

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Estimate/At-risk backtest...")
@dataclass(frozen=True)
class BacktestAtRisk(Command):
    """Out-of-sample forecasts from an at-risk model: at each origin its quantile regressions are re-estimated on the
    targets known by then, and the distribution fitted to that origin's quantiles is scored against what happened.

    The result is a backtest of density forecasts: its log score and CRPS (Evaluate), PIT histogram and calibration
    tests, and comparisons with other backtests on the same targets (Diebold-Mariano on the CRPS). The tail's hits,
    outturns below the 5% quantile, are the PITs below 0.05: about one in twenty when the lower tail is right; the
    window's Hit tests (and Forecast → Evaluate → Quantile hit tests…) test each quantile's hits with Kupiec's and
    the dynamic quantile test. A rolling window (in periods) re-estimates on the latest periods only; empty keeps every period known (expanding).
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("at-risk", "forecast-workflow")

    model: Annotated[str, Widget("object", source="AtRisk", help="an at-risk model (Estimate → At risk…)")]
    first: Annotated[str, Widget("period", help="the first origin: forecasts are made from here...")]
    last: Annotated[str, Widget("period", help="...to here")]
    data: Annotated[str, Widget("object", source="Dataset", help="the data the model was estimated on (with the outturns)")] = "data"
    window: Annotated[int, Widget("number", min=0, max=1000, step=4, help="a rolling window in periods (0: expanding, every period known)")] = 0
    name: str = "atrisk_backtest"

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra = {"window": int(self.window)} if int(self.window) else {}
        return make_call("pymetrix:at_risk.backtest", Ref(self.model), output=self.name, recorded_by=self.command_id, data=Ref(self.data),
                         origins=(self.first, self.last), **extra)

    def validate(self, session: Session) -> list[str]:
        from . import _checks

        problems = []
        model = session.objects.get(self.model)
        if model is None:
            problems.append(f"no at-risk model named {self.model!r}" if self.model else "choose an at-risk model")
        elif type(model).__name__ != "AtRisk":
            problems.append(f"{self.model} is a {type(model).__name__}, not an at-risk model (Estimate → At risk…)")
        data, more = _checks.dataset(session, self.data)
        problems += more
        if not (self.first.strip() and self.last.strip()):
            problems.append("give the first and last origins")
        if data is not None:
            problems += _checks.period_problems(data, {"the first origin": self.first, "the last origin": self.last})
            if model is not None and type(model).__name__ == "AtRisk":
                problems += _checks.missing_series(data, self.data, list(getattr(model, "regressors", ()) or ()))
        return problems

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Estimate/At-risk benchmark...")
@dataclass(frozen=True)
class BenchmarkAtRisk(Command):
    """A benchmark for an at-risk model: the same target, predictors and horizons forecast by another model and
    backtested the same way, so the two backtests can be compared (Evaluate → Compare forecasts, with the quantile
    score at 0.05 for the lower tail, or the CRPS).

    garch: a regression of the target on the predictors with GARCH(1, 1) errors, Hansen's skewed t: only the mean and
    the scale of the distribution move with the predictors, its shape is fixed; the predictive distribution is
    simulated. bvar-sv: a VAR in the outcome and the predictors with stochastic volatility, its predictive distribution
    from simulated paths; each origin is a full Gibbs run, so it is slow (seconds per origin), and the outcome and
    predictors must be series of the data. historical: the empirical quantiles of the target's own known past, no
    predictors: the unconditional reading the conditional tail must beat.
    """

    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("at-risk", "forecast-workflow")

    model: Annotated[str, Widget("object", source="AtRisk", help="an at-risk model (Estimate → VARs and local projections → At risk…)")]
    kind: Annotated[Literal["garch", "bvar-sv", "historical"], Widget("choice", help="garch: a location-scale regression with skewed-t GARCH errors; bvar-sv: a VAR with stochastic volatility; historical: the empirical quantiles of the target's own past")] = "garch"
    first: Annotated[str, Widget("period", help="the first origin: forecasts are made from here...")] = ""
    last: Annotated[str, Widget("period", help="...to here")] = ""
    data: Annotated[str, Widget("object", source="Dataset", help="the data the model was estimated on (with the outturns)")] = "data"
    window: Annotated[int, Widget("number", min=0, max=1000, step=4, help="a rolling window in periods (0: expanding, every period known)")] = 0
    draws: Annotated[int, Widget("number", advanced=True, min=0, max=100000, step=500, help="simulated draws (garch, 0: 2,000) or posterior draws kept (bvar-sv, 0: 1,000)")] = 0
    lags: Annotated[int, Widget("number", advanced=True, min=1, max=12, show_if=("kind", ("bvar-sv",)), help="the VAR's lags")] = 2
    name: str = "atrisk_benchmark"

    def validate(self, session: Session) -> list[str]:
        return [] if self.first and self.last else ["give the first and last origins"]

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra: dict[str, Any] = {}
        if self.kind != "garch":
            extra["kind"] = self.kind
        if int(self.window):
            extra["window"] = int(self.window)
        if int(self.draws):
            extra["draws"] = int(self.draws)
        if self.kind == "bvar-sv" and int(self.lags) != 2:
            extra["lags"] = int(self.lags)
        return make_call("pymetrix:at_risk.benchmark", Ref(self.model), output=self.name, recorded_by=self.command_id,
                         data=Ref(self.data), origins=(self.first, self.last), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Estimate/At-risk scenarios...")
@dataclass(frozen=True)
class AtRiskScenarios(Command):
    """Scenarios for an at-risk model: at one period the conditions are moved, the quantile regressions' coefficients
    held, and the predictive distribution refitted, beside the baseline (the conditions as they are).

    Scenarios are separated by semicolons, each a name and its changes: "tight: nfci + 1" shifts a regressor, "imf:
    price_of_risk * 1.5" multiplies it (the IMF tool's shock to a partition, X(1 + s) with s = 0.5) and "held: nfci = 0"
    sets it. The result compares the scenarios: Impact is each one's at-risk quantile, shortfall and probability below
    the threshold less the baseline's, by horizon, and the Densities tabs overlay the distributions. Correlated shocks
    (under Advanced) draw the conditions around each scenario from a covariance, the regressors' sample one or
    standard deviations by name ("nfci: 0.5, credit: 0.2"), and pool the draws' distributions: each draw is one more
    fit, about a tenth of a second per draw and horizon for the skewed t.
    """

    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("at-risk", "financial-conditions")

    model: Annotated[str, Widget("object", source="AtRisk", help="an at-risk model (Estimate → VARs and local projections → At risk…)")]
    scenarios: Annotated[str, Widget("text", help="scenarios separated by semicolons: tight: nfci + 1; easy: nfci - 1; imf: nfci * 1.5; held: nfci = 0")]
    period: Annotated[str, Widget("period", help="the period whose conditions are moved (empty: the latest)")] = ""
    entity: Annotated[str, Widget("text", help="on a panel, the entity (empty: the first)")] = ""
    threshold: Annotated[float, Widget("number", step=0.5, help="the probability of falling below this value is reported for each scenario (0: a contraction, for growth)")] = 0.0
    draws: Annotated[int, Widget("number", advanced=True, min=0, max=5000, step=50, help="draws of correlated shocks around each scenario (0: none)")] = 0
    covariance: Annotated[str, Widget("text", advanced=True, help="the shocks' covariance: sample (the regressors') or standard deviations, e.g. nfci: 0.5")] = "sample"
    name: str = "atrisk_scenarios"

    def _covariance(self) -> Any:
        from ..errors import SpecificationError

        text = self.covariance.strip()
        if not text or text == "sample":
            return "sample"
        out = {}
        for part in [p.strip() for p in text.split(",") if p.strip()]:
            if ":" not in part:
                raise SpecificationError(f"the covariance is 'sample' or standard deviations as 'name: value'; got {part!r}")
            key, value = (t.strip() for t in part.split(":", 1))
            out[key] = float(value)
        return out

    def validate(self, session: Session) -> list[str]:
        from ..quantile_risk import AtRisk
        from ..risk_scenarios import parse_scenarios

        model = session.objects.get(self.model)
        if not isinstance(model, AtRisk):
            return [f"no at-risk model named {self.model!r}"]
        errors = []
        try:
            specs = parse_scenarios(self.scenarios)
        except Exception as exc:  # noqa: BLE001 - the parser's message is the dialog's
            return [str(exc)]
        from ..quantile_risk import _safe_names

        known = set(model.regressors) | set(_safe_names(model.regressors))
        for name, spec in specs.items():
            for kind in spec.values():
                errors += [f"scenario {name!r} moves {r!r}, which is not a regressor of {self.model} ({', '.join(model.regressors)})"
                           for r in kind if r not in known]
        if self.entity.strip():
            if not model.entities:
                errors.append("an entity is for an at-risk model of a panel; this one is of a time series")
            elif self.entity.strip() not in {str(e) for e in model.entities}:
                errors.append(f"no entity {self.entity.strip()!r}; entities: {', '.join(map(str, model.entities))}")
        if int(self.draws):
            if int(self.draws) < 2:
                errors.append("draws is 0 (none) or at least 2")
            try:
                cov = self._covariance()
            except ValueError as exc:
                errors.append(str(exc))
            else:
                if isinstance(cov, dict):
                    errors += [f"the covariance names {k!r}, which is not a regressor" for k in cov if k not in known]
        return errors

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref
        from ..risk_scenarios import parse_scenarios

        extra: dict[str, Any] = {}
        if self.period.strip():
            extra["period"] = self.period.strip()
        if self.entity.strip():
            extra["entity"] = self.entity.strip()
        if float(self.threshold) != 0.0:
            extra["below"] = float(self.threshold)
        if int(self.draws):
            extra["draws"] = int(self.draws)
            extra["covariance"] = self._covariance()
        return make_call("pymetrix:at_risk.scenarios", Ref(self.model), output=self.name, recorded_by=self.command_id,
                         scenarios=parse_scenarios(self.scenarios), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()
