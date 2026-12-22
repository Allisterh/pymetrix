"""The plugin's help topic and its results' views (the tabs of an object window)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

import pandas as pd
from pymetrix.extension import Command, Ref, Widget, add_help_topic, api, command, frame_table, make_call, register_view

from .aggregation import AggregatedARMA, AggregatedVAR
from .dfm import AnnualTargetDFM, FittedAnnualTargetDFM
from .experiment import RecoveryExperiment
from .multicountry import FittedMultiCountryBVAR, MultiCountryBVAR
from .regression import BootstrapResult, FittedMixedFrequency, MixedFrequencyECM, MixedFrequencyRegression

if TYPE_CHECKING:
    from pymetrix.commands import Session

REFERENCES = (
    "Proietti, T. (2006). Temporal disaggregation by state space methods: dynamic regression methods revisited. Econometrics Journal 9(3), 357-372. doi:10.1111/j.1368-423X.2006.00189.x",
    "Harvey, A. C. (1989). Forecasting, Structural Time Series Models and the Kalman Filter. Cambridge University Press. doi:10.1017/CBO9781107049994",
    "Zadrozny, P. A. (1988). Gaussian likelihood of continuous-time ARMAX models when data are stocks and flows at different frequencies. Econometric Theory 4(1), 108-124. doi:10.1017/S0266466600011890",
    "Seong, B., Ahn, S. K. and Zadrozny, P. A. (2013). Estimation of vector error correction models with mixed-frequency data. Journal of Time Series Analysis 34(2), 194-205. doi:10.1111/j.1467-9892.2012.00825.x",
    "Amemiya, T. and Wu, R. Y. (1972). The effect of aggregation on prediction in the autoregressive model. Journal of the American Statistical Association 67(339), 628-632. doi:10.1080/01621459.1972.10481260",
    "Brewer, K. R. W. (1973). Some consequences of temporal aggregation and systematic sampling for ARMA and ARMAX models. Journal of Econometrics 1(2), 133-154. doi:10.1016/0304-4076(73)90015-8",
    "Lutkepohl, H. (1987). Forecasting Aggregated Vector ARMA Processes. Springer. doi:10.1007/978-3-642-61584-9",
    "Marcellino, M. (1999). Some consequences of temporal aggregation in empirical analysis. Journal of Business & Economic Statistics 17(1), 129-136. doi:10.1080/07350015.1999.10524802",
    "Durbin, J. and Koopman, S. J. (2002). A simple and efficient simulation smoother for state space time series analysis. Biometrika 89(3), 603-616.",
    "de Jong, P. (1991). The diffuse Kalman filter. Annals of Statistics 19(2), 1073-1083. doi:10.1214/aos/1176348139",
    "Doz, C., Giannone, D. and Reichlin, L. (2011). A two-step estimator for large approximate dynamic factor models based on Kalman filtering. Journal of Econometrics 164(1), 188-205. doi:10.1016/j.jeconom.2011.02.012",
    "Stock, J. H. and Watson, M. W. (2002). Macroeconomic forecasting using diffusion indexes. Journal of Business & Economic Statistics 20(2), 147-162. doi:10.1198/073500102317351921",
    "Proietti, T. and Moauro, F. (2006). Dynamic factor analysis with non-linear temporal aggregation constraints. Journal of the Royal Statistical Society C 55(2), 281-300. doi:10.1111/j.1467-9876.2006.00535.x",
    "Jarocinski, M. (2010). Responses to monetary policy shocks in the east and the west of Europe: a comparison. Journal of Applied Econometrics 25(5), 833-868. doi:10.1002/jae.1082",
    "Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A. and Rubin, D. B. (2013). Bayesian Data Analysis, 3rd edition. Chapman and Hall/CRC.",
)

add_help_topic("mixed-frequency-regression", "Mixed-frequency regression and ECMs (pymetrix-mixedfreq)", """
    A quarterly consumption equation for a country that publishes consumption only annually is usually estimated on
    a series interpolated first (Chow-Lin on income, say), as if the interpolated quarters had been observed. The
    plugin estimates the quarterly equation from the likelihood of what was observed instead: the annual sums its
    quarters imply, and any noisy quarterly indicators of it. Install it with `pip install -e
    packages/pymetrix-mixedfreq` (experimental; not yet on PyPI).

    **The models.** `MixedFrequencyRegression("cons ~ income + remit", lags=1)` is y[t] = rho y[t-1] + x[t]'b +
    u[t], u white or AR(1) (`errors="ar1"`), with distributed lags (`income[-1]`), trends (`obsnum()`), fixed
    parameters (`fixed={"rho1": 0.7, "income": 0.9}`) and indicators (`indicators=["retail"]`: z[t] = a + l y[t] +
    v[t], each with its own intercept, loading and variance, missing wherever it is). `MixedFrequencyECM("cons ~
    income", short_run="d(income) + d(remit)")` is d y[t] = c + lambda (y[t-1] - beta'x[t-1]) + gamma'w[t] + u[t],
    with the long-run coefficients estimated (as -theta/lambda, delta-method standard errors) or fixed
    (`long_run={"income": 1}`). Both are linear Gaussian state-space models with a cumulator: an annual value is the
    sum (or average, or last quarter, by the series' measure or `conversion=`) of its quarters, never the fourth
    quarter's value. The coefficients and the indicators' intercepts are diffuse states, estimated by GLS within
    the Kalman filter, so the likelihood is maximised over the dynamics and the indicators' loadings and variances
    only. Without lags and with AR(1) errors it is Chow-Lin, and gives Chow-Lin's numbers exactly.

    **Is it identified?** Quarterly dynamics are estimated from annual sums, so they may not be. `fit.identification()`
    gives each dynamic parameter's profile likelihood interval and a verdict (`weak` when the interval reaches a
    bound or the likelihood hardly falls); `fit.profile("rho1")` gives the profile itself. `fit.bootstrap(199)` is a
    parametric bootstrap (histories simulated from the fit, aggregated and re-estimated) with bias, standard
    deviations and percentile intervals that do not rely on the likelihood's curvature. For an ECM on annual data,
    standard inference on lambda is not established: use the bootstrap. `fit.draws()` gives quarterly paths given
    the data (the simulation smoother), each meeting the annual values.

    **What the evidence says.** `recovery_experiment()` runs the brief's experiment: a quarterly y[t] = 1 + 0.6 y[t-1]
    + 0.5 x[t] + e[t], 30 years, observed as annual sums and, in the last half of the sample, through an indicator
    with noise half the size of e; estimated by Chow-Lin then OLS, by OLS on annual data, by OLS on Chow-Lin draws
    with Rubin's rules, by the direct likelihood, and jointly with the indicator. In 200 replications (seed 20261220)
    the interpolate-then-estimate and draws approaches were biased (rho by -0.09 and -0.27) and their 95% intervals
    covered the truth 28-43% of the time; the direct likelihood was nearly unbiased with 92-95% coverage but its rho
    was noisy (RMSE 0.25, against 0.13 for interpolation); with the indicator, the joint estimate was best on every
    count (rho RMSE 0.08, coverage 95%). One design, one set of parameters: run the experiment on yours.

    **GDP never measured quarterly.** `AnnualTargetDFM(["cons", "inv", "gov"], indicators, total="gdp")` estimates
    quarterly components from the common factors of high-frequency indicators: each component's quarters add up to its
    annual values, the components to the total in every quarter, and years with GDP but no breakdown still count. The
    factors come from principal components (two steps, Doz, Giannone and Reichlin 2011); with the loading fixed at
    zero it is Chow-Lin (levels) or Fernandez with a trend (differences), and the tests check both to 1e-9.
    `example_economy()` simulates such an economy, with the truth to compare.

    **Many countries, short samples.** `MultiCountryBVAR(["gdp", "inflation"], lags=1).fit(panel)` fits a VAR per
    country with the countries' slopes drawn from a common normal distribution (an exchangeable prior, Jarocinski
    2010): a country with a short sample borrows from the others. The tightness lambda is estimated (or held fixed
    with `shrinkage=`); near zero it is one pooled VAR, large it is each country's own. `prior_sensitivity()` refits
    across lambda so that how much the prior decides is in view. It is a reduced form: pooling identifies no
    structural shock. The tests check the Gibbs sampler by Geweke's (2004) joint-distribution test and both limits.

    **Temporal aggregation of processes.** `aggregate_arma(ar=[0.8], k=4)` gives the annual ARMA a quarterly AR(1)
    summed to years implies (ARMA(1, 1) with AR 0.8^4), `aggregate_var([A], Sigma, k=3, conversion="last")` the
    quarterly process a monthly VAR implies (for a VAR(1), the exact VARMA(1, 1); `projection(p)` the best VAR(p)):
    for checking what annual estimates of quarterly models can show.
    """, REFERENCES, see_also=("temporal-disaggregation",))


def _fitted(fit: FittedMixedFrequency) -> list[tuple[str, Any]]:
    return [("Summary", fit.summary()), ("Series", frame_table(fit.intervals(), "Smoothed series with 90% bounds"))]


register_view(FittedMixedFrequency, _fitted)
register_view(BootstrapResult, lambda b: [("Summary", b.summary())])
register_view(FittedAnnualTargetDFM, lambda f: [("Summary", f.summary()),
                                                ("Series", frame_table(f.series, "Each component and the total, by period")),
                                                ("Standard deviations", frame_table(f.sd, "Given the data")),
                                                ("Loadings", frame_table(f.loadings(), "The indicators' loadings (standardised)"))])
register_view(FittedMultiCountryBVAR, lambda f: [("Summary", f.summary()),
                                                 ("Common mean", frame_table(f.mean_coefficients(), "The common mean of the slopes")),
                                                 ("Persistence", frame_table(f.own_persistence(), "Sum of own lags, by country")),
                                                 ("Distances", frame_table(f.distances().to_frame(), "Each country's distance from the common mean"))])
register_view(RecoveryExperiment, lambda r: [("Summary", r.summary())])
register_view(AggregatedARMA, lambda a: [("Summary", a.summary()), ("Autocovariances", frame_table(a.autocovariance_frame()))])
register_view(AggregatedVAR, lambda v: [("Projection VAR(1)", frame_table(pd.DataFrame(v.projection(1)[0][0]),
                                                                         "The best VAR(1) of the aggregate"))])


# -- the dialogs' calls ------------------------------------------------------------------------------------------------


def _names(text: str) -> list[str] | None:
    names = [n.strip() for n in text.replace(";", ",").split(",") if n.strip()]
    return names or None


# -- the dialogs' checks before OK

_WORDS = {"and", "or", "not", "na", "nan", "inf"}
_SERIES = re.compile(r"(?<![\w.])([A-Za-z_][A-Za-z0-9_]*)(?![\w(]|\s*\()")
_RANK = {"Y": 0, "A": 0, "Q": 1, "M": 2, "W": 3, "D": 4, "B": 4}


def _formula_series(text: str) -> list[str]:
    """The series a formula names (not the functions it calls): ``cons ~ income + d(remit)`` -> cons, income, remit."""
    return [n for n in dict.fromkeys(_SERIES.findall(str(text or ""))) if n.lower() not in _WORDS]


def _dataset(session: Session, name: str, what: str) -> tuple[Any, list[str]]:
    obj = session.objects.get(str(name or "").strip())
    if obj is None:
        return None, [f"no dataset named {name!r} for the {what}" if name else f"choose the {what}"]
    if not hasattr(obj, "names") or not hasattr(obj, "frame"):
        return None, [f"{name} is not a dataset"]
    return obj, []


def _missing(data: Any, name: str, names: list[str], what: str = "series") -> list[str]:
    known = set(getattr(data, "names", ()))
    return [f"no {what} {n!r} in {name}" for n in names if n not in known]


def _frequency(data: Any) -> str | None:
    index = data.frame.index
    if isinstance(index, pd.MultiIndex):
        index = index.get_level_values(-1)
    if not isinstance(index, pd.PeriodIndex):
        return None
    return index.freqstr[:1].upper()


def _frequency_problems(low: Any, high: Any, low_name: str, high_name: str) -> list[str]:
    """The low-frequency data must be less frequent than the high-frequency data (annual with quarterly...)."""
    lf, hf = _frequency(low), _frequency(high)
    if lf is None or hf is None:
        return [f"{low_name if lf is None else high_name} has no periods (years, quarters or months) to aggregate"]
    if _RANK.get(lf, 9) >= _RANK.get(hf, 9):
        return [f"{low_name} ({lf}) should be less frequent than {high_name} ({hf}): low-frequency data, e.g. annual, "
                "and high-frequency data, e.g. quarterly"]
    return []


def _pair(session: Session, low: str, high: str) -> tuple[Any, Any, list[str]]:
    lo, problems = _dataset(session, low, "low-frequency data")
    hi, more = _dataset(session, high, "high-frequency data")
    problems += more
    if lo is not None and hi is not None:
        problems += _frequency_problems(lo, hi, low, high)
    return lo, hi, problems


def _equation_problems(session: Session, formula: str, low: str, high: str, indicators: str, short_run: str = "") -> list[str]:
    lo, hi, problems = _pair(session, low, high)
    target, tilde, rhs = str(formula or "").partition("~")
    if not tilde or not _formula_series(target):
        return problems + ["write the equation as y ~ x, e.g. cons ~ income + remit"]
    if lo is not None:
        problems += _missing(lo, low, _formula_series(target))
    if hi is not None:
        problems += _missing(hi, high, [*_formula_series(rhs), *_formula_series(short_run)])
        problems += _missing(hi, high, _names(indicators) or [], "indicator")
    return problems


@api("mixedfreq:regression")
def fit_mixed_frequency(low: Any, high: Any, formula: str, *, lags: int = 1, errors: str = "white",
                        indicators: Any = None, conversion: str | None = None) -> FittedMixedFrequency:
    """A mixed-frequency dynamic regression (the dialog's call): ``MixedFrequencyRegression(...).fit(low, high)``."""
    return MixedFrequencyRegression(formula, lags=lags, errors=errors, indicators=indicators, conversion=conversion).fit(low, high)


@api("mixedfreq:ecm")
def fit_mixed_frequency_ecm(low: Any, high: Any, formula: str, *, short_run: str | None = None, constant: bool = True,
                            errors: str = "white", indicators: Any = None, conversion: str | None = None) -> FittedMixedFrequency:
    """A mixed-frequency error-correction model (the dialog's call): ``MixedFrequencyECM(...).fit(low, high)``."""
    return MixedFrequencyECM(formula, short_run=short_run, constant=constant, errors=errors, indicators=indicators,
                             conversion=conversion).fit(low, high)


@api("mixedfreq:annual_target_dfm")
def fit_annual_target_dfm(low: Any, high: Any, components: Any, indicators: Any, *, total: str | None = None,
                          factors: int = 1, form: str = "differences", errors: str = "ar1",
                          conversion: str | None = None) -> FittedAnnualTargetDFM:
    """An annual-target dynamic factor model (the dialog's call): ``AnnualTargetDFM(...).fit(low, high)``."""
    return AnnualTargetDFM(components, indicators, total=total, factors=factors, form=form, errors=errors,
                           conversion=conversion).fit(low, high)


@api("mixedfreq:multicountry_bvar")
def fit_multicountry_bvar(data: Any, variables: Any, *, lags: int = 1, shrinkage: float | None = None, by: str | None = None,
                          draws: int = 1000, burn: int = 500, seed: int | None = 0) -> FittedMultiCountryBVAR:
    """A multi-country BVAR with an exchangeable prior (the dialog's call): ``MultiCountryBVAR(...).fit(data)``."""
    return MultiCountryBVAR(variables, lags=lags, shrinkage=shrinkage, by=by, draws=draws, burn=burn, seed=seed).fit(data)


_CONVERSION = Literal["from the series' measure", "sum", "average", "first", "last"]
_RESULTS = (("Summary", "the dynamics, coefficients, indicators' loadings and variances, with the experimental note"),
            ("Series", "the smoothed quarterly series with 90% bounds; it adds up to the annual values"))


@command(menu="Mixed frequency/Dynamic regression...", id="mixedfreq:regression_dialog")
@dataclass(frozen=True)
class FitMixedFrequencyRegression(Command):
    """Estimate a quarterly (or monthly) dynamic regression from annual (or quarterly) values of its dependent
    variable, without interpolating it first.

    The equation y = rho y(-1) + the regressors + an error is estimated from the likelihood of the low-frequency
    values its quarters add up to (sums for flows, averages, or the first or last quarter), and of any noisy
    high-frequency indicators of y, which may be missing anywhere. Experimental: read the identification
    diagnostics (fit.identification()) and a bootstrap (fit.bootstrap()) before relying on the dynamics.
    """

    dialog_title: ClassVar[str] = "Mixed-frequency dynamic regression"
    maturity: ClassVar[str] = "experimental"
    topics: ClassVar[tuple[str, ...]] = ("mixed-frequency-regression",)
    example: ClassVar[str] = """
        from pymetrix_mixedfreq import MixedFrequencyRegression, example_data

        annual, quarterly = example_data()

        fit = MixedFrequencyRegression("cons ~ income + remit", lags=1, indicators=["retail"]).fit(annual, quarterly)
        fit.summary(); fit.identification(points=11)
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = _RESULTS

    formula: Annotated[str, Widget("formula", help="the dependent variable on high-frequency regressors, e.g. cons ~ income + remit")]
    low: Annotated[str, Widget("object", source="Dataset", label="Low-frequency data", help="the dependent variable's annual values")]
    high: Annotated[str, Widget("object", source="Dataset", label="High-frequency data",
                                help="the regressors and indicators, quarterly or monthly")] = "data"
    lags: Annotated[int, Widget("number", min=0, max=2, label="Lags of y", help="0, 1 or 2 lags of the dependent variable")] = 1
    errors: Annotated[Literal["white", "ar1"], Widget("choice", label="Errors", help="white noise or AR(1)")] = "white"
    indicators: Annotated[str, Widget("text", label="Indicators",
                                      help="high-frequency series that measure y with error, separated by commas (empty: none)")] = ""
    conversion: Annotated[_CONVERSION, Widget("choice", advanced=True, label="Aggregation",
                                              help="how the annual values add up the quarters")] = "from the series' measure"
    name: str = "mf"

    def to_call(self) -> Any:
        return make_call("mixedfreq:regression", output=self.name, recorded_by=self.command_id, low=Ref(self.low),
                         high=Ref(self.high), formula=self.formula, lags=int(self.lags), errors=self.errors,
                         indicators=_names(self.indicators),
                         conversion=None if self.conversion.startswith("from") else self.conversion)

    def validate(self, session: Session) -> list[str]:
        return _equation_problems(session, self.formula, self.low, self.high, self.indicators)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Mixed frequency/Error-correction model...", id="mixedfreq:ecm_dialog")
@dataclass(frozen=True)
class FitMixedFrequencyECM(Command):
    """Estimate a quarterly error-correction model from annual values of its dependent variable.

    d y = c + lambda (y(-1) - beta x(-1)) + the short-run terms + an error, estimated from the likelihood of the
    annual values (and any indicators), the long-run coefficients beta as -theta/lambda. Experimental: whether annual
    data identify the quarterly adjustment speed depends on the data, and standard inference on it is not established;
    read fit.identification() and fit.bootstrap().
    """

    dialog_title: ClassVar[str] = "Mixed-frequency error-correction model"
    maturity: ClassVar[str] = "experimental"
    topics: ClassVar[tuple[str, ...]] = ("mixed-frequency-regression",)
    example: ClassVar[str] = """
        from pymetrix_mixedfreq import MixedFrequencyECM, example_data

        annual, quarterly = example_data()

        ecm = MixedFrequencyECM("cons ~ income", short_run="d(income) + d(remit)").fit(annual, quarterly)
        ecm.summary(); ecm.identification(); ecm.bootstrap(49).summary()
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = _RESULTS

    formula: Annotated[str, Widget("formula", help="the dependent variable on its long-run regressors, e.g. cons ~ income")]
    low: Annotated[str, Widget("object", source="Dataset", label="Low-frequency data", help="the dependent variable's annual values")]
    high: Annotated[str, Widget("object", source="Dataset", label="High-frequency data",
                                help="the regressors and indicators, quarterly or monthly")] = "data"
    short_run: Annotated[str, Widget("text", label="Short-run terms",
                                     help="e.g. d(income) + d(remit); empty: the long-run terms' differences")] = ""
    constant: Annotated[bool, Widget("checkbox", label="Constant", help="a constant in the short run")] = True
    errors: Annotated[Literal["white", "ar1"], Widget("choice", label="Errors", help="white noise or AR(1)")] = "white"
    indicators: Annotated[str, Widget("text", label="Indicators",
                                      help="high-frequency series that measure y with error, separated by commas (empty: none)")] = ""
    conversion: Annotated[_CONVERSION, Widget("choice", advanced=True, label="Aggregation",
                                              help="how the annual values add up the quarters")] = "from the series' measure"
    name: str = "ecm"

    def to_call(self) -> Any:
        return make_call("mixedfreq:ecm", output=self.name, recorded_by=self.command_id, low=Ref(self.low),
                         high=Ref(self.high), formula=self.formula, short_run=self.short_run.strip() or None,
                         constant=bool(self.constant), errors=self.errors, indicators=_names(self.indicators),
                         conversion=None if self.conversion.startswith("from") else self.conversion)

    def validate(self, session: Session) -> list[str]:
        return _equation_problems(session, self.formula, self.low, self.high, self.indicators, self.short_run)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Mixed frequency/Annual-target factor model...", id="mixedfreq:dfm_dialog")
@dataclass(frozen=True)
class FitAnnualTargetDFM(Command):
    """Estimate quarterly (or monthly) GDP components that have only ever been measured annually, from the common
    factors of a panel of high-frequency indicators.

    Each component follows the factors plus its own AR(1) part; its periods add up to its annual values, and the
    components add up to the total in every period. The factors come from principal components of the standardised
    indicators (missing values filled iteratively), the components' loadings from maximum likelihood with the factors
    as states. Indicators should be stationary (growth rates, surveys). Experimental.
    """

    dialog_title: ClassVar[str] = "Annual-target dynamic factor model"
    maturity: ClassVar[str] = "experimental"
    topics: ClassVar[tuple[str, ...]] = ("mixed-frequency-regression",)
    example: ClassVar[str] = """
        from pymetrix_mixedfreq import AnnualTargetDFM, example_economy

        annual, quarterly, truth = example_economy(years=16, indicators=4)

        fit = AnnualTargetDFM(["cons", "inv", "gov"], ["x1", "x2", "x3", "x4"], total="gdp").fit(annual, quarterly)
        fit.summary(); fit.series; fit.draws(100)
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "the components' loadings, AR(1) and variances, their constants, the experimental note"),
        ("Series", "each component and the total by period; they add up to the annual values and to each other"),
        ("Standard deviations", "of each series given the data"),
        ("Loadings", "the indicators' loadings on the factors"))

    components: Annotated[str, Widget("text", label="Components", help="the annual series to disaggregate, separated by commas")]
    indicators: Annotated[str, Widget("text", label="Indicators", help="the high-frequency indicators, separated by commas")]
    low: Annotated[str, Widget("object", source="Dataset", label="Low-frequency data", help="the components' annual values")]
    high: Annotated[str, Widget("object", source="Dataset", label="High-frequency data", help="the indicators")] = "data"
    total: Annotated[str, Widget("text", label="Total", help="the annual series equal to the components' sum (empty: none)")] = ""
    factors: Annotated[int, Widget("number", min=1, max=10, label="Factors", help="the number of common factors")] = 1
    form: Annotated[Literal["differences", "levels"], Widget("choice", label="Form",
                                                             help="differences: the factors drive the components' "
                                                                  "changes (trending levels); levels: their levels")] = "differences"
    errors: Annotated[Literal["ar1", "white"], Widget("choice", label="Own part", help="each component's own part: AR(1) or white noise")] = "ar1"
    conversion: Annotated[_CONVERSION, Widget("choice", advanced=True, label="Aggregation",
                                              help="how the annual values add up the periods")] = "from the series' measure"
    name: str = "dfm"

    def to_call(self) -> Any:
        return make_call("mixedfreq:annual_target_dfm", output=self.name, recorded_by=self.command_id, low=Ref(self.low),
                         high=Ref(self.high), components=_names(self.components), indicators=_names(self.indicators),
                         total=self.total.strip() or None, factors=int(self.factors), form=self.form, errors=self.errors,
                         conversion=None if self.conversion.startswith("from") else self.conversion)

    def validate(self, session: Session) -> list[str]:
        lo, hi, problems = _pair(session, self.low, self.high)
        components, indicators = _names(self.components) or [], _names(self.indicators) or []
        if not components:
            problems.append("give the components to disaggregate, e.g. cons, inv, gov")
        if not indicators:
            problems.append("give the high-frequency indicators")
        if lo is not None:
            problems += _missing(lo, self.low, [*components, *([self.total.strip()] if self.total.strip() else [])])
        if hi is not None:
            problems += _missing(hi, self.high, indicators, "indicator")
        if indicators and int(self.factors) > len(indicators):
            problems.append(f"{int(self.factors)} factors from {len(indicators)} indicators: no more factors than indicators")
        return problems

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Mixed frequency/Multi-country BVAR...", id="mixedfreq:multicountry_dialog")
@dataclass(frozen=True)
class FitMultiCountryBVAR(Command):
    """A VAR for each country of a panel, the countries' slope coefficients drawn from a common normal distribution
    (an exchangeable prior): countries with short samples borrow strength from the others.

    The tightness lambda, how far a country may sit from the common mean, is estimated from the data (inverse-gamma
    prior) or held at a value; near zero gives one pooled VAR, a large value each country's own. Constants are not
    pooled. A reduced form: it identifies no structural shock. Experimental.
    """

    dialog_title: ClassVar[str] = "Multi-country Bayesian VAR"
    maturity: ClassVar[str] = "experimental"
    topics: ClassVar[tuple[str, ...]] = ("mixed-frequency-regression",)
    example: ClassVar[str] = """
        from pymetrix_mixedfreq import MultiCountryBVAR, example_countries

        panel = example_countries(countries=5, years=15)

        fit = MultiCountryBVAR(["gdp", "inflation"], lags=1, draws=300, burn=100).fit(panel)
        fit.summary(); fit.shrinkage(); fit.coefficients("C1")
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "lambda's posterior, the common mean of the slopes and each country's distance from it"),
        ("Common mean", "the common mean of the slope coefficients"),
        ("Persistence", "each country's sum of own lags beside the common mean's"),
        ("Distances", "each country's distance from the common mean, in the prior's scale"))

    variables: Annotated[str, Widget("text", label="Variables", help="the VAR's variables, separated by commas")]
    data: Annotated[str, Widget("object", source="Dataset", label="Panel", help="a panel by country and time")] = "data"
    lags: Annotated[int, Widget("number", min=1, max=12, label="Lags", help="lags of each variable")] = 1
    estimate: Annotated[bool, Widget("checkbox", label="Estimate the tightness", help="estimate lambda; off: hold it at the value below")] = True
    shrinkage: Annotated[float, Widget("number", min=1e-6, label="Tightness", help="lambda when held fixed", show_if=("estimate", (False,)))] = 0.1
    draws: Annotated[int, Widget("number", min=10, label="Draws", advanced=True, help="posterior draws kept")] = 1000
    burn: Annotated[int, Widget("number", min=0, label="Burn-in", advanced=True, help="draws discarded first")] = 500
    seed: Annotated[int, Widget("number", min=0, label="Seed", advanced=True, help="the random seed")] = 0
    name: str = "mcvar"

    def to_call(self) -> Any:
        return make_call("mixedfreq:multicountry_bvar", output=self.name, recorded_by=self.command_id, data=Ref(self.data),
                         variables=_names(self.variables), lags=int(self.lags),
                         shrinkage=None if self.estimate else float(self.shrinkage), draws=int(self.draws),
                         burn=int(self.burn), seed=int(self.seed))

    def validate(self, session: Session) -> list[str]:
        data, problems = _dataset(session, self.data, "panel")
        variables = _names(self.variables) or []
        if not variables:
            problems.append("give the VAR's variables, e.g. gdp, inflation")
        if data is not None:
            if not isinstance(data.frame.index, pd.MultiIndex):
                problems.append(f"{self.data} is not a panel: a multi-country VAR needs data by country and time")
            elif _frequency(data) is None:
                problems.append(f"{self.data}'s time is not periods (years, quarters or months)")
            problems += _missing(data, self.data, variables)
        return problems

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()
