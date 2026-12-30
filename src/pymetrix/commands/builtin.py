"""Built-in commands for the forms UI."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, fields, is_dataclass
from typing import Annotated, Any, ClassVar, Literal

from ..errors import DataError, SpecificationError
from ..data import Dataset
from ..estimation import ARMA, OLS, CLogLog, Equation, Logit, Poisson, Probit
from ..estimation.registry import MAIN_FORM_FIELDS, labels_of
from ..forms import build, parse_options
from ..plugins import installed, registry
from ..var import VAR, Cholesky, LongRun
from ..models import Model
from ..stats import available_tests
from .._api import complement
from .registry import Command, MigrationError, Widget, command, existing_series, migration, renamed_fields
from .session import Session
from .._positional import positional


# public as pymetrix.extension.dialog_names (provisional: may change in a minor version)
def _names(text: str) -> list[str]:
    """Names typed in a dialog, separated by commas: ``a, b`` -> ["a", "b"] (empty ones dropped)."""
    return [s.strip() for s in text.split(",") if s.strip()]


# public as pymetrix.extension.dialog_span (provisional: may change in a minor version)
def _span(start: str, end: str) -> tuple[str | None, str | None] | None:
    """An empty box means no limit on that side (None), not a period called ""."""
    return (start or None, end or None) if start or end else None


def _span_code(start: str, end: str) -> str:
    return f", span={_span(start, end)!r}" if start or end else ""


def _params_code(params: str) -> str:
    return f", params={_names(params)!r}" if _names(params) else ""


_MAIN_METHOD_FIELDS = MAIN_FORM_FIELDS  # set on the Estimate form, not in Method settings


def series_used(cmd: Any, session: Any = None) -> frozenset[str] | None:
    """The series of its dataset that a dialog step reads, from its formula and series fields, or as the step itself
    says from the session (``series_read``: a forecast, from its fit) (None: not known, so a change to any series of the
    dataset counts)."""
    from ..expr import ExpressionError, parse_expression

    declared = getattr(cmd, "series_read", None)
    if callable(declared):
        return declared(session) if session is not None else None
    if not hasattr(cmd, "data") or not any(hasattr(cmd, f) for f in ("formula", "variables", "variable")):
        return None
    used: set[str] = set()
    try:
        if getattr(cmd, "formula", ""):
            text = cmd.formula
            if "~" in text or "=" in text:
                used |= set(Equation(text, params=_names(getattr(cmd, "params", ""))).variables())
            else:
                used |= set(parse_expression(text).variables())
        for field_name in ("variables", "variable", "endog", "weights", "cluster"):
            used |= set(_names(str(getattr(cmd, field_name, "") or "")))
        for field_name in ("exog", "exog_coint", "instruments"):
            for expr in _names(str(getattr(cmd, field_name, "") or "")):
                used |= set(parse_expression(expr).variables())
        where = getattr(cmd, "where", "")
        if isinstance(where, str) and where.strip():  # a row condition: the series it reads choose the rows used
            from ..data.conditions import condition_names

            used |= condition_names(where.strip())
    except (ExpressionError, ValueError):
        return None
    return frozenset(used)


def forecast_series(fit: Any) -> frozenset[str] | None:
    """The series of its data a fit's forecast reads, where the kind of fit says: the regressors over the forecast
    periods, the lags that start a dynamic forecast and the actual values put beside it. None where not known, so a
    change to any series of the data counts.

    A single equation (OLS, IV and the like): the series of its equation, its fe() and C() groupings and its weights.
    One with ARMA errors or GARCH variance stays broad (a variance model's forecast is its own). A VAR or Bayesian VAR:
    its variables and the series of its exogenous terms. An ARIMA: its series and regressors; a Theta or STL model: its
    series. Other models (VECM, state space, exponential smoothing, nonlinear and learned models, subclasses that
    forecast in their own way) stay broad."""
    from ..arima import FittedSARIMA, FittedSTLForecast, FittedTheta
    from ..bvar import FittedBVAR
    from ..estimation.fitted import FittedEquation
    from ..expr import ExpressionError, parse_expression
    from ..var import FittedVAR

    kind = type(fit)
    if kind is FittedEquation:
        equation = fit.equation
        if equation.has_error_model:
            return None
        used = set(equation.variables()) | set(equation.fixed_effects) | set(equation.categoricals)
        weights = getattr(fit, "weights", None)
        return frozenset(used | ({weights} if isinstance(weights, str) and weights else set()))
    if kind in (FittedVAR, FittedBVAR):
        used = set(fit.variables)
        try:
            for text in fit.spec.exog:
                used |= set(parse_expression(text).variables())
        except ExpressionError:
            return None
        return frozenset(used)
    if kind is FittedSARIMA:
        return frozenset({fit.dependent, *fit.spec.exog})
    if kind in (FittedTheta, FittedSTLForecast):
        return frozenset({fit.dependent})
    return None


def _code(obj: Any) -> str:
    """Python that rebuilds a configuration dataclass, showing only non-default fields."""
    from ..estimation import Cluster

    if isinstance(obj, Cluster):
        return f"Cluster({', '.join(map(repr, obj.levels))})"
    shown = []
    for f in fields(obj):
        value = getattr(obj, f.name)
        default = f.default if f.default is not MISSING else (f.default_factory() if f.default_factory is not MISSING else MISSING)
        if value != default:
            if is_dataclass(value):
                text = _code(value)
            else:
                text = repr(list(value) if isinstance(value, tuple) else value)
            shown.append(f"{f.name}={text}")
    return f"{type(obj).__name__}({', '.join(shown)})"


class _LargeParquet:
    """The paths for which Load data shows its "Part of a large file" fields: Parquet files and folders larger than
    ``pymetrix.io.selection.LARGE`` (a ``show_if`` value list that is a test rather than a list)."""

    def __contains__(self, path: object) -> bool:
        from ..io.selection import is_large_parquet

        return isinstance(path, str) and bool(path) and "://" not in path and is_large_parquet(path)

    def __repr__(self) -> str:
        return "large Parquet files"


@positional()
@command(menu="File/Load data...")
@dataclass(frozen=True)
class LoadData(Command):
    """Read a data file into the workspace as a dataset.

    Parquet files written by PyMetrix carry their own axes and metadata. For CSV and Excel files, name the column of
    dates or periods (Time) and, for panels and cross-sections, the column identifying entities (Entity), and choose
    the frequency. A file with no dates, one row per period in order, is dated from its first period (Dates start
    at) at the frequency chosen, as R's ts(x, start = c(1990, 1), frequency = 4).

    The time column and frequency matter beyond labels: they fix what a lag such as ``x[-1]`` means, the defaults
    that follow the frequency (the HP smoothing parameter, band-pass cycle lengths) and the periods forecasts are
    dated in. Check the dataset's overview after loading: a frequency read wrongly, or a fiscal year
    taken for a calendar year, shifts every date without raising an error.

    Dates written like 03/04/2024 are read day first or month first as a date in the column with a day above 12
    shows; when every date reads both ways, choose Date order, or the load is refused. A row with no date, a CSV row
    with more fields than the header, and a header naming a column twice are refused, naming the row. Codes written
    with leading zeros (001, 01) are kept as text, as written.

    For a Parquet file larger than 100 MB, the dialog also offers Part of a large file: the columns to read, a row
    condition and a span of periods. pyarrow then reads only those columns, and skips the row groups the condition
    and span rule out; the dataset holds only the rows and columns selected, and projects keep that selection, not the
    whole file. Untick Keep a copy in the project to keep only the file's path and fingerprint instead.
    """
    maturity: ClassVar[str] = "stable"

    topics: ClassVar[tuple[str, ...]] = ("large-data",)

    path: Annotated[str, Widget("file", source="Data files (*.parquet *.csv *.xlsx *.xls);;All files (*)",
                                help="a Parquet, CSV or Excel file; PyMetrix's Parquet files keep their axes and metadata")]
    time: Annotated[str, Widget("column", depends_on="path", help="column of dates or periods (not needed for our Parquet files)")] = ""
    entity: Annotated[str, Widget("column", depends_on="path", help="column identifying countries, firms, households... (panels, cross-sections)")] = ""
    freq: Annotated[Literal["", "Y", "Y-JUN", "Y-MAR", "Y-SEP", "Q", "M", "W", "D"],
                    Widget("choice", help="period frequency of the time column; Y-JUN, Y-MAR, Y-SEP = fiscal years from "
                                          "July, April, October")] = ""
    fiscal_label: Annotated[Literal["end", "start"],
                            Widget("choice", label="Fiscal years named by", show_if=("freq", ("Y-JUN", "Y-MAR", "Y-SEP")),
                                   help="for a time column of plain years (2023): end = the fiscal year ending in it (as "
                                        "pandas names them), start = the one starting in it (as the IMF's WEO names "
                                        "India's; check the source's notes); labels such as 2022-23 say both years")] = "end"
    date_order: Annotated[Literal["", "day/month/year", "month/day/year"],
                          Widget("choice", label="Date order",
                                 help="for dates written like 03/04/2024 (3 April or March 4): needed when every date in "
                                      "the column reads both ways; empty = settled by a day above 12, or refused")] = ""
    name: str = "data"
    columns: Annotated[str, Widget("column", depends_on="path", multiple=True, show_if=("path", _LargeParquet()),
                                   group="Part of a large file", label="Columns",
                                   help="the series to read (none ticked: all); the time and entity columns are always read")] = ""
    where: Annotated[str, Widget("text", show_if=("path", _LargeParquet()), group="Part of a large file", label="Rows where",
                                 help="read only these rows, e.g. country in ['DEU', 'FRA'] and year >= 2000; row groups "
                                      "the condition rules out are not read")] = ""
    start: Annotated[str, Widget("text", show_if=("path", _LargeParquet()), group="Part of a large file", label="From",
                                 help="the first period to read, e.g. 2000Q1 (empty: from the start)")] = ""
    end: Annotated[str, Widget("text", show_if=("path", _LargeParquet()), group="Part of a large file", label="To",
                               help="the last period to read, included (empty: to the end)")] = ""
    embed: Annotated[bool, Widget("checkbox", show_if=("path", _LargeParquet()), group="Part of a large file",
                                  label="Keep a copy in the project",
                                  help="off: the project keeps the file's path and fingerprint, reads it again on "
                                       "opening, and refuses if it has changed")] = True
    first_period: Annotated[str, Widget("text", help="a file with no dates: its first row's period, e.g. 1990Q1, with the "
                                                    "frequency above; the rows follow one period each; empty = the file's own dates")] = ""

    def _parquet(self) -> bool:
        from pathlib import Path

        from ..models.source_files import outside_reads_refused

        if self.path.lower().endswith(".parquet") or "://" in self.path:
            return self.path.lower().endswith(".parquet")
        if outside_reads_refused():  # opening a project that is not trusted: told from the name (a folder has no suffix)
            return not Path(self.path).suffix
        return Path(self.path).is_dir()

    def _kw(self) -> dict[str, Any]:
        kw: dict[str, Any] = {k: v for k, v in (("time", self.time), ("entity", self.entity), ("freq", self.freq)) if v}
        if self.date_order and not self._parquet():  # the rule goes in the recorded call: dayfirst=True or False
            kw["dayfirst"] = self.date_order == "day/month/year"
        if self.fiscal_label == "start" and self.freq in ("Y-JUN", "Y-MAR", "Y-SEP") and self.time and not self._parquet():
            kw["fiscal_label"] = "start"
        if self._parquet():  # the selection fields are offered for Parquet only; for other files they stay unused
            if _names(self.columns):
                kw["columns"] = _names(self.columns)
            if self.where.strip():
                kw["where"] = self.where.strip()
            if _span(self.start, self.end):
                kw["span"] = _span(self.start, self.end)
            if not self.embed:
                kw["embed"] = False
        if self.first_period:  # a file with no dates: dated from this period on (Dataset.read's start=)
            kw["start"] = self.first_period
        return kw

    def validate(self, session: Session) -> list[str]:
        if self._parquet() and self.where.strip():
            from ..data.conditions import ConditionError, check_condition

            try:
                check_condition(self.where.strip())
            except ConditionError as exc:
                return [str(exc)]
        if not self.first_period:
            return []
        if self.time or self.entity:
            return ["Dates start at is for a file with no time column: leave Time and Entity empty, or it empty"]
        if not self.freq:
            return ["choose the frequency of the periods that Dates start at begins"]
        if not self.path.lower().endswith((".csv", ".xlsx", ".xls")):
            return ["Dates start at is for CSV and Excel files; PyMetrix's Parquet files keep their own dates"]
        from ..data.dataset import first_period

        try:
            first_period(self.first_period, self.freq)
        except DataError as exc:
            return [str(exc)]
        return []

    def to_call(self) -> Any:
        from ..calls import make_call

        return make_call("pymetrix:dataset.read", output=self.name, recorded_by=self.command_id, source=self.path, **self._kw())

    def run(self, session: Session) -> Dataset:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional(1)
@command(menu="File/Load example data...")
@dataclass(frozen=True)
class LoadExample(Command):
    """Load an example dataset installed with PyMetrix, such as the simulated quarterly economy used in the course labs.

    Each example suits particular methods: ``sample_macro`` and ``sample_monthly`` for time series, VARs and
    nowcasting; ``mroz``, ``card``, ``randhie`` and ``anes96`` for limited-dependent-variable and IV models;
    ``wage_panel``, ``grunfeld`` and ``jobtraining`` for panels. The simulated ``policy_panel``, ``rd_sample`` and
    ``synth_panel`` have known true effects (2.0, 1.5 and -3.0), so you can check that an estimator recovers them.
    Plugins can add examples of their own; the dataset's notes say where real data come from.
    """
    maturity: ClassVar[str] = "stable"

    topics: ClassVar[tuple[str, ...]] = ()

    dataset: Annotated[str, Widget("dataset", help="sample_macro (a quarterly economy), or a cross-section or panel "
                                                   "example; the simulated ones have known effects")] = "sample_macro"
    name: str = "data"

    def to_call(self) -> Any:
        from ..calls import make_call

        return make_call("pymetrix:dataset.example", output=self.name, recorded_by=self.command_id, name=self.dataset)

    def run(self, session: Session) -> Dataset:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="File/New dataset...")
@dataclass(frozen=True)
class NewDataset(Command):
    """Make an empty time series dataset: every period of a frequency from a first to a last period, with no series
    yet (EViews' wfcreate). Add series to it with Data > Calculate series, or type them in with the spreadsheet.

    Use it for a scenario, a calendar of future periods, or data built from formulas. Calculate series fills a series
    over every period, or only over a sample (its Within fields), as EViews' smpl does before y = ...; the other
    periods are missing in a new series.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("samples",)

    freq: Annotated[Literal["Q", "M", "Y", "Y-JUN", "Y-MAR", "Y-SEP", "W", "D"],
                    Widget("choice", help="the frequency: quarters, months, years, fiscal years from July, April or "
                                          "October, weeks or days")] = "Q"
    start: Annotated[str, Widget("period", help="the first period, e.g. 1990Q1, 1990-01 or 1990")] = ""
    end: Annotated[str, Widget("period", help="the last period, included, e.g. 2030Q4")] = ""
    name: str = "data"

    def validate(self, session: Session) -> list[str]:
        if not self.name.isidentifier():
            return [f"{self.name!r} is not a valid name"]
        if not self.start or not self.end:
            return ["give the first and last periods"]
        try:
            Dataset.empty(self.freq, self.start, self.end)
        except DataError as exc:
            return [str(exc)]
        return []

    def to_call(self) -> Any:
        from ..calls import make_call

        return make_call("pymetrix:dataset.empty", output=self.name, recorded_by=self.command_id, freq=self.freq,
                         start=self.start, end=self.end)

    def run(self, session: Session) -> Dataset:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="File/Open result...")
@dataclass(frozen=True)
class OpenResult(Command):
    """Open a result saved to a file (File → Save result…, or ``save_result`` in code): its tables, figures, summary
    and provenance as they were saved. It can be read and copied, not estimated again. Projects keep a copy of the file.

    The provenance records how the result was produced: the data and their vintages, the sample, the settings and the
    package version. When a re-run gives different numbers, compare the provenance first: a revised data vintage or a
    different sample is the usual reason.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ()

    path: Annotated[str, Widget("file", source="pymetrix results (*.pymxr);;All files (*)",
                                help="a .pymxr file written by File > Save result... or save_result in code")]
    name: str = "result"

    def run(self, session: Session) -> Any:
        from pathlib import Path

        from ..saved import result_from_bytes

        from ..models.source_files import refuse_outside_read

        blob = session.opened.get(self.path)  # a project's copy, when it was opened from one
        if blob is None:
            refuse_outside_read(Path(self.path))  # opening a project that is not trusted: the file is not read
            blob = Path(self.path).read_bytes()
        result = result_from_bytes(blob, source=self.path, name=Path(self.path).stem)
        session.opened[self.path] = blob
        session.objects[self.name] = result
        return result

    def to_code(self) -> str:
        return f"{self.name} = load_result({self.path!r})"


@positional()
@command(menu="Data/Add results to dataset...")
@dataclass(frozen=True)
class AddToDataset(Command):
    """Add residuals, fitted values, volatilities, forecast columns, components, factor scores or a rolling fit's
    coefficient paths to a dataset as new series.

    Choose the source object and the item to add. The dataset is replaced by an extended copy; give the new series a
    name or accept source_item. A rolling or recursive fit's coefficients (coef:) and standard errors (se:) are dated
    by each window's last period; a dated OccBin path's series (path:, with and without the constraints) by the
    periods from its start.
    """
    maturity: ClassVar[str] = "beta"

    source: Annotated[str, Widget("object", source="FittedEquation,FittedVAR,FittedVECM,FittedStateSpace,FittedPCA,FittedFactorModel,Partitions,RollingFit,OccBinPath,Dataset",
                                  help="a fit, a forecast, principal components, a factor analysis, financial conditions indices, a rolling fit, a dated OccBin path, or another dataset")]
    item: Annotated[str, Widget("item", depends_on="source", help="residuals, fitted values, volatility, or a column")]
    data: Annotated[str, Widget("object", source="Dataset", help="the dataset to add the series to (it is replaced by the extended one)")] = "data"
    series_name: Annotated[str, Widget("text", help="name of the new series; empty = the source's name and the item's")] = ""
    replace: Annotated[bool, Widget("checkbox", help="replace a series of the same name, if there is one")] = False

    schema_version: ClassVar[int] = 2  # 2: replace (schema-1 steps replaced silently)

    def _name(self) -> str:
        kind, _, key = self.item.partition(":")
        return self.series_name or (f"{self.source}_{key}" if kind in ("extra", "column") else f"{self.source}_{self.item.replace(':', '_')}")

    def validate(self, session: Session) -> list[str]:
        from .session import result_items

        if self.source not in session.objects or self.data not in session.objects:
            return ["choose a source object and a dataset"]
        if self.item not in result_items(session[self.source]):
            return [f"{self.item!r} is not available from {self.source!r}"]
        if not self._name().isidentifier():
            return [f"{self._name()!r} is not a valid series name"]
        return existing_series(session, self.data, [self._name()], self.replace)

    def run(self, session: Session) -> Any:
        from .session import result_series

        series = result_series(session[self.source], self.item)
        result = session[self.data].with_series(**{self._name(): series})
        session.objects[self.data] = result
        return result

    def to_code(self) -> str:
        from .session import result_code

        return f"{self.data} = {self.data}.with_series({self._name()}={result_code(self.source, self.item)})"


@positional()
@command(menu="Model/Define equation...")
@dataclass(frozen=True)
class DefineEquation(Command):
    """Define an equation or identity without estimating it, for use in a model.

    Write `~` for a stochastic equation and `=` for an identity. Lags are written `x[-1]`. For an explicit
    (nonlinear) form, name every parameter under Params.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ('model-solution',)

    formula: Annotated[str, Widget("formula", help="e.g. c ~ y + c[-1]   (use = for identities)")]
    params: Annotated[str, Widget("text", help="comma-separated parameter names; empty for the linear form")] = ""
    name: str = "eq"
    label: Annotated[str, Widget("text", advanced=True, help="the equation's name in a model, e.g. IS; empty = none")] = ""
    starts: Annotated[str, Widget("text", advanced=True, help="the parameters' starting values, e.g. rho=0.5, beta=0.9")] = ""
    bounds: Annotated[str, Widget("text", advanced=True, help="the parameters' bounds, e.g. rho=(0, 1); beta=(0, 0.999)")] = ""
    priors: Annotated[str, Widget("text", advanced=True,
                                  help="priors for estimation in a model, e.g. rho=Beta(0.8, 0.1): mean and standard deviation")] = ""

    def validate(self, session: Session) -> list[str]:
        try:
            self._equation()
        except (ValueError, SpecificationError) as exc:
            return [str(exc)]
        return []

    def _equation(self) -> Equation:
        from ..metadata import Param

        names, starts, bounds = _names(self.params), _calibration(self.starts), _bounds(self.bounds)
        unknown = sorted((set(starts) | set(bounds)) - set(names))
        if unknown:
            raise SpecificationError(f"starting values and bounds are for the parameters named under Params, not {', '.join(unknown)}")
        params = [Param(n, **({"start": starts[n]} if n in starts else {}), **({"bounds": bounds[n]} if n in bounds else {}))
                  if n in starts or n in bounds else n for n in names]
        options: dict[str, Any] = {"name": self.label.strip()} if self.label.strip() else {}
        if self.priors.strip():
            options["priors"] = _priors(self.priors)
        return Equation(self.formula, params=params, **options)

    def to_call(self) -> Any:
        from ..calls import VALUE, make_call

        return make_call(VALUE, output=self.name, recorded_by=self.command_id, value=self._equation())

    def run(self, session: Session) -> Equation:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


_FAMILIES = {"logit": Logit, "probit": Probit, "poisson": Poisson, "cloglog": CLogLog}
_LIMITED_FAMILIES = ("negative binomial", "negative binomial nb1", "negative binomial nbp", "zero-inflated poisson",
                     "poisson fixed effects", "poisson random effects",
                     "negative binomial fixed effects", "negative binomial random effects",
                     "ordered logit", "ordered probit", "multinomial logit", "tobit", "ordered cloglog")


def _kind(*kinds: str):
    """Labels of the registered methods of these kinds, looked up when the form is shown."""
    return lambda: tuple(label for kind in kinds for label in labels_of(kind))


def _with_variance() -> list[str]:
    return registry("variances").labels()


def _message(exc: Exception) -> str:
    return str(exc.args[0]) if exc.args else str(exc)


@positional()
@command(menu="Estimate/Equation...")
@dataclass(frozen=True)
class FitEquation(Command):
    """Estimate a single equation by least squares, instrumental variables or maximum likelihood.

    Write the equation with `~`, e.g. `dlog(c) ~ dlog(y) + c[-1]`; a constant is included unless you write `- 1`.
    Lags are `x[-1]`; `fe(id)` adds fixed effects and `C(region)` categorical dummies. `seasonal()` adds seasonal
    dummies (one per quarter or month, less one with a constant: `seasonal[Q2]` ...), and `C(quarter)` or `C(month)`
    takes the quarter or month from the dates. For a nonlinear equation write its explicit form and list its
    parameters under Params.

    Choose the Method, then its settings below it. Instrumental-variable methods ask for the endogenous regressors
    and the excluded instruments. Maximum likelihood (ML) covers logit, probit and Poisson families, ARMA errors and
    GARCH-type variance models; the variance model's own settings appear under Variance settings. Bayes takes AR and
    MA orders too, sampling the errors' partial autocorrelations by MCMC on the exact likelihood. Covariance sets
    how standard errors are computed; the sample is limited by Start and End.
    """

    maturity: ClassVar[str] = "stable"
    example: ClassVar[str] = """
        from pymetrix import OLS, Dataset, Equation

        data = Dataset.example("sample_macro")
        eq = Equation("dlog(c) ~ dlog(y) + dlog(c)[-1]")   # a constant is included
        fit = eq.fit(data)                                 # least squares, the dialog's default method
        print(fit.summary())       # coefficients, standard errors, t and p-values; R-squared, criteria, Durbin-Watson
        robust = eq.fit(data, method=OLS(cov="hac"))       # the same estimates, Newey-West (HAC) standard errors
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", ("coefficients with standard errors (as Covariance chose), t and p-values; the notes give the "
                     "method, sample, R-squared, criteria and Durbin-Watson")),
        ("Statistics", ("fit.stats: r2, se_regression, aic, bic, hq and the rest; the criteria are totals, not divided "
                        "by n as in EViews")),
        ("Diagnostics", ("Breusch-Godfrey, Breusch-Pagan, Jarque-Bera and RESET on the residuals: a small p-value "
                         "rejects the null in the last column")),
        ("Correlogram", ("for time series, the residuals' AC, PAC and Ljung-Box Q by lag; small p-values mean serial "
                         "correlation remains")),
        ("Graph, Residuals, Q-Q plot", ("actual and fitted with the residuals, the residual series, and the residuals "
                                        "against the normal distribution")),
        ("Other methods", ("IV, GMM, ML and the rest add their own statistics and tests (and logit, probit and counts a "
                           "Marginal effects tab): see the chosen method's page")),
    )

    topics: ClassVar[tuple[str, ...]] = ('least-squares', 'instrumental-variables', 'maximum-likelihood', 'garch')
    schema_version: ClassVar[int] = 2  # 2: hac_lags empty = automatic, 0 = no lags (0 was automatic)

    formula: Annotated[str, Widget("formula")]
    params: Annotated[str, Widget("text")] = ""
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    method: Annotated[str, Widget("extension", source="methods", help="estimation methods whose libraries are installed")] = "OLS"
    family: Annotated[Literal["gaussian", "logit", "probit", "poisson", "negative binomial", "negative binomial nb1",
                              "negative binomial nbp", "zero-inflated poisson", "ordered logit", "ordered probit",
                              "multinomial logit", "tobit", "cloglog", "ordered cloglog", "poisson fixed effects",
                              "poisson random effects", "negative binomial fixed effects",
                              "negative binomial random effects"], Widget("choice", show_if=("method", _kind("ml", "bayes")),
                      help="logit, probit, complementary log-log for 0/1 outcomes; poisson, negative binomial, zero-inflated for counts "
                           "(and Poisson or negative binomial with fixed or random effects on a panel); ordered, "
                           "multinomial for choices; tobit if censored")] = "gaussian"
    censor_left: Annotated[str, Widget("text", show_if=("family", ("tobit",)), help="the lower limit (empty: none)")] = "0"
    censor_right: Annotated[str, Widget("text", show_if=("family", ("tobit",)), help="the upper limit (empty: none)")] = ""
    inflate: Annotated[str, Widget("text", show_if=("family", ("zero-inflated poisson",)),
                                   help="regressors of the probability of a structural zero, e.g. age + kids (empty: a constant)")] = ""
    endog: Annotated[str, Widget("series", depends_on="data", multiple=True, show_if=("method", _kind("iv")), group="Instrumental variables")] = ""
    instruments: Annotated[str, Widget("text", show_if=("method", _kind("iv")), group="Instrumental variables")] = ""
    ar: Annotated[str, Widget("text", help="AR order, e.g. 2, or lags 1, 4 (Bayes: an order)", show_if=("method", _kind("ml", "bayes")),
                              group="Error model")] = ""
    ma: Annotated[str, Widget("text", help="MA order, e.g. 1, or lags 1, 4; overlapping observations (h-step changes) "
                                           "give MA(h-1) errors", show_if=("method", _kind("ml", "bayes")), group="Error model")] = ""
    variance: Annotated[str, Widget("extension", source="variances", show_if=("method", _kind("ml")), group="Error model",
                                    help="conditional variance: constant, or a GARCH-type model")] = "constant"
    dist: Annotated[Literal["normal", "t", "skewt", "ged"], Widget("choice", show_if=("variance", _with_variance), group="Error model")] = "normal"
    variance_settings: Annotated[str, Widget("options", depends_on="variance", source="variances", exclude=("dist",),
                                             show_if=("variance", _with_variance), group="Variance settings")] = ""
    cov: Annotated[Literal["classic", "white", "hc0", "hc2", "hc3", "hc4", "hc5", "hac", "cluster"], Widget("choice", group="Sample and covariance",
                   help="white is HC1, as Stata's vce(robust); HC3 is R's vcovHC default; HC2 to HC5 for OLS only, HC0 "
                        "for OLS and IV")] = "classic"
    cluster: Annotated[str, Widget("series", depends_on="data", multiple=True, show_if=("cov", ("cluster",)), group="Sample and covariance",
                                   help="one or two grouping series or axes")] = ""
    start: Annotated[str, Widget("period", group="Sample and covariance")] = ""
    end: Annotated[str, Widget("period", group="Sample and covariance")] = ""
    name: str = "fit"
    method_settings: Annotated[str, Widget("options", depends_on="method", source="methods", exclude=_MAIN_METHOD_FIELDS,
                                           group="Method settings")] = ""
    # advanced
    hac_lags: Annotated[int | None, Widget("number", min=0, max=100, advanced=True, group="Covariance", show_if=("cov", ("hac",)),
                                           help="Newey-West truncation lag; empty = automatic, 4(n/100)^(2/9); 0 = none "
                                                "(White's errors); more for persistent errors")] = None
    hac_correction: Annotated[bool, Widget("checkbox", advanced=True, group="Covariance", show_if=("cov", ("hac",)),
                                           help="multiply HAC by n / (n - k), as EViews and Stata's newey; untick for "
                                                "statsmodels' default")] = True
    weights: Annotated[str, Widget("series", depends_on="data", advanced=True, group="Sample",
                                   help="weighted least squares: weights proportional to 1 / error variance; empty = none "
                                        "(for logit, probit and the other ML families, see Weight kind)")] = ""
    weight_kind: Annotated[Literal["sampling", "frequency"], Widget("choice", advanced=True, group="Sample",
                           show_if=("method", _kind("ml")),
                           help="ML families with weights: sampling, inverse probabilities of selection (AIC, BIC and "
                                "the LR test are not reported); frequency, each row stands for w identical observations")] = "sampling"
    missing: Annotated[Literal["drop", "raise"], Widget("choice", advanced=True, group="Sample")] = "drop"
    where: Annotated[str, Widget("text", advanced=True, group="Sample",
                                 help="a condition on the rows, e.g. recession == 0 or year >= 1990; empty = all rows")] = ""

    def validate(self, session: Session) -> list[str]:
        errors = [] if self.data in session.objects else [f"no dataset named {self.data!r}"]
        entry = registry("methods").find(self.method)
        if entry is None:
            return errors + [f"unknown method {self.method!r}"]
        if not entry.available:
            errors.append(f"{self.method}: {entry.problem}")
        try:
            variance = self._variance()
        except (KeyError, TypeError, ValueError) as exc:
            return errors + [_message(exc)]
        error_model = self._errors() is not None or variance is not None
        if entry.kind == "bayes":  # its own limits: four families, no error models, uncertainty from the posterior
            if self.family not in ("gaussian", "logit", "probit", "poisson"):
                errors.append(f"Bayes estimates gaussian, logit, probit and poisson equations, not {self.family}")
            if variance is not None:
                errors.append("Bayes does not take a GARCH variance: choose method ML (ARMA errors it takes)")
            elif error_model and self.family != "gaussian":
                errors.append("Bayes takes ARMA errors on gaussian equations only")
            if self.cov != "classic":
                errors.append("Bayes gives the posterior's uncertainty: leave Standard errors conventional")
            if self.weight_kind != "sampling":
                errors.append("Weight kind is for ML methods: Bayes multiplies each row's likelihood by its weight")
            try:
                self._method()
            except (ValueError, SpecificationError) as exc:
                errors.append(f"priors: {_message(exc)}")
            return errors
        ml = entry.kind == "ml"
        if entry.kind == "robust" and self.cov != "classic":
            errors.append(f"{self.method} gives Huber's H1 standard errors: leave Standard errors conventional")
        if entry.kind == "iv" and not (_names(self.endog) and _names(self.instruments)):
            errors.append(f"{self.method} needs endogenous regressors and instruments")
        if self.cov in ("hc0", "hc2", "hc3", "hc4", "hc5") and self.method not in (("OLS", "IV") if self.cov == "hc0" else ("OLS",)):
            errors.append(f"{self.cov.upper()} standard errors are for " + ("OLS and IV" if self.cov == "hc0" else "OLS")
                          + ": choose White (HC1) for other methods")
        if self.cov == "cluster" and not 1 <= len(_names(self.cluster)) <= 2:
            errors.append("choose one or two cluster variables")
        if self.family != "gaussian" and not ml:
            errors.append(f"family {self.family} needs a maximum-likelihood method")
        if error_model and not ml:
            errors.append("ARMA errors and GARCH variance are estimated by maximum likelihood: choose method ML")
        if ml and self.family == "gaussian" and not error_model:
            errors.append(f"{self.method} needs family logit, probit or poisson, ARMA errors or GARCH variance; use OLS otherwise")
        if self.weight_kind != "sampling" and not ml:
            errors.append(f"{self.method}'s weights are relative inverse variances: Weight kind is for ML families")
        if self.dist != "normal" and variance is None:
            errors.append(f"{self.dist} errors are available with a volatility model")
        if variance is not None:
            v_entry = registry("variances").get(self.variance)
            missing = [lib for lib in getattr(variance, "libraries", v_entry.requires) if not installed(lib)]
            if missing:
                errors.append(f"{self.variance} with {self.dist} errors uses {', '.join(missing)}: {v_entry.install_hint}")
        return errors

    def _errors(self) -> ARMA | None:
        def lags(text: str) -> Any:
            values = [int(s) for s in _names(text)]
            return values[0] if len(values) == 1 else values

        if not (_names(self.ar) or _names(self.ma)):
            return None
        return ARMA(ar=lags(self.ar) if _names(self.ar) else 0, ma=lags(self.ma) if _names(self.ma) else 0)

    def _variance(self) -> Any:
        if self.variance == "constant":
            return None
        return build(registry("variances").get(self.variance), self.variance_settings, dist=self.dist)

    def _method(self) -> Any:
        """The chosen method's object: main-form settings plus its own settings sub-form."""
        from ..estimation import Cluster

        entry = registry("methods").get(self.method)
        _, kw = parse_options(self.method_settings)
        if "start" in kw and "start_params" not in kw:  # the starting values' name in steps saved before P1
            kw["start_params"] = kw.pop("start")
        if isinstance(kw.get("start_params"), str):  # NLS starting values typed as "b0=0.5, b1=0.1"
            kw["start_params"] = {k: float(v) for k, v in parse_options(kw["start_params"])[1].items()} or None
        main: dict[str, Any] = {"endog": _names(self.endog), "instruments": _names(self.instruments),
                                "cov": Cluster(*_names(self.cluster)) if self.cov == "cluster" else self.cov}
        if self.hac_lags is not None:  # empty: the method's automatic lag; 0 is a choice (no autocovariances)
            main["hac_lags"] = int(self.hac_lags)
        if not self.hac_correction:
            main["hac_correction"] = False
        if self.weight_kind != "sampling":  # the default left out, so a step's recorded method reads as before
            main["weight_kind"] = self.weight_kind
        names = {f.name for f in fields(entry.obj)}
        return entry.build(**{**{k: v for k, v in main.items() if k in names}, **kw})

    def _fit_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {}
        if self.weights:
            options["weights"] = self.weights
        if self.missing != "drop":
            options["missing"] = self.missing
        if self.where.strip():
            options["where"] = self.where.strip()
        return options

    def _family(self) -> Any:
        from ..estimation import Multinomial, NegativeBinomial, OrderedCLogLog, OrderedLogit, OrderedProbit, Tobit, ZeroInflatedPoisson

        if self.family in _FAMILIES:
            return _FAMILIES[self.family]()
        if self.family == "tobit":
            def limit(text: str) -> float | None:
                try:
                    return float(text) if text.strip() else None
                except ValueError:
                    raise SpecificationError(f"the Tobit limit {text!r} is not a number") from None

            return Tobit(left=limit(self.censor_left), right=limit(self.censor_right))
        if self.family in ("poisson fixed effects", "poisson random effects"):
            from ..estimation import PanelPoisson

            return PanelPoisson(effects=self.family.split()[1])
        if self.family in ("negative binomial fixed effects", "negative binomial random effects"):
            from ..estimation import PanelNegativeBinomial

            return PanelNegativeBinomial(effects=self.family.split()[2])
        if self.family.startswith("negative binomial"):  # "negative binomial" is NB2; " nb1" and " nbp" the others
            return NegativeBinomial(form=self.family.removeprefix("negative binomial").strip() or "nb2")
        return {"ordered logit": OrderedLogit, "ordered probit": OrderedProbit,
                "multinomial logit": Multinomial, "ordered cloglog": OrderedCLogLog}.get(self.family, lambda: ZeroInflatedPoisson(inflate=self.inflate.strip()) if
                                                      self.family == "zero-inflated poisson" else None)()

    def _equation(self) -> tuple[Equation, str]:
        family = self._family()
        options = {"family": family, "errors": self._errors(), "variance": self._variance()}
        options = {k: v for k, v in options.items() if v is not None}
        eq = Equation(self.formula, params=_names(self.params), **options)
        code = f"Equation({self.formula!r}{_params_code(self.params)}" + "".join(f", {k}={_code(v)}" for k, v in options.items()) + ")"
        return eq, code

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:equation.fit", self._equation()[0], output=self.name, recorded_by=self.command_id,
                         data=Ref(self.data), span=_span(self.start, self.end), method=self._method(), **self._fit_options())

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Estimate/Bootstrap intervals...")
@dataclass(frozen=True)
class BootstrapIntervals(Command):
    """Bootstrap intervals and standard errors for an equation's coefficients, beside its own (analytic) ones.

    Each draw makes a new sample and estimates the equation again, with the same standard errors. Pairs draws whole
    observations (the dependent variable with its regressors): valid under heteroskedasticity, and with a block
    length, blocks of consecutive periods for time series. Residual keeps the regressors and draws the residuals
    with replacement: for independent errors with a constant variance. Wild keeps the regressors and multiplies each
    residual by a random sign (Rademacher) or Mammen's weight: for heteroskedasticity of unknown form, and often the
    most accurate in small samples. Block draws blocks of consecutive residuals: for errors that are correlated over
    time.

    The table gives each coefficient's estimate, its standard error and the bootstrap one (the draws' standard
    deviation), and three intervals: percentile (the draws' quantiles), Hall's (the quantiles reflected about the
    estimate, which corrects a shifted distribution) and bootstrap-t (from each draw's t statistic, usually the most
    accurate). When they disagree much with the analytic interval, the normal approximation behind it is doubtful.
    For linear least squares without weights, restrictions, absorbed fixed effects or clustered errors.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import OLS, Bootstrap, Dataset, Equation

        data = Dataset.example("sample_macro")
        fit = Equation("c ~ y").fit(data, method=OLS(cov="white"))
        print(fit.bootstrap("wild", draws=999))                       # bootstrap se, percentile, Hall and bootstrap-t intervals
        print(fit.bootstrap(Bootstrap("pairs", block_length=8)).bootstrap)   # blocks of 8 periods; the report
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Bootstrap intervals", ("each coefficient: the estimate, its standard error, the bootstrap standard error, and "
                                 "percentile, Hall's and bootstrap-t intervals")),
        ("Bootstrap", "how the draws were made: the kind, draws requested and used, failures, the seed"),
    )
    topics: ClassVar[tuple[str, ...]] = ("bootstrap-bands", "least-squares")

    fit: Annotated[str, Widget("object", source="FittedEquation", help="an equation estimated by least squares (OLS)")]
    bootstrap_kind: Annotated[Literal["pairs", "residual", "wild", "block"],
                              Widget("choice", help="pairs (observations, robust to heteroskedasticity), residual (iid errors), "
                                                    "wild (heteroskedastic errors) or block (errors correlated over time)")] = "pairs"
    draws: Annotated[int, Widget("number", min=1, max=100_000, step=100, help="bootstrap draws")] = 999
    coverage: Annotated[float, Widget("number", min=0.5, max=0.999, step=0.01, help="the intervals' coverage, e.g. 0.95")] = 0.95
    name: str = "boot"
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, group="Bootstrap", help="random seed for the bootstrap")] = 0
    block_length: Annotated[int, Widget("number", min=0, max=400, advanced=True, group="Bootstrap",
                                        show_if=("bootstrap_kind", ("block", "pairs")),
                                        help="block: periods in a block (0 = automatic, 5.03 T^(1/4)); pairs: blocks of periods (0 = single observations)")] = 0
    block_type: Annotated[Literal["moving", "stationary"], Widget("choice", advanced=True, group="Bootstrap",
                                                                  show_if=("bootstrap_kind", ("block", "pairs")),
                                                                  help="moving blocks of a fixed length, or stationary blocks of random length")] = "moving"
    wild_dist: Annotated[Literal["rademacher", "mammen", "normal"], Widget("choice", advanced=True, group="Bootstrap",
                                                                           show_if=("bootstrap_kind", ("wild",)),
                                                                           help="wild bootstrap: the multipliers, Rademacher (plus or minus one), Mammen's or normal")] = "rademacher"

    def _setting(self) -> Any:
        """The kind's name, or a ``Bootstrap(...)`` when a field of the Bootstrap group is changed."""
        from ..bootstrap import Bootstrap

        setting = Bootstrap(self.bootstrap_kind, block_length=self.block_length or None, wild_dist=self.wild_dist,
                            block_type=self.block_type)
        return self.bootstrap_kind if setting == Bootstrap(self.bootstrap_kind) else setting

    def validate(self, session: Session) -> list[str]:
        if self.fit not in session.objects:
            return [f"no result named {self.fit!r}"]
        from ..bootstrap import equation_regression

        try:
            equation_regression(session.objects[self.fit])
        except (SpecificationError, AttributeError) as exc:
            return [str(exc)]
        return []

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:fitted_equation.bootstrap", Ref(self.fit), output=self.name, recorded_by=self.command_id,
                         kind=self._setting(),
                         draws=self.draws, seed=self.seed, alpha=round(1 - self.coverage, 6))

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Test/Correlogram...")
@dataclass(frozen=True)
class Correlogram(Command):
    """Autocorrelations, partial autocorrelations and Q-statistics of a series or of residuals.

    Choose a dataset and series, or a fitted equation to examine its residuals. Tick Squared to look for volatility
    clustering.

    Each Q-statistic (Ljung-Box) tests that all autocorrelations up to its lag are zero; a small p-value means
    serial correlation remains. For residuals of an equation with ARMA terms, the p-values take those terms off the
    degrees of freedom; after ARMA or GARCH the residuals are standardised. The band in the notes (1.96/sqrt(T))
    is a guide for single lags only: among 20 lags one may fall outside by chance. Autocorrelations that die out
    very slowly suggest a unit root (Test > Run test); a partial autocorrelation that cuts off after p lags suggests
    an AR(p). With Squared, significant Q-statistics point to ARCH effects.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, Equation

        data = Dataset.example("sample_macro").derive(dly="dlog(y)")
        data.correlogram("dly", lags=12)           # AC, PAC, the Ljung-Box Q and its p-value at each lag
        fit = Equation("dlog(c) ~ dlog(y)").fit(data)
        fit.correlogram(lags=12)                   # of the residuals: small p-values mean serial correlation remains
        fit.correlogram(lags=12, squared=True)     # of the squared residuals, for ARCH effects
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("AC, PAC", ("the autocorrelation and partial autocorrelation at each lag; compare each with the band in the "
                     "notes, 1.96/sqrt(T)")),
        ("Q-stat, p-value", ("Ljung-Box statistic for all lags up to this one; a small p-value means autocorrelation "
                             "(serial correlation, or ARCH with Squared)")),
        ("notes", "the observations used and the approximate 95% band for AC and PAC"),
    )

    topics: ClassVar[tuple[str, ...]] = ('diagnostic-tests',)
    schema_version: ClassVar[int] = 2  # 2: target became source

    source: Annotated[str, Widget("object", source="Dataset,FittedEquation", help="a dataset, or a fitted equation for its residuals")]
    variable: Annotated[str, Widget("series", depends_on="source", help="for a dataset: the series to examine")] = ""
    lags: Annotated[int, Widget("number", min=1, max=500,
                                help="autocorrelations shown and tested jointly; about ln(T), or a few seasonal cycles for seasonal data")] = 20
    squared: bool = False
    name: str = "correlogram"

    def validate(self, session: Session) -> list[str]:
        obj = session.objects.get(self.source)
        if obj is None:
            return [f"no object named {self.source!r}"]
        if isinstance(obj, Dataset) and not self.variable:
            return ["choose the series to examine"]
        return []

    def to_call(self, session: Session) -> Any:
        from ..calls import make_call, method_call
        from ..codec import Ref

        obj = session[self.source]
        record = {"output": self.name, "recorded_by": self.command_id}
        if not isinstance(obj, Dataset):
            return method_call(type(obj), "correlogram", Ref(self.source), lags=self.lags, squared=self.squared, **record)
        if self.squared:
            squares = make_call("pymetrix:dataset.with_series", Ref(self.source), sq=f"{self.variable}^2")
            return method_call(Dataset, "correlogram", squares, name="sq", lags=self.lags, **record)
        return method_call(Dataset, "correlogram", Ref(self.source), name=self.variable, lags=self.lags, **record)

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        if self.variable:
            if self.squared:
                return f"{self.name} = {self.source}.with_series(sq={self.variable + '^2'!r}).correlogram('sq', lags={self.lags})"
            return f"{self.name} = {self.source}.correlogram({self.variable!r}, lags={self.lags})"
        return f"{self.name} = {self.source}.correlogram(lags={self.lags}, squared={self.squared})"


@migration("pymetrix:correlogram", 1)
def _correlogram_source(fields: dict[str, Any]) -> dict[str, Any]:  # schema 2: target became source
    if "target" in fields:
        fields["source"] = fields.pop("target")
    return fields


def _shares(text: str) -> tuple[float, ...]:
    """Percentiles typed as "5, 50, 95" (or as shares, "0.05, 0.5, 0.95") as shares."""
    values = [float(v) for v in _names(text)]
    return tuple(v / 100 if any(x > 1 for x in values) else v for v in values)


@command(menu="Data/Descriptive statistics...")
@dataclass(frozen=True)
class DescriptiveStatistics(Command):
    """Count, mean, standard deviation, minimum, percentiles, maximum, skewness and kurtosis of series.

    Tick the series (none = every numeric series). Percentiles are typed as percentages ("5, 50, 95"); the median is
    always shown. Statistics use the active sample, each series over the periods it has. Skewness and kurtosis are
    the bias-corrected sample statistics (as pandas, Excel's SKEW and KURT, and scipy with bias=False compute them);
    kurtosis is excess kurtosis, 0 for a normal distribution, so values well above 0 mean fat tails.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset

        data = Dataset.example("sample_macro").derive(dly="dlog(y)", dlc="dlog(c)")
        data.describe(["dly", "dlc"], percentiles=(0.05, 0.5, 0.95))
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("count, mean, std, min, max", "observations, mean, standard deviation (n - 1), smallest and largest values"),
        ("percentiles", "the values below which that share of the observations lie (25%, 50% and 75% by default)"),
        ("skewness, kurtosis", "bias-corrected skewness and excess kurtosis (0 for a normal distribution)"),
    )
    topics: ClassVar[tuple[str, ...]] = ("distributions-and-moments",)

    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    series: Annotated[str, Widget("series", depends_on="data", multiple=True, help="series to describe; empty = all")] = ""
    percentiles: Annotated[str, Widget("text", help="percentages, e.g. 5, 50, 95; the median is always shown")] = "25, 50, 75"
    name: str = "stats"

    def validate(self, session: Session) -> list[str]:
        if not isinstance(session.objects.get(self.data), Dataset):
            return [f"no dataset named {self.data!r}"]
        try:
            shares = _shares(self.percentiles)
        except ValueError:
            return ["percentiles are numbers separated by commas, e.g. 5, 50, 95"]
        return [] if all(0 <= q <= 1 for q in shares) else ["percentiles are between 0 and 100"]

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra = {"percentiles": _shares(self.percentiles)} if _shares(self.percentiles) != (0.25, 0.5, 0.75) else {}
        return make_call("pymetrix:dataset.describe", Ref(self.data), output=self.name, recorded_by=self.command_id,
                         names=tuple(_names(self.series)) or None, **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Data/Correlations...")
@dataclass(frozen=True)
class Correlations(Command):
    """Correlations (Pearson, Spearman or Kendall), covariances, partial correlations, co-skewness, co-kurtosis or
    systematic co-moments with a market series.

    Tick the series (none = every numeric series for correlations, covariances, co-skewness and co-kurtosis; partial
    correlations need two or more). Pearson correlations measure linear association; Spearman's are the correlations of ranks and Kendall's
    tau-b counts concordant pairs, so both are unchanged by monotonic transformations and less moved by outliers.
    Correlations and covariances use, for each pair, the periods both series have. Partial correlations hold the
    series in Given constant: they are the correlations of the residuals from regressions of each series on a
    constant and those series, over the periods every series has. Co-skewness and co-kurtosis are the means of
    products of three or four standardized deviations (moments divided by T), over the periods every series has: as
    the full matrix (M3, one row a series and one column a pair; M4, a column a triple) or one number for each pair
    (mean(e_i² e_j), mean(e_i³ e_j)); the diagonal is each series' skewness or (not excess) kurtosis with the T
    denominator. Systematic co-moments relate each series to the Market series: beta, co-skewness, co-kurtosis and
    the co-skewness and co-kurtosis betas. All use the active sample.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset

        data = Dataset.example("sample_macro").derive(dly="dlog(y)", dlc="dlog(c)", dli="dlog(i)")
        data.corr(["dly", "dlc", "dli"], method="spearman")
        data.cov(["dly", "dlc"])
        data.partial_corr(["dlc", "dli"], given=["dly"])
        data.coskewness(["dly", "dlc"], form="pairs")
        data.systematic_comoments(["dlc", "dli"], market="dly")
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("table", "a symmetric matrix: correlations (1 on the diagonal), covariances (variances on the diagonal) or "
                  "partial correlations; co-skewness or co-kurtosis (the matrix M3 or M4, or a table of pairs); or a row "
                  "of systematic co-moments for each series"),
        ("notes", "for partial correlations, what is held constant and the periods used; for co-moments, the definition "
                  "and the periods used"),
    )
    topics: ClassVar[tuple[str, ...]] = ("distributions-and-moments",)

    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    series: Annotated[str, Widget("series", depends_on="data", multiple=True, help="series to relate; empty = all")] = ""
    show: Annotated[Literal["correlation", "covariance", "partial", "coskewness", "cokurtosis", "systematic"],
                    Widget("choice", help="correlations, covariances, partial correlations holding series constant, co-skewness, "
                                          "co-kurtosis, or systematic co-moments with a market series")] = "correlation"
    method: Annotated[Literal["pearson", "spearman", "kendall"],
                      Widget("choice", show_if=("show", ("correlation",)), help="pearson: linear; spearman, kendall: of ranks")] = "pearson"
    given: Annotated[str, Widget("series", depends_on="data", multiple=True, show_if=("show", ("partial",)),
                                 help="series held constant")] = ""
    form: Annotated[Literal["matrix", "pairs"], Widget("choice", show_if=("show", ("coskewness", "cokurtosis")),
                                                       help="matrix: every co-moment (M3, M4); pairs: one number for each pair")] = "matrix"
    standardized: Annotated[bool, Widget("checkbox", show_if=("show", ("coskewness", "cokurtosis")),
                                         help="divide the deviations by the standard deviations (unticked: co-moments in the series' units)")] = True
    market: Annotated[str, Widget("series", depends_on="data", show_if=("show", ("systematic",)),
                                  help="the market series the others are related to")] = ""
    name: str = "correlations"

    def validate(self, session: Session) -> list[str]:
        if not isinstance(session.objects.get(self.data), Dataset):
            return [f"no dataset named {self.data!r}"]
        if self.show == "partial" and len(_names(self.series)) < 2:
            return ["choose two or more series for partial correlations"]
        if self.show == "partial" and set(_names(self.series)) & set(_names(self.given)):
            return ["a series cannot be both correlated and held constant"]
        if self.show == "systematic" and (not self.market.strip() or not _names(self.series)):
            return ["choose the series and the market series to relate them to"]
        if self.show == "systematic" and self.market.strip() in _names(self.series):
            return ["the market series cannot also be one of the series related to it"]
        return []

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        record = {"output": self.name, "recorded_by": self.command_id}
        names = tuple(_names(self.series)) or None
        if self.show == "covariance":
            return make_call("pymetrix:dataset.cov", Ref(self.data), names=names, **record)
        if self.show == "partial":
            return make_call("pymetrix:dataset.partial_corr", Ref(self.data), names=names, given=tuple(_names(self.given)), **record)
        if self.show in ("coskewness", "cokurtosis"):
            options = {**({"standardized": False} if not self.standardized else {}), **({"form": self.form} if self.form != "matrix" else {})}
            return make_call(f"pymetrix:dataset.{self.show}", Ref(self.data), names=names, **options, **record)
        if self.show == "systematic":
            return make_call("pymetrix:dataset.systematic_comoments", Ref(self.data), names=names, market=self.market.strip(), **record)
        return make_call("pymetrix:dataset.corr", Ref(self.data), names=names, method=self.method, **record)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Test/Cross-correlogram...")
@dataclass(frozen=True)
class CrossCorrelogram(Command):
    """Cross-correlations of two series at leads and lags, or the autocovariances of one.

    The correlation of x at t with y at t+k, for k from -lags to lags: a peak at k > 0 means x leads y by k periods,
    at k < 0 that it lags. Each uses the full-sample means and standard deviations, with the sums divided by T (as
    the autocorrelations of a correlogram are). The band in the notes, 1.96/sqrt(T), is a guide for a single lag
    of two unrelated series: series that are each autocorrelated (or trending) show spurious cross-correlations, so
    difference or prewhiten them first. Leave y empty for the autocovariances of x at lags 0 to lags. The dataset
    must be a single time series.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset

        data = Dataset.example("sample_macro").derive(dly="dlog(y)", dlc="dlog(c)")
        data.crosscorrelogram("dly", "dlc", lags=8)   # corr(dly(t), dlc(t+k)), k = -8 ... 8
        data.autocov("dly", lags=8)                   # autocovariances at lags 0 ... 8
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("lag, correlation", "the correlation of x at t with y at t+k; compare it with the band in the notes"),
        ("autocovariance", "with y empty: the autocovariances of x, and the autocorrelations they give"),
    )
    topics: ClassVar[tuple[str, ...]] = ("distributions-and-moments",)

    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    x: Annotated[str, Widget("series", depends_on="data", help="the first series (at t)")] = ""
    y: Annotated[str, Widget("series", depends_on="data", help="the second series (at t+k); empty: autocovariances of x")] = ""
    lags: Annotated[int, Widget("number", min=1, max=500, help="leads and lags shown")] = 12
    name: str = "crosscorrelogram"

    def validate(self, session: Session) -> list[str]:
        if not isinstance(session.objects.get(self.data), Dataset):
            return [f"no dataset named {self.data!r}"]
        return [] if self.x else ["choose the series x"]

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        record = {"output": self.name, "recorded_by": self.command_id}
        if not self.y:
            return make_call("pymetrix:dataset.autocov", Ref(self.data), name=self.x, lags=self.lags, **record)
        return make_call("pymetrix:dataset.crosscorrelogram", Ref(self.data), x=self.x, y=self.y, lags=self.lags, **record)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Data/Filter...")
@dataclass(frozen=True)
class Filter(Command):
    """Split series into trend and cycle with a filter (HP, band-pass, Hamilton...).

    Tick the series and choose the filter; its settings appear below it, defaulting to values suited to the data's
    frequency. `<series>_trend` and `<series>_cycle` are added to the dataset (or to a new one, if you name it).

    With Keep updated (the default) they are derived series: when the filtered series changes, they are
    recomputed. A two-sided filter then revises its whole history, as it would with a new data release.

    The cycle is defined by the filter, not found in the data: HP removes a smooth trend whose smoothness the
    smoothing parameter sets; Baxter-King and Christiano-Fitzgerald keep cycles of 1.5 to 8 years by default; Hamilton
    takes the error in forecasting the series two years ahead. Two-sided filters use future values, so the last few
    years of the cycle are revised as data arrive and are unreliable in real time; Baxter-King loses points at
    both ends instead. Compare two filters before drawing conclusions about the latest output gap.

    A series with a gap inside it is refused; under Advanced, Gaps can instead filter its last unbroken stretch (each
    entity's, in a panel), the periods before it left without trend or cycle.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import HP, Dataset, Hamilton

        data = Dataset.example("sample_macro").derive(ly="100*log(y)")
        data = data.filter("ly", HP())        # adds ly_trend and ly_cycle, recomputed when ly changes
        data["ly_cycle"]                      # 100 times the log deviation from trend: per cent
        data.filter("ly", Hamilton())         # Hamilton's cycle: the error in forecasting ly two years ahead
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("{series}_trend", "the trend the filter defines, added to the dataset (or to the new one named in Name)"),
        ("{series}_cycle", ("the cyclical part (series = trend + cycle); for 100*log of a series, the per cent "
                            "deviation from trend")),
        ("Variables tab", ("derived_from names the filter and its setting, e.g. HP(lambda=1600) trend of ly; 'kept up "
                           "to date' is yes with Keep updated")),
        ("Values at the ends", ("see the chosen filter's page: Baxter-King loses values at both ends; two-sided filters "
                                "revise their last values")),
    )

    topics: ClassVar[tuple[str, ...]] = ('trend-cycle-filters', 'derived-series')

    variables: Annotated[str, Widget("series", depends_on="data", multiple=True, help="series to filter, e.g. log GDP")]
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    method: Annotated[str, Widget("extension", source="filters",
                                  help="HP, one-sided HP, band-pass (Baxter-King, Christiano-Fitzgerald), Hamilton or moving "
                                       "average; each defines the cycle differently")] = "HP"
    settings: Annotated[str, Widget("options", depends_on="method", source="filters", group="Filter settings")] = ""
    keep_updated: Annotated[bool, Widget("checkbox", help="recompute the trend and cycle whenever the series changes")] = True
    gaps: Annotated[Literal["refuse", "last"], Widget("choice", advanced=True,
                                                      help="a series with a gap inside it: stop with a message, or filter its last "
                                                           "unbroken stretch (each entity's), the periods before it left blank (an "
                                                           "entity whose stretch is too short: all blank)")] = "refuse"
    name: Annotated[str, Widget("text", help="a new dataset for the result; empty = add to the dataset itself")] = ""

    def validate(self, session: Session) -> list[str]:
        try:
            self._method()
        except (KeyError, TypeError, ValueError) as exc:
            return [_message(exc)]
        return [] if self.data in session.objects else [f"no dataset named {self.data!r}"]

    def _method(self) -> Any:
        return build(registry("filters").get(self.method), self.settings)

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        names = _names(self.variables)
        return make_call("pymetrix:dataset.filter", Ref(self.data), output=self.name or self.data, recorded_by=self.command_id,
                         names=names[0] if len(names) == 1 else names, method=self._method(), derived=self.keep_updated,
                         **({"gaps": self.gaps} if self.gaps != "refuse" else {}))

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu=None)  # Data → Create derived series… until 0.1.0a30: Data → Calculate series… with Keep updated; kept so steps replay
@dataclass(frozen=True)
class DeriveSeries(Command):
    """Add a series defined by a formula that stays up to date, such as `dlog(y)` or `c / y * 100`.

    Unlike a plain series, it keeps its formula: when a series it uses changes, it is recomputed, and so is
    anything derived from it in turn. The formula uses the same expression language as equations (`x[-1]` for
    lags, `log`, `dlog`, `d` and other functions). Its values are fixed only if you freeze it in code
    (`data.freeze("name")`) or take a subset of the dataset.
    """
    maturity: ClassVar[str] = "stable"

    topics: ClassVar[tuple[str, ...]] = ("derived-series",)

    series: Annotated[str, Widget("text", help="name of the new series, e.g. dly")]
    formula: Annotated[str, Widget("formula", help="e.g. dlog(y), c / y * 100, (y - y[-4]) / y[-4]")]
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    replace: Annotated[bool, Widget("checkbox", help="replace a series of the same name, if there is one")] = False

    schema_version: ClassVar[int] = 2  # 2: replace (schema-1 steps replaced silently)

    def validate(self, session: Session) -> list[str]:
        if not self.series.isidentifier():
            return [f"{self.series!r} is not a valid series name"]
        if self.data not in session.objects:
            return [f"no dataset named {self.data!r}"]
        return existing_series(session, self.data, [self.series], self.replace)

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:dataset.derive", Ref(self.data), output=self.data, recorded_by=self.command_id, **{self.series: self.formula})

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Estimate/ARMA order selection...")
@dataclass(frozen=True)
class SelectOrder(Command):
    """Compare ARMA orders for a series by AIC, BIC and Hannan-Quinn.

    Every combination up to the largest AR and MA orders is estimated on the same sample; the table marks the best
    by each criterion.

    Each candidate is fitted by exact Gaussian maximum likelihood on the same observations, so the criteria are
    comparable. BIC penalises parameters most and picks the smallest models, AIC the largest; when they disagree,
    fit both and compare their residual correlograms. Differences of one or two units are small, and the more
    parsimonious model usually forecasts as well. Orders that fail to converge are left blank, often a sign of
    near-cancelling AR and MA roots. Make a trending series stationary first (difference it, or add a trend series
    under Exogenous series).
    """
    maturity: ClassVar[str] = "stable"

    topics: ClassVar[tuple[str, ...]] = ('maximum-likelihood',)

    variable: Annotated[str, Widget("series", depends_on="data")]
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    max_ar: Annotated[int, Widget("number", min=0, max=12, help="largest AR order p tried; widen it if the best order is at the edge")] = 4
    max_ma: Annotated[int, Widget("number", min=0, max=12,
                                  help="largest MA order q tried; every p is crossed with every q, so the grid grows fast")] = 2
    exog: Annotated[str, Widget("series", depends_on="data", multiple=True,
                                help="regressors in every candidate: the orders then describe the regression's errors")] = ""
    name: str = "orders"
    intercept: Annotated[bool, Widget("checkbox", advanced=True, help="include a constant in every candidate")] = True

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:dataset.select_order", Ref(self.data), output=self.name, recorded_by=self.command_id,
                         name=self.variable, max_ar=self.max_ar, max_ma=self.max_ma, exog=tuple(_names(self.exog)),
                         intercept=self.intercept)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Estimate/Rolling or recursive...")
@dataclass(frozen=True)
class FitRolling(Command):
    """Estimate an equation over moving or expanding windows, with recursive residuals and CUSUM tests.

    Window 0 gives recursive (expanding-window) estimation, starting from Min obs periods; a positive window gives
    rolling estimates. Results include coefficient paths and pseudo out-of-sample forecasts.

    Read the coefficient paths against their two-standard-error bands: a coefficient that drifts well outside its
    earlier bands points to a structural break or an omitted variable, which the CUSUM tests (Test > Run test, on the
    full-sample fit) check formally. A rolling window tracks change faster but each estimate is noisier; a short
    window also widens the bands, so apparent movement may be sampling noise. The pseudo out-of-sample forecasts use
    only data up to each window's end, a fairer test of forecasting ability than the in-sample fit.
    """
    maturity: ClassVar[str] = "stable"

    topics: ClassVar[tuple[str, ...]] = ('least-squares', 'diagnostic-tests')
    schema_version: ClassVar[int] = 2  # 2: hac_lags empty = automatic, 0 = no lags (0 was automatic)

    formula: Annotated[str, Widget("formula", help="the equation re-estimated in every window, e.g. c ~ y + c[-1]")]
    params: Annotated[str, Widget("text", help="comma-separated parameter names; empty for the linear form")] = ""
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    window: Annotated[int, Widget("number", help="moving-window length in periods; 0 = expanding (recursive)", min=0, max=10000)] = 0
    min_obs: Annotated[int, Widget("number", advanced=True, help="recursive: periods in the first window; 0 = parameters + 1", min=0, max=10000)] = 0
    cov: Annotated[Literal["classic", "white", "hac"], Widget("", help="classic, white (robust) or hac (Newey-West): the bands "
                                                                       "around the coefficient paths")] = "classic"
    start: Annotated[str, Widget("period")] = ""
    end: Annotated[str, Widget("period")] = ""
    name: str = "rolling"
    step: Annotated[int, Widget("number", min=1, max=1000, advanced=True, help="estimate every step-th window")] = 1
    hac_lags: Annotated[int | None, Widget("number", min=0, max=100, advanced=True, show_if=("cov", ("hac",)),
                                           help="Newey-West truncation lag; empty = automatic, 4(n/100)^(2/9); 0 = none "
                                                "(White's errors)")] = None
    weights: Annotated[str, Widget("series", depends_on="data", advanced=True, group="Sample",
                                   help="weighted least squares in every window: weights proportional to 1 / error "
                                        "variance; empty = none")] = ""
    where: Annotated[str, Widget("text", advanced=True, group="Sample",
                                 help="a condition on the rows, kept in every window, e.g. recession == 0; empty = "
                                      "all rows")] = ""

    def validate(self, session: Session) -> list[str]:
        return [] if self.data in session.objects else [f"no dataset named {self.data!r}"]

    def _method(self) -> OLS:
        return OLS(cov=self.cov, hac_lags=None if self.hac_lags is None else int(self.hac_lags))

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        eq = Equation(self.formula, params=_names(self.params))
        options = {"span": _span(self.start, self.end), "method": self._method(), "step": self.step}
        if self.where.strip():
            options["where"] = self.where.strip()
        if self.weights:
            options["weights"] = self.weights
        if self.window:
            return make_call("pymetrix:equation.fit_rolling", eq, output=self.name, recorded_by=self.command_id,
                             data=Ref(self.data), window=self.window, **options)
        return make_call("pymetrix:equation.fit_recursive", eq, output=self.name, recorded_by=self.command_id,
                         data=Ref(self.data), min_obs=self.min_obs or None, **options)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


def _var_spec(variables: str, lags: str, max_lags: int, exog: str, trend: str, by: str = "") -> tuple[VAR, str]:
    lag: Any = int(lags) if lags.strip().isdigit() else lags.strip().lower()
    spec = VAR(_names(variables), lags=lag, max_lags=max_lags, exog=_names(exog), trend=trend, by=by.strip() or None)  # type: ignore[arg-type]
    return spec, _code(spec).replace("VAR(variables=", "VAR(", 1)


@positional()
@command(menu="Estimate/VAR...")
@dataclass(frozen=True)
class FitVAR(Command):
    """Estimate a vector autoregression, by least squares or with a Bayesian (Minnesota) prior.

    Tick the series: they enter in the list's order, which is the order used for Cholesky identification (Impulse
    responses can reorder them). Lags is a number, or a criterion (aic, bic, hq,
    fpe) to choose it up to Max lags. Tick Bayesian to shrink the coefficients towards random walks (own mean 1; 0 for
    growth rates): smaller tightness shrinks more, and the sum-of-coefficients and initial-observation priors pull
    towards unit roots. Choose hyperparameters lets the marginal likelihood pick them. Independent prior samples the
    independent normal-Wishart form by Gibbs, which can shrink other variables' lags harder (cross tightness). Lag
    decay (Advanced; the Minnesota and independent priors) shrinks longer lags harder, as 1/lag**decay: 2 by default,
    0 for every lag alike. The hierarchical (GLP) prior has its own: fixed at 1, or estimated (Estimate lag decay).
    """

    maturity: ClassVar[str] = "stable"
    example: ClassVar[str] = """
        from pymetrix import VAR, Bayes, Dataset, Minnesota

        data = Dataset.example("sample_macro").derive(dy="400*dlog(y)", dc="400*dlog(c)", di="400*dlog(i)")
        var = VAR(["dy", "dc", "di"], lags=2).fit(data)    # least squares; the list's order is the Cholesky ordering
        print(var.summary())       # a column per equation (coefficients and standard errors), criteria, stability
        # a Bayesian VAR with a Minnesota prior (own_mean=0 suits growth rates): posterior means and sds
        bvar = VAR(["dy", "dc", "di"], lags=4).fit(data, method=Bayes(prior=Minnesota(own_mean=0), draws=500))
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", ("a column per equation with standard errors '(se)', or posterior standard deviations '(sd)' for a "
                     "Bayesian VAR")),
        ("AIC, BIC, HQ, FPE", ("per-observation criteria (Lütkepohl) for this lag length only; compare lag lengths with "
                               "VAR lag selection")),
        ("Roots, Roots graph", ("the companion-matrix roots: all moduli below 1 (inside the unit circle) means a stable "
                                "VAR whose responses die out")),
        ("Residual correlogram", ("auto- and cross-correlations of the residuals by lag; the notes count those outside "
                                  "the ±1.96/sqrt(T) band")),
        ("Test → Run test", ("on the VAR: portmanteau (no residual autocorrelation), normality and granger; small "
                             "p-values reject")),
        ("Bayesian notes", ("the prior, the log marginal likelihood (to compare priors) and the share of explosive "
                            "posterior draws")),
    )

    topics: ClassVar[tuple[str, ...]] = ('var', 'bayesian-var')

    variables: Annotated[str, Widget("series", depends_on="data", multiple=True, ordered=True,
                                     help="the VAR's series, in the list's order: the default Cholesky ordering")]
    lags: Annotated[str, Widget("text", help="a number, or aic / bic / hq / fpe to choose")] = "2"
    max_lags: Annotated[int, Widget("number", advanced=True, help="searched when lags is a criterion", min=1, max=24)] = 8
    exog: Annotated[str, Widget("text", help="exogenous expressions (optional)", advanced=True)] = ""
    trend: Literal["c", "ct", "n"] = "c"
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    start: Annotated[str, Widget("period")] = ""
    end: Annotated[str, Widget("period")] = ""
    name: str = "var"
    bayesian: Annotated[bool, Widget("checkbox", help="a Bayesian VAR with a Minnesota prior", group="Bayesian")] = False
    tightness: Annotated[float, Widget("number", min=0.0001, max=10, step=0.05, help="overall tightness; smaller shrinks more",
                                       show_if=("bayesian", (True,)), group="Bayesian")] = 0.2
    own_mean: Annotated[float, Widget("number", min=-2, max=2, step=0.1, help="prior mean of own first lag: 1 for levels, 0 for growth rates",
                                      show_if=("bayesian", (True,)), group="Bayesian")] = 1.0
    sum_of_coefficients: Annotated[str, Widget("text", advanced=True, help="sum-of-coefficients prior, e.g. 1; empty = none",
                                               show_if=("bayesian", (True,)), group="Bayesian")] = ""
    initial_observation: Annotated[str, Widget("text", advanced=True, help="single-unit-root prior, e.g. 1; empty = none",
                                               show_if=("bayesian", (True,)), group="Bayesian")] = ""
    optimize: Annotated[bool, Widget("checkbox", advanced=True, help="choose the hyperparameters by marginal likelihood",
                                     show_if=("bayesian", (True,)), group="Bayesian")] = False
    draws: Annotated[int, Widget("number", min=100, max=100_000, step=500, advanced=True, help="posterior draws (Bayesian)")] = 5000
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, help="random seed for posterior draws (Bayesian)")] = 0
    independent: Annotated[bool, Widget("checkbox", advanced=True, help="the independent normal-Wishart form, sampled by Gibbs (hyperparameter search "
                                                         "by Chib's marginal likelihood)",
                                        show_if=("bayesian", (True,)), group="Bayesian")] = False
    cross_tightness: Annotated[float, Widget("number", advanced=True, min=0.0001, max=1, step=0.05, help="other variables' lags relative to own (independent prior)",
                                             show_if=("independent", (True,)), group="Bayesian")] = 0.5
    zeros: Annotated[str, Widget("text", advanced=True, group="Restrictions",
                                 help="regressors left out of equations, e.g. pi: r; b: a[-2], const")] = ""
    block_exogenous: Annotated[str, Widget("text", advanced=True, group="Restrictions",
                                           help="variables whose equations leave out the others' lags, e.g. oil")] = ""
    iterate: Annotated[bool, Widget("checkbox", advanced=True, group="Restrictions",
                                    help="iterate the feasible GLS to maximum likelihood")] = False
    hierarchical: Annotated[bool, Widget("checkbox", advanced=True, show_if=("bayesian", (True,)), group="Bayesian",
                                         help="Giannone-Lenza-Primiceri: hyperpriors on the tightness, the dummy-observation priors "
                                              "and the scales, estimated (the tightness and dummy fields above are then not used)")] = False
    hyper_mcmc: Annotated[bool, Widget("checkbox", advanced=True, show_if=("hierarchical", (True,)), group="Bayesian",
                                       help="integrate over the hyperparameters by MCMC, rather than fix them at their posterior mode")] = False
    hyper_decay: Annotated[bool, Widget("checkbox", advanced=True, show_if=("hierarchical", (True,)), group="Bayesian",
                                        help="estimate the lag decay too, with a gamma hyperprior (else: fixed, GLP's 1)")] = False
    decay: Annotated[float, Widget("number", min=0, max=4, step=0.5, advanced=True, group="Bayesian",
                                   show_if=(("bayesian", (True,)), ("hierarchical", (False,))),
                                   help="Minnesota and independent priors: longer lags shrink as 1/lag**decay; 2 = the usual, "
                                        "0 = every lag alike")] = 2.0

    def _restricted(self) -> Any:
        if not (self.zeros.strip() or self.block_exogenous.strip()):
            return None
        from ..var import Restricted

        zeros: dict[str, list[str]] = {}
        for part in (p.strip() for p in self.zeros.split(";") if p.strip()):
            eq, colon, rest = part.partition(":")
            if not colon or not eq.strip():
                raise SpecificationError(f"{part!r}: write each equation as name: regressor, regressor")
            zeros[eq.strip()] = [r.strip() for r in rest.split(",") if r.strip()]
        return Restricted(zeros=zeros, block_exogenous=tuple(_names(self.block_exogenous)), iterate=self.iterate)

    def _method(self) -> Any:
        restricted = self._restricted()
        if restricted is not None:
            if self.bayesian:
                raise SpecificationError("restrictions are for least squares; untick Bayesian or clear the restrictions")
            return restricted
        if not self.bayesian:
            return None
        from ..bvar import Minnesota, NormalWishart
        from ..estimation import Bayes

        soc = float(self.sum_of_coefficients) if self.sum_of_coefficients.strip() else None
        dio = float(self.initial_observation) if self.initial_observation.strip() else None
        if self.hierarchical:
            if self.independent:
                raise SpecificationError("the hierarchical (GLP) prior is the conjugate one; untick independent or hierarchical")
            from ..bvar_hierarchical import GLP

            glp = GLP(mcmc=self.hyper_mcmc, own_mean=self.own_mean, decay_hyperprior=self.hyper_decay)
            return Bayes(prior=glp, draws=self.draws, seed=self.seed)
        if self.independent:
            prior: Any = NormalWishart(tightness=self.tightness, cross_tightness=self.cross_tightness, decay=self.decay,
                                       own_mean=self.own_mean, sum_of_coefficients=soc, initial_observation=dio, optimize=self.optimize)
        else:
            prior = Minnesota(tightness=self.tightness, decay=self.decay, own_mean=self.own_mean, sum_of_coefficients=soc,
                              initial_observation=dio, optimize=self.optimize)
        return Bayes(prior=prior, draws=self.draws, seed=self.seed)

    def validate(self, session: Session) -> list[str]:
        try:
            restricted = self._restricted()
        except ValueError as exc:
            return [f"restrictions: {exc}"]
        if restricted is not None and self.bayesian:
            return ["restrictions are for least squares; untick Bayesian or clear the restrictions"]
        try:
            self._method()
        except ValueError as exc:
            return [f"Bayesian prior: {exc}"]
        return []

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        spec, _ = _var_spec(self.variables, self.lags, self.max_lags, self.exog, self.trend)
        return make_call("pymetrix:var.fit", spec, output=self.name, recorded_by=self.command_id, data=Ref(self.data),
                         span=_span(self.start, self.end), method=self._method())

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Estimate/Panel VAR...")
@dataclass(frozen=True)
class FitPanelVAR(Command):
    """Estimate a panel VAR: one VAR for many entities, with their fixed effects removed.

    By default each variable is transformed by forward orthogonal deviations and its lags are instrumented by their
    levels (GMM; more instrument lags over-identify, with Hansen's J); Within is least squares on demeaned data, biased
    when each entity has few periods. Standard errors are clustered by entity. The ticked series enter in the list's
    order, which is the order used for Cholesky identification of the impulse responses.

    The panel VAR assumes common slopes: every entity shares the same dynamics, and only the fixed effects differ.
    With many entities and few periods, prefer GMM: the within estimator's bias (Nickell) is of order 1/T. Hansen's J
    tests the over-identifying instruments; a small p-value questions their validity, and a very large one with many
    instruments may mean too many instruments rather than a good model.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ('var', 'panel-var')

    variables: Annotated[str, Widget("series", depends_on="data", multiple=True, ordered=True,
                                     help="the VAR's series, in the list's order: the default Cholesky ordering")]
    by: Annotated[str, Widget("text", help="the dataset's entity axis (firm, country...)")]
    lags: Annotated[int, Widget("number", min=1, max=12,
                                help="lags of every variable in every equation; each costs periods per entity, so keep it short")] = 1
    transform: Annotated[Literal["fod", "within"], Widget("choice", help="forward orthogonal deviations (GMM) or within (least squares)")] = "fod"
    instrument_lags: Annotated[int, Widget("number", min=0, max=24, advanced=True,
                                           help="lags of the levels as instruments (0: as many as the lags)")] = 0
    data: Annotated[str, Widget("object", source="Dataset", help="a panel dataset, with an entity axis and a time axis")] = "data"
    start: Annotated[str, Widget("period")] = ""
    end: Annotated[str, Widget("period")] = ""
    name: str = "pvar"
    choose_lags: Annotated[Literal["", "bic", "aic", "hq"], Widget("choice", advanced=True,
                                                                  help="choose the lags by Andrews and Lu's MBIC, MAIC or MQIC instead")] = ""
    max_lags: Annotated[int, Widget("number", min=1, max=12, advanced=True, help="most lags the criterion considers")] = 4

    def validate(self, session: Session) -> list[str]:
        data = session.objects.get(self.data)
        axes = [a.name for a in getattr(data, "axes", ())]
        if data is not None and self.by.strip() not in axes:
            return [f"{self.data} has no axis {self.by!r}: its axes are {', '.join(axes)}"]
        return []

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref
        from ..var import VAR

        names = [v.strip() for v in self.variables.split(",") if v.strip()]
        spec = (VAR(names, lags=self.choose_lags, max_lags=self.max_lags, by=self.by.strip()) if self.choose_lags
                else VAR(names, lags=int(self.lags), by=self.by.strip()))
        extra: dict[str, Any] = {"instrument_lags": self.instrument_lags} if self.instrument_lags else {}
        return make_call("pymetrix:var.fit", spec, output=self.name, recorded_by=self.command_id, data=Ref(self.data),
                         span=_span(self.start, self.end), transform=self.transform, **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Estimate/Proxy SVAR...", id="pymetrix:proxy_svar")
@dataclass(frozen=True)
class ProxySVARCommand(Command):
    """Identify one shock of a fitted VAR by an external instrument (a proxy SVAR).

    The instrument (a high-frequency surprise, a narrative series) must be correlated with the shock of the variable it
    normalises on and with no other. The window shows the shock's impact, its responses with moving-block bootstrap
    bands, and the first-stage F (below 10: a weak instrument).
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ('var', 'proxy-svar')

    instrument: Annotated[str, Widget("series", depends_on="data", help="the external instrument, e.g. a high-frequency surprise")]
    var: Annotated[str, Widget("object", source="FittedVAR",
                               help="a VAR fitted without exogenous series; the instrument needs 20+ periods in its sample")] = "var"
    data: Annotated[str, Widget("object", source="Dataset", help="the dataset holding the instrument")] = "data"
    normalise_on: Annotated[str, Widget("text", help="the variable whose shock it instruments, moved by one by a unit shock "
                                                     "(empty: the VAR's first)")] = ""
    periods: Annotated[int, Widget("number", min=1, max=120, help="horizons of the responses")] = 20
    scale: Annotated[Literal["sd", "unit"], Widget("choice", help="one standard deviation, or a shock that moves the Normalise on variable by one")] = "sd"
    draws: Annotated[int, Widget("number", min=0, max=10_000, step=100, advanced=True, help="bootstrap draws for the bands (0: none)")] = 500
    name: str = "proxy"
    block: Annotated[int | None, Widget("number", min=1, max=100, advanced=True,
                                        help="moving-block bootstrap: block length; empty = automatic")] = None
    coverage: Annotated[float, Widget("number", min=0.5, max=0.99, step=0.01, advanced=True, help="the bands' coverage, e.g. 0.95 for 95%")] = 0.95
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, help="random seed for the bootstrap")] = 0

    schema_version: ClassVar[int] = 3  # 2: target became normalise_on; 3: alpha became coverage (1 - alpha)

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra: dict[str, Any] = {"normalise_on": self.normalise_on} if self.normalise_on.strip() else {}
        extra.update({k: getattr(self, k) for k, d in (("block", None), ("coverage", 0.95), ("seed", 0)) if getattr(self, k) != d})
        return make_call("pymetrix:fitted_var.proxy_svar", Ref(self.var), output=self.name, recorded_by=self.command_id, data=Ref(self.data),
                         instrument=self.instrument, periods=self.periods, scale=self.scale, draws=self.draws, **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


renamed_fields("pymetrix:proxy_svar", 2, alpha=("coverage", complement))


@migration("pymetrix:proxy_svar", 1)
def _proxy_svar_normalise_on(fields: dict[str, Any]) -> dict[str, Any]:  # schema 2: target became normalise_on
    if "target" in fields:
        fields["normalise_on"] = fields.pop("target")
    return fields


def _matrix_text(text: str, what: str) -> list[list[Any]] | None:
    """'1 0 0; * 1 0; * * 1' -> [[1.0, 0.0, 0.0], ['*', 1.0, 0.0], ['*', '*', 1.0]]; empty -> None."""
    if not text.strip():
        return None
    rows = []
    for part in (p for p in text.replace("\n", ";").split(";") if p.strip()):
        row: list[Any] = []
        for item in part.replace(",", " ").split():
            if item == "*":
                row.append("*")
            else:
                try:
                    row.append(float(item))
                except ValueError:
                    raise SpecificationError(f"{what}: {item!r} is neither a number nor * (free)") from None
        rows.append(row)
    return rows


@command(menu="Estimate/Structural VAR (A-B)...", id="pymetrix:identify_ab")
@dataclass(frozen=True)
class IdentifyStructuralVAR(Command):
    """Identify a fitted VAR by restrictions on A and B (A u = B e), estimated by maximum likelihood.

    Write each matrix by rows, separated by semicolons, with * for a free entry: "1 0 0; * 1 0; * * 1". A empty is
    the identity; B empty is entirely free. Long run restricts the shocks' long-run effects (with A the identity),
    so short- and long-run restrictions combine. The window shows A and B with standard errors and the test of any
    over-identifying restrictions; impulse responses and decompositions of the result use this identification.

    A and B have 2K^2 entries but the residual covariance of K variables gives only K(K+1)/2 moments, so at least
    2K^2 - K(K+1)/2 entries must be fixed (long-run zeros count too). With exactly that many (and the rank condition met) the
    model is just identified and fits the covariance exactly; each further restriction is tested, and a small p-value rejects them.
    Several starts guard against a local maximum: if the estimates change with the seed, add starts.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("var", "structural-var")

    var: Annotated[str, Widget("object", source="FittedVAR", help="the fitted VAR; A and B must reproduce its residual covariance")] = "var"
    A: Annotated[str, Widget("text", help="rows separated by ;, * free: 1 0 0; * 1 0; * * 1 (empty: the identity)")] = ""
    B: Annotated[str, Widget("text", help="rows separated by ;, * free: * 0 0; 0 * 0; 0 0 * (empty: all free)")] = ""
    long_run: Annotated[str, Widget("text", help="zeros of the long-run effects, * free (empty: none)")] = ""
    name: str = "svar"
    starts: Annotated[int, Widget("number", min=1, max=1000, advanced=True, help="starting points of the likelihood's maximisation")] = 10
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, help="random seed of the starting points")] = 0

    def validate(self, session: Session) -> list[str]:
        try:
            self._scheme()
        except SpecificationError as exc:
            return [str(exc)]
        return []

    def _scheme(self) -> Any:
        from ..structural import AB

        parts = {k: _matrix_text(getattr(self, k), k) for k in ("A", "B", "long_run")}
        parts.update({k: getattr(self, k) for k, d in (("starts", 10), ("seed", 0)) if getattr(self, k) != d})
        return AB(**{k: v for k, v in parts.items() if v is not None})

    def to_call(self) -> Any:
        from ..calls import method_call
        from ..codec import Ref
        from ..var import FittedVAR

        return method_call(FittedVAR, "identify", Ref(self.var), output=self.name, recorded_by=self.command_id, scheme=self._scheme())

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Estimate/TVP-VAR with stochastic volatility...", id="pymetrix:fit_tvp_var")
@dataclass(frozen=True)
class FitTVPVAR(Command):
    """Estimate a VAR whose coefficients, contemporaneous relations and shock volatilities drift over time (Primiceri).

    Estimated by Gibbs sampling, with priors from least squares on a training sample before the estimation sample.
    The window shows each shock's volatility over time; responses at any date come from tvp.irf(date). Long chains
    take minutes: start with a few hundred draws to see that it runs.

    The prior scales (k_Q, k_S, k_W, under Advanced) decide how much drift the data may show: larger values let
    coefficients and volatilities move more, and the results can depend on them, especially k_Q. The training
    sample is used only for the priors and is not part of the estimation sample. Primiceri found that most of the
    change in post-war US data was in the volatilities rather than the coefficients; check that a story of changing
    transmission survives other prior scales and a longer chain.
    """
    maturity: ClassVar[str] = "experimental"

    topics: ClassVar[tuple[str, ...]] = ('var', 'tvp-var')

    variables: Annotated[str, Widget("series", depends_on="data", multiple=True, ordered=True,
                                     help="in the list's order: the recursive ordering of the shocks (A_t lower triangular)")]
    data: Annotated[str, Widget("object", source="Dataset",
                                help="a single time series (not a panel); its first Training periods set the priors")] = "data"
    lags: Annotated[int, Widget("number", min=1, max=8,
                                help="lags of every variable; each adds drifting coefficients, so 2 (Primiceri's choice) is usual")] = 2
    draws: Annotated[int, Widget("number", advanced=True, min=10, max=100_000, step=500,
                                 help="Gibbs draws kept after the burn-in; thousands for stable bands, a few hundred to try a run")] = 2000
    burn: Annotated[int, Widget("number", advanced=True, min=0, max=100_000, step=500, help="Gibbs draws discarded first")] = 1000
    training: Annotated[int, Widget("number", min=10, max=400, help="periods before the sample used for the priors")] = 40
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True,
                                help="random seed of the sampler; if results move with the seed, the chain is too short")] = 0
    name: str = "tvp"
    kq: Annotated[float, Widget("number", min=1e-5, max=1.0, step=0.005, advanced=True,
                                help="prior scale of the coefficients' drift (Primiceri's k_Q)")] = 0.01
    ks: Annotated[float, Widget("number", min=1e-5, max=1.0, step=0.01, advanced=True,
                                help="prior scale of the contemporaneous relations' drift (k_S)")] = 0.1
    kw: Annotated[float, Widget("number", min=1e-5, max=1.0, step=0.005, advanced=True, help="prior scale of the volatilities' drift (k_W)")] = 0.01
    thin: Annotated[int, Widget("number", min=1, max=100, advanced=True, help="keep every this-many-th draw")] = 1

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref
        from ..tvpvar import TVPVAR

        names = [v.strip() for v in self.variables.split(",") if v.strip()]
        return make_call("pymetrix:tvp_var.fit", TVPVAR(names, lags=self.lags), output=self.name, recorded_by=self.command_id, data=Ref(self.data),
                         draws=self.draws, burn=self.burn, training=self.training, seed=self.seed,
                         **{k: getattr(self, k) for k, d in (("kq", 0.01), ("ks", 0.1), ("kw", 0.01), ("thin", 1)) if getattr(self, k) != d})

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Estimate/Factor-augmented VAR...")
@dataclass(frozen=True)
class FitFAVAR(Command):
    """Estimate a factor-augmented VAR (Bernanke, Boivin and Eliasz).

    Factors are the principal components of a panel of many series, in a VAR with the observed variables (ordered
    last, so a recursive ordering puts policy last). Factors can be a number or Bai and Ng's icp1, icp2 or icp3; lags
    a number or aic, bic, hq or fpe. Slow-moving series (output, prices) purge the factors of the observed variables.
    """
    maturity: ClassVar[str] = "experimental"

    topics: ClassVar[tuple[str, ...]] = ('large-and-switching-vars',)

    panel: Annotated[str, Widget("series", depends_on="data", multiple=True, help="the panel the factors come from")]
    observed: Annotated[str, Widget("series", depends_on="data", multiple=True, ordered=True, help="observed variables in the VAR, e.g. the policy rate")]
    factors: Annotated[str, Widget("text", help="a number, or icp1, icp2, icp3 (Bai and Ng)")] = "3"
    lags: Annotated[str, Widget("text", help="a number, or aic, bic, hq, fpe")] = "2"
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    name: str = "fv"  # not "favar": the result would hide the function in the recorded script
    slow: Annotated[str, Widget("series", depends_on="data", multiple=True, advanced=True,
                                help="slow-moving series of the panel, for the purge (optional)")] = ""
    max_factors: Annotated[int, Widget("number", min=1, max=30, advanced=True, help="most factors the criterion considers")] = 8
    max_lags: Annotated[int, Widget("number", min=1, max=24, advanced=True, help="most lags the criterion considers")] = 8

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        def names(text: str) -> list[str]:
            return [v.strip() for v in text.split(",") if v.strip()]

        def number(text: str) -> Any:
            text = text.strip().lower()
            return int(text) if text.isdigit() else text

        options: dict[str, Any] = {}
        if names(self.slow):
            options["slow"] = names(self.slow)
        if isinstance(number(self.factors), str) and self.max_factors != 8:
            options["max_factors"] = self.max_factors
        if isinstance(number(self.lags), str) and self.max_lags != 8:
            options["max_lags"] = self.max_lags
        return make_call("pymetrix:favar", output=self.name, recorded_by=self.command_id, data=Ref(self.data), panel=names(self.panel),
                         observed=names(self.observed), factors=number(self.factors), lags=number(self.lags), **options)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Estimate/Equation lag search...")
@dataclass(frozen=True)
class EquationLagSearch(Command):
    """Choose how many lags an equation takes.

    Lags 1 to p of the variables searched (by default the left-hand side as written) are added for p = 0 up to the
    maximum, each fitted on the same sample, and compared by AIC, BIC and Hannan-Quinn.

    BIC is consistent and picks short lags; AIC picks longer ones and suits forecasting. Whichever you choose, check
    the chosen equation's residuals for remaining autocorrelation (Test > Correlogram): too few lags leave dynamics
    in the errors and bias the other coefficients when a lagged dependent variable is present. A criterion at its
    minimum at the largest lag tried suggests trying a larger maximum.
    """
    maturity: ClassVar[str] = "stable"

    topics: ClassVar[tuple[str, ...]] = ('least-squares',)

    formula: Annotated[str, Widget("formula", help="the equation without the lags searched, e.g. dlog(c) ~ dlog(y)")]
    of: Annotated[str, Widget("text", help="the variables whose lags are added, comma-separated; empty = the left-hand side")] = ""
    max_lags: Annotated[int, Widget("number", min=1, max=24,
                                    help="longest lag tried; the common sample starts after it, so a large maximum costs observations")] = 8
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    name: str = "lag_search"
    weights: Annotated[str, Widget("series", depends_on="data", advanced=True, group="Sample",
                                   help="weighted least squares for every lag length: weights proportional to 1 / error "
                                        "variance; empty = none")] = ""
    where: Annotated[str, Widget("text", advanced=True, group="Sample",
                                 help="a condition on the rows, kept for every lag length, e.g. recession == 0 and year "
                                      ">= 1990; empty = all rows")] = ""

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref
        from ..estimation import Equation

        of = [v.strip() for v in self.of.split(",") if v.strip()]
        options: dict[str, Any] = {"of": of} if of else {}
        if self.where.strip():
            options["where"] = self.where.strip()
        if self.weights:
            options["weights"] = self.weights
        return make_call("pymetrix:equation.select_lags", Equation(self.formula), output=self.name, recorded_by=self.command_id,
                         data=Ref(self.data), max_lags=self.max_lags, **options)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Estimate/VAR lag selection...")
@dataclass(frozen=True)
class VARLagOrder(Command):
    """Information criteria for choosing a VAR's lag length.

    All lag lengths up to the maximum are compared on the same sample. For a panel VAR give its entity axis (under
    Advanced): Andrews and Lu's MBIC, MAIC and MQIC from Hansen's J, with the same instruments for every lag length.

    The criteria often disagree: BIC and HQ choose fewer lags than AIC and FPE, and in VARs with several variables
    a few extra lags cost many parameters. Short lags may leave serial correlation in the residuals (check it with a
    portmanteau test on the fitted VAR, Test > Run test); long lags make impulse responses noisy. For
    quarterly data, four lags is a common check on whatever the criteria choose.

    Model VECM compares the lags of the differences instead (0 to the maximum), in the deterministic case chosen, as
    VECM lag selection… did until 0.1.0a30: p lags in a VAR in levels correspond to p - 1 here. Choose the lags
    before the cointegrating rank: Johansen's tests depend on them.
    """
    maturity: ClassVar[str] = "stable"

    topics: ClassVar[tuple[str, ...]] = ('var', 'cointegration')
    form_order: ClassVar[tuple[str, ...]] = ("model",)

    variables: Annotated[str, Widget("series", depends_on="data", multiple=True)]
    max_lags: Annotated[int, Widget("number", min=1, max=24,
                                    help="longest lag compared (of the differences, for a VECM); all lengths use the sample this "
                                         "allows, so it costs observations")] = 8
    exog: Annotated[str, Widget("text", help="exogenous expressions (optional)", advanced=True)] = ""
    trend: Annotated[Literal["c", "ct", "n"], Widget("", show_if=("model", ("VAR",)))] = "c"
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    name: str = "lag_order"
    by: Annotated[str, Widget("text", advanced=True, show_if=("model", ("VAR",)),
                              help="a panel's entity axis, for a panel VAR (Andrews and Lu's criteria)")] = ""
    # 0.1.0a30: a VECM's lags, as VECM lag selection… had them (steps saved before are of a VAR)
    model: Annotated[Literal["VAR", "VECM"], Widget("choice", help="a VAR in levels, or a VECM: the lags of its differences, "
                                                                   "chosen before the cointegrating rank")] = "VAR"
    deterministic: Annotated[Case, Widget("", label="Deterministic case", show_if=("model", ("VECM",)))] = "unrestricted constant (case 3)"
    exog_coint: Annotated[str, Widget("text", advanced=True, show_if=("model", ("VECM",)))] = ""
    seasons: Annotated[int, Widget("number", min=0, max=52, advanced=True, show_if=("model", ("VECM",)))] = 0

    def _vecm(self) -> VECMLagOrder:
        return VECMLagOrder(self.variables, max_lags=self.max_lags, deterministic=self.deterministic, data=self.data,
                            name=self.name, exog=self.exog, exog_coint=self.exog_coint, seasons=self.seasons)

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        if self.model == "VECM":
            from dataclasses import replace

            return replace(self._vecm().to_call(), source=self.command_id)  # recorded by this dialog
        spec, _ = _var_spec(self.variables, "aic", self.max_lags, self.exog, self.trend, self.by)
        return make_call("pymetrix:var.select_order", spec, output=self.name, recorded_by=self.command_id, data=Ref(self.data))

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


def _identified_call(session: Session, cmd: Any) -> tuple[Any, type]:
    """What impulse responses and decompositions are computed on: the VAR or VECM by name, or a call identifying it;
    and its class."""
    from ..calls import method_call
    from ..codec import Ref

    _, identification = _identified(cmd)
    cls = type(session[cmd.var])
    return (Ref(cmd.var) if identification is None else method_call(cls, "identify", Ref(cmd.var), scheme=identification)), cls


def _sign_text(text: str) -> dict[str, dict[str, str]]:
    """'supply: gy+, pi-; demand: gy+, pi+' → {"supply": {"gy": "+", "pi": "-"}, "demand": {"gy": "+", "pi": "+"}}."""
    out: dict[str, dict[str, str]] = {}
    for part in (p.strip() for p in text.replace("\n", ";").split(";") if p.strip()):
        shock, colon, rest = part.partition(":")
        if not colon or not shock.strip():
            raise SpecificationError(f"{part!r}: write each shock as name: variable+, variable-")
        signs = {}
        for item in (i.strip() for i in rest.split(",") if i.strip()):
            if item[-1] not in "+-" or not item[:-1].strip():
                raise SpecificationError(f"{item!r}: end each variable with + or -")
            signs[item[:-1].strip()] = item[-1]
        out[shock.strip()] = signs
    if not out:
        raise SpecificationError("give at least one shock and the signs of its responses")
    return out


def _major_text(text: str) -> dict[str, dict[str, str]]:
    """'monetary: 1979M10 ff, 1980M5 ff' → {"monetary": {"1979M10": "ff", "1980M5": "ff"}}."""
    out: dict[str, dict[str, str]] = {}
    for part in (p.strip() for p in text.replace("\n", ";").split(";") if p.strip()):
        shock, colon, rest = part.partition(":")
        if not colon or not shock.strip():
            raise SpecificationError(f"{part!r}: write each shock as name: date variable, date variable")
        events = {}
        for item in (i.split() for i in rest.split(",") if i.strip()):
            if len(item) != 2:
                raise SpecificationError(f"{' '.join(item)!r}: give a date and the variable the shock moved most, e.g. 1979M10 ff")
            events[item[0]] = item[1]
        out[shock.strip()] = events
    return out


def _zero_text(text: str) -> dict[str, list[str]]:
    """'monetary: gy, pi; demand: r' → {"monetary": ["gy", "pi"], "demand": ["r"]}."""
    out: dict[str, list[str]] = {}
    for part in (p.strip() for p in text.replace("\n", ";").split(";") if p.strip()):
        shock, colon, rest = part.partition(":")
        if not colon or not shock.strip():
            raise SpecificationError(f"{part!r}: write each shock as name: variable, variable")
        names = [v.strip() for v in rest.split(",") if v.strip()]
        if not names:
            raise SpecificationError(f"{part!r}: name the variables the shock does not move")
        out[shock.strip()] = names
    return out


_SIGN_OPTIONS = (("rotations", "rotations", 1000), ("max_tries", "max_tries", 200_000), ("sign_seed", "seed", 0))


def _identified(cmd: Any) -> tuple[str, Any]:
    var = cmd.var
    if cmd.scheme == "LongRun":
        return f"{var}.identify(LongRun())", LongRun()
    if cmd.scheme == "SignRestrictions":
        from ..var import SignRestrictions

        zeros = {f: _zero_text(getattr(cmd, f, "")) for f in ("zeros", "long_run_zeros") if getattr(cmd, f, "").strip()}
        restrictions = _sign_text(cmd.signs) if cmd.signs.strip() or not zeros else {}
        options: dict[str, Any] = {"horizon": cmd.sign_horizon} if cmd.sign_horizon else {}
        options.update({arg: getattr(cmd, f) for f, arg, d in _SIGN_OPTIONS if getattr(cmd, f) != d})
        if cmd.narrative_signs.strip():
            options["narrative_signs"] = _sign_text(cmd.narrative_signs)
        if cmd.narrative_major.strip():
            options["narrative_major"] = _major_text(cmd.narrative_major)
        options.update(zeros)
        extra = "".join(f", {k}={v!r}" for k, v in options.items())
        return f"{var}.identify(SignRestrictions({restrictions!r}{extra}))", SignRestrictions(restrictions, **options)
    if cmd.scheme in ("MaxShare", "News"):
        from ..var import MaxShare

        scheme = MaxShare(cmd.share_variable.strip(), horizon=cmd.share_horizon, start=cmd.share_start, zero_impact=cmd.scheme == "News")
        extra = "".join(f", {k}={v!r}" for k, v, d in (("horizon", scheme.horizon, 40), ("start", scheme.start, 0),
                                                       ("zero_impact", scheme.zero_impact, False)) if v != d)
        return f"{var}.identify(MaxShare({scheme.variable!r}{extra}))", scheme
    if cmd.scheme in ("Heteroskedasticity", "Generalised"):  # not an identify(...) scheme: see _structural_call
        return var, None
    if _names(cmd.ordering):
        return f"{var}.identify(Cholesky({_names(cmd.ordering)!r}))", Cholesky(_names(cmd.ordering))
    return var, None


# --- more identification and more VAR types in the impulse-response and decomposition dialogs (dlg/var) ---

_SCHEME_HELP = ("Cholesky (recursive, by Ordering), LongRun (Blanchard-Quah), SignRestrictions (Sign restrictions, and any "
                "Zero restrictions), "
                "MaxShare (the shock explaining most of a variable's forecast-error variance), News (the same, with no "
                "effect on impact), Heteroskedasticity (Rigobon: shifts in the shocks' variances at Variance regime breaks)")
_SCHEME_HELP_HD = _SCHEME_HELP.rpartition(", Heteroskedasticity")[0]  # historical decompositions: no Rigobon scheme
_SHARE_SCHEMES = ("MaxShare", "News")
_RECURSIVE_ONLY = ("FittedBVARSV", "FittedMSVAR", "FittedQuantileVAR")  # their own recursive responses


def _scheme_problems(cmd: Any, session: Session, decomposition: str = "") -> list[str]:
    """What is wrong with the identification asked for, given the object it is asked of."""
    problems = _sign_problems(cmd)
    obj = session.objects.get(cmd.var)
    kind = type(obj).__name__
    if kind in _RECURSIVE_ONLY:
        if kind == "FittedQuantileVAR" and decomposition == "historical decomposition":
            return ["a quantile VAR has no historical decomposition (its quantile residuals are not centred, so there is no "
                    "clean split into a baseline and shocks): use its responses or variance decomposition"]
        if cmd.scheme != "Cholesky" or _names(cmd.ordering):
            return [f"a {kind[6:]}'s responses are recursive in its own order: choose Cholesky with Ordering empty"]
        return problems
    from ..var import FittedVAR

    if cmd.scheme in _SHARE_SCHEMES:
        if not cmd.share_variable.strip():
            problems.append("max share: name the variable whose forecast-error variance the shock explains, e.g. tfp")
        elif obj is not None and cmd.share_variable.strip() not in getattr(obj, "variables", ()):
            problems.append(f"max share: {cmd.share_variable.strip()!r} is not a variable of {cmd.var}")
        if cmd.share_start > cmd.share_horizon:
            problems.append("max share: the first horizon is after the last")
    if cmd.scheme == "Heteroskedasticity" and not _names(cmd.breaks):
        problems.append("heteroskedasticity: give the first period of each new variance regime, e.g. 1984Q1")
    if cmd.scheme in (*_SHARE_SCHEMES, "Heteroskedasticity", "Generalised") and obj is not None and not isinstance(obj, FittedVAR):
        problems.append(f"{cmd.scheme} identification is for VARs; a {kind} takes Cholesky")
    return problems


_MODEL_DEFAULT = "Model default"
_COVERAGE_HELP = ("probability the bands cover; empty = the model's own default: 0.68 for a BVAR with stochastic volatility "
                  "or a Markov-switching VAR, 0.95 for the others")


def _own_arguments(cmd: Any, kind: str, method: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """The arguments of a BVAR-SV's, MS-VAR's or quantile VAR's own irf, fevd or historical_decomposition: Period and
    the bands' coverage (BVAR-SV), Regime (MS-VAR); a BVAR-SV's historical decomposition uses every period's
    volatilities and the first Draws posterior draws (0: all), an MS-VAR's the most likely regime path. An MS-VAR's
    bands take Draws (0: none), Coverage and Seed: draws of its parameters from the estimates' asymptotic normal."""
    own = {"periods": arguments["periods"]} if "periods" in arguments else {}
    coverage = {"coverage": cmd.coverage} if getattr(cmd, "coverage", None) is not None else {}  # empty: the model's own
    if kind == "FittedBVARSV":
        own.update(coverage)
        if method == "historical_decomposition":
            own.update({"draws": cmd.draws} if cmd.draws else {})
        elif cmd.period.strip():
            own["period"] = cmd.period.strip()
    elif kind == "FittedQuantileVAR" and method == "fevd" and getattr(cmd, "generalised", False):
        own["generalised"] = True
    elif kind == "FittedMSVAR":
        if method != "historical_decomposition":
            own["regime"] = cmd.regime
        if getattr(cmd, "draws", 0):  # bands from draws of the parameters (asymptotic normal of the estimates); empty: none
            own.update(draws=cmd.draws, **coverage, **({"seed": cmd.seed} if cmd.seed else {}))
    return own


def _structural_call(session: Session, cmd: Any, method: str, **arguments: Any) -> Any:
    """The call of ``method`` (irf, fevd, historical_decomposition) under the dialog's identification: on the VAR as
    identified, on its heteroskedasticity SVAR, its generalised responses, or a BVAR-SV's, MS-VAR's or quantile VAR's
    own responses."""
    from ..calls import method_call
    from ..codec import Ref

    obj = session[cmd.var]
    kind = type(obj).__name__
    output = {"output": cmd.name, "recorded_by": cmd.command_id}
    if kind in _RECURSIVE_ONLY:
        return method_call(type(obj), method, Ref(cmd.var), **output, **_own_arguments(cmd, kind, method, arguments))
    if cmd.scheme == "Heteroskedasticity":
        from ..identification_extra import HeteroskedasticitySVAR

        hsvar = method_call(type(obj), "heteroskedasticity_svar", Ref(cmd.var), breaks=_names(cmd.breaks))
        keep = {k: v for k, v in arguments.items() if k in ("periods", "cumulative")}
        return method_call(HeteroskedasticitySVAR, method, hsvar, **output, **keep)
    if cmd.scheme == "Generalised":
        return method_call(type(obj), "girf", Ref(cmd.var), **output, **arguments)
    receiver, cls = _identified_call(session, cmd)
    return method_call(cls, method, receiver, **output, **arguments)


@positional()
@command(menu="Estimate/Impulse responses...")
@dataclass(frozen=True)
class ImpulseResponse(Command):
    """Impulse responses of a VAR or VECM, with bootstrap bands.

    Choose the identification scheme: Cholesky orders shocks as the variables are ordered; LongRun imposes
    Blanchard-Quah long-run restrictions; SignRestrictions names shocks by the signs of their responses
    (supply: gy+, pi-; demand: gy+, pi+), holding on impact and for the periods after given; Zeros adds the variables a
    shock does not move on impact (monetary: gy, pi), with the signs or alone (Arias, Rubio-Ramírez and Waggoner's
    zero and sign restrictions). MaxShare identifies one shock as the one explaining most of a variable's
    forecast-error variance up to a horizon (Uhlig; Francis et al.), News the same with no effect on that variable on
    impact (Barsky and Sims); Heteroskedasticity identifies every shock by the change in their variances at the
    Breaks (Rigobon; no bands); Generalised gives Pesaran and Shin's ordering-free responses. Bayesian VARs with
    stochastic volatility, Markov-switching and quantile VARs give their own recursive responses (Cholesky, in their
    order): at Period's volatilities, in Regime, or at the quantile fitted (a Markov-switching VAR's bands: Draws draws
    of its parameters from the estimates' asymptotic normal distribution). Tick Cumulative for variables in differences.
    Draws and Coverage left empty follow the model's own defaults, as from Python: 500 draws and 0.95 bands for a VAR
    or panel VAR, no bands for a VECM or Markov-switching VAR, 0.68 bands over the posterior for a BVAR with
    stochastic volatility.

    Cholesky responses depend on the ordering: the first variable responds on impact to its own shock only, the last
    to all of them. Try other plausible orderings; conclusions that change with it rest on the ordering, not the
    data. Responses are to one-standard-deviation shocks unless Orthogonal is unticked. Bands are percentile bands:
    a parametric bootstrap for a VAR, a residual bootstrap for a VECM, posterior draws for a Bayesian VAR. Under
    sign restrictions the response shown is the pointwise median of the accepted rotations, which need not come
    from any single one, and the bands describe the identified set as well as sampling uncertainty. A stationary
    VAR's responses die out; a VECM's responses are of levels, and permanent shocks have lasting effects.

    The Bootstrap group (Advanced) chooses another bootstrap for a VAR's or VECM's bands: residual, wild (for
    heteroskedastic errors), block (for dependent errors), parametric or, for VARs, pairs; Kilian's bias correction
    and the fixed design for VARs; percentile or Hall's bands. A VECM is rebuilt with its rank held. A panel VAR's
    bands come from draws of its coefficients; its one bootstrap is pairs: whole entities resampled and the panel VAR
    estimated again on each draw, with percentile or Hall's bands (fit with as many instrument lags as lags). The
    result's Bootstrap tab gives the procedure, the draws used and any failures.
    """

    schema_version: ClassVar[int] = 2  # 2: Draws and Coverage empty = the model's own default (were 500 and 0.95)
    maturity: ClassVar[str] = "stable"
    example: ClassVar[str] = """
        from pymetrix import VAR, Cholesky, Dataset

        data = Dataset.example("sample_macro").derive(dy="400*dlog(y)", dc="400*dlog(c)", di="400*dlog(i)")
        var = VAR(["dy", "dc", "di"], lags=2).fit(data)
        irf = var.irf(12, draws=200)   # Cholesky in the VAR's order; bands from 200 bootstrap draws (dialog: as the model, 500)
        irf.to_frame()                 # a column "response <- shock" for each pair, with its lower and upper band
        # another ordering, and responses summed over horizons (for variables in differences)
        var.identify(Cholesky(["di", "dy", "dc"])).irf(12, cumulative=True, draws=200)
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Graph", ("a panel per response and shock with its band; where the band includes zero the response is not "
                   "clearly different from zero")),
        ("Selected horizons", ("the responses at selected horizons, a column 'response <- shock' for each pair; the "
                               "notes give the identification and the bands' source")),
        ("All horizons", "every horizon, with each response's lower and upper band"),
        ("Coverage", ("95% by default: pointwise percentile bands, not joint bands for the whole path; 68% bands are "
                      "narrower and also common")),
        ("Heatmap", "every response to every shock by horizon, coloured on a scale symmetric about zero"),
    )

    topics: ClassVar[tuple[str, ...]] = ('var', 'structural-var', 'large-and-switching-vars', 'bootstrap-bands')

    var: Annotated[str, Widget("object", source="FittedVAR,FittedVECM,FittedPanelVAR,FittedBVARSV,FittedMSVAR,FittedQuantileVAR")]
    periods: Annotated[int, Widget("number", min=1, max=400,
                                   help="periods after the shock to trace; several years of the data's frequency to see responses die out")] = 20
    scheme: Annotated[Literal["Cholesky", "LongRun", "SignRestrictions", "MaxShare", "News", "Heteroskedasticity", "Generalised"],
                      Widget("", help=_SCHEME_HELP + "; or ordering-free (Pesaran and Shin's generalised responses of a linear VAR; for "
                                                         "a nonlinear model's, Nonlinear impulse responses…)")] = "Cholesky"
    ordering: Annotated[str, Widget("text", help="Cholesky order, most exogenous first; empty = VAR order", show_if=("scheme", ("Cholesky",)))] = ""
    signs: Annotated[str, Widget("text", help="each shock and the signs of its responses: supply: gy+, pi-; demand: gy+, pi+",
                                 show_if=("scheme", ("SignRestrictions",)))] = ""
    sign_horizon: Annotated[int, Widget("number", min=0, max=40, help="the signs hold on impact and for this many periods after",
                                        show_if=("scheme", ("SignRestrictions",)))] = 0
    zeros: Annotated[str, Widget("text", help="zero restrictions on impact: each shock and the variables it does not move, e.g. monetary: gy, pi",
                                 show_if=("scheme", ("SignRestrictions",)))] = ""
    long_run_zeros: Annotated[str, Widget("text", advanced=True, show_if=("scheme", ("SignRestrictions",)),
                                          help="zero restrictions in the long run (cumulated responses), e.g. demand: gy")] = ""
    share_variable: Annotated[str, Widget("text", show_if=("scheme", ("MaxShare", "News")),
                                          help="the variable whose forecast-error variance the shock explains most of, e.g. tfp")] = ""
    share_horizon: Annotated[int, Widget("number", min=0, max=400, show_if=("scheme", ("MaxShare", "News")),
                                         help="the share is of the forecast-error variance up to this horizon, e.g. 40 quarters")] = 40
    share_start: Annotated[int, Widget("number", min=0, max=400, advanced=True, show_if=("scheme", ("MaxShare", "News")),
                                       help="max share: the first horizon counted (0: impact)")] = 0
    breaks: Annotated[str, Widget("text", show_if=("scheme", ("Heteroskedasticity",)),
                                  help="the first period of each new variance regime, e.g. 1984Q1 (two dates: three regimes)")] = ""
    cumulative: bool = False
    draws: Annotated[int | None, Widget("number", advanced=True, min=0, max=10000, step=100, empty=_MODEL_DEFAULT,
                                        help="bootstrap replications (or posterior draws for a Bayesian VAR, parameter draws "
                                             "of a Markov-switching VAR) for bands; 0 = none; empty = the model's own "
                                             "default (500 for a VAR or panel VAR, none for a VECM or Markov-switching VAR)")] = None
    name: str = "irf"
    orthogonal: Annotated[bool, Widget("checkbox", advanced=True, help="untick for responses to unit reduced-form shocks")] = True
    coverage: Annotated[float | None, Widget("number", min=0.5, max=0.999, step=0.05, advanced=True, empty=_MODEL_DEFAULT,
                                             help=_COVERAGE_HELP)] = None
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True,
                                help="seed of the bootstrap or posterior draws; bands that move with it need more draws")] = 0
    rotations: Annotated[int, Widget("number", min=10, max=100_000, step=100, advanced=True, show_if=("scheme", ("SignRestrictions",)),
                                     help="sign restrictions: rotations accepted")] = 1000
    max_tries: Annotated[int, Widget("number", min=1000, max=10_000_000, step=10_000, advanced=True, show_if=("scheme", ("SignRestrictions",)),
                                     help="sign restrictions: rotations tried before giving up")] = 200_000
    sign_seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, show_if=("scheme", ("SignRestrictions",)),
                                     help="sign restrictions: random seed of the rotations")] = 0
    narrative_signs: Annotated[str, Widget("text", advanced=True, show_if=("scheme", ("SignRestrictions",)),
                                           help="narrative restrictions: the shock's sign in named periods, e.g. monetary: 1979M10+, 1990M12-")] = ""
    narrative_major: Annotated[str, Widget("text", advanced=True, show_if=("scheme", ("SignRestrictions",)),
                                           help="narrative restrictions: the variable the shock moved most, e.g. monetary: 1979M10 ff")] = ""
    period: Annotated[str, Widget("period", advanced=True, group="BVAR-SV and MS-VAR",
                                  help="BVAR with stochastic volatility: the period whose volatilities size the shocks (empty: the last)")] = ""
    regime: Annotated[int, Widget("number", min=0, max=9, advanced=True, group="BVAR-SV and MS-VAR",
                                  help="Markov-switching VAR: the regime whose dynamics and covariance give the responses (0: the first)")] = 0
    bootstrap_kind: Annotated[Literal["model default", "residual", "wild", "block", "parametric", "pairs"],
                              Widget("choice", advanced=True, group="Bootstrap",
                                     help="how the bands' draws are made: model default (a VAR's parametric bootstrap, a VECM's "
                                          "residual one), residual, wild (heteroskedastic errors), block (dependent errors), "
                                          "parametric (Gaussian) or pairs (VARs; a panel VAR's only bootstrap: whole entities resampled)")] = "model default"
    block_length: Annotated[int, Widget("number", min=0, max=400, advanced=True, group="Bootstrap", show_if=("bootstrap_kind", ("block",)),
                                        help="block bootstrap: periods in a block; 0 = automatic (5.03 T^(1/4))")] = 0
    wild_dist: Annotated[Literal["rademacher", "mammen", "normal"], Widget("choice", advanced=True, group="Bootstrap",
                                                                           show_if=("bootstrap_kind", ("wild",)),
                                                                           help="wild bootstrap: the multipliers, Rademacher (plus or minus one), Mammen's or normal")] = "rademacher"
    bias_correct: Annotated[bool, Widget("checkbox", advanced=True, group="Bootstrap",
                                         help="Kilian's bias correction of the VAR's coefficients before and in the bootstrap (VARs)")] = False
    bootstrap_design: Annotated[Literal["recursive", "fixed"], Widget("choice", advanced=True, group="Bootstrap",
                                                                      help="recursive rebuilds each series from its first values; fixed keeps the lagged data (VARs)")] = "recursive"
    band_type: Annotated[Literal["percentile", "hall"], Widget("choice", advanced=True, group="Bootstrap",
                                                               help="percentile bands, or Hall's (the draws reflected about the estimate)")] = "percentile"

    def _options(self, vecm: bool = False) -> dict[str, Any]:
        options: dict[str, Any] = {}
        if self.cumulative:
            options["cumulative"] = True
        if not self.orthogonal:
            options["orthogonal"] = False
        if self.draws is not None:  # empty: the model's own default (a VAR's 500, a VECM's none)
            options["draws"] = self.draws
        bands = self.draws if self.draws is not None else not vecm
        if bands and self.coverage is not None:
            options["coverage"] = self.coverage
        if bands and self.seed:
            options["seed"] = self.seed
        setting = _bootstrap_setting(self, vecm) if bands else None
        if setting is not None:
            options["bootstrap"] = setting
        return options

    def validate(self, session: Session) -> list[str]:
        return _scheme_problems(self, session) + _bootstrap_problems(self, session)

    def to_call(self, session: Session) -> Any:
        from ..vecm import FittedVECM

        vecm = isinstance(session[self.var], FittedVECM)
        options = self._options(vecm=vecm)
        if vecm and not self.draws:
            options.pop("draws", None)  # its default: none
        if self.scheme == "Generalised":
            options.pop("orthogonal", None)
            return _structural_call(session, self, "girf", periods=self.periods, **options)
        return _structural_call(session, self, "irf", periods=self.periods, **options)

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        target, _ = _identified(self)
        opts = _option_code(self._options())
        if self.scheme == "Heteroskedasticity":
            cumulative = ", cumulative=True" if self.cumulative else ""
            return f"{self.name} = {self.var}.heteroskedasticity_svar({_names(self.breaks)!r}).irf({self.periods}{cumulative})"
        if self.scheme == "Generalised":
            return f"{self.name} = {self.var}.girf({self.periods}{opts.replace(', orthogonal=False', '')})"
        return f"{self.name} = {target}.irf({self.periods}{opts})"


def _option_code(options: dict[str, Any]) -> str:
    """``, key=value`` for each option, settings objects (a Bootstrap) as code."""
    from ..calls import python_code

    return "".join(f", {k}={python_code(v) if is_dataclass(v) else repr(v)}" for k, v in options.items())


def _bootstrap_changed(cmd: Any) -> bool:
    return (cmd.bootstrap_kind != "model default" or bool(cmd.block_length) or cmd.wild_dist != "rademacher" or cmd.bias_correct
            or cmd.bootstrap_design != "recursive" or cmd.band_type != "percentile")


def _bootstrap_setting(cmd: Any, vecm: bool = False) -> Any:
    """The dialog's Bootstrap group as a ``Bootstrap(...)``, or None when every field is at its default (the model's own
    bootstrap, as before). Its draws and seed are the dialog's Draws and Seed."""
    if not _bootstrap_changed(cmd):
        return None
    from ..bootstrap import Bootstrap

    kind = cmd.bootstrap_kind if cmd.bootstrap_kind != "model default" else ("residual" if vecm else "parametric")
    return Bootstrap(kind, block_length=cmd.block_length or None, wild_dist=cmd.wild_dist, bias_correct=cmd.bias_correct,
                     design=cmd.bootstrap_design, interval=cmd.band_type)


def _bootstrap_problems(cmd: Any, session: Session, what: str = "responses") -> list[str]:
    """What is wrong with the Bootstrap group for the object the dialog acts on."""
    if not _bootstrap_changed(cmd) or cmd.var not in session.objects:
        return []
    from ..var import FittedVAR
    from ..vecm import FittedVECM

    obj = session.objects[cmd.var]
    kind = type(obj).__name__
    if isinstance(obj, FittedVECM):
        if what != "responses":
            return [f"bootstrap settings for a VECM's {what} are not available yet: leave the Bootstrap group at its defaults"]
        problems = []
        if cmd.bootstrap_kind == "pairs" or cmd.bootstrap_design == "fixed":
            problems.append("a VECM's bootstrap rebuilds the series from the VECM: choose residual, wild, block or parametric, recursive design")
        if cmd.bias_correct:
            problems.append("bias correction is for VARs: untick it for a VECM")
        return problems
    if kind == "FittedPanelVAR":
        return _panel_bootstrap_problems(cmd, obj)
    if kind != "FittedVAR" or not isinstance(obj, FittedVAR):
        return [f"the Bootstrap group is for VARs and VECMs; a {kind}'s bands come from its own draws: leave it at its defaults"]
    problems = []
    if cmd.bias_correct and (cmd.bootstrap_design == "fixed" or cmd.bootstrap_kind == "pairs"):
        problems.append("bias correction needs the recursive design (and not pairs)")
    if cmd.scheme == "SignRestrictions" and (cmd.band_type != "percentile" or what != "responses"):
        problems.append("under sign restrictions the bands are percentile bands over the draws, for responses only")
    return problems


def _panel_bootstrap_problems(cmd: Any, obj: Any) -> list[str]:
    """The Bootstrap group for a panel VAR: pairs only (whole entities resampled and the panel VAR estimated again),
    with percentile or Hall's bands, refused as ``FittedPanelVAR._entity_bootstrap`` refuses the rest."""
    if cmd.bootstrap_kind == "model default":
        return ["a panel VAR's bands come from draws of its coefficients unless the Bootstrap kind is pairs (whole entities "
                "resampled): choose pairs, or leave the Bootstrap group at its defaults"]
    if cmd.bootstrap_kind != "pairs":
        return [f"a panel VAR's bootstrap is 'pairs' (whole entities resampled, then re-estimated); not {cmd.bootstrap_kind!r}: "
                "its residuals, transformed by forward orthogonal deviations or demeaning, cannot be resampled or rebuilt "
                "period by period"]
    problems = []
    if cmd.bias_correct or cmd.block_length or cmd.bootstrap_design != "recursive":
        problems.append("a panel VAR's pairs bootstrap resamples entities: it takes no bias correction, blocks or design")
    if cmd.draws == 0:  # empty: the panel VAR's own 500
        problems.append("bootstrap bands need draws: give Draws above 0")
    if getattr(obj, "levels", None) is None:
        problems.append("this panel VAR was fitted before it kept its data: fit it again to bootstrap it")
    elif obj.transform == "fod" and obj.instrument_lags != obj.lags:
        problems.append("the pairs bootstrap rebuilds each entity from the rows the fit kept, which hold its lags only: fit "
                        "with instrument_lags equal to lags (the default) to bootstrap it")
    return problems


def _sign_problems(cmd: Any) -> list[str]:
    if cmd.scheme != "SignRestrictions":
        return []
    try:
        _identified(cmd)
    except (ValueError, SpecificationError) as exc:
        return [f"sign restrictions: {exc}"]
    return []


@positional()
@command(menu="Estimate/Variance decomposition...")
@dataclass(frozen=True)
class VarianceDecomposition(Command):
    """Forecast-error variance decomposition of a VAR or VECM.

    The share of each variable's forecast-error variance due to each identified shock, by horizon.

    The shares, in per cent, add up to 100 for every variable at each horizon. Short horizons show what moves a
    variable now, long ones what drives its fluctuations; for a stationary VAR the shares settle as the horizon grows. The shares
    depend on the identification as much as the responses do: under Cholesky the first variable's own shock
    explains all of its variance on impact by construction. A shock that explains little of a variable's variance
    can still have a significant response; the two answer different questions.

    Under MaxShare or News the first shock is the one identified (its share of the chosen variable is as large as any
    shock's can be over those horizons) and the others only complete the decomposition; under Heteroskedasticity the
    shares are those of the first variance regime, where every shock has unit variance.

    A Bayesian VAR with stochastic volatility gives the shares with the volatilities of Period (empty: the last),
    posterior means with Coverage bands over the draws; a Markov-switching VAR those of Regime, held fixed over the
    horizon, with Coverage bands over Draws draws of its parameters from the estimates' asymptotic normal distribution
    (0: none); a quantile VAR those of its quantile system with the covariance of its quantile residuals (Ando,
    Greenwood-Nimmo and Shin's quantile connectedness, orthogonalised). All three are recursive in the VAR's order:
    choose Cholesky with Ordering empty.

    A point-identified VAR's shares get Coverage bands from a bootstrap when the Bootstrap group (Advanced) names a
    kind: residual, wild, block, parametric or pairs, with Draws draws (0: 500) and Seed.
    Coverage left empty follows the model's own default: 0.68 for a BVAR with stochastic volatility or a
    Markov-switching VAR, 0.95 for a VAR.
    """

    schema_version: ClassVar[int] = 2  # 2: Coverage empty = the model's own default (was 0.68)
    maturity: ClassVar[str] = "stable"
    example: ClassVar[str] = """
        from pymetrix import VAR, Cholesky, Dataset

        data = Dataset.example("sample_macro").derive(dy="400*dlog(y)", dc="400*dlog(c)", di="400*dlog(i)")
        var = VAR(["dy", "dc", "di"], lags=2).fit(data)
        fevd = var.fevd(12)            # Cholesky in the VAR's order, horizons 1 to 12
        fevd.table("dy")               # % of dy's forecast-error variance due to each shock, by horizon; rows add to 100
        var.identify(Cholesky(["di", "dy", "dc"])).fevd(12).table("dy")   # the same under another ordering
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Decomposition", ("per cent of each variable's forecast-error variance due to each shock, columns 'variable: "
                           "shock', at horizons 1 (impact) onwards")),
        ("A tab per variable", "the same shares for that variable alone; each row adds to 100"),
        ("Heatmap", "the shares at the last horizon, every variable and shock at once"),
        ("fevd.table(variable)", "the variable's shares by horizon, for use in code"),
    )

    topics: ClassVar[tuple[str, ...]] = ('var', 'structural-var', 'large-and-switching-vars', 'bootstrap-bands')

    var: Annotated[str, Widget("object", source="FittedVAR,FittedVECM,FittedBVARSV,FittedMSVAR,FittedQuantileVAR")]
    periods: Annotated[int, Widget("number", min=1, max=400, help="forecast horizons decomposed, 1 to this; long enough for the shares to settle")] = 20
    scheme: Annotated[Literal["Cholesky", "LongRun", "SignRestrictions", "MaxShare", "News", "Heteroskedasticity"],
                      Widget("", help=_SCHEME_HELP)] = "Cholesky"
    ordering: Annotated[str, Widget("text", help="Cholesky order, most exogenous first; empty = VAR order", show_if=("scheme", ("Cholesky",)))] = ""
    signs: Annotated[str, Widget("text", help="each shock and the signs of its responses: supply: gy+, pi-; demand: gy+, pi+",
                                 show_if=("scheme", ("SignRestrictions",)))] = ""
    sign_horizon: Annotated[int, Widget("number", min=0, max=40, help="the signs hold on impact and for this many periods after",
                                        show_if=("scheme", ("SignRestrictions",)))] = 0
    zeros: Annotated[str, Widget("text", help="zero restrictions on impact: each shock and the variables it does not move, e.g. monetary: gy, pi",
                                 show_if=("scheme", ("SignRestrictions",)))] = ""
    long_run_zeros: Annotated[str, Widget("text", advanced=True, show_if=("scheme", ("SignRestrictions",)),
                                          help="zero restrictions in the long run (cumulated responses), e.g. demand: gy")] = ""
    share_variable: Annotated[str, Widget("text", show_if=("scheme", ("MaxShare", "News")),
                                          help="the variable whose forecast-error variance the shock explains most of, e.g. tfp")] = ""
    share_horizon: Annotated[int, Widget("number", min=0, max=400, show_if=("scheme", ("MaxShare", "News")),
                                         help="the share is of the forecast-error variance up to this horizon, e.g. 40 quarters")] = 40
    share_start: Annotated[int, Widget("number", min=0, max=400, advanced=True, show_if=("scheme", ("MaxShare", "News")),
                                       help="max share: the first horizon counted (0: impact)")] = 0
    breaks: Annotated[str, Widget("text", show_if=("scheme", ("Heteroskedasticity",)),
                                  help="the first period of each new variance regime, e.g. 1984Q1 (two dates: three regimes)")] = ""
    name: str = "fevd"
    rotations: Annotated[int, Widget("number", min=10, max=100_000, step=100, advanced=True, show_if=("scheme", ("SignRestrictions",)),
                                     help="sign restrictions: rotations accepted")] = 1000
    max_tries: Annotated[int, Widget("number", min=1000, max=10_000_000, step=10_000, advanced=True, show_if=("scheme", ("SignRestrictions",)),
                                     help="sign restrictions: rotations tried before giving up")] = 200_000
    sign_seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, show_if=("scheme", ("SignRestrictions",)),
                                     help="sign restrictions: random seed of the rotations")] = 0
    narrative_signs: Annotated[str, Widget("text", advanced=True, show_if=("scheme", ("SignRestrictions",)),
                                           help="narrative restrictions: the shock's sign in named periods, e.g. monetary: 1979M10+, 1990M12-")] = ""
    narrative_major: Annotated[str, Widget("text", advanced=True, show_if=("scheme", ("SignRestrictions",)),
                                           help="narrative restrictions: the variable the shock moved most, e.g. monetary: 1979M10 ff")] = ""
    period: Annotated[str, Widget("period", advanced=True, group="BVAR-SV and MS-VAR",
                                  help="BVAR with stochastic volatility: the period whose volatilities size the shocks (empty: the last)")] = ""
    coverage: Annotated[float | None, Widget("number", min=0.5, max=0.999, step=0.05, advanced=True, group="BVAR-SV and MS-VAR",
                                             empty=_MODEL_DEFAULT, help=_COVERAGE_HELP)] = None
    regime: Annotated[int, Widget("number", min=0, max=9, advanced=True, group="BVAR-SV and MS-VAR",
                                  help="Markov-switching VAR: the regime held fixed over the horizon (0: the first)")] = 0
    draws: Annotated[int, Widget("number", min=0, max=10000, step=100, advanced=True, group="BVAR-SV and MS-VAR",
                                 help="Markov-switching VAR: draws of the parameters for bands; 0 = none")] = 0
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, group="BVAR-SV and MS-VAR",
                                help="Markov-switching VAR: seed of the parameter draws")] = 0
    generalised: Annotated[bool, Widget("checkbox", advanced=True, group="Quantile VAR",
                                        help="quantile VAR: Pesaran and Shin's generalised decomposition, free of the order "
                                             "(Ando, Greenwood-Nimmo and Shin), rather than Cholesky")] = False
    bootstrap_kind: Annotated[Literal["model default", "residual", "wild", "block", "parametric", "pairs"],
                              Widget("choice", advanced=True, group="Bootstrap",
                                     help="how the bands' draws are made: model default (a VAR's parametric bootstrap, a VECM's "
                                          "residual one; for a VAR's shares, choose a kind for bands: Draws (0: 500) and Coverage), residual, wild (heteroskedastic errors), block (dependent errors), "
                                          "parametric (Gaussian) or pairs (VARs)")] = "model default"
    block_length: Annotated[int, Widget("number", min=0, max=400, advanced=True, group="Bootstrap", show_if=("bootstrap_kind", ("block",)),
                                        help="block bootstrap: periods in a block; 0 = automatic (5.03 T^(1/4))")] = 0
    wild_dist: Annotated[Literal["rademacher", "mammen", "normal"], Widget("choice", advanced=True, group="Bootstrap",
                                                                           show_if=("bootstrap_kind", ("wild",)),
                                                                           help="wild bootstrap: the multipliers, Rademacher (plus or minus one), Mammen's or normal")] = "rademacher"
    bias_correct: Annotated[bool, Widget("checkbox", advanced=True, group="Bootstrap",
                                         help="Kilian's bias correction of the VAR's coefficients before and in the bootstrap (VARs)")] = False
    bootstrap_design: Annotated[Literal["recursive", "fixed"], Widget("choice", advanced=True, group="Bootstrap",
                                                                      help="recursive rebuilds each series from its first values; fixed keeps the lagged data (VARs)")] = "recursive"
    band_type: Annotated[Literal["percentile", "hall"], Widget("choice", advanced=True, group="Bootstrap",
                                                               help="percentile bands, or Hall's (the draws reflected about the estimate)")] = "percentile"

    def _options(self) -> dict[str, Any]:
        """A VAR's bootstrap bands, when the Bootstrap group asks for them: Draws (0: 500), Coverage and Seed."""
        setting = _bootstrap_setting(self)
        if setting is None:
            return {}
        from dataclasses import replace as _replace

        setting = _replace(setting, draws=self.draws or None, seed=self.seed or None)
        return {"bootstrap": setting, **({"coverage": self.coverage} if self.coverage is not None else {})}

    def validate(self, session: Session) -> list[str]:
        problems = _scheme_problems(self, session, "variance decomposition")
        if self.generalised and type(session.objects.get(self.var)).__name__ != "FittedQuantileVAR":
            problems.append("the generalised decomposition here is for quantile VARs: untick Generalised")
        problems += _bootstrap_problems(self, session, "variance decomposition")
        if _bootstrap_changed(self) and self.scheme in ("SignRestrictions", "Heteroskedasticity"):
            problems.append("bootstrap bands of a variance decomposition are for point-identified VARs (not sign restrictions or heteroskedasticity)")
        return problems

    def to_call(self, session: Session) -> Any:
        return _structural_call(session, self, "fevd", periods=self.periods, **self._options())

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        if self.scheme == "Heteroskedasticity":
            return f"{self.name} = {self.var}.heteroskedasticity_svar({_names(self.breaks)!r}).fevd({self.periods})"
        target, _ = _identified(self)
        return f"{self.name} = {target}.fevd({self.periods}{', generalised=True' if self.generalised else ''}{_option_code(self._options())})"


@positional()
@command(menu="Estimate/Historical decomposition...")
@dataclass(frozen=True)
class HistoricalDecomposition(Command):
    """Historical decomposition of a VAR, VECM, panel VAR or proxy SVAR.

    Each variable over the estimation sample, split into the contributions of the identified shocks and the
    baseline (deterministic terms and initial conditions); the parts add up to the data.

    It answers which shocks drove a variable away from its baseline in a given episode, such as how much of a
    recession was monetary. The split depends on the identification, as impulse responses do; under sign restrictions
    one member of the identified set is used. Early in the sample the baseline carries most of the movement,
    because few past shocks have accumulated; read the decomposition from a few years in.

    Draws adds bands to each contribution: quantiles over a Bayesian VAR's posterior draws, over the identified set
    under sign (or zero and sign) restrictions, or over a point-identified VAR's parametric bootstrap (as its impulse
    responses' bands); the point decomposition stays as it is. Under MaxShare or News only
    the first shock is identified: the others' contributions are one way of splitting the rest.

    A panel VAR is decomposed entity by entity, its baseline starting from the entity's first lags with its fixed
    effect; Entity picks the one the window shows (hd.select(entity) another), and its bands come from draws of the
    coefficients (or, with Bootstrap kind pairs, from re-estimates on resampled entities). A proxy SVAR splits each
    variable into its identified shock, the other shocks together and the baseline, with bands from its moving-block
    bootstrap; its shock is identified by the proxy, so leave the scheme at Cholesky with no ordering.

    A Bayesian VAR with stochastic volatility is decomposed draw by draw, each period's shocks through that period's
    impact matrix: the point is the mean over the posterior draws (the first Draws of them; 0: all), with Coverage
    bands. A Markov-switching VAR is decomposed along its most likely regime path (the regime with the highest
    smoothed probability each period supplies the intercepts, dynamics and impact), its intercepts in the baseline;
    Draws gives Coverage bands over draws of its parameters from the estimates' asymptotic normal distribution, the
    regime path held fixed (the bands leave out the uncertainty about the regimes).
    Both are recursive in the VAR's order (Cholesky, Ordering empty), and their parts add up to the data exactly.
    Coverage left empty follows the model's own default: 0.68 for these two, 0.95 for the others.

    The Bootstrap group (Advanced) replaces a point-identified VAR's parametric bootstrap by a residual, wild, block or
    pairs bootstrap, with Kilian's bias correction, the fixed design or Hall's bands as options; and a panel VAR's
    coefficient draws by the pairs bootstrap of its entities (whole entities resampled, the panel VAR estimated again
    on each draw), with percentile or Hall's bands.
    """
    maturity: ClassVar[str] = "stable"

    schema_version: ClassVar[int] = 2  # 2: Coverage empty = the model's own default (was 0.95)
    topics: ClassVar[tuple[str, ...]] = ('var', 'structural-var', 'large-and-switching-vars', 'bootstrap-bands')

    var: Annotated[str, Widget("object", source="FittedVAR,FittedVECM,FittedPanelVAR,ProxySVAR,FittedBVARSV,FittedMSVAR")]
    scheme: Annotated[Literal["Cholesky", "LongRun", "SignRestrictions", "MaxShare", "News"],
                      Widget("", help=_SCHEME_HELP_HD)] = "Cholesky"
    ordering: Annotated[str, Widget("text", help="Cholesky order, most exogenous first; empty = VAR order", show_if=("scheme", ("Cholesky",)))] = ""
    signs: Annotated[str, Widget("text", help="each shock and the signs of its responses: supply: gy+, pi-; demand: gy+, pi+",
                                 show_if=("scheme", ("SignRestrictions",)))] = ""
    sign_horizon: Annotated[int, Widget("number", min=0, max=40, help="the signs hold on impact and for this many periods after",
                                        show_if=("scheme", ("SignRestrictions",)))] = 0
    zeros: Annotated[str, Widget("text", help="zero restrictions on impact: each shock and the variables it does not move, e.g. monetary: gy, pi",
                                 show_if=("scheme", ("SignRestrictions",)))] = ""
    long_run_zeros: Annotated[str, Widget("text", advanced=True, show_if=("scheme", ("SignRestrictions",)),
                                          help="zero restrictions in the long run (cumulated responses), e.g. demand: gy")] = ""
    share_variable: Annotated[str, Widget("text", show_if=("scheme", ("MaxShare", "News")),
                                          help="the variable whose forecast-error variance the shock explains most of, e.g. tfp")] = ""
    share_horizon: Annotated[int, Widget("number", min=0, max=400, show_if=("scheme", ("MaxShare", "News")),
                                         help="the share is of the forecast-error variance up to this horizon, e.g. 40 quarters")] = 40
    share_start: Annotated[int, Widget("number", min=0, max=400, advanced=True, show_if=("scheme", ("MaxShare", "News")),
                                       help="max share: the first horizon counted (0: impact)")] = 0
    name: str = "hd"
    draws: Annotated[int, Widget("number", advanced=True, min=0, max=10000, step=100,
                                 help="bands: posterior draws of a Bayesian VAR, rotations of a sign-identified set, a VAR's bootstrap, a panel VAR's "
                                      "coefficient draws, a proxy SVAR's block bootstrap or parameter draws of a "
                                      "Markov-switching VAR; 0 = none")] = 0
    entity: Annotated[str, Widget("text", help="panel VARs: the entity the window shows; empty = the first")] = ""
    coverage: Annotated[float | None, Widget("number", min=0.5, max=0.999, step=0.05, advanced=True, empty=_MODEL_DEFAULT,
                                             help=_COVERAGE_HELP)] = None
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True,
                                help="seed of the rotations drawn for the bands")] = 0
    rotations: Annotated[int, Widget("number", min=10, max=100_000, step=100, advanced=True, show_if=("scheme", ("SignRestrictions",)),
                                     help="sign restrictions: rotations accepted")] = 1000
    max_tries: Annotated[int, Widget("number", min=1000, max=10_000_000, step=10_000, advanced=True, show_if=("scheme", ("SignRestrictions",)),
                                     help="sign restrictions: rotations tried before giving up")] = 200_000
    sign_seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, show_if=("scheme", ("SignRestrictions",)),
                                     help="sign restrictions: random seed of the rotations")] = 0
    narrative_signs: Annotated[str, Widget("text", advanced=True, show_if=("scheme", ("SignRestrictions",)),
                                           help="narrative restrictions: the shock's sign in named periods, e.g. monetary: 1979M10+, 1990M12-")] = ""
    narrative_major: Annotated[str, Widget("text", advanced=True, show_if=("scheme", ("SignRestrictions",)),
                                           help="narrative restrictions: the variable the shock moved most, e.g. monetary: 1979M10 ff")] = ""
    bootstrap_kind: Annotated[Literal["model default", "residual", "wild", "block", "parametric", "pairs"],
                              Widget("choice", advanced=True, group="Bootstrap",
                                     help="how the bands' draws are made: model default (a VAR's parametric bootstrap, a VECM's "
                                          "residual one), residual, wild (heteroskedastic errors), block (dependent errors), "
                                          "parametric (Gaussian) or pairs (VARs; a panel VAR's only bootstrap: whole entities resampled)")] = "model default"
    block_length: Annotated[int, Widget("number", min=0, max=400, advanced=True, group="Bootstrap", show_if=("bootstrap_kind", ("block",)),
                                        help="block bootstrap: periods in a block; 0 = automatic (5.03 T^(1/4))")] = 0
    wild_dist: Annotated[Literal["rademacher", "mammen", "normal"], Widget("choice", advanced=True, group="Bootstrap",
                                                                           show_if=("bootstrap_kind", ("wild",)),
                                                                           help="wild bootstrap: the multipliers, Rademacher (plus or minus one), Mammen's or normal")] = "rademacher"
    bias_correct: Annotated[bool, Widget("checkbox", advanced=True, group="Bootstrap",
                                         help="Kilian's bias correction of the VAR's coefficients before and in the bootstrap (VARs)")] = False
    bootstrap_design: Annotated[Literal["recursive", "fixed"], Widget("choice", advanced=True, group="Bootstrap",
                                                                      help="recursive rebuilds each series from its first values; fixed keeps the lagged data (VARs)")] = "recursive"
    band_type: Annotated[Literal["percentile", "hall"], Widget("choice", advanced=True, group="Bootstrap",
                                                               help="percentile bands, or Hall's (the draws reflected about the estimate)")] = "percentile"

    def _options(self) -> dict[str, Any]:
        options: dict[str, Any] = {"entity": self.entity.strip()} if self.entity.strip() else {}
        if not self.draws:
            return options
        options = {"draws": self.draws, **options}
        if self.coverage is not None:
            options["coverage"] = self.coverage
        if self.seed:
            options["seed"] = self.seed
        setting = _bootstrap_setting(self)
        if setting is not None:
            options["bootstrap"] = setting
        return options

    def validate(self, session: Session) -> list[str]:
        problems = _scheme_problems(self, session, "historical decomposition")
        if self.var in session.objects:
            from ..panelvar import FittedPanelVAR
            from ..proxy import ProxySVAR
            from ..vecm import FittedVECM

            obj = session.objects[self.var]
            if self.draws and isinstance(obj, FittedVECM):
                problems.append("bands for a historical decomposition are for VARs, not VECMs: set Draws to 0 for a VECM")
            if isinstance(obj, ProxySVAR) and (self.scheme != "Cholesky" or _names(self.ordering)):
                problems.append("a proxy SVAR's shock is identified by its proxy: leave the scheme at Cholesky with no ordering")
            if self.entity.strip() and not isinstance(obj, FittedPanelVAR):
                problems.append("Entity is for panel VARs; leave it empty")
        problems += _bootstrap_problems(self, session, "historical decomposition")
        if _bootstrap_changed(self) and self.scheme == "SignRestrictions":
            problems.append("under sign restrictions the bands span the identified set: leave the Bootstrap group at its defaults")
        return problems

    def to_call(self, session: Session) -> Any:
        return _structural_call(session, self, "historical_decomposition", **self._options())

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        target, _ = _identified(self)
        opts = _option_code(self._options())[2:]
        return f"{self.name} = {target}.historical_decomposition({opts})"


_DETERMINISTIC = {
    "none (case 1)": "n",
    "restricted constant (case 2)": "ci",
    "unrestricted constant (case 3)": "co",
    "unrestricted constant, restricted trend (case 4)": "coli",
    "unrestricted constant and trend (case 5)": "colo",
}
Case = Literal[
    "none (case 1)", "restricted constant (case 2)", "unrestricted constant (case 3)",
    "unrestricted constant, restricted trend (case 4)", "unrestricted constant and trend (case 5)",
]


def _vecm_spec(variables: str, deterministic: str, exog: str, exog_coint: str, seasons: int, **settings: Any) -> tuple[Any, str]:
    from ..vecm import VECM

    spec = VECM(_names(variables), deterministic=_DETERMINISTIC[deterministic], exog=_names(exog),  # type: ignore[arg-type]
                exog_coint=_names(exog_coint), seasons=seasons, **settings)
    return spec, _code(spec).replace("VECM(variables=", "VECM(", 1)


@positional()
@command(menu="Estimate/VECM...")
@dataclass(frozen=True)
class FitVECM(Command):
    """Estimate a vector error-correction model for cointegrated series.

    Give the series in levels. The cointegrating rank can be fixed or chosen by Johansen's trace or maximum-
    eigenvalue test; choose where the constant and trend enter.

    The rank is the number of long-run (cointegrating) relations. If the tests find rank 0 the series are not
    cointegrated and a VAR in differences is the model; full rank means the series look stationary, so a VAR in
    levels is; both stop with a message. The deterministic case changes both the rank tests and the meaning of the
    relations: case 2 puts the constant only inside them (no drift in the levels), case 3, the usual choice for
    trending macro series, lets the levels drift. Check that the estimated adjustment coefficients have the signs
    that pull the variables back towards the relation; normalisation and the signs of the cointegrating vector
    decide which.
    """

    maturity: ClassVar[str] = "stable"
    example: ClassVar[str] = """
        from pymetrix import VECM, Dataset

        data = Dataset.example("sample_monthly").derive(lip="log(ip)", lemp="log(emp)", lret="log(retail)")
        vecm = VECM(["lip", "lemp", "lret"], lags=4).fit(data)   # the rank by Johansen's trace tests; case 3
        print(vecm.summary())      # beta: cointegrating vectors (normalised); alpha: adjustment speeds
        vecm.short_run()           # the coefficients of the lagged differences
        # a fixed rank, with the constant only inside the relation (case 2)
        VECM(["lip", "lemp", "lret"], lags=4, rank=1, deterministic="ci").fit(data)
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("beta", ("the cointegrating vectors, the long-run relations, normalised on the first rank variables (their "
                  "entries fixed, so without standard errors)")),
        ("alpha", ("adjustment speeds: a variable pulls the relation back if its alpha and beta entry have opposite "
                   "signs; alpha near zero, weakly exogenous")),
        ("Alpha, Beta, Short run", "alpha and beta as matrices, and the coefficients of the lagged differences"),
        ("Relations, Recursive eigenvalues", ("each relation over the sample, which should look stationary, and the "
                                              "eigenvalues estimated recursively, which should be stable")),
        ("Roots, Residual correlogram", ("as many unit roots as variables less the rank, the rest inside the unit "
                                         "circle; residual correlations against the ±1.96/sqrt(T) band")),
    )

    topics: ClassVar[tuple[str, ...]] = ('cointegration',)

    variables: Annotated[str, Widget("series", depends_on="data", multiple=True, ordered=True, help="levels of the (cointegrated) series")]
    lags: Annotated[int, Widget("number", min=0, max=24, help="lags in first differences")] = 1
    rank: Annotated[str, Widget("text", help="a number, or trace / maxeig to choose by Johansen tests")] = "trace"
    deterministic: Case = "unrestricted constant (case 3)"
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    start: Annotated[str, Widget("period")] = ""
    end: Annotated[str, Widget("period")] = ""
    name: str = "vecm"
    exog: Annotated[str, Widget("text", advanced=True, help="unrestricted exogenous expressions")] = ""
    exog_coint: Annotated[str, Widget("text", advanced=True, help="exogenous expressions inside the cointegrating relations")] = ""
    seasons: Annotated[int, Widget("number", min=0, max=52, advanced=True, help="seasonal dummies: 4 quarterly, 12 monthly; 0 = none")] = 0
    first_season: Annotated[int, Widget("number", min=0, max=51, advanced=True,
                                        help="season of the sample's first period, counting from 0: 2 for data starting in Q3 or March")] = 0
    signif: Annotated[Literal[0.05, 0.10, 0.01], Widget("choice", advanced=True, help="significance level for choosing the rank")] = 0.05
    rank_test_terms: Annotated[bool, Widget("checkbox", advanced=True,
                                            help=("the Johansen tests that choose the rank include the seasonal dummies and, "
                                                  "in case 2, the restricted constant"))] = False

    def _spec(self) -> tuple[Any, str]:
        rank: Any = int(self.rank) if self.rank.strip().isdigit() else self.rank.strip().lower()
        return _vecm_spec(self.variables, self.deterministic, self.exog, self.exog_coint, self.seasons,
                          lags=self.lags, rank=rank, first_season=self.first_season, signif=self.signif,
                          rank_test_terms=self.rank_test_terms)

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:vecm.fit", self._spec()[0], output=self.name, recorded_by=self.command_id,
                         data=Ref(self.data), span=_span(self.start, self.end))

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu=None)  # Estimate → VECM lag selection… until 0.1.0a30: VAR lag selection…, Model: VECM
@dataclass(frozen=True)
class VECMLagOrder(Command):
    """Information criteria for choosing a VECM's lag length (in differences).

    Lag lengths 0 to the maximum are compared on the same observations by AIC, BIC, Hannan-Quinn and FPE, in the
    deterministic case chosen here. The lags counted are those of the differences, so p lags in a VAR in levels
    correspond to p - 1 here. Choose the lags before the cointegrating rank: Johansen's tests depend on them, and
    too few lags leave serial correlation that distorts the tests. BIC tends to pick fewer lags than AIC; check the
    chosen model's residuals.
    """
    maturity: ClassVar[str] = "stable"

    topics: ClassVar[tuple[str, ...]] = ('cointegration',)

    variables: Annotated[str, Widget("series", depends_on="data", multiple=True)]
    max_lags: Annotated[int, Widget("number", min=1, max=24,
                                    help="most lagged differences compared; all lengths use the sample this allows")] = 8
    deterministic: Case = "unrestricted constant (case 3)"
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    name: str = "vecm_lags"
    exog: Annotated[str, Widget("text", advanced=True)] = ""
    exog_coint: Annotated[str, Widget("text", advanced=True)] = ""
    seasons: Annotated[int, Widget("number", min=0, max=52, advanced=True)] = 0

    def _spec(self) -> tuple[Any, str]:
        return _vecm_spec(self.variables, self.deterministic, self.exog, self.exog_coint, self.seasons)

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:vecm.select_order", self._spec()[0], output=self.name, recorded_by=self.command_id,
                         data=Ref(self.data), max_lags=self.max_lags)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Test/Hausman (compare two fits)...")
@dataclass(frozen=True)
class Hausman(Command):
    """Hausman test comparing a consistent and an efficient estimate (e.g. fixed against random effects).

    The efficient estimate must be consistent under the null; the test asks whether the two differ systematically.

    For fixed against random effects, a small p-value means the individual effects are correlated with the
    regressors, so random effects is inconsistent and fixed effects is preferred. A large p-value does not prove
    random effects right: the test may lack power. The classic test assumes the efficient estimator is fully
    efficient, which fails with heteroskedastic or clustered errors; then use a robust alternative, such as the
    Mundlak (correlated random effects) approach.
    """
    maturity: ClassVar[str] = "stable"

    topics: ClassVar[tuple[str, ...]] = ('panel-data',)

    consistent: Annotated[str, Widget("object", source="FittedEquation", help="e.g. the fixed-effects fit")]
    efficient: Annotated[str, Widget("object", source="FittedEquation", help="e.g. the random-effects fit")]
    name: str = "hausman"
    sigma: Annotated[Literal["efficient", "separate"], Widget("choice", advanced=True,
                     help="efficient: both covariances use the efficient fit's error variance (Stata's sigmamore)")] = "efficient"

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:compare", output=self.name, recorded_by=self.command_id,
                         fits=(Ref(self.consistent), Ref(self.efficient)), test="hausman", sigma=self.sigma)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Estimate/Cointegrating regression...", id="pymetrix:fit_cointegrating_regression")
@dataclass(frozen=True)
class FitCointegratingRegression(Command):
    """Estimate a cointegrating relation by fully modified OLS, canonical cointegrating regression or dynamic OLS.

    All three correct least squares for endogenous regressors and serially correlated errors, so that the
    coefficients' z statistics are standard normal. Dynamic OLS adds leads and lags of the differenced regressors,
    chosen by BIC unless given. Start and End limit the sample; under Advanced, a condition on the rows (Where) can
    leave rows out, and the rows kept are then taken as consecutive periods. The automatic bandwidth is Newey and
    West's (1994), as in arch 9 and R's sandwich.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("cointegration",)
    schema_version: ClassVar[int] = 3  # 2: bandwidth_rule removed (its "legacy" rule left after 0.1.0a20); 3: y became outcome, x became regressors

    outcome: Annotated[str, Widget("series", depends_on="data", help="the dependent series (in levels)")]
    regressors: Annotated[str, Widget("series", depends_on="data", multiple=True, help="the cointegrated regressors (in levels)")]
    data: Annotated[str, Widget("object", source="Dataset",
                                help="time series in levels, I(1) and cointegrated: test first (Johansen, or Engle-Granger)")] = "data"
    method: Annotated[Literal["fmols", "ccr", "dols"], Widget("choice", help="fully modified OLS, canonical cointegrating regression, or dynamic OLS")] = "fmols"
    trend: Annotated[Literal["c", "ct", "n", "ctt"], Widget("choice", help="c: a constant; ct: and a trend; ctt: and its square; n: neither")] = "c"
    name: str = "coint"
    bandwidth: Annotated[float | None, Widget("number", min=0.1, max=1000, step=1, advanced=True,
                                              help="Bartlett bandwidth b of the long-run covariance, lag weights 1 - j/(b+1) (rounded up "
                                                   "for FMOLS and CCR); empty = automatic (Newey and West)")] = None
    leads: Annotated[int | None, Widget("number", min=0, max=24, advanced=True, help="dynamic OLS: leads of the differences; empty = by BIC")] = None
    lags: Annotated[int | None, Widget("number", min=0, max=24, advanced=True, help="dynamic OLS: lags of the differences; empty = by BIC")] = None
    start: Annotated[str, Widget("period", group="Sample", help="the first period used; empty = the first observed")] = ""
    end: Annotated[str, Widget("period", group="Sample", help="the last period used; empty = the last observed")] = ""
    where: Annotated[str, Widget("text", advanced=True, group="Sample",
                                 help="a condition on the rows, e.g. year >= 1990; the rows kept are taken as consecutive "
                                      "periods; empty = all rows")] = ""

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra: dict[str, Any] = {k: getattr(self, k) for k in ("bandwidth", "leads", "lags") if getattr(self, k) is not None}
        if self.start or self.end:
            extra["span"] = _span(self.start, self.end)
        if self.where.strip():
            extra["where"] = self.where.strip()
        return make_call("pymetrix:cointegrating_regression", output=self.name, recorded_by=self.command_id, data=Ref(self.data),
                         outcome=self.outcome, regressors=_names(self.regressors), method=self.method, trend=self.trend, **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


renamed_fields("pymetrix:fit_cointegrating_regression", 2, y="outcome", x="regressors")


@migration("pymetrix:fit_cointegrating_regression", 1)
def _coint_bandwidth_rule(fields: dict[str, Any]) -> dict[str, Any]:  # schema 2: bandwidth_rule removed
    """A step saved by 0.1.0a19 or 0.1.0a20: "newey-west" is what every step now does; "legacy" cannot be reproduced,
    so the step stops with an error that says why rather than giving other numbers."""
    rule = fields.pop("bandwidth_rule", "newey-west")
    if rule != "newey-west":
        raise MigrationError(f"this cointegrating regression was saved with Bandwidth rule = {rule}, pymetrix 0.1.0a18's "
                             "rule, which was removed after 0.1.0a20; set the step again (Newey and West's rule) or "
                             "open the workfile with pymetrix 0.1.0a20 to reproduce its numbers")
    return fields


@positional()
@command(menu="Test/Johansen cointegration...")
@dataclass(frozen=True)
class Johansen(Command):
    """Johansen cointegration tests: trace and maximum-eigenvalue statistics for each rank.

    Tick the series in levels and choose the lags (in differences) and deterministic terms.

    Read the tests in sequence from r0 = 0: the suggested rank is the first r0 at which the statistic falls below its
    critical value. Rank 0 means no cointegration (model the differences), full rank that the series look
    stationary; anything between is the number of long-run relations a VECM should have. Trace and maximum-
    eigenvalue tests can disagree, and both tend to over-reject in small samples. The critical values depend on the
    deterministic terms and the lags, so settle those first (VECM lag selection).
    """

    maturity: ClassVar[str] = "stable"
    example: ClassVar[str] = """
        from pymetrix import Dataset

        data = Dataset.example("sample_monthly").derive(lip="log(ip)", lemp="log(emp)", lret="log(retail)")
        # trace and maximum-eigenvalue statistics for each r0, their critical values, and the rank at 5%
        print(data.johansen(["lip", "lemp", "lret"], lags=4))
        data.johansen(["lip", "lemp", "lret"], lags=4, det_order=1)   # with a linear trend; -1 for none
        # the constant inside the relations (case 2) and centred monthly dummies (data starting in January)
        data.johansen(["lip", "lemp", "lret"], lags=4, restricted_constant=True, seasons=12)
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("trace, max-eig", ("statistics for rank r0 (trace: against full rank; max-eig: against r0 + 1), with 10%, 5% "
                            "and 1% critical values")),
        ("eigenvalue", ("the squared canonical correlations, largest first: a large one is a strongly stationary "
                        "combination")),
        ("Rank at 5%", ("in the notes: the rank the sequential trace and maximum-eigenvalue tests suggest (at the "
                        "significance level chosen); they can disagree")),
        ("rank_trace, rank_maxeig", "the two suggested ranks, for use in code, e.g. VECM(..., rank=...)"),
    )

    topics: ClassVar[tuple[str, ...]] = ('cointegration',)

    variables: Annotated[str, Widget("series", depends_on="data", multiple=True, ordered=True)]
    lags: Annotated[int, Widget("number", min=0, max=24, help="lags in first differences")] = 1
    trend: Annotated[Literal["none", "constant", "linear trend", "restricted constant"],
                     Widget("", help=("deterministic terms: none, a constant, or a linear trend; match how the series trend. "
                                      "restricted constant: the constant only inside the relations (case 2)"))] = "constant"
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    name: str = "johansen_result"
    signif: Annotated[Literal[0.05, 0.10, 0.01], Widget("choice", advanced=True,
                                                               help="significance level of the sequential tests that suggest the rank")] = 0.05
    start: Annotated[str, Widget("period", advanced=True)] = ""
    end: Annotated[str, Widget("period", advanced=True)] = ""
    seasons: Annotated[int, Widget("number", min=0, max=52, advanced=True,
                                   help="centred seasonal dummies: 4 quarterly, 12 monthly; 0 = none")] = 0
    first_season: Annotated[int, Widget("number", min=0, max=51, advanced=True,
                                        help="season of the sample's first period, counting from 0: 2 for data starting in Q3 or March")] = 0

    def _det(self) -> int:
        return {"none": -1, "constant": 0, "linear trend": 1, "restricted constant": 0}[self.trend]

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:dataset.johansen", Ref(self.data), output=self.name, recorded_by=self.command_id,
                         variables=_names(self.variables), lags=self.lags, det_order=self._det(), signif=self.signif,
                         span=_span(self.start, self.end), seasons=self.seasons, first_season=self.first_season,
                         restricted_constant=self.trend == "restricted constant")

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@command(menu="Forecast/Forecast...")
@dataclass(frozen=True)
class Forecast(Command):
    """Forecast from a fitted equation, VAR, VECM or exponential smoothing model, with intervals.

    Static forecasts use actual lagged values (one step ahead); dynamic forecasts use their own earlier forecasts.
    VAR and VECM forecasts are always dynamic, and so are smooth-transition autoregressions', simulated as their
    nonlinearity requires (Draws and Seed under Advanced settings).

    A static forecast within the sample is a fit check, not a forecast: it uses data that would not have been known.
    For an honest test of forecasting ability, estimate up to a date and forecast the periods after it dynamically,
    or use Estimate > Rolling or recursive. Forecasts of a single equation have intervals for shock and parameter
    uncertainty (untick Coefficients under Advanced settings for shocks only). A dynamic one's are analytic where the
    equation is linear in the target's lags (c ~ c[-1] + y); otherwise (dlog(c) ~ dlog(c)[-1] + ..., or Uncertainty:
    simulation) they are the quantiles of simulated paths (Draws, 1,000 unless given; Seed; Errors drawn normal or
    bootstrapped from the residuals). Equations with C() and fe() terms forecast from the categories and fixed effects
    they were estimated with. A least-squares VAR's or a VECM's intervals reflect shock uncertainty only, so they are
    too narrow in small samples; a Bayesian VAR's include parameter uncertainty. The forecast's table and graph say
    which, with the coverage ("80% prediction intervals · shock uncertainty only").

    The Advanced settings shown are those the chosen model takes: a single equation's Uncertainty, Errors and
    Coefficients; Draws and Seed for the models that simulate (a Bayesian VAR, a threshold or smooth-transition model,
    a simulated equation, BART with Uncertainty: simulation, whose interval is then from its posterior); Coverage for all. They change as the model chosen changes.
    """

    maturity: ClassVar[str] = "stable"
    example: ClassVar[str] = """
        from pymetrix import Dataset, Equation

        data = Dataset.example("sample_macro")
        fit = Equation("c ~ y + c[-1]").fit(data, span=("2000Q1", "2022Q4"))    # estimated up to 2022Q4
        static = fit.forecast(data, span=("2023Q1", "2024Q4"))    # one step ahead: the actual c[-1] each period
        dynamic = fit.forecast(data, span=("2023Q1", "2024Q4"), dynamic=True)   # from its own earlier forecasts
        dynamic.to_frame()         # forecast, se, lower, upper, actual: analytic intervals (linear in c[-1])
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("forecast, se, lower, upper", ("a single equation's forecast, its standard error and the interval at the "
                                        "coverage chosen (a simulated dynamic forecast's: the draws' quantiles)")),
        ("mean", ("a simulated dynamic forecast's: the draws' mean, where its forecast is the path with every future "
                  "shock zero (for log(y), about the median of y)")),
        ("actual", ("the data, where they exist: compare to judge the forecast; a static forecast in the sample is a "
                    "fit check")),
        ("{var}, {var}_se, {var}_lower, {var}_upper", ("VAR and VECM forecasts: these columns for each variable, always "
                                                       "dynamic")),
        ("Graph", "each forecast with its interval band, and the actual values where there are any"),
    )
    topics: ClassVar[tuple[str, ...]] = ("forecast-workflow",)

    fit: Annotated[str, Widget("object", source="FittedEquation,FittedVAR,FittedVECM,FittedStateSpace,FittedExponentialSmoothing,FittedSARIMA,FittedTransferFunction,FittedTheta,FittedSTLForecast,FittedBMA,FittedThresholdAR,FittedSmoothTransitionAR,FittedLearner")]
    start: Annotated[str, Widget("period", help="the first forecast period; actual data before it supply the lags")]
    end: Annotated[str, Widget("period", help="the last forecast period; uncertainty grows with the horizon")]
    data: Annotated[str, Widget("object", source="Dataset", empty="estimation data",
                                help="the data the forecast starts from: the data the model was estimated on, unless you "
                                     "choose other data (the result then says so); empty = the estimation data")] = "data"
    dynamic: Annotated[bool, Widget("checkbox", help="single equations: multi-step forecasts (VAR and VECM forecasts are always dynamic)")] = False
    name: str = "forecast"
    coverage: Annotated[float, Widget("number", min=0.5, max=0.999, step=0.05, advanced=True, help="interval coverage, e.g. 0.95")] = 0.95
    draws: Annotated[int | None, Widget("number", min=1, max=100_000, step=100, advanced=True,
                                        help="Bayesian VARs, threshold and smooth-transition models, BART: simulated paths; empty = the model's default")] = None
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True,
                                help="Bayesian VARs, threshold and smooth-transition models, BART: random seed of the simulated paths")] = 0
    uncertainty: Annotated[Literal["auto", "analytic", "simulation"], Widget("choice", advanced=True,
                                       help=("single equations, dynamic: analytic standard errors where the equation is linear "
                                             "in the target's lags, else simulated (auto); or always simulated. "
                                             "BART: simulation draws the interval from its posterior"))] = "auto"
    errors: Annotated[Literal["normal", "bootstrap"], Widget("choice", advanced=True,
                                  help="single equations, simulated: errors drawn from the normal, or the residuals resampled")] = "normal"
    coefficients: Annotated[bool, Widget("checkbox", advanced=True,
                                         help="single equations: include the coefficients' uncertainty in the intervals")] = True

    _MODEL_OPTIONS: ClassVar[tuple[str, ...]] = ("draws", "seed", "uncertainty", "errors", "coefficients")
    note_fields: ClassVar[tuple[str, ...]] = ("fit", "data")  # the dialog's lines under these fields (form_notes)

    def as_recorded(self, session: Session) -> Forecast:
        """The step as recorded: Data left empty is the data the model was estimated on, named."""
        from dataclasses import replace

        from .sources import made_from

        source = made_from(session, self.fit) if not self.data else None
        return replace(self, data=source) if source else self

    @staticmethod
    def follows(session: Session, values: Mapping[str, Any]) -> dict[str, Any]:
        """Data follows the model chosen: the dataset it was estimated on, as the session recorded it; when that is not
        recorded, the one dataset with the series its forecast reads, or (several have them) none, for a choice."""
        return _data_of_fit(session, values)

    @staticmethod
    def form_notes(session: Session, values: Mapping[str, Any]) -> dict[str, tuple[str, str]]:
        """"Estimated on: release" under Estimated model; under Data, other data than that, said before the step runs
        ("Forecast uses data; model estimated on release"), or, the estimation data not recorded, a choice to make."""
        return _fit_data_notes(session, values, allow_empty=True)


    @classmethod
    def inactive_fields(cls, values: dict[str, Any], session: Session) -> set[str]:
        """The Advanced settings the chosen model's forecast does not take (a VAR's: Coefficients, Uncertainty, Errors,
        Draws and Seed; a Bayesian VAR's: the three single-equation ones; an equation with ARMA errors or GARCH
        variance, whose intervals are analytic and for the shocks only: all five), hidden while it is chosen."""
        import inspect

        fit = session.objects.get(values.get("fit") or "")
        if fit is None or not hasattr(fit, "forecast"):
            return set()
        if _error_model(fit) or _no_posterior(fit):
            return set(cls._MODEL_OPTIONS)
        taken = inspect.signature(fit.forecast).parameters
        return {k for k in cls._MODEL_OPTIONS if k not in taken}

    def _options(self) -> dict[str, Any]:
        options: dict[str, Any] = {"dynamic": True} if self.dynamic else {}
        if self.coverage != 0.95:
            options["coverage"] = self.coverage
        options |= _simulation(self)
        for key, default in (("uncertainty", "auto"), ("errors", "normal"), ("coefficients", True)):
            if getattr(self, key) != default:
                options[key] = getattr(self, key)
        return options

    def validate(self, session: Session) -> list[str]:
        import inspect

        problems = _simulation_problems(self, session, "forecast")
        if not self.data:
            problems.append(f"choose the data to forecast from: the data {self.fit} was estimated on is not recorded")
        fit = session.objects.get(self.fit)
        if fit is not None and hasattr(fit, "forecast"):
            taken = inspect.signature(fit.forecast).parameters
            problems += [f"{type(fit).__name__} forecasts take no {k} (only single equations' do)"
                         for k in ("uncertainty", "errors", "coefficients") if k in self._options() and k not in taken]
            if _error_model(fit):  # analytic intervals for the shocks only: a simulation setting would be refused
                problems += [f"an equation with ARMA errors or GARCH variance takes no {k}: its forecast intervals are "
                             "analytic, for the shocks only" for k in ("draws", "seed", "uncertainty", "errors")
                             if k in self._options() and not (k == "uncertainty" and self.uncertainty == "analytic")]
            if type(fit).__name__ == "FittedLearner":
                if self.uncertainty == "analytic":
                    problems.append("a learner's intervals are from its cross-validated RMSE (Uncertainty: auto) or, for "
                                    "BART, simulated from its posterior (simulation): none is analytic")
                elif _no_posterior(fit) and (self.uncertainty == "simulation" or _simulation(self)):
                    problems.append(f"{fit.method.label} has no posterior to simulate: its intervals are from the "
                                    "cross-validated RMSE (simulation, Draws and Seed are for BART)")
        return problems

    def to_call(self, session: Session) -> Any:
        from ..calls import method_call
        from ..codec import Ref

        return method_call(type(session[self.fit]), "forecast", Ref(self.fit), output=self.name, recorded_by=self.command_id,
                           data=Ref(self.data), span=(self.start, self.end), **self._options())

    def run(self, session: Session) -> Any:
        result = _with_data_caution(session, self.name, self.fit, self.data, self.to_call(session).run(session))
        frame = getattr(result, "frame", None)
        if getattr(frame, "empty", False) is True:  # nothing forecast: say why rather than show an empty result
            raise SpecificationError(_no_forecast(self, session))
        return result

    def series_read(self, session: Session) -> frozenset[str] | None:
        """The series of the data the forecast reads, as its fit's kind says (``forecast_series``); None: any."""
        return forecast_series(session.objects.get(self.fit))

    def to_code(self) -> str:
        opts = "".join(f", {k}={v!r}" for k, v in self._options().items())
        return f"{self.name} = {self.fit}.forecast({self.data}, span=({self.start!r}, {self.end!r}){opts})"


def _data_of_fit(session: Session, values: Mapping[str, Any], allow_empty: bool = True) -> dict[str, Any]:
    """Data for a forecast from the model chosen (``values["fit"]``): the dataset it was estimated on, as the session
    recorded it; else the one dataset with the series its forecast reads; else, with several, none (``allow_empty``),
    so the dialog asks for a choice rather than taking whichever is called data."""
    from .sources import datasets_with, made_from

    fit = values.get("fit") or ""
    if fit not in session.objects:
        return {}
    source = made_from(session, fit)
    if source:
        return {"data": source}
    candidates = datasets_with(session, forecast_series(session.objects[fit]))
    if len(candidates) == 1:
        return {"data": candidates[0]}
    return {"data": ""} if len(candidates) > 1 and allow_empty else {}


def _fit_data_notes(session: Session, values: Mapping[str, Any], allow_empty: bool, what: str = "Forecast") -> dict[str, tuple[str, str]]:
    """The lines under a forecast dialog's model and data: where the model was estimated, other data chosen than
    that ("``what`` uses data; model estimated on release"), or (not recorded, several datasets with its series) the
    choice to make, which holds OK."""
    from .sources import data_mismatch, datasets_with, made_from

    fit, data = values.get("fit") or "", values.get("data") or ""
    if fit not in session.objects:
        return {}
    source = made_from(session, fit)
    notes: dict[str, tuple[str, str]] = {}
    if source:
        notes["fit"] = (f"Estimated on: {source}", "note")
        if data and data != source:
            notes["data"] = (data_mismatch(data, source, what), "warning")
    elif allow_empty and not data:
        candidates = datasets_with(session, forecast_series(session.objects[fit]))
        which = f" ({', '.join(candidates)} have its series)" if len(candidates) > 1 else ""
        task = "backtest on" if what == "Backtest" else "forecast from"
        notes["data"] = (f"Choose the data to {task}: the data {fit} was estimated on is not recorded{which}.", "hold")
    return notes


def _no_forecast(cmd: Forecast, session: Session) -> str:
    """Why a forecast holds no period: most often a static forecast asked for periods after the data's end, where the
    actual values of its lags and regressors it uses are not there."""
    data = session.objects.get(cmd.data)
    index = getattr(getattr(data, "frame", None), "index", None)
    last = f"; its data ({cmd.data}) end in {index[-1]}" if index is not None and len(index) else ""
    why = (": a static forecast uses each period's actual lags and regressors, so it covers only periods in the data. "
           "Tick Dynamic to forecast past the data's end from the model's own forecasts (its regressors other than the "
           "lags must have values there)") if not cmd.dynamic else ""
    return f"no forecast for {cmd.start} to {cmd.end}{last}{why}"


def _with_data_caution(session: Session, name: str, fit: str, data: str, result: Any) -> Any:
    """``result`` (the forecast just made, as ``name``), saying it was made from other data than its model was
    estimated on (``sources.DATA_MISMATCH``, kept in its metadata: metadata.result_cautions) when it was."""
    from dataclasses import replace

    from .sources import data_mismatch, made_from

    source = made_from(session, fit)
    meta = getattr(result, "meta", None)
    if not source or not data or source == data or meta is None or not hasattr(meta, "extra"):
        return result
    try:
        object.__setattr__(result, "meta", replace(meta, extra={**dict(meta.extra or {}), "data_caution": data_mismatch(data, source)}))
    except Exception:  # noqa: BLE001 - a result that cannot carry it: the dialog has said it
        return result
    return result


_BOOTSTRAPPED = ("residual", "wild", "block", "parametric", "pairs")  # the kinds that bootstrap: their settings show


@positional()
@command(menu="Forecast/Conditional forecast...")
@dataclass(frozen=True)
class ConditionalForecast(Command):
    """Forecast from a VAR given conditions on some of its variables: an assumed policy-rate path, or a range such as
    inflation between 3 and 4%.

    Write a condition as r=2.0 (every period), r[2025Q1:2025Q4]=2.0 (some periods), pi[2026Q1]=3..4 (a range),
    pi>=3 or pi[2026Q1:2026Q4]<=4 (one-sided); several, separated by commas. With exact conditions, the other variables
    follow their expected paths given the conditions (Waggoner and Zha 1999): the most likely shocks that meet them,
    so the result does not depend on how shocks are identified. A range is met in every simulated path, drawn from
    the forecast distribution truncated to it. Name the identified shocks that may move to meet the conditions for a
    structural scenario (the others keep their usual distribution); conditions on the shocks themselves (e.g.
    y=0: no demand shocks) are written the same way. For a Bayesian VAR this is done for each posterior draw, so the
    intervals include parameter uncertainty; tick Update posterior to let the conditions inform the parameters too.

    A VAR's intervals reflect the shocks only, unless the Bootstrap group (Advanced) names a kind: the VAR is then
    estimated again on each of Bootstrap draws bootstrap samples (residual, wild, block, parametric or pairs, with
    Kilian's bias correction or the fixed design as options) and one path meeting the conditions is drawn under each,
    so the intervals (percentile) include parameter uncertainty too; Seed seeds both. A block bootstrap resamples
    moving blocks of a fixed length or stationary blocks of random length (Block type).

    Conditions on the variables, on the shocks (Structural scenario, under Advanced), or both: at least one. Only the
    settings of the bootstrap kind chosen apply, and those of the model chosen (a Bayesian VAR has no Bootstrap group,
    a least-squares VAR no Update posterior): the others are hidden and not used.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("forecast-workflow",)

    fit: Annotated[str, Widget("object", source="FittedVAR", help="the estimated VAR or Bayesian VAR")]
    start: Annotated[str, Widget("period", help="the first forecast period")]
    end: Annotated[str, Widget("period", help="the last forecast period; conditions may cover all of the horizon or part")]
    conditions: Annotated[str, Widget("text", help="r=2.0 holds r every period; r[2025Q1:2025Q4]=2.0 some periods; pi=3..4 a range; "
                                                   "pi>=3 or pi<=4 one side; several, separated by commas; empty with "
                                                   "conditions on the shocks only (Advanced)")] = ""
    data: Annotated[str, Widget("object", source="Dataset", help="the data the forecast starts from")] = "data"
    coverage: Annotated[float, Widget("number", min=0.5, max=0.999, step=0.05, advanced=True, help="interval coverage, e.g. 0.95")] = 0.95
    name: str = "conditional"
    draws: Annotated[int | None, Widget("number", min=1, max=100_000, step=100, advanced=True,
                                        help="Bayesian VARs: posterior draws used; VARs with ranges: simulated paths; empty = the default")] = None
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, help="random seed of the simulated paths and of the bootstrap")] = 0
    shocks: Annotated[str, Widget("text", advanced=True, group="Structural scenario",
                                  help="the identified shocks that may move to meet the conditions, e.g. r; empty = all")] = ""
    shock_conditions: Annotated[str, Widget("text", advanced=True, group="Structural scenario",
                                            help="conditions on the shocks themselves, written as the conditions, e.g. y=0 or "
                                                 "y[2025Q1:2025Q2]>=0")] = ""
    update_posterior: Annotated[bool, Widget("checkbox", advanced=True,
                                             help="Bayesian VARs: let the conditions inform the parameters too (Waggoner-Zha "
                                                  "Gibbs sampler; slower)")] = False
    bootstrap_kind: Annotated[Literal["none", "residual", "wild", "block", "parametric", "pairs"],
                              Widget("choice", advanced=True, group="Bootstrap",
                                     help="none (intervals from the shocks only, as before), or the VAR estimated again on each "
                                          "bootstrap draw, one path meeting the conditions under each: residual, wild "
                                          "(heteroskedastic errors), block (dependent errors), parametric (Gaussian) or pairs")] = "none"
    bootstrap_draws: Annotated[int, Widget("number", min=1, max=100_000, step=100, advanced=True, group="Bootstrap",
                                           show_if=("bootstrap_kind", _BOOTSTRAPPED),
                                           help="bootstrap draws: the VAR estimated again this many times, one path under each")] = 500
    block_length: Annotated[int, Widget("number", min=0, max=400, advanced=True, group="Bootstrap", show_if=("bootstrap_kind", ("block",)),
                                        help="block bootstrap: periods in a block; 0 = automatic (5.03 T^(1/4))")] = 0
    wild_dist: Annotated[Literal["rademacher", "mammen", "normal"], Widget("choice", advanced=True, group="Bootstrap",
                                                                           show_if=("bootstrap_kind", ("wild",)),
                                                                           help="wild bootstrap: the multipliers, Rademacher (plus or minus one), Mammen's or normal")] = "rademacher"
    bias_correct: Annotated[bool, Widget("checkbox", advanced=True, group="Bootstrap", show_if=("bootstrap_kind", _BOOTSTRAPPED),
                                         help="Kilian's bias correction of the VAR's coefficients before and in the bootstrap (VARs)")] = False
    bootstrap_design: Annotated[Literal["recursive", "fixed"], Widget("choice", advanced=True, group="Bootstrap",
                                                                      show_if=("bootstrap_kind", _BOOTSTRAPPED),
                                                                      help="recursive rebuilds each series from its first values; fixed keeps the lagged data (VARs)")] = "recursive"
    block_type: Annotated[Literal["moving", "stationary"], Widget("choice", advanced=True, group="Bootstrap", show_if=("bootstrap_kind", ("block",)),
                                                                  help="block bootstrap: moving blocks of a fixed length, or stationary blocks of random length")] = "moving"

    _BOOTSTRAP_FIELDS: ClassVar[tuple[str, ...]] = ("bootstrap_kind", "bootstrap_draws", "block_length", "block_type", "wild_dist",
                                                    "bias_correct", "bootstrap_design")
    note_fields: ClassVar[tuple[str, ...]] = ("fit", "data")  # the dialog's lines under these fields (form_notes)

    @staticmethod
    def follows(session: Session, values: Mapping[str, Any]) -> dict[str, Any]:
        """Data follows the VAR chosen: the dataset it was estimated on, as the session recorded it (as Forecast's)."""
        return _data_of_fit(session, values, allow_empty=False)

    @staticmethod
    def form_notes(session: Session, values: Mapping[str, Any]) -> dict[str, tuple[str, str]]:
        """"Estimated on: release" under the VAR; other data chosen than that, said under Data (as Forecast's)."""
        return _fit_data_notes(session, values, allow_empty=False)

    @classmethod
    def inactive_fields(cls, values: dict[str, Any], session: Session) -> set[str]:
        """The settings the chosen VAR does not take: the Bootstrap group for a Bayesian VAR (its intervals come from its
        posterior draws), Update posterior for a least-squares VAR."""
        import inspect

        fit = session.objects.get(values.get("fit") or "")
        if fit is None or not hasattr(fit, "conditional_forecast"):
            return set()
        taken = inspect.signature(fit.conditional_forecast).parameters
        return ((set() if "bootstrap" in taken else set(cls._BOOTSTRAP_FIELDS))
                | (set() if "update_posterior" in taken else {"update_posterior"}))

    def validate(self, session: Session) -> list[str]:
        try:
            paths = _conditions(self.conditions)
            shock_paths = _conditions(self.shock_conditions)
        except (ValueError, SpecificationError) as exc:
            return [f"conditions: {exc}"]
        if not paths and not shock_paths:
            return ["give at least one condition, on the variables (e.g. r[2025Q1:2025Q4]=2.0 or pi=3..4) or on the "
                    "shocks (Structural scenario, e.g. y=0)"]
        fit = session.objects.get(self.fit)
        if self.update_posterior and fit is not None and not hasattr(fit, "draws_B"):
            return ["Update posterior is for Bayesian VARs"]
        return _simulation_problems(self, session, "conditional_forecast") + self._bootstrap_problems(fit)

    def _bootstrap(self) -> Any:
        """The Bootstrap group as a ``Bootstrap(...)``; None when its kind is none (the shocks only, as before): the
        group's other settings then do not apply and are not used. Only the chosen kind's own settings are given
        (block length and type for blocks, the multipliers for wild). Its seed is the dialog's Seed (the method's)."""
        if self.bootstrap_kind == "none":
            return None
        from ..bootstrap import Bootstrap

        block = self.bootstrap_kind == "block"
        return Bootstrap(self.bootstrap_kind, draws=self.bootstrap_draws if self.bootstrap_draws != 500 else None,
                         block_length=(self.block_length or None) if block else None,
                         wild_dist=self.wild_dist if self.bootstrap_kind == "wild" else "rademacher",
                         bias_correct=self.bias_correct, design=self.bootstrap_design,
                         block_type=self.block_type if block else "moving")

    def _bootstrap_problems(self, fit: Any) -> list[str]:
        """What a VAR's conditional forecast refuses in the Bootstrap group (FittedVAR.conditional_forecast and
        pymetrix.bootstrap's checks of a VAR's settings). With kind none the group does not apply: nothing to check."""
        import inspect

        if self.bootstrap_kind == "none":
            return []
        if fit is None or not hasattr(fit, "conditional_forecast"):
            return []
        if "bootstrap" not in inspect.signature(fit.conditional_forecast).parameters:
            return [f"{type(fit).__name__} conditional forecasts take no bootstrap: a Bayesian VAR's intervals come from its "
                    "posterior draws; leave the Bootstrap group at its defaults"]
        problems = []
        if self.bias_correct and (self.bootstrap_design == "fixed" or self.bootstrap_kind == "pairs"):
            problems.append("bias correction needs the recursive design (and not pairs)")
        arrays = getattr(fit, "arrays", None)
        if self.bootstrap_kind == "pairs" and arrays is not None and len(arrays.Y) < 3 * (arrays.D.shape[1] + fit.lags * len(fit.variables)):
            problems.append("the pairs bootstrap needs many more observations than regressors")
        return problems

    def _options(self) -> dict[str, Any]:
        out: dict[str, Any] = ({"coverage": self.coverage} if self.coverage != 0.95 else {}) | _simulation(self)
        if _names(self.shocks):
            out["shocks"] = _names(self.shocks)
        if self.shock_conditions.strip():
            out["shock_conditions"] = _conditions(self.shock_conditions)
        if self.update_posterior:
            out["update_posterior"] = True
        if self.bootstrap_kind != "none":
            out["bootstrap"] = self._bootstrap()
        return out

    def to_call(self, session: Session) -> Any:
        from ..calls import method_call
        from ..codec import Ref

        return method_call(type(session[self.fit]), "conditional_forecast", Ref(self.fit), output=self.name, recorded_by=self.command_id,
                           data=Ref(self.data), span=(self.start, self.end), conditions=_conditions(self.conditions), **self._options())

    def run(self, session: Session) -> Any:
        return _with_data_caution(session, self.name, self.fit, self.data, self.to_call(session).run(session))

    def to_code(self) -> str:
        opts = _option_code(self._options())
        return f"{self.name} = {self.fit}.conditional_forecast({self.data}, ({self.start!r}, {self.end!r}), {_conditions(self.conditions)!r}{opts})"


def _conditions(text: str) -> dict[str, Any]:
    """Conditions of a conditional forecast: as ``_paths`` (``name=value``, ``name[2025Q1:2025Q4]=value``), with ranges
    ``name=3..4``, ``name>=3`` and ``name<=4`` written as ``{"lower": 3.0, "upper": 4.0}`` (one side for >= and <=);
    a >= and a <= on the same periods make one range. A variable's conditions are all for every period or all for
    periods named: mixing the two is refused (one would otherwise replace the other)."""
    import re

    import pandas as pd

    out: dict[str, Any] = {}

    def put(name: str, key: str | None, cell: Any) -> None:
        current = out.get(name)
        if current is not None and _is_path(current) == (key is None):
            raise SpecificationError(f"{name} has a condition for every period and others for some periods: write them all "
                                     f"for the periods they cover, e.g. {name}[2025Q1:2025Q4]<=4")
        if key is None:
            out[name] = _merge(current, cell, name) if current is not None else cell
            return
        path = current if current is not None else {}
        path[key] = _merge(path[key], cell, f"{name}[{key}]") if key in path else cell
        out[name] = path

    for part in [p.strip() for p in text.split(",") if p.strip()]:
        m = re.fullmatch(r"([^\W\d]\w*)\s*(?:\[\s*([^\]:]+?)\s*(?::\s*([^\]]+?)\s*)?\])?\s*(>=|<=|=)\s*(.+)", part)
        if not m:
            raise SpecificationError(f"write name=value, name=low..high, name>=value or name<=value (with [2025Q1:2025Q4] for "
                                     f"some periods), not {part!r}")
        name, first, last, op, text_value = m.groups()
        if op == "=" and ".." in text_value:
            lo, _, hi = text_value.partition("..")
            low, high = float(lo), float(hi)
            if low > high:
                raise SpecificationError(f"{part!r}: the lower bound is above the upper one")
            cell: Any = {"lower": low, "upper": high}
        elif op == "=":
            cell = float(text_value)
        else:
            cell = {"lower" if op == ">=" else "upper": float(text_value)}
        if first is None:
            put(name, None, cell)
            continue
        start = pd.Period(first)
        periods = pd.period_range(start, pd.Period(last, freq=start.freq) if last else start, freq=start.freq)
        if not len(periods):
            raise SpecificationError(f"{part!r}: the range is empty")
        for q in periods:
            put(name, str(q), cell)
    return out


def _is_path(value: Any) -> bool:
    return isinstance(value, dict) and not set(value) <= {"lower", "upper"}


def _merge(old: Any, new: Any, where: str) -> Any:
    """Two conditions on the same cell: a lower and an upper bound make a range; anything else is a clash."""
    if isinstance(old, dict) and isinstance(new, dict) and not set(old) & set(new):
        merged = {**old, **new}
        if merged["lower"] > merged["upper"]:
            raise SpecificationError(f"{where}: the lower bound is above the upper one")
        return {"lower": merged["lower"], "upper": merged["upper"]}
    raise SpecificationError(f"{where} has two conditions that do not make one range")


def _error_model(fit: Any) -> bool:
    """Whether ``fit`` is an equation with ARMA errors or GARCH variance (its forecasts are not simulated)."""
    return bool(getattr(getattr(fit, "equation", None), "has_error_model", False)) and type(fit).__name__ == "FittedEquation"


def _no_posterior(fit: Any) -> bool:
    """A learner without a posterior to simulate (every one but BART): its forecasts take no simulation settings."""
    return type(fit).__name__ == "FittedLearner" and not hasattr(fit, "predictive_draws")


def _simulation(cmd: Any) -> dict[str, Any]:
    """A forecast's draws and seed, when set."""
    return {k: getattr(cmd, k) for k, d in (("draws", None), ("seed", 0)) if getattr(cmd, k) != d}


def _simulation_problems(cmd: Any, session: Session, method: str) -> list[str]:
    """Draws or a seed for a model whose forecasts are not simulated."""
    import inspect

    fit = session.objects.get(cmd.fit)
    if fit is None or not hasattr(fit, method):
        return []
    taken = inspect.signature(getattr(fit, method)).parameters
    return [f"{type(fit).__name__} forecasts take no {k} (only Bayesian VARs and threshold models simulate)"
            for k in _simulation(cmd) if k not in taken]


@positional()
@command(menu="Model/Solve model...")
@dataclass(frozen=True)
class SolveModel(Command):
    """Solve a model of fitted equations and identities over a period range.

    Choose the equations and the solution period; values before the period come from the data. Choose the solver
    and, if needed, its settings. In the scenario, targets hold endogenous variables, each with one free shock
    (exogenize and endogenize). With the first-order solver, shocks are known in advance unless listed as
    unanticipated. With Hold only where given (advanced), a hold applies only in the periods it gives a value:
    elsewhere the variable's equation determines it as usual and its free variable keeps its data.

    The result's Convergence view shows, period by period, the solver's iterations and the largest residual left and
    its equation (Newton, Gauss-Seidel, perfect foresight). Before solving, Model.missing_inputs (or Model.check with
    data and a span) lists the inputs each equation lacks in each period. The solver's settings choose its convergence
    test (the residual, or the scaled step, which does not depend on the equations' units), Newton's line search and
    how often it evaluates the Jacobian; under Advanced, Fallback retries a period the solver cannot solve, and
    Ordering: blocks solves recursive equations once and iterates only on the simultaneous blocks.

    Solved over a historical period with no scenario, the solution is a dynamic simulation: compare it with the data
    to see how far the model drifts when its errors are left out. A policy experiment is best read as the difference
    between a scenario and a baseline solved over the same period, which removes the model's own tracking error.
    With draws, the stochastic simulation adds the equations' errors (and, with Coefficients, parameter
    uncertainty), so its quantiles show the uncertainty around the path; a model with expectations needs the
    first-order solver for that.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, Equation, Model, Scenario

        data = Dataset.example("sample_macro")
        cons = Equation("c ~ y + c[-1]").fit(data)
        inv = Equation("i ~ y[-1] + i[-1]").fit(data)
        model = Model([cons, inv, Equation("y = c + i + g")])   # two fitted equations and an identity
        base = model.solve(data, ("2020Q1", "2024Q4"))   # a dynamic simulation (Newton); the lags come from the data
        more_g = model.solve(data, ("2020Q1", "2024Q4"), scenario=Scenario(shift={"g": 5}))   # g 5 higher
        more_g["y"] - base["y"]                          # the effect on y, by period (zero before 2020Q1)
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Solution", ("the endogenous variables over the solved periods; the title gives the scenario and the solver's "
                      "iterations")),
        ("solution['y']", ("the whole history with the solved periods filled in; subtract a baseline solved over the "
                           "same periods to read a scenario's effect")),
        ("Fan chart, Quantiles", ("with Draws: the median and bands of the stochastic simulation, and columns "
                                  "{variable}_q5 to {variable}_q95")),
        ("Data, Graph", "every series of the dataset after solving, and their charts"),
        ("converged, iterations", "whether the solver converged and in how many iterations, for use in code"),
        ("Convergence", "by period: iterations, the largest absolute residual at the end and its equation, and whether it "
                        "converged (solution.convergence)"),
    )

    topics: ClassVar[tuple[str, ...]] = ('model-solution',)
    schema_version: ClassVar[int] = 3  # 2: target became hold; 3: workers 1 = this process (was 0)

    equations: Annotated[str, Widget("object", source="FittedEquation,Equation,Model,EViewsXmlModel", multiple=True,
                                     help="fitted equations and identities, or a model read (FRB/US XML)")]
    start: Annotated[str, Widget("period", help="the first period solved; earlier values, the lags, come from the data",
                                 empty="the sample's first period")]
    end: Annotated[str, Widget("period", help="the last period solved; exogenous series need values up to it",
                               empty="the sample's last period")]
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    solver: Annotated[str, Widget("extension", source="solvers", help="Newton solves all equations jointly; Gauss-Seidel one at a time")] = "Newton"
    solver_settings: Annotated[str, Widget("options", depends_on="solver", source="solvers", group="Solver settings")] = ""
    ordering: Annotated[Literal["joint", "blocks"], Widget("choice", advanced=True, group="Solver settings",
                                                           help="joint: the solver takes all the equations each period; blocks: "
                                                                "recursive equations solved once, in order, the solver only on "
                                                                "the simultaneous blocks (Newton, Gauss-Seidel)")] = "joint"
    fallback: Annotated[bool, Widget("checkbox", advanced=True, group="Solver settings",
                                     help="a period the solver cannot solve is tried again with damped Gauss-Seidel (damping "
                                          "0.5, 400 iterations), then Newton with a line search (Newton, Gauss-Seidel)")] = False
    params: Annotated[str, Widget("text", help="values for the parameters of equations not estimated, e.g. b=0.99, k=0.1")] = ""
    shift: Annotated[str, Widget("text", group="Scenario", help="add to exogenous series, e.g. g=5 (every period) or g[2025Q1:2025Q4]=5")] = ""
    set_to: Annotated[str, Widget("text", group="Scenario", help="replace exogenous series, e.g. rate=2.5 or ey[2025Q1]=-1")] = ""
    hold: Annotated[str, Widget("text", group="Scenario", help="hold endogenous variables (exogenize), e.g. i[2025Q1:2025Q4]=0.5")] = ""
    free: Annotated[str, Widget("text", group="Scenario",
                                help="one shock or exogenous variable per held variable, in order, solved to hold it (endogenize); "
                                     "more free shocks than holds: a least-norm plan (first-order solver)")] = ""
    unanticipated: Annotated[str, Widget("text", advanced=True, group="Scenario", help="shocks that are surprises (first-order solver); others are known in advance")] = ""
    hold_sd: Annotated[str, Widget("text", advanced=True, group="Scenario",
                                   help="soft holds (first-order solver): a standard deviation, e.g. y[2025Q4]=0.25 or y=0.25; "
                                        "empty or 0 = exact")] = ""
    free_sd: Annotated[str, Widget("text", advanced=True, group="Scenario",
                                   help="least-norm plan (first-order solver): the free shocks' sizes, e.g. ei=0.2, ey=0.5; "
                                        "the smallest shocks in these units that meet the holds")] = ""
    name: str = "solution"
    draws: Annotated[int, Widget("number", min=0, max=100_000, step=100, advanced=True, group="Stochastic simulation",
                                 help="draws of a stochastic simulation (the fan, quantiles); 0 = none")] = 0
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, group="Stochastic simulation",
                                help="random seed of the simulation; the same seed gives the same quantiles")] = 0
    errors: Annotated[Literal["normal", "bootstrap", "sample"], Widget("choice", advanced=True, group="Stochastic simulation",
                                                                        help="fitted equations' errors: normal with their standard errors and "
                                                                             "correlations, or their residuals resampled; sample: a sample "
                                                                             "of residuals given (below) resampled, a period at a time")] = "normal"
    shock_sd: Annotated[str, Widget("text", advanced=True, group="Stochastic simulation",
                                    help="standard deviations: by equation (e.g. cons=0.5), or by shock with the first-order solver "
                                         "(e.g. ey=0.5, ei=0.2)")] = ""
    coefficients: Annotated[bool, Widget("checkbox", advanced=True, group="Stochastic simulation",
                                         help="draw the fitted equations' coefficients too (parameter uncertainty)")] = False
    over: Annotated[str, Widget("text", advanced=True, group="Panel",
                                help="a panel's entity axis (country...): the model solved for each entity on its own series")] = ""
    links: Annotated[str, Widget("text", advanced=True, group="Panel",
                                 help="variables each entity takes from the others, solved jointly: ys = trade @ y (trade: a "
                                      "matrix of weights, a row per entity; one row for an aggregate)")] = ""
    regimes: Annotated[str, Widget("text", advanced=True, group="Regimes",
                                   help="first-order solver or perfect foresight: parameters that change at known dates, known in advance, e.g. "
                                        "2025Q1..2026Q4: rho=1, phi_pi=0 (a while) or 2027Q1: phi_pi=2 (for good); "
                                        "2027Q1 surprise: phi_pi=2 is unknown until it starts")] = ""
    hold_lower: Annotated[str, Widget("text", advanced=True, group="Scenario",
                                      help="ranges (first-order solver): keep a variable at or above, e.g. pi[2025Q1:2025Q4]=1.5; "
                                           "the free shocks move only as far as needed")] = ""
    hold_upper: Annotated[str, Widget("text", advanced=True, group="Scenario",
                                      help="ranges (first-order solver): keep a variable at or below, e.g. pi=3")] = ""
    # -- model dialogs batch: residual samples and add factors (Model > Add factors) ---------------------------------
    residuals: Annotated[str, Widget("object", source="Dataset,dict", advanced=True, group="Stochastic simulation",
                                     empty="empty: none", show_if=("errors", ("sample",)),
                                     help="errors: sample: residuals by equation, a series named after each equation shocked "
                                          "(a dataset), or add factors over a historical span (Model > Add factors)")] = ""
    residual_series: Annotated[str, Widget("series", depends_on="residuals", multiple=True, advanced=True, group="Stochastic simulation",
                                           show_if=("errors", ("sample",)),
                                           help="the dataset's series to resample, each named after an equation; empty = all")] = ""
    residual_start: Annotated[str, Widget("period", advanced=True, group="Stochastic simulation", show_if=("errors", ("sample",)),
                                          help="the dataset's periods to resample from: first (empty = its active sample's)")] = ""
    residual_end: Annotated[str, Widget("period", advanced=True, group="Stochastic simulation", show_if=("errors", ("sample",)),
                                        help="the dataset's periods to resample from: last")] = ""
    error_scale: Annotated[str, Widget("text", advanced=True, group="Stochastic simulation",
                                       help="multiply the errors drawn in some periods, e.g. 2026Q2=0.5 (a backward-looking model)")] = ""
    workers: Annotated[int, Widget("number", min=1, max=256, advanced=True, group="Stochastic simulation",
                                   help="processes solving the draws (a backward-looking model); 1 = this one; the draws are "
                                        "the same for any number")] = 1
    adjust: Annotated[str, Widget("object", source="dict", advanced=True, group="Scenario", empty="empty: none",
                                  help="add factors (Model > Add factors) added to the equations, so the model tracks the data")] = ""
    partial: Annotated[bool, Widget("checkbox", advanced=True, group="Scenario",
                                    help="hold only in the periods given a value; elsewhere the variable's equation determines "
                                         "it and its free variable keeps its data (Newton, Gauss-Seidel)")] = False

    def _errors(self) -> Any:
        """The residual sample resampled (errors: sample): the dataset's series chosen, over the periods chosen, or
        the add factors given."""
        from ..calls import make_call
        from ..codec import Ref

        sample: Any = Ref(self.residuals)
        if self.residual_series.strip():
            sample = make_call("pymetrix:dataset.keep", sample, names=tuple(_names(self.residual_series)))
        if self.residual_start or self.residual_end:
            sample = make_call("pymetrix:dataset.over", sample, sample=(self.residual_start or None, self.residual_end or None))
        return sample

    def _error_scale(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for part in _names(self.error_scale):
            period, sep, value = part.partition("=")
            try:
                out[period.strip()] = float(value)
            except ValueError:
                raise SpecificationError(f"write each as period=multiplier, e.g. 2026Q2=0.5, not {part!r}") from None
            if not sep or not period.strip():
                raise SpecificationError(f"write each as period=multiplier, e.g. 2026Q2=0.5, not {part!r}")
        return out
    # -- end of the model dialogs batch's fields ---------------------------------------------------------------------

    def _stochastic(self) -> dict[str, Any]:
        if not self.draws:
            return {}
        out: dict[str, Any] = {"draws": self.draws, "seed": self.seed}
        if self.errors == "sample":
            out["errors"] = self._errors()
        elif self.errors != "normal":
            out["errors"] = self.errors
        if self.error_scale.strip():
            out["error_scale"] = self._error_scale()
        if self.workers > 1:
            out["workers"] = self.workers
        if self.shock_sd.strip():
            out["shock_sd"] = _calibration(self.shock_sd)
        if self.coefficients:
            out["coefficients"] = True
        return out

    def _solver(self) -> Any:
        solver = build(registry("solvers").get(self.solver), self.solver_settings)
        if not self.fallback:
            return solver
        from ..models.solvers import Fallback, GaussSeidel, Newton

        return Fallback(solver, GaussSeidel(damping=0.5, max_iter=400), Newton(line_search=True))

    def _period_by_period(self) -> bool:
        from ..models.solvers import FirstOrder, PerfectForesight

        return not isinstance(build(registry("solvers").get(self.solver), self.solver_settings), (FirstOrder, PerfectForesight))

    def _scenario(self) -> Any:
        import dataclasses

        from ..codec import Fields, Ref
        from ..models import Scenario

        if not (self.shift or self.set_to or self.hold or self.free or self.unanticipated or self.hold_sd or self.free_sd
                or self.hold_lower or self.hold_upper):
            scenario = None
        else:
            scenario = Scenario(set=_paths(self.set_to), shift=_paths(self.shift), hold=_paths(self.hold),
                                free=tuple(_names(self.free)), unanticipated=tuple(_names(self.unanticipated)),
                                hold_sd=_paths(self.hold_sd), free_sd=_calibration(self.free_sd) if self.free_sd.strip() else {},
                                hold_lower=_paths(self.hold_lower), hold_upper=_paths(self.hold_upper),
                                **({"partial": True} if self.partial and self.hold else {}))
        if not self.adjust:
            return scenario
        given = {f.name: getattr(scenario, f.name) for f in dataclasses.fields(Scenario) if f.init} if scenario is not None else {}
        return Fields(Scenario, {**given, "adjust": Ref(self.adjust)})  # the add factors, by name

    def validate(self, session: Session) -> list[str]:
        try:
            self._scenario()
        except ValueError as exc:
            return [f"scenario: {exc}"]
        try:
            self._stochastic()
        except (ValueError, SpecificationError) as exc:
            return [f"stochastic simulation: {exc}"]
        if self.errors == "sample" and self.draws:
            if not self.residuals:
                return ["errors: sample: choose the residuals to resample"]
            if self.residuals not in session.objects:
                return [f"no residuals named {self.residuals!r}"]
            if isinstance(session[self.residuals], dict) and (self.residual_series.strip() or self.residual_start or self.residual_end):
                return ["the series and periods to resample are a dataset's: add factors are resampled as they are"]
        if self.adjust and self.adjust not in session.objects:
            return [f"no add factors named {self.adjust!r}"]
        if (self.fallback or self.ordering != "joint") and not self._period_by_period():
            return ["fallback and ordering by blocks are for the period-by-period solvers (Newton, Gauss-Seidel)"]
        try:
            links = _links(self.links)
        except SpecificationError as exc:
            return [f"links: {exc}"]
        if links and not self.over.strip():
            return ["links: give the panel's entity axis (over) too"]
        if self.regimes.strip():
            from ..models.solvers import FirstOrder, PerfectForesight

            if not isinstance(self._solver(), (FirstOrder, PerfectForesight)):
                return ["regimes: choose the first-order solver or perfect foresight"]
            problems = _regime_problems(self.regimes)
            if problems:
                return problems
        missing = [link.weights.name for link in links if link.weights.name not in session.objects]
        return [f"links: no {name} in the session (a matrix of weights)" for name in missing]

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:model.solve", _model_fields(self.equations, self.params, self.over, self.links), output=self.name,
                         recorded_by=self.command_id, data=Ref(self.data), span=(self.start, self.end), scenario=self._scenario(),
                         solver=self._solver(), **self._stochastic(), **({"regimes": self.regimes.strip()} if self.regimes.strip() else {}),
                         **({"ordering": self.ordering} if self.ordering != "joint" else {}))

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@migration("pymetrix:solve_model", 1)
def _solve_model_hold(fields: dict[str, Any]) -> dict[str, Any]:  # schema 2: target became hold
    if "target" in fields:
        fields["hold"] = fields.pop("target")
    return fields


@positional()
@command(menu="Model/Forecast from estimated model...", id="pymetrix:forecast_model")
@dataclass(frozen=True)
class ForecastModel(Command):
    """Forecast from an estimated model (Model > Estimate model): its variables start at their Kalman-smoothed values at
    the end of the data and follow its solution, and the observed series come through the measurement equations.

    Shock paths (anticipated unless listed as unanticipated) and targets held by free shocks make scenarios. With
    draws, a stochastic simulation too: the estimated shocks drawn in every period, for fan charts and quantiles.
    Choose the posterior (Model > Metropolis-Hastings) instead of the estimated model for parameter uncertainty as
    well: the model solved and filtered again at each posterior draw (tick Measurement errors to draw the observed
    series' measurement errors too, for bands in the data's terms). Newer data are filtered with the estimated model
    first; Tunes put judgement on that filtered state (a multivariate filter's potential growth, say), soft with their
    standard deviations, as Kalman filter's do.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("forward-looking-models", "forecast-workflow")

    source: Annotated[str, Widget("object", source="FittedModel,Posterior",
                                  help="an estimated model, or its posterior (Metropolis-Hastings) for parameter uncertainty too")]
    start: Annotated[str, Widget("period", help="the first forecast period")]
    end: Annotated[str, Widget("period", help="the last forecast period; far ahead, a stationary model returns to its steady state")]
    data: Annotated[str, Widget("object", source="Dataset", empty="empty: the data the model was estimated on", advanced=True,
                                help="newer data, filtered with the estimated model; empty = the estimation's data")] = ""
    shift: Annotated[str, Widget("text", group="Scenario", help="add to shocks, e.g. ei[2025Q1]=0.25")] = ""
    set_to: Annotated[str, Widget("text", group="Scenario", help="set shocks, e.g. ey[2025Q1:2025Q2]=-1")] = ""
    hold: Annotated[str, Widget("text", group="Scenario", help="hold model variables (exogenize), e.g. i[2025Q1:2025Q4]=0.5")] = ""
    free: Annotated[str, Widget("text", group="Scenario", help="one shock per held variable, in order, solved to hold it (endogenize); "
                                                                "more free shocks than holds: a least-norm plan")] = ""
    unanticipated: Annotated[str, Widget("text", advanced=True, group="Scenario", help="shocks that are surprises; others are known in advance")] = ""
    hold_sd: Annotated[str, Widget("text", advanced=True, group="Scenario",
                                   help="soft holds: a standard deviation, e.g. y[2025Q4]=0.25 or y=0.25; empty or 0 = exact")] = ""
    free_sd: Annotated[str, Widget("text", advanced=True, group="Scenario",
                                   help="least-norm plan: the free shocks' sizes, e.g. ei=0.2, ey=0.5 (the estimated sizes are a "
                                        "natural choice); the smallest shocks in these units that meet the holds")] = ""
    draws: Annotated[int, Widget("number", advanced=True, min=0, max=100_000, step=100, group="Stochastic simulation",
                                 help="draws of the estimated shocks, for fan charts and quantiles; 0 = none")] = 0
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, group="Stochastic simulation",
                                help="random seed of the draws; the same seed gives the same fan")] = 0
    name: str = "model_forecast"
    shocks: Annotated[bool, Widget("checkbox", advanced=True, group="Stochastic simulation",
                                   help="from a posterior: draw shocks too (untick for parameter uncertainty alone)")] = True
    occbin: Annotated[bool | None, Widget("choice", advanced=True, group="Scenario",
                                          help="respect the model's occasionally binding constraints (its max or min) with OccBin; "
                                               "empty = when it was estimated with the OccBin filter")] = None
    regimes: Annotated[str, Widget("text", advanced=True, group="Regimes",
                                   help="parameters that change at known dates in the forecast, known in advance, after the model's "
                                        "own regimes: e.g. 2025Q1..2026Q4: rho=1, phi_pi=0 (a while), 2027Q1: phi_pi=2 (for good); "
                                        "2027Q1 surprise: phi_pi=2 is unknown until it starts")] = ""
    hold_lower: Annotated[str, Widget("text", advanced=True, group="Scenario",
                                      help="ranges keep a variable at or above, e.g. pi[2025Q1:2025Q4]=1.5; "
                                           "the free shocks move only as far as needed")] = ""
    hold_upper: Annotated[str, Widget("text", advanced=True, group="Scenario",
                                      help="ranges keep a variable at or below, e.g. pi=3")] = ""
    measurement_errors: Annotated[bool, Widget("checkbox", advanced=True, group="Stochastic simulation",
                                               help="from a posterior: draw the observed series' measurement errors too")] = False
    tunes: Annotated[str, Widget("text", advanced=True, group="Tunes",
                                 help="judgement on the filtered state the forecast starts from (give Data): g_bar[2025Q4]=2.2, "
                                      "several separated by commas; as Model > Analysis > Kalman filter's")] = ""
    tune_sd: Annotated[str, Widget("text", advanced=True, group="Tunes",
                                   help="standard deviations that make the tunes soft: g_bar[2025Q4]=0.4; empty = exact")] = ""
    tune_source: Annotated[str, Widget("text", advanced=True, group="Tunes",
                                       help="where the tunes came from, recorded with the forecast: g_bar=potential (a session "
                                            "object, such as the multivariate filter's estimates)")] = ""

    schema_version: ClassVar[int] = 2  # 2: target became hold

    def _scenario(self) -> Any:
        from ..models import Scenario

        if not (self.shift or self.set_to or self.hold or self.free or self.unanticipated or self.hold_sd or self.free_sd
                or self.hold_lower or self.hold_upper):
            return None
        return Scenario(set=_paths(self.set_to), shift=_paths(self.shift), hold=_paths(self.hold),
                        free=tuple(_names(self.free)), unanticipated=tuple(_names(self.unanticipated)),
                        hold_sd=_paths(self.hold_sd), free_sd=_calibration(self.free_sd) if self.free_sd.strip() else {},
                        hold_lower=_paths(self.hold_lower), hold_upper=_paths(self.hold_upper))

    def validate(self, session: Session) -> list[str]:
        if self.data and self.data not in session.objects:
            return [f"no dataset named {self.data!r}"]
        try:
            self._scenario()
        except ValueError as exc:
            return [f"scenario: {exc}"]
        if self.source not in session.objects:
            return [f"no estimated model named {self.source!r}"]
        if (self.tunes.strip() or self.tune_sd.strip()) and not self.data:
            return ["tunes are judgement on the data filtered again: give the Data to filter (under Advanced)"]
        if (self.tune_sd.strip() or self.tune_source.strip()) and not self.tunes.strip():
            return ["give the tunes whose standard deviations or source these are"]
        try:
            _paths(self.tunes), _paths(self.tune_sd)
            sources = _tune_sources(self.tune_source)
        except ValueError as exc:
            return [f"tunes: {exc}"]
        missing = [o for o in sources.values() if o not in session.objects]
        if missing:
            return [f"tune sources: no object named {missing[0]!r}"]
        problems = _regime_problems(self.regimes)
        if problems:
            return problems
        if type(session.objects[self.source]).__name__ == "Posterior":  # pymetrix-macro's posterior (the plugin made it)
            return [] if self.draws >= 2 else ["give the number of posterior draws to forecast at (draws), e.g. 500"]
        if self.measurement_errors:
            return ["measurement errors are drawn only from a posterior: choose one (Model > Metropolis-Hastings)"]
        return [] if self.shocks else ["untick shocks only for a posterior: choose one (Model > Metropolis-Hastings)"]

    def to_call(self, session: Session) -> Any:
        from ..calls import method_call
        from ..codec import Ref

        extra: dict[str, Any] = {"scenario": self._scenario()} if self._scenario() is not None else {}
        if self.data:
            extra["data"] = Ref(self.data)
        if self.draws:
            extra.update(draws=self.draws, seed=self.seed)
        if not self.shocks:
            extra["shocks"] = False
        if self.occbin is not None:
            extra["occbin"] = self.occbin
        if self.regimes.strip():
            extra["regimes"] = self.regimes.strip()
        if self.measurement_errors:
            extra["measurement_errors"] = True
        if self.tunes.strip():
            extra["tunes"] = _paths(self.tunes)
            if self.tune_sd.strip():
                extra["tune_sd"] = _paths(self.tune_sd)
            if self.tune_source.strip():  # the source by its name and the object, so the record names it
                extra["tune_source"] = {v: (o, Ref(o)) for v, o in _tune_sources(self.tune_source).items()}
        return method_call(type(session[self.source]), "forecast", Ref(self.source), output=self.name, recorded_by=self.command_id,
                           span=(self.start, self.end), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        args = [repr((self.start, self.end))] + ([f"data={self.data}"] if self.data else [])
        scenario = self._scenario()
        args += [f"scenario={_code(scenario)}"] if scenario is not None else []
        args += [f"draws={self.draws}"] if self.draws else []
        args += [] if self.shocks else ["shocks=False"]  # in the order of the call's arguments, as recorded
        args += [f"seed={self.seed}"] if self.draws else []
        args += [f"occbin={self.occbin!r}"] if self.occbin is not None else []
        args += [f"regimes={self.regimes.strip()!r}"] if self.regimes.strip() else []
        args += ["measurement_errors=True"] if self.measurement_errors else []
        return f"{self.name} = {self.source}.forecast({', '.join(args)})"


@migration("pymetrix:forecast_model", 1)
def _forecast_model_hold(fields: dict[str, Any]) -> dict[str, Any]:  # schema 2: target became hold
    if "target" in fields:
        fields["hold"] = fields.pop("target")
    return fields


@positional()
@command(menu="Model/Check model...")
@dataclass(frozen=True)
class CheckModel(Command):
    """Check a model before solving it: every equation contains the variable it determines, the simultaneous blocks,
    the parameters, the timing of lags, leads and shocks, and, given a period, whether the data supply the starting
    values and exogenous paths. For a forward-looking model, also the steady state and the Blanchard-Kahn conditions.
    The model can be a whole one however it was made (imported from an IRIS, Dynare or EViews file, or built): an
    imported model is checked with its own shocks and steady-state guesses, unless Shocks are given.

    Run it before solving: most failures to solve come from an equation that does not determine its variable, a
    parameter with no value, a missing exogenous path or a shock listed with the wrong timing. The Blanchard-Kahn
    conditions compare the stable roots with the predetermined variables: too few stable roots means no stable
    solution (often a sign error or a policy rule that responds too strongly), too many means the solution is not
    unique (indeterminacy, e.g. a Taylor rule responding less than one for one to inflation).
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ('model-solution',)

    equations: Annotated[str, Widget("object", source="FittedEquation,Equation,Model,Template,DynareModel,EViewsXmlModel",
                                     multiple=True, help="fitted equations and identities, or a model, however it was made "
                                                         "(imported from IRIS, Dynare, EViews or built)")]
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    start: Annotated[str, Widget("period", group="Solution period", help="optional: check the data cover it")] = ""
    end: Annotated[str, Widget("period", group="Solution period", help="with Start, the solution period the data must cover")] = ""
    shocks: Annotated[str, Widget("text", help="random exogenous variables of a forward-looking model, e.g. ey, epi")] = ""
    params: Annotated[str, Widget("text", help="values for the parameters of equations not estimated, e.g. b=0.99, k=0.1")] = ""
    name: str = "model_check"
    steady: Annotated[bool | None, Widget("choice", advanced=True,
                                          help="check the steady state too: automatic (when the model has one), yes or no")] = None

    def _span(self) -> tuple[str, str] | None:
        return (self.start, self.end) if self.start and self.end else None

    def to_call(self, session: Session) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        data = Ref(self.data) if self.data in session.objects else None  # the equations alone can be checked
        shocks, guess = _imported_shocks(self.equations, session)
        return make_call("pymetrix:model.check", _model_fields(self.equations, self.params), output=self.name, recorded_by=self.command_id,
                         data=data, span=self._span(), shocks=_names(self.shocks) or shocks,
                         **({"steady": self.steady} if self.steady is not None else {}), **({"guess": guess} if guess else {}))

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        """The code without a session: as if the chosen dataset were there (none chosen, ``data=""``: no data). The
        dialog and the recorded step build it from the session instead, leaving out a dataset it does not have."""
        from .session import Session

        preview = Session()
        if self.data:
            preview.objects[self.data] = None  # as if the dataset were there
        return self.to_call(preview).to_code()


def _imported_shocks(equations: str, session: Any) -> tuple[tuple[str, ...], dict[str, float]]:
    """The shocks and steady-state guesses of the imported models among ``equations`` (an IRIS or EViews template, a
    Dynare model), as their own ``check`` uses them, so checking one in a dialog checks what the API does."""
    objects = getattr(session, "objects", None) or {}
    shocks: list[str] = []
    guess: dict[str, float] = {}
    for n in _names(equations):
        obj = objects.get(n)
        if type(obj).__name__ not in ("Template", "DynareModel"):
            continue
        own = obj.shocks if type(obj).__name__ == "Template" else obj.exogenous
        shocks += [s for s in own if s not in shocks]
        guess.update({k: float(v) for k, v in dict(obj.guess or {}).items()})
    return tuple(shocks), guess


def _tune_sources(text: str) -> dict[str, str]:
    """Tune sources typed in a dialog: ``g_bar=potential`` (a variable and the session object its tunes came from),
    several separated by commas -> ``{"g_bar": "potential"}``."""
    import re

    out: dict[str, str] = {}
    for part in [p.strip() for p in text.split(",") if p.strip()]:
        m = re.fullmatch(r"([^\W\d]\w*)\s*=\s*([^\W\d]\w*)", part)
        if not m:
            raise SpecificationError(f"tune sources: write g_bar=potential (a variable and the object its tunes came from), not {part!r}")
        if m.group(1) in out:
            raise SpecificationError(f"tune sources: {m.group(1)} is given twice")
        out[m.group(1)] = m.group(2)
    return out


def _paths(text: str) -> dict[str, Any]:
    """Scenario values: ``name=value`` for every period, ``name[2025Q1:2025Q4]=value`` for a range, ``name[2026Q1]=value``
    for one period; several, separated by commas."""
    import re

    import pandas as pd

    out: dict[str, Any] = {}
    for part in [p.strip() for p in text.split(",") if p.strip()]:
        m = re.fullmatch(r"([^\W\d]\w*)\s*(?:\[\s*([^\]:]+?)\s*(?::\s*([^\]]+?)\s*)?\])?\s*=\s*(.+)", part)
        if not m:
            raise SpecificationError(f"write name=value or name[2025Q1:2025Q4]=value, not {part!r}")
        name, first, last, value = m.group(1), m.group(2), m.group(3), float(m.group(4))
        if first is None:
            out[name] = value
            continue
        start = pd.Period(first)
        periods = pd.period_range(start, pd.Period(last, freq=start.freq) if last else start, freq=start.freq)
        if not len(periods):
            raise SpecificationError(f"{part!r}: the range is empty")
        path = out.get(name) if isinstance(out.get(name), dict) else {}
        path.update({str(q): value for q in periods})
        out[name] = path
    return out


# public as pymetrix.extension.dialog_values (provisional: may change in a minor version)
def _calibration(text: str) -> dict[str, float]:
    """Parameter values typed in a dialog: ``b=0.99, k=0.1`` -> {"b": 0.99, "k": 0.1}; anything else refused."""
    args, kw = parse_options(text)
    if args:
        raise SpecificationError(f"give parameter values as name=value, not {args[0]!r}")
    return {k: float(v) for k, v in kw.items()}


# public as pymetrix.extension.dialog_model_fields (provisional: may change in a minor version)
def _model_fields(equations: str, params: str, over: str = "", links: str = "") -> Any:
    """The model a dialog solves, checks or calibrates, naming its equations: ``Model([fc, fi], params=...)``; with
    ``over``, solved for each entity of a panel, and with ``links``, jointly."""
    from ..codec import Fields, Ref

    fields: dict[str, Any] = {"equations": tuple(Ref(n) for n in _names(equations)), "params": _calibration(params) or None}
    if over.strip():
        fields["over"] = over.strip()
    if links.strip():
        fields["links"] = _links(links)
    return Fields(Model, fields)


# public as pymetrix.extension.dialog_assignments (provisional: may change in a minor version)
def _assignments(text: str) -> dict[str, str]:
    """``growth = 400*dlog(gdp); infl = 400*dlog(cpi)``: names and expressions, separated by semicolons."""
    out = {}
    for part in filter(None, (p.strip() for p in text.split(";"))):
        name, sep, expr = part.partition("=")
        if not sep or not name.strip().isidentifier() or not expr.strip():
            raise SpecificationError(f"{part!r}: write each as name = expression, separated by semicolons")
        out[name.strip()] = expr.strip()
    return out


def _links(text: str) -> tuple[Any, ...]:
    """``ys = trade @ y, world = shares @ y``: links made from a variable by a matrix of weights named in the session."""
    from ..codec import Ref

    out = []
    for part in filter(None, (p.strip() for p in re.split(r"[;,]", text))):
        from ..models._layer import layer

        Link = layer("links", "Link")  # linked entities are the DSGE layer's (pymetrix-macro)
        m = re.fullmatch(r"([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)\s*@\s*([A-Za-z_]\w*)", part)
        if m is None:
            raise SpecificationError(f"{part!r}: write each link as name = weights @ variable, e.g. ys = trade @ y")
        out.append(Link(m.group(1), m.group(3), Ref(m.group(2))))
    return tuple(out)


# public as pymetrix.extension.dialog_regime_problems (provisional: may change in a minor version)
def _regime_problems(text: str) -> list[str]:
    """What is wrong with regimes typed as text (``2009Q1: phi_pi=1.2; 2025Q1..2026Q4: rho=1``), if anything."""
    from ..errors import PluginUnavailable
    from ..models._layer import layer

    if not text.strip():
        return []
    try:
        parse_regimes = layer("regimes", "parse_regimes")  # regimes are pymetrix-macro's
    except PluginUnavailable as exc:
        return [str(exc)]
    try:
        parse_regimes(text)
    except SpecificationError as exc:
        return [f"regimes: {exc}"]
    return []


# public as pymetrix.extension.dialog_bounds (provisional: may change in a minor version)
def _bounds(text: str) -> dict[str, tuple[float, float]]:
    """``kappa=(0.01, 5); rho=(0, 0.99)`` -> {"kappa": (0.01, 5.0), "rho": (0.0, 0.99)}."""
    import re

    out = {}
    for item in [t.strip() for t in re.split(r"[;\n]", text) if t.strip()]:
        m = re.fullmatch(r"([\w.@]+)\s*=\s*\(?([^,()]+),([^,()]+)\)?", item)  # phi_pi@2009Q1: a regime's value
        try:
            low, high = float(m.group(2)), float(m.group(3))  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            raise SpecificationError(f"give bounds as name=(low, high): {item!r}") from None
        if not low < high:
            raise SpecificationError(f"the lower bound must be below the upper: {item!r}")
        out[m.group(1)] = (low, high)  # type: ignore[union-attr]
    return out


# public as pymetrix.extension.dialog_prior_specs (provisional: may change in a minor version)
def _prior_specs(text: str) -> dict[str, tuple[str, list[float]]]:
    """Priors typed in a dialog, as (distribution, arguments) by parameter (``pymetrix.estimation.priors.specs``)."""
    from ..estimation.priors import specs

    return specs(text)


# public as pymetrix.extension.dialog_priors (provisional: may change in a minor version)
def _priors(text: str) -> dict[str, Any]:
    """Priors typed in a dialog, as prior objects by parameter (``pymetrix.estimation.priors.parse``)."""
    from ..estimation.priors import parse

    return parse(text)


_parse_options = parse_options


@positional()
@command(menu="Test/Run test...")
@dataclass(frozen=True)
class RunTest(Command):
    """Run a specification or diagnostic test on a fit, a VAR or VECM, or a dataset.

    The list shows only tests that apply to the chosen object; the test's settings appear below it.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ('diagnostic-tests', 'unit-roots')
    schema_version: ClassVar[int] = 2  # 2: target became source

    source: Annotated[str, Widget("object", source="FittedEquation,FittedVAR,FittedVECM,Dataset",
                                  help="the object to examine: a fit, a VAR or VECM, or a dataset")]
    test: Annotated[str, Widget("test", depends_on="source")]
    options: Annotated[str, Widget("options", depends_on="test", group="Test settings")] = ""
    name: str = "test"

    def validate(self, session: Session) -> list[str]:
        if self.source not in session.objects:
            return [f"no object named {self.source!r}"]
        allowed = available_tests(session[self.source])
        return [] if self.test in allowed else [f"{self.test!r} does not apply to {self.source!r}; choose one of {allowed}"]

    def to_call(self, session: Session) -> Any:
        from ..calls import method_call
        from ..codec import Ref

        args, kw = _parse_options(self.options)
        return method_call(type(session[self.source]), "test", Ref(self.source), output=self.name, recorded_by=self.command_id,
                           name=self.test, args=tuple(args), **kw)

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        args, kw = _parse_options(self.options)
        extra = "".join(f", {a!r}" for a in args) + "".join(f", {k}={v!r}" for k, v in kw.items())
        return f"{self.name} = {self.source}.test({self.test!r}{extra})"


@migration("pymetrix:run_test", 1)
def _run_test_source(fields: dict[str, Any]) -> dict[str, Any]:  # schema 2: target became source
    if "target" in fields:
        fields["source"] = fields.pop("target")
    return fields


@migration("pymetrix:solve_model", 2)
def _solve_model_workers(fields: dict[str, Any]) -> dict[str, Any]:  # schema 3: 1 is this process (0 was)
    if fields.get("workers") == 0:
        fields["workers"] = 1
    return fields


def _hac_lags_zero_was_automatic(fields: dict[str, Any]) -> dict[str, Any]:
    """Steps saved before: hac_lags 0 meant automatic, which is now empty (0 is now no lags, White's errors)."""
    if fields.get("hac_lags") in (0, "0"):
        fields["hac_lags"] = None
    return fields


def _saved_bands(**before: Any) -> Any:
    """Steps saved before the band settings followed each model's own default keep the bands they had: the dialog's
    old values (an impulse response's 500 draws and 0.95 coverage) wherever the step left them out."""

    def migrate(fields: dict[str, Any]) -> dict[str, Any]:
        for name, value in before.items():
            fields.setdefault(name, value)
        return fields

    return migrate


migration("pymetrix:impulse_response", 1)(_saved_bands(draws=500, coverage=0.95))
migration("pymetrix:variance_decomposition", 1)(_saved_bands(coverage=0.68))
migration("pymetrix:historical_decomposition", 1)(_saved_bands(coverage=0.95))
migration("pymetrix:fit_equation", 1)(_hac_lags_zero_was_automatic)
migration("pymetrix:fit_rolling", 1)(_hac_lags_zero_was_automatic)


# the DSGE dialogs moved to the pymetrix-macro plugin (pymetrix_macro.commands.model_dsge): their old import path still
# works where it is installed, and says how to install it where not
_MOVED = frozenset({"Calibrate", "ImportDynare", "ImportIris", "SolveRationalExpectations", "LoadTemplate", "StateSpaceForm", "KalmanFilter",
                    "EstimateModel", "EstimateDSGEVAR", "RunMCMC", "RunSMC", "CheckIdentification"})


def __getattr__(name: str) -> Any:
    if name in _MOVED:
        from .. import _macro

        return _macro.name_in(_macro.DIALOG_NAMES, __name__, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
