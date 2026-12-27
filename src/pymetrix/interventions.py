"""Intervention analysis and transfer-function models: the effect of an event or a policy change on a series.

    pulse("2024Q1"), step("2024Q1"), ramp("2024Q1", "2024Q4"), temporary("2024Q1", decay=0.7), seasonal_pulse("2024Q1")
    SARIMA("infl", order=(1, 0, 0), interventions=['step("2011Q1")']).fit(data)          # fixed-shape interventions
    tf = TransferFunction("infl", inputs=['step("2011Q1")', Transfer('pulse("2011Q1")', den=1)], order=(1, 0, 0)).fit(data)
    tf.effects(horizon=8)       # the effect path: total, permanent and temporary parts, cumulative
    tf.forecast(horizon=8)      # forecasts that carry the intervention's dynamics forward as it unwinds
    tf.plot()                   # actual, the counterfactual without the interventions, and the effect

The intervention regressors are functions of the data's dates, written in formulas (Box and Tiao 1975): a pulse
(1 in one period), a step (1 from the date on), a ramp, a temporary effect (a pulse through 1 / (1 - delta L), so
1, delta, delta^2, ...) and a seasonal pulse (the date's season, every year from the date on).

A transfer function (Box and Jenkins, chapter 10) lets the data choose the dynamics of the response to an input x:

    y_t = sum_j omega_j(L) / delta_j(L) L^b_j x_jt + N_t,      N_t an ARIMA(p, d, q)(P, D, Q)s disturbance,

with omega(L) = omega_0 + omega_1 L + ... + omega_r L^r (``num``), delta(L) = 1 - delta_1 L - ... - delta_s L^s
(``den``) and delay b. An input is an intervention (``step("2024Q1")``) or a series of the data. The model is estimated
by exact Gaussian maximum likelihood (statsmodels' SARIMAX, through the Kalman filter): given the deltas, the filtered
inputs are regressors and the omegas, ARIMA parameters and variance are SARIMAX's estimates; the deltas maximise that
profile likelihood (restricted to the stable region), and every parameter's standard error comes from the numerical
Hessian of the full log likelihood at the joint maximum. The filter starts from zero before the input's first value
(an intervention is zero before its date; a series input is taken as zero before the data begin).

The effect of an intervention input is omega(L) / delta(L) L^b applied to it. It is split into a permanent part, the
long-run gain omega(1) / delta(1) times the input (a step or a ramp: the level it settles at), and a temporary part,
the rest, which dies away (all of a pulse's, a temporary's or a seasonal pulse's effect is temporary). The
counterfactual is the series less the effects; forecasts extend the inputs (dates are known in advance) so the
effects carry on and unwind in the forecast periods.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

import numpy as np
import pandas as pd

from pymetrix._lazy import stats as sps

from ._lineage import records_forecast
from ._api import api, complement, renamed_arguments, renamed_call
from .adapters import require
from .errors import SpecificationError
from .forms import Widget
from .output import Table
from .results import BackendResult
from ._maturity import maturity
from ._positional import positional

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["FittedTransferFunction", "Transfer", "TransferFunction", "check_interventions", "intervention", "intervention_frame"]

_KINDS = ("pulse", "step", "ramp", "temporary", "seasonal_pulse")
_PERMANENT = ("step", "ramp")  # inputs that settle at a nonzero level


def _parse_intervention(text: str) -> Any:
    from .expr import parse_expression
    from .expr.nodes import is_intervention

    node = parse_expression(text)
    if not is_intervention(node):
        raise SpecificationError(f"{text!r} is not an intervention: write pulse(\"2024Q1\"), step(\"2024Q1\"), ramp(\"2024Q1\"), "
                                 "temporary(\"2024Q1\", decay=0.7) or seasonal_pulse(\"2024Q1\")")
    return node


def check_interventions(items: Any) -> tuple[str, ...]:
    """The interventions as their canonical text (``pulse("2024Q1")``), each checked to be one."""
    if items is None:
        return ()
    if isinstance(items, str):
        from .stats.equation_tests import _split_top_level

        items = _split_top_level(items)
    return tuple(str(_parse_intervention(str(t))) for t in items)


def _values(node: Any, periods: pd.PeriodIndex) -> np.ndarray:
    from .expr.rows import intervention_values

    args = [a.id if hasattr(a, "id") else a.value for a in node.args]
    return intervention_values(node.fn, args, periods)


@maturity("experimental")
@api("pymetrix:intervention")
def intervention(kind: Literal["pulse", "step", "ramp", "temporary", "seasonal_pulse"], date: Any, index: Any,
                 decay: float | None = None, end: Any = None) -> pd.Series:
    """An intervention regressor on the periods ``index`` (a PeriodIndex, or a Dataset's dates): ``pulse`` (1 at
    ``date``), ``step`` (1 from ``date`` on), ``ramp`` (1, 2, 3... from ``date``; to 1 at ``end`` if given),
    ``temporary`` (``decay``^k k periods after ``date``) or ``seasonal_pulse``. The same as the formula functions
    ``pulse("2024Q1")`` and the rest."""
    if hasattr(index, "frame"):
        index = index.frame.index
    periods = pd.PeriodIndex(index)
    if kind not in _KINDS:
        raise SpecificationError(f"kind is one of {', '.join(_KINDS)}, not {kind!r}")
    text = f'{kind}("{date}"' + (f', "{end}"' if end is not None and kind == "ramp" else "")
    if kind == "temporary":
        if decay is None:
            raise SpecificationError("a temporary intervention needs decay=, e.g. 0.7")
        text += f", decay={float(decay)!r}"
    node = _parse_intervention(text + ")")
    return pd.Series(_values(node, periods), index=periods, name=str(node))


def intervention_frame(items: Sequence[str], periods: pd.PeriodIndex) -> pd.DataFrame:
    """The interventions' values on ``periods``, a column each named by its text."""
    return pd.DataFrame({t: _values(_parse_intervention(t), periods) for t in items}, index=periods)


@positional()
@dataclass(frozen=True)
class Transfer:
    """One input of a transfer function: omega(L) / delta(L) L^delay applied to ``input``, an intervention
    (``step("2024Q1")``) or a series of the data; ``num`` is the order of omega(L) (0: one coefficient), ``den`` the
    order of delta(L) (0: no decay; 1: a geometric decay at rate delta)."""
    maturity: ClassVar[str] = "experimental"

    input: str
    num: int = 0
    den: int = 0
    delay: int = 0

    def __post_init__(self) -> None:
        if min(self.num, self.den, self.delay) < 0:
            raise SpecificationError("num, den and delay are whole numbers, none negative")
        if self.den > 4:
            raise SpecificationError("den is at most 4")
        object.__setattr__(self, "input", self.input.strip())

    @property
    def is_intervention(self) -> bool:
        from .expr import parse_expression
        from .expr.nodes import is_intervention

        try:
            return is_intervention(parse_expression(self.input))
        except Exception:  # noqa: BLE001 - a series or an expression of series
            return False

    @property
    def kind(self) -> str:
        """``permanent`` for a step or ramp, ``temporary`` for a pulse, temporary or seasonal pulse, ``series`` for
        a series input."""
        if not self.is_intervention:
            return "series"
        return "permanent" if _parse_intervention(self.input).fn in _PERMANENT else "temporary"

    def names(self) -> list[str]:
        omegas = [f"omega{i}" for i in range(self.num + 1)]
        deltas = [f"delta{i}" for i in range(1, self.den + 1)]
        return [f"{self.input}: {n}" for n in omegas + deltas]


def _as_transfer(item: Any) -> Transfer:
    if isinstance(item, Transfer):
        return item
    if isinstance(item, str):
        return Transfer(item)
    if isinstance(item, dict):
        return Transfer(**item)
    if isinstance(item, (tuple, list)):  # ("x", 1, 1, 0): input, num, den, delay
        names = ("input", "num", "den", "delay")
        if len(item) > len(names):
            raise SpecificationError(f"an input as a tuple is (input, num, den, delay), not {item!r}")
        return Transfer(**dict(zip(names, item, strict=False)))
    raise SpecificationError(f"an input is a Transfer(...) or an intervention or series as text, not {item!r}")


def _delta_poly(z: np.ndarray, den: int) -> np.ndarray:
    """delta_1..delta_den in the stable region from unconstrained ``z`` (statsmodels' transformation for AR)."""
    if den == 0:
        return np.zeros(0)
    tools = require("statsmodels.tsa.statespace.tools")
    return np.asarray(tools.constrain_stationary_univariate(np.asarray(z, float)), float)


def _delta_free(delta: np.ndarray) -> np.ndarray:
    if len(delta) == 0:
        return np.zeros(0)
    tools = require("statsmodels.tsa.statespace.tools")
    return np.asarray(tools.unconstrain_stationary_univariate(np.asarray(delta, float)), float)


def _filter(u: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """x_t = delta_1 x_{t-1} + ... + u_t, from zero."""
    from scipy.signal import lfilter

    return lfilter([1.0], np.r_[1.0, -np.asarray(delta, float)], u) if len(delta) else np.asarray(u, float)


@positional()
@dataclass(frozen=True)
class TransferFunction:
    """Rational transfer functions omega(L) / delta(L) of interventions or input series, with ARIMA disturbances,
    by exact maximum likelihood (statsmodels' SARIMAX for the disturbance; the decay parameters jointly).

    ``inputs`` are ``Transfer(input, num, den, delay)``, or an intervention or a series as text (no decay, one
    coefficient). ``order``, ``seasonal_order``, ``period`` and ``trend`` are SARIMA's: the disturbance's ARIMA.
    ``effects()`` gives each intervention's effect path (permanent and temporary parts, cumulative), ``forecast()``
    carries the dynamics into the forecast periods, ``plot()`` shows the series, its counterfactual and the effect.
    """
    maturity: ClassVar[str] = "experimental"

    label: ClassVar[str] = "Transfer function (intervention) model"
    topics: ClassVar[tuple[str, ...]] = ("interventions",)
    requires: ClassVar[tuple[str, ...]] = ("statsmodels",)
    wraps: ClassVar[str] = "statsmodels.tsa.statespace.sarimax.SARIMAX"

    series: Annotated[str, Widget("text", help="the series, unbroken in the sample")]
    inputs: Annotated[tuple[Any, ...], Widget("text", help='interventions or input series, e.g. step("2011Q1"); Transfer(..., den=1) for a decay')] = ()
    order: Annotated[tuple[int, int, int], Widget("text", help="(p, d, q) of the disturbance")] = (1, 0, 0)
    seasonal_order: Annotated[tuple[int, int, int], Widget("text", help="(P, D, Q) of the disturbance")] = (0, 0, 0)
    period: Annotated[int, Widget("number", help="the season length s; 0 = from the frequency (4 or 12)")] = 0
    trend: Annotated[Literal["auto", "n", "c", "t", "ct"], Widget("choice", help="auto: a constant without differencing, none with it")] = "auto"

    def __post_init__(self) -> None:
        items = (self.inputs,) if isinstance(self.inputs, (str, Transfer)) else tuple(self.inputs)
        object.__setattr__(self, "inputs", tuple(_as_transfer(i) for i in items))
        if not self.inputs:
            raise SpecificationError("a transfer function needs at least one input: an intervention or a series")
        object.__setattr__(self, "order", tuple(int(v) for v in self.order))
        object.__setattr__(self, "seasonal_order", tuple(int(v) for v in self.seasonal_order))

    def _sarima(self) -> Any:
        from .arima import SARIMA

        return SARIMA(self.series, self.order, seasonal_order=self.seasonal_order, period=self.period, trend=self.trend)

    def describe(self) -> str:
        parts = [f"{t.input}" + (f" (num {t.num}, den {t.den}" + (f", delay {t.delay})" if t.delay else ")") if t.num or t.den or t.delay else "")
                 for t in self.inputs]
        return f"Transfer function: {self._sarima().describe()} disturbance; inputs {', '.join(parts)}"

    def _inputs(self, data: Any, periods: pd.PeriodIndex) -> list[np.ndarray]:
        """Each input's raw values on ``periods`` (zero where a series has no value before the data begin)."""
        out = []
        for t in self.inputs:
            if t.is_intervention:
                out.append(_values(_parse_intervention(t.input), periods))
            else:
                if data is None:
                    raise SpecificationError(f"the input {t.input!r} is a series: give the data")
                values = data.eval(t.input) if t.input not in data.names else data[t.input]
                values = pd.Series(values).reindex(periods)
                inside = values.loc[: periods[-1]]
                if inside.isna().any() and inside.first_valid_index() is not None:
                    gap = inside.loc[inside.first_valid_index():]
                    if gap.isna().any():
                        raise SpecificationError(f"the input {t.input!r} has missing values for some periods ({gap[gap.isna()].index[0]}...)")
                out.append(values.fillna(0.0).to_numpy(float))
        return out

    def _columns(self, raw: list[np.ndarray], deltas: list[np.ndarray]) -> np.ndarray:
        """The regressors whose coefficients are the omegas: delta(L)^-1 L^(delay + i) x for i = 0..num."""
        cols = []
        for t, u, d in zip(self.inputs, raw, deltas):
            f = _filter(u, d)
            for i in range(t.num + 1):
                k = t.delay + i
                cols.append(np.r_[np.zeros(k), f[: len(f) - k]] if k else f)
        return np.column_stack(cols)

    def _split(self, z: np.ndarray) -> list[np.ndarray]:
        out, at = [], 0
        for t in self.inputs:
            out.append(_delta_poly(z[at: at + t.den], t.den))
            at += t.den
        return out

    @api("pymetrix:transfer_function.fit")
    def fit(self, data: Dataset, span: Any = None, presample: int = 200) -> FittedTransferFunction:
        """Estimate by exact maximum likelihood on the periods of ``span``. ``presample`` periods before the sample
        are used to start the filters of interventions dated before it."""
        from scipy.optimize import minimize

        from ._capture import capture, provenance_for
        from .arima import _season_length, _unbroken
        from .estimation.numdiff import hessian

        sarimax = require("statsmodels.tsa.statespace.sarimax")
        sar = self._sarima()
        s = _season_length(pd.PeriodIndex(data[self.series].index), self.period) if sar.seasonal else 0
        y = _unbroken(data, self.series, span, "a transfer function", 10)
        periods = pd.PeriodIndex(y.index)
        ext = pd.period_range(periods[0] - int(presample), periods[-1], freq=periods.freq)
        raw = self._inputs(data, ext)
        n_pre = int(presample)
        endog = pd.Series(y.to_numpy(float), index=y.index.to_timestamp(), name=self.series)
        P, D, Q = self.seasonal_order
        kw = dict(order=self.order, seasonal_order=(P, D, Q, s) if sar.seasonal else (0, 0, 0, 0), trend=sar._trend())
        n_delta = sum(t.den for t in self.inputs)
        names_x = [f"{t.input}: omega{i}" for t in self.inputs for i in range(t.num + 1)]

        def build(z: np.ndarray) -> Any:
            X = self._columns(raw, self._split(z))[n_pre:]
            return sarimax.SARIMAX(endog, exog=pd.DataFrame(X, index=endog.index, columns=names_x), **kw)

        def first_free(delta1: float) -> np.ndarray:
            """Unconstrained decay parameters with every input's first decay at ``delta1`` and the rest zero."""
            parts = [_delta_free(np.r_[delta1, np.zeros(t.den - 1)]) for t in self.inputs if t.den]
            return np.concatenate(parts) if parts else np.zeros(0)

        with capture() as caught:
            z = np.zeros(n_delta)
            result = None
            if n_delta:
                # the profile likelihood on a few decays (each a SARIMAX fit), then every parameter jointly from the best
                best = None
                for d1 in (0.0, 0.3, 0.6, 0.85, -0.5):
                    zz = first_free(d1)
                    try:
                        r = build(zz).fit(disp=False, method="bfgs")
                    except (np.linalg.LinAlgError, ValueError):
                        continue
                    if best is None or r.llf > best[1].llf:
                        best = (zz, r)
                if best is None:
                    raise SpecificationError("the transfer function could not be estimated at any starting decay")
                z0, r0 = best
                m0 = build(z0)
                free0 = np.r_[z0, np.asarray(m0.untransform_params(np.asarray(r0.params, float)), float)]

                def objective(v: np.ndarray) -> float:
                    try:
                        value = -float(build(v[:n_delta]).loglike(v[n_delta:], transformed=False))
                    except (np.linalg.LinAlgError, ValueError):
                        return 1e10
                    return value if np.isfinite(value) else 1e10

                joint = minimize(objective, free0, method="BFGS", options={"gtol": 1e-6, "maxiter": 500})
                v = joint.x if joint.fun <= objective(free0) else free0
                z = v[:n_delta]
                model = build(z)
                result = model.fit(start_params=np.asarray(model.transform_params(v[n_delta:]), float), disp=False, method="bfgs")
            else:
                model = build(z)
                result = model.fit(disp=False, method="bfgs")
            deltas = self._split(z)
            theta = np.r_[np.concatenate(deltas) if n_delta else np.zeros(0), np.asarray(result.params, float)]

            def loglike(th: np.ndarray) -> float:
                d_vals, rest = th[:n_delta], th[n_delta:]
                ds, at = [], 0
                for t in self.inputs:
                    ds.append(d_vals[at: at + t.den])
                    at += t.den
                X = self._columns(raw, ds)[n_pre:]
                m = sarimax.SARIMAX(endog, exog=pd.DataFrame(X, index=endog.index, columns=names_x), **kw)
                return float(m.loglike(rest))

            try:
                H = hessian(loglike, theta)
                cov = np.linalg.inv(-H)
                if not np.all(np.isfinite(np.diag(cov))) or np.any(np.diag(cov) < 0):
                    raise np.linalg.LinAlgError
            except (np.linalg.LinAlgError, ValueError):
                cov = None
        converged = (getattr(result, "mle_retvals", None) or {}).get("converged")
        prov = provenance_for(self, data, [self.series] + [t.input for t in self.inputs if not t.is_intervention], y.index, y.to_frame(),
                              caught, {"type": "TransferFunction", "model": self.describe()}, None if converged is None else bool(converged),
                              span=span)
        return FittedTransferFunction(self, result, y, s, np.asarray(theta, float), cov, raw, n_pre, ext, provenance=prov)


@dataclass(frozen=True, eq=False)
class FittedTransferFunction(BackendResult):
    """An estimated transfer-function model: its parameters (the omegas, deltas, ARIMA terms and variance), the
    effect of each input, the counterfactual, and forecasts."""

    spec: TransferFunction
    result: Any = field(repr=False)
    data: pd.Series = field(repr=False)
    season: int = 0
    theta: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)  # deltas, then SARIMAX's parameters
    cov: np.ndarray | None = field(default=None, repr=False)
    raw: list[np.ndarray] = field(default_factory=list, repr=False)  # the inputs on ``periods``
    presample: int = 0
    periods: pd.PeriodIndex | None = field(default=None, repr=False)  # presample + sample
    provenance: Any = None

    needs_backend: ClassVar[bool] = True

    @property
    def backend_result(self) -> Any:
        return self.result

    @property
    def dependent(self) -> str:
        return self.spec.series

    def _n_delta(self) -> int:
        return sum(t.den for t in self.spec.inputs)

    def deltas(self) -> list[np.ndarray]:
        out, at = [], 0
        for t in self.spec.inputs:
            out.append(self.theta[at: at + t.den])
            at += t.den
        return out

    def omegas(self) -> list[np.ndarray]:
        p = dict(zip(self.result.param_names, np.asarray(self.result.params, float)))
        return [np.array([p[f"{t.input}: omega{i}"] for i in range(t.num + 1)]) for t in self.spec.inputs]

    @property
    def params(self) -> Any:
        from .arima import _param_label
        from .estimation.params import point

        names = []
        for t in self.spec.inputs:
            names += [f"{t.input}: delta{i}" for i in range(1, t.den + 1)]
        names += [_param_label(str(n)) for n in self.result.param_names]
        return point(names, self.theta, self.cov)

    @property
    def fitted(self) -> pd.Series:
        return pd.Series(np.asarray(self.result.fittedvalues, float), index=self.data.index, name=f"{self.dependent} fitted")

    @property
    def resid(self) -> pd.Series:
        return pd.Series(np.asarray(self.result.resid, float), index=self.data.index, name="residual")

    @property
    def stats(self) -> dict[str, float]:
        from .arima import _stats

        k = len(self.theta)
        sigma2 = float(np.asarray(self.result.params, float)[list(self.result.param_names).index("sigma2")])
        return {**_stats(self.result, k), "sigma2": sigma2}

    def gains(self) -> Table:
        """Each input's impact, decay, long-run gain omega(1) / delta(1) (the level a step of one settles at; for a
        pulse, its total effect over all periods), the half-life of a first-order decay, and the effect the input
        leaves for good (the gain for a step, none for a pulse or temporary)."""
        rows = []
        for t, om, de in zip(self.spec.inputs, self.omegas(), self.deltas()):
            denom = 1 - de.sum()
            gain = om.sum() / denom if denom else np.nan
            d1 = float(de[0]) if len(de) else 0.0
            half = float(np.log(0.5) / np.log(abs(d1))) if 0 < abs(d1) < 1 else (0.0 if d1 == 0 else np.inf)
            lasting = float(gain) if t.kind == "permanent" else (0.0 if t.kind == "temporary" else np.nan)
            rows.append([t.kind, float(om[0]), d1, float(gain), half, lasting])
        return Table(["kind", "impact (omega0)", "decay (delta1)", "long-run gain", "half-life", "lasting effect"], rows,
                     index=[t.input for t in self.spec.inputs], index_name="input", title="Transfer functions",
                     notes=("Long-run gain: omega(1) / delta(1), the level a step of one settles at, or a pulse's total effect over "
                            "all periods. Half-life: the periods for a first-order decay to halve. Permanent: a step or ramp "
                            "input; temporary: a pulse, temporary or seasonal pulse, whose effect dies away.",))

    def summary(self) -> Table:
        p = self.params
        se = p.se
        with np.errstate(divide="ignore", invalid="ignore"):
            z = p.values / se
        rows = [[float(v), float(e), float(t), float(2 * sps.norm.sf(abs(t)))] for v, e, t in zip(p.values, se, z)]
        s = self.stats
        notes = (f"Sample: {self.data.index[0]} to {self.data.index[-1]}, {len(self.data)} observations",
                 f"Log likelihood: {s['loglike']:.4f}", f"Akaike info criterion: {s['aic']:.4f}", f"Schwarz criterion: {s['bic']:.4f}",
                 "Exact maximum likelihood (Kalman filter); the decays by the profile likelihood, standard errors from the "
                 "numerical Hessian of the full likelihood.")
        from ._capture import with_status

        notes = with_status(notes, getattr(self, "provenance", None))  # did not converge; warnings
        return Table(["estimate", "std err", "z", "p-value"], rows, index=list(p.names), index_name="parameter",
                     title=f"{self.spec.describe()} for {self.dependent}", notes=notes)

    # -- effects --------------------------------------------------------------------------------------------------------

    def _effects_on(self, raw: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Each input's effect and permanent part on the periods of ``raw``."""
        effects, permanent = [], []
        for t, u, om, de in zip(self.spec.inputs, raw, self.omegas(), self.deltas()):
            f = _filter(u, de)
            e = np.zeros(len(u))
            for i, w in enumerate(om):
                k = t.delay + i
                e += w * (np.r_[np.zeros(k), f[: len(f) - k]] if k else f)
            effects.append(e)
            if t.kind == "permanent":
                denom = 1 - de.sum()
                gain = om.sum() / denom if denom else np.nan
                lagged = np.r_[np.zeros(t.delay), u[: len(u) - t.delay]] if t.delay else u
                permanent.append(gain * lagged)
            else:
                permanent.append(np.zeros(len(u)))
        return effects, permanent

    def _extended(self, horizon: int, data: Any = None) -> tuple[pd.PeriodIndex, list[np.ndarray]]:
        """Presample, sample and ``horizon`` forecast periods, with the inputs' values on them."""
        last = self.periods[-1]
        if horizon <= 0:
            return self.periods, self.raw
        future = pd.period_range(last + 1, last + horizon, freq=last.freq)
        more = self.spec._inputs(data, future) if any(not t.is_intervention for t in self.spec.inputs) else \
            [_values(_parse_intervention(t.input), future) for t in self.spec.inputs]
        return self.periods.append(future), [np.r_[a, b] for a, b in zip(self.raw, more)]

    @api()
    def effects(self, horizon: int = 8, data: Any = None) -> pd.DataFrame:
        """The effect path over the sample and ``horizon`` forecast periods: each input's effect, the total, its
        permanent part (the long-run gain times a step or ramp input), its temporary part (the rest, which dies away)
        and the cumulative effect. From the first period with an effect."""
        periods, raw = self._extended(int(horizon), data)
        effects, permanent = self._effects_on(raw)
        frame = pd.DataFrame({f"effect: {t.input}": e for t, e in zip(self.spec.inputs, effects)}, index=periods)
        total = np.sum(effects, axis=0)
        frame["effect"] = total
        frame["permanent"] = np.sum(permanent, axis=0)
        frame["temporary"] = total - frame["permanent"].to_numpy()
        start = max(self.presample, int(np.argmax(np.abs(total) > 0)) if np.any(total != 0) else self.presample)
        frame = frame.iloc[start:]
        frame["cumulative"] = frame["effect"].cumsum()
        frame.index.name = self.data.index.name or "time"
        return frame

    def counterfactual(self) -> pd.Series:
        """The series without the inputs' effects (its path had the interventions not happened)."""
        effects, _ = self._effects_on(self.raw)
        total = np.sum(effects, axis=0)[self.presample:]
        return pd.Series(self.data.to_numpy(float) - total, index=self.data.index, name=f"{self.dependent} without the interventions")

    def effects_table(self, horizon: int = 8) -> Table:
        frame = self.effects(horizon)
        frame.index = frame.index.astype(str)
        return Table.from_frame(frame, title="Effect path", notes=(f"After the sample ({self.data.index[-1]}): forecast periods, "
                                                                   "the inputs extended (dates are known in advance).",))

    @renamed_arguments(alpha=("coverage", complement))
    @api(version=2)
    @records_forecast
    def forecast(self, data: Any = None, span: tuple[Any, Any] | None = None, coverage: float = 0.95, horizon: int | None = None) -> Any:
        """Forecasts after the sample with standard errors and a (``coverage``) interval; the interventions' effects
        carry on as they unwind (``effect`` column), and ``counterfactual`` is the forecast without them."""
        alpha = complement(coverage)
        from .arima import _forecast_dataset, _forecast_periods, forecast_data

        forecast_data(data, "Transfer-function")
        last = self.data.index[-1]
        start, end = _forecast_periods(last, span, horizon, "transfer-function")
        steps = (end - last).n
        periods, raw = self._extended(steps, data)
        X = self.spec._columns(raw, self.deltas())[len(self.periods):]
        names = [f"{t.input}: omega{i}" for t in self.spec.inputs for i in range(t.num + 1)]
        prediction = self.result.get_prediction(start=len(self.data), end=len(self.data) + steps - 1, exog=pd.DataFrame(X, columns=names))
        out = _forecast_dataset(self, prediction.predicted_mean, prediction.se_mean, start, end, data, alpha, "Kalman filter variances")
        effects, _ = self._effects_on(raw)
        eff = pd.Series(np.sum(effects, axis=0)[len(self.periods):], index=periods[len(self.periods):])
        frame = out.frame.copy()
        frame["effect"] = eff.reindex(frame.index).to_numpy(float)
        frame["counterfactual"] = frame["forecast"] - frame["effect"]
        from .data import Dataset

        return Dataset.from_frame(frame, meta=out.meta)

    def plot(self, horizon: int = 8) -> Any:
        """The series, its counterfactual without the interventions and the forecast (top); the effect, its
        permanent and temporary parts (bottom), into the forecast periods."""
        from .figures import Figure, Line, Panel, Rule

        cf = self.counterfactual()
        top: list[Any] = [Line(self.data, self.dependent, color="#222222"), Line(cf, "counterfactual", style="--")]
        if horizon:
            fc = self.forecast(horizon=horizon).frame
            top += [Line(fc["forecast"], "forecast", style="-."), Line(fc["counterfactual"], "counterfactual forecast", style=":")]
        eff = self.effects(horizon)
        bottom = [Line(eff["effect"], "effect"), Line(eff["permanent"], "permanent", style="--"),
                  Line(eff["temporary"], "temporary", style=":"), Rule(0.0)]
        return Figure((Panel(tuple(top), title=f"{self.dependent}: actual and without the interventions"),
                       Panel(tuple(bottom), title="Effect of the interventions")))

    def __repr__(self) -> str:
        return f"<FittedTransferFunction {self.spec.describe()} for {self.dependent}, {len(self.data)} observations>"


renamed_call("pymetrix:fitted_transfer_function.forecast", 1, alpha=("coverage", complement))
