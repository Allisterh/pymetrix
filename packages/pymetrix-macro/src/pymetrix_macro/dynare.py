"""Reading Dynare model files (``.mod``): the model, its parameters, steady-state guesses and shocks.

    dyn = read_mod("nk.mod")             # or read_mod(text)
    dyn.model                            # a pymetrix Model (calibrated with the file's parameter values)
    sol = dyn.solve()                    # first-order rational-expectations solution (QZ, Blanchard-Kahn)
    sol.irf(20, shock_sd=dyn.shock_sd, shock_corr=dyn.shock_corr).plot()

What is read: ``var``, ``varexo`` and ``parameters`` (with ``$...$`` and ``(long_name=...)`` decorations
ignored), parameter assignments (numbers or expressions of earlier parameters), the ``model`` block
(timing ``x(+1)`` and ``x(-1)``, ``#`` model-local variables, ``[name=...]`` tags, equations without
``=`` meaning ``= 0``), ``initval`` and ``steady_state_model`` values (as starting values for the
steady state), and ``shocks``: ``stderr`` or variances (on a ``varobs`` variable, its measurement error, in
``measurement_sd``), and correlations, ``corr e1, e2 = 0.3;`` or as a
covariance ``var e1, e2 = 0.01;`` (divided by the two standard deviations), kept in ``shock_corr`` as
``{("e1", "e2"): 0.3}`` and used wherever the shocks' sizes are (see ``pymetrix.models.covariance``: the filter's
covariance, draws, moments; impulse responses and variance decompositions orthogonalised by Cholesky in the
order of ``varexo``, as ``stoch_simul``). ``corr y, c = 0.3;`` (or ``var y, c = cov;``) on two ``varobs`` variables is
the correlation of their measurement errors, as in Dynare: kept in ``measurement_corr`` and used in the filter's
measurement-error covariance (``MeasurementMap.error_corr``). Macro-processor directives (``@#define``, ``@#if``, ``@#for``,
``@#include``, ``@{...}``...) are carried out first, as Dynare's preprocessor does: see
``pymetrix.models.dynare_macros``; ``@#include`` needs the model read from its file. Commands such as ``steady``,
``check`` and ``stoch_simul`` are listed in ``commands`` but not run. Not read: stoch_simul's options
(``solve(order=2)`` gives the second order, ``solve(order=3)`` the third).

``predetermined_variables k;`` says ``k`` is written at the start of the period (a capital stock used this period):
as Dynare does, its timing is shifted back one period in every equation, ``k`` read as ``k(-1)`` and ``k(+1)`` as
``k``, so the model holds the end-of-period variable, decided this period, and its results (impulse responses,
simulations, the variable matched to ``varobs`` data) are those of the shifted variable, as Dynare's are. Steady-state
values (``initval``, ``steady_state_model``) are unchanged by the shift.

Deterministic shocks in the shocks block (``var e; periods 1:2 5; values 1 (rho/2);``; ranges, lists, parameters,
``(expressions)`` and vectors ``[...]`` as long as their range) are kept in ``shock_schedule`` as ``{"e": {1: 1.0, 2:
1.0, 5: 0.35}}``, periods numbered as Dynare's from 1. ``scenario(start)`` gives them as a ``Scenario`` setting each
shock's path, and ``perfect_foresight()`` runs Dynare's ``perfect_foresight_setup`` and ``perfect_foresight_solver``
on them. ``varexo_det`` variables are read as exogenous. What cannot be carried over (``mshocks``, ``endval``,
``learnt_in``, a clause that cannot be read) is listed in ``import_notes``, clause by clause, and shown with the
commands.

For estimation: ``estimated_params`` (all three forms: initial values and bounds, priors, or both;
``stderr`` for shock sizes, named ``sd_<shock>`` in pymetrix, and for a ``varobs`` variable's measurement error,
``sd_<variable>``; ``corr e1, e2`` for correlations of shocks, named ``corr_<e1>_<e2>`` with the two in ``varexo``
order, within (-1, 1), and of two ``varobs`` variables' measurement errors, ``corr_<y>_<c>`` in ``varobs`` order),
``varobs``, and the ``estimation(...)``
options (kept in ``options``; ``datafile``, ``first_obs``, ``nobs``, ``presample``, ``lik_init`` (1, 2 or 3), ``loglinear``
and ``logdata`` are used; ``prior_trunc`` bounds each estimated parameter by its prior's ``prior_trunc`` and
``1 - prior_trunc`` quantiles, as Dynare's estimation (without it, no such bounds: Dynare's default is 1e-10); ``dsge_var`` and ``dsge_varlag`` by ``dsge_var()``, a DSGE-VAR with its prior weight fixed or
estimated as ``dsge_prior_weight``).
Dynare's prior shapes map to pymetrix's: ``normal_pdf`` -> ``Normal``, ``beta_pdf`` -> ``Beta``, ``gamma_pdf``
-> ``Gamma``, ``inv_gamma_pdf``/``inv_gamma1_pdf`` -> ``InvGamma1``, ``inv_gamma2_pdf`` -> ``InvGamma2``,
``uniform_pdf`` -> ``Uniform`` (from its mean and standard deviation, or its bounds). The third and fourth prior
parameters give Dynare's generalised distributions, the mean and standard deviation those of the generalised one:
``beta_pdf`` on (low, high) -> ``GeneralisedBeta``; ``gamma_pdf``, ``inv_gamma1_pdf`` and ``inv_gamma2_pdf`` shifted to
start at the third -> ``ShiftedGamma``, ``ShiftedInvGamma1``, ``ShiftedInvGamma2`` (their fourth is ignored, as Dynare
does); a normal's are bounds. Dynare 6.0's shifted ``inv_gamma2_pdf`` takes its scale from the mean before the shift, so
its mean is the mean given plus the shift; pymetrix keeps the mean given, as the manual states.

    dyn = read_mod("fs2000.mod")
    fit = dyn.estimate()                 # posterior mode, on the file's datafile, priors and observables
    post = fit.mcmc(draws=20000)         # Metropolis-Hastings, as estimation(mh_replic=...)

With ``loglinear`` (in ``estimation`` or ``stoch_simul``), every endogenous variable is written ``exp(x)`` in
the equations, so the model is solved in logs as Dynare's log-linearisation is: steady-state values and
responses are logs. The data are logged too unless ``logdata`` is given. ``.m`` data files are read for simple
MATLAB: matrix and vector literals, column selection ``data(:,k)``, element-wise arithmetic and ``diff``,
``log``, ``exp``, ``sqrt``, ``cumsum``; undated, so periods are numbered from ``start=`` (default ``0001Q1``).

Dynare writes equations in any form; pymetrix's models solve each equation for one variable. Each
equation is paired with one endogenous variable that appears in it unlagged (a bipartite matching);
an equation whose left-hand side is not simply its variable is rewritten ``v = v + (lhs) - (rhs)``,
which has the same solution.
"""

from __future__ import annotations

import keyword
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Sequence
from typing import Any

from pymetrix.extension import api
from pymetrix.errors import SpecificationError
from .dynare_macros import expand_macros, has_macros, recorded_path
from pymetrix.extension import safe_eval
from pymetrix import ModelError

__all__ = ["DynareModel", "read_mod"]

_FUNCS = {"exp": math.exp, "log": math.log, "ln": math.log, "log10": math.log10, "sqrt": math.sqrt, "abs": abs, "max": max, "min": min,
          "inf": math.inf, "Inf": math.inf, "NaN": math.nan, "nan": math.nan, "pi": math.pi, "erf": math.erf,
          "normcdf": lambda x, mu=0.0, sigma=1.0: 0.5 * math.erfc(-(x - mu) / (sigma * math.sqrt(2.0))),
          "normpdf": lambda x, mu=0.0, sigma=1.0: math.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))}
_PRIORS = {"normal_pdf": "Normal", "beta_pdf": "Beta", "gamma_pdf": "Gamma", "inv_gamma_pdf": "InvGamma1",
           "inv_gamma1_pdf": "InvGamma1", "inv_gamma2_pdf": "InvGamma2", "uniform_pdf": "Uniform"}


def _shape(field: str) -> str | None:
    """The pymetrix prior for a Dynare prior-shape keyword (case does not matter, as in Dynare), or None."""
    return _PRIORS.get(field.strip().lower())


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return re.sub(r"(?m)^\s*%[^\n]*", "", text)


# a declaration's decoration in parentheses, (long_name='...') and similar: quoted text inside it may hold parentheses,
# as in long_name='Output gap (% of potential)'
DECORATION = r"\((?:[^()'\"]|'[^']*'|\"[^\"]*\")*\)"


def _names(declaration: str) -> list[str]:
    declaration = re.sub(r"\$[^$]*\$", " ", declaration)  # LaTeX names
    declaration = re.sub(DECORATION, " ", declaration)
    return [n for n in re.split(r"[\s,]+", declaration) if n]


def _decorations(declaration: str) -> dict[str, tuple[str, str]]:
    """``{name: (symbol, long_name)}`` for the names a declaration decorates: ``alpha $\\alpha$ (long_name='capital
    share')``. The symbol is turned from LaTeX into Unicode (``Param.symbol``)."""
    from pymetrix.extension import from_latex

    out = {}
    pattern = r"([A-Za-z_]\w*)\s*(\$[^$]*\$)?\s*(" + DECORATION + ")?"
    for m in re.finditer(pattern, re.sub(r"\s+", " ", declaration)):
        symbol = from_latex(m.group(2)) if m.group(2) else ""
        long_name = re.search(r"long_name\s*=\s*(['\"])(.*?)\1", m.group(3) or "")
        if symbol or long_name:
            out[m.group(1)] = (symbol, long_name.group(2) if long_name else "")
    return out


def _safe(name: str) -> str:
    return f"{name}_" if keyword.iskeyword(name) else name  # Dynare names such as del are Python keywords


def _evaluate(expr: str, values: dict[str, float], what: str) -> float:
    expr = re.sub(r"\b[A-Za-z_]\w*\b", lambda m: _safe(m.group(0)), expr.replace("^", "**"))
    try:
        return float(safe_eval(expr, {_safe(k): v for k, v in values.items()}, _FUNCS))  # checked: numbers, names, arithmetic
    except Exception as exc:
        raise ModelError(f"cannot evaluate {what} = {expr}: {exc}") from None


@dataclass(frozen=True, eq=False)
class DynareModel:
    """A model read from a Dynare file, as a pymetrix ``Model`` with its calibration, guesses and shocks."""

    endogenous: tuple[str, ...]
    exogenous: tuple[str, ...]
    params: dict[str, float]
    equations: tuple[str, ...]  # as pymetrix equation text
    initval: dict[str, float] = field(default_factory=dict)
    shock_sd: dict[str, float] = field(default_factory=dict)
    commands: tuple[str, ...] = ()
    source: str = ""
    model: Any = field(default=None, repr=False)
    priors: dict[str, Any] = field(default_factory=dict)  # from estimated_params; shock sizes as sd_<shock>
    estimated: tuple[str, ...] = ()  # the parameters and shock sizes in estimated_params, in order
    start: dict[str, float] = field(default_factory=dict)  # initial values given in estimated_params
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)  # bounds given in estimated_params
    varobs: tuple[str, ...] = ()
    options: dict[str, Any] = field(default_factory=dict)  # the estimation(...) options
    loglinear: bool = False  # the model is written in the logs of its variables
    labels: dict[str, str] = field(default_factory=dict)  # long_name descriptions of the variables and shocks
    measurement_sd: dict[str, float] = field(default_factory=dict)  # measurement errors: stderr of a varobs variable in shocks
    shock_corr: dict[tuple[str, str], float] = field(default_factory=dict)  # correlations of the shocks (corr in shocks)
    measurement_corr: dict[tuple[str, str], float] = field(default_factory=dict)  # correlations of measurement errors (varobs order)
    predetermined: tuple[str, ...] = ()  # predetermined_variables: written at the start of the period, shifted on import
    # deterministic shocks (periods ... values ... in the shocks block): {shock: {period: value}}, periods numbered as
    # Dynare's, from 1 (the first simulated period); see scenario() and perfect_foresight()
    shock_schedule: dict[str, dict[int, float]] = field(default_factory=dict)
    import_notes: tuple[str, ...] = ()  # what the import could not carry over, clause by clause (shown with the commands)

    def __setstate__(self, state: dict[str, Any]) -> None:  # pickled (in a project's cached results) before these were kept
        state = {"predetermined": (), "shock_schedule": {}, "import_notes": (), **state}
        for key, value in state.items():
            object.__setattr__(self, key, value)

    def __post_init__(self) -> None:
        if self.labels and self.model is not None and hasattr(self.model, "with_labels"):  # long_name, for the solutions' charts
            object.__setattr__(self, "model", self.model.with_labels(self.labels))

    @property
    def guess(self) -> dict[str, float]:
        """Steady-state starting values for the model's variables (logs, for a log-linear model)."""
        return {k: v for k, v in self.initval.items() if k in self.endogenous}

    def steady_state(self) -> Any:
        return self.model.steady_state(guess=self.guess or None)

    def linearize(self) -> Any:
        return self.model.linearize(shocks=list(self.exogenous), guess=self.guess or None)

    def data(self, path: str | Path | None = None, start: str = "0001Q1") -> Any:
        """The observed series (``varobs``) from the ``datafile`` of ``estimation(...)`` (or ``path``): the sample
        ``first_obs`` and ``nobs`` select, logged for a log-linear model unless ``logdata`` is given. A ``Dataset``
        with periods numbered from ``start``."""
        import numpy as np
        import pandas as pd

        from pymetrix.data import Dataset

        if path is None:
            name = self.options.get("datafile")
            if not name:
                raise ModelError("no datafile in estimation(...): give the data, or data(path)")
            base = Path(self.source).parent if self.source else Path(".")
            candidates = [base / f"{name}{ext}" for ext in ("", ".m", ".mat", ".csv")]
            path = next((c for c in candidates if c.is_file()), None)
            if path is None:
                raise ModelError(f"the datafile {name} was not found next to the model file ({base})")
        path = Path(path)
        if path.suffix == ".csv":
            values = {k: np.asarray(v, dtype=float) for k, v in pd.read_csv(path).items()}
        elif path.suffix == ".mat":
            values = read_mat_data(path)
        else:
            values = read_m_data(path)
        missing = [v for v in self.varobs if v not in values]
        if missing:
            raise ModelError(f"{path.name} has no series {missing}")
        if len({len(values[v]) for v in self.varobs}) != 1:
            raise ModelError(f"the observed series in {path.name} have different lengths")
        frame = pd.DataFrame({v: values[v] for v in self.varobs})
        first = int(self.options.get("first_obs", 1)) - 1
        nobs = int(self.options.get("nobs", len(frame) - first))
        frame = frame.iloc[first:first + nobs]
        if self.loglinear and "logdata" not in self.options:
            if (frame <= 0).any().any():
                raise ModelError("a log-linear model needs positive data (or the logdata option, for data in logs)")
            frame = np.log(frame)
        frame.index = pd.period_range(start, periods=len(frame), freq="Q", name="time")
        return Dataset.from_frame(frame)

    @api("pymetrix:dynare_model.estimate")
    def estimate(self, data: Any = None, estimate: Any = None, priors: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        """Estimate the model as the file's ``estimation`` would: the ``estimated_params`` (or ``estimate``) with
        their priors and bounds, fitted to ``varobs`` in ``data`` (default: the datafile). A ``FittedModel``: the
        posterior mode with priors (then ``.mcmc(...)``), maximum likelihood without."""
        from pymetrix import Model

        if not self.varobs:
            raise ModelError("no varobs in the file: name the observed variables")
        data = self.data() if data is None else data
        names = list(estimate) if estimate is not None else list(self.estimated)
        if not names:
            raise ModelError("no estimated_params in the file: name what to estimate with estimate=[...]")
        chosen = {n: p for n, p in {**self.priors, **dict(priors or {})}.items() if n in names}
        bounds = {**{n: b for n, b in self.bounds.items() if n in names}, **dict(kwargs.pop("bounds", None) or {})}
        model = self.model
        structural = {n: v for n, v in self.start.items() if n in model.parameters.names}
        if structural:
            model = Model(model.equations, params=model.parameters.with_values(structural), labels=model.labels)
        shock_corr = self._corr(self.start)
        start, presample = self._filter_options()
        kwargs.setdefault("start", start)
        kwargs.setdefault("presample", presample)
        kwargs.setdefault("shock_corr", shock_corr or None)
        return model.estimate(data, self._measurement(self.start), shocks=list(self.exogenous), shock_sd=self._shock_sd(self.start),
                              estimate=names, priors=chosen or None, bounds=bounds or None, guess=self.guess or None, **kwargs)

    @api("pymetrix:dynare_model.dsge_var")
    def dsge_var(self, data: Any = None, estimate: Any = None, priors: dict[str, Any] | None = None, lags: int | None = None,
                 lambda_: Any = None, **kwargs: Any) -> Any:
        """A DSGE-VAR as the file's ``estimation(dsge_var=..., dsge_varlag=...)`` asks (a ``FittedDSGEVAR``; see
        ``pymetrix.models.dsge_var``): ``dsge_var=<value>`` fixes lambda; ``dsge_var`` alone estimates it as the
        parameter ``dsge_prior_weight`` of ``estimated_params``, with its prior; ``dsge_varlag`` gives the lags (4 by
        default). ``lags`` and ``lambda_`` override them. The rest as ``estimate``; the filter options do not apply."""
        from .dsge_var import LAMBDA
        from pymetrix import Model

        if not self.varobs:
            raise ModelError("no varobs in the file: name the observed variables")
        data = self.data() if data is None else data
        weight = "dsge_prior_weight"
        names = list(estimate) if estimate is not None else list(self.estimated)
        option = self.options.get("dsge_var")
        if lambda_ is None:
            if weight in names:
                prior = {**self.priors, **dict(priors or {})}.get(weight)
                if prior is None:
                    raise ModelError(f"{weight} is estimated: give it a prior in estimated_params (or lambda_=)")
                lambda_ = prior
            elif option is None or option is True:
                raise ModelError("the file's estimation has no dsge_var=<value> (nor dsge_prior_weight in estimated_params): "
                                 "give lambda_=")
            else:
                lambda_ = float(option)
        names = [n for n in names if n != weight]
        if not names:
            raise ModelError("no estimated_params in the file besides the prior weight: name what to estimate with estimate=[...]")
        chosen = {n: p for n, p in {**self.priors, **dict(priors or {})}.items() if n in names}
        bounds = {**{n: b for n, b in self.bounds.items() if n in names}, **dict(kwargs.pop("bounds", None) or {})}
        model = self.model
        structural = {n: v for n, v in self.start.items() if n in model.parameters.names and n != weight}
        if structural:
            model = Model(model.equations, params=model.parameters.with_values(structural), labels=model.labels)
        kwargs.setdefault("shock_corr", self._corr(self.start) or None)
        lags = int(self.options.get("dsge_varlag", 4)) if lags is None else lags
        estimate_names = names + ([LAMBDA] if hasattr(lambda_, "logpdf") else [])
        return model.dsge_var(data, self._measurement(self.start), lags=lags, lambda_=lambda_, shocks=list(self.exogenous),
                              shock_sd=self._shock_sd(self.start), estimate=estimate_names, priors=chosen or None,
                              bounds=bounds or None, guess=self.guess or None, **kwargs)

    def _measurement(self, point: dict[str, float]) -> Any:
        """``varobs`` observed as they are, with the measurement errors of the ``shocks`` block, or ``point``'s
        ``sd_<variable>`` for those estimated."""
        from .measurement import MeasurementMap

        from pymetrix.extension import corr_pairs

        errors = {**self.measurement_sd, **{n[3:]: v for n, v in point.items() if n.startswith("sd_") and n[3:] in self.varobs}}
        pairs = corr_pairs(self.varobs)
        corr = {**getattr(self, "measurement_corr", {}), **{pairs[n]: float(v) for n, v in point.items() if n in pairs}}
        return MeasurementMap.direct(list(self.varobs), errors, corr)

    def _shock_sd(self, point: dict[str, float]) -> dict[str, float]:
        return {**self.shock_sd, **{n[3:]: v for n, v in point.items() if n.startswith("sd_") and n[3:] in self.exogenous}}

    def _corr(self, values: dict[str, float]) -> dict[tuple[str, str], float]:
        """The shocks' correlations: the shocks block's, then any ``corr_<a>_<b>`` in ``values``."""
        from pymetrix.extension import corr_pairs

        pairs = corr_pairs(self.exogenous)
        return {**getattr(self, "shock_corr", {}), **{pairs[n]: float(v) for n, v in values.items() if n in pairs}}

    def _filter_options(self) -> tuple[str, int]:
        """The Kalman filter's start and presample from the estimation options: Dynare's lik_init (1 stationary,
        2 scaled: variance 10 I, 3 diffuse) and presample."""
        if int(self.options.get("prefilter", 0)):
            raise ModelError("prefilter=1 (demeaned data) is not supported: give the data demeaned, or add constants to the model")
        start = "auto"
        if "lik_init" in self.options:
            starts = {1: "stationary", 2: "scaled", 3: "diffuse"}
            if int(self.options["lik_init"]) not in starts:
                raise ModelError(f"lik_init={self.options['lik_init']} is not supported (1, 2 or 3)")
            start = starts[int(self.options["lik_init"])]
        return start, int(self.options.get("presample", 0))

    def mode_file(self, path: str | Path | None = None) -> dict[str, float]:
        """The values in a Dynare mode file (``xparam1`` in a ``.mat`` file; default: the ``mode_file`` option, next to
        the model file), named as ``estimated``: shock sizes as ``sd_<shock>``, in the order of ``estimated_params``."""
        import numpy as np
        from scipy import io

        if path is None:
            name = self.options.get("mode_file")
            if not name:
                raise ModelError("no mode_file in estimation(...): give the path")
            base = Path(self.source).parent if self.source else Path(".")
            path = next((c for c in (base / f"{name}.mat", base / str(name)) if c.is_file()), None)
            if path is None:
                raise ModelError(f"the mode file {name} was not found next to the model file ({base})")
        x = np.ravel(io.loadmat(str(path))["xparam1"]).astype(float)
        if len(x) != len(self.estimated):
            raise ModelError(f"the mode file has {len(x)} values for {len(self.estimated)} estimated parameters")
        return dict(zip(self.estimated, map(float, x)))

    def log_posterior(self, values: dict[str, float] | None = None, data: Any = None) -> float:
        """The log posterior (log likelihood plus log priors) at these values of the estimated parameters (default:
        their initial values), as Dynare reports it with ``mode_compute=0``: e.g. ``log_posterior(mode_file())``.
        The filter's start and presample follow the estimation options; without priors, the log likelihood."""
        from pymetrix import Model

        if not self.varobs:
            raise ModelError("no varobs in the file: name the observed variables")
        point = {**self.start, **dict(values or {})}
        structural = {n: v for n, v in point.items() if n in self.model.parameters.names}
        model = Model(self.model.equations, params=self.model.parameters.with_values(structural), roles=self.model.roles,
                      labels=self.model.labels)
        solution = model.linearize(model.steady_state(guess=self.guess or None), shocks=list(self.exogenous)).solve()
        system = solution.system(self._measurement(point), shock_sd=self._shock_sd(point), shock_corr=self._corr(point) or None)
        start, presample = self._filter_options()
        loglike = system.loglike_observed(*system.observations(self.data() if data is None else data), start=start, presample=presample)
        return float(loglike + sum(prior.logpdf(point[n]) for n, prior in self.priors.items()))

    @api("pymetrix:dynare_model.solve")
    def solve(self, order: int = 1) -> Any:
        """The rational-expectations solution, with every ``varexo`` as a shock: first order, or second order
        with the file's shock sizes (as ``stoch_simul(order=2)``), or third order (as ``stoch_simul(order=3)``)."""
        if order == 2:
            from .perturbation import second_order

            return second_order(self.model, self.exogenous, self.shock_sd, steady=self.steady_state(), shock_corr=self.shock_corr or None)
        if order == 3:
            from .third_order import third_order

            return third_order(self.model, self.exogenous, self.shock_sd, steady=self.steady_state(), shock_corr=self.shock_corr or None)
        if order != 1:
            raise SpecificationError("order is 1, 2 or 3")
        return self.linearize().solve()

    def scenario(self, start: str = "0001Q1") -> Any:
        """The shocks block's deterministic shocks (``periods`` and ``values``, in ``shock_schedule``) as a ``Scenario``
        that sets each shock's path, Dynare's period 1 being ``start``: for ``Model.solve`` with
        ``solver=PerfectForesight()`` (as ``perfect_foresight_solver``) or ``FirstOrder()``. Periods the schedule does
        not give keep the data's values. ``perfect_foresight()`` solves it on the file's initial values."""
        import pandas as pd

        from pymetrix import Scenario

        first = pd.Period(start)
        paths = {shock: pd.Series({first + (t - 1): v for t, v in sorted(by_period.items())}, dtype=float)
                 for shock, by_period in self.shock_schedule.items()}
        return Scenario(set=paths, name="shocks block")

    def simulation_periods(self) -> int:
        """The periods of a deterministic simulation: ``perfect_foresight_setup(periods=...)`` (or ``simul``'s), else
        the last period of the shock schedule."""
        for command in self.commands:
            m = re.match(r"^(?:perfect_foresight_setup|simul)\s*\((.*)\)\s*$", command)
            if m and "periods" in _options(m.group(1)):
                return int(_options(m.group(1))["periods"])
        last = max((t for by_period in self.shock_schedule.values() for t in by_period), default=0)
        if not last:
            raise ModelError("no simulation periods: the file has no perfect_foresight_setup(periods=...) and no deterministic shocks")
        return last

    @api("pymetrix:dynare_model.perfect_foresight")
    def perfect_foresight(self, periods: int | None = None, start: str = "0001Q1") -> Any:
        """The deterministic simulation of the shocks block's schedule, as Dynare's ``perfect_foresight_setup`` and
        ``perfect_foresight_solver``: the nonlinear model solved by stacked-time Newton, every shock known from period 1,
        starting from and returning to the file's initial values (``initval``; the steady state if the file runs
        ``steady``; zero where none is given). ``periods`` defaults to ``simulation_periods()``; period 1 is ``start``.
        From period ``periods + 1`` on, the variables are at their terminal values (the initial ones), as in Dynare.
        Returns a ``Solution``."""
        import numpy as np
        import pandas as pd

        from pymetrix.data import Dataset
        from pymetrix import PerfectForesight

        n = int(periods) if periods is not None else self.simulation_periods()
        if n < 1:
            raise SpecificationError("periods: 1 or more")
        first = pd.Period(start)
        shifts = [int(x) for e in self.equations for x in re.findall(r"\[([+-]\d+)\]", e)]
        before, after = max([1, *(-x for x in shifts)]), max([1, *shifts])  # lags before the span, leads beyond: initial values
        index = pd.period_range(first - before, periods=before + n + after, freq=first.freq)
        values = dict(self.initval)
        if any(re.match(r"^steady\b", c) for c in self.commands):  # Dynare's steady after initval: start at the steady state
            exogenous = {x: v for x, v in self.initval.items() if x in self.exogenous}
            values.update(self.model.steady_state(exogenous=exogenous or None, guess=self.guess or None).values)
        frame = pd.DataFrame({v: np.full(len(index), float(values.get(v, 0.0))) for v in (*self.endogenous, *self.exogenous)},
                             index=index)
        frame.index.name = "time"
        return self.model.solve(Dataset.from_frame(frame), (first, first + (n - 1)), scenario=self.scenario(start),  # Periods: their text
                                # ("1Q1" for year 1) is not read back by older pandas
                                solver=PerfectForesight(terminal="data"))

    def __repr__(self) -> str:
        return (f"<DynareModel {self.source or 'from text'}: {len(self.endogenous)} variables, "
                f"{len(self.exogenous)} shocks, {len(self.params)} parameters>")


@api("pymetrix:read_mod")
def read_mod(source: str | Path) -> DynareModel:
    """Read a Dynare ``.mod`` file (a path, or the file's text)."""
    from pymetrix.estimation import Equation
    from pymetrix.metadata import Param
    from pymetrix import Model

    from pymetrix.extension import read_model_file

    # a path as recorded, read in the flavour of the system that wrote it (recorded_path), so that a project saved on
    # another system finds its copies of the file and of the files it includes; a Path object is this system's own
    path = ((recorded_path(source) if isinstance(source, str) else Path(source))
            if not isinstance(source, str) or ("\n" not in source and source.endswith(".mod")) else None)
    text = read_model_file(path) if path is not None else str(source)  # a project's copy, when one is being opened
    text = _strip_comments(text)
    if has_macros(text):  # Dynare's macro processor first: see pymetrix.models.dynare_macros
        text = _strip_comments(expand_macros(text, base=path.parent if path is not None else None)[0])
    endo: list[str] = []
    exo: list[str] = []
    param_names: list[str] = []
    params: dict[str, float] = {}
    initval: dict[str, float] = {}
    shock_sd: dict[str, float] = {}
    measurement_sd: dict[str, float] = {}
    pairs: list[tuple[str, str, str, float]] = []  # corr and covariances in the shocks block
    commands: list[str] = []
    raw_equations: list[str] = []
    estimated_lines: list[str] = []
    steady_lines: list[str] = []  # initval and steady_state_model: evaluated once every parameter has a value
    varobs: list[str] = []
    options: dict[str, Any] = {}
    decorated: dict[str, tuple[str, str]] = {}  # symbols and long names from the declarations
    predetermined: list[str] = []  # predetermined_variables: their timing is shifted (see _convert)
    schedule: dict[str, dict[int, float]] = {}  # deterministic shocks: periods and values in the shocks block
    notes: list[str] = []  # clauses read but not carried over, said at import
    statements = iter(_statements(text))
    for st in statements:
        head = st.split(None, 1)[0] if st.split() else ""
        rest = st[len(head):].strip()
        if head in ("var", "varexo", "varexo_det", "parameters"):
            decorated.update(_decorations(rest))
        if head == "var":
            endo += _names(rest)
        elif head in ("varexo", "varexo_det"):  # deterministic exogenous variables too: their paths come from the schedule
            exo += _names(rest)
        elif head == "predetermined_variables":
            predetermined += _names(rest)
        elif head == "parameters":
            param_names += _names(rest)
        elif re.match(r"^model\b", st):
            for inner in statements:
                if inner == "end":
                    break
                raw_equations.append(inner)
        elif head in ("initval", "steady_state_model", "endval"):
            for inner in statements:
                if inner == "end":
                    break
                if head != "endval" and inner.partition("=")[0].strip():
                    steady_lines.append(inner)
                elif head == "endval" and inner.strip():
                    notes.append(f"endval: '{inner}' not read (terminal values of a deterministic simulation); "
                                 "perfect_foresight() returns to the initial values")
        elif head == "estimated_params":
            for inner in statements:
                if inner == "end":
                    break
                if inner:
                    estimated_lines.append(inner)
        elif head == "varobs":
            varobs += _names(rest)
        elif re.match(r"^mshocks\s*(\(|$)", st):
            for inner in statements:
                if inner == "end":
                    break
                if inner:
                    notes.append(f"mshocks: '{inner}' not read (multiplicative deterministic shocks are not supported)")
        elif re.match(r"^shocks\s*(\(|$)", st):
            current = None
            block_options = _options(re.sub(r"^shocks\s*\(|\)\s*$", "", st)) if "(" in st else {}
            unsupported = [k for k in block_options if k != "overwrite"]
            if unsupported:
                notes.append(f"{st}: {', '.join(unsupported)} not read; its deterministic shocks are read as known "
                             "from period 1")
            clause: str | None = None  # the periods clause waiting for its values
            for inner in statements:
                if inner == "end":
                    break
                if re.match(r"^periods\b", inner):
                    if clause is not None and current:
                        notes.append(f"shocks: '{clause}' for {current} has no values clause, so it is not read")
                    clause = inner
                    if not current:
                        notes.append(f"shocks: '{inner}' names no shock (var ...;) before it, so it is not read")
                    continue
                if re.match(r"^values\b", inner):
                    if clause is None or not current:
                        notes.append(f"shocks: '{inner}'{f' for {current}' if current else ''} has no periods clause before it, "
                                     "so it is not read")
                    elif current in endo:
                        notes.append(f"shocks: '{clause}; {inner}' is on {current}, an endogenous variable: not read "
                                     "(deterministic shocks are on exogenous variables)")
                    else:
                        found = _shock_clause(clause, inner, params)
                        if isinstance(found, str):
                            notes.append(f"shocks: '{clause}; {inner}' for {current} not read: {found}")
                        else:
                            schedule.setdefault(current, {}).update(found)
                    clause = None
                    continue
                pair = re.match(r"^(corr|var)\s+(\w+)\s*,\s*(\w+)\s*=\s*(.+)$", inner)
                if pair:  # corr e1, e2 = correlation; var e1, e2 = covariance
                    kind, a, b = pair.group(1), pair.group(2), pair.group(3)
                    value = _evaluate(pair.group(4), params, f"{'correlation' if kind == 'corr' else 'covariance'} of {a} and {b}")
                    pairs.append((kind, a, b, value))
                    continue
                m = re.match(r"^var\s+(\w+)\s*(?:=\s*(.+))?$", inner)
                if m:
                    if clause is not None and current:
                        notes.append(f"shocks: '{clause}' for {current} has no values clause, so it is not read")
                    clause = None
                    current = m.group(1)
                    sizes = measurement_sd if current in endo else shock_sd  # an endogenous variable's: measurement error
                    if m.group(2):
                        sizes[current] = math.sqrt(_evaluate(m.group(2), params, f"variance of {current}"))
                elif inner.startswith("stderr") and current:
                    sizes[current] = _evaluate(inner[len("stderr"):], params, f"stderr of {current}")
            if clause is not None and current:
                notes.append(f"shocks: '{clause}' for {current} has no values clause, so it is not read")
        elif "=" in st and st.split("=")[0].strip() in param_names:
            name, _, expr = st.partition("=")
            params[name.strip()] = _evaluate(expr, params, name.strip())
        elif st and st != "end":
            commands.append(st)
            m = re.match(r"^estimation\s*\((.*)\)\s*$", st)
            if m:
                options = _options(m.group(1))
    for line in estimated_lines:  # as Dynare: a parameter without a calibrated value starts at its initial value
        fields = _split_top(line)
        name = fields[0].split()[0] if fields[0].split() else ""
        if name in param_names and name not in params and len(fields) > 1 and not _shape(fields[1]):
            params[name] = _evaluate(fields[1], params, name)
    missing = [p for p in param_names if p not in params]  # an error only if used (Dynare leaves them NaN)
    for line in steady_lines:
        name, _, expr = line.partition("=")
        initval[name.strip()] = _evaluate(expr, {**params, **initval}, name.strip())
    if not raw_equations:
        raise ModelError("no model block")
    loglinear = "loglinear" in options or any(re.match(r"^stoch_simul\s*\(.*\bloglinear\b", c) for c in commands)
    not_endogenous = [v for v in predetermined if v not in endo]
    if not_endogenous:
        raise ModelError(f"predetermined_variables {', '.join(not_endogenous)}: not declared with var. predetermined_variables "
                         "names endogenous variables written at the start of the period (x is x(-1), x(+1) is x)")
    unknown_shocks = sorted(set(schedule) - set(exo))
    for shock in unknown_shocks:
        notes.append(f"shocks: the deterministic shock {shock} is not declared with varexo or varexo_det, so it is not read")
        del schedule[shock]
    equations = _convert(raw_equations, endo, exo, param_names, predetermined)
    used = sorted({p for _, _, used_params in equations for p in used_params} & set(missing))
    if used:
        raise ModelError(f"no values for the parameters {used}")
    param_names = [p for p in param_names if p not in missing]
    if loglinear:  # every endogenous variable as exp(its log), as Dynare's log-linearisation
        equations = [(_logs(lhs, endo), _logs(rhs, endo), used) for lhs, rhs, used in equations]
        for name in [k for k in initval if k in endo]:
            if initval[name] <= 0:
                raise ModelError(f"loglinear: the steady-state value of {name} is {initval[name]:g}; logs need positive values")
            initval[name] = math.log(initval[name])
    if len(equations) != len(endo):
        raise ModelError(f"{len(equations)} equations for {len(endo)} variables")
    targets = _match(equations, endo)
    texts, eqs = [], []
    for (lhs, rhs, used_params), target in zip(equations, targets):
        natural = _single_current(lhs, endo + exo)
        body = (lhs, rhs) if natural == target else (target, f"{target} + ({lhs}) - ({rhs})")
        text_eq = f"{body[0]} {'~' if used_params else '='} {body[1]}"
        texts.append(text_eq)
        eqs.append(Equation(text_eq, params=used_params) if used_params else Equation(text_eq))
    unknown = [v for v in varobs if v not in endo]
    if unknown:
        raise ModelError(f"varobs names {unknown}, which are not variables of the model")
    shock_corr = _shock_corr([q for q in pairs if not {q[1], q[2]} <= set(endo)], exo, shock_sd)
    measurement_corr = _measurement_corr([q for q in pairs if {q[1], q[2]} <= set(endo)], varobs, measurement_sd)
    priors, estimated, start, bounds = _estimated_params(estimated_lines, param_names, exo, params, endo, varobs)
    if "prior_trunc" in options:  # given in estimation(...): the priors' tails cut off as bounds
        bounds = _truncated(priors, bounds, float(options["prior_trunc"]))
    used_params = {p for e in eqs for p in e.param_names}
    named = ([p for p in param_names if p in used_params] + [f"sd_{x}" for x in exo] + [f"sd_{v}" for v in varobs if v in endo]
             + [n for n in estimated if n.startswith("corr_")])
    specs = [Param(n, label=decorated.get(n, ("", ""))[1], symbol=decorated.get(n, ("", ""))[0] or None,
                   bounds=bounds.get(n, (-math.inf, math.inf)), start=start.get(n), prior=priors.get(n))
             for n in named if n in decorated or n in priors or n in bounds or n in start]
    model = Model(eqs, params={p: params[p] for p in param_names if p in used_params} or None, specs=specs)
    unobserved = sorted({*measurement_sd, *(n[3:] for n in estimated if n.startswith("sd_") and n[3:] in endo)} - set(varobs))
    if unobserved:
        raise ModelError(f"measurement errors (stderr) on {unobserved}, which are not in varobs")
    labels = {n: long_name for n, (_, long_name) in decorated.items() if long_name and (n in endo or n in exo)}
    return DynareModel(tuple(endo), tuple(exo), params, tuple(texts), initval, shock_sd, tuple(commands),
                       str(path) if path is not None else "", model, priors, tuple(estimated), start, bounds, tuple(varobs),
                       options, loglinear, labels, measurement_sd, shock_corr, measurement_corr, tuple(dict.fromkeys(predetermined)),
                       schedule, tuple(dict.fromkeys(notes)))


def _shock_clause(periods: str, values: str, params: dict[str, float]) -> dict[int, float] | str:
    """A deterministic shock's ``periods`` and ``values`` clauses as {period: value}, or why they cannot be read.
    Periods are numbers and ranges (``1 2 4:6``, commas allowed); values are numbers, parameters, ``(expressions)``
    or vectors ``[...]`` as long as their range: one value for each group of periods, or one for them all."""
    groups: list[tuple[int, int]] = []
    for token in re.split(r"[\s,]+", re.sub(r"\s*:\s*", ":", periods[len("periods"):].strip())):
        if not token:
            continue
        m = re.fullmatch(r"(\d+)(?::(\d+))?", token)
        if not m:
            return f"the period {token!r} is not a number or a range first:last"
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        if a < 1 or b < a:
            return f"the periods {token!r} are not a range of periods from 1 on"
        groups.append((a, b))
    if not groups:
        return "no periods"
    items, depth, current = [], 0, ""
    for ch in values[len("values"):].strip():
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if depth == 0 and (ch.isspace() or ch == ","):
            if current:
                items.append(current)
            current = ""
            continue
        current += ch
    if current:
        items.append(current)
    if not items:
        return "no values"
    parsed: list[float | list[float]] = []
    for item in items:
        try:
            if item.startswith("["):
                parsed.append([_evaluate(v, params, "a value") for v in re.split(r"[\s,;]+", item.strip("[]").strip()) if v])
            else:
                parsed.append(_evaluate(item, params, "a value"))
        except ModelError as exc:
            return str(exc)
    if len(parsed) == 1 and not isinstance(parsed[0], list):
        parsed = parsed * len(groups)
    if len(parsed) != len(groups):
        return f"{len(parsed)} values for {len(groups)} groups of periods"
    out: dict[int, float] = {}
    for (a, b), value in zip(groups, parsed):
        if isinstance(value, list):
            if len(value) != b - a + 1:
                return f"a vector of {len(value)} values for the {b - a + 1} periods {a}:{b}"
            out.update({t: v for t, v in zip(range(a, b + 1), value)})
        else:
            out.update({t: value for t in range(a, b + 1)})
    return out


def _split_top(text: str) -> list[str]:
    """Split at commas outside brackets."""
    out, depth, current = [], 0, ""
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(current.strip())
            current = ""
        else:
            current += ch
    out.append(current.strip())
    return out


def _options(text: str) -> dict[str, Any]:
    """``order=1, datafile=fs2000_data, loglinear`` -> {"order": 1, "datafile": "fs2000_data", "loglinear": True}."""
    out: dict[str, Any] = {}
    for item in _split_top(text):
        if not item:
            continue
        key, sep, value = item.partition("=")
        key, value = key.strip(), value.strip()
        if not sep:
            out[key] = True
            continue
        try:
            out[key] = int(value)
        except ValueError:
            try:
                out[key] = float(value)
            except ValueError:
                out[key] = value.strip("'\"")
    return out


def _logs(expr: str, endo: list[str]) -> str:
    """Each endogenous variable, with any lag or lead, as exp(...) of itself."""
    names = sorted(endo, key=len, reverse=True)
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, names)) + r")\b((?:\[[+-]\d+\])?)")
    return pattern.sub(lambda m: f"exp({m.group(1)}{m.group(2)})", expr)


def _estimated_params(lines: list[str], param_names: list[str], exo: list[str], values: dict[str, float],
                      endo: Sequence[str] = (), varobs: Sequence[str] = ()
                      ) -> tuple[dict[str, Any], list[str], dict[str, float], dict[str, tuple[float, float]]]:
    """Priors, names (shock sizes as sd_<shock>, measurement errors as sd_<variable>, correlations as corr_<a>_<b>),
    initial values and bounds from ``estimated_params`` lines."""
    from pymetrix.estimation import priors as P

    priors: dict[str, Any] = {}
    names: list[str] = []
    start: dict[str, float] = {}
    bounds: dict[str, tuple[float, float]] = {}

    def number(fields: list[str], i: int, what: str) -> float | None:
        return None if i >= len(fields) or fields[i].strip() == "" else _evaluate(fields[i], values, what)

    for line in lines:
        fields = _split_top(line)
        head = fields[0].split()
        if head[0] == "corr":  # corr e1, e2, ...: the correlation of two shocks, corr_<e1>_<e2> (in varexo order)
            if len(head) != 2 or len(fields) < 2 or len(fields[1].split()) != 1:
                raise ModelError(f"corr names two shocks (varexo) or two observed variables (varobs): {line!r}")
            a, b = head[1], fields[1].strip()
            # of two observed variables: the correlation of their measurement errors, corr_<a>_<b> in varobs order
            name = measurement_corr_name(a, b, varobs) if a in endo and b in endo else corr_name(a, b, exo)
            fields = [f"corr {a}", *fields[2:]]
            bounds.setdefault(name, (-1.0, 1.0))  # as Dynare: within (-1, 1) unless narrower bounds are given
        elif head[0] == "stderr":
            if len(head) != 2 or head[1] not in (*exo, *endo):  # an endogenous variable's: its measurement error
                raise ModelError(f"stderr must name a shock (varexo) or an observed variable (varobs): {line!r}")
            name = f"sd_{head[1]}"
        else:
            name = head[0]
            if name not in param_names:
                raise ModelError(f"estimated_params names {name}, which is not a parameter")
        rest = fields[1:]
        shape_at = next((i for i in (0, 3) if i < len(rest) and _shape(rest[i])), None)
        if shape_at is None and len(rest) > 3:  # prior fields, but no shape this reader knows: never drop a prior silently
            raise ModelError(f"estimated_params for {name}: {rest[3].strip()!r} is not a prior shape this reader knows "
                             f"({', '.join(sorted(_PRIORS))}, in any case)")
        if shape_at != 0:  # initial value and bounds (then perhaps a prior)
            init, low, high = number(rest, 0, name), number(rest, 1, name), number(rest, 2, name)
            if init is not None:
                start[name] = init
            if low is not None or high is not None:
                bounds[name] = (-math.inf if low is None else low, math.inf if high is None else high)
                if name.startswith("corr_"):
                    bounds[name] = (max(bounds[name][0], -1.0), min(bounds[name][1], 1.0))
        if shape_at is not None:
            shape = _shape(rest[shape_at])
            spec = rest[shape_at + 1:]
            mean, sd, p3, p4 = (number(spec, i, name) for i in range(4))
            if shape == "Uniform":
                if p3 is not None and p4 is not None:
                    prior = P.Uniform(p3, p4)
                elif mean is not None and sd is not None:
                    prior = P.Uniform(mean - math.sqrt(3) * sd, mean + math.sqrt(3) * sd)
                else:
                    raise ModelError(f"uniform prior for {name}: give its mean and standard deviation, or its bounds")
            else:
                if mean is None or sd is None:
                    raise ModelError(f"the prior for {name} needs a mean and a standard deviation")
                low, high = (None if v is None or math.isnan(v) else v for v in (p3, p4))
                prior = _generalised(shape, mean, sd, low, high, name)
                if shape == "Normal" and (low is not None or high is not None):  # a normal's are bounds (as Dynare's prior_bounds)
                    old = bounds.get(name, (-math.inf, math.inf))
                    bounds[name] = (max(old[0], -math.inf if low is None else low), min(old[1], math.inf if high is None else high))
            priors[name] = prior
        names.append(name)
    return priors, names, start, bounds


def _generalised(shape: str, mean: float, sd: float, low: float | None, high: float | None, name: str) -> Any:
    """A prior with Dynare's third and fourth prior parameters: a beta on (low, high) (default (0, 1)), a gamma or inverse
    gamma shifted to start at low (default 0; Dynare ignores their fourth), a normal as it is (its are bounds). The mean
    and standard deviation are of the generalised distribution, as in Dynare."""
    from pymetrix.errors import SpecificationError
    from pymetrix.estimation import priors as P

    try:
        if shape == "Beta" and (low not in (None, 0.0) or high not in (None, 1.0)):
            return P.GeneralisedBeta(mean, sd, 0.0 if low is None else low, 1.0 if high is None else high)
        shifted = {"Gamma": P.ShiftedGamma, "InvGamma1": P.ShiftedInvGamma1, "InvGamma2": P.ShiftedInvGamma2}
        if shape in shifted and low not in (None, 0.0):
            return shifted[shape](mean, sd, low)
        return getattr(P, shape)(mean, sd)
    except SpecificationError as exc:
        raise ModelError(f"the prior for {name}: {exc}") from None


def _truncated(priors: dict[str, Any], bounds: dict[str, tuple[float, float]], trunc: float) -> dict[str, tuple[float, float]]:
    """Dynare's ``prior_trunc``: each prior's parameter kept between its ``trunc`` and ``1 - trunc`` quantiles, within any
    bounds given (``prior_trunc=0``: the prior's support)."""
    from pymetrix.estimation import priors as _priors_module
    quantile = _priors_module.quantile

    if not 0 <= trunc < 0.5:
        raise ModelError(f"prior_trunc={trunc:g}: a probability from 0 up to 0.5")
    out = dict(bounds)
    for name, prior in priors.items():
        lo, hi = getattr(prior, "support", (-math.inf, math.inf)) if trunc == 0 else (quantile(prior, trunc), quantile(prior, 1 - trunc))
        old = out.get(name, (-math.inf, math.inf))
        out[name] = (max(old[0], lo), min(old[1], hi))
    return out


def corr_name(a: str, b: str, shocks: list[str] | tuple[str, ...]) -> str:
    """The name of the correlation of two shocks as an estimated parameter: ``corr_<first>_<second>``, the two in the
    order of ``shocks``. Refused for a shock that is not one, or a shock with itself."""
    unknown = [s for s in (a, b) if s not in shocks]
    if unknown:
        raise ModelError(f"corr names {', '.join(unknown)}, which {'is not a shock' if len(unknown) == 1 else 'are not shocks'} "
                         f"(varexo: {', '.join(shocks)})")
    if a == b:
        raise ModelError(f"corr {a}, {b}: a correlation is between two different shocks (stderr {a} for its size)")
    first, second = sorted((a, b), key=list(shocks).index)
    return f"corr_{first}_{second}"


def measurement_corr_name(a: str, b: str, varobs: Sequence[str]) -> str:
    """The name of the correlation of two observed variables' measurement errors as an estimated parameter:
    ``corr_<first>_<second>``, the two in the order of ``varobs``."""
    from pymetrix.extension import corr_pairs

    unobserved = [v for v in (a, b) if v not in varobs]
    if unobserved:
        raise ModelError(f"corr {a}, {b}: a correlation of measurement errors is between observed variables, and "
                         f"{', '.join(unobserved)} {'is' if len(unobserved) == 1 else 'are'} not in varobs")
    if a == b:
        raise ModelError(f"corr {a}, {b}: a correlation is between two different variables (stderr {a} for its size)")
    first, second = sorted((a, b), key=list(varobs).index)
    name = f"corr_{first}_{second}"
    if name not in corr_pairs(varobs):
        raise ModelError(f"corr {a}, {b}: the name {name} would name another pair of observed variables too (rename a variable)")
    return name


def _measurement_corr(pairs: list[tuple[str, str, str, float]], varobs: Sequence[str],
                      measurement_sd: dict[str, float]) -> dict[tuple[str, str], float]:
    """The correlations of measurement errors in the shocks block (``corr y, c = r`` or ``var y, c = cov`` on two
    observed variables, as Dynare), in varobs order. Each within (-1, 1)."""
    out: dict[tuple[str, str], float] = {}
    for kind, a, b, value in pairs:
        measurement_corr_name(a, b, varobs)  # refuses unobserved variables and a variable with itself
        first, second = sorted((a, b), key=list(varobs).index)
        if kind == "var":
            sizes = [measurement_sd.get(v) for v in (a, b)]
            if any(sd is None or sd <= 0 for sd in sizes):
                raise ModelError(f"var {a}, {b} = {value:g}: a covariance of measurement errors needs their variances "
                                 f"(stderr {a} and stderr {b}) in the shocks block")
            value = value / (sizes[0] * sizes[1])
        if not -1 < value < 1:
            raise ModelError(f"the correlation of the measurement errors of {a} and {b} is {value:g}, outside (-1, 1)")
        out[(first, second)] = float(value)
    return out


def _shock_corr(pairs: list[tuple[str, str, str, float]], exo: list[str], shock_sd: dict[str, float]) -> dict[tuple[str, str], float]:
    """The correlations of the shocks block: ``corr e1, e2 = r`` as given, ``var e1, e2 = c`` divided by the two
    standard deviations (as Dynare, wherever in the block they are given). Each within (-1, 1)."""
    out: dict[tuple[str, str], float] = {}
    for kind, a, b, value in pairs:
        corr_name(a, b, exo)  # refuses unknown shocks and a shock with itself
        first, second = sorted((a, b), key=exo.index)
        if kind == "var":
            sizes = [shock_sd.get(s) for s in (a, b)]
            if any(sd is None or sd <= 0 for sd in sizes):
                raise ModelError(f"var {a}, {b} = {value:g}: a covariance needs the variances of {a} and {b} in the shocks block")
            value = value / (sizes[0] * sizes[1])
        if not -1 < value < 1:
            raise ModelError(f"the correlation of {a} and {b} is {value:g}, outside (-1, 1)")
        out[(first, second)] = float(value)
    return out


def read_mat_data(path: str | Path) -> dict[str, Any]:
    """The numeric variables of a MATLAB ``.mat`` file (format 5 to 7.2, read by SciPy), vectors as 1-d arrays."""
    import numpy as np
    from scipy import io

    try:
        raw = io.loadmat(str(path))
    except NotImplementedError:
        raise ModelError(f"{Path(path).name} is a MATLAB 7.3 file (HDF5): save it with -v7 in MATLAB, or as CSV") from None
    out = {}
    for name, value in raw.items():
        if name.startswith("__") or not isinstance(value, np.ndarray) or value.dtype.kind not in "fiu":
            continue
        out[name] = value.ravel().astype(float) if 1 in value.shape or value.ndim == 1 else value.astype(float)
    return out


def read_m_data(path: str | Path) -> dict[str, Any]:
    """Variables of a simple MATLAB data file: matrix and vector literals, then assignments using column selection
    ``x(:,k)``, element-wise arithmetic, ``diff``, ``log``, ``exp``, ``sqrt`` and ``cumsum``. Vectors as 1-d arrays."""
    import numpy as np

    name_of_file = Path(path).name
    text = re.sub(r"%[^\n]*", "", Path(path).read_text(encoding="utf-8", errors="replace"))
    values: dict[str, Any] = {}
    funcs = {"diff": np.diff, "log": np.log, "exp": np.exp, "sqrt": np.sqrt, "cumsum": np.cumsum, "abs": np.abs}
    assign = re.compile(r"\s*([A-Za-z_]\w*)\s*=\s*")
    pos = 0
    while text[pos:].strip():
        m = assign.match(text, pos)
        if not m:
            snippet = text[pos:].strip().splitlines()[0][:40]
            raise ModelError(f"cannot read this MATLAB in {name_of_file}: {snippet!r} (only simple data files are read)")
        name, pos = m.group(1), m.end()
        if text[pos] == "[":
            end = text.index("]", pos)
            rows = [r for r in re.split(r"[;\n]", text[pos + 1:end]) if r.strip()]
            matrix = np.array([[float(v) for v in re.split(r"[\s,]+", r.strip())] for r in rows])
            values[name] = matrix.ravel() if 1 in matrix.shape else matrix
            if text[end + 1:end + 2] == "'":
                raise ModelError(f"cannot read this MATLAB in {name_of_file}: transposes ({name} = [...]')")
            pos = end + 1 + re.match(r"\s*;?", text[end + 1:]).end()
            continue
        stop = re.search(r"[;\n]", text[pos:])
        expr = text[pos:pos + stop.start()] if stop else text[pos:]
        pos += stop.end() if stop else len(text) - pos
        if "'" in expr:
            raise ModelError(f"cannot read this MATLAB in {name_of_file}: transposes in {expr.strip()!r}")
        py = re.sub(r"\b([A-Za-z_]\w*)\(\s*:\s*,\s*(\d+)\s*\)", lambda k: f"{k.group(1)}[:, {int(k.group(2)) - 1}]", expr)
        py = py.replace(".^", "**").replace("^", "**").replace("./", "/").replace(".*", "*")
        try:
            result = np.asarray(safe_eval(py, values, funcs, columns=True), dtype=float)  # checked: arithmetic on the file's arrays
        except Exception as exc:
            raise ModelError(f"cannot read this MATLAB in {name_of_file}: {expr.strip()!r} ({exc})") from None
        values[name] = result.ravel() if result.ndim == 2 and 1 in result.shape else result
    return values


def _statements(text: str) -> list[str]:
    return [" ".join(s.split()) for s in text.split(";")]


def _convert(raw: list[str], endo: list[str], exo: list[str], param_names: list[str],
             predetermined: Sequence[str] = ()) -> list[tuple[str, str, list[str]]]:
    """Dynare equations to pymetrix syntax: timing, model-local variables, tags; as (lhs, rhs, parameters used).

    A predetermined variable (``predetermined_variables``) is written at the start of the period: as Dynare does, its
    timing is shifted back one period in every equation (and model-local variable), ``k`` becoming ``k(-1)`` and
    ``k(+1)`` becoming ``k``, so the model holds the end-of-period variable, as Dynare's results do."""
    variables = sorted(endo + exo, key=len, reverse=True)
    timing = re.compile(r"\b(" + "|".join(map(re.escape, variables)) + r")\(\s*([+-]?\d+)\s*\)") if variables else None
    shift = (re.compile(r"(?<![\w.])(" + "|".join(map(re.escape, sorted(set(predetermined), key=len, reverse=True)))
                        + r")\b(?:\s*\(\s*([+-]?\d+)\s*\))?") if predetermined else None)
    local: dict[str, str] = {}
    out = []
    for eq in raw:
        eq = re.sub(r"^\[[^\]]*\]\s*", "", eq.strip())  # [name='...'] tags
        if not eq:
            continue
        if shift is not None:
            eq = _shifted(eq, shift)
        if timing is not None:
            eq = timing.sub(lambda m: f"{m.group(1)}[{int(m.group(2)):+d}]" if int(m.group(2)) else m.group(1), eq)
        for name, expr in local.items():
            eq = re.sub(rf"\b{re.escape(name)}\b", f"({expr})", eq)
        if eq.startswith("#"):
            name, _, expr = eq[1:].partition("=")
            local[name.strip()] = expr.strip()
            continue
        lhs, sep, rhs = eq.partition("=")
        if not sep:
            lhs, rhs = eq, "0"
        used = [p for p in param_names if re.search(rf"\b{re.escape(p)}\b", eq)]
        out.append((lhs.strip(), rhs.strip(), used))
    return out


def _shifted(eq: str, shift: re.Pattern[str]) -> str:
    """An equation with its predetermined variables' timing shifted back one period (``k`` -> ``k(-1)``, ``k(+1)`` ->
    ``k(0)``); inside ``STEADY_STATE(...)``, where timing has no meaning, they are left as they are."""
    parts = re.split(r"(STEADY_STATE\s*\([^()]*\))", eq)
    return "".join(part if part.startswith("STEADY_STATE") else
                   shift.sub(lambda m: f"{m.group(1)}({int(m.group(2) or 0) - 1})", part) for part in parts)


def _current(expr: str, names: list[str]) -> set[str]:
    """Names appearing without a lag or lead."""
    return {n for n in names if re.search(rf"\b{re.escape(n)}\b(?!\s*\[)", expr)}


def _single_current(lhs: str, names: list[str]) -> str | None:
    found = _current(lhs, names)
    return next(iter(found)) if len(found) == 1 else None


def _match(equations: list[tuple[str, str, list[str]]], endo: list[str]) -> list[str]:
    """Pair each equation with an endogenous variable that appears in it unlagged, preferring its left-hand side."""
    naturals = [_single_current(lhs, endo) for lhs, _, _ in equations]
    taken = {v for v in naturals if v}
    candidates = []
    for (lhs, rhs, _), natural in zip(equations, naturals):
        # its own left-hand side first; then variables no other equation has on its left
        others = sorted(_current(lhs + " " + rhs, endo) - {natural}, key=lambda v: (v in taken, v))
        candidates.append(([natural] if natural else []) + others)
    owner: dict[str, int] = {}

    def assign(i: int, seen: set[str]) -> bool:
        for v in candidates[i]:
            if v in seen:
                continue
            seen.add(v)
            if v not in owner or assign(owner[v], seen):
                owner[v] = i
                return True
        return False

    for i in range(len(equations)):
        if not assign(i, set()):
            raise ModelError(f"equation {i + 1} ({equations[i][0]} = {equations[i][1]}) has no endogenous variable left to solve for")
    by_equation = {i: v for v, i in owner.items()}
    return [by_equation[i] for i in range(len(equations))]
