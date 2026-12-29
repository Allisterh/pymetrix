"""FittedEquation: the immutable record of one estimation (or calibration)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from pymetrix._lazy import stats as sps

from .._lineage import records_forecast
from .._api import api, complement, renamed_arguments, renamed_call
from ..errors import SpecificationError
from ..expr import Coef, Expr, diff, evaluate
from ..metadata import Provenance
from ..output import Table
from ..results import BackendResult
from .params import Params
from .weak_iv import MONTIEL_OLEA_PFLUEGER, STAIGER_STOCK  # the cut-offs, importable from here as before
from .weak_iv import stock_yogo_notes as _stock_yogo_notes
from .weak_iv import threshold as _weak_threshold

if TYPE_CHECKING:
    from ..data import Dataset
    from ..stats import TestResult
    from .equation import Equation


class _Extra(dict):
    """``extra``: a missing key raises ``NotFoundError``. The library's result object was kept here before 0.1.0a9
    (``extra["arch"]``, ``extra["linearmodels"]``); a result saved then has it moved to ``backend_result`` as it
    loads, and those keys are no longer read (use ``backend_result``)."""

    _LEGACY = ("arch", "linearmodels")

    def __init__(self, values: Mapping[str, Any], owner: Any) -> None:
        super().__init__(values)
        self._owner = owner

    def __missing__(self, key: str) -> Any:
        from ..errors import NotFoundError

        raise NotFoundError(key)

    def __reduce__(self) -> Any:
        return (dict, (dict(self),))  # saved as a plain dict: the owner restores the wrapper


@dataclass(frozen=True, eq=False)
class FittedEquation(BackendResult):
    equation: Equation
    params: Params
    method: Any
    resid: pd.Series | None = None
    fitted: pd.Series | None = None
    stats: Mapping[str, float] = field(default_factory=dict)
    provenance: Provenance | None = None
    design: pd.DataFrame | None = field(default=None, repr=False)  # regressors, or NLS Jacobian
    weights: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict, repr=False)  # method-specific results
    backend_result: Any = field(default=None, repr=False, compare=False)  # the library's own result object (arch, linearmodels), if any

    def __post_init__(self) -> None:
        extra = dict(self.extra or {})
        legacy = [k for k in _Extra._LEGACY if k in extra]  # a wrapper written before backend_result: move the object
        if legacy and self.backend_result is None:
            object.__setattr__(self, "backend_result", extra[legacy[0]])
        for k in legacy:
            extra.pop(k)
        object.__setattr__(self, "extra", _Extra(extra, self))
        self._interval_df()

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        object.__setattr__(self, "extra", _Extra(dict(self.extra or {}), self))
        self._interval_df()

    def _interval_df(self) -> None:
        """``params.interval`` with t critical values on the residual degrees of freedom, as the summary's p-values."""
        from .params import PointEstimate

        df = (self.stats or {}).get("df_resid")
        if isinstance(self.params, PointEstimate) and df:
            self.params.with_df(df)

    @property
    def name(self) -> str:
        return self.equation.label

    @property
    def dependent(self) -> str | None:
        return self.equation.dependent


    def residual_expression(self) -> Expr:
        return self.equation.residual_expression(self.params.as_dict())

    def plot(self) -> Any:
        """Actual, fitted and residuals (time series), or actual against fitted (cross-sections)."""
        from ..figures import fit_figure

        return fit_figure(self)

    def qq_plot(self) -> Any:
        """The residuals against the normal distribution (a Q-Q plot): they lie along the dashed line if normal."""
        from ..errors import SpecificationError
        from ..figures import QQ, Figure, Panel

        if self.resid is None:
            raise SpecificationError("this fit has no residuals")
        return Figure((Panel((QQ(self.resid, "residuals"),), title="Residuals against the normal distribution", legend=False),),
                      width=5.0, height=4.0)

    def algebraic(self, style: Literal["unicode", "latex"] = "unicode", estimates: bool = False, digits: int = 4) -> str:
        """The equation in algebraic notation; ``estimates=True`` puts the estimated values in place of the
        coefficients (``cₜ = 9.632 + 0.6425 yₜ + 0.1456 cₜ₋₁``)."""
        from ..notation import algebraic

        values = dict(zip(self.params.names, map(float, self.params.values))) if estimates else None
        return algebraic(self.equation, style, values=values, digits=digits)

    def summary(self) -> Table:
        p = self.params
        se = p.se
        t = p.values / se
        df = self.stats.get("df_resid")
        pvals = 2 * (sps.t.sf(np.abs(t), df) if df else sps.norm.sf(np.abs(t)))
        rows = [[v, s, tv, pv] for v, s, tv, pv in zip(p.values, se, t, pvals)]
        method = type(self.method).__name__
        family = type(self.equation.family).__name__
        notes = [f"Method: {method}" + ("" if family == "Gaussian" else f" ({family})")
                 + _covariance_note(self.method, self.stats.get("nobs"), self.stats.get("hac_lags"),
                                    ((getattr(self.provenance, "resolved", None) or {}).get("clusters")))
                 + _murphy_topel_note(self)]
        from .._capture import status_notes

        caution, warned = status_notes(self.provenance)  # did not converge (first, as the window says it); warnings
        caution = [*caution, *weak_instrument_cautions(self)]  # weak instruments, by the first stage's F
        notes = [*caution, *notes, *warned]
        if self.provenance is not None:
            sample = f"{self.provenance.sample[0]} to {self.provenance.sample[1]}, " if self.provenance.sample else ""
            notes.append(f"Sample: {sample}{self.provenance.nobs} observations ({self.provenance.dropped} dropped)")
        weighting = weight_notes(self)
        notes += weighting[:1]  # "Weights: w (relative inverse variance)"; a caution on sampling weights goes with the statistics
        if "instruments" in self.extra:
            notes.append("Instruments: " + ", ".join(self.extra["instruments"].columns))
        elif "instrument_names" in self.extra:
            notes.append("Excluded instruments: " + ", ".join(self.extra["instrument_names"]))
        notes += weak_instrument_lines(self.extra)  # first-stage, effective, Cragg-Donald and Kleibergen-Paap F's; Stock-Yogo
        if caution and any(c.startswith(WEAK_INSTRUMENTS) for c in caution):
            notes += weak_iv_robust_lines(self)  # weak instruments: the Anderson-Rubin and conditional LR sets
        notes += list(self.extra.get("notes", []))  # method-specific results, e.g. GMM specification tests
        backend = (self.provenance.method.get("backend") if self.provenance else None)
        if backend:
            notes[len(caution)] += f" [{backend}]"  # the method note
        shown = ("r2", "r2_within", "r2_between", "r2_overall", "r2_adj", "pseudo_r2", "se_regression", "kappa", "theta_mean",
                 "hansen_j", "hansen_j_pvalue", "loglike", "ll_null", "lr", "aic", "bic", "hq", "durbin_watson")
        from .ml import NOT_WITH_SAMPLING_WEIGHTS

        invalid = NOT_WITH_SAMPLING_WEIGHTS if len(weighting) > 1 else ()  # NaN with sampling weights: said in the caution
        eq = self.equation
        uncentred = eq.form == "linear" and not eq.intercept and not eq.fixed_effects  # 1 - SSR/Σy², as Stata labels it
        labels = {**STAT_LABELS, "r2": "R-squared (uncentred)"} if uncentred else STAT_LABELS
        notes += [f"{labels.get(k, k)}: {self.stats[k]:.4f}" for k in shown if k in self.stats
                  and not (k in invalid and self.stats[k] != self.stats[k])]
        notes += weighting[1:]
        stat = "t" if df else "z"
        from ..notation import get_notation, labelled

        if get_notation() == "algebraic" and not self.equation.fixed_effects and not self.equation.categoricals:
            return Table(["coef", "std err", stat, f"p>|{stat}|"], rows, index=labelled(p.names, self.equation),
                         title=self.equation.algebraic(), notes=notes)
        return Table(["coef", "std err", stat, f"p>|{stat}|"], rows, index=list(p.names), title=self.equation.text, notes=notes)

    def weak_iv_robust(self, alpha: float = 0.05, value: float = 0.0) -> Any:
        """Inference on the endogenous regressor's coefficient that stays valid however weak the instruments
        (``estimation.weak_iv_robust``), for a linear IV, LIML, IV-GMM or GMM fit with one endogenous regressor: the
        Anderson-Rubin confidence set at level 1 - ``alpha`` with the fit's own covariance (classic, robust, HAC or
        clustered), found exactly rather than over a grid, Moreira's conditional likelihood ratio (CLR) set when the
        covariance is classic (CLR here assumes homoskedastic errors), and both tests that the coefficient is
        ``value``. Each set may be an interval, two rays, the whole line or (Anderson-Rubin, over-identified) empty.
        With one instrument and ``alpha`` 0.05 it adds the tF interval (``tf_interval``). The summary shows them when
        the instruments are weak."""
        from .weak_iv_robust import inference

        stats = self._weak_iv_statistics("weak-instrument-robust sets are")
        if not 0 < alpha < 1:
            raise SpecificationError(f"alpha is a significance level between 0 and 1, not {alpha}")
        return inference(stats, alpha, value)

    def tf_interval(self, alpha: float = 0.05, value: float = 0.0) -> Any:
        """The tF procedure of Lee, McCrary, Moreira and Porter (2022) for a linear IV, LIML, IV-GMM or GMM fit with one
        endogenous regressor and one excluded instrument (``estimation.weak_iv_robust.tf_interval``): the 2SLS
        estimate, its standard error with the fit's own covariance (classic, robust, HAC or clustered), the first-stage
        F with that same covariance, the adjustment factor c(F) / 1.96 and the 95% interval estimate +- c(F) se, the
        whole line when F <= 3.84; the factor is 1 from F = 104.67 on. ``value`` is tested (rejected when |t| > c(F)).
        At the 5% level only (``alpha`` 0.05), that of the paper's table; refused with several instruments or
        endogenous regressors, where the Anderson-Rubin set (``weak_iv_robust``) is the answer."""
        from .weak_iv_robust import tf_interval

        return tf_interval(self._weak_iv_statistics("the tF procedure is"), alpha, value)

    def _weak_iv_statistics(self, what: str) -> Mapping[str, Any]:
        """The statistics the weak-instrument-robust inference needs (``weak_iv_robust.statistics``), or why there are
        none: several endogenous regressors, or a fit that does not keep them."""
        stats = self.extra.get("weak_iv_robust", None)
        if not stats:
            endog = self.extra.get("endog", None) or list(dict(self.extra.get("first_stage_F", None) or {}))
            if len(endog) > 1:
                raise SpecificationError(f"{what} for one endogenous regressor; this fit has "
                                         f"{len(endog)} ({', '.join(map(str, endog))})")
            raise SpecificationError(f"{what} for a linear IV, LIML, IV-GMM or GMM fit with one endogenous regressor "
                                     "(a fit saved before pymetrix 0.1.0a28 has to be estimated again)")
        return stats

    def _result_cautions(self) -> tuple[str, ...]:
        """What this fit says about itself beyond its optimiser's status (``metadata.result_cautions``): weak
        instruments (``weak_instrument_cautions``)."""
        return weak_instrument_cautions(self)

    def __repr__(self) -> str:
        return f"<FittedEquation {self.equation.text!r}, {type(self.method).__name__}, {len(self.params)} parameters>"

    def to_frame(self, view: str = "Coefficients") -> pd.DataFrame:
        """One of the result's views as a DataFrame: ``Coefficients`` (the default), ``Statistics``, ``Summary``,
        ``Covariance``... (the tabs of its window; case does not matter)."""
        from ..views import _views_to_frame

        return _views_to_frame(self, view)

    @classmethod
    def from_statsmodels(cls, res: Any, data: Any = None, command: str | None = None) -> FittedEquation:
        """A ``FittedEquation`` from a statsmodels regression result (see ``pymetrix.interop.from_statsmodels``)."""
        from ..interop import from_statsmodels

        return from_statsmodels(res, data, command)

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()

    def __str__(self) -> str:
        return str(self.summary())

    def _rhs(self) -> Expr:
        """The right-hand side with its coefficients as parameters: without C() dummies and fe() effects (``_effects``)."""
        eq = self.equation
        return eq.rhs if eq.form == "explicit" else eq.linear_rhs()

    def _effects(self, data: Dataset, rows: np.ndarray, unseen: str = "nan") -> tuple[dict[str, pd.Series], pd.Series | None]:
        """The C() dummies by coefficient name, over ``data``'s rows, and the sum of the fe() effects (None without
        fe()), from the levels the fit stored. A C() level the fit did not see, in ``rows``, is an error; an fe()
        level it did not see gives a missing value (``unseen="nan"``) or an error (``unseen="raise"``)."""
        from .forecast_paths import effects

        return effects(self, data, rows, unseen)

    def _point(self, data: Dataset, values: Mapping[str, float], rows: np.ndarray, unseen: str = "nan") -> pd.Series:
        """The right-hand side over ``data``'s rows: the coefficients' part, the C() dummies' and the fe() effects'."""
        out = self._over(data, evaluate(self._rhs(), data.lagged, values))
        dummies, fixed = self._effects(data, rows, unseen)
        for name, column in dummies.items():
            out = out + values[name] * column
        return out if fixed is None else out + fixed

    def _over(self, data: Dataset, value: Any) -> pd.Series:
        return value if isinstance(value, pd.Series) else pd.Series(value, index=data.frame.index, dtype=float)

    def breaks(self, max_breaks: int = 5, trim: float = 0.15) -> Any:
        """Bai-Perron multiple structural breaks at unknown dates, the number chosen by BIC (``stats.breaks``)."""
        from ..stats.breaks import bai_perron

        return bai_perron(self, max_breaks=max_breaks, trim=trim)

    def marginal_effects(self, at: Literal["average", "mean"] | Mapping[str, Any] = "average", alpha: float = 0.05,
                         data: Dataset | None = None, dydx: Sequence[str] | None = None, change: Mapping[str, Any] | None = None,
                         atmeans: bool = False, contrast: bool = False, terms: bool = False) -> Table:
        """Marginal effects of a linear equation, logit, probit, Poisson or limited dependent variable model
        (``estimation.margins``): averaged over the sample, at the means, or at chosen values (``at={"age": [30, 40]}``);
        discrete changes (``change={"income": (10, 20)}``); with respect to the variables the terms are built from."""
        from .margins import marginal_effects

        return marginal_effects(self, at=at, alpha=alpha, data=data, dydx=dydx, change=change, atmeans=atmeans, contrast=contrast, terms=terms)

    def predictive_margins(self, at: Literal["average", "mean"] | Mapping[str, Any] = "average", alpha: float = 0.05,
                           data: Dataset | None = None, atmeans: bool = False, contrast: bool = False) -> Table:
        """Predictive margins (``estimation.margins``): the predicted E[y] or probability at each profile of ``at``."""
        from .margins import predictive_margins

        return predictive_margins(self, at=at, alpha=alpha, data=data, atmeans=atmeans, contrast=contrast)

    def predict(
        self,
        data: Dataset,
        span: tuple[Any, Any] | None = None,
        dynamic: bool = False,
        kind: Literal["response", "index"] = "response",
        unseen: Literal["nan", "raise"] = "nan",
    ) -> pd.Series:
        """Static: fitted values of the left-hand side (for Logit/Probit/Poisson, the
        probability or mean unless ``kind="index"``). Dynamic: simulate the target variable.
        With ARMA errors or GARCH variance: the forecast mean of the left-hand side.

        ``C()`` and ``fe()`` terms use the levels the fit saw: a ``C()`` level it did not see is an error, and a
        fixed effect's level it did not see gives a missing prediction (``unseen="nan"``) or an error
        (``unseen="raise"``)."""
        if self.equation.has_error_model:
            if span is None:
                raise SpecificationError("give the span to predict over")
            return self.forecast(data, span, dynamic=dynamic)["forecast"].rename("predicted")
        if "limited" in self.extra:  # counts, ordered, multinomial, Tobit: their own response (probabilities for choices)
            from .limited import predict

            if dynamic:
                raise SpecificationError(f"{type(self.equation.family).__name__} equations predict statically")
            return predict(self, data, span, kind)
        if dynamic:
            from ..models import Model

            if self.equation.fixed_effects or self.equation.categoricals:  # not in models: the path computed here
                from .forecast_paths import linear_path

                return linear_path(self, data, span, unseen)[0].rename("predicted")
            target = self.equation.require_dependent()
            solution = Model([self]).solve(data, span=span)
            return solution[target][solution.sample_mask(span)]
        out = self._point(data, self.params.as_dict(), data.sample_mask(span), unseen)
        if kind == "response":
            out = pd.Series(self.equation.family.mean(out.to_numpy()), index=out.index)
        return out[data.sample_mask(span)].rename("predicted")

    @renamed_arguments(alpha=("coverage", complement))
    @api(version=2)
    @records_forecast
    def forecast(
        self,
        data: Dataset,
        span: tuple[Any, Any],
        dynamic: bool = False,
        coverage: float = 0.95,
        uncertainty: Literal["auto", "analytic", "simulation"] = "auto",
        draws: int | None = None,
        seed: int | None = 0,
        errors: Literal["normal", "bootstrap"] = "normal",
        coefficients: bool = True,
        unseen: Literal["nan", "raise"] = "nan",
    ) -> Dataset:
        """Forecasts of the left-hand side with standard errors and a (``coverage``) interval.

        Static forecasts use actual lagged values; their standard errors include residual and parameter uncertainty
        (``coefficients=False``: residual only). Dynamic forecasts use their own earlier forecasts of the target
        variable. Their standard errors are analytic where the equation is linear in the target's lags (``y ~ y[-1] +
        y[-2] + x``, a single time series): the shocks through the moving-average weights of the lag polynomial, and
        the coefficients' uncertainty by the delta method along the forecast path (``coefficients=False``: the
        shocks only, as statsmodels' ``AutoReg`` and ``ARIMA`` give). Otherwise (a transformed left-hand side such
        as ``dlog(c)``, a nonlinear function of a lag, explicit form) they come from a stochastic simulation of the
        equation as a one-equation model (``Model.solve(draws=...)``): ``draws`` paths (1,000 unless given), errors
        drawn ``"normal"`` or ``"bootstrap"`` (the residuals resampled: ``pymetrix.bootstrap``'s residual kind, for the
        shocks only), and with ``coefficients`` the coefficients drawn from their normal approximation once a path (not
        re-estimated: ``bootstrap(...)`` bootstraps the coefficients; a fit without their covariance, such as ``Ridge``,
        ``Lasso`` or ``ElasticNet``, draws the shocks only); the interval is then the draws' quantiles, the same each time for a ``seed`` (0 unless
        given; ``None`` for fresh draws). The forecast is then still the deterministic path, every future shock zero:
        with a transformed left-hand side such as ``log(y)`` that is about the median of the level, not its mean,
        which the ``mean`` column gives (the draws' mean); ``meta.extra`` records which.
        ``uncertainty`` chooses: ``"auto"`` (analytic where it can be), ``"analytic"`` or ``"simulation"``.

        With ARMA errors or GARCH variance the intervals are analytic and reflect the shocks only (the forecast's
        ``meta.extra["uncertainty"]`` says so): ``coefficients`` does not apply, and ``uncertainty="simulation"``,
        ``draws``, ``seed`` and ``errors="bootstrap"`` are refused rather than ignored.

        ``C()`` and ``fe()`` terms use the levels the fit saw: an unseen ``C()`` level is an error, an unseen fixed
        effect's level gives a missing forecast (``unseen="nan"``) or an error (``unseen="raise"``); the fixed
        effects are taken as known (their estimation error is not in the standard errors).
        """
        alpha = complement(coverage)
        from ..data import Dataset
        from .families import Gaussian

        if self.equation.has_error_model:
            from .timeseries import forecast, refuse_simulation_options

            refuse_simulation_options(uncertainty=uncertainty, draws=draws, seed=seed, errors=errors)
            return forecast(self, data, span, dynamic, alpha)
        if not isinstance(self.equation.family, Gaussian):
            raise SpecificationError("use predict() for Logit, Probit and Poisson equations")
        if uncertainty not in ("auto", "analytic", "simulation"):
            raise SpecificationError("uncertainty must be 'auto', 'analytic' or 'simulation'")
        mask = data.sample_mask(span)
        df = self.stats.get("df_resid")
        z = sps.t.ppf(1 - alpha / 2, df) if df else sps.norm.ppf(1 - alpha / 2)
        if dynamic:
            from .forecast_paths import dynamic_forecast

            frame, about = dynamic_forecast(self, data, span, alpha, z, uncertainty, draws, seed, errors, coefficients, unseen)
            frame["actual"] = data[self.equation.require_dependent()].reindex(frame.index)
            from .._lineage import intervals
            from ..metadata import DatasetMeta

            return Dataset(frame, data.axes, meta=DatasetMeta(description=about.get("point_note", ""),
                                                              extra={**intervals(alpha, about.pop("uncertainty")), **about}))
        rhs = self._rhs()
        values = self.params.as_dict()
        point = self._point(data, values, mask, unseen)[mask]
        dummies, _ = self._effects(data, mask, unseen)
        n = int(mask.sum())
        G = np.column_stack([
            dummies[p][mask].to_numpy(float) if p in dummies
            else np.broadcast_to(self._over(data, evaluate(diff(rhs, Coef(p)), data.lagged, values))[mask].to_numpy(), (n,))
            for p in self.params.names
        ])
        from .._identification import held, holding
        from .forecast_paths import held_note

        held_out = held(self.params.cov) if self.params.cov is not None and coefficients else None
        cov = (holding(self.params.cov) if self.params.cov is not None and coefficients  # not identified: held at the estimate
               else np.zeros((len(self.params), len(self.params))))
        s2 = self.stats.get("se_regression", 0.0) ** 2
        w = forecast_weights(self, data, mask)
        shock = s2 if w is None else s2 / w  # weighted: Var(u_t) = s^2 / w_t, in the target's units
        se = pd.Series(np.sqrt(shock + np.einsum("ij,jk,ik->i", G, cov, G)), index=point.index)
        frame = pd.DataFrame({"forecast": point, "se": se, "lower": point - z * se, "upper": point + z * se})
        frame["actual"] = self._over(data, evaluate(self.equation.lhs, data.lagged)).reindex(frame.index)
        from .._lineage import SHOCKS_AND_PARAMETERS, SHOCKS_ONLY, intervals
        from ..metadata import DatasetMeta

        uses_cov = coefficients and self.params.cov is not None
        about = {**intervals(alpha, SHOCKS_AND_PARAMETERS if uses_cov else SHOCKS_ONLY), "point": "mean", "intervals": "analytic"}
        if held_out:
            about["coefficients"] = held_note([self.params.names[i] for i in held_out])
        return Dataset(frame, data.axes, meta=DatasetMeta(extra=about))

    @api()
    def bootstrap(self, kind: Any = "pairs", draws: int = 999, seed: int | None = 0, alpha: float = 0.05) -> Any:
        """Bootstrap intervals and standard errors for the coefficients of a linear OLS fit, beside its analytic ones:
        a table of the estimates, their standard errors, the bootstrap standard errors and percentile, Hall's and
        studentized (bootstrap-t) intervals at ``1 - alpha``, with the bootstrap's report (``.bootstrap``).

        ``kind`` is a ``Bootstrap(...)`` or one of: ``"pairs"`` (rows drawn with replacement, regressand and regressors
        together: valid under heteroskedasticity; with ``block_length``, blocks of rows for time series),
        ``"residual"`` (fixed design, the centred residuals drawn with replacement: iid errors), ``"wild"`` (fixed
        design, each residual times a Rademacher, Mammen or normal multiplier: heteroskedasticity of unknown form) and
        ``"block"`` (fixed design, blocks of consecutive residuals: dependent errors in time series). Each draw is
        re-estimated with the fit's own covariance (classic, White, HC or HAC), which the bootstrap-t uses. ``draws``
        and ``seed`` fill a ``Bootstrap`` whose own are None. For OLS without weights, restrictions, absorbed fixed
        effects or clustered errors (see ``pymetrix.bootstrap``)."""
        from ..bootstrap import bootstrap_equation

        return bootstrap_equation(self, kind, draws, seed, alpha)

    # tests

    @api()
    def test(self, name: str, *args: Any, **opts: Any) -> TestResult:
        """Run a registered test on this fit by name, e.g. ``fit.test("breusch_godfrey", lags=4)`` or
        ``fit.test("chow", at="2008Q1")``; ``tests()`` lists the ones that apply."""
        from ..stats import run_test

        return run_test(self, name, *args, **opts)

    def tests(self) -> list[str]:
        """The names of the registered tests that apply to this fit."""
        from ..stats import available_tests

        return available_tests(self)

    def wald(self, restriction: str) -> TestResult:
        from ..stats import Wald, run_test

        return run_test(self, Wald(restriction))

    def recursive_residuals(self) -> Dataset:
        """Brown-Durbin-Evans recursive residuals with CUSUM and CUSUM-of-squares paths and 5% bands."""
        from ..stats.stability import recursive_table

        return recursive_table(self)

    @api()
    def correlogram(self, lags: int = 20, squared: bool = False) -> Table:
        """Correlogram of the residuals (standardised after ARMA or GARCH), or of their squares."""
        from ..stats.timeseries import correlogram_table, unbroken_values

        if self.resid is None or isinstance(self.resid.index, pd.MultiIndex):
            raise SpecificationError("a residual correlogram needs residuals from a single time series")
        std = self.extra.get("std_resid")
        what = ("standardised " if std is not None else "") + ("squared residuals" if squared else "residuals")
        resid = std if std is not None else self.resid
        x = unbroken_values(resid, f"The {what}") if isinstance(resid, pd.Series) else np.asarray(resid, float)
        model_df = 0 if squared else int(self.extra.get("model_df", 0))
        return correlogram_table(x**2 if squared else x, lags, f"Correlogram of {what}: {self.equation.text}", model_df)

    def diagnostics(self) -> Table:
        from ..stats import diagnostics

        return diagnostics(self)


WEIGHT_KINDS = {  # what a fit's observation weights mean, in its summary and reports
    "relative inverse variance": "relative inverse variance",  # least squares, IV, the linearmodels estimators
    "sampling": "sampling weights",  # likelihood models, ML(weight_kind="sampling"): Stata's pweight
    "frequency": "frequency weights",  # likelihood models, ML(weight_kind="frequency"): Stata's fweight
    "likelihood": "likelihood weights",  # other likelihood estimators: each row's log likelihood multiplied by its weight
}


def weight_record(fit: Any) -> dict[str, Any] | None:
    """What a weighted fit's weights are (None unweighted), the one source its summary, reports and provenance use:
    ``{"name": "w", "kind": ..., "rows": 160, "total": 528.0}``. ``kind`` is "relative inverse variance" for a
    Gaussian equation (least squares, IV and the linearmodels estimators: Var(u_t) = s^2 / w_t, so only the weights'
    ratios matter), "sampling" or "frequency" for a likelihood model estimated by ``ML`` (its ``weight_kind``), and
    "likelihood" for another likelihood estimator. ``rows`` are the rows estimated on, ``total`` the sum of their
    weights: with frequency weights, the number of observations the rows stand for."""
    name = getattr(fit, "weights", None)
    if not name:
        return None
    from .families import Gaussian
    from .ml import weight_kind_of

    family = getattr(getattr(fit, "equation", None), "family", None)
    kind = weight_kind_of(fit) or ("relative inverse variance" if family is None or isinstance(family, Gaussian) else "likelihood")
    stats = getattr(fit, "stats", None) or {}
    rows = stats.get("nobs")
    w = weight_values(fit)
    total = float(w.sum()) if w is not None and w.notna().any() else stats.get("nobs_effective")
    return {"name": str(name), "kind": kind, "rows": None if rows is None else int(rows),
            "total": None if total is None else float(total)}


def weight_notes(fit: Any) -> list[str]:
    """The summary's lines on a weighted fit's weights (none unweighted): "Weights: w (relative inverse variance)", and
    with sampling weights why the likelihood's criteria and LR test are not reported."""
    prov = getattr(fit, "provenance", None)
    record = getattr(prov, "weights", None) or weight_record(fit)
    if not record:
        return []
    name, kind = record["name"], record.get("kind", "relative inverse variance")
    if kind == "frequency" and record.get("rows") is not None and record.get("total") is not None:
        out = [f"Weights: {name} (frequency weights: {record['rows']} rows stand for {record['total']:g} observations)"]
    else:
        out = [f"Weights: {name} ({WEIGHT_KINDS.get(kind, kind)})"]
    if kind == "sampling":
        cov = getattr(getattr(fit, "method", None), "cov", "classic")
        out.append("With sampling weights the log likelihood is a pseudo-likelihood: AIC, BIC, Hannan-Quinn and the LR test "
                   "are not reported (they are not valid)" + ("; the classic standard errors treat the weights as "
                   "frequencies, white or clustered ones allow for sampling weights." if cov == "classic" else "."))
    return out


STAT_LABELS = {
    "r2": "R-squared", "r2_within": "R-squared (within)", "r2_between": "R-squared (between)",
    "r2_overall": "R-squared (overall)", "r2_adj": "Adjusted R-squared", "pseudo_r2": "Pseudo R-squared",
    "se_regression": "S.E. of regression", "kappa": "Kappa (k-class)", "theta_mean": "Mean theta (random effects)",
    "hansen_j": "Hansen J", "hansen_j_pvalue": "Hansen J p-value", "loglike": "Log likelihood",
    "ll_null": "Log likelihood (constant only)", "lr": "LR statistic", "aic": "Akaike info criterion",
    "bic": "Schwarz criterion", "hq": "Hannan-Quinn criterion", "durbin_watson": "Durbin-Watson", "hac_lags": "HAC lags",
    "restrictions_f": "Restrictions F", "restrictions_f_pvalue": "Restrictions F p-value",
    "restrictions_wald": "Restrictions Wald", "restrictions_wald_pvalue": "Restrictions Wald p-value",
    "restrictions_q": "Restrictions (number)", "restrictions_df": "Restrictions F denominator df",
    "cragg_donald_f": "Cragg-Donald Wald F", "kleibergen_paap_f": "Kleibergen-Paap rk Wald F",
    "effective_f": "Effective first-stage F",
}


def _on_rows(values: pd.Series, index: pd.Index) -> pd.Series | None:
    """``values`` over ``index``, or None when the residuals are not on the data's rows (a between fit's are one per
    entity: no row weight belongs to them, and older pandas cannot reindex across the levels)."""
    if values.index.nlevels != index.nlevels:
        return None
    return values.reindex(index)


def store_weight_values(fit: Any, values: Any) -> None:
    """Keep a weighted fit's weights over its residuals' rows (``extra["weight_values"]``), so that what is in the
    target's units can be computed from the fit alone: the residual sd of a row is s / sqrt(w_t)."""
    if (not getattr(fit, "weights", None) or getattr(fit, "resid", None) is None or values is None
            or not isinstance(getattr(fit, "extra", None), dict)):
        return
    w = _on_rows(values, fit.resid.index) if isinstance(values, pd.Series) else pd.Series(np.asarray(values, float), index=fit.resid.index)
    if w is None:
        return
    fit.extra["weight_values"] = w.astype(float).rename(fit.weights)


def weight_values(fit: Any, data: Dataset | None = None) -> pd.Series | None:
    """A weighted fit's weights over its residuals' rows (None unweighted): those kept at estimation, else read from
    ``data``. A row with a missing or non-positive weight is NaN (its residual sd is not defined)."""
    name = getattr(fit, "weights", None)
    if not name or getattr(fit, "resid", None) is None:
        return None
    w = (getattr(fit, "extra", None) or {}).get("weight_values")
    if w is None and data is not None and name in data.frame.columns:
        w = _on_rows(data.frame[name], fit.resid.index)
    if w is None:
        return None
    w = pd.Series(np.asarray(w, dtype=float), index=fit.resid.index, name=name)
    return w.where(np.isfinite(w) & (w > 0))


def forecast_weights(fit: Any, data: Dataset, rows: Any) -> np.ndarray | None:
    """A weighted fit's weights over the forecast ``rows`` (a boolean mask of ``data``'s rows), or None unweighted.

    Least-squares weights are relative inverse variances (Var(u_t) = s^2 / w_t, s^2 the weighted equation's residual
    variance), so a forecast period's shock variance needs that period's own weight: without it the forecast's
    uncertainty is not defined, and it is refused rather than given in arbitrary units."""
    name = getattr(fit, "weights", None)
    if not name:
        return None
    if name not in data.frame.columns:
        raise SpecificationError(f"the fit is weighted by {name!r}, which is not in the data: its forecast standard errors "
                                 f"need {name} for the forecast periods (the shock variance there is s^2 / {name})")
    w = data.frame[name].to_numpy(float)[np.asarray(rows, dtype=bool)]
    bad = ~np.isfinite(w) | (w <= 0)
    if bad.any():
        periods = data.frame.index[np.asarray(rows, dtype=bool)][bad]
        shown = ", ".join(map(str, periods[:5])) + (", ..." if len(periods) > 5 else "")
        raise SpecificationError(f"the fit is weighted by {name!r}: its forecast standard errors need a positive {name} in "
                                 f"every forecast period (the shock variance there is s^2 / {name}); it is missing or not "
                                 f"positive in {shown}")
    return w


WEAK_INSTRUMENTS = "Weak instruments: "  # how a weak-instrument caution starts (metadata.is_result_caution)

_ROBUST_TESTS = ("test the coefficients with the weak-instrument-robust Anderson-Rubin test or confidence set, the conditional "
                 "likelihood ratio (CLR) set or Stock-Wright, or with one instrument use the tF interval (Test → "
                 "Weak-instrument tests…; fit.weak_iv_robust(), anderson_rubin_set, conditional_lr_set, tf_interval, "
                 "stock_wright)")


def weak_instrument_lines(extra: Mapping[str, Any]) -> list[str]:
    """A fit's weak-instrument diagnostics as summary lines (the first-stage F's, effective F, Cragg-Donald and
    Kleibergen-Paap F's, Stock-Yogo critical values), from its ``extra``."""
    notes = [f"First-stage F ({name}): {F:.2f}" for name, F in dict(extra.get("first_stage_F", None) or {}).items()]
    notes += [f"Effective first-stage F ({name}): {F:.2f}" for name, F in dict(extra.get("effective_first_stage_F", None) or {}).items()]
    if extra.get("cragg_donald_F") is not None:
        notes.append(f"Cragg-Donald Wald F: {float(extra['cragg_donald_F']):.2f}")
    if extra.get("kleibergen_paap_F") is not None:
        notes.append(f"Kleibergen-Paap rk Wald F: {float(extra['kleibergen_paap_F']):.2f}")
    if extra.get("cragg_donald_F") is not None or extra.get("kleibergen_paap_F") is not None:
        notes += _stock_yogo_notes(extra.get("stock_yogo"))
    return notes


def weak_iv_robust_lines(fit: Any, alpha: float = 0.05) -> list[str]:
    """The summary's "Weak-instrument-robust inference" lines (``FittedEquation.weak_iv_robust``), or none where the
    fit has no such statistics or they cannot be computed."""
    if not (getattr(fit, "extra", None) or {}).get("weak_iv_robust"):
        return []
    try:
        return fit.weak_iv_robust(alpha).lines()
    except (SpecificationError, np.linalg.LinAlgError, ValueError, ArithmeticError):
        return []


def weak_instrument_cautions(fit: Any) -> tuple[str, ...]:
    """A caution, as "Weak instruments: ...", when an instrumental-variables fit's first stage says the excluded
    instruments are weak, with the criterion that fits its covariance and instruments (none for strong ones, or a fit
    with no first-stage statistics):

    - homoskedastic (classic) covariance: the Cragg-Donald Wald F (with one endogenous regressor, the first-stage F)
      below Stock and Yogo's critical value for 10% maximal size (2SLS, or LIML for LIML; 16.38 with one endogenous
      regressor and one instrument), else, where that is not tabulated, for 10% relative bias, else 10 (Staiger and
      Stock's rule of thumb);
    - one endogenous regressor, robust, HAC or clustered covariance: Montiel Olea and Pflueger's (2013) effective F
      below 23.1 (their conservative critical value for a 5% test that the worst-case bias exceeds 10%);
    - several endogenous regressors (or no effective F), robust, HAC or clustered covariance: the Kleibergen-Paap rk
      Wald F against the same Stock-Yogo value, said to be indicative (Stock and Yogo assume i.i.d. errors).

    The caution says which statistic, which threshold and which standard errors, and points to the tests that stay
    valid with weak instruments. A fit saved before these statistics existed is judged by its first-stage F's."""
    extra = getattr(fit, "extra", None) or {}
    F = {k: float(v) for k, v in dict(extra.get("first_stage_F", None) or {}).items()}
    F = {k: v for k, v in F.items() if np.isfinite(v)}
    if not F:
        return ()
    effective = {k: float(v) for k, v in dict(extra.get("effective_first_stage_F", None) or {}).items() if np.isfinite(v)}
    cov = getattr(getattr(fit, "method", None), "cov", "classic")
    robust = not (isinstance(cov, str) and cov == "classic")
    several = len(F) > 1
    if robust and effective and not several:
        weak = {k: v for k, v in effective.items() if v < MONTIEL_OLEA_PFLUEGER}
        if not weak:
            return ()
        (name, value), = weak.items()
        return (f"{WEAK_INSTRUMENTS}the effective first-stage F (Montiel Olea-Pflueger) for {name} is {value:.2f}, below "
                f"{MONTIEL_OLEA_PFLUEGER:g}, its conservative critical value for a 5% test that the worst-case bias exceeds 10%, "
                f"under the {_covariance_words(cov)} covariance this fit uses. Estimates can be badly biased and conventional "
                f"t-tests and confidence intervals unreliable; {_ROBUST_TESTS}.",)
    key, label = ("kleibergen_paap_F", "Kleibergen-Paap rk Wald F") if robust else ("cragg_donald_F", "Cragg-Donald Wald F")
    stat = extra.get(key)
    if stat is None or not np.isfinite(float(stat)):
        return _first_stage_caution(F, cov, robust)
    stat = float(stat)
    cut, words = _weak_threshold(extra.get("stock_yogo"))
    if stat >= cut:
        return ()
    sy = extra.get("stock_yogo") or {}
    m, k = sy.get("endogenous", len(F)), sy.get("instruments")
    design = (f", with {m} endogenous regressor{'s' if m != 1 else ''}"
              + (f" and {k} excluded instrument{'s' if k != 1 else ''}" if k else ""))
    errors = (f" This fit uses {_covariance_words(cov)} standard errors: Stock-Yogo values assume homoskedastic, serially "
              "uncorrelated errors, so the comparison is indicative." if robust else
              " This fit uses classic (homoskedastic) standard errors, the errors Stock-Yogo values assume.")
    return (f"{WEAK_INSTRUMENTS}the {label} is {stat:.2f}, below {cut:g}, {words}{design}.{errors} Estimates can be badly "
            f"biased and conventional t-tests and confidence intervals unreliable; {_ROBUST_TESTS}.",)


def _first_stage_caution(F: dict[str, float], cov: Any, robust: bool) -> tuple[str, ...]:
    """The caution of a fit with first-stage F's but no Cragg-Donald or Kleibergen-Paap F (saved before they were
    computed): each F against 10 (classic) or 23.1 (robust, HAC or clustered)."""
    cut = MONTIEL_OLEA_PFLUEGER if robust else STAIGER_STOCK
    weak = {k: v for k, v in F.items() if v < cut}
    if not weak:
        return ()
    listed = " and ".join(f"{k} ({v:.2f})" for k, v in weak.items())
    basis = (f"is below {cut:g} for {listed}" + (f", of {len(F)} endogenous regressors" if len(F) > 1 else "")
             + (f", under the {_covariance_words(cov)} covariance this fit uses" if robust else "") + ".")
    return (f"{WEAK_INSTRUMENTS}the first-stage F of the excluded instruments {basis} Estimates can be badly biased "
            f"and conventional t-tests and confidence intervals unreliable; {_ROBUST_TESTS}.",)


def _covariance_words(cov: Any) -> str:
    """A covariance in a few words, for a caution: "heteroskedasticity-robust", "HAC", "clustered"."""
    from .covariance import Cluster

    if isinstance(cov, Cluster):
        return "clustered"
    return {"hac": "HAC"}.get(str(cov), "heteroskedasticity-robust")


def _murphy_topel_note(fit: Any) -> str:
    """'; Murphy-Topel standard errors (lam is the Poisson fit's mean of ...)' when ``murphy_topel`` corrected them."""
    info = (getattr(fit, "extra", None) or {}).get("murphy_topel")
    if not info:
        return ""
    what = {"mean": "fitted values", "index": "index", "resid": "residuals"}.get(info.get("of"), info.get("of"))
    return f"; Murphy-Topel standard errors ({info['generated']} is the {what} of {info['first']})"


def _covariance_note(method: Any, nobs: Any, used: Any = None, clusters: Mapping[str, int] | None = None) -> str:
    """How the standard errors were computed, when not the conventional ones: '; HAC standard errors (...)', or
    '; standard errors clustered by firm (52 clusters)' with the number of groups when known."""
    from .covariance import Cluster, default_hac_lags

    cov = getattr(method, "cov", "classic")
    if isinstance(cov, Cluster):
        known = [lv for lv in map(str, cov.levels) if clusters and lv in clusters]
        if len(known) == 1 and len(cov.levels) == 1:
            count = f" ({clusters[known[0]]} clusters)"  # type: ignore[index]
        else:
            count = f" ({' and '.join(f'{clusters[lv]} {lv}' for lv in known)} clusters)" if known else ""  # type: ignore[index]
        return f"; standard errors clustered by {' and '.join(map(str, cov.levels))}{count}"
    if cov == "white":  # least squares: HC1; maximum likelihood: the sandwich, with no small-sample factor
        return "; quasi-ML (sandwich) standard errors" if getattr(method, "kind", "") == "ml" else "; White (HC1) standard errors"
    if cov in ("hc0", "hc2", "hc3", "hc4", "hc5"):
        return f"; heteroskedasticity-robust ({cov.upper()}) standard errors"
    if cov == "hac":
        lags = int(used) if used is not None else getattr(method, "hac_lags", None)
        if lags is None and nobs:
            lags = default_hac_lags(int(nobs))
        plain = "" if getattr(method, "hac_correction", True) else ", without the n / (n - k) correction"
        return (f"; HAC standard errors (Newey-West, Bartlett kernel, {lags} lags in calendar periods{plain})" if lags is not None
                else f"; HAC standard errors (Newey-West{plain})")
    if cov in ("robust", "sandwich"):
        return "; robust (sandwich) standard errors"
    return ""


renamed_call("pymetrix:fitted_equation.forecast", 1, alpha=("coverage", complement))
