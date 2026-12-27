"""Reference plugin: Bayesian additive regression trees (BART) from stochtree, as an equation method.

    fit = Equation("gc ~ gc[-1] + gy[-1] + gi[-1]").fit(data, method=BART(seed=1))
    fit.summary()                                   # in-sample and cross-validated error, as for the other learners
    posterior_draws(fit)                            # the posterior of the regression function, period by period
    posterior_draws(fit, data, ("2025Q1", "2025Q4"), predictive=True)   # draws of the outcome itself
    fit.predictive_draws(data, ("2025Q1", "2025Q4"))  # simulated paths, which backtest(fit, ...) scores as densities
    fit.forecast(data, ("2025Q1", "2025Q4"), dynamic=True, uncertainty="simulation")  # intervals from those paths

BART (Chipman, George and McCulloch 2010) is a sum of many small regression trees with a prior that keeps each tree
weak, fitted by Markov chain Monte Carlo: each draw is a whole sum of trees, so the draws give a posterior for the
regression function and, with the error variance's draws, for the outcome. stochtree (He and Hahn 2023 for the
warm start; MIT licence) starts the chain with a few grow-from-root sweeps and then runs ordinary BART. The fit is a
``FittedLearner`` like the forests: its prediction is the posterior mean, judged by the same expanding-window
cross-validation, with permutation importance, SHAP values, conformal intervals and recursive forecasts.
``posterior_draws`` gives the draws for periods whose regressors are known (static predictions of the left-hand
side); ``fit.predictive_draws`` simulates paths, each following one posterior draw with its own errors and feeding
its own values to later periods when the equation has lags of the target, and backtests score them as densities.

Install with ``pip install "pymetrix[bart]"``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

import numpy as np
import pandas as pd

from .._version import __version__
from ..adapters import require
from ..adapters import stochtree as specs
from ..adapters.base import Adapter, AdapterSpec, BackendOptions, check_backend_options
from ..errors import SpecificationError
from ..forms import Widget
from ..plugins import PluginInfo, register
from .sklearn import _FOLDS, FittedLearner, _learn
from .._maturity import maturity
from .._positional import positional

if TYPE_CHECKING:
    from ..data import Dataset
    from ..estimation.equation import Equation

PLUGIN = PluginInfo(
    name="pymetrix-bart",
    version=__version__,
    requires={"stochtree": ">=0.4.5"},
    license="BSD-3-Clause",
    maintainer="Geoffrey Heenan",
    description="Bayesian additive regression trees from stochtree",
    install='pip install "pymetrix[bart]"',
)

__all__ = ["BART", "posterior_draws"]

_FOREST_KEYS = ("num_trees", "alpha", "beta", "min_samples_leaf", "max_depth", "sample_sigma2_leaf", "sigma2_leaf_init",
                "sigma2_leaf_shape", "sigma2_leaf_scale", "keep_vars", "drop_vars", "num_features_subsample")


_SIGMA_DF, _SIGMA_QUANTILE = 3.0, 0.9  # Chipman, George and McCulloch (2010), and dbarts' and BART's defaults


def _error_variance_prior(X: np.ndarray, y: np.ndarray, standardize: bool) -> dict[str, float]:
    """The error variance's inverse-gamma prior of Chipman, George and McCulloch (2010): nu = 3 degrees of freedom,
    scaled so that the residual standard deviation of a least-squares fit (with a constant; the outcome's own when
    there are too few rows for one, or it fits them exactly) is the prior's 90% quantile of sigma. stochtree's default
    (shape and scale 0) is improper: when the trees fit the rows exactly, as they can when a bootstrap repeats a few
    periods, the error variance falls to zero and stochtree stops. On stochtree's scale: the outcome standardised."""
    from scipy.stats import chi2

    n = len(y)
    sd = float(np.std(y, ddof=1)) if n > 1 else 0.0
    estimate = sd
    if n > X.shape[1] + 1:
        Z = np.column_stack([np.ones(n), X])
        resid = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
        rank = np.linalg.matrix_rank(Z)
        if n > rank:
            s = float(np.sqrt(resid @ resid / (n - rank)))
            estimate = s if s > 1e-8 * max(sd, 1.0) else sd
    if not estimate > 0:
        return {}  # a constant outcome: stochtree's own default
    scale = float(np.std(y))  # stochtree standardises by the standard deviation with divisor n
    variance = estimate**2 / (scale**2 if standardize and scale > 0 else 1.0)
    lam = variance * chi2.ppf(1 - _SIGMA_QUANTILE, _SIGMA_DF) / _SIGMA_DF
    return {"sigma2_global_shape": _SIGMA_DF / 2, "sigma2_global_scale": _SIGMA_DF * lam / 2}


class _StochtreeCore:
    """stochtree's ``BARTModel`` as a scikit-learn estimator with ``fit`` and ``predict`` (the posterior mean), its
    settings flat; ``draws(X)`` gives the posterior draws of the regression function (periods x draws). Other
    stochtree settings (``backend_options``) go to its mean-forest or general parameters by name. Pickled through
    stochtree's own JSON, since its compiled forests do not pickle."""

    def __init__(self, num_gfr: int = 10, num_burnin: int = 0, num_mcmc: int = 200, random_seed: int = 0, num_threads: int = 1,
                 num_trees: int = 200, alpha: float = 0.95, beta: float = 2.0, min_samples_leaf: int = 5, max_depth: int = 10,
                 **other: Any) -> None:
        self.num_gfr, self.num_burnin, self.num_mcmc, self.random_seed, self.num_threads = num_gfr, num_burnin, num_mcmc, random_seed, num_threads
        self.num_trees, self.alpha, self.beta, self.min_samples_leaf, self.max_depth = num_trees, alpha, beta, min_samples_leaf, max_depth
        self.other = dict(other)
        self.model_: Any = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> _StochtreeCore:
        forest = {"num_trees": int(self.num_trees), "alpha": float(self.alpha), "beta": float(self.beta),
                  "min_samples_leaf": int(self.min_samples_leaf), "max_depth": int(self.max_depth),
                  **{k: v for k, v in self.other.items() if k in _FOREST_KEYS}}
        general = {"random_seed": int(self.random_seed), "num_threads": int(self.num_threads),
                   **{k: v for k, v in self.other.items() if k not in _FOREST_KEYS}}
        if "sigma2_global_shape" not in general and "sigma2_global_scale" not in general:
            general.update(_error_variance_prior(np.asarray(X, dtype=float), np.asarray(y, dtype=float),
                                                 bool(general.get("standardize", True))))
        if len(y) <= 2 * int(self.min_samples_leaf):  # stochtree's own check, said in pymetrix's terms
            raise SpecificationError(f"BART with min_leaf={int(self.min_samples_leaf)} needs more than "
                                     f"{2 * int(self.min_samples_leaf)} observations in each estimation, counting the "
                                     f"cross-validation's first window; {len(y)} here: lower min_leaf or start later")
        model = require("stochtree").BARTModel()
        model.sample(X_train=np.array(X, dtype=float), y_train=np.array(y, dtype=float), num_gfr=int(self.num_gfr),  # copies: stochtree
                     num_burnin=int(self.num_burnin), num_mcmc=int(self.num_mcmc),  # refuses read-only arrays
                     general_params=general, mean_forest_params=forest)
        self.model_ = model
        return self

    def draws(self, X: np.ndarray) -> np.ndarray:
        out = self.model_.predict(np.array(X, dtype=float))
        return np.asarray(out["y_hat"] if isinstance(out, dict) else out, dtype=float).reshape(len(X), -1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.draws(X).mean(axis=1)

    @property
    def sigma2(self) -> np.ndarray:
        """The error variance's posterior draws, one per draw of the regression function."""
        return np.asarray(self.model_.global_var_samples, dtype=float).reshape(-1)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["model_"] = self.model_.to_json() if self.model_ is not None else None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        saved = state.pop("model_", None)
        self.__dict__.update(state)
        self.model_ = None
        if saved is not None:
            self.model_ = require("stochtree").BARTModel()
            self.model_.from_json(saved)



def _wrapper() -> type:
    """The wrapper as a scikit-learn regressor (so permutation importance and cloning work), built on first use so
    that importing pymetrix does not import scikit-learn; ``_StochtreeBART`` in this module, which pickles find."""
    cls = globals().get("_StochtreeBART")
    if cls is None:
        from sklearn.base import BaseEstimator, RegressorMixin

        cls = type("_StochtreeBART", (_StochtreeCore, RegressorMixin, BaseEstimator), {"__module__": __name__,
                   "__qualname__": "_StochtreeBART", "__doc__": _StochtreeCore.__doc__})
        globals()["_StochtreeBART"] = cls
    return cls


def __getattr__(name: str) -> Any:
    if name == "_StochtreeBART":
        return _wrapper()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

@positional()
@dataclass(frozen=True)
class BART:
    """Bayesian additive regression trees: a sum of many small trees, each kept weak by its prior, with a posterior from Markov chain Monte Carlo.

    Each of the trees explains a little of the outcome; the prior (alpha, beta) makes deep trees unlikely, so the sum
    is a smooth, additive-leaning fit that captures nonlinearities and interactions with little tuning, and the
    defaults usually do well. The chain starts with a few grow-from-root sweeps (Warm-up), which stochtree uses to
    reach the posterior quickly, then keeps Draws draws (after Burn). The prediction is the posterior mean; the
    draws themselves (``posterior_draws``) give the uncertainty of the regression function and, with the error's,
    of the outcome. Like the other trees it cannot extrapolate beyond the outcomes seen. Judge it, like the other
    learners, by the cross-validated RMSE in the summary (expanding windows, each tested on later periods), which is
    also the forecast standard error. The same seed gives the same draws. The error variance has Chipman, George and
    McCulloch's prior (three degrees of freedom, the least-squares residual standard deviation at its 90% quantile, as
    in dbarts and R's BART), not stochtree's improper default, which lets the variance fall to zero when the trees fit
    every row, as they can on a bootstrap sample that repeats a few periods; ``backend_options`` with
    ``sigma2_global_shape`` or ``sigma2_global_scale`` replaces it.
    """

    maturity: ClassVar[str] = "experimental"
    label: ClassVar[str] = "BART"
    kind: ClassVar[str] = "learner"
    topics: ClassVar[tuple[str, ...]] = ("forecast-workflow", "shap-values", "conformal-prediction")
    references: ClassVar[tuple[str, ...]] = (
        "Chipman, H. A., George, E. I. and McCulloch, R. E. (2010). BART: Bayesian additive regression trees. Annals of Applied Statistics 4(1), 266-298. doi:10.1214/09-AOAS285",
        "He, J. and Hahn, P. R. (2023). Stochastic tree ensembles for regularized nonlinear regression. Journal of the American Statistical Association 118(541), 551-570.",
    )
    requires: ClassVar[tuple[str, ...]] = ("stochtree",)
    wraps: ClassVar[str] = "stochtree.BARTModel"
    adapter_spec: ClassVar[AdapterSpec] = specs.BART
    backend_adapter: ClassVar[Adapter] = specs.ADAPTER
    plugin_info: ClassVar[PluginInfo] = PLUGIN

    trees: Annotated[int, Widget("number", min=1, max=2000, help="the number of trees summed")] = 200
    draws: Annotated[int, Widget("number", min=10, max=100_000, help="the posterior draws kept")] = 200
    folds: Annotated[int, _FOLDS] = 5
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, help="seed of the chain: the same seed gives the same draws")] = 0
    warmup: Annotated[int, Widget("number", min=0, max=1000, advanced=True, help="grow-from-root sweeps that start the chain")] = 10
    burn: Annotated[int, Widget("number", min=0, max=100_000, advanced=True, help="draws discarded after the warm-up")] = 0
    alpha: Annotated[float, Widget("number", min=0.01, max=0.99, step=0.05, advanced=True,
                                   help="the tree prior's base: the chance a node at depth 0 splits")] = 0.95
    beta: Annotated[float, Widget("number", min=0, max=10, step=0.5, advanced=True,
                                  help="the tree prior's power: larger makes deep trees less likely")] = 2.0
    min_leaf: Annotated[int, Widget("number", min=1, max=100, advanced=True, help="the fewest observations in a leaf")] = 5
    max_depth: Annotated[int, Widget("number", min=1, max=100, advanced=True, help="the deepest a tree grows")] = 10

    backend_options: Annotated[BackendOptions, Widget("", advanced=True, help="other stochtree settings (general or mean-forest parameters)")] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_backend_options(self)
        for name, least in (("trees", 1), ("draws", 2), ("warmup", 0), ("burn", 0), ("min_leaf", 1), ("max_depth", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or int(value) < least:
                raise SpecificationError(f"{name} is a whole number, at least {least}; not {value!r}")
        if not 0 < self.alpha < 1:
            raise SpecificationError("alpha, the tree prior's base, is between 0 and 1")
        if self.beta < 0:
            raise SpecificationError("beta, the tree prior's power, is at least 0")

    def _model(self, run: Any) -> Any:
        return run.call("model", _wrapper(), num_gfr=int(self.warmup), num_burnin=int(self.burn), num_mcmc=int(self.draws),
                        random_seed=int(self.seed), num_trees=int(self.trees), alpha=float(self.alpha), beta=float(self.beta),
                        min_samples_leaf=int(self.min_leaf), max_depth=int(self.max_depth))

    def estimate(self, eq: Equation, data: Dataset, *, span: Any = None, where: Any = None, weights: Any = None, missing: str = "drop") -> FittedLearner:
        require("stochtree")
        return _learn(self, eq, data, span, where, weights, missing)


@maturity("experimental")
@positional(2)
def posterior_draws(fit: FittedLearner, data: Dataset | None = None, span: Any = None, predictive: bool = False, seed: int = 0) -> pd.DataFrame:
    """The posterior draws of a BART fit's regression function (periods x draws) over its sample, or over ``span`` of
    ``data`` (periods whose regressors are all observed; static predictions of the left-hand side). With
    ``predictive``, each draw adds an error drawn with that draw's error variance (``seed``), giving draws of the
    outcome itself: their quantiles are a predictive interval."""
    model = getattr(fit, "model", None)
    if not isinstance(model, _StochtreeCore):
        raise SpecificationError("posterior draws are of a BART fit (method=BART())")
    if data is None:
        X = fit.X
    else:
        mask = np.asarray(data.sample_mask(span))
        X = fit._features(data).loc[data.frame.index[mask]]
        X = X[X.notna().all(axis=1)]
    if X.empty:
        raise SpecificationError("no periods with every regressor observed")
    draws = model.draws(X.to_numpy(float))
    if predictive:
        from .._random import generator

        sigma = np.sqrt(model.sigma2)
        draws = draws + generator(seed).standard_normal(draws.shape) * sigma[None, : draws.shape[1]]
    return pd.DataFrame(draws, index=X.index, columns=pd.RangeIndex(draws.shape[1], name="draw"))


register("methods", BART, plugin=PLUGIN)
