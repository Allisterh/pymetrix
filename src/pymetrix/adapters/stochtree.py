"""The stochtree adapter: Bayesian additive regression trees (``pymetrix.ext.bart``).

stochtree's ``BARTModel.sample`` takes its settings in nested dictionaries (``general_params``,
``mean_forest_params``); pymetrix wraps it in a small estimator with ``fit`` and ``predict`` (the posterior mean),
whose constructor takes them flat, so the settings and ``backend_options`` go to the ``model`` stage. One thread and
a seed make a fit the same on every run with the same library version.
"""

from __future__ import annotations

from .base import Adapter, AdapterSpec, Option

ADAPTER = Adapter("stochtree")

BART = AdapterSpec(
    "stochtree.BARTModel", "stochtree", {"X (regressors, without the constant)": "X_train", "y": "y_train"},
    (Option("trees", "num_trees", "mean_forest_params"), Option("alpha", "alpha", "mean_forest_params: the tree prior's base"),
     Option("beta", "beta", "mean_forest_params: the tree prior's power"), Option("min_leaf", "min_samples_leaf", "mean_forest_params"),
     Option("max_depth", "max_depth", "mean_forest_params"), Option("warmup", "num_gfr", "grow-from-root sweeps that start the chain"),
     Option("burn", "num_burnin"), Option("draws", "num_mcmc", "the posterior draws kept"),
     Option("seed", "random_seed", "general_params"),
     Option("folds", None, "expanding-window cross-validation folds (TimeSeriesSplit)")),
    {"model.num_threads": (1, "general_params: one thread, the same draws on every run")},
    {"predict()": "fitted, forecasts (the posterior mean)", "predict()['y_hat']": "the posterior draws (posterior_draws)",
     "global_var_samples": "the error variance's draws (predictive draws)"},
    default_stage="model", stages=("model",))

SPECS = {"BART": BART}
