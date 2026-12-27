"""What ``pymetrix_macro.register`` registers, inside the plugin's context: the model layer, the modules (their
recorded calls), the dialogs, the views, the help topic and the real-time study's methods."""

from __future__ import annotations

import importlib

from pymetrix.extension import ModelLayer, add_help_topic, register

# the modules whose import registers recorded calls (@api) and codecs: all of the layer's
MODULES = ("linear", "perturbation", "third_order", "occbin", "occbin_filter", "regimes", "estimation", "kalman_score",
           "particle", "bayes", "bayes_nuts", "dsge_var", "measurement", "moments", "calibrate", "growth", "links", "policy",
           "control", "sensitivity", "dynare", "dynare_macros", "iris", "source", "writers", "templates", "sweeps")
# the dialog modules, in the order the core imported them (the Model menu's own layout places them)
DIALOGS = ("sweeps", "occbin", "model_source", "model_dsge", "perturbation", "sensitivity", "model_irf", "policy",
           "contributions")


def register_all() -> None:
    register("model_layer", ModelLayer("pymetrix_macro"), name="dsge", label=ModelLayer.label)  # Model.linearize, estimate...
    for name in MODULES:
        importlib.import_module(f"pymetrix_macro.{name}")
    for name in DIALOGS:
        importlib.import_module(f"pymetrix_macro.commands.{name}")
    from ._views import register_model_views

    register_model_views()
    from . import _real_time  # noqa: F401 - templates, fitted models and systems in pymetrix.real_time
    add_help_topic("pymetrix-macro", "DSGE models (pymetrix-macro)", HELP, see_also=("forward-looking-models",))


HELP = """
The DSGE layer of pymetrix's modelling is the pymetrix-macro plugin: rational-expectations solution (first, second
and third order), OccBin and its filter, known-date regimes, model estimation (Kalman-filter likelihood, particle
filter, Metropolis-Hastings, sequential Monte Carlo, NUTS), DSGE-VAR, identification, calibration, optimal policy
and control, stability mapping, parameter sweeps, Dynare and IRIS model files and the templates (new_keynesian, rbc,
gap_model, qpm, mvf).

Install it with pip install "pymetrix[macro]". It was part of pymetrix until 0.1.0a25: scripts and projects written
then work as before (from pymetrix import read_mod, templates.new_keynesian(), the Model menu's dialogs). Without it,
pymetrix still solves and simulates semi-structural models (Model > Solution > Solve model..., stochastic simulation,
scenarios); a project step that needs the plugin is kept, not run, and names it.

inspect_model_file("qpm.model") (or a .mod file) says what an IRIS or Dynare file declares before anything is
built: each name's role, spelling, description and line, the equations by block, what each measurement variable
measures, Dynare's commands (listed, never run) and diagnostics with a code and a line (an unknown section, a name
nothing declares, a name declared twice). It reads with read_iris's and read_mod's own parsing, evaluates and solves
nothing, and changes nothing; report.compare(read_iris(...)) checks the mapping against the model built.
"""
