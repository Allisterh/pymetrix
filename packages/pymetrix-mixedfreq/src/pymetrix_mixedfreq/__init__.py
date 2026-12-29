"""First-party plugin, experimental: mixed-frequency econometrics (``pymetrix-mixedfreq``; in a clone,
``pip install -e packages/pymetrix-mixedfreq``).

A quarterly behavioural process estimated from the annual data it adds up to, rather than from an interpolated
quarterly series (brief sections 14 to 17; docs/design/temporal-disaggregation-stage0.md, P11):

    from pymetrix_mixedfreq import MixedFrequencyRegression, MixedFrequencyECM
    fit = MixedFrequencyRegression("cons ~ income + remit", lags=1, indicators=["retail"]).fit(annual, quarterly)
    fit.summary(); fit.identification(); fit.bootstrap(199).summary()
    ecm = MixedFrequencyECM("cons ~ income", short_run="d(income) + d(remit)").fit(annual, quarterly)

    from pymetrix_mixedfreq import aggregate_arma, aggregate_var
    aggregate_arma(ar=[0.8], k=4, conversion="sum")      # the annual ARMA a quarterly AR(1) implies

    from pymetrix_mixedfreq import recovery_experiment
    recovery_experiment(replications=200).summary()      # interpolate-then-estimate against the direct likelihood

The models are linear Gaussian state-space forms (pymetrix's time-varying engine, ``pymetrix.extension.TimeVaryingSystem``)
with a cumulator, so an annual value is the sum of its quarters, never the fourth quarter's value. Everything here is
experimental: identification of quarterly dynamics from annual data depends on the data, and inference after it is
not established in general. The results say so, and offer profile likelihoods and a parametric bootstrap.
"""

from __future__ import annotations

from pymetrix.extension import PluginInfo, plugin_context

from ._version import __version__

# the tier of this plugin's public names that state none of their own: an experimental plugin (docs/design/beta-plan.md, decision 8)
__maturity__ = "experimental"

PLUGIN = PluginInfo(
    name="pymetrix-mixedfreq",
    version=__version__,
    license="BSD-3-Clause",
    maintainer="Geoffrey Heenan",
    description="Mixed-frequency econometrics (experimental): dynamic regressions and error-correction models of a "
                "quarterly process observed annually, identification diagnostics, temporal aggregation of ARMA and VAR "
                "processes, and Monte Carlo comparisons with interpolate-then-estimate",
    install="pip install -e packages/pymetrix-mixedfreq",
    api="1.22",  # TimeVaryingSystem and conversion_for (1.22)
)

with plugin_context(PLUGIN):
    from .aggregation import AggregatedARMA, AggregatedVAR, aggregate_arma, aggregate_var, arma_autocovariances  # noqa: E402
    from .dfm import AnnualTargetDFM, FittedAnnualTargetDFM, example_economy  # noqa: E402
    from .experiment import RecoveryExperiment, example_data, recovery_experiment  # noqa: E402
    from .multicountry import FittedMultiCountryBVAR, MultiCountryBVAR, example_countries  # noqa: E402
    from .regression import BootstrapResult, FittedMixedFrequency, MixedFrequencyECM, MixedFrequencyRegression  # noqa: E402

_registered = False


def register() -> None:
    """The entry point: importing the package registers its help topic and views; a second call does nothing."""
    global _registered
    if _registered:
        return
    _registered = True
    with plugin_context(PLUGIN):
        from . import app  # noqa: F401


register()

__all__ = ["PLUGIN", "AggregatedARMA", "AggregatedVAR", "AnnualTargetDFM", "BootstrapResult", "FittedAnnualTargetDFM",
           "FittedMixedFrequency", "FittedMultiCountryBVAR", "MultiCountryBVAR", "MixedFrequencyECM",
           "MixedFrequencyRegression", "RecoveryExperiment", "__version__", "aggregate_arma", "aggregate_var",
           "arma_autocovariances", "example_countries", "example_data", "example_economy", "recovery_experiment", "register"]
