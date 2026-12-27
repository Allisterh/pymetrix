"""Replication: probit and logit of married women's labour force participation on Mroz's (1987) data
(examples/replications/greene_mroz.ipynb).

Against Greene's NLOGIT output as his lecture slides print it (data/published/greene_mroz.json, kept as printed):
the log likelihoods, coefficients and standard errors of both models, and their partial effects at the means with
delta-method standard errors (the change from 0 to 1 for the dummy KIDS), each to half a unit in its last printed
digit; the partial effects' standard errors to a unit (the probit's for HHRS, printed .314375D-04, is 3.1437417e-5 in
pymetrix, 2.6e-6 relative).

The data are Table F5.1 of Greene's Econometric Analysis, which states no licence to redistribute: the notebook
downloads it into ~/.cache/pymetrix/replications/greene/ (pinned by SHA-256), and this test reads it from there,
never from the network, and is skipped without it.
"""

import importlib.util
from decimal import Decimal

import pytest

from _replications import FOLDER, gallery
from pymetrix import Dataset, Equation, Logit, ML, Probit

_spec = importlib.util.spec_from_file_location("replication_greene", FOLDER / "greene.py")
greene = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(greene)

EQUATION = "LFP ~ WA + WE + HHRS + HA + HE + FAMINC_K + KIDS"
NAMES = {"const": "Constant", "FAMINC_K": "FAMINC"}  # pymetrix's names -> Greene's


def printed(text: str) -> tuple[float, float]:
    """A number as NLOGIT prints it (".801461D-04") and half a unit in its last printed digit."""
    value = Decimal(text.replace("D", "E"))
    return float(value), 0.5 * 10.0 ** value.as_tuple().exponent


def check(reference: dict, ours: dict, units: float = 0.5) -> None:
    for name, text in reference.items():
        value, half = printed(text)
        assert ours[name] == pytest.approx(value, abs=2 * units * half * (1 + 1e-9)), name


@pytest.fixture(scope="module")
def data():
    if not greene.available("mroz"):
        pytest.skip("Greene's Table F5.1 is not downloaded: run the notebook (no licence to keep it here is stated)")
    return Dataset.from_frame(greene.mroz(), entity="obs")


@pytest.mark.reference("Equation", ref="Greene's NLOGIT output, Econometrics I slides, part 18 (Mroz's labour supply data)",
                       what="probit and logit (family=Probit(), Logit(), method=ML()): log likelihoods, coefficients, "
                            "standard errors, partial effects at the means and their standard errors",
                       tol="half a unit in the last printed digit (a unit for the partial effects' standard errors)")
@pytest.mark.parametrize("model", ["probit", "logit"])
def test_greene_labour_supply(data, model):
    published = gallery.published("greene_mroz")[model]
    family = Probit() if model == "probit" else Logit()
    fit = Equation(EQUATION, family=family).fit(data, method=ML())
    rename = lambda names: [NAMES.get(n, n) for n in names]  # noqa: E731
    check({"loglike": published["loglike"]}, {"loglike": fit.stats["loglike"]})
    check(published["values"], dict(zip(rename(fit.params.names), fit.params.values)))
    check(published["standard_errors"], dict(zip(rename(fit.params.names), fit.params.se)))
    effects = fit.marginal_effects(at="mean").to_frame()
    effects.index = rename(effects.index)
    check(published["partial_effects"]["values"], effects["effect"].to_dict())
    check(published["partial_effects"]["standard_errors"], effects["std err"].to_dict(), units=1)
