"""Replication: Heckman's sample-selection model for married women's hours of work on Mroz's (1987) data
(examples/replications/greene_heckman.ipynb).

Against Greene's NLOGIT output as his lecture slides print it (data/published/greene_heckman.json, transcribed from the
slides' images and kept as printed): the participation probit; Heckman's two-step estimates with his corrected
standard errors, sigma and rho, and least squares on the women who work, for the selection bias, each to half a unit
in its last printed digit; and full maximum likelihood, to a unit. NLOGIT's maximum-likelihood standard errors are
the outer product of the scores (BHHH): pymetrix's ``cov="opg"``. NLOGIT's maximum is a little away from pymetrix's:
its log likelihood, -3894.47094, is 1.9e-5 above the maximum pymetrix finds (-3894.4709590, where the gradient is
zero), and two values are more than half a unit from pymetrix's (WE's coefficient, -59.2166 against -59.216652, and
sigma's standard error, 59.64630 against 59.646310), so these are compared to a unit and the log likelihood to 5e-5.
Sigma's standard error moves with the point it is computed at (59.6451 at NLOGIT's printed, rounded estimates) and is
1.05 units from the printed value (pymetrix's is the same to 1e-8 with any differencing step from 1e-4 to 1e-7): it
is compared to two units.

The data are Table F5.1 of Greene's Econometric Analysis, which states no licence to redistribute: the notebook
downloads it into ~/.cache/pymetrix/replications/greene/ (pinned by SHA-256), and this test reads it from there,
never from the network, and is skipped without it.
"""

import importlib.util
from decimal import Decimal

import pytest

from _replications import FOLDER, gallery
from pymetrix import ML, Dataset, Equation, Heckman, Probit

_spec = importlib.util.spec_from_file_location("replication_greene", FOLDER / "greene.py")
greene = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(greene)

HOURS = "WHRS ~ KL6 + K618 + AGE + AGESQ + WE + FAMINC"
SELECTION = "LFP ~ KL6 + K618 + WA + WE + HA + HE"
NAMES = {"const": "Constant", "lambda": "LAMBDA", "select: const": "select: Constant", "rho": "RHO", "sigma": "SIGMA"}


def printed(text: str) -> tuple[float, float]:
    """A number as NLOGIT prints it and half a unit in its last printed digit."""
    value = Decimal(text)
    return float(value), 0.5 * 10.0 ** value.as_tuple().exponent


def check(reference: dict, ours: dict, units: float = 0.5) -> None:
    for name, text in reference.items():
        value, half = printed(text)
        assert ours[name] == pytest.approx(value, abs=2 * units * half * (1 + 1e-9)), name


def named(fit) -> tuple[dict, dict]:
    names = [NAMES.get(n, n) for n in fit.params.names]
    return dict(zip(names, fit.params.values)), dict(zip(names, fit.params.se))


@pytest.fixture(scope="module")
def data():
    if not greene.available("mroz"):
        pytest.skip("Greene's Table F5.1 is not downloaded: run the notebook (no licence to keep it here is stated)")
    frame = greene.mroz()
    frame["AGE"], frame["AGESQ"] = frame["WA"], frame["WA"] ** 2  # Greene's AGE is the wife's age
    return Dataset.from_frame(frame, entity="obs")


@pytest.fixture(scope="module")
def published():
    return gallery.published("greene_heckman")


@pytest.mark.reference("Heckman", ref="Greene's NLOGIT output, Econometrics I slides, part 19 (Mroz's labour supply data)",
                       what="the two-step estimator: the probit, coefficients with Heckman's corrected standard errors, "
                            "lambda, sigma and rho; least squares without lambda",
                       tol="half a unit in the last printed digit")
def test_two_step(data, published):
    probit = Equation(SELECTION, family=Probit()).fit(data, method=ML())
    values, errors = named(probit)
    check({"loglike": published["probit"]["loglike"]}, {"loglike": probit.stats["loglike"]})
    check(published["probit"]["values"], values)
    check(published["probit"]["standard_errors"], errors)

    fit = Equation(HOURS).fit(data, method=Heckman(SELECTION))
    two = published["two_step"]
    assert fit.stats["nobs_selected"] == two["selected"]
    values, errors = named(fit)
    check(two["values"], values)
    check(two["standard_errors"], errors)
    check({k: two[k] for k in ("sigma", "rho")}, fit.stats)
    assert values["select: KL6"] == probit.params["KL6"]  # the first step is the probit above

    ols = Equation(HOURS).fit(data, where="LFP == 1")
    values, errors = named(ols)
    check(published["least_squares"]["values"], values)
    check(published["least_squares"]["standard_errors"], errors)


@pytest.mark.reference("Heckman", ref="Greene's NLOGIT output, Econometrics I slides, part 19 (Mroz's labour supply data)",
                       what="maximum likelihood (estimator='ml', cov='opg'): coefficients of both equations, sigma, rho, "
                            "their BHHH standard errors, the log likelihood",
                       tol="a unit in the last printed digit (two for sigma's standard error); the log likelihood 5e-5")
def test_maximum_likelihood(data, published):
    fit = Equation(HOURS).fit(data, method=Heckman(SELECTION, estimator="ml", cov="opg"))
    ml = published["ml"]
    values, errors = named(fit)
    check(ml["values"], values, units=1)
    se = dict(ml["standard_errors"])
    check({"SIGMA": se.pop("SIGMA")}, errors, units=2)
    check(se, errors, units=1)
    assert fit.stats["loglike"] == pytest.approx(float(ml["loglike"]), abs=5e-5)
