"""Replication: panel Poisson models of ship accidents against Stata's xtpoisson (examples/replications/
xtpoisson_ships.ipynb).

McCullagh and Nelder's (1989) ship accidents, five types of ship by period of construction and of operation, with
months of service as the exposure, as Stata's Longitudinal-Data/Panel-Data Reference Manual (Release 19, xtpoisson,
Example 1) fits them: the gamma random-effects and the conditional fixed-effects Poisson
(data/published/xtpoisson_ships.json, Stata's printed output). The log likelihoods, the incidence-rate ratios
(exp(b)), alpha and its log, and the Wald statistics are compared to half a unit in the last printed digit; the
standard errors to that or 2e-6 relative, whichever is wider: Stata's and pymetrix's numerical second derivatives differ at that level, which
moves the seventh printed digit by up to nine units (the standard error of ln(alpha)).

The data are Stata Press's ships.dta, which states no licence for redistribution: the notebook downloads it into
~/.cache/pymetrix/replications/stata-press/, and this test reads it from there, never from the network, and is
skipped without it.
"""

import importlib.util
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from _replications import gallery
from pymetrix import ML, Dataset, Equation, PanelPoisson

FOLDER = Path(__file__).resolve().parents[1] / "examples" / "replications"
_spec = importlib.util.spec_from_file_location("replication_stata_press", FOLDER / "stata_press.py")
stata_press = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stata_press)

FORMULA = "accident ~ op_75_79 + co_65_69 + co_70_74 + co_75_79"
SLOPES = "op_75_79 = 0, co_65_69 = 0, co_70_74 = 0, co_75_79 = 0"
SE_TOLERANCE = 2e-6


def printed(text: str) -> tuple[float, float]:
    """The value and half a unit in its last printed digit."""
    exponent = Decimal(text).as_tuple().exponent
    return float(text), 0.5 * 10.0 ** exponent


def as_printed(text: str, ours: float, what: str) -> None:
    value, half = printed(text)
    assert ours == pytest.approx(value, abs=half * (1 + 1e-9)), what


def standard_error(text: str, ours: float, what: str) -> None:
    """Half a unit in the last printed digit or 2e-6 relative, whichever is wider."""
    value, half = printed(text)
    assert ours == pytest.approx(value, abs=max(half * (1 + 1e-9), SE_TOLERANCE * abs(value))), what


@pytest.fixture(scope="module")
def ships():
    if not stata_press.available("ships"):
        pytest.skip("the ship accidents (Stata Press's ships.dta, no stated licence to redistribute) are not in the "
                    "repository: run examples/replications/xtpoisson_ships.ipynb once to download them into "
                    "~/.cache/pymetrix/replications/stata-press")
    return Dataset.from_frame(stata_press.ships(), entity="ship", time="cell")


@pytest.fixture(scope="module")
def published():
    return gallery.published("xtpoisson_ships")


def _check(fit, ref, names):
    as_printed(ref["loglike"], fit.stats["loglike"], "log likelihood")
    assert fit.stats["nobs"] == int(ref["observations"]) and fit.stats["entities"] == int(ref["groups"])
    as_printed(ref["wald"], fit.wald(SLOPES).statistic, "Wald statistic")
    for name in ref["irr"]:
        b, se = fit.params[names.get(name, name)], fit.params.se[list(fit.params.names).index(names.get(name, name))]
        as_printed(ref["irr"][name], np.exp(b), f"{name}: incidence-rate ratio")
        standard_error(ref["irr_se"][name], np.exp(b) * se, f"{name}: standard error")


@pytest.mark.reference("PanelPoisson", ref="Stata's printed output: [XT] xtpoisson, Release 19, Example 1 (random effects)",
                       what="Gamma random-effects Poisson with an exposure, ship accidents: log likelihood, incidence-"
                            "rate ratios and their standard errors, alpha, ln(alpha) and the Wald test",
                       tol="half a unit in the last printed digit; standard errors that or 2e-6 relative")
def test_random_effects(ships, published):
    ref = published["random"]
    fit = Equation(FORMULA, family=PanelPoisson(effects="random", exposure="service")).fit(ships, method=ML())
    _check(fit, ref, {"_cons": "const"})
    alpha, se = fit.params["alpha"], fit.params.se[-1]
    as_printed(ref["alpha"], alpha, "alpha")
    as_printed(ref["lnalpha"], np.log(alpha), "ln(alpha)")
    standard_error(ref["alpha_se"], se, "alpha: standard error")
    standard_error(ref["lnalpha_se"], se / alpha, "ln(alpha): standard error")  # the delta method back to ln(alpha)


@pytest.mark.reference("PanelPoisson", ref="Stata's printed output: [XT] xtpoisson, Release 19, Example 1 (fixed effects)",
                       what="Conditional fixed-effects Poisson with an exposure, ship accidents: log likelihood, "
                            "incidence-rate ratios and their standard errors, and the Wald test",
                       tol="half a unit in the last printed digit; standard errors that or 2e-6 relative")
def test_fixed_effects(ships, published):
    fit = Equation(FORMULA, family=PanelPoisson(effects="fixed", exposure="service")).fit(ships, method=ML())
    _check(fit, published["fixed"], {})
