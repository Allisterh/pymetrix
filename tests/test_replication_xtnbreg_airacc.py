"""Replication: panel negative binomial models of airline injury incidents against Stata's xtnbreg
(examples/replications/xtnbreg_airacc.ipynb).

Stata's fictional panel of injury incidents at 20 airlines over 4 years, with passenger miles as the exposure, as
Stata's Longitudinal-Data/Panel-Data Reference Manual (Release 19, xtnbreg, Example 1) fits it: Hausman, Hall and
Griliches's (1984) random-effects and conditional fixed-effects negative binomials
(data/published/xtnbreg_airacc.json, Stata's printed output). The log likelihoods and the Wald statistics are
compared to half a unit in the last printed digit; the incidence-rate ratios, their standard errors, and the random
effects' r and s and their logs to that or 5e-6 relative, whichever is wider: the likelihood is flat in the constant
and the dispersion, and Stata's iterations stop a little short of its maximum (the random-effects constant's rate
ratio by 3e-6).

One documented difference: the fixed-effects constant. Stata's printed estimate has a score of 1.6e-5 on it, and one
Newton step from there reaches pymetrix's (the rate ratio .0329030, not .0329025); pymetrix's score there is below
1e-6. The constant's rate ratio is compared to 2e-5 relative and its standard error, which moves with it, to 5e-5.
pymetrix's standard errors are those of the exact Hessian (a complex-step derivative of the analytic score) to 1e-8.

The data are Stata Press's airacc.dta, which states no licence for redistribution: the notebook downloads it into
~/.cache/pymetrix/replications/stata-press/, and this test reads it from there, never from the network, and is
skipped without it.
"""

import importlib.util
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from _replications import gallery
from pymetrix import ML, Dataset, Equation, PanelNegativeBinomial

FOLDER = Path(__file__).resolve().parents[1] / "examples" / "replications"
_spec = importlib.util.spec_from_file_location("replication_stata_press", FOLDER / "stata_press.py")
stata_press = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stata_press)

FORMULA = "i_cnt ~ inprog"
RELATIVE = 5e-6


def printed(text: str) -> tuple[float, float]:
    """The value and half a unit in its last printed digit."""
    exponent = Decimal(text).as_tuple().exponent
    return float(text), 0.5 * 10.0 ** exponent


def close(text: str, ours: float, what: str, relative: float = 0.0) -> None:
    """Half a unit in the last printed digit, or ``relative``, whichever is wider."""
    value, half = printed(text)
    assert ours == pytest.approx(value, abs=max(half * (1 + 1e-9), relative * abs(value))), what


@pytest.fixture(scope="module")
def airacc():
    if not stata_press.available("airacc"):
        pytest.skip("the airline incidents (Stata Press's airacc.dta, no stated licence to redistribute) are not in "
                    "the repository: run examples/replications/xtnbreg_airacc.ipynb once to download them into "
                    "~/.cache/pymetrix/replications/stata-press")
    return Dataset.from_frame(stata_press.airacc(), entity="airline", time="year")


@pytest.fixture(scope="module")
def published():
    return gallery.published("xtnbreg_airacc")


def _check(fit, ref, constant=(RELATIVE, RELATIVE)):
    close(ref["loglike"], fit.stats["loglike"], "log likelihood")
    assert fit.stats["nobs"] == int(ref["observations"]) and fit.stats["entities"] == int(ref["groups"])
    close(ref["wald"], fit.wald("inprog = 0").statistic, "Wald statistic")
    for name, ours in (("inprog", "inprog"), ("_cons", "const")):
        b, se = fit.params[ours], fit.params.se[list(fit.params.names).index(ours)]
        estimate, error = constant if name == "_cons" else (RELATIVE, RELATIVE)
        close(ref["irr"][name], np.exp(b), f"{name}: incidence-rate ratio", estimate)
        close(ref["irr_se"][name], np.exp(b) * se, f"{name}: standard error", error)


@pytest.mark.reference("PanelNegativeBinomial",
                       ref="Stata's printed output: [XT] xtnbreg, Release 19, Example 1 (random effects)",
                       what="Beta random-effects negative binomial (Hausman, Hall and Griliches) with an exposure: log "
                            "likelihood, incidence-rate ratios and their standard errors, r, s, their logs, and the Wald "
                            "test",
                       tol="half a unit in the last printed digit; rate ratios, standard errors, r, s and their logs "
                           "that or 5e-6 relative")
def test_random_effects(airacc, published):
    ref = published["random"]
    fit = Equation(FORMULA, family=PanelNegativeBinomial(effects="random", exposure="pmiles")).fit(airacc, method=ML())
    _check(fit, ref)
    for name in ("r", "s"):
        value, se = fit.params[name], fit.params.se[list(fit.params.names).index(name)]
        close(ref[name], value, name, RELATIVE)
        close(ref[f"{name}_se"], se, f"{name}: standard error", RELATIVE)
        close(ref[f"ln_{name}"], np.log(value), f"ln({name})", RELATIVE)
        close(ref[f"ln_{name}_se"], se / value, f"ln({name}): standard error", RELATIVE)  # the delta method back


@pytest.mark.reference("PanelNegativeBinomial",
                       ref="Stata's printed output: [XT] xtnbreg, Release 19, Example 1 (fixed effects)",
                       what="Conditional fixed-effects negative binomial (Hausman, Hall and Griliches) with an exposure: "
                            "log likelihood, incidence-rate ratios and their standard errors, and the Wald test",
                       tol="half a unit in the last printed digit; the rate ratio and standard errors that or 5e-6 "
                           "relative; the constant 2e-5 and its standard error 5e-5 (Stata stops short of the maximum)")
def test_fixed_effects(airacc, published):
    fit = Equation(FORMULA, family=PanelNegativeBinomial(effects="fixed", exposure="pmiles")).fit(airacc, method=ML())
    _check(fit, published["fixed"], constant=(2e-5, 5e-5))
