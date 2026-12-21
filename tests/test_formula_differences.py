"""The formulas pymetrix reads unlike R, Stata or statsmodels say so: a product without its main effects and a sum in
parentheses warn (``FormulaWarning``), other packages' syntax gets a hint in the error, numeric levels of ``C()`` are
in numeric order, ``y ~ -1 + x`` has no constant, and the help topic "Coming from R, Stata or statsmodels" covers it.
"""

import re
import warnings

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Equation
from pymetrix import help as hp
from pymetrix.errors import FormulaWarning
from pymetrix.expr import ExpressionError, parse_expression


def _warnings(text):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Equation(text)
    return [str(w.message) for w in caught if issubclass(w.category, FormulaWarning)]


def test_every_product_notes_rs_meaning():
    """Since 0.1.0a31 every product a*b says it is the product alone and what R's a*b is (a + b + a:b), and how to
    write that here; before, only a product without its main effects did."""
    (message,) = _warnings("y ~ a*b")
    assert "one regressor, the product, without a and b" in message
    assert "in R, a*b means a + b + a:b" in message and "write a + b + a*b" in message
    (message,) = _warnings("y ~ a + a*b")
    assert "without b on its own" in message
    (message,) = _warnings("y ~ z + (1 - z) + x*(1 - z)")
    assert "without x on its own" in message and "x + (1 - z) + x*(1 - z)" in message
    (message,) = _warnings("y ~ a + b + a*b")
    assert "the product alone" in message and "in R, a*b means a + b + a:b" in message and "the fit is the same" in message
    assert _warnings("y ~ 2*a") == []  # a number times a series is one series
    assert _warnings("y ~ a*b", ) and Equation("y ~ a*b").terms[0].label == "a*b"  # still a warning, not an error


def test_the_note_is_kept_with_the_fit_for_the_app_and_scripts():
    """The note is a FormulaWarning in a script and is kept in the fit's provenance, so the summary, the app's result
    window and reports say it too, with the warning filters as the user set them."""
    data = Dataset.example("sample_macro")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FormulaWarning)
        fit = Equation("c ~ y*i").fit(data)
        plain = Equation("c ~ y + i").fit(data)
    (kept,) = fit.provenance.warnings
    assert kept.startswith("FormulaWarning: y*i in 'c ~ y*i' is one regressor") and "y + i + y:i" in kept
    assert any("Warnings: FormulaWarning: y*i" in n for n in fit.summary().notes)
    assert plain.provenance.warnings == ()
    again = Equation("c ~ y*i").fit(data)  # every fit keeps it, not only the first
    assert again.provenance.warnings == fit.provenance.warnings


def test_a_sum_in_parentheses_warns():
    (message,) = _warnings("y ~ (a + b)")
    assert "one regressor, the sum, with one coefficient" in message
    assert _warnings("y ~ (1 - z)") == []  # a transformation of one series
    assert _warnings("y ~ dlog(x) + d(z) + pch(w)") == []  # expansions are grouped, but not written so


def test_a_state_dependent_projection_does_not_warn():
    from pymetrix import LocalProjection

    rng = np.random.default_rng(1)
    index = pd.period_range("2000Q1", periods=80, freq="Q", name="time")
    frame = pd.DataFrame({"y": np.exp(np.cumsum(rng.normal(0.005, 0.01, 80))), "g": np.exp(rng.normal(0, 0.1, 80)),
                          "z": (rng.random(80) > 0.5).astype(float)}, index=index)
    data = Dataset.from_frame(frame)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FormulaWarning)
        lp = LocalProjection(response="100*log(y)", shock="dlog(g)", horizons=1, lags=1, state="z").fit(data)
    fits = list(lp.fits.values()) if hasattr(lp.fits, "values") else list(lp.fits)
    assert fits and not any("FormulaWarning" in w for f in fits for w in f.provenance.warnings)


def test_minus_one_first():
    for text in ("y ~ -1 + a", "y ~ a - 1", "y ~ 0 + a"):
        equation = Equation(text)
        assert not equation.intercept and [t.label for t in equation.terms] == ["a"], text
    assert Equation("y ~ 1 + a").intercept


def test_numeric_levels_in_numeric_order():
    rng = np.random.default_rng(0)
    g = rng.choice([2, 9, 10], 200)
    x = rng.normal(size=200)
    frame = pd.DataFrame({"i": range(200), "y": x + 0.1 * g + rng.normal(size=200), "x": x, "g": g})
    fit = Equation("y ~ x + C(g)").fit(Dataset.from_frame(frame, entity="i"))
    assert list(fit.params.names) == ["const", "x", "C(g)[9]", "C(g)[10]"]  # 2 is the base, not 10
    text = frame.assign(g=frame["g"].map({2: "b", 9: "a", 10: "c"}))
    fit = Equation("y ~ x + C(g)").fit(Dataset.from_frame(text, entity="i"))
    assert list(fit.params.names) == ["const", "x", "C(g)[b]", "C(g)[c]"]  # text as before


@pytest.mark.parametrize(("text", "hint"), [
    ("x(-1)", "write x[-1]"), ("log(x(-2))", "write x[-2]"), ("L.x", "write x[-1]"), ("L2.x", "write x[-2]"),
    ("F.x", "write x[1]"), ("D.x", "write d(x)"), ("i.g", "write C(g)"), ("a:b", "write a*b"), ("c.a#c.b", "c.x is"),
    ("a#b", "write a*b"), ("I(x^2)", "write x^2 itself"), ("np.log(x)", "without np."),
])
def test_hints_for_other_packages_syntax(text, hint):
    with pytest.raises(ExpressionError, match=re.escape(hint)):
        parse_expression(text)


def test_the_help_topic():
    topic = hp.topic("coming-from-r-stata")
    assert topic.title == "Coming from R, Stata or statsmodels"
    assert "pymetrix:topic/coming-from-r-stata" in hp.home_markdown()
    rows = re.findall(r"^\| (.+?) \| (.+?) \|", topic.text, re.MULTILINE)
    ours = [span for _, cell in rows[2:] for span in re.findall(r"`([^`]+)`", cell)]
    for formula in ours:  # every pymetrix spelling in the table is read
        Equation(formula if "~" in formula else f"y ~ {formula}".replace("y ~ y ~", "y ~"))
    eviews = hp.topic("coming-from-eviews").text
    assert '@pch(y) is `"pch(y)/100"`' in eviews
