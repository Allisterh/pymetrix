"""R expressions translated (``pymetrix_r.expressions``), line by line: each construct's pymetrix expression, and,
where R and pymetrix could differ, the values the translation gives against R's semantics computed with pandas
(R's operator precedence, grouped ``mutate``); what has no equivalent is left out with its reason."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.translation import LEFT, NOTE, TRANSLATED
from pymetrix.translation.testing import assert_rows_cover
from pymetrix_r import translate_r

FIXTURES = Path(__file__).parent / "fixtures"
DATA = {name: str(FIXTURES / name) for name in ("wages.csv", "firms.csv", "macro.csv")}
HEAD = 'library(dplyr)\nd <- read.csv("wages.csv")\n'


def last(line: str):
    t = translate_r(HEAD + line + "\n", DATA)
    assert_rows_cover(t)
    return list(t.report)[-1]


@pytest.mark.parametrize("line, python", [
    ("d$z <- -educ^2", 'd = d.with_series(z="-educ^2")'),
    ("d$z <- !female", 'd = d.with_series(z="not(female)")'),
    ("d$z <- log1p(educ - 1)", 'd = d.with_series(z="log(1 + educ - 1)")'),
    ("d$z <- log2(wage)", 'd = d.with_series(z="log(wage)/log(2)")'),
    ("d$z <- log(wage, 10)", 'd = d.with_series(z="log(wage)/log(10)")'),
    ("d$z <- round(wage, digits = 1)", 'd = d.with_series(z="round(wage, 1)")'),
    ("d$z <- c(NA, diff(wage, lag = 2))", 'd = d.with_series(z="d(wage, 1, 2)")'),
    ("d$z <- c(NA, diff(wage))", 'd = d.with_series(z="d(wage)")'),
    ("d$z <- lead(wage, n = 2)", 'd = d.with_series(z="wage[+2]")'),
    ("d$z <- as.integer(educ > 12)", 'd = d.with_series(z="educ > 12")'),
    ("d$z <- 1e-3 * wage + 0x10 + 2L", 'd = d.with_series(z="0.001 * wage + 16 + 2")'),
    ("d$z <- ifelse(educ > 12 & female == 1, TRUE, FALSE)", 'd = d.with_series(z="iif((educ > 12) and (female == 1), 1, 0)")'),
    ("d$z <- case_when(educ < 12 ~ 1)", 'd = d.with_series(z="iif(educ < 12, 1, na)")'),
    ("d$z <- scale(wage)", 'd = d.with_series(z="(wage - mean(wage))/sd(wage)")'),
    ("d2 <- d %>% group_by(region) %>% mutate(z = scale(wage))",
     'd2 = d.with_series(z="(wage - mean(wage, by=region))/sd(wage, by=region)")'),
    ("d2 <- d %>% group_by(region) %>% mutate(z = n())", 'd2 = d.with_series(z="count(1, by=region)")'),
    ("d2 <- d %>% group_by(region) %>% mutate(z = sd(wage, na.rm = TRUE))", 'd2 = d.with_series(z="sd(wage, by=region)")'),
    ("d2 <- filter(d, !is.na(wage), educ != 12 | female == 1)",
     'd2 = d.with_sample(Sample(where="((wage == wage)) and ((educ != 12) or (female == 1))"))'),
    ("d2 <- filter(d, is.na(wage))", 'd2 = d.with_sample(Sample(where="(wage != wage)"))'),
    ("d2 <- filter(d, !(educ > 12))", 'd2 = d.with_sample(Sample(where="not ((educ > 12))"))'),
    ("d2 <- filter(d, educ^2 > 150, log(wage) > 1)", 'd2 = d.with_sample(Sample(where="(educ**2 > 150) and (log(wage) > 1)"))'),
    ("d2 <- filter(d, region == 'north', female == TRUE)",
     "d2 = d.with_sample(Sample(where=\"(region == 'north') and (female == True)\"))"),
    ("d2 <- filter(d, educ %in% 12)", 'd2 = d.with_sample(Sample(where="educ in [12]"))'),
])
def test_expressions(line, python):
    row = last(line)
    assert row.status in (TRANSLATED, NOTE), row.reason
    assert row.python.split("\n")[0] == python


@pytest.mark.parametrize("line, words", [
    ("d$z <- 2i * educ", "2i: complex numbers are not in pymetrix's expressions"),
    ("d2 <- d %>% group_by(region) %>% mutate(z = cumsum(educ))", "cumsum() within groups is not translated"),
    ("d2 <- d %>% group_by(region, female) %>% mutate(z = scale(wage))", "by more than one column"),
    ("d2 <- d %>% group_by(region, female) %>% mutate(z = mean(wage))", "by more than one column"),
    ("d$z <- wage %% 2", "%% (the remainder)"),
    ("d$z <- educ %/% 2", "the operator %/% is not translated"),
    ("d$z <- educ %in% c(1, 2)", "%in% is translated in row conditions"),
    ("d2 <- filter(d, educ %in% other)", "%in% takes the values written out"),
    ("d$z <- 'a'", "text in a formula"),
    ("d$z <- Inf", "Inf in a formula"),
    ("d$z <- NULL + 1", "NULL in a formula"),
    ("d2 <- filter(d, wage == NA)", "use is.na(x)"),
    ("d2 <- filter(d, cumsum(wage) > 1)", "cumsum() in a row condition is not translated"),
    ("d$z <- lag(wage, k)", "n must be a number"),
    ("d$z <- lag(wage, default = 0)", "default= or order_by="),
    ("d$z <- lag(log(wage))", "lag() of an expression is not translated"),
    ("d$z <- mean(wage, trim = 0.1)", "mean() with trim is not translated"),
    ("d$z <- rnorm(10)", "random draws"),
    ("d$z <- factor(region)", "translated as a term of a model formula"),
    ("d$z <- case_when()", "case_when() with no cases"),
    ("d$z <- case_when(educ)", "condition ~ value"),
    ("d$z <- other$wage", "a column of another data frame"),
    ("d$z <- foo(wage)", "the function foo() is not translated"),
])
def test_what_has_no_equivalent_says_why(line, words):
    row = last(line)
    assert row.status == LEFT, (row.status, row.python)
    assert words in row.reason


def test_lag_without_dplyr_is_stats_lag():
    t = translate_r('d <- read.csv("wages.csv")\nd$z <- lag(wage)\n', DATA)
    row = list(t.report)[-1]
    assert row.status == LEFT and "stats::lag" in row.reason


@pytest.fixture(scope="module")
def wages():
    frame = pd.read_csv(FIXTURES / "wages.csv")
    return frame, Dataset.from_frame(frame, entity="id")


def _expression(line: str) -> str:
    python = last(line).python.split("\n")[0]
    return python.split('="', 1)[1].rsplit('")', 1)[0]


@pytest.mark.parametrize("line, r", [
    ("d$z <- -educ^2", lambda f: -(f.educ ** 2)),  # R: unary minus binds less tightly than ^
    ("d$z <- 2^educ^0.5", lambda f: 2 ** (f.educ ** 0.5)),  # and ^ groups to the right
    ("d$z <- educ - (exper - 1) / 2", lambda f: f.educ - (f.exper - 1) / 2),
    ("d$z <- !female", lambda f: (f.female == 0).astype(float)),
    ("d$z <- log(wage, base = 10)", lambda f: np.log10(f.wage)),
    ("d2 <- d %>% group_by(region) %>% mutate(z = scale(wage))",
     lambda f: f.groupby("region").wage.transform(lambda s: (s - s.mean()) / s.std())),
    ("d2 <- d %>% group_by(region) %>% mutate(z = mean(wage, na.rm = TRUE))",
     lambda f: f.groupby("region").wage.transform("mean")),
])
def test_values_follow_r(wages, line, r):
    frame, data = wages
    got = data.eval(_expression(line)).to_numpy(float)
    want = r(frame).to_numpy(float)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14, equal_nan=True)


# Model formulas: R's formula operators are not arithmetic. ^, / and * between terms, and brackets around terms, cross
# or nest them; pymetrix's expressions would read them as a power, a ratio or a product, a different model.

@pytest.mark.parametrize("formula, words", [
    ("wage ~ (educ + exper)^2", "^ crosses terms"),
    ("wage ~ educ^2", "x^2 is x"),
    ("wage ~ educ/female", "/ nests terms"),
    ("wage ~ educ*exper*female", "* crosses every term"),
    ("wage ~ (educ + exper)*female", "brackets group terms"),
    ("wage ~ female:(educ + exper)", "brackets group terms"),
    ("wage ~ educ + -exper", "a term taken out"),
])
def test_formula_operators_are_not_read_as_arithmetic(formula, words):
    row = last(f"m <- lm({formula}, data = d)")
    assert row.status == LEFT and words in row.reason, (row.status, row.python)


@pytest.mark.parametrize("formula, python", [
    ("wage ~ I(educ^2) + I((educ + exper)^2)", "wage ~ educ^2 + (educ + exper)^2"),  # I(): arithmetic
    ("log(wage/2) ~ log(educ*exper) + exp(educ/10)", "log(wage / 2) ~ log(educ * exper) + exp(educ / 10)"),  # inside functions
    ("wage ~ educ:exper:female", "wage ~ educ*exper*female"),
    ("wage ~ educ*female", "wage ~ educ + female + educ*female"),
    ("wage ~ (educ)", "wage ~ (educ)"),
    ("wage ~ -1 + educ", "wage ~ educ - 1"),  # a leading -1 takes the intercept out, as educ - 1 does
    ("wage ~ -1 + educ + exper", "wage ~ educ + exper - 1"),
    ("wage ~ educ + -1", "wage ~ educ - 1"),
    ("wage ~ +educ", "wage ~ educ"),
])
def test_formulas_translated(formula, python):
    row = last(f"m <- lm({formula}, data = d)")
    assert row.status in (TRANSLATED, NOTE), row.reason
    assert row.python.split("\n")[0] == f'm = Equation("{python}").fit(d)'


def test_crossed_terms_fit_r_s_model(wages):
    frame, data = wages
    from pymetrix import Equation

    fit = Equation(_expression_of_fit("m <- lm(wage ~ educ*female, data = d)")).fit(data)
    f = frame.dropna(subset=["wage", "educ", "female"])
    X = np.column_stack([np.ones(len(f)), f.educ, f.female, f.educ * f.female])  # R: educ + female + educ:female
    np.testing.assert_allclose(fit.params.values, np.linalg.lstsq(X, f.wage, rcond=None)[0], rtol=1e-10)


def test_a_leading_minus_one_fits_without_an_intercept(wages):
    """lm(wage ~ -1 + educ): R's model through the origin, not a regressor named -1 beside a constant."""
    frame, data = wages
    from pymetrix import Equation

    fit = Equation(_expression_of_fit("m <- lm(wage ~ -1 + educ, data = d)")).fit(data)
    f = frame.dropna(subset=["wage", "educ"])
    assert list(fit.params.names) == ["educ"]
    np.testing.assert_allclose(fit.params.values, [f.educ @ f.wage / (f.educ @ f.educ)], rtol=1e-10)


def _expression_of_fit(line: str) -> str:
    return last(line).python.split('Equation("', 1)[1].split('")', 1)[0]
