---
title: Lecture 1. Estimating a consumption function
course: Example course (pymetrix)
links: [least-squares, instrumental-variables, methods/OLS, methods/IV, commands/Equation, commands/Run test]
references:
  - Davidson, J., Hendry, D., Srba, F. and Yeo, S. (1978). Econometric modelling of the aggregate time-series relationship between consumers' expenditure and income. Economic Journal 88.
  - Granger, C. W. J. and Newbold, P. (1974). Spurious regressions in econometrics. Journal of Econometrics 2.
  - Haavelmo, T. (1947). Methods of measuring the marginal propensity to consume. Journal of the American Statistical Association 42.
  - Engle, R. F. and Granger, C. W. J. (1987). Co-integration and error correction. Econometrica 55.
---

# Lecture 1. Estimating a consumption function

These notes show how an instructor's material appears in the pymetrix help.
Every page this note links to (least squares, OLS, the Estimate equation and
Run test dialogs) lists it under **Course material**.

## The model

How much of an extra dollar of income do US households spend? A simple Keynesian consumption
function relates consumption to income; in logs, its slope is an elasticity:

    c ~ y

Load the US data (**File → Load example data**, `us_macro`; in code,
`Dataset.example("us_macro")`): FRED's series as published on 11 December 2026, quarterly
from 1960 to 2026Q3. Generate `c = log(pcecc96)` (real consumption) and `y = log(dspic96)`
(real disposable income) with **Data → Generate series**. In the **Estimate → Equation**
dialog, type the formula, choose **OLS** and end the sample in 2019Q4, before the pandemic's
income support. Then use **Test → Run test** for `breusch_godfrey` to check the residuals for
serial correlation. **File → Open demo project → Consumption function** has every step done.

The fit looks perfect (R-squared 0.999, an elasticity of 1.04), but its Durbin-Watson
statistic is 0.24 and Breusch and Godfrey's test rejects with a p-value of about 1e-39: two
trending series, not yet a consumption function (Granger and Newbold 1974).

## Exercise

1. Add lagged consumption, `c ~ y + c[-1]`. What happens to the coefficient on income? Turn
   the elasticities into marginal propensities to consume: multiply by the sample's mean ratio
   of consumption to income (0.885). The short run is the coefficient on `y` (about 0.07);
   the long run is that coefficient over one less the coefficient on `c[-1]` (about 0.90).
2. Under **Standard errors**, choose **HAC (Newey-West)** and re-run the same formula
   (in code, `method=OLS(cov="hac")`). Compare the standard errors and the point estimates
   separately: which change, and why?
3. Income depends on spending, so a shock to consumption moves income too, and OLS gives the
   income coefficient credit for it (Haavelmo 1947). Re-estimate by **IV**, with income
   endogenous and log real investment (`log(gpdic1)`, Haavelmo's exogenous spending) and
   last quarter's income as instruments. Which way does the income coefficient move, and why?
4. Fit an error-correction model with wealth, `d(c) ~ d(y) + d(w) + c[-1] + y[-1] + w[-1]`,
   with `w = log(tnwbshno/pcepi)` (real household net worth). The short-run elasticity is the
   coefficient on `d(y)`; the long-run one is minus the coefficient on `y[-1]` over the one on
   `c[-1]`. At the means, about 23 cents of an extra dollar are spent within the quarter and
   73 in the long run. Run the three tests on it: which does it pass?

The worked solution is in the [example notebook](01_consumption.ipynb).

These are aggregate data: the propensities are the average dollar's, not any one household's,
and households with little cash spend much more of an extra dollar than the average.

## Finding this in the help

Download the course folder. In **Help → Course material**, choose **Add folder…** and select
that folder; then press **F1** in **Estimate → Equation**. (Preparing a project for students?
Choose **Include in project** too, and the material travels inside the project file.) The help
page then lists this lecture under **Course material**, beside the pages on least squares and the OLS method, with links to the papers
behind them. **Help → Help contents** searches every page and every note. Once you have
estimated something, **File → Export → Script** shows the same steps as Python, which is the
code in the example notebook.
