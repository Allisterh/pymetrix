# Coming from another package

pymetrix is meant to sit alongside the tools economists already use. These pages map what you know to pymetrix:
the familiar objects, the commands with their menu paths and Python calls, and the defaults that differ.

- **[Coming from EViews](pymetrix:topic/coming-from-eviews):** workfiles, series and groups, equations, VARs and
  models; EViews commands such as `genr`, `smpl` and `ls` with their pymetrix equivalents; and how to bring models
  across.
- **[Coming from MATLAB, IRIS and Dynare](pymetrix:topic/coming-from-iris):** databanks and model objects, Dynare
  `.mod` and IRIS `.model` files read directly, and the commands that correspond.
- **[Coming from R, Stata or statsmodels](pymetrix:topic/coming-from-r-stata):** formulas as R, patsy and Stata
  write them and as pymetrix does (lags, factor variables, interactions, `I()`, no constant), and the ones that look
  the same but read differently: `a*b` is the product alone, `(a + b)` one regressor.
- **[Building and estimating models](modelling-quickstart.md):** for Dynare and IRIS users, from equations to an
  estimated, forecasting model in one sitting.
- **[Defaults, and other packages' defaults](defaults.md):** where pymetrix's defaults differ from EViews and Stata,
  and the option that matches. Results that differ from another package's usually differ in a default.

In the app, **Find anything** (Ctrl+K) also takes EViews, IRIS and Dynare command names and finds pymetrix's
equivalent.

**Stata and R users:** the [defaults page](defaults.md) covers Stata's conventions too, and the
[How do I](how-do-i/README.md) pages show each task in the app and in code side by side.
