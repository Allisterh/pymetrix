# PyMetrix

**Applied macroeconometrics in Python, from data to forecast report.** Estimate equations and systems, test
them, solve models, run scenarios, manage forecast rounds and export reports, from Python scripts, Jupyter
notebooks or a desktop app with guided forms. Every action becomes Python you can read and rerun.

> **Status: early pre-release.** Interfaces may still change. The documentation is at
> [docs.pymetrix.org](https://docs.pymetrix.org) and the source at
> [github.com/GeoffHeenan/pymetrix](https://github.com/GeoffHeenan/pymetrix) (BSD-3-Clause).

## Install

This is a pre-release, so pip installs it only when asked. It needs Python 3.11 or later.

```bash
pip install --pre pymetrix            # the core: estimation, tests, models, forecasting, projects
pip install --pre "pymetrix[all]"     # with the desktop app, panel and volatility models, report writers and the plugins
```

Then `pymetrix-gui` opens the desktop app. [Installing pymetrix](https://docs.pymetrix.org/install/) has the
details, and [How do I…](https://docs.pymetrix.org/how-do-i/) task pages take one task at a time, in the app and in
code.

## What it does

- **Data:** time series and panels with metadata, vintages and transformations; seasonal adjustment; filters.
- **Estimation:** least squares and IV, GMM, limited dependent variables, ARIMA and exponential smoothing,
  VARs and VECMs, Bayesian VARs, state-space and Markov-switching models, panel estimators, treatment effects.
- **Testing:** unit roots and cointegration, diagnostics, structural breaks, forecast comparison.
- **Models:** solve and estimate DSGE models, import Dynare `.mod` files, scenarios and optimal policy.
- **Forecasting:** forecast rounds with judgement, backtests in real time, combinations.
- **Reproducible projects:** every dialog records the call it runs; a project saves the data and the steps and
  rebuilds the results when opened, and each result records its sample, method and data vintage.

Wherever a mature library exists (statsmodels, linearmodels, arch, SciPy), pymetrix uses it, and its own code
is checked against libraries, published tables and hand formulas.

## Plugins

Separate packages on PyPI, all installed by `pymetrix[all]`, or one at a time (`pip install --pre pymetrix-finance`):

- **pymetrix-macro:** DSGE models: solution, OccBin, regimes, estimation, DSGE-VAR, optimal policy, Dynare and IRIS files.
- **pymetrix-finance:** value at risk, multivariate GARCH, copulas, portfolios, options, yield curves, credit risk.
- **pymetrix-seasonal:** X-13ARIMA-SEATS and TRAMO-SEATS.
- **pymetrix-eviews:** EViews workfiles and programs translated into pymetrix scripts.
- **pymetrix-fiscal:** debt sustainability analysis and cyclically adjusted balances.
- **pymetrix-labbook:** a research lab book, an append-only record of the work, checked by replay.
- **pymetrix-guide:** guided case studies and walkthroughs in the app.
- **pymetrix-assistant:** an AI assistant panel in the app, or the open session served to your own assistant.

[The API pages](https://docs.pymetrix.org/api/) have a page for each.

## Citing

If you use pymetrix in published work, please cite the version you used; the repository's `CITATION.cff` has the
details ([github.com/GeoffHeenan/pymetrix](https://github.com/GeoffHeenan/pymetrix), **Cite this repository**).

## Licence

BSD-3-Clause. The name PyMetrix™ and the PyMetrix logo are trademarks, not covered by the licence: see
TRADEMARKS.md in the repository for how they may be used. The bundled example datasets from elsewhere are listed with their sources and licences in
`THIRD-PARTY-NOTICES.md`, included in the package.
