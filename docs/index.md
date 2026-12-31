---
summary: Applied macroeconometrics, from data to forecast report. Estimate, test, solve, forecast and report, from Python scripts, notebooks or a desktop app whose every step is Python you can rerun.
hide: [navigation, toc]
---

<!-- The documentation site's home page (https://docs.pymetrix.org). It uses Material for MkDocs' grid cards, buttons
     and icons (mkdocs.yml: attr_list, md_in_html, pymdownx.emoji), so GitHub shows it only roughly; the project's
     own front page is README.md, published as overview.md. scripts/build_docs_site.py fills in the gallery strip. -->

<div class="pmx-hero" markdown>

<div class="pmx-hero__text" markdown>

![PyMetrix logo](../src/pymetrix_app/icons/pymetrix.png){ .pmx-hero__logo width="88" height="88" }

# PyMetrix

<p class="pmx-hero__tagline">Applied macroeconometrics, from data to forecast report.</p>

Estimate equations, VARs and DSGE models, test them, solve and simulate, nowcast and run forecast rounds, then
export the report: from Python scripts, notebooks or a desktop app whose every step is Python you can read and
rerun. Open source, BSD-3-Clause.

```bash
pip install --pre pymetrix
```

[Get started](install.md){ .md-button .md-button--primary }
[:fontawesome-brands-windows: Download for Windows](https://github.com/GeoffHeenan/pymetrix/releases){ .md-button data-pmx-setup="windows" }
[:fontawesome-brands-apple: Install on a Mac](install.md#on-a-mac){ .md-button }
[How do I…](how-do-i/README.md){ .md-button }
[:fontawesome-brands-github: GitHub](https://github.com/GeoffHeenan/pymetrix){ .md-button }

</div>

<div class="pmx-hero__picture" markdown>

<!-- hero-picture -->

</div>

</div>

## Three ways in

<div class="grid cards pmx-tracks" markdown>

-   :material-school-outline:{ .lg .middle } **Teaching**

    ---

    A consumption function estimated and tested in Lecture 1, then a lab that turns the estimates into a model,
    solves it and asks what it says. Every dialog writes the Python, so students see both.

    [:octicons-arrow-right-24: Lecture 1](../examples/course/01_consumption.md) ·
    [Lab 2](../examples/course/02_lab.md) ·
    [Exercise packs](exercise-packs.md)

-   :material-language-python:{ .lg .middle } **Python library**

    ---

    The same economy from code: datasets and expressions, equations estimated several ways, results as plain
    objects, cross-checks against the libraries pymetrix wraps, and a new estimator added as a plugin.

    [:octicons-arrow-right-24: Lab 4](../examples/course/04_engine.ipynb) ·
    [Modelling quickstart](modelling-quickstart.md) ·
    [API reference](reference/reference.md)

-   :material-bank-outline:{ .lg .middle } **Policy**

    ---

    A quarterly forecast round: a VAR forecast with judgement, a structural scenario, rounds saved and compared,
    and the report written, each step on the record.

    [:octicons-arrow-right-24: Lab 3](../examples/course/03_forecast_round.md) ·
    [Run a forecast round](../src/pymetrix/howto/run-a-forecast-round.md)

</div>

## What's inside

<div class="grid cards pmx-tiles" markdown>

-   :material-function-variant: **Estimation and testing**

    Least squares to GMM and maximum likelihood, with diagnostics, robust errors and model selection.
    [Estimate and test an equation](../src/pymetrix/howto/estimate-and-test-an-equation.md)

-   :material-chart-bell-curve-cumulative: **VARs and identification**

    Bayesian and local-projection VARs; Cholesky, sign, zero, proxy and max-share identification, with bands.
    [Time series and VARs](features.md#time-series-and-macro)

-   :material-cogs: **DSGE models**

    IRIS and Dynare files, rational-expectations solution, Bayesian estimation with NUTS, DSGE-VARs and OccBin.
    [Estimating a linearised model](guide.md#estimating-a-linearised-model)

-   :material-radar: **Nowcasting**

    Dynamic factor models with blocks, bridges and MIDAS, data as known on a day, and the news between nowcasts.
    [Nowcast GDP](../src/pymetrix/howto/nowcast-gdp.md)

-   :material-file-chart-outline: **Forecast rounds and reports**

    Rounds with judgement and scenarios, backtests and forecast comparisons, reports to HTML, Word and Excel.
    [Make a report](../src/pymetrix/howto/make-a-report.md)

-   :material-account-group-outline: **Panels and microeconometrics**

    Fixed effects, dynamic panels, staggered difference-in-differences, double machine learning and logits.
    [Microeconometrics](features.md#microeconometrics)

-   :material-finance: **Finance plugin**

    GARCH and its multivariate kin, value at risk, yield curves, options, copulas and credit risk.
    [Finance](features.md#finance-plugin)

-   :material-translate: **EViews and R translation**

    Programs translated into readable pymetrix scripts, with a report on every line; EViews workfiles read.
    [Translate an EViews program](../src/pymetrix/howto/translate-an-eviews-program.md)

-   :material-account-multiple-outline: **Heterogeneous agents**

    Models whose households differ in income and wealth, such as Krusell-Smith, through sequence-jacobian.
    [The pymetrix-ha plugin](../packages/pymetrix-ha/README.md)

</div>

## Works with

<div class="grid cards" markdown>

-   :material-database-outline:{ .lg .middle } **TimeSeriesDesk**

    ---

    A database for an institution's economic series that keeps every release of each figure, used from Excel, a
    desktop console and PyMetrix. In development, not yet released.

    [:octicons-arrow-right-24: About TimeSeriesDesk](https://pymetrix.org/timeseriesdesk/) ·
    [How the tools fit together](https://pymetrix.org/#together)

-   :material-soccer:{ .lg .middle } **TotalMacro**

    ---

    A workspace where country teams bring a macroeconomic forecast, its scenarios, risks and review together, with
    PyMetrix running the models. In development, not yet released.

    [:octicons-arrow-right-24: About TotalMacro](https://pymetrix.org/totalmacro/)

</div>

## Drawn by pymetrix

<!-- gallery-strip -->

<div class="pmx-mission" markdown>

## A public good for economics

- **Free, for every seat.** No licence fees, under BSD-3-Clause: for ministries, central banks and statistics
  offices that cannot spend on licences.
- **For classrooms.** A course, exercise packs and case studies, and every dialog shows its Python.
- **A home for practitioners.** Models, plugins and course material to share; the community is being built.
- **Auditable, by people and AI.** Every step recorded and replayable, whether a person or an AI agent took it.

[:octicons-arrow-right-24: Why PyMetrix](why.md)

</div>

<div class="pmx-trust" markdown>

<div markdown>

:material-check-decagram-outline:{ .pmx-trust__icon }

**Checked against the references.** Estimators are compared with statsmodels, linearmodels, arch, Dynare, gretl,
published tables and hand calculations, test by test.
[The validation register](reference/validation-register.md)

</div>

<div markdown>

:material-replay:{ .pmx-trust__icon }

**Every step replayable.** Each dialog records the Python it runs; a project saves the data and the steps, and
rebuilds its results when it opens.
[How PyMetrix works](how-it-works.md)

</div>

</div>

New here? [The overview](../README.md) says what pymetrix is for and who makes it, and lists
[the plugins](../README.md#plugins) that add finance, EViews and R translation, seasonal adjustment, fiscal analysis and
more; [known gaps](known-gaps.md) says what is missing or rough. A way through these pages: [install](install.md), a
[How do I…](how-do-i/README.md) page or the [modelling quickstart](modelling-quickstart.md), the
[user guide](guide.md) and the help topics for an area, the [API reference](reference/reference.md)
to look a name up, and [contributing](../CONTRIBUTING.md) to take part.
