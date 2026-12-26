# Changelog

## Unreleased

**Results that change:** Johansen tests with no lagged differences (`johansen(..., lags=0)`, `Dataset.johansen`, the
Johansen dialog with lags 0, and a VECM with `lags=0` whose rank is chosen by `"trace"` or `"maxeig"`) now take the
levels lagged once, as Johansen's test does; their statistics, and possibly the rank chosen, change (Fixed, below).
Lags of 1 or more give the same results as before.

### Added

- **Model plans and structured solver failures** (issue #22). `model.plan(data, span, scenario=..., solver=...)`
  returns a `ModelPlan` without solving or changing anything: by period (`plan.periods`) and by spell
  (`plan.changes`), the equation each hold or fix replaces, the free instrument, and the period the original equation
  resumes; `plan.issues` are what would make the solve fail that can be found first (missing inputs by variable and
  period, holds no instrument enters, Gauss-Seidel given holds, leads with a period-by-period solver or beyond the data
  with `terminal="data"`), and `plan.determinacy` the Blanchard-Kahn counts of a first-order solution. A
  `ModelError` now has a stable `code` and `details` (`pymetrix.errors.MODEL_ERROR_CODES`): determinacy failures
  carry the stable and predetermined counts, missing inputs and infeasible holds the variable and period, solver
  failures the period, iterations, residual, worst equation and solver. A held target the instrument cannot reach
  fails as `infeasible_hold`; a solver that cannot hold (Gauss-Seidel), a hold no instrument enters, and leads beyond
  the data with `terminal="data"` are refused before solving instead of part-way. `Solution.status` (and
  `PanelSolution.status`) is `converged`, `solved` (a first-order solution, which passed the Blanchard-Kahn check and
  has no iterations: its convergence table, which it did not have before, says `solved` in each period), `failed` or
  `unknown` (no convergence table, as for a solution saved before it was recorded: never success).

**Changed:** `Solution.convergence` has the same columns whatever the solver: `iterations`, `residual`, `equation`
(the worst), `converged`, then `status`, `solver` and `fallback`, always; options add `test` and `jacobians` (and
`blocks`, `recursive`) after them, where `solver` was among the options' columns before. The values of the columns
that were there are unchanged. `pymetrix.models.model.standard_convergence` gives a table saved before this the
standard columns, with what it does not say as `unknown` or NA.

- **A replication gallery** ([replications](docs/replications.md)): eleven published results reproduced end to end, each
- **Surveillance heatmap tables ruled between their groups.** The heatmap's tables (Normalised and Latest) carry the
  chart's lines between the groups of indicators and above the composite (`Table.separators`, kept when the result is
  saved), and Word, Excel and HTML reports draw them as a line above each group's first row. Without groups, the chart
  and its tables now also draw a line above the composite, which sat straight under the indicators. Only the pictures
  and report tables change; no number does. The app's window still shows its tables without colours or lines
  (docs/known-gaps.md).
- **Hit tests of an at-risk backtest in the app.** `Backtest.quantile_hits(variables=None, quantiles=None, lags=4)`
  tests the quantiles an at-risk backtest keeps, by variable, horizon and quantile: the hits (outturns below a
  quantile at or below the median, above one above it, whose tail has probability 1 - q), Kupiec's proportion-of-
  failures test and Engle and Manganelli's dynamic quantile test, as `pymetrix.stats.kupiec` and `dynamic_quantile`
  compute them. The at-risk backtest's window has a **Hit tests** tab, and **Forecast → Evaluate → Quantile hit
  tests…** chooses the quantiles and lags, recorded as `hit_tests = atrisk_backtest.quantile_hits(quantiles=[0.05],
  lags=1)`; the At risk help says how to read them. They were functions only (docs/known-gaps.md). No result changes.
- **A backtest scored against a chosen release.** `backtest(..., vintages=..., outcomes=)` takes the release each
  forecast is scored against, as `ForecastStore.scores` does: `"first"` (each period's first release, from the
  origins' vintages in order), `"latest"` (the data, as before) or a fixed maturity `k` (its k-th release). A target
  whose chosen release is not in the vintages (one after the last origin, or not yet released k times) is not scored
  and is listed as such in the provenance's dropped rows, never scored against a later release; `outcomes=` without
  `vintages=` is refused. The Backtest dialog gets **Score against** and **Release number** under Advanced settings,
  as the nowcast backtest has. By default nothing changes.
- **A replication gallery** ([replications](docs/replications.md)): ten published results reproduced end to end, each

  a notebook in `examples/replications/` that prints the published value beside pymetrix's, and a test that pins the
  numbers offline (`tests/test_replication_*.py`, rows in the validation register): Hamilton's (1989)
  Markov-switching GNP model, Durbin and Koopman's Nile local level model, the Fed's Gürkaynak-Sack-Wright Treasury
  yield curve, the Fed's 2018 Taylor-type policy-rule prescriptions, Card's (1995) college-proximity IV, Zellner's
  (1962) SUR, Johansen and Juselius's (1990) Danish money demand, the IMF QNA Manual's benchmarking examples and
  Smets and Wouters (2007) against Dynare, and, in part, Haldane and McMahon's (2018) readability grades and survey
  regressions on central bank communication (pymetrix-text's `complexity`, OLS on the Bank of England's Inflation
  Attitudes Survey), and Hansen, McMahon and Prat's (2018) difference regressions on how FOMC members spoke once
  the transcripts were to be published (`FixedEffects` with Driscoll-Kraay errors, on counts rebuilt from the
  Fed's 1989-1997 transcripts). Documented differences: the Fed's 2017Q3 balanced-approach prescription (0.022, a
  data vintage), and Haldane and McMahon's, whose paper does not give its readability tool or text, knowledge index or samples:
  each grade is within a quarter of a grade under one of two sets of counters, and Table 1's coefficients have the
  published signs, two of them within 0.003; and Hansen, McMahon and Prat's, whose counts were never released: the
  rebuilt sample is the paper's (19 members, 919 member-meetings against 920), six of the eight transparency
  coefficients and all eight on the PhD control have the published signs, and the effects on words are about twice
  the paper's.
- **Fixed effects with Driscoll-Kraay standard errors.** `FixedEffects` (linearmodels' PanelOLS, in the
  `[panel]` extra) estimates entity fixed effects, and time effects with `time_effects=True`. Its `cov="hac"` with
  `hac_lags` periods is Driscoll and Kraay's (1998) covariance, robust to correlation across entities and over time;
  clustering by entity, time or both is also offered. The coefficients equal those of OLS with `fe()` terms; the
  standard errors match R's sandwich `vcovPL` and linearmodels.
- **Johansen tests with centred seasonal dummies and a restricted constant.** `johansen(..., seasons=4,
  first_season=0, restricted_constant=True)` (and `Dataset.johansen`) include centred seasonal dummies and put the
  constant inside the cointegrating relations (case 2), with Osterwald-Lenum's (1992) Table 1* critical values for
  that case (up to 11 variables). `VECM(..., rank_test_terms=True)` chooses the rank with the model's seasonal dummies
  and, for `deterministic="ci"`, the restricted constant in the test. The Johansen dialog gets a "restricted
  constant" choice and the seasonal fields; the VECM dialog a checkbox. pymetrix computes these statistics itself;
  they match R urca's `ca.jo` and, without the options, statsmodels' `coint_johansen`. The defaults, and their
  results, are unchanged (statsmodels computes them as before; `VECM(deterministic="ci")` still tests the rank with
  an unrestricted constant unless `rank_test_terms=True`).
- **Fiscal-year labels and the year a plain fiscal year is named by.** A time column of fiscal years written as
  `2022-23`, `2022/23`, `2022/2023` or `FY2022/23` is read at a fiscal frequency (`Y-JUN`, `Y-MAR`, `Y-SEP`) as the
  years it names; before, such labels were refused (or, for `2000-01, 2001-02...`, read as January and February at
  `Y-JUN`, a year early). `Dataset.read`, `read_csv`, `read_excel`, `Dataset.from_frame`
  and `to_periods` take `fiscal_label="start"` for files that name a fiscal year by the calendar year it starts in, as
  the IMF's databases do for years ending by June; the default, `"end"` (pandas' naming), is unchanged. File → Load
  data… gets Fiscal years named by, and offers April-March (`Y-MAR`) and October-September (`Y-SEP`) years beside
  July-June, as do File → New dataset… and Convert frequency. Labels at calendar years (`Y`) are refused with the
  fiscal frequencies named; a label whose years are not consecutive (`2022-24`) is refused with an example. A
  chain-linking reference year may now also be written `FY2020/21`.

- **LDA partitions and published at-risk results rebuilt from live data (growth at risk, phase 7).**
  `partitions(data, groups, method="lda", outcome="gdp")` builds each financial conditions index as the group's first
  linear discriminant between low-growth periods and the rest, as the IMF's growth-at-risk tool does: low when the
  outcome's annualized growth over the next `horizon` periods (4) is below its `cutoff` quantile (0.3), each country's
  own on a panel. `Partitions.classes` gives each group's threshold and class sizes, and the dialog (Estimate → Factors
  → Financial conditions indices…) gains Method, Outcome, Horizon and Cutoff, with Separation and Classes tabs. The
  weekly live-providers workflow gains a replications group, which rebuilds Adrian, Boyarchenko and Giannone's growth
  at risk and López-Salido and Loria's inflation at risk from FRED and the Federal Reserve Board's data and checks
  the papers' findings (docs/validation.md records a run).
- **At-risk benchmarks and Bayesian quantile regression (growth at risk, phase 6).** `AtRisk.benchmark(data, origins,
  kind=)` backtests a benchmark on the model's target, predictors and horizons: `"garch"`, a location-scale regression
  with skewed-t GARCH errors whose predictive distribution is simulated, or `"bvar-sv"`, a BVAR with stochastic
  volatility re-estimated at each origin. `FittedBVARSV` gains `predictive_draws` (paths with the volatilities carried
  on along their random walks) and `predictive`, and `BVARSV` a `backtest`. Forecasts from draws are kept as
  `pymetrix.stats.predictive.Empirical`. `Backtest.losses` and `compare` take `loss="quantile"` (the tick loss of the
  `tau` quantile), the test of an at-risk forecast's tail. `BayesQuantile` is Bayesian quantile regression
  (asymmetric Laplace, Kozumi and Kobayashi's Gibbs sampler, bayesQR's prior), a method of any linear equation, and
  `at_risk(..., bayes=True)` uses it, with bands from the posterior. Dialogs: Estimate → VARs and local projections →
  At-risk benchmark…; Bayesian quantile regressions under Advanced in At risk….
- **At-risk scenarios (growth at risk, phase 5).** `AtRisk.scenario(shift=, scale=, set=)` holds the quantile
  regressions' coefficients, moves the conditions at one period (an addition, the IMF tool's X(1 + s), or a value or
  another model's path) and fits the distribution again, returning a `ScenarioDensity`: the measures by horizon, the
  same less the baseline, the probability below a threshold and the two densities. `covariance=` and `draws=` add
  correlated shocks, pooled as a mixture of the draws' distributions (`pymetrix.stats.predictive.Mixture`, with
  `Predictive`'s methods). `AtRisk.scenarios` runs several into a `ScenarioSet` compared with a baseline, which gains
  the scenarios' distributions (`densities`, `plot_densities`) and Densities tabs. Dialog: Estimate → VARs and local
  projections → At-risk scenarios… (Next ▸ from an at-risk result), the scenarios typed as `tight: nfci + 1; imf:
  nfci * 1.5`. The task page *Build a financial conditions index* gains a stress scenario.
- **Financial conditions indices (growth at risk, phase 4).** `partitions(data, {"price_of_risk": [...], "leverage":
  [...]}, sign={...})` makes one index per group of indicators, its first principal component, as the IMF's
  growth-at-risk methodology builds its partitions: series that start late or end early are filled by the EM algorithm
  for principal components (Stock and Watson; statsmodels' `PCA(missing="fill-em")`, which the tests match), each index
  is signed by a named series, and on a panel each country's indices come from its own data. `global_index` takes the
  first component of one series across a panel's countries (the IMF's Global FCI). `AtRisk.contributions` and
  `plot_contributions` split a tail quantile into each regressor's part, and the at-risk window gains Contributions
  tabs. Dialogs: Estimate → Factors → Financial conditions indices… and Global index…; Data → Add results to dataset…
  takes the indices. A help topic and a task page (*Build a financial conditions index and see what moves growth at
  risk*, with an NFCI-style dynamic factor index) use two new simulated example datasets, `fci_panel` and
  `fci_monthly`.
- **Projects keep the vintages a step read.** A project now saves the vintage table each Vintages from ALFRED… step
  (`read_vintages`, and the `philly://`, `ecb-rtd://`, `oecd-rev://`, `bbk-rt://`, `ons-rt://`, `boc-rt://` and
  `statcan-rt://` readers) read, as it read it (`vintages/<sha>.json`, every value exact, with its source and retrieval
  time; never an API key), and opening restores it rather than asking the database again. A project with a revision
  analysis or a real-time backtest now opens offline, and gives the same results after the database has published
  new vintages or revised old ones. **File → Refresh data…** (`session.refresh`) lists vintage reads and reads the
  database again for the latest vintages. **File > Export > Script with its inputs...** writes the same copy beside
  the script (`inputs/vintages/<name>.json`, checked by its SHA-256) and the step reads it with the new
  `VintageTable.read` (`VintageTable.write` writes one), so the exported script runs offline and gives the project's
  numbers. Projects saved before keep no copy and read the database on opening, as before.
- **Compile → Write SDMX…** (pymetrix-official-stats, with its `[sdmx]` extra): a compiled price index, or a dataset
  with a column per code, written as SDMX-CSV 1.0 or 2.0 or SDMX-ML 2.1 or 3.0 for transmission, from a dialog. It
  takes the office's own structure message (the data structure and its code lists; nothing is made up), the
  dimension the table's codes belong to, the other dimensions' fixed values and any codes to recode, and checks the
  data against the structure first (codes, mandatory values, numbers, periods against the frequency, duplicate keys):
  each problem is listed and nothing is written until it is fixed. The step is recorded as `write_sdmx_file(...)`,
  and a saved project keeps it without writing the file on opening, as other exports. Without pysdmx installed, the
  dialog says how to get the extra. `write_sdmx_file(...)` typed as code is held on opening too (with extension API
  1.23).
- **Extension API 1.23: `register_writing_call`.** A plugin says which of its recorded calls write a file
  (`register_writing_call("prefix:name", "path")`, the argument naming the file, or `"$receiver"`), and a step making
  one, typed as code or nested in another call, is then held when a project opens and run to the file it names or
  another, as the core's own exports are. Until now only the core's calls (`figure.save`, a forecast store's
  `save`) were held this way; a plugin's dialog could mark its own step, but its call typed as code ran on opening.


### Fixed

- **A data read that fails is no longer kept in History.** A Load data or Load from connector step (or a recorded
  `Dataset.read`) that failed, such as a FRED download refused, stayed in History as a failed step, though it made
  nothing and would only fail again. It is now left out, its message says "Nothing was added to History: a read that
  fails is not kept as a step", and Undo and Redo are as they were. Other failed steps, typed code included, stay in
  History as failed, and a read that fails while a project opens or recalculates is recorded as before. No result
  changes.
- **Density calibration steps no longer write `interval=[0.0, 1.0]`.** The Density calibration tests dialog
  recorded the whole unit interval, the default, as `interval=[0.0, 1.0]` in its Python
  (`cal = bt.density_calibration(interval=[0.0, 1.0], draws=999)`). A recorded argument given as a list is now left
  out when it equals a tuple default, as any other default is, so the line reads `cal = bt.density_calibration()`;
  a tail is still written (`interval=[0.0, 0.25]`). Only the Python shown changes; the results do not.
- **Johansen tests with no lagged differences used the current levels (results change).** With `lags=0`,
  statsmodels' `coint_johansen` (`k_ar_diff=0`) regresses the differences on the levels at t rather than t - 1, so
  `johansen(..., lags=0)`, `Dataset.johansen(..., lags=0)`, the Johansen dialog with lags 0 and the rank selection of
  `VECM(..., lags=0, rank="trace" or "maxeig")` gave statistics that are not Johansen's. pymetrix now computes that
  case itself, with Y(t-1); the statistics agree with a hand computation from Johansen (1988) and with the
  likelihoods of statsmodels' VECM at each rank. On the Danish money data with a constant, the trace statistic for
  r0 = 0 is 54.80 where it was 54.86, and for r0 = 1 25.02 where it was 27.17. Projects and recorded steps with such
  a test replay with the corrected statistics (and a VECM's rank can change with them). Lags of 1 or more are
  unchanged and still computed by statsmodels.
- The Markov-switching summary called the AR lags switching when statsmodels' `switching_ar` was turned off
  (`backend_options={"model.switching_ar": False}`); it now says "4 AR lags". No numbers change.

### Plugins

- **pymetrix-official-stats is in `[all]`.** Its 0.1.0a2, which needs pymetrix 0.1.0a31, is on PyPI, so
  `pip install "pymetrix[all]"` now installs it.

## 0.1.0a31: at risk, a race of learners, temporal disaggregation with constraints, vintages and more data (22 December 2026)

A release of analysis and data. The main changes, each detailed in its section below:

- **At risk:** growth, inflation and unemployment at risk (`at_risk`, which replaces `growth_at_risk`), on a panel
  too, with a fitted predictive distribution (`Predictive`), density calibration tests and tail-weighted scores, and
  the Kupiec and dynamic quantile tests in `pymetrix.stats`.
- **Forecasting and machine learning:** a horse race of learners and forecasting models, ranked by forecast densities
  if asked, with tuning, block bootstrap and IMFNow's held-out blocks; anchored and guarded forecast combinations
  that use only outcomes already published; expanding-window conformal intervals; BART and partial least squares.
- **Temporal disaggregation and reconciliation:** linear identities among series reconciled together, with bounds,
  covariances and large problems solved sparsely; intervals and simulated paths; penalised and sparse methods for many
  indicators; averaging and pseudo-real-time checks; state-space and joint disaggregation. The experimental
  pymetrix-mixedfreq plugin (not yet on PyPI) adds mixed-frequency BVARs beyond months and quarters, an annual-target
  DFM and a multi-country BVAR.
- **Data:** vintages from six real-time databases (Bundesbank, ECB, OECD, ONS, Bank of Canada, Statistics Canada);
  rates and markets (six connectors) and three emerging-market central banks in Get data; SDMX output from the
  official-statistics plugin.
- **The numbers behind the charts:** `plot_data` gives every principal chart's series, unrounded, without drawing it.
- **For integration:** `pymetrix.capabilities()` and `pymetrix.inspect_project(path)`.
- **A setup for Windows** for people without Python.
- **Plugins:** pymetrix-eviews 0.1.0a6, pymetrix-finance 0.1.0a7, pymetrix-fiscal 0.1.0a4 and
  pymetrix-official-stats 0.1.0a2, each needing pymetrix 0.1.0a31.

**Results that change:** `growth_at_risk` is gone (Removed, below); `at_risk(data, outcome, regressors, ...)` gives
the same quantile regressions and the same skewed-t fit by default, but the skewed t's quantiles, distribution function
and expected shortfall are now computed more accurately (to about 1e-8 of the scale against R's sn, from a finer grid
with a Newton step), so heavy-tailed fits move: at the 1% and 99% quantiles by up to about 11% of the scale at 2 degrees
of freedom (the fit's lower bound; -9.92 where 0.1.0a30 gave -9.81 with shape -10), 2.5% at 2.3 and under 1% from 2.5,
and at the 5% quantile by under 1% of the scale; and periods whose fit stuck where the previous period's ended get new
skewed-t parameters, tail measures and term structures. Quantile nowcasts (`nowcast_quantiles`) use the same code; the
how-to's numbers are unchanged. Combined nowcasts (`combine_forecasts` of nowcast backtests) no longer use outcomes not
yet published, so their weights, anchor weights and guards change. Diebold-Mariano on a nowcast backtest uses h − 1
lags for nowcasts h quarters ahead (it used none), which changes its statistics and p-values for forecasts made before
the target quarter. `TemporalDisaggregation(method="chow-lin-minrss")` and `method="litterman-minrss"` choose rho by a
different criterion, so their rho, coefficients and series change; soft constraints with these two methods are refused
unless rho is fixed. Temporal disaggregation takes its conversion from the low-frequency series' measure when
`conversion=` is not given (a stock's last period, a rate's or index's average; flows and series with no measure are
still summed): a script written by 0.1.0a30's dialog left `conversion` out when it was "sum", so run on a stock or a
rate it now gives a different series; add `conversion="sum"` to keep the old one (saved projects replay with it).
`reconcile` refuses chain-linked volumes, and a disaggregation formula with `seasonal()`, `C()` or `fe()`, which those
terms were silently dropped from, is refused with the reason. `params.interval()` of a MIDAS regression uses Student's
t on its residual degrees of freedom, as its summary's p-values (it used the normal), and the quantile-process plot's
bands use each fit's t interval. Translated EViews programs (pymetrix-eviews) give NA where a series' divisor is 0, as
EViews does (`series q = x/(x > 3)`; inf or NaN before), run `for` loops over numbers that are not whole as EViews does
(they were left out, or refused when the program ran if a bound known only then was not whole), and leave the loop's
variable where EViews leaves it (one step past the end: `!i` is 4 after `for !i = 1 to 3`, where it was 3).
Breusch-Godfrey without a constant (the uncentred R-squared, `dc ~ dy - 1` on `sample_macro` with 4 lags 22.92, where
0.1.0a29 gave 20.97) and least squares' t intervals are as in 0.1.0a30, now checked against outside references. Each
entry that changes results says so ("results change"). See Removed, Changed and Fixed.

### Added

- **The numbers behind the charts (`plot_data`, `PlotData`).** Every principal chart can be rebuilt from its numbers,
  unrounded, without drawing it or reading a formatted table: `result.plot_data(kind, **options)` calls the result's
  own plot method and reads the series off the figure it returns, so the numbers are the renderer's, with no second
  calculation. A `PlotData` holds `data` (every series drawn, side by side, in date order; a heat map as its table),
  `series` (each column's panel, layer, legend label, role, band coverage, quantile level, units and
  transformation), `marks` (zero lines, thresholds, where a forecast starts), `forecast_start`, `missing`, `rows`
  (a heat map's rows: series, group average or composite, flipped or not), the result's provenance, and `to_frame()`
  in long form. For the surveillance heat map (`"heatmap"`, `"latest"`, `"dendrogram"`), the fan chart and a
  stochastic simulation's fan (`"fan"`), at risk (`"distribution"`, `"term_structure"`), a disaggregation
  (`"series"`), a pseudo-disaggregation study and an average of disaggregations (`"comparison"`), and pymetrix-fiscal's
  debt path (`"path"`, `"decomposition"`, `"financing"`; with pymetrix 0.1.0a31 or later). `plot_data(result, kind)`
  and `plot_kinds(result)` do the same for any result with `plot` and `plot_*` methods. `save_result` keeps each
  chart's data in the `.pymxr` file (`charts/`), so `load_result(path).plot_data(kind)` gives the same values,
  labels, units and provenance (a saved chart is the one drawn with no options: `plot_data(saved, kind, history=2)`
  is refused rather than ignored); a result made from confidential data exports a provenance that names no rows.
  `Figure.columns_drawn()` is what `Figure.data()` and `plot_data` share; a fan's bands record their `coverage`
  (`Band.coverage`). The page *The numbers behind the charts* (`docs/chart-data.md`) maps each figure to its
  accessors; help topic *The numbers behind a chart*. Issue #23.
- **Anchored forecast combination.** `combine_forecasts(..., anchor="ar")` (and **Anchor** in Forecast → Evaluate →
  Combine forecasts…) combines the other backtests by the method chosen, then shrinks that combination towards the anchor
  backtest (typically a simple autoregression's): w × anchor + (1 − w) × combination, with w chosen at each origin
  from the grid 0, 0.1, ..., 1 (`anchor_step`) as the one with the smallest squared error over the outcomes known
  by then, the smaller w on ties, and 0 until `anchor_history` (8) outcomes are known. The weights table gains
  `anchor weight` and `anchor history`. After the AR-anchored ensemble of IMFNow, the IMF's nowcasting framework in
  R (Abdel-Latif, Centorrino and Dovi 2026), there chosen from pseudo-out-of-sample errors, here in real time.
  Nothing changes without `anchor`.
- **Guards for forecast combinations.** `combine_forecasts(..., guard_loss=k, guard_spread=k)` (advanced fields of
  Forecast → Evaluate → Combine forecasts…) leave a member out of the combination at an origin when its mean squared error so far
  is more than k times the members' median, or when its forecast is more than k times the range of past outcomes from
  the members' median forecast. Each acts only among three or more members, only on a minority of them, and once
  `min_history` outcomes are known; the anchor is never guarded. The weights table says in `guarded` which guard left
  a member out. After IMFNow's guards of its ensemble. Off by default.
- **Expanding-window conformal intervals.** `conformal(..., method="expanding")` (and **expanding** in Estimate →
  Machine learning → Conformal intervals…) takes each calibration period's error from the equation estimated again on every period
  before it, and puts the interval around the fit's own predictions, so the width reflects the model as it is used
  rather than one estimated on the first three quarters of the sample. A penalty left to cross-validation is chosen
  again in each estimation. One estimation per calibration period. After IMFNow's intervals.
- **Calibration periods left out.** `conformal(..., exclude=("2020Q1", "2021Q2"))` (a span, or a list of spans; in the
  dialog, the advanced **Exclude** periods; a tuple of spans is read as a list) drops those periods' errors from the
  calibration, for every method; the summary and provenance say which, as runs ("2020Q1 to 2020Q2, 2021Q3").
- **A stationarity table for a panel.** `stationarity_table(data)` (Test → Stationarity table…) runs ADF and KPSS on
  each series at its level and at up to two differences, chooses the order of integration by a stated rule (`"kpss"`,
  KPSS does not reject, the rule of R's `ndiffs` and of IMFNow; `"adf"`; or `"both"`), and gives FRED-MD's
  transformation code for each series (logged first where asked). KPSS uses trunc(3 sqrt(n) / 13) Bartlett lags on the n
  periods tested at each difference, the rule of R's `forecast::ndiffs` (`data.test("kpss", ...)` keeps statsmodels'
  automatic lags), and a KPSS p-value at its table's floor (0.01) is a rejection at any `alpha`. `table.codes()` is a plain dict to keep in a script
  and `table.apply(data)` applies it with `apply_tcodes`, so a later run transforms the same way rather than choosing
  again.
- **A horse race of learners.** `learner_race(formula, data, origins)` (Forecast → Evaluate → Learner race…) fits each learner (by default least squares,
  the elastic net, a random forest, boosted trees and nearest neighbours; `learners=` any mapping of names to methods)
  to one equation, backtests each over the same origins, and ranks them by RMSE on the targets all of them forecast,
  with MAE, RMSE relative to a benchmark, near ties (within one standard error of the best) and, with arch, the model
  confidence set. It pools them with `combine_forecasts` (anchor and guards as there), ranked beside the learners;
  `race.predict(data, span)` gives each learner's predictions and the pooled one with the latest weights, and
  `race.shap()` the SHAP values of the leading machine-learning fits. A learner that fails is reported and left out.
  After IMFNow's horse race, scored here by real-time forecast errors rather than block-bootstrap cross-validation.
- **Tuning inside the learner race.** `learner_race(..., tune={"elastic net": {"alpha": [...], "l1_ratio": [...]}},
  tune_cv="expanding")` searches those learners' settings again at every origin with `tune_learner`, on the periods
  up to the origin only (the last `window` with a rolling window), so the record never uses settings chosen with
  later data (IMFNow chooses them once on the whole sample). `race.settings` gives the choice at each origin,
  `race.tuning` the whole-sample search, and the summary counts the choices. In the dialog, a setting given as a
  list (`alpha=[0.01, 0.1, 1]`) is searched; **Tune by** chooses expanding windows or the block bootstrap.
  `retune_every=k` (**Re-tune every**) searches at every k-th origin only and refits with the latest choice in
  between, and `workers=n` (**Parallel processes**) runs the searches in n processes with the same results (if a process dies, the searches it had not finished
  run in the race's own process, with a warning); inside the race a
  learner's candidates are scored on the cross-validation's fits alone, without fitting each on the whole window.
  The searches run in pymetrix's own worker processes (as the real-time study's), so a script needs no
  `if __name__ == "__main__":` guard.
- **Forecasting models race beside the learners, and the AR(1) by maximum likelihood is one.** An entry of
  `learner_race(learners=...)` may be a model with its own fit, such as `SARIMA`, `ExponentialSmoothing` or `Theta`, of
  the series the equation explains. It is backtested on the same origins, ranked, and can be the `benchmark` or
  the `anchor`: `"AR(1)": SARIMA(series="gdp")` is the AR(1) with a constant by exact maximum likelihood. In
  Forecast → Evaluate → Learner race…, the method **AR(1)** adds it for the equation's outcome. On IMFNow's Brazil record its
  one-step forecasts match IMFNow's AR(1) (R's `arima`) to within 1e-4 at 43 of 44 dates; least squares differed by
  up to 1.3 points.
- **The learner race ranks by forecast densities.** `learner_race(..., score="crps")` or `"log_score"` (**Ranked by**
  in the dialog) ranks the learners and the combination by the mean CRPS or log score of their forecast densities
  (each learner's normal, BART's posterior predictive draws, the pool's mixture) on the common targets, with the near
  ties and the model confidence set on the same score; the table shows both means whenever every entry has a density.
- **Block bootstrap cross-validation in the settings search.** `tune_learner(..., cv="block_bootstrap", draws=50,
  block=None, seed=0)` (and **Cross-validation** in Estimate → Machine learning → Settings search…) judges every combination of a
  regression learner's settings on the same circular block bootstrap samples of the periods: each draws blocks of
  consecutive periods with replacement (by default about n^(1/3) long), trains on them and is scored on the periods
  it left out; the table gives the mean out-of-bag RMSE over the samples, its standard error, and the mean R-squared.
  `block_bootstrap_splits(n, draws, block, seed)` gives the samples themselves. The resampling of IMFNow; the
  expanding windows stay the default, since out-of-bag periods sit between training blocks and so flatter flexible
  learners when errors are persistent.
- **IMFNow's held-out blocks in the settings search.** `tune_learner(..., cv="block_holdout", held_out=4)` (and
  `block_holdout_splits`, **Cross-validation: block_holdout** in Estimate → Machine learning → Settings search…, `tune_cv=` in the learner
  race) judges each combination as IMFNow's appendix A describes: each draw holds out the first min(block, 4) periods
  of one circular block, removes every block that touches them, and trains on blocks drawn from the rest, so no
  training block reaches into the scored periods (the out-of-bag `block_bootstrap` scores periods right next to
  training blocks).
- **The block bootstrap chooses its own block length.** `tune_learner(..., cv="block_bootstrap", block="auto")` (and
  **Automatic block: Politis-White** in Estimate → Machine learning → Settings
  search…) uses the circular block length of Politis and
  White (2004) with the correction of Patton, Politis and White (2009), on the dependent variable, as IMFNow does;
  it matches R's `np::b.star` to 1e-9. The default stays the cube root of the sample size. `block="imfnow"` (**Automatic
  block: Politis-White, as IMFNow**; `tune_block="imfnow"` in the learner race) keeps that length at least 4 and at
  most a quarter of the sample, rounded down, as IMFNow's `cv_plan_custom` does: below 16 periods the cap wins.
- **The learner race takes the block settings.** `learner_race(..., tune_cv="block_holdout", tune_block="auto",
  tune_held_out=4, tune_draws=50)` (and **Block**, **Automatic block**, **Held out** and **Draws** under Tune by in
  Forecast → Evaluate → Learner race…) passes the block length (a number, or Politis-White on each search's periods), the
  periods held out and the draws to every settings search, in worker processes too. A penalised regression in a
  block-tuned race is searched on expanding windows instead of being refused; the provenance (`tuned by`) and the
  summary say which each learner used. Setting them with expanding-window tuning is an error, not ignored.
- **The settings search tunes penalised regressions.** `tune_learner` takes `Ridge`, `Lasso` and `ElasticNet`, each
  combination judged by refitting on the same expanding windows (estimated on the periods before each window,
  predicting its own); the block bootstrap stays for learners.
- **Filling the ragged edge from the other series.** `data.fill_edge_cross()` (and **Method: cross** in Data →
  Real-time data → Fill the ragged edge…) fills each missing value at the end of a series with the fit of a regression of the series on the
  other series published in that period (`regressors=`), estimated on the earlier periods where all have values and
  clipped to the series' range there (`clip=True`); with nothing published, or too few periods, the last published
  value is carried forward. Fills are never regressors. `pymetrix.nowcast.cross_edge_fills(data)` says how each
  cell was filled. IMFNow's imputation of the nowcast row, beside the autoregressive and VAR fills.
- **Partial least squares.** `PLS(components=2)` (Estimate → Equation…, method Partial least squares; `[ml]`) wraps
  scikit-learn's `PLSRegression` as a learner: a regression on the few components of the regressors most correlated
  with the outcome, judged like the other learners by its expanding-window cross-validated RMSE, searched over
  `components` with `tune_learner`, and available in the learner race. `fit.params` and `fit.coefficients()` give
  its coefficients on the original regressors (no standard errors); with as many components as regressors they are
  least squares.
  Plain PLS: IMFNow's sparse PLS is not offered.
- **BART.** `BART(trees=200, draws=200)` (Estimate → Equation…, method BART; the new `[bart]` extra, stochtree, not
  in `[all]`) fits Bayesian additive regression trees (Chipman, George and McCulloch 2010), started from stochtree's
  grow-from-root sweeps (He and Hahn 2023, `warmup`) before the Markov chain (`burn`, `draws`), as a learner: judged
  by its expanding-window cross-validated RMSE, searched with `tune_learner` and available in the learner race. Its
  prediction is the posterior mean. `posterior_draws(fit, data, span)` gives the posterior draws of the regression
  function period by period (static, the regressors observed), and with `predictive=True` adds the error drawn from
  the posterior of its variance. Backtests (and so the learner race's backtests) score its densities from simulated
  paths (`fit.predictive_draws(data, span)`): each path follows one posterior draw with its own errors and, when the
  equation has lags of the target or a transformed left-hand side, feeds its own values forward.
  `fit.forecast(data, span, uncertainty="simulation", draws=, seed=)` (Forecast dialog: Uncertainty: simulation)
  takes the interval and standard error from those paths, at every step of a dynamic forecast, with their mean in
  `mean`; the forecast stays the posterior mean's path. The default is still the cross-validated RMSE. The error
  variance has Chipman, George and McCulloch's prior (3 degrees of freedom, the least-squares residual standard
  deviation at its 90% quantile, as dbarts, and checked against values recorded from dbarts; with too few rows for
  least squares, the outcome's standard deviation, where dbarts stops), not stochtree's improper default, under which a bootstrap sample that
  repeats a few periods let the variance fall to zero and stopped the fit. Experimental.
- **Choose which forecast rounds are scored, and against which release (#26).** `ForecastStore.scores` and
  `accuracy` take `rounds=` (the official rounds by name, so a stress scenario saved beside the baseline can be left out of
  the record; by default every round, as before; an unknown or repeated name is refused), `outcomes=` (with the series' vintages, a
  `VintageTable` or a mapping of variable to one: `"first"`, `"latest"` or a fixed maturity `k`, each period's k-th
  release; a release not yet out is excluded, never replaced by a later one) and `path="model"` (the paths before
  judgement, scored on the same targets as the issued ones). The new `ForecastStore.errors` gives every forecast
  matched with its outcome: round, target, horizon, forecast, model, actual, error, outcome, release date and why a
  row is not scored. Each frame records the choices, the outcomes' vintage and fingerprint and the rows left out in
  `attrs["provenance"]`. Called as before, the scores do not change.
- **`pymetrix.capabilities()` and `pymetrix.inspect_project(path)` (#21).** `capabilities()` describes the
  installation as plain data for a client's integration layer: the pymetrix version, the extension API version and
  the major versions supported, each plugin with its version, extension API, first-party flag and status, plugins
  that failed to load, the model and estimation families (methods, systems, models and variance models) with their
  plugin, availability and exchange flags (`inspect`, `edit`, `refit`, `fixed_parameters`, `forecast`, as a family
  declares them; none does yet, so none is reported as supporting exchange), the recorded calls with their schema
  versions and the project format. `inspect_project(path)` reads a saved project's manifest and step list without
  running a step, reading its data or saved results or changing the file: its format, who saved it, the plugins it
  needs (saved and installed versions), each step's status (`ok`, `migrated`, `missing plugin`, `disabled plugin`,
  `removed`, as `growth_at_risk` was in this release, with what replaces it, or `newer`) and whether saved results
  would be reused or computed again.
- **Density calibration tests and tail-weighted scores.** Forecast → Evaluate → Density calibration tests… tests
  whether a backtest's density forecasts are calibrated and scores them where it matters. Calibration tests
  (`Backtest.density_calibration`) gives p-values by variable and horizon. It has a chi-squared test on the PIT
  histogram, Rossi and Sekhposyan's (2019) Kolmogorov–Smirnov and Cramér–von Mises tests over the unit interval or
  a tail of it, Knüppel's (2015) test of the first four raw moments of the standardised PITs, and Berkowitz's test.
  Rossi and Sekhposyan's critical values are asymptotic one step ahead and from a block multiplier bootstrap beyond,
  and Knüppel's covariance allows for the overlap of h-step forecasts. Weighted CRPS (`weighted_accuracy`) gives
  Gneiting and Ranjan's (2011) CRPS weighted towards the lower tail, the upper tail, the centre or both tails, and
  with a threshold the threshold-weighted CRPS of outcomes below (or above) it. Each backtest keeps the weighted
  scores, so Compare backtests and the other comparisons take `loss="crps left"` and the like. The PIT histogram
  (`plot_pit`, `pit_histogram`) shades each bin's 90% band under calibration. A logit or probit backtest gets
  Czado, Gneiting and Held's non-randomised PIT histogram. An at-risk backtest's predictive distributions
  (skewed t, skew normal, normal or interpolated) are scored the same way, and a quantile bridge's nowcast backtest
  carries its skewed-t densities into `as_backtest()`, so the tests and scores apply to quantile nowcasts too. As functions:
  `pymetrix.stats.knuppel`, `rossi_sekhposyan`, `pit_uniformity`, `pit_histogram`, `crps_quantiles`, and
  `crps_normal`, `crps_sample` and `crps_mixture` with `weight=` or `threshold=` and `tail=`. Help topic
  *Evaluating density forecasts*. The scores are checked against SciPy's integration and values recorded from
  scoringrules, the tests against SciPy and statsmodels, and their size in a Monte Carlo.
- **Rates and markets: six connectors and a Get data group.** Official, free sources of interest rates, yield curves
  and money-market data, none needing a key (`pymetrix.ext.rates`): `treasury://` (the U.S. Treasury's daily par and
  real yield curves, bill rates and long-term rates from home.treasury.gov, and from its Fiscal Data API Debt to the
  Penny, average interest rates on Treasury securities and auction results), `nyfed://` (the New York Fed's Markets
  Data API: SOFR, EFFR, OBFR, TGCR and BGCR with their percentiles and volumes, EFFR's target range, SOFR averages and
  index, repo and reverse repo operations, SOMA holdings), `gsw://` (the Federal Reserve Board's Gürkaynak-Sack-Wright
  nominal and TIPS curves, by the Board's mnemonics), `ofr://` (the Office of Financial Research's Financial Stress
  Index and its Short-term Funding Monitor API), `mof://` (Japan's Ministry of Finance JGB benchmark yields, 1 to 40
  years, since 1974) and `boj://` (the Bank of Japan's Time-Series Data Search API, opened in February 2026:
  `boj://FM01'STRDCLUCON`). Each series is labelled with its source's title, units and source line, and each dataset
  carries its source's terms (the New York Fed's reference-rate notice and the Bank of Japan's credit line among
  them); a series' vintage is the source's stated release time where it gives one. Data → Get data… lists them as one
  source, **Rates and markets**, with ready-made ECB series (€STR, the euro-area AAA and all-issuer yield curves,
  spot and forward, MFI interest rates, M1 to M3, reference exchange rates, the CISS) and Bank of Canada ones (the
  policy rate, CORRA, Government of Canada benchmark yields, USD/CAD), each read by its own connector. The weekly live
  provider checks have a `rates` group. pymetrix-finance's `treasury_yields` example points to `treasury://par` for
  the latest curve (the bundled data stay). Days with no value in any series read (the GSW files' holiday rows) are left
  out. `boj://` reads `ANNUAL(MAR)` series (the Tankan's fiscal years) as `Y-MAR` years labelled by the year they end
  (the Bank's FY2023 appears as 2024, as the variable's description says) and `SEMIANNUAL(SEP)` halves from April and
  October. `treasury://auction_6w_bill` includes the six-week bills Fiscal Data files as 42-day cash management bills
  from October 2022 to 18 February 2025. The Bank of Japan's refusals are read ("Nonexistent series code"), an unknown
  `ofr://` mnemonic is a `SpecificationError`, and `?vintage=` in a rates or emerging-markets address is refused.
- **Emerging markets: three central banks' connectors and a Get data group.** Keyless connectors to central banks' own
  statistics services (`pymetrix.ext.emerging`): `bcb://` (the Banco Central do Brasil's SGS by series number:
  `bcb://432,11` the Selic target and the Selic, `bcb://433` the IPCA; a daily series is read ten years a request, as
  the SGS has required since March 2025; titles and frequencies from the SGS's OData service, units from the Bank's
  open-data portal; ODbL), `bcrp://` (the Banco Central de Reserva del Perú's BCRPData API by code: `bcrp://PD04637PD`,
  the interbank exchange rate; one series a request; reproduction allowed with the source cited; units from the
  parenthesis in its dataset's title; two-digit quarters dated in the last century when no `start` is given) and `hkma://` (the
  Hong Kong Monetary Authority's open API: HIBOR fixings and HONIA, Exchange Fund Bills and Notes yields, the Monetary
  Base, the Base Rate, HKD exchange rates and the effective exchange rate index, from its Monthly Statistical
  Bulletin's daily tables; the HKMA's terms allow non-commercial use only, which each series' source line says). Each
  series carries the bank's title, units where given and terms; none of the banks states a release time, so no
  vintage is set. Data → Get data… lists them as one source, **Emerging markets**, after Rates and markets: a tree of
  each bank's main series, and with the Source facet set to the Brazilian or Peruvian bank a search of every series it
  publishes (the SGS's OData service; BCRPData's metadata file). The weekly live provider checks have an `emerging`
  group.
- **A setup for Windows, for people without Python.** `pymetrix-setup-<version>.exe`, attached to each pymetrix
  release on GitHub and offered by a Download for Windows button on the home page and the install page, installs the
  desktop app for the Windows account alone, with no administrator rights: a private Python 3.13 and an environment
  holding `pymetrix[qt]`, the libraries of `[all]` that are not plugins and the add-ins chosen, in
  `%LOCALAPPDATA%\Programs\pymetrix`, a Start menu shortcut (and a desktop one if
  asked) that opens the app with no console window, and an entry in Settings → Apps that uninstalls it. Nothing is
  added to PATH, and no other Python is touched. The setup is small: it downloads Python (checked against its
  SHA-256) and pymetrix's libraries as it installs, and says plainly why if that fails, leaving nothing half
  installed. A newer setup run over an older one upgrades it in place, and the app's own update check updates the
  same environment with pip, saying so. An add-ins page lists every plugin published on PyPI, all ticked at first,
  with what each does, the libraries the ticked ones bring in and the estimated download and disk space as they
  change; run again, it shows what is installed and adds or removes plugins (also silently: `/PLUGINS=`). The
  sizes and the versions installed are worked out for each setup when it is built, so the page needs no network
  and the setup installs exactly what it measured. It is built with Inno Setup and tried on a Windows runner (install, start
  the app, upgrade, uninstall) by the release workflow. It is not yet signed, so Windows SmartScreen warns before it
  runs; the install page says how to go on.
- **`reconcile(method="relative")`:** relative least squares, min sum ((y - p) / p)^2 / w, each adjustment's standard
  deviation proportional to the value: the IMF QNA Manual's balancing step (2017, equation 22), the second step of its
  two-step reconciliation after univariate Denton. Also a choice of the Reconcile dialog. Components with zeros are
  refused. (`least-squares` stays Stone's variance proportional to the value.)
- **Denton benchmarking with fewer than three years.** `TemporalDisaggregation(method="denton")` and
  `"denton-additive"` need one covered low-frequency period (or one row of an aggregation matrix), not three, since
  they estimate nothing; the regression methods still need three, and their refusal says how many periods the
  indicators cover and that Denton needs only one.
- **SDMX output from the official-statistics plugin.** With `pip install "pymetrix-official-stats[sdmx]"`,
  `pymetrix_official_stats.sdmx` reads an office's SDMX data structure and code lists (`read_structure`), turns a
  compiled index into SDMX's long form (`sdmx_frame`), checks it against the structure (`validate`: codes outside
  their code lists, empty or missing dimensions, observations that are not numbers, periods that do not match the
  frequency, duplicate keys) and writes SDMX-CSV 1.0 or 2.0 and SDMX-ML 2.1 or 3.0 (`write_sdmx`), through pysdmx
  (the BIS's library, Apache-2.0). Core's SDMX reading is unchanged; `docs/design/pysdmx-trial.md` compares the two
  and recommends pysdmx in the plugin only.
- **At risk: growth, inflation and unemployment (`at_risk`, `AtRisk`; Estimate → VARs and local projections → At risk…).** Replaces
  `growth_at_risk` (Removed, below). Quantile projections of a future outcome (averaged over the next h periods,
  `future="average"`, or its value h periods ahead, `"point"`, or the change to it, `"change"`) on today's conditions,
  sorted where they cross, and a predictive distribution matched to each period's quantiles (Adrian, Boyarchenko and
  Giannone 2019): `fit="skewt"` (Azzalini and Capitanio's skewed t, the default), `"skewnormal"`, `"normal"` or
  `"interpolated"` (a monotone spline through the quantiles with normal tails), matched to any four or more of the
  quantiles estimated (`matched=`; the IMF's 10/25/75/90 with `quantiles=(0.1, 0.25, 0.5, 0.75, 0.9)`). `tail=`
  chooses what `at_risk()` reports: the lower tail (growth at risk and expected shortfall), the upper (unemployment at
  risk and expected longrise) or both (inflation at risk); the dialog suggests the upper tail for unemployment and both
  for inflation from the outcome's name. `risk()` gives both tails, expected shortfall and longrise and the downside
  and upside relative entropy against the unconditional distribution; `probability(h, below=, above=)` threshold
  probabilities; `moments()` mean, standard deviation, skewness and kurtosis; `term_structure()` a measure across
  horizons (Adrian, Grinberg, Liang and Malik 2018); `knot_gap()` how closely the fit meets the quantiles;
  `predictive(period, h)` the distribution itself. `restrictions=` and `bounds=` constrain the quantile regressions
  (inflation at risk's coefficients summing to one, each in [0, 1]), and `mode=` holds a period's mode at a value (in
  the bootstrap's draws too, so `risk_bands` hold it).
  `bootstrap=Bootstrap("block", draws=999)` resamples the regression rows in moving blocks (the horizon, at least 4)
  and refits every quantile, giving `bands()`, `coefficient_bands()` and `risk_bands()` (999 draws by default; see
  docs/defaults.md). `AtRisk.backtest(data, origins, window=)` (Estimate → VARs and local projections → At-risk backtest…) refits at each origin on
  the targets known then, expanding or rolling, and returns a `Backtest` whose rows keep each predictive distribution,
  scored by CRPS, log score and PIT like any density forecast. The dialogs check their inputs before OK (series and
  regressors the data have, periods of the data's frequency, horizons of 1 or more, quantiles between 0 and 1, an
  at-risk model to backtest). The help topic is *At risk: growth, inflation and other variables at risk*.
- **At risk on a panel** (countries by quarter: Adrian, Grinberg, Liang and Malik 2018's panel growth at risk). On a
  panel `Dataset`, `at_risk` estimates common coefficients and each entity's own intercept at each quantile:
  `fixed_effects="dummies"` (the default; one linear programme with a dummy per entity, so the effects differ by
  quantile), with Koenker's (2004) `penalty=` shrinking them towards a common intercept, or `fixed_effects="canay"`
  (Canay's 2011 two-step: each entity's mean effect removed, then pooled quantile regressions). Each entity's
  quantiles, distributions and measures follow: `entity=` on every method (the first entity by default),
  `entity(name)` for one entity's whole result, `by_entity(h, measure)` for every entity at once and
  `fixed_effects(h)` for the effects. `bootstrap=` draws the same blocks of periods for every entity, keeping the
  correlation across entities. `workers=` fits the entities' distributions in several processes (about a tenth of a
  second per entity and period otherwise). The At risk dialog gains Fixed effects and Penalty under Advanced (Panel).
  `quantile_lp` takes `penalty=` (Koenker's L1 penalty, as quantreg's `rq.fit.lasso`, whose lambda is twice it), and
  `panel_quantile_lp` and `canay_effects` (pymetrix.estimation.quantile) solve the panel programmes.
- **`Predictive` (pymetrix.stats): a fitted predictive distribution** (skewed t, skew normal, normal or interpolated)
  with `quantile`, `cdf`, `pdf`, `shortfall`, `longrise`, `moments`, `mode`, `crps`, `log_score`, `pit` and `sample`;
  `Predictive.fit(levels, values, kind)` matches one to quantiles, given in any order. The quantile nowcasts use the same skewed t.
- **Exact and constrained quantile regression.** `Quantile(solver="highs")` solves the quantile regression exactly as a
  linear programme (statsmodels' iterative solver stays the default); `Quantile(restrictions=, bounds=)` adds linear
  restrictions and bounds on the coefficients, and uses it. The standard errors are statsmodels' (sandwich), not
  adjusted for the constraints, which the notes say.
- **`kupiec` and `dynamic_quantile` in pymetrix.stats, and in the extension API (1.19, additive):** Kupiec's
  unconditional coverage test and Engle and Manganelli's dynamic quantile test of a quantile's hits (value at risk,
  growth at risk), each returning a `TestResult`; pymetrix-finance's VaR backtests now use them (Removed, below).
  `dynamic_quantile` takes its lagged hits from the rows before, so with hits indexed by periods and one missing it
  warns that the lags join periods that are not adjacent (`details["calendar gaps"]`).
- **`Constraints`: linear identities among series, reconciled together.** `Constraints.from_identities(quarterly,
  ["gdp = cons + inv + gov + x - m", "inv = gfcf + stocks"], low=annual)` gives one labelled row per identity and
  period, and one per low-frequency value of each series `low` has (aggregated by the series' measure, or
  `conversion=`). `soft({group: sd})` makes rows soft (met to about that standard deviation), `+` joins two sets,
  `report()` counts the rows that repeat others, says whether the hard rows contradict each other and which series
  no row touches, and `gaps()` gives each row's gap. Identities are linear (numbers times series); lags, functions and
  products are refused. `Constraints.from_matrix(G, g)` takes rows as they are.
- **`reconcile(data, constraints=c)`**, with any of the methods, `fixed=` and `weights=`; the result's `gaps()` gives
  every row's gap, and its summary and diagnostics each group's gaps before and after.
- **`reconcile(..., covariance=)`:** the series' error covariance (stacked, or `{series: matrix}`) in place of a
  method's criterion. The result is the conditional mean given the constraints (generalised least squares), and
  `rec.covariance()` its conditional covariance. The covariance may be singular, as one from an exact fit is: a
  series with no variance does not move, and a fixed series informs correlated ones without moving. With
  components and a total, or with constraints.
- **`solve_balancing(None, constraints, initial, covariance=S)`**, and a `Constraints` (soft rows included) as its
  constraints (extension API 1.20).
- **Intervals and simulated paths for a disaggregated series.** `FittedDisaggregation.covariance(parameters=)`,
  `intervals(coverage=0.9, parameters=)` and `draws(draws=1000, parameters=, seed=0)` for the regression methods and
  Cholette-Dagum: the series' error given the low-frequency values, zero in the directions they pin down and widening
  past them. With `parameters=True` the coefficients' (Chow and Lin 1971) or Cholette-Dagum's bias's estimation error
  is added and, where the residual variance is estimated, its own (t bounds; multivariate t draws). Rho is taken as
  known. Checked against the conditioning kernel and by Monte Carlo coverage on simulated data. Denton refuses (it has
  no model). The result's window has an Intervals view.
- **Penalised temporal disaggregation, for many indicators and few years.** `TemporalDisaggregation(..., penalty="ridge"
  | "lasso" | "elastic-net")` with chow-lin, fernandez or litterman penalises the coefficients of the GLS-whitened
  low-frequency regression, min (1/2m)||L^-1(Y - C X b)||^2 + alpha sum w_j (l1_ratio |b_j| + (1 - l1_ratio)/2 b_j^2),
  over indicators standardised in the whitened regression. The constant and deterministic terms (`obsnum()`,
  `step(...)`, `ramp(...)`) are not penalised; `penalty_weights={term: w}` sets any term's weight (0: unpenalised).
  `alpha` is given or chosen by `tuning`: `bic` (default), `aic`, or `rolling` (expanding-window one-step predictions
  of the next low-frequency value); rho, when estimated, on a grid of 41 by the criterion. The lasso is solved by
  its exact LARS path, elastic net as a lasso on augmented data. Matched to R's glmnet on a Chow-Lin regression
  whitened in R (`tests/fixtures/reference/penalised_disaggregation_glmnet.R`). The series still meets the
  low-frequency values exactly; the coefficients have no standard errors, so `intervals` and `draws` take them as
  known (`parameters=True` is refused). Also in the Temporal disaggregation dialog.
- **`method="sparse-chow-lin"`**, the published sparse temporal disaggregation estimator (Mosley, Eckley and Gibberd
  2022), named apart from the generic penalties and computed as R DisaggregateTS's `spTD`: the lasso path on the
  whitened Chow-Lin regression (every term penalised, nothing standardised), cut at m/2 non-zero coefficients, each
  step refitted by least squares and the refit with the smallest BIC kept, rho by Brent's method.
  `"sparse-chow-lin-adaptive"` is `adaptive-spTD`. Matched to DisaggregateTS 3.0.1's output, including with more
  indicators than annual values (`tests/fixtures/reference/disaggregatets_reference.R`). On simulated data with 15
  indicators of which 2 matter, it keeps both and beats unpenalised Chow-Lin's quarters. (For plain Chow-Lin on the
  same data DisaggregateTS stops at a local maximum of the likelihood; pymetrix finds the larger one.)
- **`average_disaggregations(specs, low, high, weights=)`**: a `DisaggregationAverage` of several specifications
  (indicator sets, residual models, estimators) with equal, validation (inverse one-step MSE of the next
  low-frequency value, refitted at each origin), BIC or given weights. The average meets the low-frequency values
  exactly, as each fit does; soft fits are refused. `summary()`, `frame()`, `plot()`, `to_dataset()` (its provenance
  lists every specification's indicators).
- **`pseudo_disaggregation`: how good a disaggregation is, on your data.** A series observed at the high frequency
  is aggregated, withheld from every method and compared with each reconstruction: level and growth RMSE, MAE and
  bias, growth correlation and volatility ratio, autocorrelation and cross-correlation distortion, directions and
  turning points matched, spectral distortion, the benchmarks' gap, interval coverage and interval score, and the
  extrapolated periods' errors and revisions. `Scarcity(years=, noise=, withhold=)` scenarios with replications and
  Monte Carlo standard errors; `summary()`, `compare()`, `table()`, `mcse()`, `plot()`. Diagnostics that need a long
  sample are left blank on a short one, with a note. `disaggregation_metrics(estimate, actual)` computes the statistics
  for any two series.
- **Indicator provenance and overlap.** `FittedDisaggregation.to_dataset` records what the series was built from
  (`Variable.extra["disaggregation"]`: indicators, lags, transformations, method; `derived_from` says it in words),
  and the new `Reconciliation.to_dataset` the series each was reconciled with (`links()`). `indicator_overlap(model,
  data)` lists direct, lagged and transformed overlap between a model's regressors and its dependent variable's
  indicators, indicators shared with a reconstructed regressor, dependence through an accounting identity and through
  a common input. `Equation.fit` runs the check and records any overlap as an `IndicatorOverlapWarning` in
  `provenance.warnings` (and so in its summary): a caution about possible circularity, never an error.
- **`study.recovery(model)` and `Paths.propagate(model, data)`.** A regression on each reconstruction against the same
  regression on the withheld series; and a regression on each simulated history, as a `PathSensitivity` (spread
  between draws, standard errors within them). Rubin's rules (`combined()`) are applied only when the draws include
  the parameters and every analysis variable was an indicator; otherwise the result is labelled a sensitivity analysis
  and says why. A slow Monte Carlo test shows interpolation attenuating a regressor left out of the indicators, and
  Rubin's intervals covering near the nominal rate where the point path's do not.
- **`Paths`:** draws of one or more series, each meeting its hard constraints: `frame()`, `mean()`, `quantiles()`,
  `check()`, `to_dataset(high, draw=)` (flagged estimated), `summary()`, `plot()`, with the seed in the provenance.
  `Reconciliation.draws(draws, seed=0)` draws them from a reconciliation made with `covariance=`.
- **Sequential multivariate disaggregation.** `reconcile(..., covariance={component: fit})` takes each component's
  `FittedDisaggregation` (its error covariance given its own annual values), a covariance labelled by period (taken
  at the reconciled quarters), or a `Reconciliation.covariance()`. The most uncertain quarters move most, and the
  annual values hold without being imposed again. Equal to conditioning all the components on all the constraints at
  once when the coefficients are taken as known (tested, as are the cases where it differs: Denton weights, the
  coefficients' error included); the guide states the conditions.
- **Large reconciliations are solved sparsely.** From 300 values, `reconcile` and `solve_balancing` solve the sparse
  KKT system rather than a dense null space (falling back to it when the rows contradict each other): ten components
  over 100 quarters take about 100 ms rather than 450, and twenty over 360 months about 0.6 s. The results agree to
  rounding. `benchmarks/reconciliation_speed.py` times every method, the covariance form and 1,000 constrained
  draws.
- **What a disaggregation did, period by period:** `FittedDisaggregation.status` (each high-frequency period
  benchmarked, extrapolated, backcast or interpolated), `preliminary` and `adjustment` (the series before and what
  meeting the totals added), `contributions()` (each indicator term and the adjustment, adding up to the series),
  `diagnostics()` (each low-frequency value against the preliminary series' aggregate: difference, share, ratio, gap
  left) and `to_dataset(high)`, which writes the series into a dataset with its periods flagged `estimated`, or
  `forecast` after the last low-frequency value, and the low-frequency series' label, units and measure. The
  Temporal disaggregation dialog writes its series with `to_dataset` (its script says so), and the result's window
  has Diagnostics, Contributions and Provenance views.
- **Denton in second differences:** `TemporalDisaggregation(method="denton" or "denton-additive",
  differences="second")`, tempdisagg's `h = 2`: the adjustment's growth, rather than its level, moves as little as
  possible. Matched to tempdisagg's recorded output, additive and proportional. Also a choice of the dialog.
- **`pymetrix.aggregation`:** the aggregation operators (`conversion_matrix`, `aggregation_matrix`, and `CONVERSIONS`)
  in a module of their own, for disaggregation, reconciliation and plugins' constraints alike. They are still
  importable from `pymetrix.disaggregation`, and `conversion_matrix` from `pymetrix.extension`, as before.
- **`benchmarks/disaggregation_speed.py`:** time and peak memory of every disaggregation method for 20 years over 80
  quarters and 30 years over 360 months.
- **Bounds in reconciliation.** `reconcile(..., bounds={"imports": (0, None)})` (each bound None, a number or a series
  by period; or one pair for every series) and `solve_balancing(..., bounds=(lower, upper))`: an exact quadratic
  programme (a primal active-set method over the existing equality solver, with a feasible start from SciPy's HiGHS),
  no new dependency. Off by default. `Reconciliation.binding()` lists values held at a bound with their multipliers;
  bounds the constraints cannot meet raise an error giving the least relaxation that would let them, by series, and
  `Constraints.report(bounds=)` checks them first. With a covariance, the result is the truncated distribution's mode
  and `draws()` draw from the truncated distribution (rejection, or Gibbs sampling: Rodriguez-Yam, Davis and Scharf
  2004). Checked against SciPy's trust-region solver, and against R's FoReco (non-negativity by block pivoting,
  bounds by OSQP). `solve_balancing`'s `bounds=` is extension API 1.21.
- **Smooth reconciliation** (Ando 2024): `reconcile(..., smoothness=1600)` or `{series: lambda}` penalises each
  reconciled series' second differences on the Hodrick-Prescott scale. Checked against Ando's closed form.
- **Forecast and path reconciliation.** `reconcile_paths(paths, constraints, method= | covariance=)` reconciles every
  draw of a `Paths` (`covariance="sample"` or `"shrink"` from the draws themselves; fixed series keep each draw's
  values); with a covariance, soft rows and smoothness are drawn as observations with noise
  (`seed=`, default the paths'), so the draws stay conditional ones; `Paths.from_draws({series: draws})` wraps draws
  made elsewhere; `shrinkage_covariance(errors)` is
  MinT(Shrink)'s covariance (Schafer-Strimmer shrinkage to the diagonal). Matched to R's FoReco
  (`tests/fixtures/reference/foreco_reconciliation.R`).
- **`JointDisaggregation`**: joint multivariate temporal disaggregation (Di Fonzo 1990; Proietti 2011). Components with
  correlated residuals (Sigma, full or diagonal), a common random walk, AR(1) or white-noise process, their own annual
  values and a quarterly identity with an observed total, estimated by maximum likelihood (analytic gradient);
  `FittedJointDisaggregation` has `series`, `sigma`, `correlation()`, `covariance()`, `intervals()`, `draws()`,
  `diagnostics()` (each component's change from its own fit), `univariate()` and `to_dataset()`. Contradictory totals
  are refused, and chain-linked identities too. With a diagonal Sigma and no identity it equals the components' own
  fits.
- **State-space temporal disaggregation** (Proietti 2006): `TemporalDisaggregation(..., engine="state-space")` computes
  Chow-Lin and Fernandez by the Kalman filter and smoother (the residual, the coefficients as diffuse states and a
  cumulator for each low-frequency span), with the same series, coefficients, rho, likelihood and covariances as GLS
  (to about 1e-12 at a given rho); `draws()` then come from Durbin and Koopman's (2002) simulation smoother. The engine
  underneath (`pymetrix.statespace_tv`, private for now) takes time-varying `d_t`, `Z_t`, `H_t`, `c_t`, `T_t` and
  disturbance covariances, an exact diffuse start (de Jong's augmented filter, profile or diffuse likelihood), output
  masks with cross-period covariances, and the simulation smoother. It is checked against statsmodels' exact diffuse
  smoother and against dense conditioning; the existing `statespace` module is unchanged. Extension API 1.22.
- **`pymetrix-mixedfreq`, a new experimental plugin** (in the repository only: not on PyPI and not in `[all]`; `pip
  install -e packages/pymetrix-mixedfreq`): quarterly
  behavioural equations estimated from annual data by the exact likelihood of the annual sums and of any noisy
  quarterly indicators, with no interpolation first. `MixedFrequencyRegression` (lags 0 to 2, white or AR(1) errors,
  fixed parameters, indicators with ragged edges) and `MixedFrequencyECM` (long-run coefficients estimated, with
  delta-method standard errors, or fixed). `FittedMixedFrequency` has `series`, `draws()` (simulation smoother),
  `identification()` (profile-likelihood intervals and a weak/identified verdict), `profile()` and a parametric
  `bootstrap()`. With no lags and AR(1) errors it equals Chow-Lin to 1e-13. `aggregate_arma` and `aggregate_var` give
  the low-frequency process implied by a high-frequency ARMA or VAR (exact autocovariances; implied ARMA, VARMA(1, 1)
  or VAR(p) projection; checked against statsmodels and simulation). `recovery_experiment` runs the brief's §14 Monte
  Carlo: over 200 replications interpolating first gave rho and beta biases of -0.09 and +0.16 with 95% coverage of
  0.43 and 0.34, while the likelihood with an indicator gave -0.03 and +0.02 with coverage of 0.95 and 0.96 (the guide
  has the table). `pymetrix.extension` gains `TimeVaryingSystem` and `conversion_for` (API 1.22). The likelihoods are maximised twice,
  the second run tightly toleranced from the first's optimum, so flat likelihoods are not left short of the maximum;
  checked against R tempdisagg (Chow-Lin, Santos Silva-Cardoso) and statsmodels' `DynamicFactorMQ`
  (research/mixedfreq-replications.md). An indicator with no values, and low-frequency data at the indicators' own
  frequency, are refused by name, and the plugin's dialogs check their inputs before OK.
- **`MixedFrequencyBVAR` beyond months and quarters**: months with years and quarters with years (the frequencies are
  read from the data), `aggregation="sum"` beside "mean" and "growth" (`aggregation_weights(aggregation, k)` gives the
  weights; growth is the triangle 1..k..1 over k^2), the Minnesota prior's sum-of-coefficients and
  initial-observation dummies, and a new `SteadyStatePrior` (Villani 2009) on the VAR's unconditional mean, with
  `FittedMixedFrequencyBVAR.steady_state()`. The steady-state sampler is checked by Geweke's (2004) joint-distribution
  test.
- **`AnnualTargetDFM`** (plugin `pymetrix-mixedfreq`, experimental): quarterly components of a total never measured
  quarterly, from the common factors of high-frequency indicators, adding up to their annual values and to the total
  in every quarter and draw; ragged edges and partly quarterly components allowed. With the loadings at zero it equals
  Chow-Lin and Fernandez with a trend to 1e-9. Empty series and same-frequency data are refused by name.
  `example_economy()` simulates the case.
- **`MultiCountryBVAR`** (plugin `pymetrix-mixedfreq`, experimental): a VAR per country with an exchangeable
  hierarchical prior (Jarocinski 2010) and estimated tightness, by Gibbs sampling checked with Geweke's test;
  `prior_sensitivity()` refits across the tightness. A reduced form only. A country left out (no period with every
  variable observed, or too few for the lags) is named with the reason in the summary's notes, the provenance (`left
  out`) and `fit.dropped`; countries at different frequencies are refused. `example_countries()` simulates a panel.
- **German vintages from the Bundesbank's real-time data.** `read_vintages("bbk-rt://Q.DE.Y.A.AG1.CA010.A.I")`
  reads every vintage of a series in the Bundesbank's BBKRT dataflow (German real GDP: 115 since May 2005; production
  in industry: 382 since June 1995), with no key, into the same `VintageTable` as ALFRED's;
  `Dataset.read("bbk-rt://...?vintage=2020-01-31")` reads the vintage in force on a day. Each vintage is the series as
  the Bundesbank published it, dated that day: the early vintages' moving windows of recent years are kept as
  published, not carried forward, and a release whose day the Bundesbank did not record (day 40 or 41) is dated the
  first of the next month, as its `endVintage` places it. The table's units are the latest vintage's, and its source
  lists when the index base changed (1991=100 to 2020=100). Cached for a day like ALFRED's answers; Data → Real-time data →
  Vintages from ALFRED… takes a `bbk-rt://` address without a FRED key.
- **Euro area vintages from the ECB's Real-Time Database.** `read_vintages("ecb-rtd://Q.S0.S.G_GDPM_TO_C.E")`
  reads every vintage of an RTD series since January 2001 (euro area GDP: about 210), with no key, into the same
  `VintageTable` as ALFRED's, so revision analysis and real-time backtests work on euro area data;
  `Dataset.read("ecb-rtd://...?vintage=2020-01-31")` reads the vintage in force on a day. The ECB's history of each
  observation (`includeHistory=true`) is turned into vintages period by period, so publications that restated only
  some periods, and values withdrawn and published again, are kept as published. Cached for a day like ALFRED's
  answers; Vintages from ALFRED… takes an `ecb-rtd://` address without a FRED key.
- **Vintages of the OECD's revisions database.** `read_vintages("oecd-rev://USA.Q.B1GQ_Q")` reads every monthly
  edition since February 1999 of a series of the OECD's short-term economic statistics revisions (formerly the MEI
  original release data and revisions database: GDP and its components, prices, production, the labour market, money,
  trade and the composite leading indicator, for the OECD's members and others), with no key, into the same
  `VintageTable`. Each edition is dated the last day of its month, so a real-time backtest never uses one before it was
  out; `Dataset.read("oecd-rev://...?vintage=2009-03-31")` reads the edition in force on a day. Cached for a day like
  ALFRED's answers; Vintages from ALFRED… takes an `oecd-rev://` address without a FRED key.
- **UK vintages from the ONS's revisions triangles.** `read_vintages("ons-rt://ABMI")` reads UK quarterly GDP
  growth as published every month since 1992, `ons-rt://ABMI_ANNUAL` its annual growth, and `ons-rt://MGDP` and
  `ons-rt://MGDP_3M` monthly GDP's growth (month on month, three months on three) since July 2018, with no key, into
  the same `VintageTable`; and the ONS's other triangles by name (57 in `pymetrix.ext.ons_rt.TRIANGLES`): GDP per
  head and nominal GDP, the expenditure and income components, business investment, the balance of payments,
  production, manufacturing and services, the unemployment and employment rates, the claimant count, average weekly
  earnings and migration, triangles of one dataset sharing one download. The latest edition's workbook, which holds every vintage, is found from the dataset's page;
  each vintage is dated the last day of the month it was published. `Dataset.read("ons-rt://ABMI?vintage=2009-01-31")`
  reads the vintage in force on a day; cached for a day; Vintages from ALFRED… takes an `ons-rt://` address.
- **Canadian vintages from the Bank of Canada's real-time data.** `read_vintages("boc-rt://GDP")` reads the
  historical data kept with each of the Bank's staff projections (its Staff Economic Projections database, through
  Valet, published with a five-year lag), with no key, into the same `VintageTable`: 22 variables, from real and
  nominal GDP and its components to the CPI, the unemployment rate and interest rates, each quarterly since the 1970s
  or 1980s. Each projection's forecasts are left out and it is dated its quarter's last day.
  `Dataset.read("boc-rt://GDP?vintage=2009-06-30")` reads the vintage in force on a day; cached for a day; Data → Real-time data →
  Vintages from ALFRED… takes a `boc-rt://` address.
- **Statistics Canada's GDP vintages.** `read_vintages("statcan-rt://GDP")` reads every release of Canada's GDP
  since November 2012 from StatCan's vintage tables (expenditure-based and income-based, quarterly; monthly GDP by
  industry since March 2015), with no key, into the same `VintageTable`, each release dated the day it came out: the
  usual series by name (`statcan_rt.SERIES`: GDP, GDP_NOMINAL, the components, GDP_INCOME, GDP_MONTHLY, ...), any
  other by its table and coordinate (`statcan-rt://36100431/1.1.1.10`). `Dataset.read("statcan-rt://GDP?vintage=2020-06-30")`
  reads the release in force on a day; cached for a day; Data → Real-time data →
  Vintages from ALFRED… takes a `statcan-rt://` address.
- **What the six vintage readers share.** `read_vintages` takes `?vintage=`, `?start=` and `?end=` in the address as
  the arguments of the same names (given both ways, they must agree). `Dataset.read(...?vintage=)` records the day asked
  as `meta.vintage["date"]` and the vintage found as `meta.vintage["resolved"]`, as `fred://` does, so a step replays
  the same edition. An unknown series is a `NotFoundError` and a vintage that is not a day a `SpecificationError`. The
  licence or terms of each source are kept with the table (`license`) and in each series' source line; the guide's
  Real-time data section gives each provider's terms.

### Removed (breaking)

- **`growth_at_risk` and `GrowthAtRisk`, and their recorded call (`pymetrix:growth_at_risk`).** `at_risk` replaces
  them, with no alias: write `at_risk(data, outcome, regressors, horizons=...)`. `AtRisk.at_risk()` names its
  quantile column `at risk` (`GrowthAtRisk.at_risk()` said `growth at risk`; the quantile nowcasts' still does). A saved project holding a
  `GrowthAtRisk` result or a recorded `growth_at_risk` call still opens, but that step is kept in the History marked
  as removed and not run (with the steps that use its result), saying that it was removed in 0.1.0a31 and that `at_risk`
  replaces it (the desktop app says so in a note, *Steps no longer in pymetrix*, not *Plugins needed*); refit with
  `at_risk`. The dialog (Estimate → VARs and local projections → At risk…, formerly Growth at risk…) is now the step `pymetrix:fit_at_risk`
  (schema 1); steps saved under `pymetrix:fit_growth_at_risk` are kept and marked the same way, and there is no
  migration of its `predictors` or `growth` fields. The project file is unchanged unless saved, and saving writes the
  removed step back as it was.
- **pymetrix-finance: its own `risk.kupiec` and `risk.dynamic_quantile`.** The VaR backtests (`RiskForecast.backtests`)
  use `kupiec` and `dynamic_quantile` from `pymetrix.extension` (extension API 1.19, additive), which return a
  `TestResult`, so the next pymetrix-finance needs pymetrix 0.1.0a31 (API 1.19). The backtest table's numbers do not
  change.

### Changed

- **Get data searches within a DBnomics dataset.** Choosing a dataset in the tree, or a dimension, code or series
  inside one, or opening a dataset found, sets DBnomics' Source facet to that dataset (`DBnomicsCatalogue.source_of`,
  which the dialog did not use), so a search then finds the dataset's series rather than every provider's datasets;
  a provider, or Source All datasets, searches them all again. Before, only code could search one dataset
  (`search(text, {"source": "IMF/CPI"})`). Tested on recorded responses only.
- **Every product `a*b` in a formula says what it is.** `a*b` stays one regressor, the product alone; R's `a*b` is
  `a + b + a:b`. A `FormulaWarning` now says so for every product of two series, not only one whose factors are
  missing from the formula, and names how to write R's meaning (`a + b + a*b`). The note is kept in each fit's
  provenance (`fit.provenance.warnings`), so the summary's Warnings line, the result's window in the app and reports
  show it, as a sum in parentheses `(a + b)` now does too. Estimates are unchanged. The guide has a section on it
  (Products and sums in a formula).
- **`params.interval()` follows the summary's distribution, everywhere (results change for MIDAS):** Student's t on the residual degrees of
  freedom where the summary's p-values use t (least squares, quantile and robust regression, MIDAS, a statsmodels
  result that reports t), the normal elsewhere. MIDAS used the normal. Checked against statsmodels' `conf_int` for
  OLS, QuantReg and Logit. The guide's "(normal critical values)" is replaced by the rule.
- **EViews programs (pymetrix-eviews): `for` loops step as EViews's reference says (results change).** The body runs with the start
  value unless it is already past the end, and the loop stops once the variable is past the end; after the loop the
  variable holds one step past the last value, the start value when the loop ran zero times, and its value at
  `exitloop`. The script sets that value after the loop (`i = 4  # as EViews leaves it after the loop`). Bounds and
  steps that are not whole numbers are translated (`for !x = 0.5 to 2` runs 0.5 and 1.5; `step 0.25`), known when
  translating or only as the program runs, with `eviews_loops.Steps(start, end, step)`, which counts start + k × step
  without rounding drift. `eviews_loops.whole` stays for scripts translated before. Needs pymetrix 0.1.0a31, whose
  script writer puts that line after the loop's body.
- **EViews programs (pymetrix-eviews): division by zero gives NA (results change).** In a series made or a statistic taken, `a/b`
  becomes `iif(b == 0, na, a/b)` (`series q = x/(x > 3)` → `q="iif((x > 3) == 0, na, x/(x > 3))"`), so the
  translation gives NA where EViews does; a divisor that is a nonzero number stays as written. pymetrix's own
  expressions are unchanged (`x/0` is inf). An estimated equation's terms keep the note on the difference.
- **Fernández and Litterman build their covariance in closed form**, without inverting a matrix: the same results
  (still matched to tempdisagg), with Litterman over 360 months about twice as fast and half the memory.
- **`reconcile` refuses chain-linked volumes (results change: refused where it ran).** Components or a total that are chain-linked volumes
  (`Variable.prices` chained) do not add up; reconcile at current or previous-year prices, then chain-link.
- **`TemporalDisaggregation(conversion=)` now defaults to `None` (results change for stocks and rates),** the conversion from the
  low-frequency series' `Variable.measure`: a stock is disaggregated so its last month (or quarter) equals the value,
  a rate, index or ratio so its average does, where before every series was summed unless told otherwise. A series with
  no measure (and flows and counts) is still summed, so most calls are unchanged; `provenance.resolved["conversion"]`
  says which rule applied. Scripts the dialog writes from now on keep `conversion='sum'` explicitly. (The design note proposed
  refusing a series with no measure; that would have broken nearly every call, so it is summed, with the reason
  recorded.) Scripts from 0.1.0a30's dialog left `conversion` out when it was "sum"; on a stock or a rate they
  now give a different series unless `conversion="sum"` is added.

### Fixed

- **Combined nowcasts no longer use outcomes not yet published (results change; the bug was in 0.1.0a30).**
  `combine_forecasts` of nowcast backtests (`NowcastBacktest.as_backtest()`, whose origins are days and whose horizons
  are days from the quarter's end) decided which outcomes were known by subtracting the days from the quarter: at 30
  days before the quarter's end the first day's weights used every outcome in the backtest, and at the quarter's end
  each nowcast was weighted with its own outcome. An outcome now counts as known from the day after the end of the
  period `publication_lag` periods after its target (new setting, default 1: a quarter's outcome once the next
  quarter has ended), and rows are taken in the order of their days. The inverse-MSE and regression weights, the
  anchor weight (`anchor=`) and the guards (`guard_loss`, `guard_spread`) of combined nowcasts all change; backtests
  whose origins are periods are unchanged, and `publication_lag` does not apply to them. In Forecast → Evaluate → Combine
  forecasts…, the advanced **Publication lag** sets it; it shows only when a backtest chosen has days as origins, and the script
  records it when it is not 1.
- **At risk: a skewed-t fit no longer sticks where the previous period's ended (results change; as in 0.1.0a30's
  `growth_at_risk`).** `at_risk` starts each period's fit
  from the previous period's parameters; when those had reached the edge of their range (nu at 60), the search could
  not move, alpha ran to its bound and the period's quantiles were missed (on a simulated growth-at-risk series, 22 of
  160 periods at four quarters, one 5% quantile 0.18 above its target and its expected shortfall -1.06 against -3.33).
  The start is now kept off those edges; the fits match a fresh fit of the same quantiles. Periods that were affected
  get new skewed-t parameters, tail measures and term structures.
- **At risk: a regressor named like a generated coefficient name** (a series called `x1` beside an expression) no
  longer gives two coefficients the same name, which failed (`repeated terms`, or a shape error on a panel).
- **Data → Transform → Temporal disaggregation… checks its inputs before OK:** it refuses Denton with more than one
  indicator and names series missing from the low- or high-frequency data, which were found only when the step ran.
- **A project opens when a service it reads cannot be reached.** A step that reads from the network and whose data the
  project does not keep (a vintage read: `read_vintages`, Vintages from ALFRED…) is run again on opening; offline,
  with no cached answer, opening failed with the reader's error. The step is now kept not run, with a note naming the
  host ("reopen online or press Compute") and a `StepNotRun` warning; the steps that use it wait with it, and the
  rest of the project opens as saved. Keeping a copy of vintage reads in the project is planned.
- **A slow load reopens from the project's copy.** A load that took 2 seconds or more (a connector's large answer:
  hkma://, mof://, a long FRED read) was deferred when the project was opened in Manual mode and its saved result
  was not taken (another release, another user), and Compute then read the service again: offline it failed, online
  it brought data revised since. It is now taken from the copy the project keeps, as a fast load is.
- **A table field's last cell keeps its commas.** A learner race reopened from History (or a table filled from a
  saved step) cut its settings at the first comma, so `alpha=[0.01, 0.1]` came back as `alpha=[0.01` and OK failed
  with "could not read the options". The last cell now keeps the rest of the row (`pymetrix.forms.table_rows`).
- **A penalised fit with no residual degrees of freedom no longer fails.** An elastic net (or another penalised
  learner) keeping as many coefficients as observations, as in the early windows of a backtest with many regressors,
  raised `ZeroDivisionError` computing the standard error of the regression; that and the adjusted R-squared are now
  missing when the residual degrees of freedom are zero or fewer, and the backtest runs.
- **A script written from a project opened with steps kept unrun gives each one's own reason** (a missing plugin, a
  removed step, a result that could not be made), not always "its typed code is not trusted".
- **The quantile-process plot's band uses the summary's critical values (the plot changes).** `QuantileProcess.plot()` drew each
  quantile's band with the normal's critical value while its fits' summaries and `params.interval()` use Student's t
  on the residual degrees of freedom; the band is now each fit's `params.interval(alpha)`, so the plot and the table
  agree (slightly wider: 1.6500 rather than 1.6449 at 90% with 298 residual degrees of freedom). Checked against statsmodels'
  `QuantReg.conf_int`.
- **A superior predictive ability test records its chosen outturn in its provenance.** With Outturn chosen, the
  result's details said which outturn the losses use but its provenance did not; `provenance.spec["outturn"]` now
  does, as a backtest rescored on a common outturn records it.
- **`fred://` reads through FRED's web service when there is an API key, and says what to do when FRED refuses the
  anonymous download.** Since about 19 December 2026 FRED's site answers its public graph download
  (`fredgraph.csv`) with "403 Access Denied" to programs, so `Dataset.read("fred://GDPC1")` without a key failed with a
  bare `HTTP 403 Forbidden`. With a FRED API key (`FRED_API_KEY`, `connectors.set_api_key("fred", ...)`, a key typed in
  Data → Get data… or one remembered in the keychain) `fred://` now always reads through FRED's official web service
  (`fred/series/observations`, and `fred/series` for the title, units, frequency, seasonal adjustment and last update,
  kept as the series' `description`, `units` and `extra["fred"]`, and the series' `adjustment` set from FRED's SA,
  SAAR, SSA or NSA, where it was always `nsa`); a vintage (`?vintage=`) is ALFRED's real-time period
  of that day. The values, periods, frequency, missing values, sample limits, names, sources and vintages are the same
  as by the download. Without a key the download is still tried, and when FRED refuses it (HTTP 403, or an Access
  Denied page) `fred://` and Get data… raise `FredDownloadRefused`: FRED refused the anonymous download; get a free key
  and set `FRED_API_KEY` or enter it in Data → Get data… (kept for the session only unless remembered in the keychain).
  The key is never written to provenance, a cache, a script, a project, a log or an error. ALFRED's vintage download
  (`alfredgraph.csv`) gets the same treatment. The live FRED checks read with `FRED_API_KEY` and report the anonymous
  downloads separately, a refusal as skipped.
- **A data service that stops answering part-way is a failed request, not a crash.** A read that timed out escaped
  as a bare `TimeoutError`, where every other failed request is a `ConnectionError`; so when the OECD's category
  schemes timed out (they can take minutes and then fail), Data → Get data… could not list the OECD's dataflows at
  all. It now says the service did not answer in time, and the dataflows are grouped by name as for a provider with
  no categories.
- **Diebold-Mariano on nowcast backtests allows for overlapping errors (results change).** `scores()` and `compare()` ran the test with
  horizon 1 at every number of days, so a forecast made in the quarter before its target (2 quarters ahead: with the
  default `days=(-180, 30)`, every day up to about 90 days before the quarter's end) ignored the overlap of
  consecutive quarters' errors. The test now uses h, the quarters ahead (at most, at that number of days): h − 1 lags
  in the variance and h in the Harvey-Leybourne-Newbold correction. `as_backtest().compare(...)` refused every horizon
  of 0 days or less ("the horizon must be 1 or more") and would have taken a positive number of days as the lags; the
  `Backtest` it gives now has a `steps` column of quarters ahead, which `compare`'s tests use. `quarters_ahead` is in
  `pymetrix.nowcast_backtest`.
- **Backtests and dynamic forecasts of a shrinkage fit with a transformed left-hand side.** A `Lasso`, `Ridge` or
  `ElasticNet` fit of an equation such as `dlog(c) ~ dlog(c)[-1]` is forecast dynamically by simulation, which drew the
  coefficients from their covariance; a shrinkage fit has none (no standard errors), so its dynamic forecasts and
  `backtest` raised "has no coefficient covariance to draw from". The simulated paths now carry the shocks alone: the
  standard deviation, interval and densities reflect the residual variance only, as with `coefficients=False`, and the
  forecast's `meta.extra["coefficients"]` says that parameter uncertainty is left out (also on the analytic route, as
  for `gc ~ gc[-1]`, where it was already left out). A backtest records the same in its provenance
  (`provenance.spec["parameter uncertainty"]`, with the origins where it applies unless it is all of them), and its
  evaluation and density-score tables (`summary()`, `evaluation()`, `density_accuracy()`) add it to their notes. No
  number computed before changes; the backtests of shrinkage fits with a plain left-hand side, which ran before, now
  carry this provenance entry and note.
- **The Deutsche Bundesbank's data and structures are read.** Its SDMX-CSV came in German, separated by semicolons,
  so no observations were found; pymetrix now asks for English (`Accept-Language: en`), which gives commas and the
  English titles, and still reads an answer separated by semicolons. A dataflow's structure (`structure("BBK/BBEX3")`)
  is asked for in two steps, the dataflow and then its data structure, without the `/latest` version the Bundesbank
  answers with 404, because it ignores `references=` on a dataflow.
- **The ILO's and the UN's examples read again.** The ILO replaced its unemployment-rate dataflow with
  `DF_UNE_2EAP_SEX_AGE_RT` (the ILO's modelled estimates, measure `UNE_2EAP_RT`), and the UN's SDG database now wants a
  code or an empty place for each of its 15 dimensions and writes under five years as `Y0T4`
  (`sdmx://UNSD/IAEG-SDGs,DF_SDG_GLH/A.G.SH_DYN_MORT.242._T.Y0T4.........`). The guide, the how-to page on Get data
  and the tests use the new addresses, and the tests read the Bundesbank's, the ILO's and the UN's recorded answers.
- **Minimum-RSS temporal disaggregation used the wrong criterion (results change).** `chow-lin-minrss` and `litterman-minrss` chose rho
  by minimising the low-frequency residuals' plain sum of squares, u'u, a criterion no published method uses; on
  typical data it pushes rho to the bottom of its range (the help said "which often drives it to zero"). They now
  minimise the GLS-weighted sum of squares u'V^-1 u, as R's tempdisagg does: for Chow-Lin with V from the AR(1)
  correlation matrix (tempdisagg's `chow-lin-minrss-ecotrim`), for Litterman with its own covariance. Found by the
  new check against tempdisagg (below): on its test data the old criterion gave rho 0.000002 where tempdisagg's is
  0.7558. With soft constraints the scale of the residuals cannot be concentrated out, so there is no weighted RSS to
  minimise: `soft=` with a min-RSS method now needs a fixed `rho` (the dialog hides *soft* for these methods).
- **`seasonal()`, `C()` and `fe()` in a disaggregation formula were dropped without a word (results change: refused
  where they were ignored).** `TemporalDisaggregation("y ~ x
  + seasonal()")` fitted `y ~ x`, and `fe(g)` also dropped the constant. They are now refused, with the reason:
  seasonal dummies aggregate to the constant (every year has each season once), so the seasonal pattern must come
  from the indicators or from Denton in seasonal differences; other dummies can be given as indicators (`step()`,
  `pulse()`). Lags (`x[-1]`), differences (`d(x)`) and interventions are tested to equal the same indicators built
  by hand.
- **A disaggregation's rho at the end of its search range, and a small sample, are in `provenance.warnings`.** The
  rho note was only in `provenance.messages` and the summary; a regression method fitted to fewer than 10
  low-frequency values now says the estimates are imprecise, in the warnings and the summary's notes.
- **`MixedFrequencyBVAR` names a series with no values** in its refusal.

### Validation

- **Temporal disaggregation against R's tempdisagg 1.2.0.** `tests/test_disaggregation_tempdisagg.py` compares
  Chow-Lin (maximum likelihood with one and two indicators, minimum RSS and fixed rho; sums, averages, first and last
  values; annual to quarterly and quarterly to monthly), Fernández, Litterman (maximum likelihood, minimum RSS, fixed
  rho) and Denton-Cholette (additive and proportional) with tempdisagg's recorded output: the series (extrapolated
  quarters included), coefficients, standard errors and rho agree to 1e-7 of the series' level and 1e-5 relative.
  The data are synthetic and made by `tests/fixtures/reference/tempdisagg_reference.R`, which records only
  tempdisagg's numbers (GPL-3; nothing is imported or copied). Two of tempdisagg's methods have no counterpart, and
  the tests say so: `chow-lin-minrss-quilis` (V from the covariance matrix) and the original `denton` (pymetrix's
  Denton is the Cholette variant).
- **Reconciliation against the IMF QNA Manual.** `reconcile(method="denton")` reproduces Examples 6.6 and 6.9
  (three components, their annual benchmarks and an independent quarterly total; the inputs transcribed in
  `tests/fixtures/reference/imf_qna_2017.json`), and the two-step procedure, univariate Denton then
  `reconcile(method="relative")`, Examples 6.7 to 6.9.
- **At risk against R's sn, quantreg and atRisk.** `tests/test_at_risk.py` checks the skewed t's quantiles,
  distribution function, expected shortfall and longrise and moments against R's sn 2.1.3 at the 188 skewed-t fits
  atRisk 0.2.0 ships for the US and five more (to 1e-6 of the scale or better), and recovers those fits' quantiles;
  the skew normal against sn's qsn; the exact quantile regression against quantreg 6.1's `rq` at seven quantiles
  (objective to 1e-8, coefficients to 1e-6) and, with inflation at risk's constraint, against its `rq.fit.fnc`
  (objective to 1e-7, ours never larger). The outputs are recorded by `tests/fixtures/reference/at_risk_reference.R`
  on synthetic data; no NFCI or atRisk data are committed. Where R and atRisk are installed, a further test compares
  with atRisk's own US example live.

### Plugins

- **pymetrix-r and pymetrix-text are in `[all]`.** Both are on PyPI (0.1.0a1), so `pip install "pymetrix[all]"`
  now installs them. pymetrix-ha (numba) and pymetrix-official-stats (its QNA round needs this release) stay out for now.
- **pymetrix-official-stats: reconciliation in the QNA round.** `QNARound(reconcile="two-step")` or `"denton"`, with
  `compile_qna(..., controls=)` (independent quarterly current-price estimates of totals, a column named after each),
  makes a total's components add up to its control every quarter while keeping their annual benchmarks, at current
  prices before deflation: two-step benchmarks each aggregate by its own method then balances by relative least
  squares (the IMF QNA Manual's Examples 6.7 and 6.8); denton benchmarks and reconciles in one step by multivariate
  proportional Denton (Example 6.6; the indicators must be on the scale of the values, and the provenance says when
  one is not). Both reproduce the Manual's examples through `compile_qna`. The round dialog has a *Reconcile with
  control totals* choice, the compilation dialog *Control totals*, and the result a *Reconciliation* view.
- **pymetrix-official-stats: Cholette-Dagum benchmarking in the QNA round.** `QNAAggregate(method="cholette-dagum")`
  (and `cholette-dagum` in Compile → QNA round…) benchmarks an aggregate's indicator with core's proportional
  Cholette-Dagum method: an AR(1) error with the IMF QNA Manual's parameter 0.84 for quarterly data, fixed rather than
  estimated, and the historical BI ratio as the bias. The round's provenance records rho, that it is fixed, and the
  bias. Checked through `compile_qna` against the Manual's Example 6.3 (p. 101) to the decimals printed: the sixteen
  benchmarked quarters (2013 extrapolated), the quarterly BI ratios, the annual sums and the historical BI ratio. The
  method was left out while the plugin supported pymetrix releases before 0.1.0a26.
- **pymetrix-official-stats: the expenditure side of GDP, quarter by quarter.** A worked example and test on the
  package's simulated QNA data: each expenditure component disaggregated from its indicator, reconciled with an
  independent quarterly GDP at current prices through `Constraints` (imports with a minus sign) and the fits'
  covariances, keeping every annual value; then chain-linked, where the components no longer add up and the identity
  is refused. See the package README.

### Development

- **The live checks expect what the providers now publish:** the ILO's new dataflow; the UN's 15-dimension key, found
  by searching for "SDG" (its dataflow is named "SDG Harmonized Global Dataflow"); Papua New Guinea's annual inflation
  from the Pacific Data Hub, where Fiji has a single value in 2015-2020; the Bundesbank's structure's dimensions and
  English title; and no units for the IMF's CPI, whose UNIT the IMF leaves empty.
- **The uncaught-error hook's tests no longer depend on the order the tests run in.** They ran the whole Qt event
  queue, so an error left pending by an earlier test reached the hook under test; they now deliver only the hook's
  own queued call. For that, the hook passes each error to the GUI thread through a slot on its own Qt object (on
  PySide6 6.6 a plain function's queued call is posted elsewhere); what the app offers is unchanged.

## 0.1.0a30: a security fix, checks against outside references and users' journeys, and consolidation (18 December 2026)

A release of checks and consolidation. The main changes, each detailed in its section below:

- **Security:** matrix expressions are evaluated from an allowlist of operations. Upgrade before opening projects from
  others.
- **Validation and release gates:** more results checked against outside references (statsmodels, scikit-learn,
  linearmodels, lifelines, rdrobust, R's csdid and drdid, ruptures), and the journeys users take most often run end
  to end three ways (the app's commands, the script, the reopened project) before each release.
- **Checks in CI:** lint (ruff and mypy), test coverage, tests kept off the network, and the data connectors checked
  against the live providers once a week.
- **Consolidation:** sixteen decisions from an audit of the existing features: one dialog per job (Calculate series,
  Release calendar, Get data, and four other merges), shorter menus, a year as a span's end meaning its last period,
  numeric levels of `C()` in numeric order, formulas that R or Stata read differently said so, bad arguments refused,
  pymetrix's errors in one module, statistics on the usual conventions, the band dialogs on each model's defaults,
  and the names deprecated before the first public release removed.
- **A newer version, in the app:** the desktop app says when a newer pymetrix or plugin is out, and installs it.
- **API by object:** a page on the documentation site for each public class, with what returns and accepts it.
- **Plugins:** pymetrix-eviews 0.1.0a5, pymetrix-macro 0.1.0a4, pymetrix-finance 0.1.0a6, pymetrix-seasonal 0.1.0a3,
  pymetrix-guide 0.1.0a4, pymetrix-assistant 0.1.0a3 and pymetrix-fiscal 0.1.0a3; the first releases of pymetrix-ha,
  pymetrix-official-stats, pymetrix-r and pymetrix-text (0.1.0a1).

**Results that change:** a year written as a span's end on sub-annual data now takes the whole of that year (8
quarters for `("2001", "2002")`, where it was 5); numeric levels of `C()` are ordered as numbers, which can change the
base and so the coefficients' names and values; `y ~ -1 + x` has no constant; Breusch-Godfrey on an equation without a
constant uses the uncentred R-squared; least-squares `params.interval()` uses Student's t; the band dialogs (Impulse
responses, Variance and Historical decomposition) follow each model's own defaults; Calculate series keeps a series up
to date by default; the spatial robust LM tests with a constant alone are missing; pymetrix-r fits `lm(y ~ -1 + x)`
without an intercept. See Changed and Fixed.

### Added

- **A newer version, in the app:** once a day, when it opens, the desktop app asks pypi.org in the background whether
  a newer pymetrix or installed plugin is out (only the plain request for each package's page: nothing about you or
  your work is sent). A bar at the top of the workspace names the new version and the one you have, with **What's
  new** (that version's section of the changelog), **Install and restart** and **Not now** (that version is not
  mentioned again). Install and restart closes the app, asking about unsaved work first, runs one `pip install
  --upgrade` for pymetrix and its outdated plugins with the Python the app runs on, and starts the app again with the
  project that was open; if pip fails, the app starts as it was and shows the error with **Copy command**. In a clone
  (`pip install -e`) the button is **Pull the latest code** (`git pull --ff-only`, as `--latest` does); in a conda
  environment or a folder you cannot write to, nothing is run and the command is shown to copy. **Help → Check for
  updates…** asks at once and says what it found, or why PyPI could not be reached. Switched off with **Check for a
  newer version on opening** in **Edit → Preferences…** or `PYMETRIX_NO_UPDATE_CHECK=1`; the first check says so.
- **API by object on the documentation site** (Reference → API by object, `classes/` on the site): the same API as
  API by area, by class. A page per public class (704 today: pymetrix's, the extension API's and the first-party
  plugins'), with its signature, docstring, methods and properties, a link to its area page, what it inherits from
  and what inherits from it, and two lists worked out from the type annotations by griffe, nothing imported:
  **Returned by** (the public functions, methods and properties whose return annotation is or contains the class, as
  in `X | None`, `list[X]` or `tuple[X, Y]`) and **Accepted by** (those, constructors included, with a parameter
  annotated with it). The classes are grouped into families (settings classes and results by area, dialogs,
  connectors and catalogues, session and records, errors, the extension API, each plugin); each family's page has
  Mermaid class diagrams of inheritance and of what methods return, and the index has a line per class. Generated when
  the site is built (`scripts/make_class_pages.py`, called by `scripts/build_docs_site.py`), so a new public class gets
  its page by itself; each area page links to its classes' pages. `tests/test_class_pages.py` checks the relations on
  a small package of its own, that every public class has one page, that the diagrams name only public classes and
  that the links resolve. `mkdocs.yml` adds the `mermaid` fence (pymdownx.superfences; Material renders it, no new
  dependency), lists the class pages under `not_in_nav` and sets autorefs' `resolve_closest`.
- **Use of AI.** An exported report ends, before its appendix, with a statement of how AI was used, when the
  session's record shows any: the steps an AI assistant proposed and a person ran, and the steps an AI agent took
  through the MCP server, each with its code; and, from the assistant plugin, the questions asked, the model, what
  was sent and what became of each proposal. No AI in the record, no section. The statement is recorded with the
  step, so the script (`report.ai_use([...])`) and a reopened project write the same; `ai_use=False` (or Use of AI,
  under Advanced) leaves it out. `pymetrix.commands.report.ai_use_statement(session)` gives the sentences.
- **Steps an AI agent took are marked.** `CommandRecord.agent` names the agent that took a step through the MCP
  server, as `proposed_by` names the assistant that proposed one: saved with the project, shown in History ("by an
  agent") and noted in the script.
- **Coming from R, Stata or statsmodels:** a help topic (and a page on the site, under Getting oriented): formulas as
  R, patsy and Stata write them and as pymetrix does, and those that look the same but read differently.
- **Stability and versions:** a new page under Get started: what is kept stable already (saved projects keep
  opening, renamed names keep working with a warning, stable command identifiers, guarded defaults), what may still
  change before 0.1, and how to pin a version for a course or a project.
- **Coming from another package:** a new page under Get started that gathers the EViews and MATLAB/IRIS/Dynare
  guides, the modelling quickstart and the defaults that differ, and says what exists for Stata and R users.
- **Teaching on the documentation site:** a new Teaching section with an overview for lecturers (the material, how
  students get it, what the app adds, how to write your own), and the course material as pages: the example course's
  lecture notes and Labs 1 to 4, and the forecasting course's overview and six labs. Each notebook is a page of its
  explanations and code, with a link to download it and how to run it; the instructor solutions stay on GitHub. The
  forecasting session, case studies and exercise packs pages move under Teaching.
- **Formulas on the documentation site:** `$...$` and `$$...$$` are typeset by MathJax 3.2.2, served from the site
  itself like Mermaid (THIRD-PARTY-NOTICES.md), so the labs' formulas read as mathematics.
- **Citing pymetrix:** a `CITATION.cff` (GitHub's "Cite this repository"), a "Citing pymetrix" section in the README
  and on PyPI, and a test that keeps the citation's version with the release's.
- **PyPI:** the core and every plugin link the documentation site; PyPI's page lists the plugins.

### Changed

- **A year as the end of a span means that year's last period** on quarterly, monthly or other data more frequent
  than yearly: `span=("2001", "2002")` on quarterly data is 2001Q1 to 2002Q4 (8 quarters), where it was 2001Q1 to
  2002Q1 (5); on monthly data it ends with 2002-12, and `"2002Q1"` as an end on monthly data is 2002-03. This holds
  for `fit(span=)`, `with_sample`, `Sample`, `select(span=)`, `with_series(within=)`, the forecast spans of every
  model, the spans of real-time data and vintages, and row conditions on the time axis: `time <= '2001'` keeps
  2001Q4, and `time > '2001'` starts with 2002Q1 (a date that opens a range, as in `time >= '2001'` or
  `time < '2002'`, was its first period already). Starts, ends written at the data's frequency (`"2002Q1"` on
  quarterly data) and annual data are unchanged, as are heat maps' reference periods and rebasing, which read ends
  this way already. **This changes the results of projects and scripts that wrote a year-only end on sub-annual
  data**: they now use the whole of the last year (more observations in a fit, more periods in a forecast); write the
  last period (`"2002Q1"`) to keep the old sample.
- **Formulas that R, Stata or statsmodels read differently say so.** A product `a*b` whose factors are not also terms
  of their own (`y ~ a*b`) is one regressor, the product, where R and patsy add `a + b` too; a sum in parentheses
  (`y ~ (a + b)`) is one regressor with one coefficient. Each now gives a `FormulaWarning` (`pymetrix.errors`) naming
  what to write instead; both are still estimated as before. Other packages' syntax gets a hint in the error: EViews'
  `x(-1)` (write `x[-1]`), Stata's `L.x`, `L2.x`, `F.x`, `D.x`, `i.g`, `c.x` and `a#b`, R's `a:b` and `I()`, and
  `np.log(x)`. `y ~ -1 + x` now has no constant, as in R (it kept the constant and estimated a term named `-1`).
- **Numeric levels of `C()` are in numeric order**, so the base (the level left out) of levels 2, 9 and 10 is 2, as in
  R, Stata and statsmodels; they were ordered as text, which made 10 the base. **This changes the coefficients of
  saved projects and scripts with `C()` of a numeric series whose levels sort differently as text** (from 10 levels
  up, or levels of different lengths): the base, so the coefficients' names and values (levels 2, 9 and 10 gave
  `C(g)[2]` and `C(g)[9]`, and now give `C(g)[9]` and `C(g)[10]`), and the order of the coefficients; the fitted
  values, residuals and tests of the regression as a whole are unchanged. A later step that names a coefficient that is no longer there
  (`C(g)[2] = 0`) fails with an error naming it: give the old base with `C(g, base=10)`. Text levels are unchanged.
- **Bad arguments are refused, not read as something else.** `forecast(2)` on a fitted SARIMA, theta, STL,
  exponential smoothing or transfer-function model gave the default 8 periods, because the first argument is the data
  (with the regressors' future values); a number, or periods in text or a tuple, there is now a `SpecificationError`
  saying to write `horizon=2` or `span=`. Every band and interval method checks its coverage in one place
  (`pymetrix._api.check_coverage`): a coverage outside (0, 1) is a `SpecificationError`, which says `coverage=0.95`
  for 95%; `FittedVAR.irf(coverage=95)` raised NumPy's bare `ValueError`, and some methods gave quantiles of nonsense
  without an error.
- **pymetrix's errors are all in `pymetrix.errors`.** `ModelError`, `CommandError`, `MigrationError` and
  `ExpressionError` are defined there (and listed in its `__all__`, with `NotSupportedError`, which it left out); the
  old import paths (`pymetrix.models.solvers`, `pymetrix.commands.session`, `pymetrix.commands.registry`,
  `pymetrix.expr`) give the same classes. Matrix expressions and formulas share one `ExpressionError`, where there
  were two of the same name (`pymetrix.matrix_expr.ExpressionError` is now that one), so catching either catches
  both. Nine modules' own errors are now kinds of `DataError` (`VintageError`, `BootstrapError`,
  `ReleaseCalendarError`, `MixedFrequencyBVARError`) or `SpecificationError` (`ComponentBridgeError`,
  `TransformCodeError`, `NowcastRefreshError`, `NowcastBacktestError`, `RealTimeError`); each is still a
  `PyMetrixError` and a `ValueError`, so no `except` clause stops catching it.
- **Statistics follow the usual conventions in three more places.** A few numbers change, most in small samples:
  - **Breusch-Godfrey on an equation without a constant** measures the auxiliary regression's R-squared uncentred
    (1 - e'e/u'u), as Stata's `estat bgodfrey` does, so n R-squared and its p-value change (on `c ~ y - 1` with the
    sample macro data and one lag, 87.09 where it was 86.44); with a constant in the equation, or with
    `auxiliary_constant=True`, nothing changes.
  - **`params.interval()` of least-squares fits uses Student's t** on the residual degrees of freedom, as their
    summaries, p-values and `coefficients()` already did, where it used the normal: the intervals widen by
    t/z (1.98/1.96 with 100 observations, 2.26/1.96 with 10). Coefficient plots (`coefficient_figure`) draw these
    intervals, so they widen too.
  - **An equation without a constant shows "R-squared (uncentred)"** in its summary: its R-squared is 1 - SSR/Σy²,
    as before, now labelled so.
- **Impulse responses, Variance decomposition and Historical decomposition follow each model's own band defaults.**
  Draws and Coverage start empty, which means what the same call from Python means: 500 draws and 0.95 bands for a VAR
  or panel VAR, no bands for a VECM or a Markov-switching VAR, 0.68 bands for a BVAR with stochastic volatility. The
  dialogs gave every model 500 draws and 0.95 bands (Variance decomposition 0.68), so an MS-VAR's responses drew bands
  Python did not and a BVAR-SV's were wider. Steps saved before keep the bands they had: the three dialogs' steps rise
  to schema 2, and a step that left the fields out gets the old values.
- **Data → Calculate series… is the one dialog that makes a series from a formula.** It was **Calculate series (fixed
  values)…**; **Create derived series (keeps formula)…** and **Derived series for each selected series…** did the same
  job and leave the menus. **Keep up to date** (a derived series, which follows its inputs) is now ticked by default:
  untick it for values computed once, as for random draws (`normrnd`) or a formula that uses the series itself, which
  the dialog now says before it runs. **For each** takes a **Named selection** (Data → Select series…) as well as a list
  and wildcards. The step rises to schema 4: a step saved before that left Keep up to date out still makes fixed
  values. The two retired dialogs stay registered, so projects and scripts that use them still run, and Find anything
  finds Calculate series… by their names. The How do I pages that used them now use Calculate series….
- **One Release calendar… dialog, with a Source.** The four dialogs Release calendar from a table…, from FRED…, from
  rules… and from vintages… are one, whose **Source** (a table, FRED, rules or vintages) shows the fields each had;
  each source records the call its own dialog did. Steps saved with any of the four still open and run: the three
  others stay registered out of the menus, and a step saved from a table reads its table, as before. Find anything
  finds the dialog by the old names.
- **Evaluate probability forecasts… also scores two series** (From: series): the forecast probabilities and what
  happened, both in a dataset, as **Binary forecast scores…** did; that dialog leaves the menus.
- **Choice model margins… gives every effect and elasticity of a conditional logit** (Margins of: every effect, with
  0/1 variables, Changes, the means and a panel logit's fixed effect), as **Conditional logit marginal effects…** did;
  that dialog leaves the menus, and a choice logit's Next menu offers **Margins and marginal effects…**. Both retired
  dialogs stay registered, so their steps still run, and Find anything finds the survivors by their names.
- **VAR lag selection… also chooses a VECM's lags** (Model: VECM, with the deterministic case, restricted exogenous
  series and seasonal dummies), as **VECM lag selection…** did; that dialog leaves the menus and stays registered.
- **The forecast-evaluation dialogs take a nowcast backtest.** Compare backtests…, Compare many forecasts…, Superior
  predictive ability…, Combine forecasts… and Plot forecasts and outturns… offer nowcast backtests (Nowcast backtest by
  release day…) beside backtests, so nowcasts can be compared and combined in the app. Each is used as
  `nb.as_backtest()` (origin the day, horizon the days after the quarter's end), which the step's code writes out.
- **The two generalised impulse responses have names of their own.** Estimate → VARs and local projections →
  **Nonlinear impulse responses…** (Koop, Pesaran and Potter's, of threshold, smooth-transition and Markov-switching
  models) was Generalised impulse responses…; in Impulse responses…, Pesaran and Shin's scheme for a linear VAR reads
  **ordering-free (Pesaran-Shin)**. Steps and scripts are unchanged; Find anything finds the dialog by its old name.
- **Shorter menus.** File keeps the ways data comes in together (Load data…, Load from connector…, Refresh
  data…, New dataset…), puts the demo projects and example data in **File → Examples** (Open demo
  project…, Reload demo project, Load example data…), and has **Open result…** beside **Save result…**. **Autosave for
  recovery** moved from File to **Edit → Preferences…** (Recovery). The real-time data tools left Estimate → Mixed
  frequency for a new **Data → Real-time data** submenu: Vintages from ALFRED…, Import vintages…, Revision analysis…,
  Release calendar…, Data as known on a day…, Ragged edge…, Fill the ragged edge… and Realign the ragged edge…. What
  follows an estimate (Coefficient plot…, Quantile process…, Margins…, Bootstrap intervals…, Shapley R-squared…) is in
  **Estimate → After estimation**, and the evaluation of forecasts (Backtest… to Evaluate early-warning signals…) in
  **Forecast → Evaluate**. Help → Report a problem (alpha reviewers)… is now **Help → Report a problem…**. Every
  dialog keeps its name, so Find anything finds each as before; saved projects and scripts are unchanged.
- **Get data is the one place to find series; File → Browse series… is gone.** Data → Get data… now has what only
  Browse series had: the World Bank's countries, chosen in a Countries list (none: all) and read as
  `country=TON;WSM`, and a box in the series key builder that finds a dataflow's codes by the words of their names and
  descriptions. Find anything finds Get data by "browse series". A catalogue (`register_catalogue`) is the one way a
  plugin adds search; `register_searcher` is the plumbing of the bundled catalogues. Projects and scripts are
  unchanged: what Browse series loaded was a `Dataset.read` step.
- **Refusals say what is supported.** Four refusals that said a feature was "planned for build stage" 3 or 5 (ML with
  a family it does not know, a VAR estimated by another method, a panel VAR given `method=`, an identification a VAR
  does not take) now raise `SpecificationError` naming what is taken. `PlannedError` stays for code that catches it.
- **numba's threads follow `set_blas_threads`.** Inside the calculations that hold BLAS to `set_blas_threads`'s
  limit, numba's parallel loops (those of heterogeneous-agent models' libraries, say) are held to it too, when numba
  is imported, and get their own setting back afterwards.
- **Limits are refused as specification errors.** Weights with ARMA errors, GARCH variances or `fe()` terms, `fe()`
  terms in ML and limited dependent variable models, two-way clusters there, `fe()` or `C()` terms in linear GMM, a
  diagnostic test of a weighted fit and an arch-backed forecast with regressors in the mean raised
  `NotImplementedError`, which reads as a crash (the app showed it as one); they now raise `SpecificationError`,
  saying what is taken instead. A translated program's `while` loop that passes its cap stops with a
  `SpecificationError` rather than a `RuntimeError`.
- **The names deprecated in the development builds before the first public release.** The keywords and attributes
  renamed in 0.1.0a9 and 0.1.0a14, each deprecated since with a DeprecationWarning, are gone; code that uses them gets
  a `TypeError` (a keyword) or an `AttributeError` (an attribute). Saved projects, result files, house styles, recorded
  calls and dialog steps with the old names still open and replay unchanged: their migrations stay.
  - Keywords (19): `target=` of `run_test`, `available_tests`, `help_page`, `show_help`,
    `Dataset.write`, `pymetrix.io.write`, `backtest`, `pymetrix_name`, `pymetrix.testing.check_help`, `proxy_impact`,
    `FittedVAR.proxy_svar`, `BMA`, `MaxShare`, `Scenario`, `Call` and `StyleCall`; in the plugins, `smc(target=)` and
    `FittedModel.smc(target=)` (pymetrix-macro), whose entry in 0.1.0a14 promised removal after one release, and
    `optimize_portfolio(target=)` (pymetrix-finance). Write `obj=`, `topic=`, `path=`, `variable=`, `normalise_on=`,
    `outcome=`, `hold=`, `receiver=`, `kind=`, `ess_fraction=` and `target_return=`.
  - Attributes (23): `.target` of equations and their fits, ARDL, SARIMA, theta, STL, exponential smoothing,
    threshold and smooth-transition autoregressions, model averaging, scikit-learn learners, growth at risk, model
    and system equations (`.dependent`), of `ProxySVAR` (`.normalise_on`), `Call` (`.receiver`) and `StyleCall`
    (`.kind`); `.result` and `.model` of ARDL and Markov-switching fits (`.backend_result`, `.backend_model`); and
    `extra["arch"]` and `extra["linearmodels"]` of a fitted equation (`.backend_result`). `Equation.require_target()`
    is gone too (`require_dependent()`).
- **Announced: the names renamed in 0.1.0a23** (one name per concept: `alpha=` as `coverage=`, `reps=` as `draws=`,
  `level`, `covariates`, `predictors`, `replications` and the others listed there), which shipped in public releases
  and still work with a DeprecationWarning, will be removed in 0.1.0b1. Saved projects with them will keep opening.
- **The `jax` extra and `pymetrix.backend`.** The extra installed JAX for a switch (`set_backend("jax")`) that only
  refused; nothing used either. `pip install "pymetrix[jax]"` now warns that the extra is unknown.
- **`.sav` files are no longer taken when dropped on the app's window:** there is no reader for SPSS files, so Load
  data could only fail on one.
- **`!=` in a row condition:** the Samples help topic, the conditions module and known gaps now say that
  `where="x != 4"` keeps the rows where `x` is missing (as pandas does), unlike a formula's `(x != 4)`, which is
  missing there; `x != 4 and x == x` drops them. Nothing changes now; a later release will drop those rows.
- **The Analytical tools page counts pymetrix-text, pymetrix-official-stats and pymetrix-fiscal**: their 21 functions
  and 29 dialogs, in three new rows (Fiscal, Official statistics and Text as data), each with its examples.
- **The maturity column of features.md follows the classes' own tiers.** A class's `maturity` (shown on its help
  page) is the record, and a row of features.md is never more mature than the least mature class or dialog it names
  (`tests/test_features_maturity.py`). Three rows that claimed more were split: EGARCH and TARCH (stable) from
  FIGARCH and APARCH (beta), quantile regression (stable) from the quantile process (beta), and Diebold-Mariano
  (stable) from Hansen's SPA test and binary scores (beta). The DSGE-VAR and heterogeneous-agent dialogs are
  experimental, as their features are (they said beta).
- docs/known-gaps.md lists gaps only. Five stale entries are corrected: there are twenty-five How do I… pages, reports
  have four templates, nowcast bands from past errors have a dialog (Estimate → Mixed frequency → Nowcast with
  bands…), Data → Get data… describes vintages, and the cointegrating-regression bandwidth history is left to this
  changelog. What nowcasting does, provenance, convergence and the documentation moved to features.md; the NUTS
  timings, the results that look wrong but are not and the packaging checks moved to validation.md. Nine pairs of
  entries that said the same thing are merged.

### Fixed

- **Matrix expressions are held to numerical work** (security). A matrix step reruns when a project opens, even when
  the project's typed code is not trusted, and its expression could reach beyond NumPy's numerical functions, so a
  project edited by someone else could act on the computer when opened. Expressions may now use only NumPy's numerical
  functions and the numerical methods of matrices, their factors and NumPy arrays, named in an allowlist; anything else
  is refused, and a project step whose expression is refused is kept, not run, when the project opens. Upgrade before
  opening projects from others.
- **Example notebooks** (the course, the forecasting labs, the chart gallery, the finance tutorial) give every cell an
  id, which nbformat 4.5 requires: nbformat warned that they would be refused. `pymetrix.testing.write_api_reference`
  gives the reference cell an id and keeps it when it rewrites the cell.
- **Install commands with extras are quoted** (`pip install "pymetrix[qt]"`) in the messages, the help, the docs and
  the READMEs: zsh, macOS's shell, read `pip install pymetrix[qt]` as a file pattern and refused it.
- **Catalogues' answers remembered for the session expire** after as long as the disk cache keeps a search (24 hours,
  or `configure_cache(search_ttl=...)`): they were kept until the app closed, so a Get data or Series browser left
  open for days showed what the provider listed when it first asked.
- **`philly://` workbooks with cell comments read.** Their comment boxes are VML, which Excel writes as XML that is
  not well formed, and the workbook check refused them as "not well-formed XML". A VML part is now refused only if it
  declares a DOCTYPE or entities (openpyxl never parses it); every other part is checked as before.
- **Spatial diagnostics with a constant alone** (`spatial_diagnostics(data, "y", [], W)`) gave the robust LM tests,
  which are 0/0 there, as rounding noise: a statistic such as -5e-16 with a p-value of 1. They are now missing values,
  as for a test that is not defined.
- **Annual data read with `freq="A"`** (`Dataset.read(path, time="year", freq="A")`, `Dataset.from_frame(...,
  time=...)`) was refused under pandas 3 with a message blaming the data ("holds 2001 ... not a date or period at
  frequency A"), though `start=` read "A" as "Y" already; a time column now reads "A" as "Y" too.
- **Forecast… with Dynamic unticked for periods after the data's end** gave an empty result and no message (a static
  forecast uses each period's actual lags and regressors, which are not there). The step now stops and says why, with
  the data's last period, and that Dynamic forecasts past it.
- **Rows where naming something the data do not have** (`year` on quarterly data, whose axis is `time`) stopped with
  pandas' `UndefinedVariableError`; it is now a `SpecificationError` that names the axes a condition can use.
- **Object-store addresses are refused at once.** `pymetrix.io.scan("gs://...")` waited over 100 seconds on the
  bucket, and an `s3://` address made pyarrow ask AWS for credentials. `scan`, `fingerprint`, `read_part` and
  `Dataset.read` of Parquet now refuse an address with a scheme (`s3://`, `gs://`, `https://`...) with a `DataError`
  saying that pymetrix reads files on this machine or a mounted drive.
- **Coming from EViews** said `@pch` works as in EViews: pymetrix's `pch` is a percent change (×100), where EViews'
  `@pch` is a fraction (`@pch(y)` is `pch(y)/100`).
- **Brought up to date:** the README's contribution wording matches CONTRIBUTING.md; GOVERNANCE.md and the roadmap
  no longer say pymetrix is not on PyPI; the install page no longer suggests the repository needs access; the pitch
  no longer names an old version; the How do I pages no longer say the walkthroughs come after 0.1.0a1.

### Plugins

- **pymetrix-eviews 0.1.0a5 and pymetrix-macro 0.1.0a4.** Both have needed pymetrix 0.1.0a29 since its release, but
  kept the version numbers of their releases on PyPI, which need 0.1.0a28; each is raised by one pre-release. They
  also carry this release's changes to them, below: the Kalman filter dialog's Start and End on an estimated model
  (pymetrix-macro), and EViews's `testadd`, the notes on divisions, the checked loop bounds and the loops over numbers
  that are not whole (pymetrix-eviews).
- **pymetrix-finance 0.1.0a6, pymetrix-seasonal 0.1.0a3, pymetrix-assistant 0.1.0a3, pymetrix-fiscal 0.1.0a3 and
  pymetrix-guide 0.1.0a4**, each changed since its last release: pymetrix-finance and pymetrix-seasonal follow
  `set_download_limit` (below), and pymetrix-finance drops `optimize_portfolio(target=)` (under Changed);
  pymetrix-assistant adds its part of a report's statement of AI use; pymetrix-fiscal's help and pymetrix-guide's case
  study and messages name the menus as they now are (File → Examples). pymetrix-labbook has only its floor changed
  and stays 0.1.0a3. Every plugin's floor is pymetrix 0.1.0a30.
- **EViews's `testadd` is translated** by pymetrix-eviews: `eq.testadd w z` after a least-squares estimation becomes
  `omitted_variables(eq.equation, data, "w, z", method=eq.method)`, over the sample the equation was estimated on;
  its F is EViews's omitted-variables F. After another estimator, or once the page or sample has changed since the
  estimation, the line is left out, saying so.
- **pymetrix-eviews, divisions and loop bounds:** a translated line with a division now carries a note that where the
  divisor is 0, pymetrix gives inf (or -inf, or NaN for 0/0) and EViews gives NA; the division is kept. A `for` loop's
  bound known only when the program runs (a subroutine's argument, say) is now checked then: a bound that is not a
  whole number stops the script with a `SpecificationError`, where it was cut to a whole number before. The script
  imports `pymetrix_eviews.loops` for this. Translations already saved replay as before; translating again gives the
  new script.
- **EViews programs (`pymetrix-eviews`): `for` loops over numbers that are not whole, and `@right(s, 0)`.** A loop
  such as `for !x = 0.5 to 2` was translated with `int()` around its bounds, so it ran 0, 1, 2 where EViews runs 0.5,
  1.5, and one with `step 0.25` stopped the script with a Python error; such loops are now left out with their reason
  (Python's `range` counts whole numbers). `@right(s, 0)` gave the whole string, where EViews gives an empty one.
- **Start and End for an estimated model's Kalman filter.** Model → Kalman filter… took no sample for an estimated
  model (it filtered the data in full); `FittedModel.filter(span=...)` and the dialog's Start and End now filter
  another sample of its own data, or of the data given (pymetrix-macro).
- **pymetrix-finance and pymetrix-seasonal follow `set_download_limit`.** The French data library's files and
  JDemetra+'s libraries were capped only by `PYMETRIX_MAX_DOWNLOAD_MB`; they now read the limit the core's connectors
  use (`pymetrix.ext.connectors.download_limit`), so a limit set for the session holds there too, and a download
  over it raises `DownloadTooLarge`, as the connectors do.
- **pymetrix-ha, pymetrix-official-stats, pymetrix-r and pymetrix-text are ready for their first release** (0.1.0a1
  each, tags `pymetrix-<plugin>-v0.1.0a1`): each builds, passes `twine check`, and its README and the docs say how to
  install it from PyPI (`pip install "pymetrix[ha]"`, `[official-stats]`, `[r]`, `[text]`). None is in `[all]` until
  it is on PyPI, and pymetrix-ha stays out of it after (numba). pymetrix-psets stays unpublished, since PSETS is
  private; its version is now an alpha, 0.1.0a1, as every other plugin's is.
- **pymetrix-r reads a leading `-1` in a formula as R does:** `lm(y ~ -1 + x)` and `y ~ x + -1` are fitted without an
  intercept (`y ~ x - 1`), not with a regressor named `-1` beside the constant, which pymetrix refused as collinear.
  A term taken out with a leading minus (`y ~ x + -z`) is left out, saying so.
- **R scripts (`pymetrix-r`): `scale()` and `cumsum()` after `group_by`.** In a grouped `mutate`, `scale(x)` was
  translated as the standardisation over every row, where R standardises within each group; it is now
  `(x - mean(x, by=g))/sd(x, by=g)`. A grouped `cumsum(x)`, which R sums within each group, was translated as one
  running sum over every row; it is now left out with its reason, as pymetrix's `cumsum` takes no `by=`. A complex
  number such as `2i` lost its `i` (`2i * x` became `2 * x`); it is now left out.
- **R scripts (`pymetrix-r`): formula operators read as arithmetic.** In an R model formula `(a + b)^2` is
  `a + b + a:b` and `x^2` is `x`, `a/b` is `a + a:b`, and `a*b*c` or `(a + b)*c` cross every term; these were
  translated as one regressor, a power, a ratio or a product, a different model with no note. They are now left out
  with the reason (write the terms out, or `I(x^2)` for arithmetic, which translates as before).
- **Extension API 1.18 (additive):** `CommandRecord.agent`, `Report.ai_use`, and the `ai_use` group (`AIUseNote`), where
  a plugin adds its sentences to the statement. The assistant plugin adds its own when the installed pymetrix has it.

### Development

- **The code itself is checked in CI:** a `lint` job runs ruff's bug-finding rules over the repository and mypy over a
  first set of modules (both configured in `pyproject.toml`, each waiver explained there), and the full Linux job on
  Python 3.13 measures test coverage, keeping `coverage.xml` as an artifact.
- **The tests stay off the network:** a test that looks up or connects to any host but this machine fails, naming the
  host, even when the code under test caught the error (`tests/network_guard.py`, for the core's and every plugin's
  tests; requests through a proxy are judged by the host asked for). Dynare's fs2000 example, which the comparison with
  Dynare reads, is fetched once by `scripts/fetch_dynare_examples.py` and kept in CI's cache instead of being
  downloaded by the test.
- **The data connectors are checked against the live providers once a week** (`.github/workflows/live-providers.yml`,
  `checks/live/`): one or two small requests per provider, so that a provider changing its API shows before users meet
  it; see [Releasing](docs/releasing.md).
- **More outside references and the journeys users take most often.** Results are checked against statsmodels,
  scikit-learn, linearmodels, lifelines, rdrobust, R's csdid and drdid and ruptures (`tests/test_outside_references.py`
  and others; docs/validation.md lists them). Release gates 3 to 9 (`tests/test_release_gates_journeys.py`: a CSV to a
  report, a VAR, every bundled demo, forecast evaluation, a nowcast and its news, samples set every way, an untrusted
  project) each run three ways, through the app's commands, as the session's script and as the saved project
  reopened, and must agree; docs/releasing.md adds ten minutes of checks by hand on Windows before each tag.

## 0.1.0a29: Get data, more data sources, probability backtests and a session for teaching forecasting (17 December 2026)

The main additions, each detailed in its section below:

- **Data → Get data…:** one dialog to browse, search and read every store's series (SDMX, FRED and ALFRED, the World
  Bank, DBnomics, `philly://`, PSETS), through catalogues that plugins can register (extension API 1.17); API keys
  kept in the system keychain.
- **Data:** SDMX connectors for the Australian Bureau of Statistics, the Deutsche Bundesbank, the ILO and the UN
  Statistics Division; vintages from the Philadelphia Fed's Real-Time Data Set for Macroeconomists (`philly://`), for
  revision analysis and real-time backtests with no key.
- **Forecast evaluation:** a backtest's forecasts drawn against what happened (Forecast → Plot forecasts and
  outturns…), and probability backtests scored by Murphy's decomposition of the Brier score, event forecasts with
  Pesaran and Timmermann's test, and the ROC curve (Forecast → Evaluate probability forecasts…).
- **Teaching forecasting:** a forecast comparison demo (can we tell which forecast of US inflation is best?) and
  [Teaching a forecasting session](docs/teaching-forecasting.md), an instructor's walkthrough for a class of two and a
  half hours; a Treasury yield curve demo on the finance plugin. pymetrix.org tells both as stories.
- **Safer downloads:** every connector's download is capped (200 MB by default), redirects are followed only to the
  web, provider XML with a document type declaration is refused, and the Philadelphia Fed's workbooks are checked
  before they are opened; the connectors' cache is limited in size.
- **Plugins:** pymetrix-finance 0.1.0a5 and pymetrix-seasonal 0.1.0a2 read their downloads within the same limit;
  pymetrix-psets registers a catalogue for Get data.

**Results that change:** the Berkowitz test of PITs no longer cuts PITs far in the tails, so a density missed by more
than 6.4 standard deviations now fails it more clearly (in the forecast comparison demo every density now fails);
probability forecasts of exactly 0.3, 0.6 or 0.7 move up a bin in `Backtest.calibration`; `pesaran_timmermann`
refuses samples in which every forecast or every outcome is the same, where it gave 0.5; `Backtest.plot` draws
forecasts against outturns (the RMSE by horizon it drew before is `plot_accuracy()`); a connector's answer larger than
200 MB is refused. See Changed and Fixed.

### Added

- **Data → Get data…:** one dialog to browse, search and read the series of every store with a catalogue (all but
  Statistics Canada and the Bank of Canada): a source picker, a tree, a search box with facets and counts, results a
  page at a time, a metadata pane (title, units, frequency, source line, licence or terms, last update, ALFRED's
  vintages), a key builder for SDMX dataflows and a basket of series with editable short names (made from the codes).
  Read records ordinary `Dataset.read` steps, shown first as code, and checks every step of the basket before reading
  any, so a basket with one step that cannot run is refused whole, with every reason. Catalogue calls (the SDMX key
  builder's included) run off the interface thread, can be cancelled, and are cached; **Clear cache** forgets them. A
  provider registered with `register_sdmx_provider` is offered at once. The dialog fits a laptop screen (Read and
  Close in view at 1366 by 768), tabs in reading order, keeps the codes in view beside long titles (the full title is
  the cell's tooltip), asks FRED nothing until a key is given, and opens on the source chosen last (kept in the app's
  settings, as the other dialogs' choices are). Its buttons and fields have access keys, each used once (the facets'
  and a table's dimensions' labels take the letters left). Opened from a script without PySide6
  (`get_data_qt.get_data`), it says to install `pymetrix[qt]`.
- **Catalogues (`pymetrix.catalogues`, extension API 1.17):** `register_catalogue(scheme, cat)` beside
  `register_reader`, through the same `pymetrix.io` entry point and trust rules; a `Catalogue` answers
  `children(node)`, `search(text, facets, page, size)`, `facets()`, `describe(code)` and `dimensions(code)`, those
  its store supports. Catalogues for SDMX (every bundled provider, ABS, BBK, ILO and UNSD included), FRED and ALFRED,
  the World Bank, DBnomics and `philly://`, over the existing searchers; pymetrix-psets registers `PsetsCatalogue`.
  File → Browse series… now asks providers through them. Saved requests and data snapshots are the next phase.
- **API keys in the system keychain:** `connectors.remember_api_key("fred", key)` (and Get data's *Remember*) keeps a
  key in the operating system's keychain through the optional `keyring` package; `api_key` finds it there;
  `forget_api_key` removes it. Never in a project, a script, the cache or a log. Without `keyring`, Get data keeps the
  key for the session only and leaves *Remember* unticked.
- **`Dataset.read(..., names={code: name})`** renames series as they are read; Load from connector… has a *Names*
  field for it (a code that holds a comma, such as another agency's SDMX dataflow, takes a name too).
- **Four more SDMX providers:** the Australian Bureau of Statistics (`sdmx://ABS/CPI/1.10001.10.50.Q`, also
  `AUSSTATS`), the Deutsche Bundesbank (`sdmx://BBK/BBEX3/M.USD.EUR.BB.AC.A01`, also `BUNDESBANK`), the ILO
  (`sdmx://ILO/DF_UNE_DEA_SEX_AGE_RT/...`, also `ILOSTAT`) and the UN Statistics Division (`sdmx://UNSD/IAEG-SDGs,DF_SDG_GLH/...`,
  also `UNDATA`: the SDG Global Database and UNdata through data.un.org's SDMX service). Their dataflows are searchable
  in File → Browse series… and Get data, and each dataset keeps the provider's licence or terms of use
  (`meta.license`): CC BY 4.0 for the ABS, the Bundesbank's, ILOSTAT's and UNdata's terms for the others. The
  Bundesbank, the ILO and UNSD are asked for SDMX-CSV by the request's Accept header; the Bundesbank's units, scale and
  English titles are read from its own attributes (`BBK_UNIT`, `BBK_UNIT_MULT`, `BBK_TITLE_ENG`).
- **Vintages from the Philadelphia Fed's Real-Time Data Set for Macroeconomists** (`read_vintages("philly://ROUTPUT")`,
  `Dataset.read("philly://ROUTPUT?vintage=1998Q4")`, `pymetrix.ext.philly`). The Bank's workbook of a variable
  (ROUTPUT, NOUTPUT, P, RCON, EMPLOY, RUC, CPI...) is read with no key into the same `VintageTable` ALFRED gives, so
  revision analysis, `as_of` and real-time backtests (`nowcast_backtest(..., vintages=)`) take it; Vintages from
  ALFRED… with a `philly://` address asks for no FRED key. Each vintage is dated as the RTDSM's documentation dates
  it: a quarterly vintage the 15th of its quarter's middle month (1965Q4: 15 November 1965), a monthly one
  (`?vintages=monthly`) the 15th of its month; `#N/A` cells are missing. The workbook is kept in the ALFRED cache by
  the same rules; the table keeps the RTDSM's units and the Bank's terms (new `units` and `license` fields), and
  `Dataset.read` reads one vintage (a label, or a date: the vintage in force that day) or the latest, with the source,
  units, vintage date and terms recorded.
- **Forecasts and outturns:** `Backtest.plot(variable, horizon)` now draws the forecasts at one horizon against what
  happened, by the period forecast (with the central 90% interval for normal densities, and, for a logit or probit's
  probabilities, the periods of the event shaded); `backtest_figure` puts several backtests' forecasts in one chart
  beside the outturn, with each one's RMSE in the footnote. In the app, a backtest's window has a **Forecasts and
  outturns** view, and **Forecast → Plot forecasts and outturns…** (also under Next in a backtest's window) records
  the chart as a step (with no backtest named, the dialog asks for one). The forecast comparison demo opens on it.
  The RMSE by horizon, what `plot()` drew before, is `plot_accuracy()` and still the **Graph** view.
- **Probability backtests:** a logit or probit backtest's forecasts of a 0/1 event, re-estimated at each origin on
  an expanding or rolling window, are scored by Murphy's decomposition of the Brier score
  (`Backtest.brier_decomposition`, and `pymetrix.stats.murphy_decomposition` for any probabilities), the hit and
  false-alarm rates and Kuipers score of forecasting the event at a threshold with Pesaran and Timmermann's test
  (`event_forecasts`, `direction_test`), and the ROC curve (`roc`, `plot_roc`), beside the Brier, log score and ROC
  area they had. `probability_evaluation` gives them all for one horizon in a table, which **Forecast → Evaluate
  probability forecasts…** records; the backtest's window adds the views Brier decomposition, Event forecasts and ROC,
  and its Tests view the Pesaran-Timmermann p-value (blank at a threshold no forecast crosses). The guide's worked
  example forecasts US recessions a year ahead from the 10-year less 3-month Treasury spread (the finance plugin's
  `treasury_yields` and the NBER's dates); in the recession months of 2001 and 2020 its probabilities are 0.96 and
  0.31.
- **A forecast comparison demo and a session plan for teaching forecasting.** `pymetrix.demo("forecast_comparison")`
  (**File → Open demo project… → Comparing forecasts**) asks whether we can tell which forecast of US inflation is
  best, on the FRED snapshot installed with pymetrix: four rival forecasts of PCE inflation one quarter ahead (the
  prevailing mean, an AR(4), the AR(4) with the output gap, simple exponential smoothing), backtested on an expanding
  window over 2000Q1-2019Q4; Diebold-Mariano cannot tell the mean from the AR(4) (p 0.85) where Clark-West, the test
  for nested models, can (p 0.023); the gap adds nothing; an equal-weight combination has the lowest RMSE (1.63) and
  the best log score; every density fails Berkowitz's test of its PITs (the AR(4) p 0.000005, the pooled density
  p 0.027), on 2008Q4's fall in inflation, nine of the AR(4)'s standard errors below its forecast. Every step is a
  dialog of the Forecast menu, and `live=True` reads the same vintage from FRED. The new docs page
  [Teaching a forecasting session](docs/teaching-forecasting.md) sets up and runs a class of two and a half hours on
  the forecasting course pack's labs F1 and F2 and this demo: installing on Windows, macOS and Linux, getting the
  labs, a command that runs a lab from start to finish (it needs pytest, which pymetrix does not install), timings,
  what to run live, the questions and their answers, the same steps in the app (its menu paths are among those the
  tests follow through the app's menus), and common problems. pymetrix.org tells the demo as a story.
- **A Treasury yield curve demo on the finance plugin** (`pymetrix.demo("treasury_curve")`, "Treasury yield curve"):
  how unusual was the US Treasury curve's inversion of 2022-25, and what does the curve say now? On the H.15
  constant-maturity yields that pymetrix-finance ships (3 months to 30 years, monthly, 1982-2026; `live=True` reads
  the same ten FRED series), every step a dialog:
  - the 10-year less 3-month spread beside the NBER's recessions (`inversion`, the chart the demo opens on): negative
    for 25 months in a row, 2022-11 to 2024-11, the longest run since 1982 (10 months before, 2006-08 to 2007-05), and
    in 30 of the 34 months to 2025-08; at its deepest -1.74 points (2023-05). Each of the four earlier inversions was
    followed by a recession 9 to 17 months after it began; none is dated since this one. By 2026-09 the spread was
    +0.90 points, because short yields fell, not long ones;
  - the yields through the tightening, with the FOMC's decisions marked (`rates`);
  - Nelson-Siegel level, slope and curvature of every month's curve (`curve`): the slope from -2.1 points in 2021-12
    to +2.0 (2023-06), the level from 2.0% to 5.4% in 2026-09, its highest since 2004;
  - a dynamic Nelson-Siegel model by the Kalman filter on 2000-2026 and its forecast of the curve a year ahead
    (`dns`), a statistical benchmark rather than the market's expectation.

  Without pymetrix-finance the Start window says "Requires the finance plugin." and how to install it. pymetrix.org
  tells it as a story.

### Changed

- **Downloads are capped at 200 MB** (`pymetrix.ext.connectors.download_limit()`): every connector (FRED, the World
  Bank, the SDMX providers, DBnomics, Statistics Canada, the Bank of Canada, philly://) and ALFRED reads an answer in
  chunks and stops, with an error naming the address and the limit, once it is larger (or says it will be): a
  `DownloadTooLarge`, through the connectors' cache too. `set_download_limit(mb)` or `PYMETRIX_MAX_DOWNLOAD_MB` sets
  another. Connectors fetch only https:// and http:// addresses, and `register_sdmx_provider` takes only those.
- **Provider XML is parsed with no document type declaration:** an SDMX answer (data, dataflows, categories, code
  lists) that declares a DOCTYPE or entities is refused before anything is expanded (`pymetrix.ext.safe_xml`).
- **The Philadelphia Fed's workbooks are checked before they are opened:** one that would unzip to more than 256 MB
  or into more than 1,000 parts, or whose XML declares a DOCTYPE, is refused (`philly.MAX_WORKBOOK_MB`,
  `MAX_WORKBOOK_PARTS`).
- The connectors' cache on disk is limited in size (64 MiB, `configure_cache(max_bytes=...)`; the oldest entries go
  first), and an answer larger than the whole cache is read and used but not kept, so the other entries stay.
  `connectors.clear_cache()` also forgets the catalogues' answers remembered in the session.
- **A page that scrolls fills its window down to its least height** and scrolls only below it. With word-wrapped
  text it was held at its preferred height, so dialogs built this way (Get data, the Series browser, the model editor,
  the result windows) could put their buttons below the edge of a laptop screen. The Series browser's facets now come
  after the search row in Tab order.

### Fixed

- **The Berkowitz test of PITs** (`berkowitz`, `Backtest.pit_test`, the Tests view) cut every PIT below 1e-10 or above
  1 - 1e-10 to that bound, so a forecast missed by more than 6.4 standard deviations counted as a miss of 6.4. It now
  takes such PITs as they are and moves in only those of exactly 0 or 1.
- **`pesaran_timmermann`** gave a statistic of 0 and a p-value of 0.5 for some samples in which every forecast (or
  every outcome) was the same, where the test is not defined; it now refuses them, and the forecast evaluation tests
  leave the p-value blank.
- **Probability forecasts of exactly 0.3, 0.6 or 0.7** fell in the bin below in `Backtest.calibration` (0.3 in
  0.2-0.3, while 0.1 fell in 0.1-0.2); every edge now belongs to the bin it begins, as in the binned
  `murphy_decomposition`.
- **The connectors follow redirects only to the web.** A data service's redirect to an `ftp://` address was followed
  (as urllib does), so a download could leave https:// and http://; such a redirect is now refused, as one to
  `file://` already was, for every connector and Statistics Canada's.
- **`register_sdmx_provider`** accepted a name an address cannot hold (empty, or with `/`, a space or `:`), and the
  provider could never be read; it is now refused.
- **`pymetrix-gui --demo NAME`** opened the demo's session with no windows; it now opens its headline results and the
  status bar's note, as **File → Open demo project…** does.
- **A plugin's demo without the plugin** (`pymetrix.demo("nk_estimation")` or `pymetrix-gui --demo qpm` without
  pymetrix-macro) stopped in its first step with "cannot import name 'LoadTemplate'"; it now says, before any step
  runs, which plugin the demo needs and how to install it.
- **`pymetrix-gui` said "the desktop app needs PySide6" when PySide6 was installed but could not load**, as on a Linux
  machine without libEGL, so installing it again did not help; it now gives Qt's own reason and the system libraries
  to install.
- **The choice logit's marginal effects at the means were now and then NaN on Windows.** The probabilities and the
  characteristics' effects were computed with matrix products, which BLAS writes into memory it has not cleared;
  for the one case at the means, a NaN left there could come through. They are now sums that start from zeros
  (as are the panel logit's effects at a fixed effect).
- **A `psets://` address read without pymetrix-psets** said only that there was no reader for `psets`; it now names
  the plugin and how to install it, as the other plugins' messages do.
- **The Series browser had no access keys** on its buttons and fields; they now have them, each used once in the
  dialog (a dataflow's dimensions' labels take the letters left), as Get data's do.
- **The Series browser scrolled sideways at 150% scaling** on a laptop's screen: its Provider list was as wide as
  its longest label (SDMX's, which lists its providers), and so were the Source list and an SDMX key's caption.
  The lists now take the width the row leaves them and show the labels in full when opened; the caption wraps, and
  the search's two ticks have a row of their own.
- **The Series browser opened from a script without PySide6** (`series_browser_qt.series_browser`) failed with a bare
  `ModuleNotFoundError`; it now says to install `pymetrix[qt]`, as the desktop app does.

### Plugins

- **pymetrix-finance 0.1.0a5 and pymetrix-seasonal 0.1.0a2 read their downloads within the download limit.** The
  Fama-French example's files and the JDemetra+ jars were read whole, however large the answer; they are now read in
  chunks and refused beyond the limit (`PYMETRIX_MAX_DOWNLOAD_MB`, 200 MB by default, as for the core's connectors;
  `set_download_limit` sets the core's only), without the core's internal connectors module.
- **pymetrix-psets registers `PsetsCatalogue`** with `pymetrix.catalogues` (extension API 1.17), so Get data browses
  and searches PSETS databases; its floor is pymetrix 0.1.0a29.

### Development

- **The connectors' limits are tested** (`tests/test_connector_limits.py`): the download cap, redirects away from the
  web, provider names, the refused XML, the workbook checks and the cache's errors, with plainly named XML fixtures.
- **The teaching walkthrough is kept current:** its version moves with each release (docs/releasing.md, step 3), and
  its numbers are checked by `tests/test_demo_forecast_comparison.py` and `tests/test_forecasting_course.py`.
- **pymetrix.org's demo section** no longer counts its worked examples; the forecast comparison's density slide is
  recaptured with the corrected Berkowitz p-value. The Get data help topic is in the docs site's Data and workflow
  section.

## 0.1.0a28: demos on real data, new connectors, the tF procedure and order-free nowcast news (14 December 2026)

The main additions, each detailed in its section below:

- **Demos on real data:** a quarterly projection model for Canada (Statistics Canada and FRED), debt sustainability
  for five countries on the IMF's World Economic Outlook (with pymetrix-fiscal), surveillance of capital inflows to 56
  emerging markets and a real-time US GDP nowcast on ALFRED's vintages; the consumption, forecast round, New Keynesian
  estimation and zero-lower-bound demos move from simulated to US data. Each opens on a question, its steps are
  dialogs with no typed code, and `live=True` reads the same data from the source. pymetrix.org tells each as a story.
- **Data:** connectors for the Pacific Data Hub, DBnomics, Statistics Canada and the Bank of Canada; a FRED read with
  a vintage gives that vintage; series added from another dataset, k-means clusters in formulas and filters over a
  series' last unbroken stretch.
- **Weak instruments:** the tF procedure (Lee, McCrary, Moreira and Porter 2022) for one instrument, and
  weak-instrument-robust Anderson-Rubin and CLR sets found exactly, with every covariance a fit takes, LP-IV's by
  horizon.
- **Nowcasting:** order-free (Shapley) news in tracking and the refresh store, tracking on vintages, release calendars
  from vintages, bands from a backtest's past errors, and bridge equations whose missing months a VAR of the
  indicators forecasts.
- **Forecasting:** two forecast rounds' revisions and a round's scores without a store; tunes and fan charts for a
  model's forecast; scenarios compared on chosen variables, in words; where a template's values come from.
- **Results that stay current:** a dataset changed in place goes out of date when anything any of its steps used
  changes, and a dialog's setting is no longer taken for a read of an object of the same name.
- **Plugins:** pymetrix-fiscal 0.1.0a2 (debt history, partial financing needs said so), pymetrix-labbook 0.1.0a3 (the
  review bundle in the app and as a web page), pymetrix-macro 0.1.0a3 (OccBin in sweeps, dated OccBin paths, faster
  shock-size estimation), pymetrix-guide 0.1.0a3 (Lab 3 on US data); pymetrix-eviews and pymetrix-finance 0.1.0a4 drop
  what they kept for older cores.

**Results that change:** Test → Weak-instrument tests… now uses the fit's own covariance and finds the set exactly, so
a robust, HAC or clustered fit's Anderson-Rubin test changes (steps saved before keep what they ran with);
`anderson_rubin` with fixed effects counts the absorbed effects in its degrees of freedom; `fred://` with a vintage
gives the data as published that day, not the latest; daily data converted to quarters give quarters where business
days were missing; an equation with ARMA errors and a GARCH variance has a new data fingerprint; the consumption,
forecast round, New Keynesian and zero-lower-bound demos give different numbers, on US data; File → Refresh data…
runs steps in the order they first ran. See Changed and Fixed.

### Added

- **Demo: a quarterly projection model for Canada** (`pymetrix.demo("qpm")`, File → Open demo project and the Start
  window's Demos page). Berg, Karam and Laxton's QPM is taken from Statistics Canada's and FRED's data to 2026Q3 to a
  forecast, with every step a dialog (no typed code, so the project opens untrusted):
  - the data: monthly and business-daily series are averaged to quarters, and the seven observed series are derived
    and labelled;
  - the calibration has a source for every value: BKL's coefficients for Canada, and the steady state from the Bank of
    Canada's April 2026 estimates (potential growth 1.5%, a neutral real rate of 0.75%, the US's 1%);
  - the four main shock sizes are estimated on 2000-2019;
  - the QPM has the multivariate filter's labour block (Okun's law and a NAIRU), with the Labour Force Survey's
    unemployment rate observed; the NAIRU's anchor is Canada's 2000-2019 average, an assumption stated as such;
  - the Kalman filter gives the output gap, the NAIRU, the neutral real rate and the trend real exchange rate, with
    a figure;
  - the multivariate filter of Blagrave et al. (annual GDP, inflation and unemployment) reads faster potential
    growth in 2023-2025 (about 2.4%, against the QPM's own 1.6%-1.7%), and goes into the QPM's filter as soft tunes
    with its standard errors and its source: the output gap in 2026Q3 is -1.4% with them (-0.7% without), and the
    forecast starts from that state;
  - the forecast runs to 2029Q4, with a fan chart of inflation whose width comes from 1,000 draws of the estimated
    shocks and whose balance of risks is a stated judgement, with the chance of leaving the 1-3% range;
  - a scenario holds the policy rate at 2.48% in 2026Q4 and 2.75% in 2027Q1 (the Bank of Canada's decisions to 9
    December 2026, the last carried forward), anticipated in the model, compared with the rule's baseline;
  - five policy rules' prescriptions sit beside the actual rate, with the QPM's own gap, target and neutral rate;
  - the model's solution and a policy-rule innovation's impulse responses.

  The demo opens on one chart, "How much slack did Canada have in 2026Q3?": the QPM's own output gap and the gap with
  the multivariate filter's potential growth, with their bands, the tunes in its footnote and where to go next. `live=True` reads the same periods from Statistics Canada and FRED, which needs
  no key.
- **Example datasets `ca_quarterly`, `ca_monthly` and `ca_daily`:** the QPM demo's data. They hold Canada's real GDP,
  its CPI and unemployment rate (seasonally adjusted) and the Bank of Canada's target rate (business daily) from
  Statistics Canada, and US
  real GDP, the CBO's potential GDP, the US CPI, the federal funds rate and Canadian dollars per US dollar from FRED,
  from 1999 to 2026Q3. Each is exactly as the statcan:// and fred:// connectors read it on 12 December 2026, under the
  Statistics Canada Open Licence or in the public domain. `scripts/make_ca_qpm.py` rebuilds them.
- **Demo: debt sustainability** (`pymetrix.demo("debt_sustainability")`, File → Open demo project and the Start
  window's Demos page; needs the pymetrix-fiscal plugin): Brazil, India, Italy, Japan and South Africa on the IMF's
  World Economic Outlook, 2000-2031, each step one of the app's dialogs. For each country: the debt profile with its
  history to 2025, what drove the debt since 2001 (the identity on history, with its residual), the WEO's baseline to
  2031 with each assumption's source (growth, inflation, the primary balance, the effective interest rate from net
  interest, and the stock-flow adjustment the WEO's own debt projection implies, so the baseline is the WEO's path),
  the Debt Dynamics Tool's stress tests, and the cyclically adjusted and structural balances (the IMF's method, an HP
  gap on real GDP). For South Africa, a scenario of one's own (growth a point lower in 2027, the WEO's other flows
  held) shows that a stress changes a driver against the baseline's flows, not a rebuilt baseline. It opens on each
  country's debt, history and the WEO's projections, each line named by its country, with a heatmap of the
  interest-growth differential by country and South Africa's stress tests behind it. Its steps have no typed code,
  so a project opened without trusting code computes in full, and the WEO snapshot travels with a saved project and
  with File → Export → Script with its inputs. `live=True` reads the WEO from the IMF through the SDMX connector (File → Refresh data…
  then brings it up to date) and `countries=[...]` takes other economies. Without the plugin, `missing()` gives its
  install line and the Start window says "Requires the fiscal plugin."; `needs()` names the plugin's dialogs.
- **Example dataset `weo_fiscal`:** the demo's read, exactly as the SDMX connector returned it: general government
  gross debt, revenue, expenditure, overall, primary and structural balances, and GDP, of the five countries,
  2000-2031, from the October 2026 WEO, read on 2026-12-12 (scripts/make_weo_fiscal.py; the IMF's terms in its
  license).
- **Demo: capital inflows to emerging markets** (`pymetrix.demo("capital_inflows")`, File → Open demo project and the
  Start window's Demos page): surveillance of gross capital inflows (non-residents' net incurrence of liabilities:
  direct, portfolio debt, portfolio equity and other investment less the IMF's SDR allocations) to 56 emerging
  markets: the IMF's emerging market and middle-income economies (World Economic Outlook, April 2026) with quarterly
  data, by the WEO's five regions. Its first window counts, for each country and quarter from 2007, how many of four published surge rules
  flag a surge: Forbes and Warnock (2012), the year-on-year change in 4-quarter inflows more than two standard
  deviations above its 5-year mean; Ghosh, Qureshi, Kim and Zalduendo (2014), inflows as % of GDP in the top 30% of
  both the country's and all the countries' readings, and in the highest of three k-means clusters of the country's readings;
  and Hamilton's (2018) regression filter, inflows more than one standard deviation above its trend. A second
  heatmap counts sudden stops by the same rules read at the other end (Forbes and Warnock's stops, Ghosh et al.'s
  outflows, the Hamilton cycle more than one standard deviation below trend). Two more apply all eight to net flows
  (inflows less residents' outflows, reserves and derivatives left out), Ghosh et al.'s own measure. Behind them, a
  heatmap of each country's inflows (4-quarter sum, % of GDP) as a z-score against its own 2008Q4-2019Q4 history, by
  region with a composite, and one of the group's inflows by type, its rows named in words (totals over the countries that report, in a
  quarter they have at least 95% of the group's GDP). Surges are shaded white to red, sudden stops white
  to blue. Every step is one of the app's dialogs.

  Live: `pymetrix.demo("capital_inflows", live=True)` runs the same steps on the IMF's
  data as they are today, read through the SDMX connector (File → Load from connector…), and `countries=[...]` for
  other economies (grouped by region where known, "Other" otherwise). File → Refresh data… reads the IMF again and
  the results are recomputed from it. Totals over the countries are left blank in a quarter those that have
  reported have less than 95% of the group's GDP. The rules that use the whole sample (Ghosh et al.'s, the Hamilton fit) can change past flags when a
  quarter is added.

  After review, it opens on the surge heatmap's Latest view, maximised, with a note on
  where to go next; **why_brazil** traces one reading, Brazil's 3 of 4 in 2010Q4, to the four rules behind it; each
  heatmap says what its colours show (rules that flag a surge, or a sudden stop, 0 to 4) and why a cell is hatched,
  and its About view gives the data, the four rules, which use later quarters (so historical flags can change), and
  agreement as distinct from severity. Its note on the live version is in About, not a typed step. The country rows
  are named by their codes alone (`BRA`, not `surges_BRA`).
- **Example datasets `em_capital_flows` and `em_gdp`:** the demo's two reads, exactly as the SDMX connector returned
  them on 12 December 2026: the IMF's balance of payments (BPM6; gross inflows and outflows by direct, portfolio and
  other investment, and the SDR allocations; quarterly, US dollars, 2000Q1-2026Q2, gaps as the IMF has them) and its
  World Economic Outlook GDP in US dollars, for the 56 of the IMF's 96 emerging market and middle-income economies
  (World Economic Outlook, April 2026, statistical appendix Table E) whose gross inflows are complete from 2014Q4 to
  2025Q4. Redistributed with
  attribution under the IMF's terms for data (the source and terms are in their metadata);
  `scripts/make_em_capital_flows.py` rebuilds them, from the same addresses the live demo reads
  (`pymetrix.demos.imf_reads`).
- **Demo: a real-time GDP nowcast** (`pymetrix.demo("gdp_nowcast")`, File → Open demo project and the Start window's
  Demos page): US real GDP growth in 2025Q2 nowcast from five public-domain monthly indicators (payroll employment,
  industrial production, retail sales, housing starts, real consumption), on the data as published each day. It
  opens on the question **What moved the US GDP nowcast for 2025Q2?**: Track a nowcast's waterfall, each release
  (named by its source) and its order-free (Shapley) contribution, on ALFRED's vintages, so each figure enters as
  first published on its actual release day (April's payrolls on 2 May at their first estimate, June's on 3 July) and
  a revision counts on the day it came out. Release calendar from vintages… dates each figure; two bridge equations
  (a linear one, and one with an interaction of payrolls and consumption whose missing months a VAR of the five
  indicators forecasts) and a dynamic factor model are estimated from 2007 on the data as known the evening before
  the advance estimate. Exploratory real-time backtests of both bridge equations (2022Q1-2025Q1, every 12 days from
  84 days before each quarter's end to 24 days after, the last day before every quarter's first release; the
  specification was chosen on these quarters, and the graph says so) score the nowcasts against GDP's first release
  beside an AR(1) on the same days (24 days after the quarter, RMSE 1.4 for the main bridge equation against the
  AR(1)'s 1.7, and 2.8 for the linear one); **Nowcast with bands…** gives the eve's nowcast an 80% band from 13 of
  that backtest's errors, all made before their quarter's figure was out. With the VAR, industrial production's
  and retail sales' order-free news differs from their news in the order published (they came out on the same day
  in April, May and June 2025). Every step is one of the app's dialogs, with no typed code, so the project opens
  without trusting code; its two FRED snapshots are read as files, which the project and File → Export → Script
  with its inputs… keep with their SHA-256. `live=True` runs the same steps on FRED and ALFRED (the vintages through
  ALFRED's API, which needs a FRED API key).
- **Example datasets `us_activity` and `us_gdp`, and `us_nowcast_vintages.csv`:** the demo's data, exactly as the FRED
  connector reads them for 30 July 2025 (ALFRED's vintage of the day 2025Q2's GDP came out), and every ALFRED vintage
  of the six series from June 2021 to that day as a long vintage file (File → Import vintages… reads it). Works of
  the US federal government, in the public domain (the source agencies and terms are in their metadata);
  purchasing managers' surveys are left out (the ISM's are not redistributable). `scripts/make_us_nowcast.py`
  rebuilds them, through the connector and ALFRED's public download (no API key needed).
- **Demo stories on pymetrix.org:** the landing page's **See it at work** shows the first slide of each demo story
  (capital flows, GDP nowcasting, debt sustainability, the Canada QPM, consumption, the forecast round, the zero
  lower bound and New Keynesian estimation), and each opens as a title slide and six steps from the demo in the app,
  ending with how to open it (File → Open demo project…). `site/pymetrix.org/demos/stories.json` holds them, and
  `tests/test_site_demos.py` checks them against the app's demos.
- **Pacific Data Hub and DBnomics connectors:** `sdmx://SPC/DF_CPI/A.FJ.INF._T` (also `PDH`) reads the Pacific
  Community's .Stat service, the Pacific Data Hub: national accounts, prices, trade and more for the Pacific Island
  countries, through its SDMX 2.1 service, with its dataflows searchable and each dimension's codes listed in File →
  Browse series…, and the Pacific Data Hub's terms of use kept as the dataset's licence. `dbnomics://IMF/CPI/M.FJ.PCPI_IX`
  reads series of many providers through DBnomics with no key, and File → Browse series… (Provider: DBnomics) searches
  its datasets, then a dataset's series, and browses providers, datasets and their dimensions. A series read through
  DBnomics is described as the original provider's ("International Monetary Fund (IMF) / CPI via DBnomics:
  M.FJ.PCPI_IX"), with the provider's terms of use and the DBnomics address it came from; the dataset's licence is the
  providers' terms. In code: `pymetrix.connectors.search("dbnomics", ..., source="IMF/CPI")` and
  `browse("dbnomics", "IMF/CPI/REF_AREA=FJ")`.
- **Statistics Canada and Bank of Canada connectors:** `statcan://v62305752,v41690914` reads Statistics Canada's
  vectors through its Web Data Service, and `boc://V39079,FXUSDCAD` reads the Bank of Canada's series through Valet.
  Neither needs a key, and both are offered by File → Load from connector…. A StatCan series keeps its title, unit and
  scale (millions are scale 6), and its vintage is its latest release; a Valet series keeps the Bank's label and unit.
- **Forecast → Revisions to a round and Forecast → Score round** (`RoundRevisions`, `ScoreRound`): two rounds in the
  session side by side with the revisions and what changed between them (`new.compare(old)`, as a store's `compare`
  gives for saved rounds), and a round against the outturns in the data, period by period, with each variable's RMSE,
  MAE and mean error for the issued paths and for the model's before judgement (`rnd.score(data)`). Neither needs a
  forecast store, so neither writes files.
- **Where a template's values come from:** `Template.with_sources({"g_ss": "...", "sd_e_pi": "..."})`, and **Sources**
  in Model → Template model… (one `parameter: source` a line, `sd_<shock>` for a shock's size). The window's Parameters
  and Shocks views show a Source column, and the script keeps the sources. A template's Sources can also name its measurement
  equations' constants (`pi_ss`), shown in a Measurement constants view.
- **Tunes in Model → Analysis → Forecast from estimated model…:** Tunes, Tune standard deviations and Tune sources
  (under Advanced) put judgement on the filtered state a forecast starts from, as Kalman filter's do: a multivariate
  filter's potential growth as soft tunes, say. The source (`FittedModel.forecast(..., tune_source=...)`) is kept in
  the forecast's provenance with the source's fingerprint and data dates.
- **Fan charts:**
  - **From a model's forecast with draws:** Forecast → Fan chart… takes a forecast from Model → Forecast
    from estimated model…. With Uncertainty from: forecast, the width in each period is the standard deviation of the
    forecast's stochastic simulation, so a calibrated or estimated model's forecast gets a fan and a balance of risks
    without typed code. A fan chart is titled with its variable's description.
  - **A note:** Forecast → Fan chart… has Note, a line under the chart saying how the fan was made
    (`fan_chart(..., note=...)`), and its Probabilities say they are each period's own, not a path's.
  - **Fans in one panel:** Data → Plot series… with Kind fan has In one panel (`Dataset.plot(..., kind="fan",
    overlay=True)`): several series' fans on one axis, to compare two estimates and their uncertainty.
- **Compare scenarios on chosen variables, in words:** `ScenarioSet.showing(variables, labels=...)`, and **Variables**
  and **Labels** in Model → Scenarios → Compare scenarios…, put the variables that matter (the policy rate, inflation,
  the gap) first in a comparison's charts and tables, and name each scenario in words in the legends. Each panel is
  titled with the variable's description.
- **The tF procedure (Lee, McCrary, Moreira and Porter 2022) for one endogenous regressor and one instrument.**
  `fit.tf_interval(value=0)` on a linear IV, LIML, IV-GMM or GMM fit, and `tf_interval(eq, data, endog, [z],
  cov=...)` without one, keep the 2SLS estimate and t-ratio but compare |t| with c(F), a critical value set by the
  first-stage F, instead of 1.96: they report the first-stage F, the standard-error adjustment factor c(F) / 1.96 and
  the 95% interval estimate ± c(F) se, with the standard error and the F from the same covariance as the fit
  (classic, White, HC0, HAC or clustered; with one instrument under a robust covariance the F is the effective F), as
  the paper requires. The factor is 9.52 at F = 4 and 1.75 at F = 10; the interval is the whole line for F <= 3.84;
  from F = 104.67 on the factor is 1 and the result says the usual interval is valid as it is. c(F) is built by the
  paper's own construction (the critical value that rejects exactly 5% at the worst-case correlation for every
  first-stage strength, traced without a grid), not read off a table, and tests check it against the paper's 5%
  table (to its two decimals), its 104.67 threshold and its size. With one instrument `fit.weak_iv_robust()` carries
  it (`.tf`), the summary shows it under "Weak-instrument-robust inference" when the instruments are weak, the
  weak-instrument caution names it, **Test → Weak-instrument tests…** offers "tF interval (one instrument)", and
  LP-IV's Weak-IV robust table adds each horizon's tF interval and factor. It is given at the 5% level only, that of
  the paper's table, and refused with several instruments or endogenous regressors (the Anderson-Rubin set is the
  answer there).
- **Weak-instrument-robust confidence sets, found exactly.** With one endogenous regressor, every linear IV, LIML,
  IV-GMM and GMM fit keeps what the Anderson-Rubin and conditional likelihood ratio (CLR) tests need, and
  `fit.weak_iv_robust(alpha=0.05, value=0)` gives both sets and both tests of `value`: the Anderson-Rubin set with the
  fit's own covariance (classic, the F test exact with normal errors; White, HC0 to HC5, HAC or clustered, a Wald
  test with that covariance), and Moreira's (2003) CLR set when the covariance is classic. Neither uses a grid: the
  Anderson-Rubin set is where a quadratic matrix inequality holds (its ends the real roots of a quadratic
  eigenvalue problem; one quadratic with one instrument or classic errors), and the CLR set is {b : T'T(b) >= q*}
  (Mikusheva 2010), q* from the CLR critical value, itself one integral (no simulation). A set is an interval, two
  rays, the whole line or (Anderson-Rubin, over-identified) empty, and says so ("(-∞, -1.5] ∪ [0.25, ∞)", "empty:
  ... the over-identifying restrictions themselves are rejected"); with several instruments and a robust covariance
  it may be a union of more pieces. A fit with weak instruments shows them in its summary under
  "Weak-instrument-robust inference", and every such fit's window has a **Weak-IV robust** tab. CLR is given for
  homoskedastic errors only: its robust versions (Kleibergen's, Andrews' conditional linear combination tests) have
  no exact inversion and can lose power without homoskedasticity, and with one instrument the robust Anderson-Rubin
  test is already the efficient one.
- **`conditional_lr` and `conditional_lr_set`** test and invert Moreira's CLR on an equation and data, as
  `anderson_rubin` does; `anderson_rubin` and `anderson_rubin_set` take every covariance a fit takes (`cov="hc3"`,
  `"hac"` with `hac_lags`, `Cluster(...)`), and `anderson_rubin_set` without a grid returns the exact set (a
  `ConfidenceSet`; with a grid, the table as before). **Test → Weak-instrument tests…** offers the conditional LR
  test and set, finds the Anderson-Rubin set exactly unless a grid is given, and uses the fit's covariance ("as
  fitted"), which the generated script writes out (a `Cluster(...)` included).
- **LP-IV: an Anderson-Rubin set at every horizon.** `FittedLocalProjection.weak_iv_robust()` (and the result's
  Weak-IV robust tab) gives each horizon's set for the response at the bands' coverage, with the horizon's HAC,
  robust or clustered covariance and in the responses' scale; the weak-instrument caution points to it.
- **Order-free news in nowcast tracking, the refresh store and Track a nowcast.** `nowcast_tracking(...,
  shapley=True)` (or `"figure"`, with `draws` and `seed`, 0 by default) splits each day's change of a bridge
  equation's or MIDAS model's nowcast into each release's and each revised series' Shapley value, its impact averaged
  over every order the releases could have come in, as `news(..., shapley=True)` does between two data sets. The
  contributions, news flow, waterfall and contributions table then use the Shapley values; `track.shapley` and
  `shapley_table()` (the window's **Order-free** tab) list them beside the impacts in the order published; the
  summary, provenance (`news order`) and method say which split was used. A factor model's news is all the figures at
  once, so asking changes nothing there and the provenance says so. The refresh store takes `shapley = true` (or
  `"figure"`, with `draws` and `seed`) in its specification, `shapley=` in `nowcast_refresh` or `--shapley` on the
  command line: its `news` and `revisions` are then the Shapley values' totals, a new `news order` column says which
  split made each row (`as released`, `order-free (...)`, or a factor model's `all at once`), the values go to
  `<store>_shapley.csv`, and the report adds them. **Estimate → Mixed frequency → Update and evaluate → Track a
  nowcast (news by indicator)…** has **Order of releases** under Advanced: as released (the default) or order-free
  (Shapley); the script gains `shapley=True`.
- **Nowcast bands from past errors.** `NowcastDensity.with_past_errors(errors, days=None)` makes a nowcast's band
  from the model's own past errors instead of a normal density: the nowcast plus the k_lo-th and k_hi-th smallest of
  n errors, k_hi = ceil((n + 1)(1 + coverage) / 2) and k_lo = n + 1 - k_hi, split conformal's ranks for each tail,
  so it covers at least the coverage if past and future errors are exchangeable, whatever their distribution
  (fat-tailed, skewed). `errors` is a nowcast backtest (its errors at `days` from the quarter's end, the nearest
  horizon it has: `NowcastBacktest.errors(days)`), a list of errors (actual less nowcast) or one per period. A 90%
  band needs 19 errors and is refused with fewer. The summary's first note, the figure's title, the repr and the
  provenance (`bands`) say which method made the band; `crps`, `pit` and `log_score` use the errors' empirical
  distribution (the log score through a kernel density). Normal stays the default. Why this and not a Student t,
  and what is left (the refresh store's own record): docs/design/nowcast-bands.md.
  - **Estimate → Mixed frequency → Nowcast with bands…** (also Forecast → Nowcasting → Update and evaluate, and Next
    from a bridge equation, a dynamic factor model or a nowcast backtest): a model's nowcast with a normal band from
    its standard error, or (the default) a band from a backtest's past errors at Days from the quarter's end, at the
    Coverage chosen; validation says how many errors the coverage needs. It records
    `model.nowcast_density(low, high, coverage=...).with_past_errors(backtest, days=...)` (a dynamic factor model's
    `nowcast_density("gy")`); the window is the density's (Nowcast, Graph).
- **Bridge equations can forecast their missing months with a VAR of the indicators together**
  (`Bridge(..., fill="var")`; Bridge equation… → Fill months under Advanced: indicators together;
  `pymetrix.nowcast.fill_edge_var`). A VAR(`fill_lags`) of the indicators in the formula, estimated to the last month
  they all have, forecasts every month after it, and the figures already out after it (the ragged edge) are
  conditioned on: each missing month is its expected value given every figure published, so a June payroll figure
  moves the forecast of June's consumption. `nowcast_density` takes its band from the same joint normal. A release's
  news then depends on the other releases out, so Track a nowcast's order-free (Shapley) news differs from the news
  in the order published, on any day two releases come out together. The default stays each indicator's own
  autoregression (`fill="ar"`), so existing nowcasts and scripts are unchanged.
- **Estimate → Release calendar from vintages…** (`ReleaseCalendar.from_vintages`, which now also takes a list of
  vintage tables or an imported archive): each figure's first release day, read from vintages (with ALFRED's, the
  day it came out), with Releases naming the series published together. A vintage that only revised earlier figures
  dates nothing; the revisions stay in the vintages.
- **Track a nowcast on vintages** (`nowcast_tracking(..., vintages=)`; Track a nowcast… → Vintages under Advanced):
  each day uses the vintage of each series published by then, so a figure is as first published and a later
  revision is news (a revision) on the day it comes out. Without vintages the tracking is as before. Chart title
  (`label=`) titles the tracking's charts, and their axis names the target by its label and units when the data
  give them (Series info, `Dataset.with_info`). The news flow's nowcast line is held across the days between
  releases instead of drawn as a dash on each release day.
- **Back-test nowcasts: Label** (under Advanced; `label=` as before) names the model in the backtest's tables and
  graph, and the graph's footnote says how many quarters each horizon scores and that the model and the benchmark
  nowcast on the same days.
- **Data → Panel → Add series from another dataset…** (`Dataset.add_from`): series from another dataset matched to this one's
  rows by period and, in a panel, by entity code (whatever the axes are called); a lower-frequency series is repeated
  in each period it covers (annual GDP in each quarter of its year), and a series without entities (a world price)
  goes to every entity. File → Refresh data… adds them again from the refreshed datasets.
- **`kmeans(x, k, group)` in formulas:** each value's k-means cluster among its group's values, numbered from the
  lowest centre (1) to the highest (k), one-dimensional, the best of ten seeded starts (the same each time):
  `kmeans(inflows, 3, country) == 3` marks each country's high readings, as Ghosh et al.'s cluster rule does.
- **Filters: Gaps** (Advanced; `data.filter(..., gaps="last")`): a series with a gap inside it can be filtered over its
  last unbroken stretch (each entity's, in a panel) instead of refused, the periods before left without trend or
  cycle; in a panel, an entity whose last stretch is too short gets none. Refusing stays the default.
- **Surveillance heatmap: colours, row labels, a legend, a note and About, and a region at a time.**
  - **Colours** (Advanced; `SurveillanceSpec(cmap=)`): the colour scale, blue to red or white to
    red, blue, green or grey, in place of the automatic one (blue to red around zero, blues otherwise).
  - **Row labels** (Advanced; `SurveillanceSpec(labels=)`): the rows' names as the heatmap and its
    tables show them, `series: name` for each (`gip: Industrial production; gemp: Employment`); its data keep the
    series' names.
  - **Legend, Note and About** (Advanced; `SurveillanceSpec(legend=, note=, about=)`): what the
    colours show in words, in place of the normalisation's name (`rules that flag a surge (0 to 4)`); a note under the
    graph and the tables (how to read it, where to go next); and how the heatmap is made, shown in a new **About** view.
  - **A region at a time.** A heatmap with groups and more than 20 rows has a **Graph: <group>**
    view for each group, its average and its rows alone (`plot(group=...)`), readable where the whole is not.
  - **What the notes say.** The colour note follows the colours (`red is worse, blue is better`
    on a diverging scale, `the darker, the higher` on a single colour: it said `red is worse` on blue ones too), and
    notes say what hatching means and that a group's row is the mean over its rows with a value. The Latest table counts
    the rows whose latest reading is from an earlier period than the latest (`11 of 56 rows' latest readings are from
    before 2026Q2`) and, for a group's row, how many rows its average is over (**rows with a value**). Provenance gives
    the periods shown and how many cells have no value.

### Changed

- **Backtest asks for the data when the model's estimation data are not known.** Forecast → Backtest took the
  dataset called `data` when nothing recorded where the model was estimated and several datasets had its series, a
  silent and arbitrary choice; Forecast → Forecast left Data empty and asked. Backtest now does as Forecast: Data
  starts empty, "Choose the data to backtest on: the data fit was estimated on is not recorded (data, release have
  its series)" is said under it, and OK waits for a choice. Where the estimation data are recorded, or one dataset
  has the series, Data still starts on that dataset; an empty Data in a step is the recorded estimation data, named.
- **The New Keynesian estimation demo is on US data** (`pymetrix.demo("nk_estimation")`). It asks: how strongly has
  the Fed responded to inflation? The data are the `us_macro` snapshot (FRED, as published by 11 December 2026) in
  place of data simulated from the model: the CBO output gap (100 x log(GDPC1/GDPPOT)), PCE inflation and the federal
  funds rate, 1985Q1-2019Q4. Every step is a dialog, with no typed code:
  - the `new_keynesian` template with the gap observed and AR(1) demand and cost-push shocks (the template options
    below); sigma = 1 and beta = 0.99 (Galí 2015), phi_y fixed at 0.125 (Taylor 1993, in the quarterly rate), the
    measurement constants the sample's means; every value's source and every prior's in the template's Sources;
  - priors from Smets and Wouters (2007) for phi_pi, rho and the shocks' persistence; kappa's a loose Gamma(0.5, 0.25)
    after An and Schorfheide (2007) and Herbst and Schorfheide (2016), not their exact values;
  - the posterior mode (`estimated`) and Metropolis-Hastings, 2 chains of 3000 draws (`posterior`; R-hat at most about
    1.02): phi_pi 2.37, 90% HPD 2.13-2.61, against a Normal(1.5, 0.25) prior; kappa 0.69, rho 0.85;
  - phi_pi's posterior against its prior, titled with the question (`fed_response`), on which the demo opens; its
    notes say that phi_pi is conditional on phi_y, that "above 1" is a teaching shorthand (the generalised Taylor
    principle), and that the sample includes the zero lower bound while the rule is linear (1987-2007 gives about 2.2);
  - identification, with kappa and sd_epi almost collinear, and each observed series' contribution.

  `live=True` reads the same ALFRED vintage. The modelling quickstart's section 3 estimates the same model on the same
  data. Every demo now reads its data live, so `demo()` no longer refuses `live=True`.
- **The forecast round demo is on US data** (`pymetrix.demo("forecast_round")`, Lab 3). It asks: where are US growth
  and inflation heading over the next two years, and what does judgement add? The data are the `us_macro` snapshot
  (FRED, as published by 11 December 2026, to 2026Q3), in place of the simulated `sample_macro`, which stays for
  everything else. Every step is a dialog:
  - a VAR(2) in GDP growth, PCE inflation and the federal funds rate (`var`), estimated on 1985Q1-2019Q4 (a larger VAR
    in the logs of GDP, consumption and investment with inflation and the rate forecast the rate below zero, so it was
    trimmed); `ly`, `lc` and `li` are still in the data;
  - its forecast of 2026Q4-2028Q3 (`fc`) and the 2026Q3 round (`forecast_round`): growth of 2.5% in 2026Q4 and about
    2.7% from mid-2027, inflation about 2.2%, the funds rate drifting to 3.6%;
  - an illustrative judgement in place of the fictional port strike: a harsh winter in early 2027 (-1.0 point of
    annualised growth in 2027Q1, +0.5 in 2027Q2), with its reason and source;
  - the round four quarters earlier, rebuilt from the data to 2025Q3 (`previous_round`), the revisions (`revisions`)
    and its scores against the outturns of 2025Q4-2026Q3 (`scores`: growth's RMSE 1.73 points, inflation
    under-predicted by 1.1 points on average);
  - the report's outline in the Report panel, and the round's fan charts titled with the question (`outlook`), on which
    the demo opens. `live=True` reads the same ALFRED vintage.

  Lab 3 (notebook and page) and its guided case study are rewritten on the same data; the notebook's structural fiscal
  scenario is now a policy scenario (the funds rate held at 3%, a conditional forecast on the rate's own shocks).
- **The consumption demo is on US data** (`pymetrix.demo("consumption")`, Lecture 1). It asks: how much of an extra
  dollar of income do US households spend? The data are FRED's, as published on 11 December 2026 (one ALFRED
  vintage), 1960Q1-2026Q3, in a new example dataset, `us_macro` (real consumption and disposable income, household net
  worth, the 3-month bill and federal funds rates, real GDP and investment, the PCE price index and CBO's potential
  GDP; the monthly series averaged to quarters; `scripts/make_us_macro.py`), in place of the simulated
  `sample_macro`, which stays for everything else. Every step is a dialog, and the fits end in 2019Q4, before the
  pandemic's income support:
  - the static consumption function (`static`, c on y in logs) and its diagnostics: a Durbin-Watson of 0.24, and
    Breusch-Godfrey's, White's and the CUSUM test all reject;
  - the dynamic one (`dynamic`, with c[-1]) and an error-correction model with wealth (`ecm`, Davidson, Hendry, Srba
    and Yeo 1978): about 23 cents of an extra dollar spent within the quarter and 73 in the long run, the
    elasticities times the mean ratio of consumption to income (the propensities at the means, as the chart says);
  - the propensity within the quarter over 40-quarter rolling windows (`rolling`): 0.34 on average in windows ending
    before the 2001 tax rebates, 0.05 in those that take in the 2001 and 2008 rebates, below zero with the pandemic's
    payments;
  - a forecast of spending since 2020 from the dynamic fit, given income as it turned out: below its band from
    2020Q1 to 2021Q1 (12% below the line in 2020Q2), inside it since.

  The demo opens on the question, the rolling propensity with its 90% band; `live=True` reads FRED again for the
  same vintage. The objects `data`, `static` and `dynamic` keep their names. Lecture 1 and its notebook, the Start
  window's estimation preview and the guide's example are rewritten for the new data.
- **The policy demo asks how long a 2008-09 demand shock keeps the policy rate at the zero lower bound**
  (`pymetrix.demo("policy_and_nonlinear")`, now "Monetary policy at the zero lower bound"). The New Keynesian template
  stays calibrated, now with a source for every value (Galí 2015's baseline, a 2% natural rate from Holston, Laubach and
  Williams 2017, the FOMC's 2% goal, Eggertsson and Woodford 2003's persistence of 0.9), and is drawn beside the
  federal funds rate and PCE inflation of 2006-2016 from the `us_macro` snapshot (`live=True` reads FRED). Every step is
  a dialog:
  - the data context (`episode`): the federal funds rate fell 5.1 points from 2007Q1 to 2009Q1 and averaged below
    0.25% for 28 quarters (2009Q1-2015Q4);
  - the bound (OccBin, `zlb_episode`): a demand shock sized so the rate without the bound falls as far (5.1 points)
    keeps the model at the floor for 3 quarters, dated from 2009Q1 beside the data (`floor`, the chart the demo opens
    on; "illustrative calibration, not an estimate of the episode");
  - the cost (`cost`): the output gap's trough doubles with the bound (-1.0% against -0.5%) and inflation falls further;
  - optimal policy under commitment and discretion with Galí's welfare-based loss (commitment's loss 0.028,
    discretion's 0.036), and the best simple rule (`best_rule`, with φπ at its upper bound);
  - the time at the floor as the shock's persistence varies (`runs`, ρ from 0.8 to 0.95: from none to 9 quarters),
    in place of the sweep of φπ;
  - the growth model at second order (`rbc_second`), as before.
- **Data → Add results to dataset… takes a rolling or recursive fit**: each coefficient's path (coef:) and its
  standard errors (se:), dated by each window's last period, to plot or use in later steps.
- **`pymetrix[all]` asks for the plugins released with 0.1.0a27, now that they are on PyPI:** pymetrix-macro,
  pymetrix-labbook, pymetrix-guide and pymetrix-assistant 0.1.0a2 and pymetrix-eviews 0.1.0a3, or later. It asks for
  pymetrix-finance 0.1.0a3 or later too (it was 0.1.0a2), the release on PyPI.
- **Test → Weak-instrument tests… uses the fit's covariance and finds the set exactly by default.** Its Covariance
  now starts at "as fitted" (it was classic) and its Grid empty (it was -1, 1, 81), so the Anderson-Rubin test of a
  robust, HAC or clustered fit (GMM fits are White by default) now uses that covariance, and the set comes as
  intervals rather than a table of grid points. Steps saved before keep the classic covariance and the grid they ran
  with (the dialog's schema 2 migrates them).
- **The weak-instrument caution names the new sets:** "... the conditional likelihood ratio (CLR) set or Stock-Wright
  (Test → Weak-instrument tests…; fit.weak_iv_robust(), anderson_rubin_set, conditional_lr_set, stock_wright)", and
  LP-IV's points to its Anderson-Rubin sets by horizon.
- **`anderson_rubin` with a fixed-effects equation** counts the absorbed effects in the F test's degrees of freedom,
  as the fit does.
- **Release calendar from rules… offers UK and euro-area holidays.** **Estimate → Mixed frequency → Release calendar
  from rules…** has **Skip holidays** (US federal, the default; England and Wales; euro area (TARGET); none) in place
  of the Skip US federal holidays checkbox, and the script shows `holidays='UK'`, `holidays='TARGET'` or
  `holidays=None`. Steps saved before open with the same choice (the dialog's schema is 2: the checkbox on is US
  federal, off is none).
- **The refresh store's report and summary say how the bands were made** (normal, from each model's standard error).
- **File → Refresh data…** reads datasets again, and runs again the steps that changed them, in the order they first
  ran (it was alphabetical), so a dataset that took series from another (Add series from another dataset) takes the
  other's refreshed ones, whichever was read first.

### Fixed

- **A setting that equals an object's name is not a read.** A dialog's fields counted as reads whenever their text
  matched an object's name, so a surveillance heatmap ordered by group (`order="group"`) depended on a dataset named
  `group` and went out of date when it changed. Settings (choices, numbers, checkboxes, periods, series, levels,
  columns and file paths) are not reads now; fields that can name an object, such as the figure a text field names in
  Figure options, still are.
- **A dataset changed in place is out of date when what any of its steps used has changed, not only its last
  step.** A dataset read and then changed by later steps (a series added from another dataset, series generated or
  filtered into it) counted as up to date as long as the last of those steps' inputs had not changed: refreshing
  only the other dataset (File → Refresh data…), or changing it, left the series added from it, and everything
  computed from them, silently stale. Now each of those steps counts: the dataset is marked out of date (Automatic
  mode recomputes it), and recalculating runs its steps again in order, from the data as read (not read again; the
  step that put it back is recorded as its load, as when the project is opened), or from the step that made it, so
  a formula of a series itself (`x = x + 100`) is applied once. A result made by one step, and a result other than a dataset changed in place
  (an adjusted forecast round), is recomputed as before. Projects are unchanged.
- **An equation with ARMA errors and a GARCH variance fingerprints the periods it conditions on.** Its likelihood
  conditions on the first p periods, which are not in its sample but whose data move the estimates, and its data
  fingerprint covered the sample alone: with `y ~ x`, AR(1) errors and GARCH(1,1), changing x in the first period
  changed the coefficients but not `provenance.data_fingerprint`. The fingerprint now covers those periods too, as
  other fits' cover the presample their lags read; the sample, presample and N are unchanged, and unchanged data give
  the same fingerprint. ARMA errors alone (exact likelihood) already covered every period. Projects saved before open
  as they did: their fits are made again on opening, with the new fingerprint, and are not out of date.
- **A shared project opens without trusting its typed code when that code is only comments** (a note on the steps):
  there is nothing in it to run, so no question is asked and every other step runs. A shared copy of the capital
  inflows or GDP nowcast demo opened with nothing trusted rebuilt no results.
- **pymetrix's own examples are read when a project that is not trusted is opened**: they are installed with it, not
  files of the user's (`Dataset.example` steps were held as reads outside the project).
- **The IMF snapshots travel with the capital inflows demo.** A project keeps a copy of an example that is a snapshot of
  a data service's data (`em_capital_flows`, `em_gdp`), and File → Export → Script with its inputs writes it to
  `inputs/data` and checks it, as for data read from a file, so a later pymetrix with a newer snapshot still opens
  the same numbers.
- **Provenance names every source of a dataset with series added from another** (Add series from another dataset):
  the capital inflows heatmaps' **data asked for** gave the IMF balance of payments only, not the WEO's GDP, and now
  gives both with the snapshot's dates (retrieved, BOP updated, WEO released).
- **FRED and ALFRED answer pymetrix again.** They closed the connection without a reply (RemoteDisconnected) to a
  request whose User-Agent was only `pymetrix/<version>`, so `fred://` reads, the QPM and consumption demos' live
  builds and the snapshot scripts failed. Every connector (FRED, the World Bank, SDMX, Statistics Canada, the Bank of
  Canada) now sends one User-Agent, `pymetrix/<version> (+https://pymetrix.org)`.
- **A FRED read with a vintage gives that vintage.** `fred://GDPC1?vintage=2020-01-30` (and File → Load from
  connector…'s Vintage for FRED) asked FRED's CSV download for it, which ignores the vintage and returns the latest
  data, labelled as the vintage; it now reads ALFRED's download, which gives the data as published that day (no API
  key needed, as before). A vintage on a day the series was not released (`fred://GDPC1?vintage=2026-12-11`, when
  GDP was not released that day) failed with "FRED did not return GDPC1": ALFRED names the column by its last
  release before it (GDPC1_20261210), which is now read.
- **A dataset's Variables view gives each series' vintage in words** ("released 2026-12-11"), not as a raw
  dictionary, so it reads in the grid and a saved result keeps it exactly.
- **Daily data convert to quarters.** Data → Transform → Convert frequency… (`Dataset.to_freq`) left a period
  missing unless every day of it had a value, so a business-daily series (no weekends, holidays missing) gave no
  quarters at all. A period of daily data now needs a value in each week that holds at least three of its business
  days: a quarter the data have not reached yet is still left missing.
- **`news(..., shapley=True)` no longer fails when nothing changed** between the two data sets (no new figures and no
  revisions); the order-free split is then empty and says so.
- **Usage counts kept by several pymetrix processes at once are no longer lost.** A flush that waited for another
  pymetrix's lock on `usage.json` wrote anyway, over that writer's counts (and on Windows a lock being deleted was
  taken as no lock at all); the counts now stay pending for the next flush, and the flush at exit waits longer
  and then writes.

### Plugins

- **pymetrix-fiscal: Fiscal → Debt history…** records `DSA.decompose()` on a profile (`decompose_debt(profile)`):
  each year's change in debt by its drivers, with the residual. `DSA(profile)` now takes no assumptions for that;
  `project()` and `stress()` say they need them. **Debt profile…** takes **History from/to** (`span=`), for data whose
  later years are a forecast, such as the WEO's. `Assumptions.from_data` names each column's source from the series'
  own metadata (SeriesInfo, a connector) or the formula it was generated by, instead of the dataset's title for all.
- **pymetrix-fiscal: partial financing needs and untestable shocks are said so.** Without amortisation or a
  short-term share, every financing view (table, chart, summary, stress tests) names the needs partial financing
  needs, shows the parts missing as "Not supplied" rather than 0 and says what is left out. With no foreign-currency
  debt the exchange rate shock is not evaluated, with the reason (the share not supplied, or zero), rather than drawn
  as a copy of the baseline; the Tests view gives each test's status. The Assumptions view gives each input's units
  and source beside its values, and a test's changed inputs say so; the provenance adds the history's years and the
  data's own record (title, release, retrieval date). A cyclically adjusted balance on an HP gap is titled
  "HP-based cyclically adjusted balance", and its notes say when no one-offs were given.
- **pymetrix-fiscal: stress tests on debt with no foreign-currency part.** With no foreign-currency debt and no
  exchange-rate history, `StressTests.ddt2021()` failed (the historical scenario and the depreciation shock asked for
  the exchange rate's history); they now leave the exchange rate as in the baseline, and the result's provenance says
  so. The historical scenario no longer fails when the baseline has no other flows, and the decomposition chart leaves
  out components that are zero in every year, which pushed the residual onto the real interest rate's colour.
- **pymetrix-macro: OccBin in parameter sweeps, dated OccBin paths and a persistent demand shock.** Model →
  Parameter sweep… runs OccBin paths (`sweep(..., "occbin", shocks=...)`, what=occbin with the shocks under OccBin): the
  periods each constraint binds and the lowest value of a variable, run by run, with the paths overlaid. Occasionally
  binding constraints… dates the paths from a start period (`occbin(..., start="2009Q1")`); `OccBinPath.dated()` gives
  them as a dataset, with a template's observed series (the policy rate in percent a year) with and without the
  constraints, and Data → Add to dataset puts them beside data (items `path:`). `templates.new_keynesian(rho_d=...)`
  makes the demand shock an AR(1) demand shifter, a fall in the natural rate that lasts; without it the model is as
  before.
- **pymetrix-macro: the `new_keynesian` template** observes the output gap with `observe_gap=True` (`gap = gap_ss +
  y`, in place of GDP growth), and `rho_u` makes the cost-push shock AR(1) (`u ~ rho_u*u[-1] + epi`), as `rho_d` does
  the demand shock; both from Model → Template model's Parameters (`observe_gap=1, rho_d=0.5, rho_u=0.5`). The
  defaults are unchanged.
- **pymetrix-macro: a posterior** (Model → Metropolis-Hastings) has an **Impulse responses** view: the model solved
  at 200 draws, the median and the 90% band.
- **pymetrix-macro estimates shock sizes without solving the model at every trial value** (Model → Estimation →
  Estimate model…, `Template.estimate`): when a trial value changes only shock sizes or measurement errors, the steady
  state and solution are the last ones, and only the state-space form is rebuilt. The QPM demo's estimate of four
  shock sizes takes about a third of the time, and a slow fallback search (Nelder-Mead after L-BFGS-B stops short,
  which a platform's numerics can trigger) takes seconds rather than many minutes.
- **pymetrix-macro: an estimated model's filtered variables keep the model's descriptions.** The estimate rebuilt
  the model without them, so Kalman filter… on an estimated template gave unlabelled `y_gap`, `rr_bar`...; they are labelled again, and
  `<variable>_se` is labelled as its standard error.
- **pymetrix-labbook's review bundle in the app, and as a web page.** The Lab book panel's **Review bundle…** asks
  where to save (`<workfile>-review.zip` beside the saved workfile by default), writes the bundle, and reports its
  headline, the exit status `review-bundle` would give, its warnings and its files. The bundle now holds
  `REVIEW.html` beside `REVIEW.md`: the same report as one self-contained page (style inline, no script, no link out)
  that reads offline in any browser, with the same paths and host name taken out; the bundle's file table lists it,
  `ReviewBundle.html` holds its text, and the same inputs still give the same bytes.
- **pymetrix-labbook catches `ProjectChangedOnDisk` directly**, without the check it kept while pymetrix 0.1.0a27 was
  not on PyPI; a save over a newer project file is refused as before.
- **pymetrix-labbook always adds its "What was tried" line to exported reports** (`ReportNote`, extension API 1.6),
  without checking that pymetrix has it: every pymetrix its 0.1.0a27 floor allows does. Reports are unchanged.
- **pymetrix-labbook reads who acted and which steps are pending from pymetrix directly**: `SessionEvent.actor`
  and `Session.pending()`, which every pymetrix its 0.1.0a27 floor allows has, without the checks it kept for older
  versions. Lab books and replay comparisons are unchanged.
- **pymetrix-eviews checks a model's text only with `pymetrix.extension.check_eviews`** (extension API 1.16); its
  fallback to the core's `ModelSource`, for a pymetrix older than 0.1.0a26, is gone, as its floor is 0.1.0a27. The same
  models are read and refused with the same messages.
- **pymetrix-guide: Lab 3's guided case study follows the forecast round demo on US data** (the `us_macro` snapshot,
  new in this release, so its floor is pymetrix 0.1.0a28), keeping to released dialogs: the forecast store for the
  revisions.

### Development

- **Weak-instrument-robust sets are checked against other implementations:** the robust Anderson-Rubin statistic
  equals R's sandwich (`vcovHC` HC0, HC1 and HC3, `vcovCL`, `NeweyWest`) to 1e-9; the sets' ends are where
  statsmodels' Wald tests reject, for each covariance; the classic set is the quadratic inequality solved by hand in each of the four shapes; the Anderson-Rubin F's minimum is
  linearmodels' LIML estimate, at (kappa - 1)(n - L)/k; the CLR p-value matches two million simulated draws; LR and
  T'T match a hand computation from the reduced form; both tests keep their 5% size with weak instruments.
- **The release CI's intermittent failures are gone.** Tests that reopen a saved project in Manual mode record their
  steps as quick ones (or compute what was deferred), so a slow runner's first load no longer defers them; the
  dataset view's timing bounds are 4 s and 30 s; compiled and interpreted runs alternate in the speed tests; the
  disaggregation dialog's Litterman fit is compared with the API's to 1e-7; the Qt system libraries' apt steps are
  tried three times.
- **The oldest-versions job tests this checkout's pymetrix-fiscal**, not the one on PyPI that `[all]` installed, and
  `scripts/oldest_env.py` does the same.
- **THIRD-PARTY-NOTICES.md lists the real-data snapshots** (the US nowcast data and vintages, the QPM demo's Canada
  and US data, the IMF's balance of payments and WEO data); it said every other bundled dataset was simulated.

## 0.1.0a27: a welcome tour, weak-instrument diagnostics, news for bridge equations and a Lab Book for referees (11 December 2026)

The main additions, each detailed in its section below:

- **A welcome tour:** the Start window offers seven tasks (Forecast, Data, Estimation, Nowcasting, Models,
  Reproducibility, Demos), each opening a demo, How do I page or dialog, and **Help → Start here** opens it again.
- **Weak instruments:** the Cragg-Donald, Kleibergen-Paap and effective F for every IV-type estimator, LP-IV,
  shift-share IV and proxy SVARs, with Stock and Yogo's critical values, and cautions that name the statistic, the
  threshold and the standard errors.
- **Nowcasting:** news figure by figure, and order-free (Shapley), for bridge equations and MIDAS, which tracking and
  the refresh store now use; a factor model's revisions by series; ALFRED's vintages cached, several series in one
  call; release calendars from FRED and from rules, with UK and euro-area holidays.
- **Forecasting from the right data:** Forecast…, Conditional forecast…, Backtest… and Make forecast round… start on
  the data the model was estimated on or the forecast made from, and say when other data are used; Compare rounds…
  picks rounds from the store; the Superior predictive ability and Compare many forecasts dialogs take an outturn; a
  backtest shows each refit's estimation sample.
- **Safer projects:** a save over a newer save by another session is refused (`ProjectChangedOnDisk`); model files and
  Dynare includes open on every system; Script with its inputs bundles every load; results from a frozen fit whose
  inputs changed say so.
- **Plugins:** pymetrix-labbook 0.1.0a2 records environments, authors and handovers, verifies and compares
  publication deposits and writes a review bundle; pymetrix-assistant 0.1.0a2 opens Ask with a suggested question from
  the Start window; pymetrix-macro 0.1.0a2 (Dynare includes on every system) is in `[all]`; pymetrix-text adds topic
  models and conceptual complexity (phase 2, from a clone).

**Results that change:** a classic-covariance IV fit is cautioned below Stock and Yogo's critical value rather than
below 10, several endogenous regressors are judged jointly, and a proxy SVAR by its HAC-robust F against 23.1 (the
estimates are unchanged); Next → Forecast… and Backtest… start on the data the model was estimated on, so where two
releases are loaded the forecast may come from the other one; a bridge equation's or MIDAS model's tracking splits
its change into news, revisions and re-estimation; Compare many forecasts refuses backtests scored against different
outturns unless one is chosen; pymetrix-text's rule-based syllable counts, and so readability scores, change slightly
for words such as "ratio" and "households". See Changed and Fixed.

### Added

- **The Start window has a welcome tour, and Help → Start here opens it again.** Under the always-there **Load a data
  file…**, **Open a project…** and **Help contents**, *What would you like to do?* offers seven tasks: Forecast, Data,
  Estimation, Nowcasting, Models, Reproducibility and Demos. Each has a title, one line of copy, a small packaged
  preview (it works offline) and a primary and a secondary action that open an existing demo, How do I page or
  dialog; the steps stay in the How do I pages. **Demos** lists every demo project by a readable title ("Forecast
  round", with its id in small text; `pymetrix.demos.title`), in two columns where they fit and without a preview, so
  the list takes the card, each with an **Open** button, disabled with "Requires the macro plugin." where its dialogs
  cannot be imported (`pymetrix.demos.needs` and `missing`). The long demo list under the buttons is gone; **More ways
  to start** keeps **Load example data…** and the recent projects. Tasks change by a click, the arrow keys or
  **Previous**/**Next**, never on a timer; the preview fades in over 180 ms, at once with the new **Reduce motion** in
  **Edit → Preferences…**. The card stacks its copy and actions
  above the preview in a narrow workspace or at a large font, without a sideways scroll. A cancelled or failed action
  leaves the Start window open (a failure is said on the card); before, its buttons closed it first. **Help → Start
  here** reopens it over an open project without changing the project, and the help contents start with a **Start
  here** page listing the tasks and their pages. With the Assistant plugin, **Ask Assistant about this task** opens
  **Ask** with a suggested question to edit (nothing is sent until **Ask**), and **Connect an external agent…** opens
  the **Connect** tab with connections left off. The previews are drawn by `scripts/make_welcome_previews.py`.
- **Weak-instrument diagnostics for every IV-type estimator.** 2SLS, LIML, IV-GMM and linear GMM fits report, in the
  summary, the Statistics table (`fit.stats`, so `Results.stats("cragg_donald_f", "kleibergen_paap_f")`) and
  `fit.test("first_stage").details`: the Cragg-Donald Wald F, the Kleibergen-Paap rk Wald F with a robust, HAC or
  one-way clustered covariance, Montiel Olea and Pflueger's effective F with one endogenous regressor (now also for
  wrapped estimators with several instruments, and for GMM), and Stock and Yogo's critical values for the design
  (maximal size for 2SLS and LIML, relative bias for 2SLS, 1 to 30 instruments). GMM finds its endogenous regressors
  and excluded instruments by comparing the regressors with the instruments. LP-IV's table adds each horizon's
  effective and Kleibergen-Paap F; shift-share IV's summary gives the first stage's classic (Cragg-Donald), robust,
  exposure-robust (AKM or BHJ) and Kleibergen-Paap F's; a proxy SVAR's gives the HAC-robust F of the target's residual
  on the proxy (`first_stage_robust`) beside the classic one. The statistics are checked against linearmodels'
  `cragg_donald_f` and `kleibergen_paap_f` and by hand (`estimation.weak_iv`).
- **Weak-instrument cautions name the statistic, the threshold and the standard errors.** LP-IV results (naming the
  weak horizons), shift-share IV (the F that goes with the chosen standard error) and proxy SVARs (Montiel Olea, Stock
  and Watson's weak-proxy warning) now carry a "Weak instruments: ..." caution, as IV fits do, in their summary,
  window, Problems and reports.
- **News figure by figure for bridge equations and MIDAS, and revisions by series.** `FittedBridge.news(low, high,
  previous_low, previous_high)` and `FittedMIDAS.news(...)` split the change in a nowcast between two data sets into
  each new figure's impact, with the parameters held fixed: the revisions first (each series' together), then each
  figure in the order it was published (by `calendar=`, a `ReleaseCalendar`, when given, else each series'
  publication lag) is added to the earlier data, its impact the change in the nowcast it makes, its expected value the
  indicator's autoregressive forecast; the parts add up to the change exactly. The result is the same `News` a factor
  model gives, with each figure's release and release day, and records the order in `order` and its provenance. A
  factor model's `News` now shows each revised figure's impact (statsmodels' detailed revision impacts:
  `revision_details`, `revisions_by_series`, a Revisions tab), which add up to `revisions`.
- **Order-free news for bridge equations and MIDAS.** `news(..., shapley=True)` adds, beside the figure-by-figure
  impacts in publication order, each release's and each series' revisions' Shapley value: its impact averaged over
  every order the releases and revisions could have come in, each series' figures kept in period order (a month never
  added before the month ahead of it). It is exact while the sets of releases those orders reach are at most
  `nowcast_news.SHAPLEY_EXACT` (256; a nowcast each), otherwise averaged over `draws` orders drawn uniformly with a
  `seed`, with a standard error; `shapley="figure"` takes each figure on its own. `News.shapley` holds the values with
  the ordered impacts of the same figures, `News.shapley_table()` and the window's **Order-free** tab show them, and
  the summary and provenance say how they were found. Checked against a brute-force average over all 10,080 orders.
  With a linear bridge equation the series do not interact, so the two splits agree except where a series' revisions
  and new figures do (its fill autoregression is re-estimated on them).
- **ALFRED's vintages cached, several series in one call.** `read_vintages` keeps ALFRED's answer on disk
  (`~/.pymetrix/cache/alfred`, or under `$PYMETRIX_HOME`; only the observations and the request without its key,
  never the key): a copy of every vintage is used for a day (`CACHE_DAYS`), one of vintages all in the past for good.
  `refresh=True` asks ALFRED again, `cache=False` neither reads nor writes a copy, and
  `connectors.configure_cache(enabled=False)` turns it off for the session. A table read from a copy says when the
  copy was fetched (`cached`, `retrieved`), and so does the provenance of a revision analysis or real-time backtest
  made from it. `read_vintages(["GDPC1", "PAYEMS"])` reads several series in turn, with a pause between requests
  (`PAUSE`), and gives `{"gdpc1": ..., "payems": ...}`. Vintages from ALFRED… has Read ALFRED afresh under Advanced.
- **Housekeeping for the ALFRED vintage cache.** `vintage_cache_info()` lists the copies kept (series, real-time
  window, when fetched, whether final, observations, size), `clear_vintage_cache(older_than=30, series="GDPC1")`
  forgets all, one series' or old copies, and `configure_vintage_cache(max_mb=200)` keeps the cache under a size
  limit for the session, removing the copies fetched longest ago (never the one just written).
- **Release calendars from FRED and from rules.** `ReleaseCalendar.from_fred(series)` reads FRED's release calendar:
  each series' release (`fred/series/release`) and its days (`fred/release/dates`, scheduled days to come included).
  FRED gives the days, not the period each publishes, so each day is taken to publish the latest period ended before
  it, less the series' own delay (read from its latest figure), and a period keeps its first day (later days are
  revised estimates). It needs a FRED API key, read as `read_vintages` reads it and never kept.
  `ReleaseCalendar.from_rules({"pmi": "first business day", "emp": "first Friday"}, start, end)` gives days by weekday,
  business-day and day-of-month rules ("about the 13th"), skipping weekends and US federal holidays (or `holidays=`), for releases FRED does
  not list. Estimate → Mixed frequency → Release calendar from FRED… and Release calendar from rules… make them.
- **UK and euro-area holidays in release rules.** `ReleaseCalendar.from_rules(..., holidays="UK")` skips bank holidays
  in England and Wales (substitute days, the moved May holidays of 1995, 2002, 2012, 2020 and 2022 and the one-off
  royal occasions included); `holidays="TARGET"` skips the euro area's TARGET2 closing days. Both checked year by year
  against the published lists.
- **Estimation samples for backtests.** A backtest's window has an Estimation samples tab, which a report can include:
  for each origin, the first and last period of its refit and the rows it used, a different count from the forecasts
  scored. Its notes give the row condition every refit kept (inherited from the dataset's active sample, or none
  because the fit's own span overrode it) and the window (expanding from the fit's start, or rolling over the last N
  periods). `Backtest.estimation_samples()` gives the table from `Backtest.samples`, and the provenance appendix's
  sample for a backtest now names the row condition (", rows where eligible == 1").

### Changed

- **Backtest… starts on the data the model was estimated on.** Like Forecast… and Conditional forecast…, choosing a
  model in **Forecast → Backtest…** (or **Next → Backtest…** on a fit) sets **Data** to the dataset it was estimated
  on, as the session recorded it, and says "Estimated on: release" under the model; other data chosen are said under
  **Data** ("Backtest uses data; model estimated on release"), not refused. Where the estimation data are not
  recorded, **Data** stays as it was (the one dataset with the model's series, when there is only one).
- **A classic-covariance IV fit is judged by Stock and Yogo, not by 10.** Its weak-instrument caution compares the
  Cragg-Donald F (with one endogenous regressor, the first-stage F) with Stock and Yogo's critical value for 10%
  maximal size: 16.38 with one regressor and one instrument, higher with more instruments (19.93 with two), LIML's own
  lower values for LIML; where those are not tabulated, the 10% relative-bias value, else 10. Fits with a first-stage
  F between 10 and that value are now cautioned. With several endogenous regressors the caution reads the
  Cragg-Donald F (classic) or the Kleibergen-Paap F (robust, HAC or clustered, said to be indicative) instead of each
  regressor's F, so a fit whose individual F's all pass can be cautioned for weak joint identification, and the
  reverse. A proxy SVAR's summary no longer calls a proxy weak by its classic F below 10: the caution reads the
  HAC-robust F against 23.1.
- **Compare rounds… picks the rounds from the store.** The dialog asks for the **Round store** first, then lists its
  rounds under **Earlier round** and **Later round**, each with when it was made and its last observed period
  ("Committee sign-off · made 2026-02-20 09:00 · data to 2024Q4"), instead of two text fields for names recalled
  exactly; a name can still be typed, and changing the store changes the lists. Opened from the Forecast menu it
  starts on the store the last round was saved to, with its two latest rounds. A saved round's **Next** menu adds
  **Compare with a saved round…**, which opens it with that round's store, the round as the later one and the round
  saved before it as the earlier one. Dialogs can now order their fields for the form (`form_order`) and fill in
  more than one field from the Next menu (`next_from`).
- **A received workfile shows how to recover its comparison.** A comparison of saved rounds, opened where its rounds
  are not, waited for the held Save round steps with only History's tooltips and the Problems pane to say so, and
  running them asked for the store once per round, in a Save dialog. Beside it, under Objects, the window now says
  "Comparison waiting for two saved rounds" with **Choose round-store folder…**: one folder chosen, one confirmation
  (for a project you did not save, as before), and every round it needs is written there; then **Recalculate
  comparison**. The comparison's Status reads "waiting", and its right-click menu offers the same action. Opening
  still writes nothing, and each step's own **Run export…** stays in History.
- **Tracking and the refresh store split a bridge equation's or MIDAS model's change figure by figure.**
  `nowcast_tracking` of a `Bridge` or `MIDAS` now chains their news between days as it does a factor model's: the
  path's columns are news, revisions and re-estimation (no longer new data and re-estimation), `track.news` has a row
  per figure, and the news flow, waterfall and contributions show each series or release. `nowcast_refresh` stores
  their news, revisions and the rest (re-estimation) and writes their figures to the news file, where it stored the
  whole change as other. A plain function of the data, and a component bridge's non-factor components, keep new data.
- **A project's model files open on every system.** A project keeps a copy of each model file its steps read (a
  Dynare `.mod`, an IRIS `.model`, a release calendar's table...), under the file's path. That key was the path as the
  saving system wrote it, and opening looked it up as the opening system wrote it, so a project saved on Linux or
  macOS and opened on Windows after the original file was gone did not find its copy: `policy = read_mod('/home/...')`
  stayed pending with "reads ... outside the project, which is not trusted", although the project held the file with
  the right SHA-256. The key is now the path with forward slashes, the same on every system (`D:/a/m.mod` for
  `D:\a\m.mod`), for the files a project keeps and for the version each step read; keys saved by 0.1.0a26 and earlier
  (each system's own spelling) are found too, so projects already saved open everywhere, and are saved with the new
  key next time. A step's code still names the file as it was written, and a project that is not trusted still reads
  nothing outside itself; linked files are checked as before. A forecast store's folder is also kept as written in a
  step's code (`ForecastStore('/a/rounds')`), not rewritten with the opening system's separators.
- **Pasting a blank at the end of a copied block now clears the cell it lands on.** Copying a number and the blank
  cell below it in the spreadsheet, then pasting over two cells, used to leave the old value in the second cell,
  silently; an automatic fit then kept that row. Copy now ends each row with a line break, as Excel does, and Paste
  takes one line break as the end of the block, so a blank last row (from PyMetrix or from Excel) clears its cell like
  any other pasted blank.
- **pymetrix-macro is in `pymetrix[all]`.** The DSGE layer, on PyPI since pymetrix 0.1.0a26 (0.1.0a1), is installed
  by `pip install "pymetrix[all]"` again, as it was before it left the core; `pip install "pymetrix[macro]"` still
  installs it alone.
- **A forecast goes out of date only when a series it reads changes.** A Forecast step recorded no series of its
  data, so a change to any series made it out of date (Manual) or recomputed it (Automatic): with `a` = `y ~ x` and
  `b` = `w ~ x` on the same data, revising `y` flagged `fb`, the forecast of `b`, with "y in data has changed since fb
  was computed", although its values could not change. A forecast now reads the series its fit's kind says it uses:
  a single equation's series, fe() and C() groupings and weights; a VAR's or Bayesian VAR's variables and the series
  of its exogenous terms; an ARIMA's series and regressors; a Theta or STL model's series. That covers the regressors
  over the forecast periods, the lags a dynamic forecast starts from and the actual values beside it. The ARIMA,
  Theta and STL fits record their series and regressors too. Forecasts of other models (VECM, state space,
  exponential smoothing, equations with ARMA errors or GARCH variance, nonlinear and learned models) and forecasts
  made in typed code still count every series of the data. Values are unchanged.
- **Results computed from a frozen fit whose inputs have changed say so.** Freezing fit `a` and then revising its
  data kept `a` (as it should) and warned about `a` alone: its forecast, recomputed from the frozen coefficients,
  carried no caution, and a report showing only the forecast said nothing. Such a result now says "Forecast fa uses
  frozen fit a, whose inputs have changed" (for any frozen result, directly or through other results) on the step
  that made it (History and Problems), in `Session.cautions` and at the top of a report that shows it, worked out
  again when a held report is run after the project is reopened. `Session.frozen_inputs()` lists them. Freezing
  works as before, and unfreezing refits and clears the caution.
- **A nowcast's news whose breakdown is unavailable says so on every tab.** When the backend's impacts and revisions
  do not add up to the change in the nowcast, they are left missing and `News.note` says why; the News tab and the
  default report said it, but the By series tab showed blank impacts with no warning, and so did a report of By series
  alone. The note is now one of the news' own cautions (`metadata.result_cautions`): the window shows it above every
  tab, Problems lists it, and a report that shows any of the news' tabs says it at the top of Contents. The blank
  impacts stay blank.
- **Script with its inputs bundles every load, not only the last one into each name.** Loading a baseline file into
  `data`, fitting and saving a round, then loading a scenario file into the same `data` exported a script whose
  first `Dataset.read` still named the sender's original file, outside the SHA-256 check: with that file gone the
  script failed, and with it revised the script ran and wrote a signed-off round from other numbers under the same
  approval. Each load step now reads its own copy of the data it read (the copy a project keeps for that step), in
  the check like every other input: `inputs/data/<name>.parquet` for a name loaded once, `<name>-1.parquet`,
  `<name>-2.parquet`... when one name was loaded with different data (the same data is written once). This holds
  for Parquet, CSV, Excel and data-service loads. The sender's files are no longer read, and a changed copy stops
  the script before its first step. `Session.script()` likewise checks each load at its own file and digest.
- **A refresh that fails takes back nothing you could undo or redo, and leaves a saved project saved.** When File >
  Refresh data read the new file but a step after it failed (a generated series whose input the file no longer has),
  the data, results and versions were put back, but the step undone last could no longer be redone, and with Undo
  full (20 steps) the last edit could no longer be undone ("objects have changed since the last step"); a project
  saved a moment before was marked unsaved. Undo, Redo and the unsaved mark are now put back too. The failure is still
  reported and stays in History (it is not saved with the project); undoing the last step takes it out with the step.
- **Compare many forecasts refuses backtests scored against different outturns.** Given one backtest scored against
  the first release and another against the latest data, the model confidence set ranked them on losses computed
  against different actuals, which Compare backtests already refused. It now refuses them the same way, naming the
  first period that differs and both values, unless an **Outturn dataset** is chosen: every backtest's losses are
  then computed on it, so the ranking can change. The dialog records a call to the new
  `forecast_confidence_set(backtests, variable, horizon, ..., outturn=)`, which the generated Python shows, and the
  table's notes say which outturn the losses use and on how many common targets.
- **A backtest's Accuracy table says what its errors were measured against.** Its notes give the outturn the backtest
  records (the first or latest release, or a common outturn given), or say that none is recorded, and say that its
  count, n, is that backtest's own: the forecasts it scored, not a sample shared with other backtests. The notes go with the table into Excel and other reports without the provenance appendix.

### Fixed

- **Next → Forecast… forecasts from the data the model was estimated on.** From a fit, the Forecast dialog filled in
  the model but left **Data** on the dataset called `data`, so with two releases of the same series a fit on the
  newer one was forecast silently from the older. **Data** now follows the model chosen: the dataset the step that made it read, as the session recorded
  it, said under **Estimated model** as "Estimated on: release". Another dataset can still be chosen; that is said
  under **Data** before the step runs and in the forecast itself ("Forecast uses data; model estimated on release":
  the window's banner, its first table's notes, Problems; `metadata.result_cautions`). Where nothing records the
  estimation data (a fit placed in the session) and several datasets have the model's series, **Data** starts empty
  and OK waits for a choice. `Forecast(..., data="")` names the estimation data when the step is recorded. Forecast →
  Conditional forecast… starts on its VAR's data and says other data in the same way. A saved step reopened keeps its
  own data.
- **Make forecast round… records the cutoff of the data the forecast used.** Its **Data** also started on `data`, so
  a round of a current-release forecast recorded the previous release's last observed period (2024Q3 for 2024Q4).
  **Data used for this forecast** now starts on the dataset the forecast was made from, and **Forecast variable** on
  an equation's forecast's target; both follow when another forecast is chosen, until changed by hand. The preview
  names the cutoff ("Last observed gdp: 2024Q4") and follows the forecast, the data and the variable. For a model
  solution or a forecast placed in the session, whose data are not recorded, **Data** starts empty and says so: a
  round made so records its cutoff as not known rather than another release's. The notes box starts three lines high,
  last, under **Notes and sign-off**, so the preview stays in view.
- **A received workfile's held steps are no longer called failed.** The status bar said "Last step ✗ failed" for a
  report export held when the project was opened; it now says what the export waits for ("Report export waiting for
  comparison"), then offers **Export report…** once it can run.
- **A session that has fallen behind its project file can no longer overwrite another session's save.** Two windows,
  processes or people who opened the same `.pymx` could each save, and the later save silently replaced the earlier
  one whole: the first author's steps, series, fits and Lab Book entries disappeared, and the Lab Book of the surviving
  file still verified, because the lost save was simply outside its chain. A session now remembers the revision of its
  file as it opened or last saved it (the SHA-256 of the file's bytes), and saving to that file checks, under a short
  per-file lock (`.<name>.lock` beside it, created exclusively, the same on Windows, macOS and Linux, and taken over
  if a crashed process left it), that the file is still that revision. If it changed, the save is refused and the file
  is left byte for byte as it was; the session keeps its unsaved work. In code, `save_project` raises
  `ProjectChangedOnDisk` (`pymetrix.errors`, a `PyMetrixError`): save to another path, open the file again, or pass
  `overwrite=True` to replace it regardless. In the app, File → Save project says "This workfile changed on disk.
  Save your changes to a copy or reopen the latest version." with **Save a copy…** and **Reopen the latest
  version…** (which asks first about the unsaved changes). A new project, Save as to another file, a file deleted
  since it was opened, sessions without a known revision, and autosave and feedback copies (`as_copy=True`) save as
  before; an autosave copy now records the project's revision, so recovered work is refused in the same way if the
  project was saved after the crash. Saving checks before the Lab Book records the save, so a refused save leaves no
  "saved" entry behind; a save refused or failing later, under the lock (another session saved while the archive was
  being written), puts the session's attachments back as they were, and the Lab Book takes back its entry. Opening
  reads the file once more, to take its digest. Nothing is merged. The help topic *Reading and writing projects from
  programs* and the how-to *Save, reopen and share a project* describe the revision check, `ProjectChangedOnDisk`,
  **Save a copy…** / **Reopen the latest version…** and the lock file.
- **The Superior predictive ability dialog has an Outturn field.** `Backtest.spa` took `outturn=` but its dialog
  did not, so backtests scored against different releases could not be tested from the app: the test was refused,
  naming the conflicting period, with no way to choose the common outturn. Forecast → Superior predictive ability now
  has the Outturn dataset field (advanced) that Compare backtests, Combine forecasts and Compare many forecasts have,
  recorded in the generated code as `outturn=`, and the result's details say which outturn the losses use.
- **A report's appendix says "data vintages" throughout.** A real-time backtest's row read "y: 12 vintages, ... ; the
  vintage differs by forecast origin" under the column "data vintages (release dates)", and a real-time study's data
  type said "from the vintages published"; both now say data vintages, as the column and the Reports help topic do.
- **A fan chart says what it leaves out.** A fan drawn over fewer dates than it covers (`span`) or a narrower range
  of values (`ylim`, or a panel's `set(ylim=...)`) lost periods or the ends of its bands without a word. The footnote
  now adds, when it happens, "Clipped: the fan's periods 2025Q1 to 2025Q2 are outside the dates shown; the value axis
  cuts off the fan's bands above 4." (in the drawn figure, its alt text and its matplotlib code; the figure's data are
  unchanged). `FanChart.plot` also says how much probability lies outside the widest band ("Bands of 10% to 90%: the
  outer 10% of the probability is not drawn.").

### Plugins

- **pymetrix-assistant: `open_ask_draft(topic_id, question)` and `open_connect()` on the panel.** The first shows the
  Ask tab with the question in the box, or, where a question is already being written, offers it on a button
  instead of replacing it; the second shows the Connect tab. Neither sends anything, chooses a provider or starts
  the server.
- **pymetrix-labbook writes a review bundle for a referee.** `export_review_bundle(project, path)` and
  `pymetrix-labbook review-bundle study.pymx [-o FILE] [--deposit DIR] [--no-replay] [--trust]` write one zip a
  reviewer can check offline: the workfile, its lab book (`labbook.jsonl`), the deposit's `SUBMISSION.json` and the
  publication files it lists (at their paths, so `verify-submission .` runs in the unpacked bundle), and `REVIEW.md`:
  the verify headline, the sessions with their authors and environments, each fit with its recorded estimates and
  replay status, what was tried, the declared branches and their verdicts, the declared external preparation steps,
  the deposit's files, every file's SHA-256, and "How to check this" with the exact commands. Its entries are sorted,
  with a fixed time and permissions, so the same inputs give the same bytes; it records no personal path or host name
  of its own, and says (without naming them) when the hash-chained lab book quotes the folders the work was done in.
  The bundle is written whether the checks pass or not; the command exits 1 when they do not.
- **pymetrix-labbook records preparation done outside PyMetrix.** `declare_external_step(session, name, command=...,
  inputs=[...], outputs=[...], note=...)` and `pymetrix-labbook declare-external-step study.pymx NAME --command ...
  --input FILE --output FILE` (which saves in place) record a Stata do-file, an R script or an edit by hand as an
  `external_step` entry: each file by its name, SHA-256 and size (no folder), and the command with each absolute path
  reduced to its file name. `verify` lists each step under its session and checks each output present beside the
  workfile (or given with `--source`): "Prepared input matches declared step", "Prepared input differs from declared
  step" (a warning, and not complete for `--strict`) or, when absent, "not checked". A first input that is a declared
  step's output gives the "Verified from prepared input" headline, naming the step. Lab books stay readable by
  pymetrix-labbook 0.1.0a1, which verifies them and lists the new entries.
- **pymetrix-labbook previews a submission before writing it.** `preview_submission(project)`,
  `export_submission(..., dry_run=True)` and `pymetrix-labbook submission ... --dry-run` list what the export would
  write (the inventory and each file, with its size, whether it is new or replaces a file, and the citations and
  terms it carries) and the warnings (files in the deposit no inventory lists, files an existing inventory lists that
  are missing, an inventory it would refuse to replace or the hand declarations replacing it drops, exports that
  failed or carry no numbers, a session's unsaved changes), and write nothing. The Lab book panel has a **Preview
  submission…** button beside Verify workfile and Verify submission…, showing the same text with Copy.
- **pymetrix-labbook verifies a publication deposit: Verify submission.** A deposit's tables, figures and point
  index sat beside the workfile with nothing to check them, so a figure left over from an earlier submission passed
  whenever the workfile did. A submission inventory (`SUBMISSION.json`) now ties each file to the workfile's SHA-256
  and Lab Book head, the results and lab-book entries it comes from, its own SHA-256, and the numbers behind it (a
  table's cells; a figure's points, from its point index, with their source fits). Each item is scoped to its archive:
  it cites the workfile digest and chain head, and each fit entry by its hash and the term used, so two forks' entry 8
  named `headline` are told apart ("Table 1 cites another workfile."). `pymetrix-labbook submission`
  (`export_submission`) writes it and runs the workfile's held exports into the deposit, inventoried automatically;
  `pymetrix-labbook declare` (`declare_output`) adds a file made by another renderer, reading a CSV's numbers from
  its columns. `pymetrix-labbook verify-submission` (`verify_submission`; the audit tools' `verify_submission`)
  reports the workfile replay, the numerical output (recomputed from the replay, within a tolerance) and the
  publication files apart, and names what does not match: "Workfile verified. Figure 1 does not match the revised
  submission.", with `results/curve.png` in the details. It exits 1 on a mismatch, a missing file or no inventory,
  and with `--strict` 2 when something was not checked; it never writes into the deposit. A pymetrix export whose
  bytes differ is run again into a scratch folder first. `Verification.publication` lists each file's status, and
  `strict_problems` each mismatch.
- **pymetrix-labbook's Verify submission checks every recorded cell, not only coefficients, standard errors and N.** A publication
  table's t statistics, p-values and confidence intervals (by term, as the fit's coefficient table gives them) and the
  fit's statistics (R², adjusted R², the regression's standard error, the residual sum of squares, the
  log-likelihood, AIC, BIC, Hannan-Quinn, the residual degrees of freedom and Durbin-Watson) are read from its
  columns (`t_stat`, `p_value`, `ci_low`, `ci_high`, `r2`, `adj_r2`, `aic`...; `--column` maps others) and checked
  against the replay; a pymetrix export is inventoried with every one its results have. Without a replay, the lab
  book's record gives the t statistic too; the others are listed as not checked.
- **pymetrix-labbook: Verify workfile and Verify submission… in the app.** The Lab book panel has two new buttons: **Verify
  workfile** runs `verify` on the project as last saved (saying so when the session has unsaved changes), and
  **Verify submission…** asks for a deposit's folder and runs `verify_submission` on it; each shows the report the
  command line prints, with Copy.
- **pymetrix-labbook: `declare-environment` and `declare-branches` at the command line.** `pymetrix-labbook
  declare-environment study.pymx --lock prep/requirements.txt --python 3.12.14 --package numpy==2.5.5 --note ...`
  (`--stage`, default `preparation`) and `pymetrix-labbook declare-branches study.pymx study-r2.pymx study-k7.pymx`
  record the declarations of `declare_environment` and `declare_branches` and save the project in place, as
  `handover` does (with `--author`, `--note` and `--trust`); a save over a project saved meanwhile is refused, with
  exit code 1.
- **pymetrix-labbook's fingerprints cover a fit's uncertainty and sample.** A fit was fingerprinted on its
  coefficients alone, so the same regression on the same sample with HAC standard errors (0.086) and with classical
  ones (0.123) had the same fingerprint, and a replay that changed only the covariance passed. A fit's fingerprints
  now also cover its covariance matrix (or standard errors) and the sample it actually used, with N
  (`fingerprint(obj)` gives the combined one, `fingerprint(obj, scheme=1)` the coefficients alone, and
  `fingerprint_parts(obj)` each). Lab books written before still verify: their fits are compared on the coefficients
  they recorded, and the rest is reported as "older fingerprint: coefficients only", not as a mismatch.
- **pymetrix-labbook's `verify` says how far it went.** It said "Verified: no errors." whatever it had checked: with
  the replay off (the audit tools' `verify_report` by default), and for a reference-only project whose source could
  not be read, so that nothing was replayed. Its headline now reads "Chain and save coverage verified · project
  replay not run", "Record verified · numerical replay blocked by unavailable source" (with "0 results replayed"
  and the results that depend on the source named), "Record verified · project replay incomplete", or "Chain, save
  coverage and project replay verified", and the report counts the results replayed. A missing referenced file no
  longer stops `verify` with an error: it is reported as blocked; a changed one is reported as a refused replay, an
  error. `pymetrix-labbook verify --strict` (`Verification.complete`; `verify_report(strict=True)`) exits 2 when there
  is no error but the numerical replay was not complete, for editorial automation.
- **pymetrix-labbook's replay lists what it compared, object by object.** A manifest names each object with the
  criteria compared (data values; fit coefficients, covariance or standard errors, actual sample) and each object it
  did not compare, with the reason: steps not run, exports, charts, workbooks and diagnostics (no fingerprint), and
  fits the lab book keeps that are no longer in the project, such as a fit recorded and then undone.
- **pymetrix-labbook reports the replay's input apart from the delivered source.** Each dataset read from a file says
  what the replay used ("Replayed from embedded snapshot · delivered source not checked", or "Replayed from
  referenced file"). Given a source file (`--source FILE`, `verify(path, sources=...)`) or approval to read outside
  the project (`--trust`), it compares the file's SHA-256 with the raw SHA-256 recorded at import and reports
  matches, differs or unavailable; a file that differs is a warning, since the replay used the embedded snapshot. The
  notice pymetrix gives while opening ("Using the saved copy: the source file has changed since import") is kept
  among the warnings; it was dropped.
- **pymetrix-labbook names the input boundary.** When the first recorded input is a file that a note or the brief
  says was prepared beforehand, the headline is "Verified from prepared input · raw preparation outside this
  workfile", with the input's name and SHA-256: the estimation is verified, a run from the raw data is not.
- **pymetrix-labbook no longer calls a script's steps a person's.** A Python call that declared no actor was shown as
  "person agent (python)" (the login, read as a person). It is now "Python script · local account agent · actor role
  unspecified". The README shows `acting(session, Actor("agent", name, "python"))` for scripts that say who ran
  them, and says the label is self-reported.
- **pymetrix-labbook records the environment of each session.** A replay in a later environment could not be told
  from one in the original, because nothing recorded Python, the platform or NumPy's version: two authors with
  different NumPy wheels left identical save rows. Each `opened` and `saved` entry now holds a session identifier and
  its environment: Python version and implementation, platform and machine, the versions of numpy, pandas, scipy,
  statsmodels, pymetrix, the recorder and the installed pymetrix plugins, and a lock digest of every installed
  distribution (the list itself the first time a digest appears). No host name or path is recorded.
  `declare_environment` records an environment run outside PyMetrix, such as the data's preparation, with its lock
  file's SHA-256. `verify` reports **Same recorded environment**, **Environment differs** (naming the change:
  "numpy 2.5.5 → 2.6.0rc1 (session …, entry 8); pymetrix and the recorder unchanged") or **Original environment
  unspecified** beside the replay; a difference is context, never an error. It also lists each session with its
  account label, declared author, interface and environment (`pymetrix-labbook sessions`). Lab books written before
  still verify, and the new fields are ignored by earlier verifiers.
- **pymetrix-labbook tells account labels from declared authors, and records a handover only when asked.** On a
  shared account every author looked alike, and a name set after opening left the open under the account label with
  nothing linking the two. `open_project(path, author=...)`, `declare_author(session, name)` or
  `PYMETRIX_LABBOOK_AUTHOR` declare who works in the session: the `opened` entry keeps its account label, and later
  entries are "declared author Ana (self-reported)"; account labels read "local account qa-shared" (the app's too,
  which read "person geoff (app)"). `acknowledge_handover(session, note=...)` and `pymetrix-labbook handover` record
  a handover naming the save it acknowledges; opening without saving still records nothing, and the report says so.
- **pymetrix-labbook says the scope of a verification.** The report reads "Scope: This workfile only · 2 fits recorded
  in this workfile"; `declare_branches(session, [...])` names sibling workfiles, and `verify` compares each one present
  beside the project with it (`compare_runs` on the fits both have: the branch replayed in memory when the project is,
  else both from their lab books' records; a branch is only read, never written) and lists the rest as missing:
  "declared branches: study-k7.pymx: different sample (2000Q1, 2000Q2 dropped), different results (1 shared fit; 1
  only there); study-r2.pymx: same sample, identical results (1 shared fit); missing study-gone.pymx". A branch that
  cannot be read is "not compared (why)", and one that cannot be replayed is compared from its record, which the
  verdict says.
- **pymetrix-labbook compares two runs criterion by criterion.** `compare_runs(a, b, tolerance=1e-8)` keeps apart the
  internal fingerprints, the exact sample membership, the coefficients and uncertainty, the bytes of the files read,
  the stages that ran and the environment, and sums them up: "same sample, numerically equivalent results, different
  input bytes"; "different sample (1960Q2 dropped), …"; "Preparation blocked: Pandas missing; estimation from raw did
  not run"; "…; editor replayed from the archived design". Fits now record the runs of periods they used (`rows`).
- **pymetrix-labbook compares two publication deposits.** `compare_submissions(a, b, tolerance=1e-8)` and
  `pymetrix-labbook compare-submissions A B [--tolerance] [--no-replay] [--trust] [--strict]` take two deposits (a
  folder, its `SUBMISSION.json`, or a zip archive of it, unpacked into a scratch folder) and keep apart the fits in only
  one workfile, the citations of each publication file (by label and result) in only one or with other terms, the
  shared fits' sample membership, coefficients and standard errors beyond the absolute tolerance (each counted), a
  fingerprint scheme that differs, the publication files' bytes by SHA-256, the environments the workfiles were last
  saved in (context, never a failure) and each deposit's own workfile replay status (`verify_submission`). The fits are
  the replayed results when both replay, else the lab books' records. The headline reads "Same fits and numbers;
  Figure 1 bytes differ" or "Revised submission adds 1 fit; sample changed in classic; 2 coefficients changed beyond
  tolerance; …". The command exits 0, and with `--strict` 1 when a shared fit's sample, terms, coefficients or
  standard errors differ beyond the tolerance. The audit tools add `compare_submission(other)`. Nothing is written
  into either deposit.
- **pymetrix-labbook opens projects only through `pymetrix.extension.open_archive`** (extension API 1.15); its own
  copy of the checks, for pymetrix 0.1.0a25, is gone. The same files are refused with the same messages.
- **pymetrix-text, phase 2: topic models and conceptual complexity** (docs/design/text-plugin.md, section 14; from a
  clone, `pip install -e packages/pymetrix-text`).
  - `TopicModel(topics=8, seed=20261208).fit(corpus.terms(min_df=2, max_df=0.9))` fits latent Dirichlet allocation
    to counts: scikit-learn's variational Bayes (batch, the base install) or, with `engine="gibbs"`, tomotopy's
    collapsed Gibbs sampler (the new optional `[gibbs]` extra; without it the dialog and the error say how to install
    it). A seed is required and one worker is used, so a fit repeats exactly; provenance records the engine and its
    version, every setting with the defaults applied, the vocabulary's fingerprint and the iterations run.
  - `FittedTopicModel` keeps its own numbers (the topic-term matrix, vocabulary, shares and variational parameters;
    no library object), so a saved project reopens with the same topics, and `transform` still works there. It has
    `top_terms`, `label({0: "inflation"})`, `shares()` (a `TopicShares` measure by document for `to_series`; from a
    fit to sentences, by sentence or averaged within each document, by number or by words), `transform(dtm)` (other
    documents at the fitted topics), `coherence()` (UMass, equal to gensim's), `perplexity()`, `statistics()` and
    `match(other)` (topics paired by the Hungarian assignment on the Hellinger distance).
    `TopicModel.compare(dtm, topics=(5, 10, 15))` reports mean coherence and held-out perplexity by number of topics.
  - `conceptual_complexity(corpus, jargon)` adjusts the jargon share for how jargon spreads over the terms of each
    topic and over topics (the jargon list's categories), with its components (jargon share, dispersed share, coverage
    weight, topics covered) and a By topic view. It is published under this neutral name, from the user's own jargon
    list, until the authors of the working paper it follows agree to its being named after them.
  - In the app: Text → Conceptual complexity…, Topic model…, Label topics…, Topic shares… and Compare numbers of
    topics…; views of the fit (Summary, Top terms, a heat map of shares by year, Statistics, Coherence), its shares
    and the comparison; the help topic `text-topic-models`, and conceptual complexity in `text-complexity`.
  - A task page, *Measure central bank communication and use it in a regression* (Help → How do I…, number 25):
    from the example corpus to tone, topic shares and conceptual complexity, monthly series beside the economy's,
    an equation for the 10-year yield and a local projection, with the numbers to expect.
  - Checks: the same seed gives identical topics twice, in a second process and after a project is saved and
    reopened; on a corpus simulated from ten known topics, scikit-learn's and tomotopy's topics are each within a
    Hellinger distance of 0.2 of the truth and of each other, and gensim's within 0.35; coherence equals gensim's
    `CoherenceModel(coherence="u_mass")` to 1e-10; conceptual complexity's components match a toy corpus worked by
    hand, and the index ranks the example corpus's 2022 statements (planted jargon) first.
  - `DocumentTermMatrix` gains `words` and `level` (each document's words, and whether the rows are documents or
    sentences); a matrix saved before reads back as documents without word counts. tomotopy joins the plugin's
    `[test]` extra.
- **pymetrix-text counts "ratio" and "households" right.** The rule-based syllable counter gave "ratio" (and "patio",
  "ratios") 2 syllables, taking its "-tio" for the one-syllable "-tion", and "households" 3, sounding the e of
  "house". A word ending in "-tio(s)" now counts the i and o apart, and the silent e ending the first part of a
  compound before "hold", "holder" or "work" ("households", "shareholders", "framework") is not counted; "nation",
  "rework" and "network" are unchanged. The 200 hand-counted words now all match. Readability scores computed with
  `syllables="rules"` on text containing such words change slightly.
- **Dynare files that include others open on every system too.** pymetrix-macro: `@#include` and `@#includepath`
  are found from the model file's path read as the system that recorded it wrote it (a Windows path, with a drive
  or backslashes, or a POSIX one), not as the opening system would: on Linux, the folder of `D:\a\model.mod` was
  taken to be `.`, so a project saved on Windows looked for its included files in the wrong place and both import
  steps stayed pending. Every included file is kept under its own full path (two `valeurs.inc` in different folders
  stay distinct), and each import step still reads the versions it read when it ran. An include's path may use either
  separator; one that is absolute on any system, or goes up out of the model file's folder, is refused as before.
- **pymetrix-finance uses pymetrix's trading calendar** (`pymetrix.extension`'s `holiday_dates`, `trading_calendar`,
  `on_trading_calendar` and `next_trading_days`, extension API 1.15) instead of its own copy, which it kept while its
  floor was pymetrix 0.1.0a25. The two were the same code, so the HAR's days, holidays and forecast dates are
  unchanged.

### Development

- **The plugin-floors job runs pymetrix-macro's and pymetrix-ha's tests**, now that their floor, pymetrix 0.1.0a26,
  is on PyPI: it copies the core tests' conftest, whose fixtures pymetrix-macro's tests use, and installs the
  first-party plugins a plugin's `[test]` extra names (pymetrix-ha's representative-agent check needs pymetrix-macro).
- **The weak-instrument cut-off is checked against Montiel Olea and Pflueger.** Tests now pin 23.1 to their simplified
  critical value (the 95% quantile of a noncentral chi-squared with one degree of freedom and noncentrality 10:
  23.1085), and the effective F with several instruments under a robust covariance to its definition; the behaviour
  is unchanged.

## 0.1.0a26: DSGE models as a plugin, the multivariate filter, classifiers and safer projects (9 December 2026)

The main additions, each detailed in its section below:

- **DSGE models are a plugin of their own, pymetrix-macro 0.1.0a1** (`pip install "pymetrix[macro]"`; not in `[all]`
  yet): rational-expectations solution, OccBin, regimes, model estimation, DSGE-VAR, optimal policy, sweeps, Dynare
  and IRIS files and the templates. Old scripts and projects work unchanged with it installed, and say how to install
  it without; the core keeps the equation-system engine, scenarios and stochastic simulation.
- **Potential output and real-time gaps:** the multivariate filter of Blagrave et al. (annual, with consensus
  forecasts, and quarterly), the QPM with the filter's labour block, bands with parameter uncertainty, real-time output
  gaps with Orphanides and van Norden's revision statistics, and Kalman-filter tunes recorded with their sources.
- **Machine learning:** decision trees, extra trees and support vector machines; classifiers for binary and
  categorical outcomes, with probabilities, scores, confusion tables and ROC curves; a settings search,
  `tune_learner`.
- **Estimation and statistics:** Shapley decomposition of R-squared, bootstrap selection stability of the lasso,
  rounding diagnostics for survey answers, and Cholette-Dagum benchmarking.
- **Forecast rounds:** a round keeps the forecast's own intervals, says when judgement overrides a condition, and a
  comparison of two rounds names every changed input, release date and tune.
- **Security:** opening a project never writes files and, untrusted, reads nothing outside it; archives are checked
  before they are read; API keys given to a call are used, never kept or shown.
- **Plugins:** pymetrix-fiscal is on PyPI and in `[all]`; new, from a clone: pymetrix-text (text as data, phase 1) and
  pymetrix-official-stats (a consumer price index, quarterly national accounts, the Compile menu); extension API 1.14
  to 1.16.
- **Speed:** a large dataset's window opens in a moment, and nowcast backtests use their worker processes only when
  it pays.

**Results that change:** refits made from a fitted equation (GETS and indicator saturation, the specification grid,
conformal intervals, the nowcast backtest, a VAR backtest under zero restrictions) keep its row condition, weights,
requested start and restrictions, so their numbers change where those were set; a joint Wald test the covariance
cannot support, and forecast options that cannot be applied, are refused; a real-time study with only some inputs
vintaged says so; a dynamic factor model's news adds up under the default fit. See Changed results.

### Changed

- **pymetrix-fiscal is on PyPI (0.1.0a1) and in `pymetrix[all]`.** Debt sustainability analysis and cyclically
  adjusted balances now install with `pip install "pymetrix[fiscal]"` or `"pymetrix[all]"`.
- **DSGE models are now the pymetrix-macro plugin.** Rational-expectations solution
  (first, second and third order), OccBin and its filter, known-date regimes, model estimation (Kalman filter,
  particle filter, Metropolis-Hastings, sequential Monte Carlo, NUTS), DSGE-VAR, identification, calibration,
  optimal policy and control, stability mapping, parameter sweeps, Dynare and IRIS model files, pymetrix's model text
  (`ModelSource`) and the templates (`new_keynesian`, `rbc`, `gap_model`, `qpm`, `mvf`) moved out of the core into
  `packages/pymetrix-macro` (import `pymetrix_macro`), with their dialogs in the Model menu and their tests. Users of
  DSGE models, Dynare or IRIS files, or model estimation now need the plugin, pymetrix-macro 0.1.0a1, released with
  this version: `pip install "pymetrix[macro]"` (or `pip install -e packages/pymetrix-macro` in a clone). `[all]` does
  not include it yet; it joins in a later release. The core keeps the equation-system engine:
  `Model`, its solvers, Model → Solution → Solve model…, scenarios, stochastic simulation, plans and decompositions, and the
  EViews and FRB/US readers, so single-equation forecasts, systems and semi-structural models need nothing more.
  - **Old code works unchanged with the plugin installed:** `from pymetrix import read_mod, templates, sweep`,
    `from pymetrix.models import LinearSolution`, `from pymetrix.commands import LoadTemplate` and the old module
    paths (`from pymetrix.models.dynare import read_mod`, which forward to `pymetrix_macro.dynare`; to be removed in a
    later release) find the plugin's names; without it each says how to install it, `pip install "pymetrix[macro]"`; the error messages, the
    Plugins needed note, the help topics and the install guide say the same (`pymetrix._macro.INSTALL`; `PUBLISHED`
    switches it to a clone's or a matching wheel's install for a build made before the plugin is on PyPI).
  - **Old projects open:** recorded calls and dialogs keep their `pymetrix:` IDs, and saved settings their type
    names (`pymetrix:Regime`; the others through `codec.TYPE_ALIASES`), so a project saved by 0.1.0a25 that solves,
    estimates and sweeps a model gives the same results with the plugin (tests/test_macro_old_project.py). Without
    the plugin it opens with those steps kept, not run, naming pymetrix-macro, and saving it keeps them. That
    includes a project that reaches the DSGE layer only through typed code (`from pymetrix import templates`, or
    another moved name): Python's own "cannot import name 'templates' from 'pymetrix'" is now reported as the
    plugin it needs, so the Plugins needed note names pymetrix-macro and how to install it, as for a recorded
    template or Dynare step, rather than listing that message as a plugin (tests/test_macro_install_hint.py).
  - **For plugin authors:** extension API 1.16 adds what the plugin takes from the core (the engine's parts,
    recording and provenance helpers, the dialogs' text helpers, `register_real_time`, `ModelLayer`, `check_eviews`),
    and makes `pymetrix.expr`, `pymetrix.mcmc` and `pymetrix.nuts` stable modules. pymetrix-eviews checks EViews model
    text with `check_eviews`, so it does not need pymetrix-macro.

### Changed results

- **A forecast from Kalman-filtered data keeps the data's cutoff, release dates and tunes.** The filter's estimates
  (`StateSpaceSystem.filter`, an estimated model's `filter`, the MVF's and QPM's) dropped the data's vintage, and a
  model solution from them recorded none, so a QPM round from dated data said "policy: unknown", its report appendix
  "not recorded" for release dates, and comparing rounds "cannot tell". The estimates now keep the request and a
  record of the series read and their release dates (`meta.extra["lineage"]`); the solution's provenance has
  `vintage_request`, the release dates and a forecast record, and `.solved()` keeps it. New `tune_source` (Tune
  sources in the Kalman filter and Data contributions dialogs, `g_bar=potential`) records each tune's source object,
  fingerprint, cutoff and release dates. A round's `changes` and `compare` list release dates and tunes item by item
  (a consensus update shows as the tune's source series released later, GDP's dates unchanged), and a report's
  appendix adds "data as of" and "tune sources".
- **A joint Wald test that the covariance cannot support is refused.** With a cluster-robust covariance from two
  clusters, the covariance of two restrictions has rank one, yet the joint test was reported (Wald around 1e17, or
  negative, with p of 0 or 1, on 2 degrees of freedom). The restrictions' covariance rank is now checked in a scale-free
  basis; a test of more restrictions than that rank is refused, naming it. Full-rank and nearly collinear full-rank
  cases are unchanged.
- **A real-time study with only some inputs vintaged says so, and `strict=True` refuses it.** `real_time` dates
  only the series given vintages; every other input of the method was the latest data cut at the end period, which
  cannot leave out a later revision of an earlier period, yet the result was labelled real time and "as of" the
  vintaged series' release. On the QA example (the annual multivariate filter, GDP the only archive) a 2024
  one-year-ahead consensus update released on 20 February 2025 moved the 2024 gap "as of 2025-02-12" from +0.721654
  to -0.743722. Such a study is now **partial real time**: each row's `coverage` ("partial: obs_l_gdp vintaged;
  obs_pi, obs_growth_c0, obs_growth_c1 from latest data"), the summary, the provenance and a report's appendix (so
  the Excel export) name what was vintaged and what came from the latest data. The numbers are unchanged; the default
  stays not strict so existing studies run. `strict=True` refuses a study unless every populated input of the method
  has vintages, is derived from vintaged series or is declared known in advance (`fixed=`), naming the others; with
  every input vintaged the QA estimate is +0.831557 whether or not the update came. `register_real_time` takes
  `inputs=`, the series a method reads (the model layer's templates, fitted models and systems give their observed
  series).
- **A forecast round keeps the forecast's own intervals, and its fan draws them.** A round kept each path's mean and
  standard error and dropped the interval columns, so its fan was a normal band around the mean: a VAR forecast with
  the 2025Q1 policy rate held between 2.10 and 2.25 had a simulated 90% interval of [2.104180, 2.235726], and its
  round's fan [2.091225, 2.226557], below the bound. A round now keeps the quantiles of a simulated, Bayesian,
  bootstrapped or bounded forecast (`rate_lo90`, `rate_hi90`, `rate_median`) and records what the intervals are
  (`ForecastRound.intervals`: normal or the forecast's own quantiles, their coverage and what they reflect); the
  store, a reopened project and the exported script keep both, and the fan draws [2.104180, 2.235726]. By default
  the fan draws the coverages kept (normal forecasts: 30%, 60% and 90%, as before; an equation's Student t intervals
  are recorded as such and its normal fan says so). A band at another coverage is a
  normal approximation, named in the footnote and cut at any range the forecast was conditioned on; so are the bands
  of rounds saved before (these open as before). Judgement moves the quantiles with the path. The round's Paths view
  says what the intervals are; an Intervals view lists the kept bands.

- **Judgement that moves a conditioned value says it overrides the condition.** With the 2025Q1 rate fixed at 2.20
  by an exact condition, Adjust round's +0.50 issued 2.70 with the condition's zero standard error, while the
  Conditions table still listed "= 2.2" with nothing to say it described the forecast before judgement. The round's
  Conditions table (and its Excel sheet) now says its conditions are the model forecast's before judgement and has an
  "after judgement" column ("overridden: issued 2.7 in 2025Q1"); the Paths, Conditions and Judgement notes name the
  override and say the zero standard error was inherited from the condition and that the other paths were not
  reconditioned. `ForecastRound.condition_overrides()` lists such cells, and the store's record keeps them. Judgement
  still never reconditions: rerun the conditional forecast at the new value for that.

- **A round made from another no longer shares its frames.** A judgement round shared the parent's `base` and history
  frames and the dictionaries of its conditions, so `child.base.at["2025Q1", "rate"] = -42` also rewrote the
  parent's recorded base (2.20 became -42). A round now copies its paths, base, history, conditions, judgement log,
  source, labels and intervals when it is made, so every round (by judgement, a reload or the constructor) owns them.

- **An IV fit with weak instruments says so as a caution, not only as a number.** The first-stage F was in the notes
  (0.59 for one instrument and one endogenous regressor, against 250 for a strong one) with nothing saying that
  conventional inference may then be unreliable. Linear IV, LIML and IV-GMM fits now carry a "Weak instruments: ..."
  result caution, the same mechanism as a fit that did not converge: first in the summary's notes, above every view of
  the result window, in Problems and the step's History record, and at the top of reports. It names the statistic
  and its value and points to the weak-instrument-robust tests (Test → Weak-instrument tests: Anderson-Rubin, its
  confidence set, Stock-Wright). The criterion follows the covariance and the instruments, not one cut-off: with one
  endogenous regressor and the classic covariance, a first-stage F below 10 (Staiger-Stock); with a robust, HAC or
  clustered covariance, Montiel Olea and Pflueger's effective F, now in the notes as "Effective first-stage F", below
  23.1 (their conservative critical value; where it is not available, the robust F against 23.1, said to be only
  indicative); with several endogenous regressors, any one's F below those, with a note that individual F's do not
  measure joint identification. A fit with strong instruments has no caution.
- **A wrapped IV fit's robust first-stage F is an F.** With a robust, kernel or clustered covariance, LIML's and
  IV-GMM's "First-stage F" was linearmodels' Wald statistic, q times the F with q excluded instruments; it is now
  divided by q, as the classic one is (unchanged with one instrument or the classic covariance).
- **A dynamic factor model's news adds up under the default fit.** After the quasi-Newton refinement, the fit
  evaluated EM's likelihood on the same statsmodels model, which left that model's state-space matrices at EM's
  parameters while the fitted results (and their nowcasts) were the refined ones. `news` reads those matrices, so its
  impacts and revisions were computed from a mix of the two: on the QA example (one new monthly figure, one revised)
  the 2017Q4 nowcast moved by +0.267296 while news gave +0.412247 to revisions and +0.209097 to the new figure. EM's
  likelihood is now taken before refining, and news gives +0.047555 and +0.219741, statsmodels' own news at the same
  parameters. Nowcasts and parameters are unchanged. A breakdown that does not add up to the change (to a relative
  1e-6) is now reported as unavailable: `News.revisions` and the impacts are missing, `News.note` says by how much it
  failed, and nowcast tracking, refreshes and component bridges show the change unsplit rather than wrong parts.
- **A round comparison names a changed forecast input.** A forecast's record fingerprinted only the target's data up
  to the cutoff, so two rounds from the same fitted `gdp ~ cost` and the same GDP history, with the cost assumption
  raised by 0.5 in 2026Q1, differed by +0.796475 in 2026Q1 GDP while `ForecastStore.compare` said "Nothing recorded
  changed between the rounds but the paths." A forecast now records, under `inputs` and apart from the data up to the
  cutoff, each other series the model read for the forecast periods: the largest lag it is read at, the periods with
  values in the window read and a fingerprint of its values there. The window reaches back by that lag, so
  `gdp ~ cost[-1]` forecast from 2026Q1 records cost from 2025Q4. The comparison says "forecast inputs: the
  forecast-span values of cost changed (2026Q1 to 2026Q4)". With `gdp ~ cost[-1]` and only the 2025Q4 cost
  revised by 0.5, the 2026Q1 forecast moves by half the coefficient, and the comparison says "... changed (2025Q4 to
  2026Q4, reaching back 1 period before the forecast for its lag)". Rounds that do not record their forecast inputs (saved by 0.1.0a25 or before, or made without a fit)
  still load; their comparison gives a "cannot tell" row for the forecast inputs, not "unchanged". The provenance
  table shows the inputs as "forecast inputs".
- **A round comparison names an input read through ARMA errors' residual history.** An equation with ARMA errors (or
  a GARCH variance) forecasts from its errors' recursion, which runs from the fit's first period, so its past
  residuals, and the inputs' values behind them, move the forecast; the record covered an input only over the forecast
  periods and its lags. With `gdp ~ cost` and MA(1) errors fitted from 2000Q1 and forecast from 2026Q1, revising
  only the 2025Q4 cost by 0.5 moved the 2026Q1 forecast by half the cost coefficient times the MA coefficient (through
  2025Q4's residual), while the comparison said "Nothing recorded changed between the rounds but the paths." The
  window recorded now starts at the fit's first period, less the lag (`error_history_from`), and the comparison says
  "forecast inputs: the forecast-span values of cost changed (2000Q1 to 2026Q4, reaching back to 2000Q1, the fit's
  first period, for the error model's residual history)". A revision before the fit's first period, which the
  forecast does not read, is still "unchanged". The provenance table adds "residual history from 2000Q1".
- **A round comparison names a changed input read at a lead.** The forecast inputs' window reached back for a lag
  but stopped at the forecast's last period, so `gdp ~ cost[+1]` forecast for 2026Q1 to 2026Q4, which reads cost in
  2027Q1 for 2026Q4, did not cover that value: with only the 2027Q1 cost revised by 0.5, the 2026Q4 forecast moved by
  half the coefficient while the comparison said "Nothing recorded changed between the rounds but the paths". The
  window now reaches as far past the forecast as the largest lead (recorded as `lead`, only when there is one), and
  the comparison says "... changed (2026Q1 to 2027Q1, reaching 1 period past the forecast for its lead)".
- **A round comparison compares every judgement entry on a period, in order.** The comparison kept one adjustment per
  variable and period, the last: with two entries on 2026Q1 GDP (+0.1 each) and only the first one's reason revised,
  the final paths were identical and `changes` read "unchanged". The entries of each variable and period are now
  aligned in the order made and each is reported added, removed or changed field by field, a reason alone included
  ("gdp 2026Q1 entry 1 reason: Original port estimate → Revised port estimate"). A period with one entry on each side
  is named as before ("ly 2023Q1 value").
- **A calculated series is dated across an omitted period as across a blank one.** `as_of` (and so nowcasts, their
  backtests and the ragged edge) found the period a lag or lead names by counting rows: with a month left out of the
  index, a series fixed by `with_series(s="x[-2]")` in the month after the gap took the release day of the row two
  back, three months before, so it was shown before the figure it uses was published. Release days are now worked out
  on the data's full calendar, so an omitted period gives the same snapshot as the period present and blank.
- **`MomentGMM` gives the moment function an omitted period as a blank row.** The function received the frame as it
  is, so `d.x.shift(1)` after a period left out of the index took the value before the gap, while the same period
  present and blank gave a missing moment. The frame now comes on every period of its calendar, and the moments of the
  added rows are left out: the estimates equal those with the period present and blank. Data without a gap is
  unchanged.
- **A backtest of a VAR with zero restrictions refits under them.** A VAR estimated with `method=Restricted(...)`
  keeps its restrictions in `restriction`, not `method`, and the backtest's refit read only `method`: every origin
  was estimated by unrestricted least squares. On a three-variable VAR(2) with `oil` block-exogenous and `a[-2]`
  out of `b`'s equation (backtest over 2016Q1 to 2016Q4, one step ahead), the first forecasts of oil, a and b move
  from 0.640187, 1.663139 and 2.259296 to 0.597549, 1.645841 and 2.233627, and the RMSE of oil from 0.836488 to
  0.860985.
- **Conformal intervals refit the training periods with the fit's row condition and weights.** The model was
  estimated again on the span from the first to the last training period, without `where=` or `weights=`: rows the
  condition had left out came back in, and a weighted fit became unweighted. On 160 quarters with `where="flag ==
  1"`, weights `w` and HAC errors, the split-conformal forecast for 2018Q1 moves from 0.747076 to 0.722841 and the
  interval's half-width from 1.014944 to 1.015783.
- **GETS and indicator saturation keep a fitted GUM's specification.** Given a fitted equation, the GUM was
  re-estimated by plain least squares from its first to its last row: the row condition, the weights and the
  covariance were dropped (rows the condition had excluded came back). The GUM is now that fit, the search runs on
  the weighted model, and the final model is refitted with the same weights, condition and covariance on the GUM's
  rows. A fit that is not least squares is refused (it was silently replaced by OLS). On the same fixture (`y ~ x +
  z + noise`, HAC with 3 lags) the final model keeps const, x and z as before, but on 136 observations instead of
  158, with x's coefficient 0.653076 (HAC standard error 0.044145) instead of 0.676587 (classic 0.062152).
- **The specification grid keeps a fitted base's specification.** A fitted equation as the base lost its row
  condition and weights in every specification (on the fixture, x's coefficient on 1990Q1 onwards moves from
  0.663406 to 0.646097); a fitted Bayesian VAR lost its prior, so every specification was estimated by least
  squares (the coefficient of x's first lag in its own equation, two lags, moves from 0.046757 to 0.729081 under
  the Minnesota prior with tightness 0.05, which pulls an own first lag toward 1); a fitted VECM lost its sample; and a base whose sample was given with
  `Sample(start=...)` lost its start.
- **The nowcast backtest keeps a fitted model's requested start.** Given a bridge equation (or MIDAS, or a quantile
  bridge) fitted with `span=`, each day's refit started at the first quarter the data allowed. It now starts at the
  fit's first quarter; the end is still the last quarter known on the day. On a bridge fitted from 2013Q1 with
  earlier years 1.5 higher, the nowcasts of 2019Q1 to 2019Q4 move from 2.060520, 1.654449, 0.912002 and 1.595583
  to 1.552608, 1.141730, 0.334869 and 1.114289.
- **Forecast options that cannot be applied are refused.** Exponential smoothing, SARIMA, Theta and STL forecasts
  refuse `dynamic=False` (their forecasts after the sample are multi-step only; the option was ignored); BMA refuses
  `dynamic=True` over several periods when a regressor is a lag of the outcome (its forecasts are static, from the
  actual lags: a backtest at horizons beyond one read outcomes after the origin); an equation with Bayesian ARMA
  errors refuses `errors="bootstrap"` and `unseen="raise"`, and `draws`, `seed` or `uncertainty="simulation"` for
  static or analytic forecasts, which are not simulated.
- **The specification grid chooses lags with a fitted base's row condition and weights.** Varying `lags` by a
  criterion (`"aic"`, `"bic"`) searched over every row, unweighted, though each variant was then fitted with the base's
  `where=` and weights; the search now uses them too. On a test weighted fit with about 15% of the rows excluded, AIC
  chose no lags of the left-hand side where it had chosen four.
- **A linearised model with unit roots starts its stationary parts from their distribution, in the period before the
  data.** The Kalman filter of a model's state-space form (`StateSpaceSystem`: `filter`, `loglike`, `contributions`,
  and estimation through them) started every state diffuse when the model had a unit root, the gaps and other
  stationary variables included, and started them in the first period, so a level defined by an identity (`l_gdp =
  l_gdp_bar + y_gap`) was a diffuse state of its own and the first observation was spent on it. The states a unit
  root reaches now start diffuse and the others from their stationary distribution (as statsmodels' and Dynare's exact
  diffuse filters do with such a split), in the period before the first observation, carried into it by the
  transition. A forced start (`start="diffuse"`, `"stationary"`, `"scaled"`) is unchanged. For `templates.qpm()` on
  `sample_open_economy`, the log likelihood moves from -581.0198 to -586.4195 and the smoothed output gap in 2000Q1
  from -1.8247 to -1.1783 (in 2024Q4 from 1.89791 to 1.89772); the multivariate filter with output alone now
  reproduces the HP filter to 1e-10, where its first years were about 0.1 off.
- **A steady state with growth keeps an undetermined level where its guess puts it.** After the search, a final step
  on the equations alone could carry a level they leave free a long way when rounding made its coefficients sum to
  1e-17 rather than zero (inflation in `pi = lambda_*pi[+1] + (1 - lambda_)*pi[-1] + ...` went to about 1e16): the
  likelihood then jumped between neighbouring parameter values and the estimates had no standard errors. That step
  now keeps a pull of 1e-12 towards the guess. In a model file whose names have a variable and another with a suffix
  (`L_GDP` and `L_GDP_GAP`) on a growth path, the second was taken for a lag of the first and given its growth in
  the state-space form, so its smoothed values drifted by `L_GDP`'s growth each period; only names ending in
  `_lag<n>` or `_lead<n>` are lags now.

### Security

- **The documentation site's theme is now mkdocs-material 9.7.7** (was 9.5.49; `docs/requirements.txt`). 9.7.7 fixes a
  cross-site scripting flaw in the search box's suggestions (`search.suggest`), which the site uses. Only the docs
  site is affected; pymetrix and its plugins do not depend on mkdocs-material.
- **Opening a project never writes files.** Steps that write files outside the project (Export report, Save figure,
  Save round, the EViews export program, and recorded calls such as `figure_of(fit).save(...)`) are kept as not run
  when a project is opened, whoever saved it, with a note saying which file they write; steps that use what they make
  wait with them. Right-click one in History and choose Run export… to write it (`Session.run_held`; `Session.held()`
  lists them). For a project you did not save, the app asks where to write first, offering only the file's name.
  Commands that write files say so (`Command.writes_files`; calls in `pymetrix.calls.WRITING_CALLS`), and the
  session refuses to run one while a project is opening.
  - **Steps that read the files a held step writes wait with it.** A moved project that saved two rounds and compared
    them failed to open (`no round 'January baseline' in store`): Compare rounds read the store the held Save round
    steps had not written. It now waits, not computed, noting which steps it waits for ("it waits for steps 5, 10
    (Save round), which write store"), and a held export using its result says so; Compute leaves it until those
    steps are run. A held step run to a folder chosen then takes the waiting steps naming its folder with it.
- **Saved results are used only when you saved them.** Trusting a project's typed code no longer admits the results
  saved in it: those of a project someone else saved are computed again. `load_project(path, trust=False)` still
  never uses them.
- **The code approved is the code run.** `load_project(path, trust=True, approved=project_code(path).fingerprint)`
  refuses a project whose code changed after it was read; the app's Open does this.
- **Project archives are checked before they are read.** A project (or a saved result in it) with more than 20,000
  files, a file over 2 GiB unpacked, more than 4 GiB in all, a file packed far more tightly than real data, or a file
  named by a path outside the archive (absolute, on a drive, or through `..`), is refused with a message. Course
  material is unpacked through a staging folder of its own.
- **Opening a project that is not trusted reads nothing outside it.** A project's steps replayed from its own copies,
  but opening still looked at the files those copies came from (their size, date and SHA-256, to say whether they had
  changed), checked files kept as references, read a model's `@#include` files from disk when the project kept no copy
  of them, and ran load steps with no copy against their files or data services. A project is now opened confined to
  itself unless it is trusted: its typed code trusted, opened with `load_project(path, trust=True)`, or saved by you
  (saving remembers what a project reads). Otherwise no file outside the project is looked at, an `@#include` is
  found only among the model files the project keeps, and no data service is asked; a step that would read a file or
  service the project keeps no copy of is listed as not computed, with a note naming what it reads, and
  `session.compute()` (Calculate → Compute) reads it. A project opened untrusted stays untrusted when saved again,
  autosaves included. Projects you save yourself open as before, with the notice when a source file has changed;
  one saved by an earlier version without typed code opens untrusted until trusted. **File → Trust this project…**
  lists the steps waiting and what each reads (and any typed code), then opens the project again, trusted; the
  status bar says when steps wait. In code: `project_code(path).confined`, `outside_reads(session)`, and
  `load_project(path, trust=True, approved=..., approved_reads=project_code(path).reads_fingerprint)`, which refuses a
  project whose steps or kept files changed after they were listed.
- **A Dynare model file includes only files in its own folder.** `@#include` and `@#includepath` naming an absolute
  path, or going up out of the model file's folder with `..`, are refused with a message saying so, rather than read
  (and kept in the project) from elsewhere on the disk. Includes in the model's folder and the folders under it work
  as before.
- **An API key given to a call is used, never kept.** `read_vintages("GDPC1", api_key="...")` recorded its key with
  the step, so it went into the session's history, its script, a saved project, a saved result's provenance and a
  problem report. A recorded call now leaves out its credential arguments (`@api(secrets=("api_key",))`), and so do
  its Python, the project and the provenance; replayed, the step uses the key kept on the computer (`FRED_API_KEY` or
  `connectors.set_api_key`), and says how to set one when there is none. A project saved with a key loses it when
  read. Typed code kept as code (`k = "..."; read_vintages(..., api_key=k)`, `set_api_key("fred", "...")`) is
  recorded with the key's text replaced by `None`, and its error message without it. A test checks that every public
  function taking an argument named like a credential lists it.
- **Provider errors never show the key.** An error FRED sends back (`error_message`) was passed on as it came, key and
  all when the message echoed the request; ALFRED's and FRED search's errors, connection errors and the connector
  cache now go through one redaction, which also hides `token=` and similar parameters, Authorization headers and the
  values of keys given this session or set in the environment. Problem reports use it on every text part.
- **Scripts say when a plugin loaded without approval, and can refuse it.** A new third-party plugin loaded in a
  script with a warning that it was "not yet enabled"; the warning now says it was loaded without your approval and
  how to turn on strict mode: with `PYMETRIX_PLUGINS=strict` in the environment or `pymetrix.plugins.strict(True)`,
  scripts load only approved plugins (pymetrix's own, and those enabled in Help → Plugins or with
  `plugins.enable`), as the app does. An approval now holds for the version approved: a third-party plugin installed
  at another version is asked about again in the app (which says which version was enabled), left out in a strict
  script, and loaded with a warning otherwise. `plugins.enable(name)` records the installed version.

### Reports

- **A chart or a secondary table alone still says its result's cautions.** `Report.add(fit, sections=["Graph"])` (or
  only the Residuals table, or an outline item of one tab) left out a fit's or forecast's "did not converge" (or weak
  instruments) when the provenance appendix was off, as the caution is in the summary's notes. `Report.add` now puts
  the cautions the added tables do not say at the top of the report ("Caution: ARIMA(1,0,0) forecast of ar: Optimizer
  did not converge..."); a caution said again about the same result, as a session report's preamble and its recorded
  script say it ("forecast: ..."), takes its place, and the same words are never said twice.
- **A forecast's window says when the fit it came from did not converge, on every view.** The caution was in its
  Data table's notes only: the Overview it opens on, and its Graph, said nothing. A result window now shows its
  result's cautions (did not converge; weak instruments) above the views, whichever view is open: one line, cut to
  the window's width, in full in its tooltip.
- **A report's provenance appendix says which vintages a real-time backtest used, and what it was scored against.**
  The appendix read the data's vintage, which a real-time nowcast backtest does not have (each forecast origin uses
  the vintage published by that day), so it said "not recorded". It now gives each series' vintages used, first to
  last and how many ("gdp: 12 vintages, 2017-02-02 to 2018-06-14"), and points to the Nowcasts table for each
  origin's; a backtest records them (`provenance.spec["vintages used"]`). A "scored against" column says each
  backtest's outturn (first release, a later release, or the latest data), so two scorings of the same nowcasts can
  be told apart.
- **A real-time backtest no longer claims its dataset's latest vintage.** A series given its vintages
  (`vintages=`) kept, in the backtest's provenance, the vintage of the dataset it was loaded as, and the appendix then
  showed that alone: with `y` loaded as the 2025-06-30 vintage, a backtest over 2023 that used y's 2023-01-01 and
  2023-08-15 vintages said "y: 2025-06-30". Such a series now records no single vintage, and the appendix gives its
  vintages used beside the other series' own ("c: 2025-05-31; y: 2 vintages, 2023-01-01 to 2023-08-15; ...").

### Estimation

- **Shapley decomposition of R-squared** (`shapley_r2`; Estimate → Shapley R-squared…, and the equation window's Next
  menu): each regressor's or group's share of an OLS or WLS fit's R-squared (LMG), order-invariant, with controls and
  absorbed `fe()` held in every subset; exact up to 15 groups, `draws=` random orderings beyond. Matches R's relaimpo.
- **Bootstrap selection stability of the lasso and elastic net** (`selection_stability`; Estimate → Model selection →
  Selection stability…): refits on row or block bootstrap draws with the penalty cross-validated in each, controls
  unpenalised; selection frequencies, coefficient distributions and post-lasso OLS adjusted R-squared (Byrne et al.
  2023). Seeded, the same with any `workers`; matches R's glmnet on the same draws.
- **Rounding (heaping) diagnostics for survey answers** (`rounding_diagnostics`; Data → Statistics → Rounding in survey
  answers…): flags multiples of chosen bases in the answer's units, rates overall, by group, period and tenure, and the
  mean and median with and without rounders.
- **`Equation.select_lags` takes `where=` and `weights=`**, fitting every candidate with them, as `fit` does; the
  table's note says so. The Rolling or recursive dialog has Weights and Where (under Sample), passed to every
  window.
- **Mean group, CCE and principal components say how they were made**: closed-form least squares or an
  eigendecomposition (nothing to converge), the uncertainty (the spread of the units' coefficients for the mean
  group and CCEMG, Pesaran's (2006) variance for pooled CCE, which the summary had described as the mean group's; none
  for principal components' loadings) and any warnings raised.
- **Rolling and recursive estimation take `where=` and `weights=`**, carried to every window with the method's
  settings; only the window moves.
- **Summaries and reports say the convergence status and the uncertainty method.** Clustered standard errors give
  the number of clusters (in the summary and in the provenance's `resolved["clusters"]`). The report appendix
  ("Where the numbers come from") gains two columns, `converged` and `uncertainty` (the bootstrap procedure, the
  conformal method, HAC with the lags used, the clusters and their number). Rolling and recursive fits, GETS
  selections, conformal intervals, the coefficient bootstrap, the pooled mean group and the backtest's accuracy and
  evaluation tables say when a fit did not converge; the rolling fit and GETS say how the standard errors were
  computed and with what weights, and the backtest's evaluation what its densities are.

### Machine learning

- **Decision trees, extra trees and support vector machines** as equation methods: `DecisionTree` (depth, smallest
  leaf, cost-complexity pruning; `fit.tree()` and a Tree tab list its splits), `ExtraTrees`, and
  `SupportVectorMachine` (rbf, linear or poly kernel; C, epsilon, gamma; regressors and target standardized inside
  each fit). TreeSHAP reads the new trees.
- **Classifiers for a binary or categorical outcome**: `DecisionTreeClassifier`, `RandomForestClassifier`,
  `ExtraTreesClassifier`, `GradientBoostingClassifier`, `NearestNeighboursClassifier`, `SupportVectorClassifier`
  (Platt-calibrated), `XGBoostClassifier` and `LightGBMClassifier`, each a method of an equation whose left-hand side
  holds the classes (0/1, whole numbers, true/false or text, kept with their names). A `FittedClassifier` gives the
  probabilities, cross-validated on the same expanding windows as the learners and in sample, labelled; the log
  loss, Brier score, ROC area and accuracy of both (`classification_scores` for any probabilities); confusion tables
  at a threshold and ROC curves (`fit.confusion()`, `fit.roc()`); permutation importance.
- **A settings search, `tune_learner`** (**Estimate → Machine learning → Settings search…**): every combination of a
  grid of a learner's or classifier's settings judged on the same folds with the same seed (RMSE; log loss, Brier
  score or ROC area), the best refitted on the whole sample, the search in the fit's provenance.
- All checked against scikit-learn, XGBoost, LightGBM and `sklearn.metrics` on the same folds and seeds
  (`tests/test_ml_trees_svm_classify.py`, in the validation register). Dialog labels for LightGBM's and XGBoost's
  leaf penalties now read as words.

### Time series and macro

- **Potential output with a multivariate filter: `templates.mvf()`** (**Model → Template model…**, Template:
  Multivariate filter), the annual model of Blagrave, Garcia-Saltos, Laxton and Zhang (2015, IMF Working Paper
  15/79): potential output with level shocks and a growth rate returning to `g_ss`, an autoregressive output gap, a
  Phillips curve with next year's and last year's inflation, and Okun's law around a NAIRU that drifts back to `u_ss`;
  annual real GDP (100*log), CPI inflation and the unemployment rate observed. Defaults: the paper's priors (Table
  B1) and calibration (Table B2, advanced economies; `emerging=True` for its emerging markets); `estimate` frees what
  the paper estimates and keeps its calibrated shock sizes. `inflation=False` and `unemployment=False` leave blocks
  out. Checked: with output alone, `theta=0`, `phi=0` and no level shock, the smoothed potential output is the HP
  filter's trend (lambda 1600 and 100 on `sample_macro`, 1e-8); on 100 simulated samples the 90% bands of the
  smoothed gap, potential output and growth and the NAIRU cover the truth in 90 to 91% of the years, and the
  posterior mode's 90% intervals cover the true parameters in 93 to 100% of the samples. The same model ships in
  IRIS's syntax (`read_iris(templates.model_file("mvf_annual"), growth=True)`, the same responses to 1e-10). A help
  topic and a guide section.
- **The quarterly multivariate filter: `templates.mvf(variant="quarterly")`** (**Model → Template model…**, Template:
  mvf_quarterly), the model of Benes, Clinton, Garcia-Saltos, Johnson, Laxton, Manchev and Matheson (2010, IMF Working
  Paper 10/285): year-on-year core inflation, dynamic Okun's law, a capacity utilisation gap (`capacity=False` leaves
  it out), a NAIRU with hysteresis that moves potential output through the labour share, an output gap that closes
  when inflation is above long-term expectations, and their steady-state prior on potential growth (`ss_prior_sd`).
  Defaults: the paper's priors for the United States (Tables 1 and 3); `estimate` frees every parameter and shock size,
  as the paper does. `expectations=True` observes long-term inflation expectations from a series you supply. The same
  model ships in IRIS's syntax (`templates.model_file("mvf_quarterly")`). Checked on data simulated at the paper's US
  posterior modes: the filter's 90% bands cover the truth 89 to 90% of the time, and in the paper's revision test
  (Table 4) the end-point revisions are smaller than HP's (0.71 to 0.85 against 1.09 to 1.96). Checked on the paper's
  public US data too (ALFRED's vintages of December 2010, in `tests/fixtures/benes_us_2010.csv`): the 2009 gap trough
  is -5.2 (the paper: about -5) and Table 4's revision statistic 0.366 against HP's 1.219 (the paper: 0.365 against
  1.242).
- **Consensus forecasts in the annual multivariate filter: `templates.mvf(consensus="growth" | "inflation" |
  "both")`**, Blagrave et al.'s equations 10-11: forecasts of growth (the year and the five after) and inflation (the
  year and the next) observed as the model's expectations, each with an estimated error, from series you supply
  (`obs_growth_c0` ... `obs_growth_c5`, `obs_pi_c0`, `obs_pi_c1`); pymetrix neither ships nor downloads them.
- **Bands with parameter uncertainty: `Posterior.smoothed(draws=200, coverage=(0.3, 0.6, 0.9))`**: the smoothed model
  variables at posterior draws, their distributions pooled, as `{variable}`, `{variable}_lo90`, `{variable}_hi90` ...
  for fan charts; `filter_uncertainty=False` for the parameters' part alone; `workers=` in processes.
- **`MeasurementMap(..., constants={"series": value})`**: an observed series whose value is known in every period, so
  the data need not hold it (a prior written as an observation, as the quarterly filter's).
- **Standard errors of a model's smoothed variables: `StateSpaceSystem.filter(data, se=True)`** adds
  `<variable>_se`, the square root of the smoother's variance at the parameter values (filter uncertainty).
- **Real-time output gaps: `real_time(method, data, ends, vintages=None, reestimate=False, workers=1)`** (**Data →
  Statistics → Real-time output gaps…**) runs a trend-cycle method at each end period on the data as they were then
  and keeps its gap there, against the method on the full latest data: with `vintages` each vintaged series as
  published when that period's figures first came out (real time), otherwise the latest data cut at the end
  (quasi-real time). It takes the filters (HP, Hamilton, Christiano-Fitzgerald, a trailing moving average),
  `UnobservedComponents` (estimated once and held, or again at each end) and fitted state-space models, and the model
  layer's templates (the multivariate filter), fitted models and state-space systems. `RealTimeEstimates` gives
  Orphanides and van Norden's (2002) revision statistics (mean, standard deviation and RMS of final less real time,
  the correlation, the noise-to-signal ratio, the share of opposite signs), the real-time against the final gaps, the
  revisions and `compare(...)` side by side; it saves with `save_result`. Other methods join through a new `real_time`
  registry group (`pymetrix.real_time_study.register_real_time`). Checked: quasi-real-time HP on `sample_macro`
  equals HP run on the data cut at 2015Q1 and 2020Q2 (1e-10); the statistics by hand; with synthetic vintages each end
  uses only the vintage published when its figure came out; the multivariate filter reduced to HP gives HP's
  real-time gaps (1e-8). A help topic, *Real-time output gaps and their revisions*.
- **The QPM with the multivariate filter's labour block: `templates.qpm(unemployment=True)`** (pymetrix-macro; in the
  Template model dialog, `unemployment=1` in Parameters) adds Okun's law and a NAIRU with a trend (Blagrave et al.
  2015, equations 6-9, a quarter at a time) and observes the unemployment rate (`obs_u`), so the filtered output gap
  must explain unemployment too. The labour block's values are pymetrix's quarterly translation of the annual ones.
  Both QPMs ship in IRIS's syntax, `templates.model_file("qpm")` and `model_file("qpm_unemployment")`, and read back
  as the templates (impulse responses to 1e-10). `FittedModel.filter(data=None, tunes=None, tune_sd=None,
  shocks=False, se=False)` filters at a fit's estimates, on its own data or newer data.
- **The multivariate filter's check 5 and lab** (pymetrix-macro). Check 5 of the design note runs HP, Hamilton, an
  unobserved-components model and the quarterly and annual multivariate filters in real and quasi-real time on real
  GDP's vintages for the United States (ALFRED, ends from 1995Q1) and the euro area (the ECB's Real-Time Database,
  ends from 2000Q4), from committed excerpts; `scripts/make_real_time_fixtures.py` fetches them with no key. The lab
  is an exercise pack, *Potential output: HP, the multivariate filter and real-time revisions* (Help → Exercises…):
  HP's end-point problem, the filter reduced to HP, the variance ratio, real-time revisions, and the gap in a
  cyclically adjusted balance, on a fictional country's simulated data.
- **`Template.estimated`**: the parameters `estimate()` frees when not told, for a template that calibrates some (the
  multivariate filter its shock sizes); empty, as before, frees every calibrated parameter and shock size.
- **Cholette-Dagum benchmarking: `TemporalDisaggregation(method="cholette-dagum", rho=None, lambda_=1.0,
  bias="auto")`** (Data → Temporal disaggregation…, Method: Cholette-Dagum), the regression-based benchmarking of
  Dagum and Cholette (2006) with an AR(1) error, as the IMF Quarterly National Accounts Manual (2017, chapter 6 and
  Annex 6.1) presents it. The indicator is corrected for its bias (`multiplicative`: times the historical
  benchmark-to-indicator ratio; `additive`; `none`; `auto`, the default, multiplicative unless `lambda_=0`), and the
  benchmarked series is the GLS one for an error proportional to the indicator to the power `lambda_` (1
  proportional, 0 additive) following an AR(1) with parameter `rho` (given, not estimated; 0.84 for quarterly data
  unless set, 0.84^(1/3) for monthly). Past the last benchmark the error dies away at the rate rho, so extrapolations
  return towards the bias-corrected indicator instead of carrying the last ratio forward as Denton does. The
  benchmarks are binding (`soft=` is refused). The dialog shows lambda and bias only for Cholette-Dagum, and rho for it
  as well as Chow-Lin and Litterman; Soft constraints is now hidden for it. Checked: the QNA Manual's Example 6.3
  (p. 101: the sixteen quarters with 2013 extrapolated, the quarterly BI ratios, the bias-adjusted indicator, the
  growth rates and the box's error terms) to the decimals printed, with rho 0.84 (the box's value; the column heading
  prints 0.8); the series against the GLS criterion's KKT system solved directly; proportional and additive Denton as
  rho approaches 1; the recorded script replays to the same numbers. pymetrix-official-stats's QNA workflow cannot
  use it until its floor reaches the release with it.

### Plugins

- **pymetrix-text: text as data for policy communication (new plugin, phase 1).** Phase 1 of
  docs/design/text-plugin.md, in `packages/pymetrix-text` (import `pymetrix_text`; not on PyPI yet, so not in
  `[all]`: `pip install -e packages/pymetrix-text` from a clone). A `Corpus` of documents with ids, dates and
  metadata is read from a folder of `.txt`, `.md` or `.html` files or a CSV, JSON or JSON Lines table
  (`Corpus.read`), kept in a project by reference to its files with their SHA-256 fingerprint (a `CorpusChanged`
  warning when they have changed) or embedded (`embed=True`), and cleaned (`Cleaning`: case, the plugin's own stop
  words, numbers and dates kept, folded to placeholders or dropped, boilerplate removed), selected (`where`), split
  into sentences by the plugin's own rules (`sentences`), paired by a metadata field (`pair`) and pseudonymised
  (`pseudonymise`: names in metadata and text replaced by codes, no key kept). `corpus.terms(Terms(...))` gives a
  `DocumentTermMatrix` (scikit-learn's `CountVectorizer` on the plugin's tokens) and `.tfidf()` its tf-idf weights;
  `similarity(left, right, pair_by="event")` the cosine similarity of paired texts, with the idf weights fitted on
  both sides, one side or a reference corpus. `Dictionary` (words, prefixes, phrases; read from your own copy of a
  word list) and `tone` (counts, shares and net tone, longest match first, with an optional negation window, and
  each match kept as evidence); `complexity` (Flesch-Kincaid grade, Flesch reading ease, words, words per sentence
  and the share of jargon, with the sentence and syllable counters named in provenance). `to_series` turns any of
  them into a daily, weekly, monthly, quarterly or yearly `Dataset` (mean, weighted mean, sum, last, ...) with the
  documents counted beside each measure (`n_docs`), carried to the next document on request, or added to a dataset
  you have (`onto=`). The Text menu and workspace (Load corpus, Load example corpus, Clean corpus, Select documents,
  Split into sentences, Pseudonymise corpus, Document-term matrix, Tone, Complexity, Similarity, Text to time series),
  views (Summary, Documents, Top terms, Graph, Table, Matches, Provenance), three help topics (`text-as-data`,
  `text-tone-and-dictionaries`, `text-complexity`) and an example written for the plugin: the statements and press
  conferences of the Bank of Meridia, a fictional central bank, 2015-2026, with its economy
  (`Dataset.example("fictional_mpc_macro")`), small word lists of its own, and the script that makes them with a
  fixed seed. No third-party text or published word list is shipped. Checked against scikit-learn's
  `TfidfVectorizer` and `cosine_similarity` (1e-12), gensim's `TfidfModel` (1e-10), a three-document example by hand,
  textstat 0.7.13's Flesch-Kincaid and reading ease with its counters (1e-9), a passage and 228 words whose syllables
  were counted by hand, tone counts by hand, and an end-to-end run from the example corpus to `Equation` and
  `LocalProjection` replayed from its script and a saved project. Needs extension API 1.16, so it is released after
  pymetrix 0.1.0a26 (`scripts/check_plugin_floors.py`, `PENDING`). Topic models, the conceptual complexity index,
  temporal orientation and embeddings are later phases.
- **pymetrix-official-stats: quarterly national accounts.** Phase 2 of docs/design/official-statistics.md. A
  `QNARound` lists each aggregate (`QNAAggregate`: its quarterly indicator, annual benchmark and deflator columns, the
  benchmarking method, whether the indicator moves like the value or the volume, a seasonal-adjustment method, the
  totals it adds into and its sign, so imports subtract), the chain-linking (annual overlap or one-quarter overlap), the
  reference year, whether the deflators are continuous price indices or on the previous year's average = 100, and
  whether totals are adjusted directly, indirectly or both. `compile_qna(round, annual, indicators, deflators,
  release=, flash=)` (recorded as `officialstats:compile_qna`) composes core's verbs: it benchmarks each indicator
  with `TemporalDisaggregation` (proportional Denton by default; quarters after the last annual value extrapolated),
  deflates, chain-links with `chain_link` and aggregates, and returns a `QNAResult`: quarterly current prices,
  chain-linked volumes and implicit deflators of every aggregate and total, the chain discrepancy (the components'
  sum less the total, which chain-linked volumes do not add up to), contributions to growth that add up
  (`contributions_to_growth`), the benchmarking, values at the previous year's prices, and, where aggregates name a
  method, each total adjusted directly and indirectly (by `Dataset.seasonal_adjust`, so pymetrix-seasonal's X-13 and
  TRAMO-SEATS too) with an F test for seasonality left in each. A flash round may lack an indicator's last quarter,
  extrapolated at its growth of the year before. `qna_revisions(rounds)` (recorded) builds the revisions triangle of
  successive rounds, or of published figures, as a core `VintageTable`, with the QNA Manual's revisions indicators
  (mean, mean absolute, standard deviation and range of the second estimate, the estimate a year later and the latest
  against the first) and each flash against the release after it; `.analysis()` runs core's `revision_analysis` on
  it. Compile → QNA round…, QNA compilation… and QNA revisions…, with views (Summary, Levels, Growth, Contributions,
  Discrepancy, Benchmarking, Seasonal adjustment, Residual seasonality; Revision triangle, Revisions indicators, Flash
  estimates), a help topic, a QNA release report template and simulated example data (`qna_annual_example`,
  `qna_quarterly_example`). Checked against the IMF QNA Manual 2017 through the workflow, to the decimals printed:
  Example 6.2 (proportional Denton, p. 95), Examples 8.6 and 8.7 (annual and one-quarter overlap, pp. 187-190, from
  Example 8.2's inputs), and Examples 12.1 and 12.2 (the revisions triangle and its indicators, pp. 260-261); and a
  synthetic round against the Manual's chain-linking formulas computed by hand. Runs on pymetrix 0.1.0a25.
- **pymetrix-official-stats: replacements and quality adjustment.** The rest of phase 1b of
  docs/design/official-statistics.md. In the price quotes, a replacement's rows name the permanently missing product
  it replaces in a `replaces` column (and may name a method for it in a `quality` column); `price_index` links it in,
  in each elementary aggregate, by that aggregate's `ElementaryAggregate(quality=...)`: a `QualityAdjustment` with an
  implicit method (`overlap`, the default, falling back to `bridged-overlap` without an overlap price; `class-mean`;
  `comparable`; `link-to-show-no-change`) or an explicit one (`option-cost`, `quantity`, `hedonic`). Hedonic takes a
  fitted pymetrix equation of log price (or price) on characteristics, or its coefficients, or fits
  `log(price) ~ characteristics` with `Equation` on the aggregate's quotes in the month before the replacement, and
  predicts the replacement's price there (the Manual's backward imputation) or scales the replaced product's price by
  the predicted ratio. A chained index compares the replacement with its quality-adjusted previous price; a direct
  index gives it a base price that keeps the previous month's index (for the Dutot, an adjustment of the base
  average, as the Manual's Tables 8.7 and 8.8 do). `PriceIndex.replacements()` and the Elementary aggregates and new
  Replacements views count replacements and explicit adjustments by aggregate and method, never products. The
  `cpi-manual-2020` rule set refuses link-to-show-no-change (paragraph 6.115); under `hicp-2024`, a product past the
  two-month limit for estimated prices that is neither priced again nor replaced is reported as a replacement due
  (summary, Elementary aggregates view, provenance). Compile → Quality adjustment… makes the setting (fitting a
  hedonic equation on a table of products when asked), and Compile → Price index… takes it under Replacements;
  settings by aggregate take `replace=<method>`. Checked against the CPI Manual 2020: Tables 8.6-8.8 (pp. 187-188),
  6.5A-6.5C (pp. 131-133), 6.6 and 6.6A (p. 135), 6.7 (p. 137), the option-cost examples of paragraphs 6.123 and 6.127
  and the hedonic examples of Tables 6.8-6.10A and paragraph 6.149, to the decimals printed, except three printed rows
  the fixtures explain (Table 8.6(a)'s April direct Carli, Table 8.8's chained Jevons from rounded geometric means and
  its direct Carli by another base-price imputation); and a hedonic adjustment fitted on a small synthetic dataset
  against numpy's least squares.
- **pymetrix-official-stats: weights price-updated by prices dated as days are refused.** `WeightSet.price_updated`
  read a DatetimeIndex of prices as periods of a second, so `to="2024-12"` was not found among them; it now refuses
  dates with the same message as `price_index` (asking for periods).
- **pymetrix-official-stats: settings by aggregate inherit the default's seasonal and regulated marks.** A line of
  Settings by aggregate (`parse_aggregates`) without `seasonal` or `regulated` cleared them even when the default
  aggregate had them, against its documented "what a line does not say is the default aggregate's"; they, and the
  default's quality adjustment, are now inherited. The Price index dialog's default aggregate is never seasonal or
  regulated, so its results are unchanged.
- **pymetrix-official-stats in the app: the Compile menu and the Official statistics workspace.** Compile →
  Classification… and Compile → Weights… read a classification and a weight set from loaded tables (Weights…
  price-updates them for a Lowe index, by an earlier index or a dataset of prices); Compile → Price index… compiles the
  index (the elementary formula, chained or direct, missing prices, seasonal items, regulated prices, strata weights,
  settings by aggregate written as text, Lowe or Young aggregation, the reference periods, the link month and the rule
  set); Compile → Link price indices… links an index on new weights. Each is a recorded step whose script replays to
  the same numbers. A price index's views: Summary, Index tree (each code's index, weight, monthly and 12-month change,
  contribution and share of prices imputed), Contributions (to the 12-month change, period by period, stacked with the
  all-items change), the latest contributions, the indices, Elementary aggregates (settings and counts of prices
  priced, matched, imputed and left out: never prices or products), Weights, Imputed and Provenance; a CPI release
  report template. `PriceIndex` gains `tree()`, `aggregates()`, `contributions_path()`, `plot()` and
  `plot_contributions()`; `Classification` and `WeightSet` gain provenance. The example's classification and weights
  are example datasets too (`cpi_classification_example`, `cpi_weights_example`). A price index made from quotes
  marked confidential is confidential itself.
- **pymetrix-official-stats refuses periods given as dates.** A `period` column of dates (2025-03-01, as a CSV read
  with `parse_dates` gives) was read as periods of a second: with `link_month=12` the price reference period fell
  silently on the quotes' first period (2025-03-01) instead of 2025-12, `price_reference="2025-12"` was "not among the
  periods", and the summary and views found no 12-month change. `price_index` now refuses dates, in the quotes or as
  the elementary indices' index, and asks for periods (`.dt.to_period("M")`).
- **pymetrix-official-stats, a new first-party plugin (0.1.0a1, not yet on PyPI): compiling a consumer price
  index.** Phase 1a of docs/design/official-statistics.md, as a Python API (dialogs, views and a release template come
  later). A `Classification` (a tree of codes with labels and levels, read from a table), a `WeightSet` (weights by
  code with their weight reference period and source; `price_updated(prices, to=...)` for a Lowe index, by core's
  `price_update_weights`), `ElementaryAggregate` settings (Jevons, Dutot, Carli, Laspeyres and geometric Laspeyres,
  direct or chained month to month; strata with weights; missing prices imputed by the class or aggregate mean,
  carried forward or left out, with a limit on how long; an unpriced aggregate moved by the level above), and a
  `PriceIndexSpec` (the classification, the aggregates, Lowe, Young or geometric aggregation, the link month, the
  price and index reference periods). `price_index(spec, quotes, weights)` (recorded as `officialstats:price_index`)
  returns a `PriceIndex`: every code's index by period, the weights used after price-updating, the imputations counted
  by aggregate and method, `contributions(period, over=12)` that add up to the all-items change (across a link too),
  `link(new, at=...)` (by core's `splice`), `summary` and provenance. Two **rule sets** refuse what a standard excludes
  and record the standard claimed: `rules="cpi-manual-2020"` (no chained Carli; no carrying prices forward except for
  regulated prices) and `rules="hicp-2024"` (no Carli or weighted arithmetic form, estimated prices for two months at
  most except for seasonal items, no carry-forward for seasonal items, linked in December, Laspeyres-type), each
  refusal citing its page. Checked against the CPI Manual 2020's Tables 8.1–8.5B, 8.9, 8.10, 8.11, 9.1, 9.2, 9.4,
  9.5 and 9.11 to the figures printed, and by property tests. No price or product identifier reaches a result's
  provenance or a message: counts and aggregate codes only. A simulated example, `Dataset.example("cpi_quotes_example")`.
  In a clone: `pip install -e packages/pymetrix-official-stats`; `pymetrix[official-stats]` once it is published.
- **Extension API 1.14 (additive): what the official-statistics plugin needs from core**, phase 0 of
  `docs/design/official-statistics.md`, so the planned `pymetrix-official-stats` plugin uses no private name. Large
  Parquet data: `read_selected` (columns, a row condition and a span read as `Dataset.read` reads them, the read
  recorded), `scan_parquet` and `parquet_fingerprint`; `pymetrix.io` stays outside the stable modules, as the owner
  decided. Balancing: `conversion_matrix`, and `solve_balancing(criterion, constraints, initial, weights=, fixed=)`,
  the solver `reconcile` uses, now for any linear constraints, such as a supply and use table's row and column
  totals, by least squares, reliability weights or a criterion's own matrix (checked against the Lagrangian's closed
  form; `reconcile`'s results are unchanged). Seasonal adjustment as a call: `seasonally_adjust(series, method)`,
  `seasonal_method(name)`, `seasonal_methods()`, `seasonal_components` and `seasonal_apply`, the methods
  `Dataset.seasonal_adjust` uses, pymetrix-seasonal's included, so a direct and an indirect adjustment run the same
  code.
- **Confidential data are counted, not named, in results' records.** `Dataset.mark_confidential()` marks a dataset
  whose rows name outlets, households or enterprises (`DatasetMeta.confidential`, kept in Parquet files and
  projects). A result made from it records how many rows were used and dropped and why, but no row: `dropped_rows`
  gives counts by reason only, `rows` and `presample` are not recorded, the units' labels are written as
  `[withheld]` in its warnings and messages, and `provenance.confidential` is set; the data fingerprint is kept.
  `Provenance.from_data` follows the data and `Provenance.from_inputs(..., inputs=[data])` marks a result made from
  such numbers. The Provenance tab says "rows counted, not named", and `pymetrix.disclosure` marks the object
  confidential and sends neither its rows nor the code of a step that used it, even in full context. In the extension:
  `is_confidential` and `withhold_row_labels`. Nothing changes for data not marked.
- **Extension API 1.15 (additive): `open_archive` and the trading calendar.** A plugin opens a zip archive (a
  project, say) as pymetrix opens its own, checked before anything in it is read: more than 20,000 files, a file over
  2 GiB or more than 4 GiB in all unpacked, a file packed far more tightly than real data, a member named by a path
  outside the archive (absolute, on a drive, or through `..`), or a file that is not a zip archive, is refused with a
  `SpecificationError`. And it counts trading days as pymetrix does: `trading_calendar`, `on_trading_calendar`,
  `next_trading_days`, `holiday_dates` and `weekdays_only`, pymetrix's own calendar functions. pymetrix-finance keeps
  its copy of them for now, so it still works on pymetrix 0.1.0a25; a test checks that the two agree.
- **pymetrix-labbook checks a project file before reading its lab book.** `verify`, `pymetrix-labbook show` and
  `audit` opened the `.pymx` with `zipfile` directly, so a damaged or hostile file (a member claiming to unpack to
  gigabytes, 20,001 members, a member packed far more tightly than real data, or a `../` path) was read as
  it came. They now open it through `open_archive` where pymetrix has it, and with the same checks of the plugin's
  own on pymetrix 0.1.0a25, and refuse such a file with a message (the command line prints it and exits with 1,
  without a traceback).

### Speed

- **Cancel on Windows ends as a cancel.** A stopped worker can hold its log file a moment longer on Windows, and
  removing the run's temporary folder then failed with "The process cannot access the file because it is being used by
  another process", which replaced the cancel (or a finished run's result) with that error. The folder is now removed
  as far as it can be, and anything still held is left for the system to clear.
- **Nowcast backtests with `workers=` keep their processes and use them only when it pays.** Each run of days
  between two re-estimations went to a fresh Python process, which started, imported pymetrix and was sent the data
  again every time: two workers made a small Bridge backtest (16 origins) about 13 times slower than running it here.
  The processes are now started once (`pymetrix._processes.Pool`), sent the data and the model once, and then given
  the segments one at a time; they start while the first two segments run here, timed, and the rest go to them only
  when sharing saves more than their start still costs. Otherwise the backtest runs here, and its provenance
  (`method["workers"]`) and summary say "run serially: too small to gain from workers". Values are those run here
  (to 1e-12). On a shared four-CPU Linux host (medians): the QA case of 16 origins with two workers went from 13.85 s
  to 1.35 s (1.43 s run here before, 1.18 s now); 104 origins from 94.0 s to 5.6 s with two workers and from 57.5 s to
  5.1 s with four (6.6 s here); a dynamic factor model over 32 origins from 32.3 s to 4.9 s with two workers (5.9 s
  here). Other users of worker processes (bootstrap, sweeps, chains, starts) are unchanged.
- **Cancel stops a backtest with the parameters kept within a day, and a Parquet load between its phases.** A
  backtest reported progress and checked Cancel only between re-estimations, so one estimated once ran to its end:
  in the desktop, Cancel took 16.1 to 16.7 s; it now reports and checks on each day and stops in 0.07 s. Loading a
  whole Parquet file reported nothing and could not be cancelled (it finished 2.2 s after Cancel and was recorded); it
  now reads a large file a few row groups at a time and computes its fingerprint in pieces, reporting progress and
  checking Cancel between them, and a cancelled load leaves nothing in History. Building the dataset from the rows
  cannot stop part way; its progress line says Cancel takes effect once that part is done. On the 140 MiB panel the
  load now stops 0.09 to 0.18 s after Cancel, the latter when Cancel comes while the dataset is built (1.3 s before
  the change below).
- **A date column read from Parquet or Arrow becomes periods at once.** Its `datetime.date` values were written out
  as text and read back one by one; they are now converted together, to the same periods (every frequency, weekends
  at `B`, years 1 to 9999; a missing date is refused at the same row, and a column mixing dates with text is read as
  before). Building the 240,000-row, 64-series panel's dataset went from 1.2 s to 0.12 s, and Load data of the
  140 MiB file from 2.2 to 2.4 s to 1.1 to 1.3 s.

### App and dialogs

- **Cancel pressed before a step's results are committed always wins.** The session registered a loaded dataset
  (its versions and fingerprints: about 0.6 s for a 240,000 x 64 panel) after its last check for Cancel, so a Cancel
  in that time was ignored and the load recorded (one of four desktop attempts on 8 December). That work now comes
  before the check, which is the commit point; a Cancel after it says "Too late to cancel" and the step is recorded.
  Tests cancel from the window while the dataset is built and while it is registered, and check Objects and History.
- **A result window with a graph no longer prints an error when it opens.** The graph view's zoom callback could run
  before the function it calls was defined (`NameError: ... 'zoomed'`); the window still worked, but the error was
  printed for each estimate. The tests of every result window now fail on any error raised inside a Qt callback.
- **Equation lag search takes a sample condition and weights.** `Equation.select_lags(..., where=, weights=)` could
  search over part of the rows (two conditions combined, `boom == 0 & late == 1`) or weighted, but Estimate → Time
  series → Equation lag search… had no field for either, so the search ran over every row, unweighted. The dialog now
  has **Rows where** and **Weights** under Advanced (Sample), as Rolling regression does; its result equals
  `select_lags(where=..., weights=...)` and its recorded script replays to it. Steps saved before open as they were.
- **A large dataset's window opens in a moment.** Its Data view (and every table of a result window) was a table
  widget filled with one item a cell before the window showed: a 36,000 × 16 panel took 17.5-19.2 s to open, the
  app frozen meanwhile, and a 240,000 × 64 one had not opened after 180 s (at 8 GB of memory). The table is now a model
  over the data (`pymetrix.ui.table_model`), each cell formatted when it is drawn; a table of more than 2,000 rows
  gives every row the first row's height and sizes its columns from their first 200 rows. The same panels open in
  0.21-0.25 s and 1.6-1.7 s (measured off-screen on a 4-core Linux machine). The cells read, align, sort and copy as
  before (four decimals on screen, "<0.0001" in a p-value column, the full number when copied; right-click sorts the
  rows shown, each keeping its heading), and Copy, Copy as and Export… still give the whole table, every row, in its
  own order; their texts are made when asked for, not with the window.
- **Tunes in the Kalman filter and Data contributions dialogs** (pymetrix-macro). Model → Analysis → Kalman filter…
  has Tunes (`g_bar[2024Q4]=3.1`, a range `y_gap[2024Q1:2024Q4]=0`), Tune standard deviations (`g_bar=0.3`, or by
  period) for soft tunes, Standard errors and, under Advanced, Smoothed shocks, and takes an estimated model as well as
  a state-space form (`fit.filter(...)`). Data contributions… takes a model that is not estimated, a state-space form
  or a template with the data (`system.contributions(...)`, now a recorded call), and the same tunes. Steps saved
  before open as they were; the QPM forecast-round how-to now gives its tunes in the dialogs.
- **Exact filter tunes that cannot all hold are refused.** An exact tune is an observation without error; on a
  variable the data already pin down (output observed through its growth without measurement error, once another
  exact tune has set its level) it contradicts them. The statsmodels engine then kept whichever observation rounding
  favoured, so the result depended on the versions of NumPy and statsmodels and on the machine, and the native engine
  stopped with "the innovation variance is not positive definite". `filter` and `contributions` now say which tune
  cannot hold and suggest a standard deviation, on both engines; tunes that can all hold are met as before.
- **A result window's graphs are drawn when their view is first picked**, not all of them before the window opens;
  a window that opens on its graph draws it at once.
- **Copy selected cells names a sorted row by its own number.** In a table without row labels (numbered 1, 2, 3),
  sorting the view kept each row's number on screen, but Copy selected cells named a row by its place: the first row
  of `x` = 1, 3, 2 sorted largest first showed as row 2 and was copied as row 1. It is now copied as shown.
- **Typed code that goes through an attribute of a session object replays.** `fit.system.filter(data)` in View →
  Immediate was recorded with the system copied by value (`array(...)`), so the script raised `NameError`. A method's
  receiver or an argument reached that way is now recorded as typed (`pymetrix:attribute`), and any other use keeps the
  line as typed code.

### Documentation

- **How do I take a multivariate filter's potential output into a QPM forecast round** (pymetrix-macro): the annual
  filter's potential growth, with its standard error, as soft tunes in the QPM's Kalman filter; what moved the latest
  gap; the forecast kept as a round in a store.
- **Starting a class.** The install guide says how to pin the version an instructor names (`pymetrix[all]==0.1.0a26`)
  and check it, and how to open the notebooks: `[jupyter]` adds the widgets, not a notebook program, so install
  JupyterLab in the same environment and choose its kernel. Lecture 1 says how to make its help entry appear
  (Help → Course material, Add folder…, then F1) and names the dialog's Standard errors control; its notebook now starts
  with the simple fit and Breusch-Godfrey test before the exercise. The pages give 0.1.0a26 as the current release.

### Development

- **The course notebook tests pass in any order.** Their fixture put the plugin registries back after each notebook,
  removing the registrations of plugins first loaded during it (Lab 3 loads them all), which do not register again:
  Lab 4's model then found no pymetrix-macro. The fixture now loads the installed plugins before saving the registries.
- **Preparing the `pymetrix-macro` split** (docs/design/plugin-split.md, stages 0 and 1). What the core shares with
  the macro-modelling stack is now the core's own: the MCMC diagnostics, the random-walk Metropolis-Hastings chain and
  NUTS's starting metric in `pymetrix.mcmc`; scenario sets (`ScenarioSet`, `scenarios`, `compare_solutions`) in
  `pymetrix.scenario_sets`; a model text check's `Diagnostic`, `Symbol`, `SourceCheck` and `line_and_column` in
  `pymetrix.models.source_check`; the `Template` class in `pymetrix.models.template_base`. The old import paths still
  work, and `codec.TYPE_ALIASES` maps the four classes' old type names. `tests/test_macro_fence.py` lists the core
  modules allowed to import the stack and fails on a new one. No user-visible change.
- **Preparing the `pymetrix-macro` split (stage 1, items 3 to 5 of docs/design/plugin-split.md).** The DSGE dialogs
  (Calibrate, Import Dynare and IRIS, Rational expectations, Template, State-space form, Kalman filter, Estimate model,
  Estimate DSGE-VAR, Metropolis-Hastings, Sequential Monte Carlo, Identification, Export model, Optimal control) moved
  from `commands.builtin` and `commands.model_tools` to `commands.model_dsge`, with their migrations; the old import
  paths still work. The engine's DSGE methods (`Model.steady_state`, `linearize`, `calibrate`, `estimate`, `dsge_var`,
  `identification`, `in_logs`, linked entities) and the `regimes=` and posterior paths of stochastic simulation,
  perfect foresight, plans and decompositions find the DSGE layer through a `model_layer` registry
  (`pymetrix.models._layer`), which the core fills with its own modules; with it empty they raise `PluginUnavailable`.
  The DSGE results' views are registered by `models._views.register_model_views()`, through `register_view`. No
  user-visible change: command IDs, menus, dialogs, migrations, results, views and saved projects are as before.
- The calendar rules (a period omitted from a dated index is the same gap as a blank one) are in one internal module,
  `pymetrix._calendar`: the full calendar of an index, data put on it, lags and HAC positions in calendar periods,
  missing periods, rolling windows' calendar bounds, and the trading-day calendar with holidays. The copies each
  0.1.0a25 fix had grown are gone from pymetrix. `pymetrix-finance` keeps its own trading-day calendar, since a plugin
  imports only pymetrix's public surface and must run on the published 0.1.0a25. No user-visible change: every result
  is the same.
- **One fitted specification that every refit consumes.** `FitSpecification` moved to
  `pymetrix.estimation.specification` (still importable from `pymetrix.forecasting`) and became the fit's effective
  specification: the model and method estimated (with the method's covariance settings and weight kind), the
  weights and what they are, and the sample rule (requested start and end, row condition, levels, windows, an
  active sample kept as its rule, a combined sample kept whole). `spec.refit(data, span=..., rows=..., model=...,
  method=...)` re-estimates it changing only what is given. The backtest, conformal training, GETS and indicator
  saturation, rolling and recursive windows, the specification grid and the nowcast backtest use it instead of
  re-assembling options by hand; `tests/test_fit_specification.py` checks each against a direct fit with the same
  covariance (clustered, HAC with `hac_lags`), weights (WLS, a frequency-weighted logit) and row condition.

## 0.1.0a25: correctness on calendars and weights, real-time data, and problem reports (5 December 2026)

The main additions, each detailed in its section below:

- **Calendar periods, not rows.** About thirty places that counted rows where they should count periods now count
  periods, or refuse a period omitted from the index as they refuse a blank one: HAC lags, Durbin-Watson and the
  serial-correlation tests, forecast-evaluation tests, rolling windows, policy rules, growth at risk, contributions to
  growth, staggered DiD, the pooled mean group, panel first differences, the dynamic factor model, the HAR (now on a
  trading calendar, with `holidays=`), trend-cycle filters and the univariate time-series models.
- **Weights.** Weighted least squares gives its forecast uncertainty, likelihood, simulation draws and fit band in
  the target's units; likelihood models state their weight kind, `ML(weight_kind="sampling")` (the default, as
  Stata's pweight) or `"frequency"`; margins average with the weights; a zero weight leaves the row out and an
  infinite one is refused; every weighted result says it is weighted, and by what.
- **Numerical reliability.** Least-squares covariances without inverting X'X; Wald tests in a well-scaled basis of
  the restrictions; perfect prediction in logit and probit detected and refused; a fit that did not converge says so
  in its summary.
- **Real-time data and nowcasting.** Results made from data as known on a day record the day; the ragged edge
  follows the release calendar; no derived series leaks into a snapshot; your own vintage archive and the
  Philadelphia Fed's real-time files, without a FRED key.
- **Forecasting.** Forecast lineage (a forecast carries its fit's provenance into rounds and stores), what changed
  between two forecast rounds, and forecast charts that name each series and mark the forecast start.
- **Safer data input and reproducibility.** Stricter CSV, Excel, SDMX and World Bank reading; a step that fails or
  is cancelled takes back everything it made; projects keep every file their steps read, and scripts stop if one has
  changed.
- **For alpha reviewers:** Help → Report a problem makes a report file to email to feedback@pymetrix.org, and Help →
  Usage summary shows the local, never-sent count of the commands used.
- **Plugins:** each plugin's floor is the latest pymetrix release, checked by a new CI job.

**Results that change:** with an omitted period in the sample, or with weights, many numbers change; a weighted
logit, probit or Poisson now reports AIC, BIC and LR as not defined under sampling weights; least-squares standard
errors on near-collinear designs move (up to a few per cent where X'X was ill-conditioned); the dynamic factor
model's loadings are now estimated. See Changed results.

### Changed results

- **Margins of a weighted likelihood model average with its weights.** `marginal_effects` and `predictive_margins`
  after a weighted logit, probit, Poisson or limited dependent variable model took plain averages over the rows
  (and plain means for `at="mean"`), as if every row stood for one observation. They now weight the average, the
  means and the delta method's derivative by the fit's weights, under sampling and frequency weights alike (Stata's
  `margins` after a weighted fit); the table says so. On the QA fixture's logit (weights 1 and 5) the average
  effect moves from 0.179401 (SE 0.018795) to 0.192980 (0.023993), and the effect at the means from 0.208855
  (0.029132) to 0.213717 (0.031971), the replicated data's statsmodels values. Weighted least squares and IV
  margins stay unweighted averages (their weights are relative inverse variances), but they now use the data's
  regressors: they used the sqrt(w)-scaled design the fit keeps, so a weighted `y ~ x + x^2` gave the coefficient
  of x alone as x's effect, and predictive margins averaged sqrt(w) times the fitted values. From the weights QA
  sweep.
- **The linearmodels estimators keep their weights, and a backtest refits with them.** LIML, IV-GMM, random
  effects, between, first-difference and Fama-MacBeth fitted with `weights=` estimated with the weights but returned
  a result with `weights=None`. A backtest or rolling refit, which re-estimates the fit's specification at each
  origin from that field, was then unweighted: on the QA fixture the first one-step forecast was 1.816330 (LIML) and
  1.816246 (IV-GMM) instead of 1.783685 and 1.789172, the weighted linearmodels references. The results now carry
  the weight variable, so refits, forecasts (which need the weight in the forecast periods, as for OLS and IV),
  saved projects and the summary see it. Weighted backtests of these estimators give different numbers. From the
  weights QA sweep.
- **A dated shock path with a gap is refused** (`pymetrix-ha`). `HAModel.shock_paths` (and so `solve`) turned a
  path into an array by position, so a dated Series with a period left out moved the later values a period
  earlier: for shocks of 0.1 in 2020Q1 and 0.2 in 2020Q3 with 2020Q2 omitted, the path was [0.1, 0.2, 0, 0] instead
  of [0.1, 0, 0.2, 0], and with 2020Q2 blank it was [0.1, NaN, 0.2, 0]. A dated Series (period or date index) is
  now taken in time order and refused when a period between its first and last is missing ("the path of 'Z' has a
  gap in its dates: 2020Q2 missing"), and a blank value in any path is refused ("give 0 for no shock"). Complete
  dated Series, lists and arrays give the same paths as before. From the calendar-gap QA sweep.
- **The dynamic factor model treats an omitted month as a blank month.** `DynamicFactor` gave statsmodels'
  `DynamicFactorMQ` the monthly rows as they were, and statsmodels counts rows as months, so a month left out of
  the index shifted every later month one month earlier against the quarterly figures. The monthly (and quarterly)
  data are now sorted and put on their full calendar first, a missing period becoming a row of blanks, in `fit`,
  `update` and so in `news`. On the QA fixture (monthly x and z, quarterly y, March 2005 missing) the log
  likelihood moves from -297.817743 to -293.917538 with the month omitted, the value with it blank and the value
  statsmodels gives on the regular grid (complete data: -296.472024, unchanged); updating on data with an omitted
  month, which failed inside statsmodels, now gives the same nowcast and news as with the month blank. From the
  calendar-gap QA sweep.
- **Panel first differences do not span a period missing for every entity.** `FirstDifference` (linearmodels'
  `FirstDifferenceOLS`) differences each observation against the entity's in the preceding period that occurs in the
  panel, so a period absent for all entities (omitted, or blank in every row) was not a period at all and the
  differences reached across it. On the QA fixture (six entities, quarterly, 2009Q2 missing for all) the slope was
  1.273327 (standard error 0.039243) on 438 differences; it is now 1.261514 (0.038814) on 432, as differencing each
  entity on the full calendar with pandas gives, for the period omitted or blank (complete data: 1.265076 on 444,
  unchanged). A period missing for only some entities already broke those entities' differences and still does.
  The panel is split at such periods before linearmodels differences it, and clustering by entity still clusters
  by the entity; `FirstDifference(cov=Cluster(<entity>))`, which linearmodels refused ("cluster_time is not
  accepted"), now runs. From the calendar-gap QA sweep.
- **The HAR counts trading days, not rows** (`pymetrix-finance`). `har` built yesterday's realised variance and its
  5- and 22-day averages from the rows present, so a missing trading day made the lag and every average around it
  reach one day further back. The features are now built and lagged on the trading-day calendar (business days for
  a business-day index, and for a daily index with no weekend rows, as `realized_measures` gives), and the rows
  whose lag or average would include a missing day are left out. A weekend is not a gap; a weekday missing from the
  data is, unless it is listed in the new `holidays=` setting (also in the HAR dialog): a list of dates, a string of
  them, a pandas `AbstractHolidayCalendar` or a `CustomBusinessDay`. Listed exchange holidays are not trading days,
  so the day before a holiday is the next trading day's yesterday, the averages and Newey-West's lags count trading
  days, the forecast's dates skip holidays, and the provenance lists them; without the setting every weekday
  trades, so each holiday in the data drops the rows whose averages hold it. On the QA fixture (business days, 10 March 2000 missing, `lags=(1, 5)`)
  the coefficient on yesterday's variance moves from 0.717180 on 94 days to 0.711355 on 89, as least squares on
  features built on the full calendar gives; omitted and blank days give the same fit (complete data: 0.722742 on
  95 days, unchanged). Newey-West's lags now count trading days too, so a HAR on `realized_measures` output gets
  slightly different standard errors with the same coefficients (on the test fixture, the day coefficient's 0.0682
  → 0.0627), and its forecasts after a Friday are dated Monday onward rather than Saturday onward. From the
  calendar-gap QA sweep.
- **A HAR forecast refuses a gap in the days it needs** (`pymetrix-finance`). `FittedHAR.forecast` iterated on the
  last rows of the history, so with a day missing among the last `lags[-1]` trading days the averages took an
  older day in its place: on the QA fixture (business days, 18 May 2000 omitted or blank) the forecast for 22 May
  was 0.886106, against 0.893137 with the day present. It now checks those days with the estimator's window rule
  and refuses, naming the missing day ("... 2000-05-18 is missing (a gap in the calendar)"); `value_at_risk`
  refuses the same way, and the result's views and plot leave the forecast out. A gap further back does not
  matter, nor does a holiday listed in `holidays=`. From the calendar-gap QA sweep.
- **A rolling window is `window` calendar periods, not `window` rows.** `Equation.fit_rolling` (and the rolling
  estimate command) took each window as the last `window` usable rows, so a period omitted from the data or left
  blank made the window reach one period further back. On the QA fixture (quarterly, 2000Q2 missing, `window=12`)
  the window ending 2003Q1 used 12 rows back to 2000Q1 and gave a slope of 0.355837; it now covers 2000Q2 to 2003Q1,
  uses the 11 quarters observed there and gives 0.340245, as a dated 12-quarter slice does (2009Q2 missing: 0.500294
  → 0.498485; 2018Q2 missing: 1.598655 → 1.639175). Omitted and blank periods give the same windows. Windows that
  contain a gap now report fewer observations; a window with no more usable periods than parameters is not estimated
  and is listed in `failed`. Data without gaps give the same windows and numbers. From the calendar-gap QA sweep.
- **Least-squares covariances are computed without inverting X'X.** OLS, WLS, NLS and IV standard errors (classical,
  HC0 to HC5, clustered, two-way clustered and HAC) were sandwiches around (X'X)^-1, X'X formed and inverted, which
  squares the design's condition number. On a full-rank near-collinear design (z = x + 2e-7 v, 170 rows) the
  standard error of x was 559,247.89 (classical), 525,587.62 (HC1) and 507,982.42 (HC3), against 562,491.79,
  517,705.46 and 531,028.90 from statsmodels on the well-scaled basis (1, x, (z - x) / 2e-7) mapped back (up to
  4.3% off). Every covariance is
  now computed in the orthonormal basis of the design's singular value decomposition, X = U S V': the bread is
  V S^-2 V', the meat is built from the scores of U, and the leverages are the squared row norms of U; the restricted
  least-squares bread is the same. The rank policy is the one the coefficients use: the singular values are cut off
  at max(n, k) eps s_max, as `lstsq` and the collinearity check do, so a design that passes the check gets a
  covariance and one that fails is refused. The fixture now gives the reference numbers (to 1e-6).
  Well-conditioned fits change only in the last digits (1e-12 relative or less). From the fragile-inference QA sweep.
- **Wald tests and restricted least squares work in a well-scaled basis of the restrictions.** `fit.wald(...)`,
  `System.wald`, the test of `OLS(restrictions=...)` / `IV(restrictions=...)` and the restricted estimate itself
  solved with R V R' (or R (X'X)^-1 R') as written, which is nearly singular when two restrictions are nearly the
  same. With x = 0, x + 2e-8 z = 0 (equivalent to x = 0, z = 0) the Wald statistic was 247.027519 against
  statsmodels' 246.913498 for x = 0, z = 0; with x = 1, x + 1e-8 z = 1 the restricted fit had x = 1.0270 and
  z = 0.0156, meeting neither restriction. The restrictions are now rescaled row by row and replaced by the
  equivalent orthonormal set from their singular value decomposition (x = 0, z = 0 here) before the test and the
  restricted estimate: 246.913498 (to 1e-8), and x = 1, z = 0 to the problem's own precision. Well-scaled
  restrictions change only in the last digits. From the fragile-inference QA sweep.
- **Anderson-Rubin refuses an excluded instrument with no direction of its own.** `anderson_rubin` and
  `anderson_rubin_set` (and Test > Weak-instrument tests) counted every listed instrument as an excluded direction:
  with an exact duplicate (z and 2*z), or with an included regressor (w in y ~ w + x) listed as an instrument, the
  test reported F = 0.02260249 with (2, 346) degrees of freedom, p = 0.97765248, where the one valid direction gives
  F = 0.04533563 with (1, 347), p = 0.83151311 (statsmodels). The excluded instruments' rank given the included
  regressors is now checked first, and a set short of full rank is refused, naming the instruments that duplicate
  another or an included regressor: the rule the IV and GMM estimators already apply to the whole instrument set,
  so their first-stage F and J statistics never count a redundant instrument either. This holds for the classical
  F test, the robust (`cov="white"`) test, whose covariance is now computed as least squares' (in the design's
  orthonormal basis, last digits only), and the confidence set by inversion. From the fragile-inference QA sweep.
- **The pooled mean group and the mean group's trend count calendar periods.** `pooled_mean_group` differenced each
  unit's rows after dropping blanks, so with a period omitted (or blank) Delta y and the lagged levels joined the
  periods either side of it; `mean_group(trend=True)` used the row number as the trend, one step across a gap. On a
  six-unit annual panel with 1920 missing for every unit the long run was 1.95914754, exactly the panel's with the
  gap closed up, from 222 rows. Each unit is now put on its calendar first: a difference or lag across a gap is
  missing and the rows that need it are left out (216 rows, long run 1.96720492, the concentrated likelihood by hand
  and, for one unit, statsmodels' least squares on the calendar). The trend is the period counted from the unit's
  first observation. An omitted period and a dated blank give the same numbers, for one unit or every unit; panels
  without gaps are unchanged. From the calendar-gap QA sweep.
- **linearmodels' HAC covariances refuse a period missing from the sample.** The
  kernel (HAC, Driscoll-Kraay for panels) covariance of `RandomEffects`, `Between`, `FirstDifference` and
  `FamaMacBeth`, Fama-MacBeth's HAC, `LIML` and `IVGMM` with `cov="hac"`, and IV-GMM's kernel weighting matrix count
  lags in the periods linearmodels is given: with 1920 missing for every unit, their standard errors were exactly
  those of the panel with the gap closed up. These now refuse a period inside the sample with no rows (for a
  panel, none for any unit; an omitted period and a dated blank alike), naming it and suggesting White or clustered
  errors, a narrower span, `d(y) ~ d(x)`, or the native OLS and IV, whose HAC lags count calendar periods. A period
  missing for some units only is still estimated: linearmodels works on the panel's own periods, so its differences
  and Driscoll-Kraay lags are on the calendar there. `FirstDifference`'s own differences are taken on the calendar
  in both cases (the entry on panel first differences above). From the calendar-gap QA sweep.
- **KPSS takes `lags=0` as zero lags.** An explicit `lags=0` was read as "not given" and the long-run variance's
  lags were chosen from the data instead: on the QA fixture 6 lags with a constant (statistic 1.560 instead of 10.112)
  and 5 with a trend (0.0791, p 0.10, instead of 0.3077, p 0.01), which changed the 5% conclusion. Only an empty
  setting now means automatic; the result records `lags requested` beside `lags used`. KPSS run with `lags=0` gives
  different numbers. The linearmodels IV and panel estimators' `hac_lags=0` likewise asked for an automatic
  bandwidth; it now gives a Bartlett kernel with no autocovariances (White's errors). From the time-series QA sweep.
- **The dynamic factor model's loadings are estimated.** `DynamicFactor` ran statsmodels' EM, and with the series
  observed without measurement error (`idiosyncratic_ar1=True`, the default) the loadings are a fixed point of EM's
  M-step: each smoothed state satisfies y = loadings x factor + idiosyncratic exactly, so the regression that updates
  them returns the loadings it was given. They stayed at statsmodels' principal-components start to the last digit,
  however many iterations ran (statsmodels' `DynamicFactorMQ` called directly does the same, with or without
  `em_initialization`), while the factor VAR and idiosyncratic parameters moved. EM now gives the starting values and
  the same likelihood is then maximised from them by L-BFGS (the model's own `fit(method="lbfgs")`); `refine=False`
  keeps EM's estimates. The Windows fix stays: EM still starts each step from the stationary state
  (`em_initialization=False`), and the quasi-Newton step uses the model's stationary initial state. On the guide's
  example (gr, gip, gemp, pmi and gy, data as known on 15 February 2025) the log likelihood rises from -1541.008 to
  -1534.894, the loadings (gr, gip, gemp, pmi, gy) move from -0.4274, -0.4787, -0.5165, -0.5703, -0.0696 to -0.3532,
  -0.3975, -0.5079, -0.6911, -0.0692, and the 2025Q1 nowcast from 7.5358 to 7.1303. Every `DynamicFactor` fit,
  nowcast, density, backtest and tracking result changes accordingly; a fit takes about a second longer.
- **The dynamic factor model and the mixed-frequency BVAR keep the months before the indicators' sample start as lag
  history**, as the bridge equation does; they trimmed them away. `MixedFrequencyBVAR`'s first equation is now for
  the sample's first month, its p lags taken from the p months before it where the data have them (and a quarterly
  figure whose months all lie there constrains them); before, the sample's first p months were the initial
  conditions. `DynamicFactor` runs the Kalman filter from the data's start, so the earlier months condition the state,
  and counts the likelihood from the sample's start (statsmodels' `loglikelihood_burn`); EM's starting values and the
  standardisation use the sample's months only, and a quarterly figure for a quarter that starts before the sample
  is not used. Months after the sample's end and months left out inside it are still unused, and a sample that starts
  with the data changes nothing. With the example data's indicators from January 2010 (`with_sample(start="2010-01")`):
  the MF-BVAR (gr, pmi; gy; 3 lags, seed 0) now starts its panel in October 2009, and its 2025Q1 nowcast moves from
  0.3477 (0.1.0a24 ignored the sample setting for this model; 0.0904 on the data trimmed by hand) to 0.0439; the
  dynamic factor model (gr, gemp, pmi; gy) moves from 5.4646 (5.1519 on the data trimmed by hand) to 4.7633 (4.7718
  of that from the estimated loadings above, the rest from the lag history).
- **`hac_lags=0` means zero lags everywhere; empty means automatic.** `GMM`, `MomentGMM` and the Estimate and
  Rolling dialogs read `hac_lags=0` as "choose the lags", 4(n/100)^(2/9), while OLS, IV, systems and the linearmodels
  estimators read only an empty setting that way. One rule now holds: empty (`None`) is automatic, and 0 is a
  Newey-West covariance with no autocovariances, the same as White's. `GMM` and `MomentGMM` default to `None` (was 0),
  so a script that leaves `hac_lags` out computes what it did; a script that wrote `hac_lags=0` for GMM now gets White
  errors and weighting, and should leave it out for the automatic lag. The dialogs' HAC lags field is empty by default
  (empty = automatic) and accepts 0; their schema rises to 2 (`fit_equation`, `fit_rolling`), and steps saved before
  with 0 open as empty, so old projects compute the same.
- **Diebold-Mariano and the other forecast-evaluation tests count lags in calendar periods.** With a gap in the
  targets two backtests share, `Backtest.compare` took the forecasts either side of it as adjacent: at horizon 3,
  with 15 common quarterly targets out of 21, the HLN statistic was 8.758536. The loss differential's
  autocovariances now use only the pairs of targets 1 to h - 1 calendar periods apart, as the HAC covariances of
  the estimators already do, and n (in the mean and the Harvey-Leybourne-Newbold correction) is the 15 forecasts
  there are: 6.708254 (df 14), the QA hand reference. `diebold_mariano` does the same for errors given as series
  indexed by period (arrays are still taken as consecutive). Mincer-Zarnowitz (`efficiency`), Clark-West,
  encompassing and Giacomini-White follow the same rule; Giacomini-White's conditional instrument is the
  differential h calendar periods before each target, and a target without one is left out. A note ("lags in
  calendar periods") says when a gap was bridged. Consecutive targets give the same numbers as before.
- **A loss differential with no variance is no longer reported as equal accuracy.** Squared errors of 4 against 1
  at all 12 origins gave a Diebold-Mariano statistic of 0 and p-value 1. A differential that is the same non-zero
  value at every target now gives +-infinity (the sign of the mean difference) with p-value 0 and a note that the
  estimated variance is zero and no reference distribution applies; the mean loss differential is in `details`.
  Identical losses give NaN with p-value 1 and the note "the forecasts' losses are identical". Clark-West and
  Giacomini-White (whose variance matrix was then singular) do the same; Clark-West returned 0 before.
- **World Bank years published without a value are kept, as missing values.** `worldbank://` dropped every year the
  World Bank lists with a null value, so a country with 2022 = 55 and 2023 = null came back with one year, not two,
  and nothing said a period was gone. The published years are now all kept, the null ones missing: panels from the
  World Bank can have more rows than before (an unavailable observation is no longer an absent period). From the
  connector QA sweep.
- **SDMX series carry their units and multipliers.** UNIT_MEASURE (or the ECB's UNIT) and UNIT_MULT were read as
  nothing: 2.4 with USD and multiplier 6 came back with no units and scale 0. They are now the variable's `units` and
  `scale`, the most specific statement winning (an observation's own, then its series', then the dataset's in
  SDMX-ML; each row's in SDMX-CSV). The values are kept as published, as pymetrix keeps every series' scale (2.4 with
  scale 6 is 2.4 million), and a series with mixed units or multipliers is refused. From the connector QA sweep.
- **A row with a missing cluster label is dropped like a row with a missing variable.** With `cov=Cluster("group")`
  and three of 280 rows without a group, the fit kept all 280 rows, and pandas' code -1 for the missing label made
  the clustered covariance add their scores to the last group: slope 1.3612780953, clustered SE 0.1154371359. The
  cluster labels are now under the missing-data rule like the equation's variables: those rows are dropped and
  counted (`provenance.dropped`, reason "missing") under `missing="drop"`, and refused under `missing="raise"`, so
  the fit uses 277 rows, slope 1.3622177671, SE 0.1184593664, as linearmodels `PooledOLS` clustered on the complete
  rows. This holds for one- and two-way clusters, OLS, IV, ML (binary, count and limited-dependent families),
  explicit-form equations, the linearmodels panel and IV wrappers and `pymetrix.ols(..., clusters=)`; the clustered
  covariance itself now refuses a missing label (or a negative group code) instead of indexing with it. Two-way
  intersections were already pairs of labels (so `("A|B", "C")` and `("A", "B|C")` stay distinct); independent QA
  of 0.1.0a25 confirmed that reference now passes.
- **Two-step Arellano-Bond and Blundell-Bond report Hansen's J as the minimised two-step criterion.** The statistic
  recomputed the moment covariance at the two-step residuals; it is now g'A2g with the second step's own weight
  matrix A2 (the inverse moment covariance at the one-step residuals), as xtabond2 (Roodman 2009) defines it.
  Collapsed difference GMM on 95 entities by 8 periods, lags 2-3: 0.615227 (p 0.432826) is now 0.621526
  (p 0.430481), matching an independently built two-step objective; a collapsed system GMM on 90 by 8, lags 2-3:
  0.946248 (p 0.623053) is now 0.911159 (p 0.634080). Coefficients, Windmeijer standard errors, the AR tests and
  one-step results are unchanged.
- **Bridge equations follow the indicators' active sample as well as the quarterly one.** `Bridge`, `QuantileBridge`,
  targeted predictors in bridge mode and `ComponentBridge`'s bridges used the quarterly data's active sample but read
  every month of the indicators: with the monthly data's sample ending in June 2019, the fit still ran to 2024Q4 on
  later months. Each frequency's sample now applies independently: months after the indicators' sample ends, or left
  out of it, are blanked before they are averaged, and only quarters whose months lie in it are estimated on (so the
  earlier end binds); months before its start remain as lag history, and an explicit `span` is narrowed the same way.
  The dynamic factor model and the mixed-frequency BVAR already masked each sample on their monthly grid; an
  independent check that changing excluded quarterly targets (or excluded months) leaves their parameters and
  seeded draws unchanged now passes for all six estimators.
- **Forecast backtests re-estimate the fit's own specification.** At each origin `backtest` refitted an equation on
  its start and the origin but dropped its row condition (`where`) and weight series, and refitted a VAR from the
  first period of the data whatever start it was fitted from: a one-origin backtest of a fit with `where="stable ==
  1"` forecast 2.4857 where refitting directly gave -0.1733 (with weights: 2.5617 against -0.1231; a VAR from 2006Q1:
  2.3603 against -1.0078). The requested start, the condition (also one in an active sample), entity levels and the
  weights are now kept in a `FitSpecification` and carried to every origin; only the end moves, and a rolling
  `window` overrides the start. An origin whose data (a vintage) lack the weight series or a series the condition
  reads is refused, naming the origin. The provenance records the specification carried, and `Backtest.samples`
  gives each origin's effective estimation sample (first and last period, observations).
- **Univariate time-series models refuse an omitted period like a blank one.** ETS, SARIMA, Theta, STL forecasting and
  transfer-function models refused a month left blank inside the sample but fitted straight across a month whose row
  was deleted (71 observations spanning 72 months). The sample is now checked against the calendar before the
  library is called, and both forms give the same message naming the missing period; data missing only before or
  after the sample still do not matter. State-space models (`UnobservedComponents`, `StateSpace`,
  `StateSpaceSystem`) treat an absent period as unobserved, the same as a blank one, instead of joining its
  neighbours; Markov-switching models, which dropped blank rows and joined the periods around them, refuse a gap in
  either form (rows incomplete only at the start, such as for lags, are left out as before).
- **Weekly and daily data: a month with a value held back is not complete.** `weekly_to_monthly` (and the nowcast
  backtest and tracking with `weekly=`) treated a month as complete once a later value was known, so with an early
  January figure published on 10 February the January total on 5 February was 8 for a weekly series and 494 for a
  daily one, becoming 1,008 and 1,494 when it arrived. A month is now complete only when every observation it expects
  is published by the day: each value the data hold for it and, for weekly data, every calendar week. Partial values
  stay in the month-to-date series, or in the monthly one with `partial="fill"`.
- **The nowcast backtest's AR benchmark pairs dated lags.** The AR(1) benchmark took the known values in order, so a
  quarter missing (blank, or absent) made the quarters on either side of it a pair: 5.3851 against 0.7465 fitted on
  adjacent quarters. It now puts the history on the calendar and estimates on the pairs of adjacent quarters only.
- **Growth at risk and other period-on-period operations count calendar periods.** `growth_at_risk` averaged growth
  over the next h rows, so with a quarter absent from the data the four-quarter average of 1999Q1 to 1999Q4 ran to
  2000Q2 (with the quarter present but blank, those averages were missing): a blank and an absent quarter gave 111
  and 115 observations and different coefficients. The series is now put on its full calendar first, so an average
  that spans a missing period is missing either way. The same row-for-period error is fixed in the FRED-MD
  transformation codes (`tcode_transform`, `apply_tcodes`), `VintageTable.transform`, chart transformations
  (change, growth, year-on-year), the lags of `nonparametric_autoregression`, MIDAS's autoregressive lags, the
  target's lags in targeted-predictor selection, and vertical realignment (`realign`), which now moves a series on
  by calendar periods.
- **Weighted least-squares forecast uncertainty is in the target's units.** A weighted fit's forecast standard
  errors used the weighted equation's residual variance as if it were the target's: multiplying every weight by 100
  left the coefficients and point forecasts unchanged but multiplied the shock standard error by 10 (1.1573853 to
  11.5738534 in the sweep's example). The shock variance of a forecast period is now s^2 / w_t, with that period's
  own weight (statsmodels WLS `get_prediction` with future weights: 0.5440320), static and dynamic; a dynamic
  forecast linear in the target's lags adds psi_{h-j}^2 s^2 / w_j over its steps. The weight series must be in the
  data, positive, for every forecast period, or the forecast is refused saying so; a weighted dynamic forecast that
  would need stochastic simulation draws each period's errors with s / sqrt(w_t) too (see below).
- **The weighted Gaussian likelihood is in observation units.** For OLS, NLS, IV and `pymetrix.ols` with weights
  (relative inverse variances), `loglike` now adds ½ Σ ln w (zero weights left out), as statsmodels' WLS `llf`, and
  `aic`, `bic` and `hq` follow: -155.8882481 became -140.3722305 in the sweep's example, and rescaling the weights no
  longer moves the criteria (AIC 317.7765 against 778.2935 with weights times 100 before). The definition is
  `loglike.gaussian_weighted` (`criteria.definitions`); `se_regression` and `ssr` stay in weighted units. Unweighted
  fits are unchanged. (Weighted ML families, Logit to Tobit, take weights as frequency weights and are unchanged.)
- **Dynamic forecasts with ARMA errors after an old gap.** In an equation with lags of its left-hand side and ARMA
  errors, a missing observation after estimation made every forecast missing and the standard errors wrong (first
  s.e. 1.56088973 instead of 0.94563585), though the latest observations were there. The error's observed mask now
  comes from the finite structural residuals, and the equation's own lags and the ARMA errors are one Kalman state:
  observations after a gap update the mean and the variance, and a missing last lag is forecast through (the
  forecast then equals the one from a period earlier). Results with complete data and AR errors are unchanged; with
  MA errors the dynamic standard errors now include what the data leave unknown of the error state (they agree with
  statsmodels SARIMAX on the equivalent ARMA for y), a difference that vanishes with the sample's length. Dynamic
  forecasts with GARCH variance and own lags (or ARMA errors) refuse an error unknown between the estimation start
  and the forecast span, instead of returning missing values.
- **HAC lags in calendar periods.** Newey-West (Bartlett) covariances for OLS, NLS, IV, `pymetrix.ols`, equation
  GMM, GMM on moment functions and systems now pair observations by their dates: with a gap in the sample, rows
  either side are not taken as adjacent. Omitted rows, dated blanks and rows filtered out by `where` all give the
  same answer (the sweep's slope s.e. 0.1475746, against 0.1447297 before). The automatic lag is the rule applied
  to the calendar periods the sample spans. Samples without gaps are unchanged and still match statsmodels; gapped
  samples no longer match statsmodels' row-order convention. The provenance records `hac_lag_unit: "calendar
  periods"` beside `hac_lags`, and the note reads "lags in calendar periods". `hac_lags=0` now reports 0 lags in
  the statistics, as it computed. GMM weighted by a HAC matrix (two-step and iterated) changes its estimates on a
  gapped sample too, not only their standard errors: in the upgrade check's example the constant moves from 0.718771
  to 0.731682 and Hansen's J from 0.1298 to 0.0904.
- **Stochastic simulation of weighted equations draws errors in the target's units.** `Model.solve(draws=...)` drew a
  weighted least-squares equation's errors with its weighted `se_regression`, constant over the span: in
  `tests/test_numerical_leftovers.py`'s example the simulated sd in 2018Q1 was 1.0235 (s = 1.0181), and 10.2354 with
  the weights multiplied by 100, against the forecast's s / sqrt(w_t) = 1.2024 either way. Each simulated period's
  error sd is now s / sqrt(w_t) with that period's weight (1.2088 from 4,000 draws, and the same with the weights
  rescaled), the residuals are standardised as sqrt(w_t) u_t / s for the equations' correlations and for
  `errors="bootstrap"`, so the covariance of two weighted equations in a period is rho s_1 s_2 / sqrt(w_1t w_2t)
  (0.6879 in 2018Q1, against 0.4884 before and 4.8840 with the first equation's weights rescaled). As for the
  forecast, the weight series must be in the data and positive in every simulated period, or the simulation is
  refused, naming the periods (a `shock_sd` for the equation replaces its sd with a constant one and needs no
  weights). `info["sd"]` reports a weighted equation's root mean square sd over the span, and `info["weighted"]`
  each period's. A weighted dynamic forecast that needs simulation (`uncertainty="simulation"`, or an equation not
  linear in its lags) is no longer refused. Weighted fits keep their weights over the estimation rows
  (`extra["weight_values"]`).
- **The fit chart's ±2 s.e. band of a weighted fit is in the target's units.** `fit.plot()` drew the residuals
  (in the target's units) against a constant band of ±2 times the weighted `se_regression`: ±2.0362 in every
  period of the example, whatever the period's weight. The band is now ±2 s / sqrt(w_t) with each period's weight
  (±1.8502 in 1990Q1, w = 1.2112), labelled with the weight series; unweighted fits are unchanged.
- **Durbin-Watson and the serial-correlation tests count calendar periods.** With a gap in the sample (an omitted
  or blank period, or rows left out by `where`), `durbin_watson` differenced the residuals in row order, so the
  rows either side of a gap were taken as consecutive: in the example (100 quarters, three missing) 1.054113 is now
  1.033909, the differences over consecutive calendar periods only, the sum of squares over every residual (the
  same rule as HAC lags). Every least-squares path that reports it follows (OLS, NLS, IV, robust and quantile
  regression, the regression extras, systems, the scikit-learn plugin, `toolkit.result` and `toolkit.fit_stats`
  with `time=`). On dated residuals `fit.test("breusch_godfrey")` takes each lag k periods back, unknown (zero, or
  the row dropped with `presample="drop"`) across a gap as before the start: 22.7263 is now 19.5750 (lags 2;
  22.2366 to 19.3082 with `presample="drop"`); `ljung_box` pairs residuals k periods apart: 24.8639 to 20.2409
  (lags 3); `arch` regresses on the rows whose lags are all known: 10.1219 to 5.7750 (lags 2). Samples without gaps
  are unchanged and match statsmodels (`durbin_watson`, `acorr_breusch_godfrey`, `acorr_ljungbox`, `het_arch`).
  The residual correlogram already refused a gapped sample and still does; ARMA and GARCH fits and VARs refuse gaps.
- **Serial-correlation statistics of a weighted fit are the transformed model's.** For a weighted least-squares fit
  `durbin_watson` used the unweighted residuals u_t, and `ljung_box` and `arch` did too, while `breusch_godfrey`
  refused weighted fits. All four now use the transformed model's residuals sqrt(w_t) u_t (statsmodels WLS
  `wresid`), Breusch-Godfrey with the transformed regressors sqrt(w_t) x_t (statsmodels `acorr_breusch_godfrey` on
  OLS of sqrt(w) y on sqrt(w) X), keeping the calendar pairing above; rows with a zero weight are left out, as gaps.
  In `tests/test_numerical_leftovers.py`'s weighted example (100 quarters): Durbin-Watson 1.172573 is now 1.032882
  (statsmodels WLS `durbin_watson(wresid)`), Ljung-Box Q (lags 3) 21.5530 is 31.6614, ARCH LM (lags 2) 4.5176 is
  13.8506, and Breusch-Godfrey (lags 2), refused before, is 23.1653; with three quarters missing, 1.233258 is
  1.110043, 16.5520 is 16.2845, 3.4719 is 5.2285, and Breusch-Godfrey is 14.5646. Unweighted fits are unchanged.
- **A row with weight 0 is left out of the sample.** A zero weight gave the row a residual of 0 / 0: the residual
  was missing there and `ssr`, `se_regression`, the likelihood, AIC, BIC, R-squared and Durbin-Watson were all
  missing, while the standard errors counted the row in n and the degrees of freedom. A zero-weight row carries no
  information, so it is now left out of the estimation sample, as if absent (statsmodels WLS on the rows with a
  positive weight; statsmodels on all rows gives a log likelihood of minus infinity): in
  `tests/test_numerical_leftovers.py`'s example (80 quarters, 4 with weight 0) the slope's s.e. 0.0754212 (n 80, 78
  degrees of freedom) is now 0.0774327 (n 76, 74), HC1 0.0753424 is 0.0753933, `se_regression` (missing) is
  0.9489817 and the log likelihood (missing) -100.399968. This holds for OLS, NLS, IV, the maximum-likelihood
  families, the Bayesian equation, `pymetrix.ols` and `toolkit.design` (all through the shared design), and
  `toolkit.fit_stats` leaves zero-weight rows out of n and the default degrees of freedom. The rows left out are
  gaps for HAC lags and Durbin-Watson, and are listed in `provenance.dropped_rows` with the reason "zero weight". A
  negative weight is refused. (A forecast or simulation period with weight 0 was, and is, refused.)
- **`toolkit.covariance` and `toolkit.sandwich` take `time=` for HAC lags in calendar periods.** Without it, HAC
  lags are counted in rows, as before (documented); with `time=d.index` (or integer period positions) they pair rows
  by their periods and the automatic lag follows the calendar span, as `OLS(cov="hac")`: on the gapped example with 3
  lags the slope s.e. is 0.1083251, the estimator's, against 0.1095642 counted in rows. `toolkit.fit_stats` takes
  `time=` for Durbin-Watson, and `toolkit.result` passes the design's periods.
- **Two-way cluster covariance no longer depends on the labels.** The intersection groups were built by joining the
  two labels with "|", so ("A|B", "C") and ("A", "B|C") were one group: the slope variance was 0.00318651 instead of
  statsmodels' 0.00364748. The intersections are now pairs of codes, and relabelling either variable one to one
  gives the same covariance.
- **Dynare models with `predetermined_variables` now solve as Dynare solves them.** The declaration was ignored, so a
  capital stock written at the start of the period (`k(+1) = 0.7*k + e; y = k;`) was read in end-of-period timing:
  the model was declared indeterminate (one stable root, no predetermined variable) or solved with the wrong timing.
  `read_mod` now shifts each predetermined variable's timing back one period in every equation and model-local
  variable (`k` read as `k(-1)`, `k(+1)` as `k`), as Dynare does, so the model holds the end-of-period variable and
  its impulse responses, simulations and the variable matched to `varobs` data are Dynare's: output's response is
  0, 1, 0.7, 0.49, the same as the model written in end-of-period timing. A name not declared with `var` is refused,
  naming the declaration and the timing convention.
- **Iterated GMM that stops at `max_iter` says it did not converge.** `GMM(steps="iterated")` (and GMM on moment
  functions) recorded `converged` as true whatever happened; it is now false when the estimates had not settled
  within `max_iter`, or a nonlinear minimisation stopped at its evaluation limit, with the caution below.
- **Contributions to growth across a calendar gap.** `contributions_to_growth` with the chained Fisher or Laspeyres
  method took the period before as the row before, so with a quarter missing from the data a change was measured
  from the wrong period (a year-on-year 56.25% where the change from a year before was 25%). A period missing, or
  present but blank, now blanks the changes that need a link across it, period on period and year on year; the
  annual-overlap method, linked through the year before's prices, gives the same values as before.
- **Staggered DiD and the Bacon decomposition refuse a period missing for every unit.** Event time was counted by
  position among the periods present: with April missing for every unit, May was event month +1 instead of +2.
  Such a panel is now refused, naming the period, as an unbalanced one is.
- **The fiscal stance after a missing year** (`pymetrix-fiscal`). The change in the structural primary balance was
  taken on the row before: with a year missing, the next year's stance was a two-year change; it is now blank. A
  debt history with a year missing is refused (the debt identity runs year to year), a profile's growth, inflation
  and effective interest rate are on the year before, and an exchange-rate projection must be for consecutive years.
- **Policy rules across a calendar gap.** The inertial, first-difference and custom rules took last period's rate,
  and the year-ago slack, from the rows before: with a quarter missing, 2024Q3's inertial prescription used
  2024Q1's rate (1.45% instead of none; 3.15% with 2024Q2's 3%). A prescription that needs a missing period is now
  blank; the rules with no lag are unchanged.
- **Dynamic factor models no longer depend on the processor.** statsmodels' EM re-estimated the Kalman filter's
  initial state at each step from the previous step's smoothed first month, whose variance is singular when the
  series are observed without measurement error (`idiosyncratic_ar1`, the default). The first month's forecast
  variance was then zero up to rounding, and the rounding decided the fit: on the component-bridge test's data
  (`gr`, `gemp` and `gc`, 2010 to 2025) EM ran 157 steps with one BLAS kernel and stopped after 2 or 3 with
  others, at a log likelihood inflated by +36 from that one month (2025Q1's nowcast 4.59, 4.87 or 5.05), and
  stopped with "Singular matrix" on some Windows runners. `DynamicFactor` now starts each EM step from the model's
  stationary initial state (statsmodels' `em_initialization=False`), the same on every processor and the one
  `update` uses: there 4.48 on all of them. Other estimates move slightly (the example four-indicator models'
  nowcasts by 0.005 to 0.02 points). `backend_options={"fit.em_initialization": True}` restores the old start.
- **Bridge equations use the quarterly data's active sample.** `Bridge.fit` put the quarterly data and the monthly
  indicators' quarterly averages in a new dataset, which lost the quarterly data's sample: with the sample ending in
  2022Q4 the fit (and the Bridge equation dialog's) used the quarters through 2024Q4, figures after the cut-off in
  what was meant as a historical analysis, while `span=(None, "2022Q4")` stopped at 2022Q4. It now uses the sample's
  quarters, the same as trimming the quarterly data (with masked periods too), unless `span` is given, and the
  provenance records the quarters and the rule (`sample_source`, `sample_definition`). `QuantileBridge`, component
  bridges and targeted predictors with a bridge, which fit through it, follow. The Bridge equation and MIDAS dialogs
  gain **Estimation start** and **Estimation end** (empty: the active sample); MIDAS already used the sample. From
  the desktop-dialog audit of 0.1.0a24.
- **The other mixed-frequency estimators use the active samples too.** `DynamicFactor.fit` (and `update`),
  `MixedFrequencyBVAR.fit` and the targeted-predictor selection (`select_predictors`, `TargetedPredictors`) took
  every row of the quarterly and monthly data; each dataset is now cut to its active sample, as if trimmed to it
  (periods left out inside the sample are blank), so a quarterly sample ending in 2022Q4 no longer lets the later
  quarterly figures into the estimates. Without a sample nothing changes.
- **A historical nowcast is of the quarter after the estimation sample.** A bridge equation fitted on quarterly
  data whose active sample (or `span`) ends in 2022Q4 nowcast the quarter after the target's last figure in the data,
  2025Q1, from every month there is. It now nowcasts 2023Q1 from the monthly data through March 2023 only (the
  ragged edge as at that quarter's end), the same numbers as fitting and nowcasting on data trimmed there; `through`
  still sets the last quarter. The same holds for `QuantileBridge`, component bridges, targeted predictors (bridge
  or factor model), `DynamicFactor` (`fit` and `update` are given the months through the quarter after the sample,
  so its smoothed nowcast cannot draw on later months) and `MixedFrequencyBVAR`. The quarter and why are recorded:
  `"2023Q1, after the estimation sample's end, 2022Q4"` in the nowcast's `attrs["nowcast"]` and the density's
  provenance (a bridge), the provenance's `spec["nowcast"]` (a factor model, a component bridge) or `method["nowcast"]`
  (the BVAR), and the summaries' notes. For a strict real-time exercise use data as of a day (`as_of`) or vintages.
  Without a sample, or with one that reaches the last figure, nothing changes.
- **Temporal disaggregation and reconciliation use the active samples.** `TemporalDisaggregation.fit` (every method:
  Chow-Lin and its minimum-RSS variant, Fernández, Litterman and its minimum-RSS variant, proportional and additive
  Denton-Cholette, with an aggregation matrix too) and `reconcile` read every row of both datasets, so a sample set
  with `with_sample` was ignored: annual totals after the low-frequency sample's end, and indicators after the
  high-frequency sample's end, entered the estimates. Each dataset is now read as if trimmed to its active sample
  (values outside it blank, so the calendar and an aggregation matrix's columns stay in place; a lag reaching before
  the sample is blank, as in the trimmed data), and the provenance records the rule (`sample_source`,
  `sample_definition`). `TemporalDisaggregation.fit` takes `span=(first, last)` in low-frequency periods, which
  replaces both samples; the Temporal disaggregation dialog gains **Estimation start** and **Estimation end**, and
  its write-back to the high-frequency data still covers only the fitted periods. Reconcile components replaces only
  the periods of the data's sample. Without a sample nothing changes.

### Estimation

- **A weighted fit says so, and what its weights are.** `FittedEquation.summary()` and the reports made from it
  (Markdown, HTML, Word, Excel) did not name the weight variable, so a weighted fit read as an unweighted one. The
  summary now has a line such as "Weights: w (relative inverse variance)" for least squares, IV and the
  linearmodels estimators, "Weights: w (sampling weights)" with a caution on the criteria not reported, or
  "Weights: w (frequency weights: 160 rows stand for 528 observations)" for a likelihood model. The record behind
  it (`fit.provenance.weights`: the name, the kind, the rows and the sum of the weights) is saved with the result
  and shown on its Provenance tab, and a backtest's fit specification records the kind beside the weight
  variable. CSV copies of a table carry its numbers only, as before. From the weights QA sweep.
- **Likelihood models say what their weights are: `ML(weight_kind="sampling")` or `"frequency"`.** Logit, probit,
  Poisson, complementary log-log and the limited dependent variable models (negative binomial, zero-inflated
  Poisson, ordered, multinomial, Tobit) multiplied each row's log likelihood by its weight, which gives the right
  estimates for either kind, but reported the rest under no stated convention. As Stata's pweight and fweight:
  - `"sampling"` (the default; inverse probabilities of selection): the estimates and the classic, white and
    clustered covariances are as before. The weighted log likelihood is a pseudo-likelihood, so AIC, BIC,
    Hannan-Quinn and the LR statistic and its p-value are now NaN, the summary says why, and
    `compare(..., test="lr")` refuses (use a Wald test). Use white or clustered standard errors; the classic ones
    treat the weights as frequencies.
  - `"frequency"` (each row stands for w identical observations, as statsmodels' `freq_weights`): every number is
    the replicated data's. BIC and Hannan-Quinn count n = sum of w, given as `stats["nobs_effective"]` beside
    `nobs` (the rows): on the QA fixture (160 rows, 528 observations) BIC 686.299140 / 686.312018 / 1672.426084 for
    logit / probit / Poisson becomes 688.686985 / 688.699863 / 1674.813929. The white covariance sums w s s' over
    the rows (HC0 of the replicated data): logit standard errors 0.223366 / 0.223349 (the sampling-weight sandwich)
    against 0.128266 / 0.129597. Clustered covariances sum each row's w s by group under either kind (copies of a
    row share its group), so they are the same for both.

  Least squares, IV and the linearmodels estimators keep their weights' meaning, relative inverse variances
  (Var(u_t) = s^2 / w_t). The Estimate dialog gains **Weight kind** (Sample group, for ML methods), saved with
  the step only when it is frequency, so projects saved before replay unchanged. From the weights QA sweep.

### Forecast evaluation

- **What changed between two forecast rounds.** `ForecastStore.changes(old, new)` lists, item by item, what
  changed besides the numbers: the data the rounds started from (the last period of data, the data asked for and a
  fingerprint of the data used), the model (its kind, specification, method, estimation sample and observations), the
  forecast's periods and settings (coverage, draws...), each condition and each judgement added, removed or changed
  with its reason, and the notes. `compare` (and Compare rounds in the app) keeps its table of revisions and now says
  what changed in its notes. Rounds saved before forecast lineage was recorded say "not recorded" for the data and
  model.
- **Forecast lineage.** A fit's forecast (`forecast`, and a VAR's or Bayesian VAR's `conditional_forecast`) is now a
  `Forecast`: VARs, Bayesian VARs, VECMs, DSGE-VARs, equations and rolling fits, ARIMA, Theta, STL, exponential
  smoothing, state-space, transfer-function, smooth-transition and threshold models, Bayesian ARMA, BMA and
  machine-learning learners. A `Forecast` is a `Dataset` (a subclass: `isinstance(fc, Dataset)` holds, `type(fc) is Dataset`
  no longer does) with the same paths, carrying the fit's provenance with a `forecast` record. That record has what forecast, the periods, the input data's cutoff (the last period
  observed before the forecast; the fit's own series when no data is given), the settings, and the input data's
  vintage request and fingerprint. A model's `Solution` keeps the provenance it already had.
  `ForecastRound.from_forecast` keeps it under the round, and `ForecastStore` saves it with the round and reads it
  back. Three things are labelled apart, in the Provenance tab and a report's appendix: the fit's sample, the
  forecast periods and the data the forecast started from ("estimated on 2000Q3 to 2019Q4; forecast 2023Q1 to 2024Q4
  from data to 2022Q4"). Before, a round recorded the data's rows as its sample and "forecast round" as its method,
  and one read from a store had only the store's record. Rounds saved before load as they did.

### Nowcasting

- **Results made from data as known on a day say which day.** `as_of` masked the data but kept nothing of the cut-off:
  `m.as_of("2025-02-15")` gave a dataset whose Overview showed the index through March 2025 with no mention of
  February, and an HTML report of the how-to's two nowcasts and their news held neither 15 February nor 15 April.
  `as_of` now records in the dataset's `meta.vintage` the day, where the release dates came from (a release calendar,
  or publication lags) and that the inputs are masked: "Mask unpublished observations" keeps later revisions of
  what was out, unlike a historical vintage. Results fitted or updated on the data carry it in their provenance
  (`vintage_request`; data asked for). The dataset's Overview has a "data as of" row. The nowcast's band, the
  dynamic factor model and bridge summaries note the cut-off beside the target quarter. News gives both days, before
  and after. A report's provenance appendix gains a "data as of" column when any result was cut to a day, in HTML,
  Excel, Word and Markdown. Data as known on a day… takes a Release calendar, and its help and the Nowcast GDP page
  set "Mask unpublished observations" against "Use historical vintage".
- **The ragged edge takes its release dates from the calendar.** With a release calendar publishing February's figure
  on 17 March, `as_of(..., calendar=)` masked correctly, but `ragged_edge()` on the result reported 28 February, the
  period's end under the fallback lag rule. The data now keep the day the calendar gave each series' last value, and
  `ragged_edge` (Ragged edge…) also takes `calendar=`. A day worked out from a lag is labelled an estimate in a new
  "release date from" column; a series made from others (`gip = 1200*dlog(ip)`) is dated with its sources rather than
  at its period's end. `tests/test_qa_nowcast_dates.py` checks both on the review's fixtures.
- **A delayed intermediate series no longer leaks into a snapshot.** With `a = 2*x`, `b = a + 1` (both `derive`) and
  a 17-day release lag on `a`, `as_of("2025-03-15")` blanked February's `a` but showed February's `b = 23`: the
  recomputation masked `a` only after `b` had been computed from the unmasked value. Derived series are now
  recomputed in dependency order and each is masked by its own release date before the series made from it are
  computed, so February's `b` is missing too. Changes results: a snapshot (and every nowcast, backtest and tracking
  run on one) no longer holds values of a series built on an input that was not yet out. Each series' release day
  is resolved the same way everywhere (`pymetrix.release_calendar.release_days`): a series made from others is out
  on the latest day of its sources; a `derive` series' own lag or calendar date counts only where it is later than
  its sources'. One exception, documented in `as_of` and the Nowcast GDP page: a series with fixed values
  (`with_series`) that has its own lag or calendar date is taken as released separately (an aggregate published
  before its components) and keeps its own, earlier day. A `with_series` series without one was dated at its
  period's end by `as_of` without a calendar; it now waits for its sources, as it already did with a calendar.
- **A sparse release calendar no longer aborts a snapshot with derived data.** A calendar giving only February's
  date for `x`, with a derived `a = 2*x`, raised pandas' "Encountered all NA values" in `as_of` (`idxmax` over the
  months the calendar does not list). Sources' fallback dates (period end plus lag) are now resolved before a
  derived series' day is taken as the latest of them, and the latest is picked without `idxmax`: `a` is dated with
  `x`'s calendar date in February and its fallback elsewhere, and a mix of calendar and fallback dates takes the
  later of the two. `ReleaseCalendar.for_data` takes `lags=` and dates chains of derived series (`b` from `a` from
  `x`). `tests/test_qa_snapshot_derived.py` checks both findings on the review's fixtures.
- **A lead or lag in a calculated series is dated with the period it names.** A series made from others was out,
  in each period, with the same period of its sources, whatever its terms referred to. With a fixed
  `with_series(next_x="x[+1]")`, November's value showed December's `x` (0.5274567936) in the snapshot of 16
  December 2012, though December's figure came out on 12 January 2013, and raising only that unpublished figure by
  50 moved the 21 December backtest forecast from 0.5274567936 to 50.5274567936; it is now missing until 12
  January, and both runs give the model's fallback, 0. A live `derive(previous="x[-1]")` erred the other way:
  February's lag was missing on 16 February, when January's `x`, all it uses, came out, and appeared only with
  February's `x` on 12 March; it now shows 0.5109724483 from 16 February. Each term now counts with its own period
  (`release_calendar.uses_of`): `x[+1]` waits for next period's figure, `x[-1]` only for last period's, an expanding
  window (`cumavg`) for every period to its own, a statistic of the whole series (`mean(x)`) for all of them, and
  `rebase`, `deflate` and `splice` also for their base or overlap. A fixed series whose recipe is not a formula (a
  frozen filter or adjustment, user code) cannot say which periods it read: without its own release lag or
  calendar dates it is withheld until every figure of the series it names is out, with the reason in its
  variable's `extra["as_of"]`. Backtests, tracking, component and refresh runs no longer give such series the
  longest lag of their sources as a lag of their own, which outranked these dates: with `x` 12 days late,
  `x[+1]` showed December's figure from 12 December. Changes results: snapshots, nowcasts and backtests on series
  with leads, expanding windows, whole-series statistics or index-number bases no longer use figures not yet
  published, and those with lags show them as soon as the figures they use are out; series of the same period's
  figures (`1200*dlog(ip)`) are dated as before. `tests/test_qa_release_information.py` checks the findings against
  an independent release ledger and changes only unpublished figures in two runs, which must agree. From the
  forecast-information QA sweep.
- **Your own vintage archive.** Real-time vintages could be read only from ALFRED, which needs a FRED API key, while
  central banks, ministries and statistics offices keep their own archives. `read_vintage_file(path)` (Data → Import
  vintages (real-time archive)…) reads one from a CSV or Excel file: a row per series, observation period, release
  date and value, or a real-time triangle (a row per period, a column per release date; a sheet per series with
  `sheet="all"`). The columns are found from the headers (series/id/code, period/date/observation,
  release/vintage/as_of, value) or named; periods are quarters, months, years or dates (the frequency told from
  them, or `freq=`). Every problem is named with its row: two values for the same series, period and release, a
  period, date or value that cannot be read (errors, raising `VintageFileError`), a release dated before its period
  ends or an empty value (warnings, kept in `archive.warnings`). It returns a `VintageArchive`, a `VintageTable` per
  series with the file, its SHA-256, the columns used and the counts in `provenance`; it goes wherever vintages are
  taken (`nowcast_backtest(vintages=)`, `revision_analysis`, `ReleaseCalendar.from_vintages`, policy-rule
  benchmarks, and `backtest(vintages=archive.at_origins(...))`). `archive.as_of(day)` gives the data as they stood
  that day, each period's latest release on or before it, recorded as a historical vintage from the file
  (`meta.vintage`), which the Overview and the cut-off shown with results now name ("historical vintage from
  gdp_vintages.csv"); `VintageTable.to_dataset(day)` records its historical vintage too. The dialog fills the four
  columns from the headers and previews the problems, or the data as of a day, before importing; it can keep the
  as-of data as a dataset. Projects keep a copy of the file, as they keep loaded data, and read it on opening. A help
  topic, Import vintages, and a section of the Nowcast GDP page, Use your own vintage archive, with a small
  simulated archive, cover it.
- **Philadelphia Fed real-time files.** `read_vintage_file` (and Import vintages…) reads the Real-Time Data Set for
  Macroeconomists as downloaded: told from its headings (ROUTPUT65Q4, CPI98M11) or `layout="rtdsm"` (also
  `"philadelphia"`), observation dates such as 1947:Q1 and 1965:M01, #N/A as missing, one mnemonic per sheet
  (`sheet="all"` for a workbook), each series named by its mnemonic in lower case. Two-digit years 65-99 are
  1965-1999 and 00-64 2000-2064. The headings carry no day: a quarterly vintage is dated the 15th of its quarter's
  middle month and a monthly one the 15th of its month (`vintage_day=`, `vintage_month=`), recorded in the archive's
  provenance and report. A triangle's column is now read as the whole series of that vintage, so a cell left empty
  stays missing rather than carrying the previous vintage's value.

### Plugins

- **Floors raised to pymetrix 0.1.0a24** for the plugins that use extension API 1.13 (assistant, EViews,
  heterogeneous-agent, lab book, PSETS, R) and for the guide, whose How do I walkthroughs need it. New versions to
  release: pymetrix-assistant 0.1.0a2, pymetrix-eviews 0.1.0a3, pymetrix-labbook 0.1.0a2 and pymetrix-guide 0.1.0a2
  (with the walkthroughs).
- **Every plugin needs the latest pymetrix release.** While pymetrix is an alpha, each plugin's floor is the latest
  release, raised by each release commit (`tests/test_packaging.py` checks it): `pymetrix>=0.1.0a24` for all of them
  now. pymetrix-fiscal said 0.1.0a23 but uses `Provenance.from_data`, new in 0.1.0a24 (with 0.1.0a23, 28 of its 95
  tests failed and 16 errored); pymetrix-finance said 0.1.0a8 and pymetrix-seasonal 0.1.0a14. pymetrix-finance as it
  is now needs 0.1.0a25 (`Widget(..., ordered=True)`), so its next release waits for that one; its published 0.1.0a2
  is unaffected.
- **Floors raised to pymetrix 0.1.0a25** for every plugin (this release commit), so the next pymetrix-finance,
  0.1.0a3, can be released with its dialogs' ordered tables.
- **A CI job tests each plugin against its floor** (scope `release`): `scripts/check_plugin_floors.py` installs the
  plugin's wheel with the oldest pymetrix on PyPI that its floor allows and runs its tests outside the checkout. The
  everyday jobs cannot catch a floor that is too low: pytest puts this checkout's `src` first on the path.

### App and dialogs

- **Help → Report a problem (alpha reviewers)…: a report file to email to the maintainers.** For reviewers of this
  alpha, a temporary feedback channel. The dialog makes a zip (`pymetrix-report-<date>-<time>.zip`: `README.md`,
  `report.json`, `session.py`, `history.json`, `screenshots/`, and when chosen `data/`, `project.pymx`,
  `crash.txt`), lists every file with the text ones readable before it is saved, saves it (atomically) and opens the
  email program on a message to feedback@pymetrix.org with the subject, description and versions filled in, asking
  for the file to be attached; **Save only** just saves it. pymetrix sends nothing. Each part has its own box:
  screenshots of pymetrix's own windows, the session's script and steps, and the versions are ticked to start with;
  the data's values and the project file only when ticked, with their size shown. The home folder becomes `~` and the
  login name `<user>` in every text part, and a project that lets only metadata leave the computer
  (`pymetrix.disclosure`) keeps its code, data, project file and screenshots out. An error nothing caught offers the
  dialog with its traceback, a failed step's message has **Report a problem…** for errors pymetrix did not expect, and
  a hard crash (`faulthandler`, to `crashes` in `~/.pymetrix`) is offered once at the next start. From code,
  `pymetrix.report_problem(session, "what happened", include=...)` writes the same file and returns its path; it is
  not recorded. Help topic: Report a problem (alpha reviewers).
- **Help → Usage summary…: a local count of the commands used, for problem reports.** The app counts, on this
  computer only, each command and dialog used, by its stable ID (`pymetrix:fit_equation`, a recorded call's
  `pymetrix:equation.fit`, plugins' too): runs, successes, failures by the error's type only, cancellations, and total
  and longest seconds; also sessions, versions, plugins, the first and last day used (dates only), the data
  frequencies and the kinds of window opened. It never records names of series, datasets, objects or files, values,
  formulas, paths, messages or anything typed, and nothing is sent: the counts are kept in `usage.json` in
  `~/.pymetrix` (or `$PYMETRIX_HOME`) and leave the computer only in a report whose new **Usage summary** part,
  unticked to start with, the reviewer ticks (`usage.json` in the zip, shown in the preview; allowed under every
  disclosure mode, since it holds no data, and `report.json`'s `included_notes` says so). The dialog shows the counts
  as a table, **Clear** forgets them and **Count usage** switches counting off (kept with the app's settings). It is
  a session observer, so every command, the plugins' included, is counted without changing them; counts are written
  at most every 30 seconds and at exit, atomically and merged with other pymetrix windows', and a file that cannot
  be written stops counting quietly. Off in Python, scripts and tests unless asked for: `pymetrix.count_usage(True)`
  (or `PYMETRIX_USAGE=1`; `PYMETRIX_USAGE=0` keeps the app from counting too), `pymetrix.usage_summary()` and
  `pymetrix.clear_usage()`, none of them recorded.
- **File → Export: the exports in one submenu.** File had grown to more lines than there are letters, so with every
  plugin installed New dataset…, Open result… and Export report… had no access key. Its five exports are now one
  submenu: **File → Export → Script…**, **Script with its inputs…**, **Data…**, **Chart…** and **Report…** (formerly
  File → Export script…, Export script with its inputs…, Export data…, Save chart… and Export report…). Find anything
  still finds each by its former name ("export script", "save chart", "export report"), and the help, the how-to
  pages and the courses give the new paths. Save result… stays in File, beside Save project; the Report workspace's
  toolbar is unchanged.
- **Policy rule benchmarks: a table of your own rules.** The dialog took one rule of your own, in levels; `custom=`
  takes any number, in levels or first differences. **Your own rules** (in Advanced settings) is now a table, a row
  per rule: its name, its form (level or first difference), the inflation and output-gap responses and the smoothing,
  passed as `custom=` in the rules' order, so a rule from the dialog gives the same prescriptions as the call. A step
  saved with one rule opens with it as the table's first row and replays as it ran.
- **Yield curve: Svensson's second decay can be fixed** (`pymetrix-finance`). **Second decay (Svensson)** in Advanced
  settings estimates it, or fixes it at a value (`lam2=`), whether the first decay is estimated or fixed; the
  controls show for the Svensson model only.
- **Tables in dialogs.** A field can be a table of rows (`Widget("table", columns=...)`), and a field shown only for
  a choice of another hides when that other field is hidden too.
- **From a forecast to a round and a fan chart, without wrong turns.** Make round started on the first dataset (the
  workbook) and made a "round" of its 100 historical quarters: it now starts on the newest forecast, shows the periods
  the round will hold and the data's last period before them, and refuses the data itself (any other dataset with no
  forecast record or intervals gets a warning). Fan chart opened on Backtest with OK enabled and no backtest to choose:
  it now starts on the forecast's own standard errors when it has them, and with Backtest chosen OK waits for one.
  Dialogs opened from a result's Next menu get the same suggestions; a saved step reopened is never changed.
- **A data check leads back to its data.** The result of Check data offers "Open source dataset" and "Run checks
  again" in its Next menu, so a problem found (a missing quarter) can be fixed and checked again.
- **One obvious first path on the Start window.** **Open forecast demo** (the forecast round demo, `forecast_round`)
  comes first, set apart, with **Open the walkthrough** beside it (the How do I page Run a forecast round, which can
  be followed step by step); Load example data…, Load a data file…, Open a project… and Help contents follow as the
  other ways in, and the demo list stays below. While the session is empty the Immediate panel starts lower (at most
  100 pixels) and the empty History panel takes a third of the left column, so the Start window has the room; with
  the first step both go back to their usual sizes (unless you have arranged the panels yourself). In a narrow
  workspace the Start window's buttons wrap, breaking a long word ("walkthrough") where it alone is wider than the
  button, as its labels do, so the window never scrolls sideways. From the desktop QA review.
- **Forecast charts name each series and mark the forecast start.** A forecast round's fan chart, a stochastic
  simulation's fan chart and a forecast's chart with its history title each panel by the series' label, with its name
  in brackets and its units, where the data describe the series ("Log of GDP (ly), log of currency units"); a dashed
  line marks the first forecast period in each panel, and the footnote says so, with the last period of data ("Dashed
  line: the forecast starts in 2025Q1, after data to 2024Q4."). Copy plotting code draws the same. A series made by
  `log(x)` (Generate series, `with_series`, `derive`) is now labelled from x, "Log of GDP" in "log of currency
  units", so the demo's `ly`, `lc` and `li` are described; a round keeps its variables' labels
  (`ForecastRound.labels`, saved by a `ForecastStore`). From the desktop QA review.
- **An imported Dynare model's Commands view says its commands were read, not run.** Its title is "Commands in the
  file: read, not run", with a note that PyMetrix reads Dynare's commands (steady, stoch_simul...) without running
  them and how to solve the model, as the import dialog says. From the desktop QA review.
- **The History panel's Code column shows the recorded Python.** Code is now the last column, after From and Made,
  and as wide as its longest line (the panel scrolls sideways to it) or the rest of the panel; From and Made take at
  most 30% and 20% of the panel. In a 270-pixel panel it showed eight characters ("data = D…"). From the
  desktop QA review.
- **The spreadsheet refuses to copy separate blocks of cells.** Two series Ctrl-clicked apart (or cells that are not
  one block) were copied side by side, losing the gap, so a paste put them in the wrong columns. Such a copy now
  leaves the clipboard alone and says why in the status line ("Not copied: x and dx are not next to each other.
  Copy one block of cells at a time, as in Excel."), as Excel does. One block copies as before. From the QA
  review of the spreadsheet editor.
- **A paste that does not all fit says what it would skip, before it changes anything.** Values past the last row
  or column were dropped without a word. Now a preview lists what will be skipped ("3 of 4 values fit; 1 will be
  skipped", "1 value below the last row (2025Q4)", a derived series, a value that is not a number) with
  **Paste 3 values** or **Cancel** (the default, which changes nothing). A paste that fits goes in as before. From
  the QA review of the spreadsheet editor.
- **The spreadsheet refuses values that overflow or are infinite.** `1e309`, `inf` and `-Infinity` were taken as
  infinity and saved. Typed or pasted, they are now refused with a message naming the cell ("Entity B · 2024Q1 ·
  x: '1e309' is too large or infinite"); an empty cell, `NA` or `NaN` stays a missing value. From the QA review of
  the spreadsheet editor.
- **The spreadsheet keeps the cell being edited, and Apply, in view.** Beside the edit line the cell is named by
  entity, period and series ("Entity B · 2024Q1 · x"; the row headings of one entity's rows show only the
  period), and it keeps its width in a narrow window (in a 760-pixel window the entity selector had gone into the
  toolbar's overflow menu). **Apply 3 edits** (counting the pending edits) now sits beside **Discard pending
  edits** (Revert before) at the end of the edit line rather than in the toolbar, so Enter, which only stages an
  edit, is set apart from recording the edits as a step; Ctrl+Return still applies. From the QA review of the
  spreadsheet editor.
- **From a forecast to its round.** A forecast's Next menu (a `Forecast` from a fitted model, or data holding a
  forecast's intervals) now leads with **Make forecast round…** and **Fan chart…**, filled in with the forecast, then
  the steps any data offers; it had offered seasonal adjustment and an equation but no round. The Forecast workspace's
  toolbar starts with **Make forecast** (Forecast → Forecast…), before Make round. From the menu review of 0.1.0a24.
- **Forecast → Nowcasting.** Three entry points to the nowcasting dialogs of Estimate → Mixed frequency, which keeps
  all of them as they were: **Prepare as-of data…** (Data as known on a day…), **Estimate a nowcast…** (the dynamic
  factor model, as the Nowcast GDP page uses) and **Update and evaluate** (Track a nowcast with its news by
  indicator, Backtest nowcasts by release day, Combine nowcasts). Find anything now ranks Estimate a nowcast… first
  for "nowcast" (a backtest came first) and finds the snapshot command by "as of", "as-of", "snapshot" or "vintage"
  ("as of" found nothing). From the menu review of 0.1.0a24.
- **Export data and Save chart.** **File → Export data…**, and **Export data…** on a dataset's right-click menu in
  Objects, write a dataset to an Excel, CSV or Parquet file (Save result… keeps results, not data). **File → Save
  chart…** saves the active window's chart as PNG, SVG or PDF, as the chart's own Save… does; a chart's right-click
  menu calls it **Save chart…**. Both are on the Report workspace's toolbar, and Find anything finds them by "export
  data", "excel", "csv", "export chart", "save chart" or "png" ("export chart" found nothing). From the menu review
  of 0.1.0a24.
- **Four menu items say how they differ from their neighbours.** Data → **Generate series…** is now **Calculate
  series (fixed values)…**, Data → **Derived series…** is **Create derived series (keeps formula)…**, Data → Sample →
  **Set sample…** is **Set active sample…** and Data → Sample → **New sample…** is **Create named sample…**. Find
  anything still finds each by its old name, first; the help, the How do I pages, the guide, the course and the
  guide plugin's case study use the new names. Projects record commands, not labels, so projects saved before
  replay unchanged. Find anything now searches a menu item's other names (`pymetrix.commands.menus.SEARCH_TERMS`)
  as if they were its label. From the menu review of 0.1.0a24.
- **Advanced settings the API had and five dialogs lacked.** From the dialog options audit of 0.1.0a24; each
  dialog's code is the API call that gives the same numbers, and steps saved before replay unchanged (the new
  settings' defaults are the previous behaviour).
  - **Conditional forecast**: **Block type** (moving or stationary blocks) for the block bootstrap; stationary
    blocks of random length change the intervals. Conditions on the shocks alone (Structural scenario) are enough:
    Conditions may be left empty.
  - **Forecast from an estimated equation or VAR**: the Advanced settings shown follow the model chosen and change
    as it changes: a least-squares VAR shows Coverage only, a Bayesian VAR Draws and Seed too, a single equation
    also Uncertainty, Errors and Coefficients. A setting left for another model is kept in its box but not used.
  - **VAR**: **Lag decay** (longer lags shrink as 1/lag^decay; 2 as before) for the Minnesota and independent
    normal-Wishart priors, shown only for those; the hierarchical prior's own setting is now labelled **Estimate the
    lag decay (hierarchical)**.
  - **Dynamic factor model (nowcasting)**: **Idiosyncratic dynamics** (AR(1), as before, or white noise),
    **Maximum EM iterations** (500 as before), **Outlier measure** (interquartile ranges or scaled median absolute
    deviations, shown when Outliers is above 0) and **Masked periods by series** (e.g. `gip: 2020-03 to 2020-12;
    pmi: 2020-04`, with the common masked periods). The stationary initial state of each EM step is kept.
  - **Impulse responses of a solved model**: **Shock correlations** (`ey, ei = 0.4`) and **Other shocks' standard
    deviations**, orthogonalised by Cholesky in the model's shock order as `LinearSolution.irf` does (the help says
    so); **Sizes and correlations from** an estimated model (its estimated standard deviations and correlations);
    and **Also trace**, more shocks in the same run.
- **Settings that are hidden are not used.** A dialog builds its step from the settings it shows: one hidden by
  another's choice (Block length once Bootstrap is none), or not taken by the model chosen, counts as its default,
  in the code, the check before running and the step recorded, while its box keeps what was typed should it show
  again (`pymetrix.forms.active_values`; a command may name the settings that do not apply to the objects chosen,
  `inactive_fields`). A setting can now be shown only when several others hold (`show_if` with several pairs).
  Python code of a call whose argument is a dict keyed by pairs writes the keys as tuples.
- **Data graphs and impulse responses name series as the data describe them.** A dataset's Graph view and
  `Dataset.plot(..., layout="each")` title each panel "Consumption (c), currency units"; series sharing a panel are
  named "Consumption (c)" in the legend (and at the lines' ends), with their units on the axis where all share them;
  a transformed series (growth, change...) is titled without its levels' units. Impulse responses (VAR, SVAR, BVAR,
  VECM, panel, proxy, FAVAR, Markov-switching, TVP and the others made from a fitted model, and DSGE-VARs) name the
  response and the shock: "Log of Consumption (lc)" over "to Log of GDP (ly)" in a grid, with the responses' units
  and a line saying how to read the panels in the footnote, and "Response of Log of Consumption (lc) to a shock to
  Log of GDP (ly)" for one response, its units on the axis; a local projection's title is "Response of Log of GDP
  (ly) to Log of Investment (li)". A label too long for its panel at the app's size is shortened at a word with an
  ellipsis, the name kept whole ("Real gross domestic… (ly)"), and given in full in the footnote. Series without a
  label keep their names as before ("lc, shock to ly"); none is made up. The labels come from the data a model was
  fitted on: fits keep them in their provenance (`Provenance.labels`, from `series_labels`), impulse responses in
  `IRF.labels`; both default to none and are kept when pickled, saved or encoded. Layers keep their names, so styles
  (`fig.line("c")`), changes and a figure's data still use them; the figure's `names` say how legends, line ends and
  alt text show them. Copy plotting code and saved figures draw the same titles and legends.
- **Variance and historical decompositions and model responses are named too.** A variance decomposition has a
  Graph (`FEVD.plot()`): a panel per variable titled "Log of GDP (ly)", the shocks' shares of its variance at each
  horizon as stacked bars, the shocks named "Log of Consumption (lc)" in a legend beside the panels; its table for one
  variable is titled and headed the same way (the table of every variable keeps "ly: lc"). A historical (shock)
  decomposition titles each variable's panel "Log of GDP (ly), log of currency units" and names the shocks in its
  legend, beside the bars; initial conditions, other parts and the total keep their names. `FEVD.labels` and
  `Decomposition.labels` come from the fit, as `IRF.labels` do, and are kept when pickled or saved; frames
  (`contributions`, `values`) keep the codes. A DSGE model's responses (first, second and third order, Bayesian
  posterior bands, OccBin paths) use the descriptions of its variables and shocks: `Model.labels` (new, from
  `long_name` in a Dynare file, the descriptions of an IRIS file, a template's labels, or the data its fitted
  equations were estimated on; kept by the codec and projects), so "Response of Output gap (y) to a shock to Monetary
  policy shock (ei)". Long labels follow the same rules. IRF heatmaps and the IRF tables' columns ("lc <- ly") keep
  the codes.
- **Missing periods keep their place on a chart's date axis; a figure option says whether lines break or join
  there.** A dated line bridged a quarter left out of its dates but broke at the same quarter left blank. Lines and
  bands (intervals, fans) are now drawn on their complete calendar, so an omitted period and a blank one look the
  same, and the new figure option `gaps` decides how: `"break"` (the default) leaves a gap, so no observation is
  implied; `"connect"` draws a straight line across, for drawing only (the figure's data are unchanged). It is set in
  code (`with_options(gaps="connect")`, `Dataset.plot(..., gaps=...)`) or in Edit… → Titles, shading and marks
  (Missing periods), written into Copy plotting code and kept by saved figures and reports. A session default sets it
  for new charts: `set_figure_defaults(gaps="connect")` (`figure_defaults()` reads it, `reset=True` restores
  "break"), or **Edit → Preferences… → Charts** (the application menu's Preferences on macOS), which the app keeps for
  the next start and records in each new session as a step (`FigureDefaults`), so the session's script and projects
  draw the same charts on a machine without the preference; a chart keeps the value it was made with, and its own
  setting overrides the default. A project sets its own defaults from its steps. From an independent QA pass on
  0.1.0a24.
- **A forecast's interval starts at the first forecast period.** Fan charts (a round's and a simulation's) and a
  forecast's chart with its history joined the bands to the last actual value, so an interval showed a period before
  the forecast began (from 2024Q2 for a forecast from 2024Q3). The central path still joins the last actual value;
  the bands start with the forecast, whatever `gaps` says. PNG and SVG files and report figures keep the labels, the
  intervals' subtitle, the dashed start line and its footnote. From an independent QA pass on 0.1.0a24.

### Documentation

- **Release gates.** Two end-to-end tests (`tests/test_release_gates.py`, marker `release_gate`, run with
  `pytest -m release_gate`) must pass before any release: a workbook to a forecast round, fan chart and report, and a
  vintage archive to an as-of nowcast scored against the first release and the revised figure. Each runs the workflow
  through the desktop's commands (and the key dialog), as the session's script (in a fresh namespace and, exported
  with its inputs, in a fresh process) and as a reopened project (as saved, with its file deleted and with it changed),
  and requires them to agree on the values, periods, units, sample, vintage and outturn conventions and cautions, with
  values checked by hand on tiny data. They found the three fixes marked "From the release gates" below. The release
  checklist (docs/releasing.md, "Release gates") runs them.
- **How do I… Estimate a policy effect with treated and comparison groups.** A new task page and walkthrough for
  policy evaluation on a panel, where the only policy page modelled one series with an intervention model: the
  entity and time columns, the adoption date and cohorts, difference-in-differences, the event study, and Callaway
  and Sant'Anna's and Sun and Abraham's estimators, with the comparison group each supports (Sun and Abraham's is the
  never treated, or the last cohort to adopt), parallel trends, standard errors clustered by unit, and the sample
  each estimate used, checked in the report's appendix. On the example `policy_panel` (true effect 2.0):
  difference-in-differences 2.12, Callaway and Sant'Anna 1.86, and why they differ. Its staggered example, made on
  the page, shows two-way fixed effects at 2.81 against a true 3.33 and the staggered estimators at 3.16. The user
  guide's Staggered difference-in-differences and Treatment effects sections link to it, and the Next ▸ menu of a
  DiD, event study or staggered DiD result offers it.
- **Run a forecast round: the scenario is compared like for like.** The page compared the weak-investment scenario,
  made from the model, with the baseline after judgement: its -1.12 points in 2025Q1 mixed the scenario's effect
  (-1.42) with the strike's +0.3. It now compares the scenario with the model's baseline it was solved from first
  (-1.42), then applies the strike to the published baseline and to the scenario, so the store's revisions show
  -1.42 too (the scenario's 2025Q1 is -1.09 after the strike); a pitfall explains the -1.12.
- **Judgement and the fan chart.** The forecast-round page said judgement moves the central path, not the bands. A
  -0.3 adjustment moves both edges of the 90% band by -0.3: judgement recentres the fan chart on the adjusted path,
  and its width still comes from the model's forecast standard errors. The page, the help on the forecast workflow
  and the Adjust round dialog's help say so, and the page's test checks the bands.

### Fixed

- **A step that is cancelled or fails after making its results takes them all back.** Re-running a fit over an
  existing one (`fit = y ~ x`, then `y ~ z` under the same name) and cancelling it once the new fit had been assigned
  (a Cancel raised inside the step), or having it fail there, left the new `y ~ z` live (slope -0.3139541452) with no
  step that made it: the saved project then reopened with no `fit`, and the script still made `y ~ x`. Only a
  Cancel caught by the session's last check took the result back, and then only the objects. A step that does not
  finish now has everything it changed put back together, whichever way it stops: its objects (each it replaced or
  made, so a step writing two results that fails after the first keeps neither), their versions, the record of what
  commands made and read, and plugins' attachments. The session, its saved project and its script all keep the last
  `y ~ x` fit (slope 0.7065327780). A failed step still stays in the History, as failed and writing nothing. Typed
  code keeps what it assigned before an error, as Python does. From the operation-recovery QA sweep.
- **Cancelling a step no longer loses Redo.** After undoing a fit, a step cancelled before it changed anything
  cleared what could be redone (no Redo left; one expected). Redo is now cleared only once a new step is recorded: a
  dialog step that is cancelled or fails changes nothing and leaves Redo as it was; a failed step stays in the
  History and the redone step follows it. Typed code still starts afresh. From the operation-recovery QA sweep.
- **A simulated dynamic forecast says its point is the zero-shock path, and gives the mean beside it.** A dynamic
  forecast of `log(y) ~ 1` (simulated, as for any transformed left-hand side) showed 1.514438536 as `forecast`, the
  deterministic path with every future shock zero: under the fitted lognormal that is the median of y, while its
  mean is 1.970018583, and nothing said which. The point forecast is unchanged; the forecast now has a `mean`
  column, the simulated paths' mean (1.97 on that fixture, within simulation error), and says what the point is in
  its description, its Data table's notes and its chart's footnote. `meta.extra` records the point
  (`"deterministic (zero-shock) path"`, or `"mean"` for analytic forecasts), the interval method (`"simulation
  quantiles"` with `draws`, `seed` and `errors`, or `"analytic"`), the coverage and what the intervals reflect;
  so an equation forecast's table title gives its coverage ("95% prediction intervals · shock and parameter
  uncertainty"), as VAR forecasts' do. From the fit-reliability QA sweep.
- **An ARMA-error or GARCH forecast refuses simulation settings instead of ignoring them.** `fit.forecast(...,
  coefficients=True, uncertainty="simulation", draws=500)` on an equation with ARMA errors ran and returned the
  analytic shock-only standard errors (0.982714 at horizon 1 to 1.183450 at horizon 6, the same as with
  `coefficients=False`): the options were dropped. Such a forecast's intervals are analytic and reflect the shocks
  only, so `uncertainty="simulation"`, `draws`, `seed` and `errors="bootstrap"` are now refused, naming them ("unsupported
  for an equation with ARMA errors or GARCH variance: ..."), and the metadata records the method (`intervals:
  "analytic"`, `uncertainty: "shock uncertainty only"`). `coefficients` is documented as not applying (its default
  is True for every equation). The Forecast dialog hides Draws, Seed, Uncertainty, Errors and Coefficients while
  such a fit is chosen and says why if one is set. From the fit-reliability QA sweep.
- **Multi-step GARCH forecast bands say they are an approximation.** A dynamic forecast of an equation with GARCH
  variance sets its bands at the one-step error quantiles times the forecast standard error. One step ahead that is
  exact; beyond, the forecast error is a mixture over the future variances, with fatter tails, and the metadata said
  only "shock uncertainty". On the QA sweep's high-ARCH fixture the nominal 80% bands covered 79.96%, 82.28%,
  83.63%, 84.84%, 85.80% and 86.65% of a 100,000-path simulation of the fitted model at horizons 1 to 6. The
  numbers are unchanged; such a forecast now says so in its description, in `meta.extra` (`intervals: "analytic,
  approximate beyond one step"` and an `interval_note`), in the notes of its Data table (window and reports) and
  in its chart's footnote. ARMA-error and GARCH forecasts also record their coverage, what the intervals reflect
  and how they were made in `meta.extra`, and their table's title gives the coverage ("95% prediction intervals ·
  shock uncertainty only"), as VAR forecasts' do. GARCH-family fits estimated with the arch backend (EGARCH,
  TARCH, `backend="arch"`) say the same. Static and one-step forecasts are not labelled approximate. From the
  fit-reliability QA sweep.
- **An explicit-form logit or probit with perfectly predicted outcomes is refused.** `Equation("y ~ a + b*x",
  params=["a", "b"], family=Logit())` on completely separated data (every 1 at x > 0) reported a converged fit with
  slope 249.152396 (24.478870 with x in tenths), a log likelihood of -6.74e-11 and standard errors near 2e5, with
  no warning: the quasi-Newton optimiser stopped where the gradient was small, though the likelihood keeps rising
  towards 0 as the slope grows and there is no finite maximum. The formula path refused the same data ("the
  information matrix is singular"). Where the explicit index is linear in its parameters, ML now checks the design
  for complete and quasi-complete separation (a linear programme, before optimising) and refuses with the same
  message as the formula path, which now names separation instead of a singular matrix or nonconvergence ("the
  outcome is perfectly predicted (complete separation: every 0 and every 1 can be fitted exactly) ..."). For a
  nonlinear index, a fit whose fitted probabilities are all 0 or 1 is refused, and one where some are is marked
  not converged in `extra["converged"]`, the provenance and the summary, with a warning naming quasi-separation.
  Logit, probit and complementary log-log; estimates on data without separation are unchanged. From the
  fit-reliability QA sweep.
- **A printed summary says when a fit did not converge.** A Markov-switching fit whose optimiser stopped early
  (`backend_options={"fit.maxiter": 1}`: log likelihood -282.5907051221, statsmodels' `converged` false) showed the
  caution and statsmodels' ConvergenceWarning in its result window and Markdown report, but `fit.summary()` had
  neither. The summary now starts with "Optimizer did not converge. Treat estimates and inference as provisional."
  when the provenance says so and lists the warnings captured while fitting, for Markov switching and the other fitted
  models whose summaries left them out (SARIMA, Theta, STL, exponential smoothing, ARFIMA, VARMA, Markov-switching
  VAR, transfer functions, MIDAS, Cox, GMM, minimum distance, systems, threshold VAR, semiparametric GARCH, VAR,
  VECM, Bayesian VARs with and without stochastic volatility, TVP-VAR, ARDL, panel VAR, FAVAR, spatial and count
  series models, Bayesian equations, SVAR by heteroskedasticity); an equation's summary, which listed the warnings
  already, adds the caution. The window and reports show the caution once. From the fit-reliability QA sweep.
- **An infinite weight is refused.** OLS, NLS, IV2SLS, LIML, IVGMM, logit, Poisson and the other estimators that
  take `weights=` treated a weight of +inf or -inf as a missing value: the row was dropped silently and the fit went
  ahead (159 of the 160 rows on the QA fixture, with w = inf at 1995Q3). Such a weight is now refused before the
  missing-value rule, naming the weight variable, the count and the first date ("weight 'w' must be finite: 1
  selected observation(s) are infinite (the first, +inf, in 1995Q3)"). A zero weight still leaves its row out
  ("zero weight") and a missing weight is still dropped and counted; rows outside the sample are not looked at.
  `pymetrix.ols(y, X, weights=w)` on arrays, which dropped such rows the same way, refuses them too. From the
  weights QA sweep.
- **Repeated and contradictory restrictions in a Wald test give a result or a clear refusal, not a NumPy error.**
  `fit.wald("x = 0, 2*x = 0")` and `fit.wald("x = 0, x = 1")` raised `LinAlgError: Singular matrix`. Linear
  restrictions that repeat one another are now reduced to their independent directions, and the test has as many
  degrees of freedom as those: x = 0, 2*x = 0 gives the one-restriction test of x = 0 (chi-squared with 1 degree of
  freedom, matching statsmodels' t squared). Restrictions that contradict one another (x = 0, x = 1) are refused as
  inconsistent, and nonlinear restrictions whose Jacobian is rank deficient at the estimates are refused as
  dependent. Restricted least squares still refuses dependent restrictions, now saying whether they repeat one
  another ("linearly dependent") or contradict one another ("inconsistent") instead of "repeat or contradict". From
  the fragile-inference QA sweep.
- **A report on data read from the project's copy says so.** Reopened after its source file changed, a project
  computes from its saved copy and the load step says "Using the saved copy: the source file has changed since import
  ...", but the report the project wrote again on opening did not, so it looked as if it used the new file. The
  report now carries the same caution, first in its cautions block, whether written again on opening, exported in the
  reopened project or written by that project's script (its recorded `report.caution(...)`), for every result made
  from that data (a data load, or vintages imported from a file). From the release gates.
- **A result named like a pymetrix function no longer breaks the script.** Combine nowcasts with the result named
  `nowcast` wrote `nowcast = nowcast.combine(...)`: it ran in the session, but in the script the name was the result
  from then on, so a later `nowcast.combine(...)` failed. A step whose Python uses one of pymetrix's names that a
  result (made by the step, or already in the session) would hide now writes it in full, `pymetrix.nowcast.combine(...)`,
  and the script imports `pymetrix`. A result that would hide Python's own or NumPy's (`len`, `np`) is refused, naming
  the clash. From the release gates.
- **Make round refuses a forecast with no values, saying why.** An equation's forecast past the end of its regressors
  (`y ~ x` forecast where x has no data) is missing in every period, and Make round on it failed with an IndexError.
  The dialog's check and `ForecastRound.from_forecast` now refuse it, naming the forecast: every period is missing,
  because an equation's forecast is missing where its exogenous variables are. From the release gates.
- **A script that records a day from typed code runs.** `q = vintages.latest()` typed in the Code window is recorded
  as the call it makes, `vintages.as_of(datetime.datetime(2024, 11, 15, 0, 0))`, but the session's script (and File >
  Export > Script) did not import `datetime`, so it stopped there with a NameError. The script now imports `datetime`
  when a step uses it. From the release gates.
- **A nowcast backtest says what it was scored against.** Scored against each quarter's first release, a later release
  or the latest data, a real-time nowcast backtest gave the same summary, accuracy table and report: only a first or
  later release was recorded (`provenance.spec["outturn"]`), and nothing said it. The latest data are now recorded too
  ("the latest data (gdp in the quarterly data)"), and the summary and accuracy tables, so the report, say "Scored
  against: ...". Comparing or combining backtests scored against different outturns was and is refused. From the
  release gates.
- **Reopening a project says when a vintage file has changed.** An Import vintages (or Open result) step replays from
  the project's copy of the file, as Load data does; when the file on disk had changed since, Load data said "Using
  the saved copy: the source file has changed since import ..." but these steps said nothing, so a reopened nowcast
  looked as if it used the new releases. They now warn the same way and the step carries the caution; an unchanged
  or deleted file gives no notice. From the release gates.
- **Trend-cycle filters refuse an omitted period, as they refuse a blank one.** HP, Baxter-King,
  Christiano-Fitzgerald, Hamilton and the moving average refused a quarter left blank inside the sample but accepted
  the same quarter when its row was absent, filtering 2003Q2 and 2003Q4 as if adjacent. The periods are now checked on
  the calendar, entity by entity in a panel, and the message names the first missing period (blank or absent). The
  growth-cycle gap of the surveillance heatmap, which uses the same filters, is checked the same way. From the
  time-series QA sweep.
- **Text written to Excel stays text, never a formula.** A report table holding the label `=3+4` was stored as a
  formula (cell type `f`), so a recalculating workbook showed 7 in its place. Every Excel file pymetrix writes (report
  titles, headings, paragraphs, table labels, captions and notes; `Dataset.write("....xlsx")` and File > Export >
  Data; a result window's table export; a matrix's Export to Excel) now stores its strings as text, quote-prefixed
  where they start with `=`, `+`, `-` or `@` so editing the cell in Excel keeps it text. Numbers stay numeric cells
  and the held strings are unchanged. CSV exports write values exactly as held: a spreadsheet that opens a CSV may
  still read such a cell as a formula. From the outputs QA sweep.
- **A report's recorded script says the report's cautions.** Exporting a report on an out-of-date fit put "Caution:
  fit is out of date..." at its top, but the step's generated Python rebuilt the report without it. The step now
  records the cautions it says (`ExportReport.cautions`, worked out from the session each time it runs: results out
  of date, frozen or not computed, then what the results say about themselves, such as an optimiser that did not
  converge), and its code repeats them as `report.caution(...)`, so the script, a reopened project and the direct
  export write the same cautions, each once. From the outputs QA sweep.
- **A failed first Markdown save leaves no figures' folder behind.** When the final rename of a new report failed,
  `report_files/` with its figures was left beside no report. The save now removes the figures' folder it put in
  place when the report itself cannot be, and puts back an earlier report's figures on an overwrite. From the
  outputs QA sweep.
- **Backtests scored against different outturns are no longer mixed.** `Backtest.compare`, `encompasses`, `spa` and
  `combine_forecasts` paired the losses of backtests whose actuals differed (one against the first release, one
  against the latest data): with first-target actuals of 1 and 7 the comparison returned -14.5449517, and the
  combination took the first member's actual. They now check that the members' actuals agree on every common target
  (and that recorded outturn conventions match) and refuse otherwise, naming the first period and both values. A new
  `outturn=` argument (a dataset, a series by period, or a mapping of variable to series) gives the common outturn:
  every member's actuals, errors, losses and (for normal densities and probabilities) density scores are recomputed
  on it with the new `Backtest.with_outturn`, and the result records it (`details["outturn"]`, or the combination's
  provenance). Compare backtests... and Combine forecasts... have an Outturn dataset field.
- **Forecast-evaluation horizons are validated.** With five forecasts, `diebold_mariano` at horizon 0 or 7 returned
  finite statistics (t 1.262284, p 0.275427; t 0.325920, p 0.760823). The horizon must now be a whole number from 1
  to n - 1 (n the forecasts matched), and the error names both; the same check applies to Mincer-Zarnowitz,
  Clark-West, Giacomini-White and encompassing.
- **An ALFRED vintage in the address is the dataset's vintage.** `Dataset.read("fred://GDP?vintage=2024-08-15")`
  asked FRED for that vintage and stamped it on the series, but the dataset recorded the latest data; with the
  address's 2024-08-15 and `vintage="2024-09-15"`, the series used one date and the dataset advertised the other. The
  vintage is now resolved once, for the request, the series and the dataset's `meta.vintage`; two different dates are
  refused, naming both. The address, with its date, is what a replay reads again. From the connector QA sweep.
- **Conflicting SDMX observations are refused, not overwritten.** The same series and period given twice (M.US for
  2024-01 as 18 and as 97) kept the last silently. It is now refused, naming the series, the period, both values and
  their rows (or observations, in SDMX-ML); an equal repeat is kept once and noted in the variable's
  `extra["notes"]`. From the connector QA sweep.
- **An SDMX `name=` no longer merges several series into one column.** With a key for US and CA, `name="flow"` gave
  both series the one name and kept CA's values. `name=` now needs a single series (one per entity with `entity=`)
  and is refused otherwise; two series whose names would be the same after normalising (U-S and U_S both as `u_s`)
  are refused as well. From the connector QA sweep.
- **Ordered logit and probit predict with the default formula.** `Equation("r ~ x", family=OrderedLogit())` (and
  `OrderedProbit`, `OrderedCLogLog`) fitted, but `fit.predict(data)` multiplied a design with the implicit constant
  by the slopes alone and raised `ValueError`. The fit now keeps the design the model was estimated on (the cut
  points take the constant's place), so prediction on the estimation or new data, and margins, work with `r ~ x` as
  with `r ~ x - 1`; every category's probability matches statsmodels `OrderedModel` within 5e-5.
- **Panel codes written with leading zeros stay distinct.** A CSV or Excel column of codes such as `001`, `01` and
  `002` was read as the numbers 1, 1 and 2, in Load data's preview and in the load, which then refused the panel
  for a duplicate entity-period. A column of whole numbers in which any is written with leading zeros is now kept as
  text, as written (Excel cells stored as text included), the same way in the preview and the load, and the load's
  notes say so. Plain numeric codes, and numbers stored as numbers in Excel, stay numbers. From the data-input
  review of integrate/a25.
- **A CSV row with more fields than its header is refused.** pandas took the first field of such rows as row labels
  and shifted every column (`ignored,2024Q1,9,40` under `time,y,z` became time 2024Q1, y 9, z 40), and a trailing
  delimiter did the same. The file is now checked first, quote-aware, and refused naming the first such row, in the
  preview and the load.
- **A header that names a column twice is refused.** `t,gdp,gdp` loaded as `gdp` and `gdp.1`. It is now refused,
  naming the header and the columns, with how to fix it (rename one in the file, or read with `names=`).
- **A row with no date is refused.** A blank or unreadable value in the time column became an observation at no
  date (NaT), after the dated ones. `Dataset.from_frame`, and so every file read, now refuses it, naming the column
  and, for a CSV or Excel file, the row of the file.
- **Dates such as 03/04/2024 are no longer read month first without asking.** When every date in the time column
  reads both ways, the load is refused until the order is given: `dayfirst=True` or `False`, or a `date_format`
  (Load data: Date order, recorded as `dayfirst=` in the generated Python and the load's options). A column with a
  day above 12 settles the order, and the load's notes, and the preview, say which order was used and why, with the
  first dates so read.
- **An Excel formula with no saved result is reported.** A formula cell whose result the file does not store (a
  workbook written by a program rather than saved by a spreadsheet) was read as missing with no notice. It is still
  read as missing, since refusing would block such files, but a warning (`UncachedFormula`) names the sheet, cell and
  formula, the load's notes keep it, and the preview shows it.
- **Reopening a project says when a load used the saved copy of a changed file.** A load step replays the copy of
  the data saved in the project; when the file it was read from has since changed (its modification time, then its
  SHA-256), opening now warns "Using the saved copy: the source file has changed since import", also kept with the
  step in History. A file only touched gives no notice.
- **Swapping two dated values makes what used them out of date.** A dataset's fingerprint summed a hash of each
  value without its row, so swapping x's 2014Q1 and 2017Q2 values (or two entities' values for one year) left a fit
  and its forecast current, and a report exported the old coefficients without a caution. Each series' hash now
  binds every value to its date or entity key, in row order. Changing a series a result does not use, or adding
  one, still leaves it current. From the dependency sweep of 0.1.0a24.
- **Row conditions and active samples depend on the series they read.** A fit with Rows where `flag == 1`, or on a
  named active sample with that condition, stayed current when only `flag` changed, though its sample went from 68
  to 67 rows. The series a dialog's row condition reads are now among those the step uses, and an active sample
  counts as changed when the rows it selects change (not when a series in its condition changes without changing
  them). Setting a named sample as the active sample also no longer marks the sample, the dataset and every result
  computed after it out of date (Manual mode), or runs the two steps twice (Automatic mode): a named sample is a
  definition and does not depend on the dataset it was checked against. From the dependency sweep of 0.1.0a24.
- **A dialog step reads every object its call refers to.** Forecast backtest's real-time vintages
  (`2021Q4=vintage`) and Component bridge's component models were in the step's recorded call but not among what it
  read: editing the vintage, or fitting a component model again under its name, left the result current, and Clean
  up could drop the step that made an earlier version of the vintage. A step now reads what its fields name and what
  its call refers to, for every dialog. From the dependency sweep of 0.1.0a24.
- **Metadata that changes results makes them out of date; a label does not.** Changing a series' release lag (0 to
  40 days) left a Data as of result showing January's value, and turning a flow into a stock left a frequency
  conversion at the old sum. A series now counts as changed when its values, its observation flags or the metadata
  that can change a result (release lag, flow or stock, scale, prices, adjustment, base period, units, recipe) change;
  its label, description, source and retrieval time do not. From the dependency sweep of 0.1.0a24.
- **Check data and other whole-dataset results see a series added.** Check data kept reporting four series after a
  fifth was added. Steps that use a dataset whole (Check data, Data as of, Convert frequency, Ragged edge, and the
  `validate`, `describe`, `corr`, `cov`, `coverage`, `balance`, `freeze`, `fill_edge`, `realign`, `as_of` and
  `to_freq` calls given no series by name) are now out of date when a series is added; a fit of named series is not.
  From the dependency sweep of 0.1.0a24.
- **Recalculating one result recalculates what it depends on first.** Recalculate on a forecast whose fit was out of
  date ran the forecast again and again (four times) and left both out of date; it now recalculates the out-of-date
  results the forecast depends on, upstream first, then the forecast, each once. A frozen fit is the boundary: a
  forecast from it is recalculated with the frozen fit as it is, and no longer stays out of date because of the
  frozen fit's own warning. From the dependency sweep of 0.1.0a24.
- **Refreshing data in Automatic mode restores generated series before recalculating.** File > Refresh data
  recalculated what depended on the dataset as soon as the file was read again, before the series generated in it
  were made again, so a fit of `y ~ z` failed and the raw data were left without `z`. The reload and the steps that
  change the dataset in place are now one refresh, recalculated once at the end; if one of them fails, the dataset
  and what was computed from it stay as they were before the refresh, with the failed step in the history. From the
  dependency sweep of 0.1.0a24.
- **A project keeps the data each load step read.** A project kept one copy of each dataset by name, so after a file
  was loaded again under the same name (refreshed after a revision), reopening replayed a fit made before the second
  load on the revised data: its slope went from 0.590 to 0.925, frozen or not, without being marked out of date.
  Each load step's data is now saved with the project (once for each content, by SHA-256; the last load of each
  name is the dataset's own file, as before), and opening replays every step on the data it read, so the fit keeps
  its value and is out of date (or frozen with changed inputs), as it was when saved, even with the file gone.
  Projects saved before open as they did; earlier pymetrix versions open the new projects, using the last load of
  each name as before. Reopening a project and saving it again also no longer marks its load steps as dead ends,
  which made the copy saved that way fail to open ("no dataset named 'data'"). From the dependency sweep of 0.1.0a24.
- **A project keeps every file its steps read, not only data and model files.** Release calendar from a table read
  its CSV file again each time a project was opened, so changing the file after saving changed the project's
  historical information set: a figure withheld at a February 1 cutoff appeared once the file gave an earlier
  release date. The calendar's table is now kept with the step as read (as model files are, by version), and so are
  the other files a step reads: a FRED-MD file's transformation codes (Apply transformation codes), an aggregation
  matrix's table (Temporal disaggregation, CSV, Excel or Parquet), FRB/US XML files and EViews programs and
  state-space objects read by path. Opening the project uses the copy when the file has changed, been deleted or
  moved (a changed file is named); File > Refresh data... (`session.refresh(name)`) reads it again. A calendar can
  instead be **kept linked to the file** (Advanced): the project then records the file's SHA-256 and refuses to open
  (`LinkedFileChanged`) if the file is missing or differs, until it is restored or read as it is now
  (`load_project(path, changed_data="read")`).
- **Scripts import every function they call.** A step made by a function `from pymetrix import *` does not give
  wrote a script that stopped with a `NameError`: all 27 Finance functions (`risk_contributions`, `yield_curve`,
  `value_at_risk`...), found lazily through `pymetrix` but not star-imported, and the core `normalise`
  (`pymetrix.heatmap`). The script now imports each from where the call was registered (`from pymetrix_finance
  import risk_contributions`); a function whose name is already pymetrix's, or another registered function's, is
  written with its module (`import pymetrix_finance`; `pymetrix_finance.returns(...)`), so equal names never shadow
  each other.
- **Nested tuple keys in generated Python.** A key holding a tuple inside a tuple (`{(('a', 'b'), 1): 2}`) or a
  frozenset was written with a list or set inside, which Python cannot hash; keys are now written hashable all the
  way down.
- **A script names the files it reads and stops if one has changed.** A project's `session.py` and File > Export
  script read the current data and model files while the project uses the copies it keeps, so the two disagreed
  after a file changed (an edited CSV read 101 where the project kept 1; a Dynare parameter 0.85 where it kept
  0.70). The script now lists its input files at its top with their SHA-256 as read and checks them before its first
  step (`check_inputs`), stopping with a message naming each file that is missing or has changed;
  `check_inputs(..., check=False)` or `PYMETRIX_SKIP_INPUT_CHECK=1` runs it on the files as they are. **File →
  Export → Script with its inputs…** (`pymetrix.commands.export_script(session, folder)`) writes the script into a
  folder with the inputs as the project keeps them (each dataset as read, as Parquet; each model file and table as
  its step read it, keeping a Dynare file's `@#include` layout; saved results), and the script reads those copies.
  Data loads record the file's SHA-256 in the dataset's vintage request.
- **A forecast round keeps the time it was made.** Opening a project, or running its script, made the round again
  with the time of the replay. Make forecast round now records the time with the step (`made=`, a new argument of
  `ForecastRound.from_forecast`), so the reopened round, the script's and a store's copy all carry the original time.
- **Dynare deterministic shocks are kept.** A shocks block's `periods` and `values` (`var e; periods 1:2; values 1;`)
  were dropped without a word, while the perfect-foresight commands were listed. They are now kept as
  `shock_schedule` (`{"e": {1: 1.0, 2: 1.0}}`, periods numbered as Dynare's from 1; ranges, lists, parameters,
  `(expressions)` and vectors `[...]`). `scenario(start)` gives them as a `Scenario` setting each shock's path, and
  `perfect_foresight()` runs `perfect_foresight_setup` and `perfect_foresight_solver` on them from the file's initial
  values: x = 0.7 x(-1) + e gives 1, 1.7, 1.19, 0.833, and the zero-lower-bound example file matches Dynare 6.0's
  recorded perfect-foresight paths, with and without the floor, to 1e-9. `varexo_det` variables are read as
  exogenous. What cannot be carried over (`mshocks`, `endval`, `learnt_in`, a clause that cannot be read) is listed in
  `import_notes`, clause by clause and naming the shock: the model's Commands tab says "Not imported: ...", the import
  step's History record keeps it and Problems lists it. The model's window gains a **Shock schedule** tab.
- **An optimiser that did not converge is said so everywhere.** A state-space fit stopped by its iteration limit
  recorded `stats["converged"] = 0` and a provenance message, but `provenance.converged` was None, its step was a
  plain success, Problems said "No problems" and the report showed "converged: 0.0000". `Provenance.converged` is
  now True or False whenever an optimiser ran, and None when nothing was optimised (every parameter fixed, values
  given to `filter`, a closed form). One mechanism (`metadata.result_cautions`) puts "Optimizer did not converge.
  Treat estimates and inference as provisional." on any result whose provenance says False: in the notes of its
  summary, on its step's History record (`cautions`, as "name: ..."), in Problems (by result), and at the top of an
  exported report; the "Used results that are not up to date" message after a dialog step is not shown for it. The
  state-space fit, maximum-likelihood factor analysis and the Markov-switching VAR (EM settled, or its polish
  converged) now record it; ARIMA, ETS, Markov switching, GARCH, arch, ML, robust regression, DSGE estimation and the
  dynamic factor model already did and now show it the same way.
- **Cancel stops parallel work.** With more than one worker, Cancel was not checked while processes were started or
  awaited: a parallel nowcast backtest started all its segments, recorded a successful step and replaced the previous
  result. The process scheduler (`pymetrix._processes`) now checks Cancel before starting each process and while
  waiting, starts nothing more once it is pressed, and stops and reaps the processes still running and closes their
  logs however the wait ends (Cancel, a failed job, an exception from the progress callback). Every parallel path
  uses it: nowcast backtests (now reporting progress per segment), bootstrap draws, Metropolis-Hastings and NUTS
  chains, SMC, estimation starts, stochastic simulation, Monte Carlo replications, specification grids and parameter
  sweeps and scenario lists (which ran in a `ProcessPoolExecutor` that ignored Cancel and now run through the same
  scheduler, falling back to one process when the job cannot be sent). The previous result and History are kept,
  and a retry with two workers gives the serial result.
- **A late Cancel no longer commits the result.** Cancel pressed during a backtest's last forecast origin let the
  step finish, record a success and replace the result. The session now checks once more after a step that reports
  progress has run and before its results are published (put in place, versions raised, History recorded): if Cancel
  was pressed after its last report, the objects are put back as they were and the step stops. A step that never
  reports finishes and is recorded as before ("Finished before stopping"). Forecast and nowcast backtests also check
  after their last origin or segment.
- **Whole-number dialog fields return numbers.** Five fields were declared with a widget kind no form builds
  ("spin"), so they showed as text boxes and returned text. **Season length** in Theta method, Seasonal ARIMA and
  STL forecasting returned `'0'`: Theta's backend refused it and SARIMA and STL read it as an explicit zero period.
  It is now a spin box whose lowest value reads **Automatic (from the data's frequency)** and gives `period=0`, the
  Python default (4 for quarterly data, 12 for monthly); 1 and other values that are not a season are refused.
  **Most search paths** in General to specific (GETS) returned `'0'`, which the API refuses (`max_paths` is at least
  1); its **Automatic (one per insignificant term)** now gives `max_paths=None`, the API's default, and an explicit
  limit is passed as it is. **Blocks** in Indicator saturation is a spin box too (it was converted before the call,
  so its results do not change). The kind is fixed at its source (`pymetrix.forms` reads "spin" as "number") and a
  test builds every registered dialog and checks that no whole-number field returns text. Steps saved with the text
  replay as the numbers (`'12'` as 12, `'0'` as automatic); a saved GETS step with 0 paths, which could only have
  meant automatic, replays as automatic (the step's schema is now 2). From the desktop-dialog audit of 0.1.0a24.
- **Reports are written safely too.** `Report.save` (HTML, Excel, Word and Markdown, and Export report in the app)
  wrote the file in place, so a save that failed part way (a figure that could not be drawn, a full disk) left a
  broken report where an earlier one had been. The report is now written in full beside it first, and a Markdown
  report's figures folder is replaced together with it, so a failed save leaves the earlier report as it was.
- **Code completion with a read-only cache folder.** Where Jedi's cache folder (`~/.cache/jedi`) could not be
  written (a locked-down home folder, a sandbox), every completion, signature and Help-on-name request failed, which
  the Code and Immediate windows showed as no completions at all. The editor now checks the folder once and uses a
  temporary one for the session when it cannot be written.
- **A failed save leaves the last good copy.** A project resave that failed part way (writing an embedded dataset,
  say) had already replaced the `.pymx`, which then no longer opened; the archive is now written to a temporary file
  beside it, which replaces the project only when complete. Saved results (`.pymxr`) are written the same way.
- **A failed forecast-round update leaves the round as it was.** `ForecastStore.save` wrote a round's paths before its
  record: when the record failed, the round reopened with the new numbers under the old notes. Both are now written
  in full before either replaces the round's files, and the record names the paths file it goes with (its SHA-256), so
  a round left half-replaced is reported when read. Rounds saved before load as they did.
- **Round names that share a file.** "Forecast March" and "Forecast_March" are saved under the same file name: saving
  one reported success without saving it, and with `overwrite=True` replaced the other. A name whose file holds
  another round is now refused, overwrite or not, and loading checks the name.
- **A forecast store tells a round for other periods apart.** Saving a round under a name already in the store,
  with the same values but its periods moved on (a year later, say), was taken for the same round: the save
  succeeded and kept the old dates. The periods, the paths before judgement and the round's source are now compared
  too, so such a round needs `overwrite=True`; saving the same round again is still accepted.
- **A forecast round added to a report keeps the reasons for its judgement.** Add result to report, and
  `Report.add(round)` without `sections`, gave a round's paths and graph only: an HTML export mentioned two
  adjustments but not the reason shown in its Judgement tab ("port strike"). A round now adds its paths and graph
  with its judgement and conditions, when it has them (`views.report_defaults` names what a result adds). Its
  window's corner button reads Add forecast round with judgement, and the Report panel names the sections
  ("forecast_round (paths, graph and judgement)") rather than "summary and graph".
- **A VAR's or VECM's forecast says what its intervals are.** A VECM forecast's table and graph showed lower and
  upper bounds without their coverage or that they reflect the shocks only, and it had no `{var}_se` columns,
  which the Forecast command's help promised. It has them now (the width of statsmodels' interval over 2z), and a
  forecast's Data table and graph start "80% prediction intervals · shock uncertainty only" (a Bayesian VAR's:
  "shock and parameter uncertainty"). The coverage is recorded in a forecast's provenance also when left at its
  default.
- **A Bayesian VAR's conditional forecast from one draw.** With every variable fixed by exact conditions and
  `draws=1`, it gave the paths with NaN standard errors and a degrees-of-freedom warning. Values fixed by exact
  conditions now have a standard error of zero from any number of draws; where one draw leaves values free, it
  cannot measure their uncertainty, so it stops and asks for at least 2 draws, as a posterior forecast already did
  (a Bayesian VAR's `forecast(draws=1)` and a classical VAR's simulated or bootstrapped conditional forecast too).
- **Correlograms refuse a gap inside the series.** A series' correlogram (`Dataset.correlogram`, the Correlogram
  view) dropped blanks and paired each value with the one k rows before, and a residual correlogram did the same
  with the rows of the fit: a blank or a missing period inside the series put values side by side that were not k
  periods apart, at any frequency. A gap inside the series is now refused, naming the periods; missing values before
  the first observation and after the last are fine.
- **Two imports of one model file replay as each was read.** A project kept one copy of each model file by path, so
  importing the same Dynare or IRIS file twice, edited in between (phi from 1.5 to 1.8), saved only the second
  version, and reopening gave both models phi = 1.8. Each step now records the versions it read (by SHA-256, each
  kept once), and opening or recomputing a step reads those; projects saved before open as they did.
- **A command whose write-back fails publishes nothing.** Reconcile with "replace the components", and temporal
  disaggregation adding its series to the data, published their result before writing to the data: when the data
  refused the new values (a log seasonal adjustment built on a component made negative), the command failed and kept
  the data but left a new result in the workspace, or replaced an earlier one. The result and the data are now
  published together, or neither is.
- **Yield curves keep each series with its maturity** (`pymetrix-finance`). The Yield curve and Dynamic
  Nelson-Siegel dialogs took the yields as a tick list and the maturities as text, paired by position. Reopening a
  saved step listed the ticked series in the dataset's order and left the maturities as typed, so with the yields
  saved longest first, accepting the form unchanged paired each series with another's maturity: in the audit's
  six-maturity Svensson fixture the second decay went from 0.1800 to 0.1430. **Series / Maturity in years** is now a
  table with a row per yield (Add row, Remove row, Move up, Move down), and moving a row moves its maturity with it.
  A step saved with the two lists is paired in the order it was saved, never re-sorted, and replays as it ran; opening
  and accepting it without edits gives the same call and fit.
- **Dialogs keep the order of picks whose order matters.** A tick list gave its picks in the dataset's order, so
  reopening a step re-sorted an order chosen on purpose, and a new step could only take the dataset's: a VAR's
  recursive (Cholesky) ordering "y, i, c" came back "c, i, y", changing the responses, and Risk contributions'
  assets drifted from their weights. These lists now keep the order saved, or the order ticked, with the ticked
  entries first and **Move up** and **Move down** to change it: the series of VAR, panel VAR, TVP-VAR, VAR with
  stochastic volatility, Markov-switching, quantile, threshold VAR and VARMA, FAVAR's observed variables, VECM and
  Johansen (the normalisation of the cointegrating vectors), Plot's series (x first for a scatter plot), Export
  report's results, Matrix from series' columns, the surveillance heatmap's rows, Index numbers' values, prices and
  quantities (paired by position), Shift-share IV's shares (paired with the shocks), Pivot table's rows and columns,
  Aggregate's grouping, and in `pymetrix-finance` Risk contributions' and Black-Litterman's assets (paired with the
  weights). Opening and accepting any of them without edits gives the same order. Fields that declare it use
  `Widget(..., ordered=True)`. The impulse-response, variance
  decomposition and historical decomposition dialogs' Cholesky orderings were already typed, in order.
- **Conditional forecast: switching the bootstrap off, or conditions on the shocks only.** With Bootstrap set back
  to none after a block length had been typed, the hidden length still failed the check ("choose a Bootstrap kind,
  or leave the Bootstrap group at its defaults") though the call had no bootstrap; settings of a kind not chosen are
  now ignored, in the dialog and in the command. A forecast with conditions on the shocks alone, which the API runs,
  was refused ("give at least one condition"); a condition on the variables, on the shocks, or both, is accepted.
- **Forecast: Coefficients with a VAR.** The Coefficients box stayed enabled when a VAR was chosen, and changing it
  failed the check ("FittedVAR forecasts take no coefficients"). It is now hidden for a VAR (see App and dialogs).

## 0.1.0a24: forecasting and policy tools, fiscal and price statistics, and a documentation site (5 December 2026)

The main additions, each detailed in its section below:

- **Forecasting and policy analysis:** the quarterly projection model (QPM) of Berg, Karam and Laxton for a small
  open economy; fan charts with a balance of risks (the Bank of England's two-piece normal); the Federal Reserve's
  policy-rule benchmarks; business-cycle dating (Bry-Boschan, Harding-Pagan) with concordance; early-warning signals
  and ROC analysis, in and out of sample; GDPNow-style component bridges and the news flow of a tracked nowcast.
- **Fiscal analysis, in a new plugin, `pymetrix-fiscal`:** a deterministic debt sustainability analysis (debt
  dynamics, both decompositions, gross financing needs, the IMF Debt Dynamics Tool's stress tests) and cyclically
  adjusted and structural balances (IMF, OECD and EU methods). Not yet on PyPI.
- **Price and national-accounts statistics:** rebasing, splicing, deflating; Laspeyres, Paasche, Fisher, Tornqvist,
  Lowe and Young indices; chain-linking (annual overlap, one-period overlap, over the year; fiscal years); contributions
  to growth, period on period and on a year before; checked against the IMF QNA Manual and the CPI Manual.
- **Provenance on every result type** but `Results`, with a Provenance tab.
- **Plugins:** `pymetrix[all]` installs the published plugins; extension API 1.13; plugins use only the public API;
  a new `pymetrix-r` plugin (R scripts into pymetrix); heterogeneous-agent models, phase 2.
- **Faster start-up:** `import pymetrix` about 0.4-0.5 s faster, the finance plugin about 0.3 s faster.
- **Documentation:** docs.pymetrix.org, with API pages by area, an Analytical tools matrix, How do I walkthroughs in
  the app, a validation register, and long lists made into tables.

**Results that change:** annual-overlap contributions in the first quarter (or month) of a year now follow the QNA
Manual's equation (30), moving by up to about 0.1 percentage point; and a VECM summary's cointegrating-vector
standard errors at rank 2 or more are now right. An independent QA review found estimators and steps that gave wrong
numbers, now fixed: staggered and single-date DiD, the other treatment estimators, a VECM's automatic rank, yield
curves and the finance plugin's other estimators ignored the active sample; Sun and Abraham's window changed the
estimates; dynamic Nelson-Siegel closed up months without quotes; seasonal adjustment accepted an omitted month;
historical snapshots leaked later releases into kept-up-to-date series (the nowcasting how-to's 2025Q1 nowcast moves
from 8.19 to 8.52); reconciliation accepted a contradictory locked benchmark and blanked quarters it skipped, and temporal
disaggregation blanked periods it did not fit; unit-root and cointegration tests on a dataset, and the TVP-VAR,
ignored its active sample; and a forecast store kept a round's old note when a revised one was saved.
Projects now also keep the Dynare and IRIS files they import. See Changed results.

### Changed results

- **Staggered difference-in-differences uses the active sample.** `staggered_did` (Callaway and Sant'Anna, Sun and
  Abraham) and `bacon_decomposition` built their panel from every row of the dataset, so a sample set with
  `with_sample` was ignored: on a panel with the sample ending in 2007 the overall ATT was 5.625, with effects from
  2008-2009 included and the provenance saying 2009, against 1.8125 from the panel trimmed to 2007. They now use the
  sample's rows, as if the panel had been trimmed (cohorts, base periods and first-period controls found within it),
  and record those rows in the provenance. Units already treated in the sample's first period have no pre-treatment
  period there: `staggered_did` leaves them out (as R's `did` does), counts them in `StaggeredDiD.already_treated`
  (a new last field), the summary and the provenance, where it used to refuse; `bacon_decomposition` still refuses.
- **Single-date DiD: the group means and the trend chart describe the regression's rows.** `did` fitted on the
  active sample but drew its group means and chart from every row: fitted through 2007, the treated post-adoption mean
  was 9.582 (to 2009) instead of 6.905, and the chart ran to 2009. Both now use the regression's rows. The table is
  titled **Unadjusted group means**, and the note that the estimate is their difference in differences appears only
  for a balanced, single-date fit without controls (`DiD.two_by_two`, a new last field); otherwise a note says the
  means are descriptive. The estimate and its standard error are unchanged.
- **More treatment estimators use the active sample.** `rdd`, `treatment_effect`, `synthetic_control`,
  `synthetic_did` and `interactive_fe` also took every row of the dataset, ignoring a sample set with
  `with_sample`; they now use the sample's rows, the same as trimming the data (and record them in the provenance).
  `event_study` fitted on the sample but dated adoption from every row, so units first treated after the sample
  ended got lead indicators; they are now comparison units, as in the trimmed panel.
- **A VECM's automatic rank is tested on the rows it is fitted to.** With `rank="trace"` or `"maxeig"`, the Johansen
  tests ran on every row where the endogenous series were observed, while the model was fitted only where its
  exogenous terms were too: with a control observed from 1982Q3, the trace test used 1890Q3-2012Q2 (rank-zero
  statistic 20.75, rank 1) and the model 1983Q1-2012Q2, where the same test gives 10.06 and rank 0. The tests now
  use the model's rows and presample (`VECM.johansen` too), so such a fit stops with the rank-zero guidance, naming
  the rows tested. The fit's provenance records the rank selection (test, level, rank, test sample, observations,
  presample) and its summary says which test chose the rank on which rows. The Johansen test does not model `exog`,
  `exog_coint` or seasonal dummies; when the model has them, the test's notes, the provenance and the summary say so.
  The module-level `johansen(data, variables)` is unchanged.
- **Finance plugin: yield curves use the active sample.** `yield_curve` and `dynamic_nelson_siegel` took every row
  of the dataset, so a sample set with `with_sample` was ignored: with the sample ending December 2020 the static
  fit used yields to June 2022 and forecast from July 2022 (a first 10-year forecast of 7.34% after a three-point
  rise in yields only after the cutoff, against 4.22% from the trimmed data), and the dynamic model was estimated on
  the later months too. Both now fit the sample's rows, the same as trimming the data, and forecast from its end.
- **Finance plugin: the other estimators use the active sample too.** `optimize_portfolio`, `risk_contributions`,
  `performance`, `factor_model`, `backtest_strategy`, `mgarch`, `copula` (and `compare_copulas`, `tv_copula`,
  `dcc_copula` and `vine_copula`, which share its data preparation) and `merton` took every row of the dataset, ignoring a sample set with
  `with_sample`; they now use the sample's rows, the same as trimming the data.
- **Tests on a dataset use its active sample.** The 20 unit-root and cointegration tests run on a dataset (`data.test(...)`,
  `run_test(data, ...)`, the Run test dialog: ADF, KPSS, DF-GLS, ERS, Ng-Perron, Phillips-Perron, Perron's and
  Zivot-Andrews' break tests, the variance ratio, Engle-Granger, Phillips-Ouliaris and the nine panel tests) took
  every row, while the result's provenance recorded the sample: on a series stationary to 2009 and trending after it,
  with the sample 2000Q1-2009Q4, ADF gave 3.13 (p = 1.00, a unit root) from all 80 quarters, labelled 2000Q1-2009Q4,
  against -3.51 (p = 0.008) from the sample's 40. They now use the sample's rows, the same as trimming the data (lags
  within them). `TVPVAR.fit` took every row too and now does the same (the training periods are the sample's first).
  Without a sample nothing changes. `tests/test_dataset_tests_sample.py` checks each against the trimmed data.
- **`provenance` on 32 more result types, with a Provenance tab.** The eleven core `Fitted*` types that lacked it
  (`FittedBVARSV`, `FittedMSVAR`, `FittedTVPVAR`, `FittedFAVAR`, `FittedPanelVAR`, `FittedQuantileVAR`,
  `FittedVARMA`, `FittedThresholdVAR`, `FittedSmoothTransitionAR`, `FittedSmoothLocalProjection`, `FittedARFIMA`),
  the finance plugin's eight (`FittedCopula`, `FittedDCCCopula`, `FittedDNS`, `FittedHAR`, `FittedMGARCH`,
  `FittedTVCopula`, `FittedVine`, `FittedVolSurface`) and the treatment results (`DiD`, `EventStudy`, `RDD`,
  `SyntheticControl`, `SyntheticDiD`, `StaggeredDiD`, `TreatmentEffect`, `BaconDecomposition`) record the data's
  vintages, the sample and the rows used, the method, a fingerprint of the data, the seed and whether an optimiser
  converged, as `FittedVAR` does. The band results `GeneralisedIRF`, `ProxySVAR`, `PanelDecomposition`,
  `NowcastDensity` and `QuantileNowcast` carry their model's provenance with the band's or density's method (and the
  draws' seed). Each is a new last field (`None` in results saved before); the numbers are unchanged.
  `Provenance.from_data(...)` makes one for a plugin's estimator, and `Provenance.table()` is the standard tab.
- **`provenance` on the other 55 result types, with a Provenance tab: every result type but `Results` has one.**
  Estimates from data record the data's vintages, the sample and the rows used (and the presample), the method, a
  fingerprint, the seed and convergence, as the others do: `CointegratingRegression`, `KernelDensity`,
  `KernelRegression`, `PartiallyLinear`, `SemiparametricGARCH`, `Spectrum`, `CrossSpectrum`, `PanelMeanGroup`,
  `PooledMeanGroup`, `SeriesModel` (INAR, Poisson autoregression, ACD, ACH, diffusions, bilinear, GARCH-in-mean),
  `SpatialModel` (with the weights' fingerprint), `SimulationEstimate` (the fixed draws' seed), `GrowthAtRisk`,
  `KMeansChoice`. Tests and checks: `StructuralBreaks` (the equation's, with the break search), `Validation` (the
  data checked), `RevisionAnalysis` (the vintages' source, dates and fingerprint) and `SpecificationResults` (the base
  specification's, with the grid). Results derived from an estimate carry its provenance with their own method:
  `Decomposition` (historical decompositions of VARs, BVAR-SV, MS-VAR and proxy SVARs, shock decompositions,
  OccBin and regime decompositions, data contributions; with the bands' seed or bootstrap report),
  `StructuralEstimate`, `HeteroskedasticitySVAR`, `Identification`, `ConformalIntervals`, `ShapValues` (the
  background sample's seed), `News`, `DurationCurves`, `OptimalControl`, `ScenarioSet` and `ForecastRound` (the
  forecast's, else its data's; judgement in the method). Results of a model alone (`LinearSolution`,
  `SecondOrderSolution`, `ThirdOrderSolution`, `SteadyState`, `Moments`, `OccBinPath`, `OccBinFilter` on data,
  `OptimalPolicy`, `OSRResult`, `Calibration`, `ModelCheck`, `StabilityMapping`, `SweepResult`) record the model's
  equations and parameter values and the method, without a sample; a solution's and a steady state's is worked out
  when first asked for (they are made at every trial value of an estimation, so it is not stored). The finance
  plugin's twelve others (`AbnormalReturns`, `CDSCurve`, `FactorModel`, `MertonModel`, `OptionValuation`,
  `Performance`, `Portfolio`, `RiskContributions`, `RiskForecast`, `StrategyBacktest`, `VolatilitySmile`,
  `YieldCurve`) record theirs through `Provenance.from_data`, or the new `Provenance.from_inputs` for results made
  from numbers given directly (an option's value, a CDS curve; also `MinimumDistance`), whose Provenance tab lists
  the inputs instead of a sample. Each is a new last field (`None` in results saved before), but for the three
  solutions and the steady state, where it is a property; no default changes,
  no random draws are taken for it, and the numbers are unchanged. `Results`, a collection whose members each have
  their own, stays without.
- **`params` on `FittedVECM` and `FittedQuantileVAR`**, replacing the stubs. A VECM's is a `PointEstimate` with its
  covariance, equation by equation: the adjustment to each relation (`"da: ce1"`), the short run (`"da: db[-1]"`)
  and the deterministic terms (`"da: const"`), with statsmodels' covariance (the summary's standard errors), then
  the cointegrating vectors' free elements (`"ce1: c"`) with Lütkepohl's (2005, p. 297). A quantile VAR's is each
  equation as estimated (`"b: const"`, `"b: a"`, `"b: a[-1]"`), without a covariance (none is estimated).
- **A VECM summary's standard errors for the cointegrating vectors at rank 2 or more.** The summary showed
  statsmodels' `stderr_beta`, which computes the diagonal of Lütkepohl's (2005, p. 297) covariance row by row but
  reshapes it column by column, so above rank 1 each relation's standard errors were another cell's (and could be a
  deterministic term's). The summary now shows `params`' standard errors, checked against the formula by hand.
  Coefficients, alpha's standard errors and every result at rank 1 are unchanged.
- **Annual-overlap contributions to growth in the first quarter (or month) of a year follow the QNA Manual's
  equation (30).** `contributions_to_growth(method="annual-overlap")` (and `with_contributions`, and the Index numbers
  dialog) split the change across the year boundary as the change from the fourth quarter to the previous year's
  average at the prices of the year before plus the change from that average to the first quarter, which adds up but
  is not the Manual's split, though the docs said it was. They now use the IMF QNA Manual 2017's equation (30)
  (chapter 8, paragraph 8.87): the change weighted by the component's annual chain deflator relative to the total's,
  plus an adjustment for the change in that relative deflator between the two years before, the same form as its
  equation (31) for year-on-year contributions. First-quarter contributions move by up to about 0.1 percentage point
  per component (on the Manual's Example 8.9, 2013q1's A from 2.09 to 2.08, as printed); they still add up to the
  total's growth exactly, and the total, the other quarters, the year after the first and annual data are unchanged.
  Checked against Example 8.9 (`tests/test_qna_manual_examples.py`) and the equations by hand.
- **Sun and Abraham's event study: the window only limits the event times shown, and the comparison group is the
  one used.** `staggered_did(method="sun_abraham", window=(first, last))` (and the Staggered DiD dialog's earliest and
  latest periods shown) dropped the cohort-by-event-time indicators outside the window before estimating, so the
  periods left out were pooled into the reference period and every estimate changed: on a noise-free panel with a
  known effect of 1 at adoption, the window -2 to 2 gave -3.375 at adoption, -3.4 two periods before it and an
  overall ATT of -2.2 instead of 1, 0 and 5.625. The regression now always uses every indicator the data support, and
  the window is applied to the event table and graph afterwards, as it already was for Callaway and Sant'Anna's;
  the cohorts' effects and the overall ATT no longer depend on it, and the provenance says it is display only.
  Results with a window change; those without are unchanged. Sun and Abraham's estimator also accepted
  `control="notyet"`, recorded it, and compared with the never-treated units (or, with none, the last-treated
  cohort) all the same. It now refuses `control="notyet"` with a message pointing to Callaway and Sant'Anna's, and
  the result's `control` and its provenance record the group used: `"never"` or `"last"`. The dialog shows the
  comparison only for Callaway and Sant'Anna's, and a saved Sun and Abraham step with "not yet treated" replays as
  before (the setting is not passed on). `tests/test_staggered.py` checks both on the QA fixture.
- **Dynamic Nelson-Siegel keeps months without any quote.** `dynamic_nelson_siegel` (finance plugin) dropped the
  periods where every yield was missing, so the Kalman filter stepped from the month before a gap to the month after
  it as if they were adjacent: on a 150-month panel with three blank months, the model had 147 periods and, at the
  fitted parameters, a log likelihood of 1637.86136 (statsmodels on the compressed timeline) instead of 1640.11228
  (statsmodels on the calendar with the blank months as missing rows). The model now runs on the calendar from the
  first quote to the last, at the data's frequency (blank rows and rows absent from the data alike); a month with no
  quote carries the factors forward by the VAR(1) without a measurement update. `factors`, `filtered`, `yields` and
  `fitted()` have a row for every calendar period; the new `observed` (True where there is at least one quote) and
  `gaps` tell them apart, and the summary and provenance count both. Estimates on data with such gaps change (on
  that panel the log likelihood at the new maximum is 1640.28623, matching statsmodels on the calendar); data
  without them give the same results as before.
- **A month (or quarter) with no row is a gap for seasonal adjustment.** A missing value inside the sample was
  refused, but a month omitted altogether was not: STL and classical decomposition treated the months either side of
  it as consecutive, shifting every later season by one. On a monthly series with November 2015 omitted, the adjusted
  level was off by up to 5.9% (robust STL; 2.4% without robustness) in November 2016. Both are now refused, within
  each entity, between the first and last observation: "Sales is missing November 2015. Seasonal adjustment requires
  consecutive monthly observations." Series that adjusted before without an error are unchanged.
- **Historical snapshots recompute kept-up-to-date series from what was known.** `as_of` (Estimate → Mixed frequency →
  Data as known on a day…) removed later values from every series, but a seasonal adjustment, filter or other derived series kept
  up to date kept the values computed from the full data, so later releases leaked into earlier adjusted values:
  with the cut-off at 31 December 2018 and only later Decembers changed, December 2018's adjusted value was 126.61
  instead of 153.42, the value from adjusting the data known on the day (non-robust STL, checked against statsmodels).
  A growth rate derived from a series with a publication lag leaked the same way, as a derived series has no lag
  of its own: in the nowcasting how-to, the 15 February 2025 data had January's industrial production growth
  (`gip = 1200*dlog(ip)`) although January's production came out in March. Its nowcast for 2025Q1 moves from 8.19
  (standard error 3.01) to 8.52 (3.08), the news to April from -4.34 to -4.76, growth at risk from 4.64 to 4.59
  and the bottom-up nowcast from 7.14 to 7.06; the guide's figures are updated.
  Such series are now recomputed from the masked inputs; one that cannot be computed from them (too short a sample)
  is left empty, with the reason in its variable's `extra["as_of"]`. A frozen adjusted series cannot be recomputed:
  apply the as-of date to the raw data before adjusting, or use the historical vintage that was published.
- **Reconciliation refuses a locked component that misses its own benchmark.** A fixed component was left out of the
  low-frequency constraints and of the headline check, so a contradictory benchmark (government spending's 2021
  quarters summing to 121.8 against an annual 129.8) returned successfully, its summary claiming every low-frequency
  value met to within 1e-13. `reconcile` now checks each fixed component against every benchmark its sample covers
  before solving ("Government spending in 2021 is locked. Its quarters sum to 121.8, but the annual benchmark is
  129.8."), and `Reconciliation.check` includes the fixed components.
- **Reconcile components no longer blanks the quarters it skipped.** With the total missing in a quarter at the end of
  the data, the sample stopped before it, and Replace the components in the data then set the adjustable components
  of that quarter to missing (consumption 164.8 and investment 43.5 in 2023Q4 of the how-to's data). The command,
  its script line (`….combine_first(data['cons'])`) and saved projects now replace the reconciled quarters only, and
  the summary (and provenance warnings) say what was left out: "2023Q4 skipped because gdp is missing. The 2023
  annual benchmarks were not applied."
- **Temporal disaggregation writes back only the periods it fitted.** With "add the series to the high-frequency data"
  (the dialog's default) the whole column was replaced, so periods the fit did not cover lost their values: with the
  indicator missing in the first and last quarter (the fit covering 2020Q1-2022Q4), an existing `y` of 123 in 2019Q4
  and 2023Q1 became missing. The command, its script line (`data.with_series(within=(first, last), y=...)`) and saved
  projects now assign the fitted periods only; a new series is missing outside them, as before.
- **A forecast store no longer keeps a stale round.** `ForecastStore.save` accepted a round under a name already
  stored if its paths, judgement and data end matched, and then kept the stored record: a round whose note (or
  conditions) had been revised returned success, and reloading gave the old note. Notes and conditions are now
  compared too, so a revised round needs `overwrite=True`; saving the same round again (a project's replay) is still
  accepted, whenever it was made.

### Nowcasting

- **Component bridges, GDPNow style (`ComponentBridge`, `FittedComponentBridge`, `ComponentNowcast`).** An aggregate
  such as GDP nowcast bottom up: each component's growth by its own model (bridge, MIDAS, dynamic factor, quantile
  bridge or targeted predictors, each exactly as fitted alone), aggregated by the previous quarter's nominal shares or
  by the BEA's chained (Fisher) contributions to growth, with deflators if given; the contributions add up to the
  aggregate exactly, and a quarter whose previous levels are not out has them rolled forward by the nowcasts. The
  band combines the components' densities with the correlation of their errors (estimated from the models'
  residuals or a backtest, or assumed). `nowcast_components` gives each component's nowcast, share, contribution and
  standard error, a summary and a contributions bar figure. `nowcast_backtest` takes a component bridge and scores
  each component too (`component_scores`, `component_errors`); `nowcast_tracking` splits each day's change by
  component and, within each, by release (a factor model's news by figure), revisions, re-estimation and shares
  (`NowcastTracking.within`), the parts adding up to the change. In the app: Estimate → Mixed frequency → Component
  bridge (GDPNow style)… and Component nowcast…, with Next steps to the backtest and tracking; a help topic and a
  bottom-up section on the Nowcast GDP page.
- **Real-time fields on the backtest and tracking dialogs.** Nowcast backtest by release day… and Track a nowcast…
  take, under Advanced, a Release calendar (`calendar=`) and Weekly data (`weekly=`); the backtest also takes
  Vintages, one table per series (`vintages=`), and Score against: the latest data, the first release or a chosen
  release (`outturn=`), refused without vintages. Each argument is written only when its field is set, so saved steps
  replay unchanged. `nowcast_backtest(vintages=)` also takes a list of vintage tables, each named by its series.
- **The news flow of a tracked nowcast (`NowcastTracking.plot_news_flow`, `plot_waterfall`, `contributions_table`).**
  The nowcast as a step line, one step on each day the data changed, over stacked bars of each day's change by part
  (positive above zero, negative below), the outturn dashed once known; `by=` splits the change by group (the
  default, as `contributions()`), indicator, component (a component bridge) or kind (news, revisions,
  re-estimation, new data), and `top=` (8) draws the largest parts apart and the rest as "other", which also takes
  anything the parts leave unexplained, so the bars always add up to the change. `plot_waterfall` steps from the
  quarter's first nowcast to its last, each part's total a floating bar; `contributions_table` gives the numbers day
  by day with the part that moved the nowcast most, the series released and the totals. `contributions(by=)` takes
  the same choices (the default unchanged). The tracking window gains News flow (by indicator and by kind too, where
  they differ from the groups), Waterfall and Contributions table. Figures: `Bars(base=)` draws floating bars from a
  base. The Nowcast GDP page follows 2025Q1's news flow, in code and in the app.

### Time series and macro

- **Business-cycle dating: `date_cycles` and `concordance` (`pymetrix.cycles`).** The peaks and troughs of a series
  by Harding and Pagan's (2002) BBQ for quarterly data (local extremes within k = 2 quarters; phases of at least 2
  quarters, cycles of at least 5, none within 2 of the ends) or Bry and Boschan's (1971) monthly procedure (extreme
  values replaced by a Spencer curve; turning points found in a 12-month moving average and traced back through the
  Spencer curve and a short moving average of 3 to 6 months to the series; phases of at least 5 months, cycles of at
  least 15, none within 6 months of the ends); every rule a parameter. Classical cycles on a level, growth cycles on a
  gap or with `detrend=` (any trend-cycle filter, or its name); a panel dated entity by entity. The `CycleDating`
  result has the turning points, `phases` (1 in recession, from the period after a peak through the trough: a figure's
  shading or the events of `early_warning`), Harding and Pagan's statistics of each complete phase (duration,
  amplitude, cumulative movement, excess, steepness) and their averages, a figure with the recessions shaded and the
  peaks and troughs marked, and provenance (the rules used in `resolved`). `concordance` gives Harding and Pagan's
  (2002) index of two cycles with their (2006) test, a HAC t-test of the correlation of the phases. In the app: **Data
  → Statistics → Date business cycles…**; help topic *Business-cycle dating*. Tested on hand-built cases (each
  censoring rule at its boundary), against R's BCDating 0.9.8 and against the NBER's dates for US real GDP.
- **The quarterly projection model (QPM) of Berg, Karam and Laxton (2006), for a small open economy:
  `templates.qpm()`** (**Model → Template model…**, Template: Quarterly projection model). The IS curve, Phillips
  curve (year-on-year inflation four quarters ahead, the lagged gap, the change in the real exchange rate), uncovered
  interest parity with partly backward-looking expectations and BKL's equilibrium risk premium, and the forward-looking
  policy rule, in gaps from trends (potential output and growth, the equilibrium real rate, the equilibrium real
  exchange rate and its trend, the inflation target), with a foreign block; real GDP, the CPI and the nominal exchange
  rate are levels (100*log) on a balanced growth path, observed as published. Defaults: BKL's calibration for Canada
  (how-to guide, Table 1); `open=False` is the closed economy. Checked against BKL's steady state and the responses
  they describe, against `gap_model` where the equations coincide, and against the model written independently from
  the papers in the QPM toolkit's IRIS dialect and read back (the same responses to 1e-10). A help topic, a guide
  section, the example dataset `sample_open_economy` (simulated from it) and a How do I page, *Build a QPM forecast
  for a small open economy* (filter, forecast, a policy scenario, a forecast round), with its walkthrough.
- **Monetary policy rule benchmarks: `policy_rules(data, rate=..., inflation=..., gap=...)`** (**Model → Policy →
  Policy rule benchmarks…**). The policy rate prescribed by the Taylor (1993), balanced-approach, adjusted Taylor
  (1993), inertial and first-difference rules, and rules of your own (`custom=`), period by period, with the range
  across them, the actual rate and its deviation from each (`PolicyRules`: `prescriptions`, `range`, `deviations`,
  `inputs`, `rules`, a chart of the actual rate with each rule and the shaded range, as the Monetary Policy Report
  draws them). The rules as the Federal Reserve's Monetary Policy Report of July 2026 (Box 4) and the Board's
  policy-rules page (March 2018: the inertial rule, smoothed towards the balanced approach) state them; slack as the
  output gap or, with Okun's law, the unemployment gap (`unemployment=`, `long_run_unemployment=`); the target and the
  neutral rate numbers or series (a Laubach-Williams estimate, a QPM's `rr_bar` and `pi_tar`: the help shows the
  recipe from a filtered QPM); real-time prescriptions from vintages (each period's data as first published, or
  `vintage_lag` days after the period). Checked by hand, and against the prescriptions both Fed pages publish: the
  adjusted Taylor rule's make-up term and the inertial rule reproduce them to their two decimals. A help topic and a
  guide section.
- **Templates with trending levels:** `Template.growth` solves a template around its balanced growth path
  (steady state, check, solve, state-space form, estimation and identification); `Model.check(growth=True)` and
  `read_iris(path, growth=True)` for model files whose levels trend (a QPM's), and `export_model` checks a trending
  template's translation along its growth path.
- **Index numbers: rebasing, splicing, deflating, index formulas, chain-linking and contributions to growth**
  (`pymetrix.indexnumbers`; **Data → Transform → Index numbers…**). `rebase(x, 2020)`, `splice(old, new)` and
  `deflate(nominal, price, 2020)` are formula functions (derived series stay up to date) and pandas functions, with
  `link_factor` and `implicit_deflator`; `price_index` and `quantity_index` give Laspeyres, Paasche, Fisher and
  Törnqvist indices, fixed-base or chained; `chain_link` builds chain-linked volumes from components at previous-year
  prices by the annual overlap, one-quarter overlap or over-the-year technique of the IMF QNA Manual (2017, chapter
  8), with a reference year and the non-additivity reported as a discrepancy column; `contributions_to_growth` gives
  additive contributions for chained Fisher (the BEA's) and annual-overlap Laspeyres aggregates. `with_index`,
  `with_chain_linked` and `with_contributions` add them to a dataset. The component bridges' chained aggregation now
  uses the same Fisher decomposition (`fisher_contributions`). Checked against hand calculations of the manuals'
  formulas (the manuals' own tables were not reproduced).
- **Chain-linking on fiscal years, and index numbers on panels.** `chain_link`, `with_chain_linked` and the
  annual-overlap `contributions_to_growth` take `year_start=`, the first month of the years linked on, for quarterly
  and monthly data (`year_start=4` or `"april"` for April-March, 7 for July-June): the annual overlap, the
  one-quarter (one-month) overlap and the over-the-year technique then link on those years, and the reference year is
  one of them, named by the calendar year it ends in as pandas names a `Y-MAR` year (2021, or `"2020/21"`, is April
  2020 to March 2021). January, the default, gives the calendar-year results to the digit. The result's `attrs`
  record the method, reference year, `year_start` and the period the one-quarter overlap links at. In the dialog the
  field is under Advanced and written to the step only when set. `with_index`, `with_chain_linked` and
  `with_contributions` now work on a panel, each entity on its own (its own base, complete years and reference year,
  as the formula functions do), where they asked for one entity first; a problem with one entity's data is reported
  with the entity named. Checked by hand calculation on an April-March quarterly example (1e-12) and a July-June
  monthly one, and against running each entity alone.
- **Index numbers describe the series they make.** `rebase(x, 2020)` gives its series `Variable.base_period`
  `"2020"` and `measure` index (the value at the base in `extra["index"]`); `splice` keeps the description of the
  series whose level it keeps; `deflate(c, pc, 2020)` gives constant prices (`Prices.CONSTANT`) of its base (without
  one, of the price index's own base) in `c`'s units; the new formula function `implicit_deflator(nominal, real)`
  (what the dialog now writes for an implicit deflator) gives an index on the volume's base. `with_chain_linked`
  gives chained prices (`Prices.CHAINED`), the reference year as `base_period` (`"2020/21"` for a year from April)
  and the method, `year_start` and link period in `extra["index"]`; `with_index` the index's base, formula and
  weight period; `with_contributions` units of percent and percentage points. The description is saved with the
  project and made again when the steps replay; the numbers are unchanged.
- **Lowe and Young price indices.** `price_index(..., formula="lowe" | "young", weight_period=2015,
  base="2017-12")`: the weight reference period's quantities (Lowe) or expenditure shares (Young) against the price
  reference period, as a CPI is compiled; only the weight period needs quantities or values.
  `price_update_weights(weights, prices, weight_period, base)` price-updates the weights from the one to the other.
  The dialog has both formulas and a Weight period field. Checked by hand and against the Consumer Price Index
  Manual 2020, Table 9.2 (p. 204, price-updated weights) and Table 9.4 (p. 207, the Young and Lowe indices of the
  two groups it prints in full), within half the last printed digit plus the printed inputs' rounding; a misprint in
  Table 9.2 (corned beef's update factor) is noted in the fixture.
- **Contributions to the change on a year before.** `contributions_to_growth(..., change="year")` (and
  `with_contributions`, and the dialog under Advanced): contributions to the four-quarter or 12-month change that
  add up to it exactly (to 1e-12). For the annual-overlap chain-linked volume, the QNA Manual's equation (31)
  (2017, chapter 8, paragraph 8.88); for chained Fisher and Laspeyres indices, the period contributions of the
  year's periods weighted by the aggregate's level at their start relative to a year before. Checked by hand and
  against the Manual's Example 8.9 figures.
- **`one-period-overlap`** is the name of the one-quarter overlap, which links monthly data at December (a one-month
  overlap) as well as quarterly data at the fourth quarter; `"one-quarter-overlap"` still works, and dialog steps
  saved with it open with the new name.
- **`bootstrap=` on panel VAR responses and historical decompositions, and on a VAR's conditional forecasts.**
  `FittedPanelVAR.irf(..., bootstrap="pairs")` and `.historical_decomposition(..., bootstrap="pairs")` resample whole
  entities and estimate the panel VAR again on each draw (with its own residual covariance), through the common engine
  (draws, seed, workers, failures, a `BootstrapReport` on the result and in its provenance).
  `FittedVAR.conditional_forecast(..., bootstrap=Bootstrap(...))` draws one path meeting the conditions under each
  bootstrap re-estimate of the VAR, so the intervals include parameter uncertainty; the report is in
  `meta.extra["bootstrap"]`. Each is a new last argument; `bootstrap=None` keeps the bands as they were, bit for bit.
  `FittedEquation.forecast` keeps `errors="bootstrap"` (the residual bootstrap of its simulation's shocks) and gets no
  `bootstrap=`: the bootstrap design note (section 10) says why.

- **Where a value stands in its window, in formulas.** `movzscore(x, n)`, `movrzscore(x, n)` (median and scaled MAD),
  `movpctrank(x, n)` (0 to 100, the value itself counted, ties sharing their average rank) and `movquantile(x, n, q)`;
  `expzscore`, `exprzscore` and `exppctrank` over every period up to t. Compiled and interpreted alike, missing as the
  other moving functions are; equal to pandas' rolling and expanding computations to 1e-12.
- **Surveillance heatmaps (`surveillance_heatmap`, `SurveillanceSpec`, `pymetrix.heatmap.normalise`).** Indicators
  down the side, dates across, each reading coloured by its z-score, robust z-score, percentile rank, level or gap
  from a trend (HP, Hamilton or a trailing mean), over a rolling window, every period up to the date, or a fixed
  reference span. Per-series flips (`higher_is_worse`), thresholds, groups with average rows and a composite (equal,
  or weighted by the first principal component), rows ordered by group or by hierarchical clustering (with a
  dendrogram), mixed frequencies on one calendar (repeated, once, or from release), `span` and `last`, a latest
  snapshot with changes over 3, 6 and 12 periods, and regime bands above the dates. The spec is kept:
  `spec.draw(newer)` draws the same heatmap on new data.
- **K-means cluster analysis (`kmeans`, `kmeans_k`).** Lloyd's algorithm from greedy k-means++ starts, the best of
  `starts`, seeded; dates into regimes or series by their standardised paths; labels, centres (standardised and in
  units, and as a heatmap), within-cluster sums of squares, sizes and silhouettes; the elbow and silhouette by k. The
  same partition and sum of squares as scikit-learn's `KMeans`, and the same silhouette to 1e-10.
- **The surveillance heatmap takes a release calendar.** `surveillance_heatmap(..., calendar=)` and
  `SurveillanceSpec.draw(..., calendar=)` (each a new last argument) date the lower-frequency readings under
  `fill="latest"` by the day a `ReleaseCalendar` says each was published, as `as_of(..., calendar=)` does; the
  periods it does not list keep the series' publication lag. Refused with any other fill.
- **The `Heatmap` layer** takes `hatch` (missing cells), `thresholds` (colour by bands), `separators` (lines between
  groups), `date_format` (dates thinned to about twelve labels) and `bands` (regimes above the cells), in the figure,
  its saved form and its matplotlib code.
- **Heterogeneous-agent models, phase 2 (`pymetrix-ha`, still 0.1.0a1 and not yet on PyPI;**
  docs/design/heterogeneous-agents.md):
  - HANK examples: `examples.hank_one_asset()` and `hank_two_asset()`, the models of sequence-jacobian's HANK and
    two-asset notebooks, with their calibrations; `HAModel(steady_blocks=...)` solves the calibration on other
    blocks than the model's, as the notebooks do, and models with solved blocks work.
  - Standard blocks with their parameters documented: `households.one_asset()`, `one_asset_labor()`, `two_asset()`;
    `standard`'s firms, Phillips curves, Taylor rules, fiscal rules and market clearing (`parameters(name)`).
  - Decompositions (`HADecomposition`): `lin.decompose("C", "rstar")` by the household's inputs, with the direct
    effect of the interest rate and the indirect effects through income and transfers (Kaplan, Moll and Violante
    2018); `lin.distribution_response()` by wealth decile, one asset's quantiles or income state, as contributions
    and as percentages of each group's own consumption. Both add up to G's response.
  - The distribution: `ss.distribution_summary()` (mean, median, Gini, the shares of the bottom 50%, top 10% and top
    1%, the mass at each borrowing limit), `ss.lorenz()`, `ss.plot()`, `ss.policy_plot()`.
  - Checked against the HANK notebooks' printed numbers at their grids (with `PYMETRIX_HA_NOTEBOOKS=1`), against
    sequence-jacobian called directly with its shipped blocks (1e-10 or better), and the RBC limit's nonlinear
    transition against pymetrix's perfect foresight (1e-10).

### Plugins

- **Cyclically adjusted and structural balances in `pymetrix-fiscal`**, its second workflow after the DSA.
  `cyclically_adjusted_balance(data, revenue=..., expenditure=..., gap=..., method=...)` returns a
  `CyclicalAdjustment`: by year, the output gap, the balance, its cyclical and cyclically adjusted parts, the
  structural balance (less one-offs), the structural primary balance, the fiscal stance (its change) and the fiscal
  impulse, with each elasticity and its source.
  - **Methods.** `"imf"`: aggregate elasticities of primary revenue and spending (1 and 0 by default), from the
    IMF's technical note (Fedelino, Ivanova and Horton 2009, TNM 09/05). `"oecd"`: an elasticity for each revenue
    category and unemployment spending, which you give (the OECD's estimates are not shipped: they could not be
    checked here). `"eu"`: the Commission's semi-elasticity, CAB = b - e x gap (Mourre, Astarita and Princen 2014),
    with their 2014 values by country as `"ec2014:XX"` (`EC2014_SEMI_ELASTICITIES`).
  - **Which GDP.** The CAB is a ratio to potential GDP; `scaling="potential"` (default, the note's Method 2) or
    `"actual"` (Method 1) says whether the balance is put over potential GDP before its cyclical part is taken.
  - **The gap** is a series (a QPM's `y_gap` with `gap_form="log"`), or comes from real GDP with potential output or
    a core trend filter (`HP()` by default, `Hamilton()`).
  - **In the app.** Fiscal → Cyclically adjusted balance…, a recorded step (`fiscal:cyclically_adjusted_balance`),
    with views of the balance against the CAB, the components, the stance and the elasticities; a help topic; a
    simulated example, `Dataset.example("cab_example")`.
  - **Checks.** The technical note's five worked examples (Tables 1-5) to their printed decimals, hand-worked cases
    to 1e-12, the adding-up and the limits (docs/validation.md). Results are labelled PyMetrix's implementation, not
    an IMF, OECD or European Commission product. A structural primary balance path is not yet a DSA assumption
    (docs/known-gaps.md).

- **`pymetrix.testing.check_plugin` counts everything a plugin registers.** It looked only at the declarative
  groups (methods, models, variances, tests, filters, solvers), so a plugin made of commands, views and menus
  (pymetrix-fiscal) or of a reader (pymetrix-psets) "registered nothing". It now checks the plugin's entries in every
  extension group (commands' forms and IDs, views, menus, workspaces, panels, report templates, datasets, observers)
  and also counts its recorded calls, help topics, readers and writers; it fails only when there are none
  (`tests/test_check_plugin_registrations.py`, with pymetrix-fiscal). The app's plugin check reports how many of the
  others it found. No change to the extension API.

- **The How do I pages as walkthroughs in the Guide** (`pymetrix-guide`). Under **How do I**, View → Guide lists
  17 of the 21 task pages, each made from the page itself when the panel loads: its "Before you start" as the
  introduction, then each of its steps in the app with the dialog filled in as the page says (**Open…**, **Show me**),
  ticked when the step's result is there, with the page's words on why and what to look for, and its "Check the
  result" to close. Typed code (View → Immediate) is a step too, which Show me runs; a page's files are written to
  `~/.pymetrix/howto/<page>` when a step needs them. Not walkthroughs: Browse series (the network), running a script
  (a Code window) and translating an EViews program (its own panel). The steps come from one table,
  `pymetrix.howto.steps`, which tests/test_how_do_i.py runs as well. Needs the plugin's next release (0.1.0a1 on
  PyPI has the case studies only).
- **`pip install pymetrix[all]` installs the plugins.** `[all]` listed only libraries; it now also names the
  first-party plugins published on PyPI: pymetrix-finance, -labbook, -guide, -assistant, -seasonal (without
  `[jdemetra]`, which needs Java) and -eviews, each with a floor at its published version. pymetrix-r and
  pymetrix-psets join once first published, since an unpublished package would make `[all]` fail for everyone;
  pymetrix-ha stays out (numba). docs/releasing.md lists them; `tests/test_packaging.py` fails when a plugin in
  `packages/` is in neither `[all]` nor that list. In a clone, `[all]` takes the plugins from PyPI unless they are
  named in the same command (`-e packages/pymetrix-finance ...`), as CI's jobs, the codespace and the installed-wheel
  job (which builds the plugins' wheels from the checkout) do.
- **Extension API 1.13 (additive): what the first-party plugins took from pymetrix's inside, public.**
  `pymetrix.extension` gains `capture` and `blas_threads` (warnings recorded and BLAS limited around a solve),
  `require` (an optional library, or an ImportError saying how to install it), `register_reader` and
  `sniff_data_file` (a reader for Load data; the period and unit columns it would guess), `eviews_functions`,
  `view_sections`, `json_schema` and `menu_label`; `pymetrix.disclosure` (what a project may tell an AI assistant) is
  a stable module. The assistant, EViews, heterogeneous-agent, lab-book, PSETS and R plugins use them, or the same
  names from `pymetrix` itself (`Model`, `ModelSource`, `ModelError`, `Solution`, `IRF`), and give `api="1.13"`;
  their next releases need pymetrix 0.1.0a24. A plugin whose `PluginInfo.api` is a newer minor version than the
  installed pymetrix's is now listed as unavailable with the upgrade to make (`pip install --upgrade --pre pymetrix`),
  and none of its extensions is loaded (it keeps its newer names inside the functions that use them, so its module
  still imports); the default `api` is still the running pymetrix's.
- **Debt sustainability analysis: a new plugin, `pymetrix-fiscal`** (`packages/pymetrix-fiscal`, 0.1.0a1; not yet
  on PyPI, `pymetrix[fiscal]` once it is, not in `[all]`). This is phase 1 of docs/design/debt-sustainability.md,
  the deterministic DSA.
  - **Objects.** A `DebtProfile` holds the debt ratio and its composition by year (currency, short-term share,
    creditor groups) with the data's provenance. `Assumptions` hold the projected drivers, each with its source and
    note. `DSA(profile, assumptions)` has three verbs: `project()` (a `DebtPath`), `decompose()` (the identity on
    history, with its residual) and `stress(StressTests.ddt2021())` (a `StressTestResult`).
  - **The identity** has local- and foreign-currency debt. Flows are valued at the average exchange rate and the
    stock at the end-of-year rate, as the IMF's Debt Dynamics Tool manual writes it. Each year's change is split two
    ways, both adding up exactly: the SRDSF guidance note's Box 3 and the 2013 MAC DSA guidance note's Figure 2. Each
    path also gives gross financing needs and the debt-stabilising primary balance.
  - **Stress tests.** The Debt Dynamics Tool's deterministic scenarios (historical, constant primary balance, and
    shocks to the primary balance, growth, interest rates and depreciation), plus your own (`Shock`, `Custom`).
  - **Data.** One CSV or Excel layout holds history and assumptions (`packages/pymetrix-fiscal/docs/data-layout.md`).
    A simulated example country is shipped as `Dataset.example("dsa_example")` and as the layout's example file.
  - **In the app.** The Fiscal menu has Debt profile…, Debt sustainability… and Stress tests…, each a recorded step.
    There are views for each result (debt path, decomposition, financing needs, the stress tests' paths and heat map,
    the identity's check, assumptions, provenance), a Fiscal workspace, a `dsa_brief` report template and a help
    topic.
  - **Labelling.** Every result is labelled as PyMetrix's implementation from the published guidance; none is an
    IMF or World Bank product.
  - **Checks.** The tests check hand-worked examples and closed forms, an independent calculation in levels, and the
    Debt Dynamics Tool manual's own example to its printed decimals.

- **R scripts into pymetrix: a new plugin, `pymetrix-r`** (`packages/pymetrix-r`, 0.1.0a1; `pymetrix[r]`, not in
  `[all]`), phase 1 of docs/design/r-translator.md. `translate_r(script, data=...)` gives a readable pymetrix script
  (each R line a comment above what it became), a report with a row per line (translated, translated with a note,
  left out, error, each with its reason) and `run(session)`, the same work as recorded steps (`r:script`), on core's
  `pymetrix.translation`. `python -m pymetrix_r script.R` does it from a terminal.
  - R is parsed by the plugin (a Pratt parser written from `?Syntax`): no R is needed.
  - Translated: `read.csv`, readr, readxl and haven's `read_dta` (a `.dta` reader comes with the plugin), with the
    file's axes from `ts()`, `pdata.frame()`, `read_options` or its first rows; dplyr's verbs and base subsetting
    (a filter is a sample); `lm` and `glm` with `summary`; sandwich's `vcovHC`, `vcovCL` and `NeweyWest` in
    `coeftest`, `bptest` and `bgtest`; `feols` with fixed effects and clusters; `plm`; `ts` and `window`; tseries'
    and urca's ADF and KPSS tests; vars' `VAR`, `VARselect`, `irf` and `fevd`.
  - R's defaults that change numbers are notes on their lines (vcovHC's HC3, factor levels, `round`, `NA` in
    summaries, dplyr's `lag`, fixest's covariance by version, written out with `fixest_vcov=`).
  - Checked against statsmodels and R's formulas written out on fixture scripts and data. A help topic, *R scripts
    (the pymetrix-r plugin)*. No dialog or panel yet; control flow is phase 3 (known gaps).
- **`pymetrix-ha`: every result has `provenance` and `summary()`.** `HASteadyState` and `HALinear` declare their
  `provenance` (shown in a Provenance tab); `HALinear.summary()` gives each response on impact, at its largest (and
  when) and summed, and `HATransition.summary()` each path's steady state and its deviation on impact, at its
  largest and in the last period, with the linear transition's beside a nonlinear one. Both are a Summary tab and
  are kept in saved results.

### Estimation

- **A reference level for categorical terms: `C(g, base="b")`** (or `C(size, base=2)` for numbers). The level named
  is the one left out, as patsy's `C(g, Treatment(reference="b"))` and R's `relevel(factor(g), ref = "b")`, checked
  against statsmodels (OLS and logit, coefficients and standard errors). Without `base=` nothing changes: the first
  level in sorted order is left out. A level that is not in the sample is an error naming the levels. The third core
  addition of docs/design/r-translator.md, section 6.

### Forecast evaluation

- **Fan charts with a balance of risks (`pymetrix.fan_charts`).** The two-piece normal in closed form, vectorised
  (`TwoPieceNormal` and `two_piece_pdf`, `_cdf`, `_quantile`, `_log_score`, `_crps`: mean, median, variance, third
  moment), with the Bank of England's parametrisation by mode, uncertainty and skew (as the mean less the mode, the
  Bank's measure, or gamma; `TwoPieceNormal.bank`, `two_piece_scales`). `fan_chart` (and `ForecastRound.fan`) makes a
  `FanChart` from a forecast round, a forecast or a series: the path is each period's mode; the uncertainty is given,
  a backtest's RMSE by horizon or the forecast's standard errors, recorded in its provenance with the values used;
  the skew is judgement, period by period; nine 10% bands, the narrowest around the mode as the Bank draws them (or
  equal-tailed), quantiles (5% to 95%), probabilities below and above thresholds, and `scores` of each period's density
  against outturns (PIT, log score, CRPS). Views: the fan after the history, quantiles, probabilities, parameters,
  provenance. Checked against numerical integration to 1e-10 and R's fanplot 4.0.1 to 1e-12. In the app: Forecast →
  Fan chart…; a help topic and a section of the user guide.

- **Early-warning signals and ROC analysis (`pymetrix.stats.signals`).** How well an indicator or a model's probability
  signals an event (a crisis, a recession, debt distress): `classification_table` (the 2 x 2 counts; hit rate,
  specificity, false-alarm rate, precision, NPV, accuracy, balanced accuracy, F1, Kuipers/Youden J, KLR's
  noise-to-signal ratio, odds ratio, usefulness; Wilson intervals), `choose_threshold` (Sarlin's 2013 policymaker loss
  with Alessi and Detken's absolute and Sarlin's relative usefulness, `mu` or `cost_ratio`; the Youden index; KLR's
  noise-to-signal ratio with a minimum-signals guard; the whole trade-off), `roc_analysis` (AUROC with DeLong's interval
  or a stratified, cluster or block bootstrap with `draws` and `seed`; partial AUC with McClish's standardisation; a
  bootstrap band for the curve), `roc_test` (DeLong's paired test and the unpaired one with Welch's t, as pROC; a paired
  bootstrap test), `event_windows` (the pre-event target within a horizon, the events and post-event periods left out
  against the post-crisis bias, censored periods at the data's end, per entity in panels) and `early_warning` (many
  indicators ranked: direction, AUROC with its interval and DeLong's p-value against the best, threshold, rates,
  usefulness, share of events called and lead time). Results `ClassificationTable`, `ThresholdChoice`, `ROCAnalysis` and
  `EarlyWarning` with views (rates, counts, ROC curves with the threshold marked and a second indicator overlaid,
  hit rate, specificity and usefulness by threshold, the signal chart with events and pre-event windows shaded) and
  provenance. Checked against R's pROC 1.19.1 (AUROC, DeLong variance and test, partial AUC) to 1e-12. In the app:
  Forecast → Evaluate early-warning signals…; a help topic, a section of the user guide, and a How do I page (20),
  Evaluate early-warning signals of crises, on a new simulated example dataset, `crisis_panel` (12 countries,
  1990Q1-2019Q4, 17 banking crises).
- **Early-warning signals out of sample.** `early_warning(..., origins="2000Q1")` scores each period from then on
  with the threshold, direction and model chosen from the data up to the period before it, using an outcome only once
  its pre-event window has passed (a publication lag equal to the horizon: no look-ahead), recursively or in a rolling
  `window`, from the first period with `min_events` events known (Alessi and Detken 2011, 2018; Holopainen and Sarlin
  2017). `EarlyWarning.out_of_sample` (`OutOfSampleSignals`) compares the out-of-sample AUROC (DeLong or seeded
  bootstrap interval), hit and false-alarm rates, usefulness and share of events called with the in-sample ones, with
  the predictions and the thresholds' path; `fixed_thresholds` judges a rule held fixed. Provenance records the scheme,
  window, origins, minimum events and the lag. New views: Out of sample, Thresholds over time, Model, Levels.
- **An early-warning model in the ranking.** `early_warning(..., model="logit")` (or `"probit"`) fits the
  binary-choice model of the pre-event target on `model_indicators` (the same Newton iterations as `Equation(...,
  family=Logit()).fit(data, method=ML())`) and ranks its probability as one more indicator; out of sample it is
  re-estimated at each date.
- **Thresholds by country** (Kaminsky, Lizondo and Reinhart 1998). `choose_threshold(..., threshold_by="entity")` and
  `early_warning(..., threshold_by="entity")` give each entity of a panel its own threshold, the same percentile of
  its own distribution of the indicator, the common percentile searched by the chosen criterion (1% to 99%); out of
  sample, each country's percentiles use only its history to date. `ThresholdChoice.levels` holds each level.
- **Comparing several ROC curves.** `roc_compare(scores, outcomes)` is DeLong, DeLong and Clarke-Pearson's (1988)
  chi-square test that K correlated AUROCs are equal, with each against a reference (Holm-adjusted) and any contrast;
  `EarlyWarning.compare_all()` runs it on a ranking. `roc_test(..., partial=0.2)` and `roc_compare(..., partial=)`
  compare partial AUCs by the paired bootstrap, as pROC (which has no DeLong test for them). Checked against pROC
  1.19.1's DeLong variances and covariances, the contrasts built in R, to 1e-12.
- In the dialog, Forecast → Evaluate early-warning signals…, under Advanced settings: Thresholds (pooled or by
  country), an Early-warning model group and an Out of sample group (scheme, start, end, window, fewest events);
  each is written to the recorded call only when set, so saved steps replay as before. Fixed: the ranking table's
  note was split into one note per character.

### App and dialogs

- **Walk me through this, on the How do I pages.** In the help, each task page that is a walkthrough says under "In
  the app" **Walk me through this**: it opens the Guide panel on that page (View → Guide → How do I → its title),
  or, without the pymetrix-guide plugin, says how to get it. The documentation site has the same pointer on each
  such page.
- **A Bootstrap group for panel VARs and conditional forecasts.** Impulse responses… now takes a panel VAR (and
  `FittedPanelVAR.irf` is a recorded call), and it and Historical decomposition… take Bootstrap kind pairs for one:
  whole entities resampled and the panel VAR estimated again, with percentile or Hall's bands; other kinds, bias
  correction, blocks and the fixed design are refused with the method's reasons. Conditional forecast… has a
  Bootstrap group (Advanced): Bootstrap kind (none by default), Bootstrap draws (500), Block length, Wild bootstrap
  weights, Bias correction and Bootstrap design, writing `bootstrap=Bootstrap(...)`; a Bayesian VAR is refused (its
  posterior draws give its intervals). Next ▸ Impulse responses… and Historical decomposition… after a panel VAR.
  `bootstrap=` is written only when the group asks for it, so saved steps replay unchanged.
- **Surveillance heatmaps and clusters in the app.** Data → Statistics → Surveillance heatmap…, Estimate → Clusters →
  K-means clusters… and Number of clusters (k-means)…, each recording its API call (the heatmap its
  `SurveillanceSpec`, so File → Refresh data… draws it again on the new figures), with Next ▸ Surveillance heatmap
  with these clusters…, display names, icons and two help topics.
- **Reports colour heatmap tables.** A table's cells may carry colours (`Table.fills`); Excel reports fill the cells,
  Word reports shade them, HTML reports colour them, and saved results keep them.
- **Model → Heterogeneous-agent model…** (the `pymetrix-ha` plugin): an example's steady state, impulse responses,
  decomposition by channel or by group of households, or nonlinear transition, with its calibration changed, as a
  recorded `ha:example` step; views for the plugin's results (the distribution and policies, the parts as stacked
  bars, the transition beside the linear one), display names and icons. A script now imports a plugin's recorded
  functions that pymetrix's namespace does not give (`from pymetrix_ha.app import example_result`).
- **How do I… page 19:** make a surveillance heatmap (groups, flips, percentile ranks over a rolling window, the latest
  snapshot, clustered rows and k-means regime bands).
- **Track a nowcast… on the release days.** Every (days) takes 0, meaning on the release calendar's release days,
  as `nowcast_tracking(step=0)` does; the dialog refuses it without a Release calendar. The field's default (7) is
  unchanged and steps saved before replay as they were.
- **Release calendar on the Surveillance heatmap dialog** (under Advanced, written only when set, so saved steps replay
  unchanged); it needs Fill latest.
- **Next ▸ to the nowcasting and policy-change task pages.** A fitted dynamic factor model's Next menu offers How do
  I… Nowcast GDP (page 16); indicator saturation and a transfer function offer How do I… Estimate the effect of a
  policy change (page 17), each below the result's own next steps and opened in the help.

### Fixed

- **The finance plugin loads about 0.3 s faster.** Eleven of its modules imported `scipy.stats` at the top, so loading
  the plugins (the app's start-up, help, views, reports) paid for it before any method needed it; they take it through
  the plugin's own lazy stand-in (`pymetrix_finance._lazy`) now. Warm, `import pymetrix_finance` after pymetrix went
  from about 0.64 s to 0.35 s. `packages/pymetrix-finance/tests/test_finance_import_cost.py` fails if it loads
  `scipy.stats` again.
- **pymetrix's commands keep their IDs when a plugin is imported first.** pymetrix-fiscal and pymetrix-ha import
  their modules inside `plugin_context(PLUGIN)`; in a process where one of them was imported before pymetrix's
  commands (`import pymetrix_fiscal` as a script's first line), every core command loaded under the block (about
  200) was registered as the plugin's: `FitEquation.command_id` was `'fiscal:fit_equation'`, and a project saved
  from that process listed the plugin as needed and could not be opened where it was missing. Two core recorded
  calls, the menu entries of those commands and pymetrix's help topics were also counted as the plugin's (the
  topics with any first-party plugin). What one of pymetrix's own modules registers while it is first imported is
  now pymetrix's, whichever plugin's block imported it, and a command class or `@api` function defined in
  pymetrix's modules takes pymetrix's namespace; registrations a plugin's own code makes in the block (instances
  of pymetrix's types among them) stay the plugin's. The app and the test suite load pymetrix first, so neither
  showed it; the plugins' own IDs are unchanged. `tests/test_plugin_import_order.py` imports each first-party
  plugin first in a fresh process and compares every ID and attribution with a process that loads pymetrix first,
  and opens a project saved from a fiscal-first process where the plugin is not imported.
- **A session script imports the class of a plugin's recorded classmethod.** A step recorded as
  `Class.from_data(...)` (a plugin's `@api` classmethod, as a dialog's call would make it) gave a script without
  `from plugin import Class`, which failed with a NameError: the script's import lines matched only `Class(`. They
  now match a method called on the class itself too (not `data.select(` or `obj.Class.method(`), and include the
  classes of plugins' recorded classmethods (`tests/test_script_plugin_classmethods.py`: the script runs, and a
  project with the step reopens with the same result and script).
- **`chain_link` with `previous_year_prices` and none for the first year** returned all NaN; the first year's
  current-price values now stand in, so a table that starts the year after the reference (as the IMF manual's do)
  links as it is.

- **`import pymetrix` is about 0.4 to 0.5 s faster again.** Since 29 November `estimation.methods` imported
  `scipy.stats` at the top (for a restricted fit's Wald and F p-values), so every `import pymetrix` paid for it,
  undoing the lazy import of `pymetrix._lazy`; it is taken through `pymetrix._lazy` again and loads with the first
  test that needs it. Measured with `python -X importtime -c "import pymetrix"` (core install, Linux, four runs
  each): cold 2.4 to 2.8 s before, 1.9 to 2.3 s after; warm 1.6 to 2.1 s before, 1.3 to 1.6 s after.
  `tests/test_import_cost.py` now fails if `import pymetrix` loads `scipy.stats` or `scipy.signal`, and checks more
  optional libraries (LightGBM, XGBoost, shap, JAX, mcp, IPython, qtconsole, ipywidgets, openpyxl, python-docx).
- **Error messages name the renamed arguments.** Methods whose arguments were renamed in 0.1.0a23 said the old name
  when refusing a value: a VAR's, panel VAR's and proxy SVAR's historical decompositions now say "coverage is between
  0 and 1, e.g. 0.95; got …" (the coverage given, not alpha), a nowcast density "coverage is a probability…",
  `dml_sensitivity` "alpha is between 0 and 1" (not "the level"), `treatment_effect` and `staggered_did` name
  `controls` (not "covariates"), and the specification grid's quantity hints write `irf(..., horizon=...)` (not `h=`).
- **Projects keep the model files they import.** A project with Model → Import Dynare file… or Import IRIS file…
  (or `read_mod(path)` / `read_iris(path)` in code) kept only the file's path: opening it without the file failed
  with `FileNotFoundError`, and opening it after the file was edited used the edited model without a word (on the
  New Keynesian guide model, `phi` edited from 1.5 to 1.8 moved the policy shock's impact on the output gap from
  -1.9701622 to -1.8883758 in the reopened project). Projects now keep a copy of every model file an import step read,
  the `.mod` and each file it `@#include`s, under `sources/` in the archive, with the manifest's `"sources"` mapping
  each original path to its copy and SHA-256 (`Session.sources` holds them in a session). Opening reads the model
  from the copy: the project opens where the files are missing or have moved, and an edited file does not change it;
  the step then warns (`pymetrix.models.source_files.ModelFileChanged`) and carries a caution that the file has
  changed and the copy was used. File → Refresh data… (`Session.refresh(name)`, which now lists imported models too)
  reads the file as it is now. Importing a file in a session always reads the file. Projects saved before keep only
  the path and open as they did, reading the file; older versions of pymetrix open the new projects the same way.
  `tests/test_model_sources_in_projects.py` checks missing, moved, edited and included files, IRIS files, typed
  `read_mod` and old projects.
- **A structural model's impulse responses and scenarios record where they came from.** `LinearSolution.irf` (and
  the second- and third-order solutions' `irf`) returned an `IRF` with `provenance=None`, so a report could not say
  which model, parameter values or shock scale its responses had: a unit-shock impact of -1.9702 and a Dynare-style
  one-standard-deviation impact of -0.3940 looked alike. The `IRF` now carries its solution's provenance (the
  model's equations and parameter values, and the solution method) with `method["irf"]`: the horizon (impact at 0),
  the shocks, the scale (`"one-unit shocks"`, or `"shocks of the standard deviations given"` with the sizes, as
  `stoch_simul`), any correlations and the orthogonalisation; the IRF view has a Provenance tab. A scenario solved
  with holds (`Scenario(hold=..., free=...)`) records in its provenance each held variable's target path and the
  shock freed for it (`spec["held"]`), the free shocks' implied paths (`spec["implied shocks"]`), the model's
  parameter values, and a condition for each held period with the value achieved and the implied shock
  (`method["conditions"]`, shown as the solution's new Conditions tab). The numbers are unchanged.
- **Seasonal adjustment records the scale it used.** With `log=None` the choice between multiplicative and additive
  adjustment is made from the data, but the record said only the method and statsmodels' arguments. The adjusted
  series and seasonal factor now carry `extra["seasonal_scale"]`, "Multiplicative (log)" or "Additive (levels)", shown
  in the Variables view and reports and kept in Parquet files and projects.

### Development

- **The docs-site tests run in every CI run.** The full Linux Python 3.13 job installs `docs/requirements.txt`, so
  `tests/test_docs_site.py` and `tests/test_api_pages.py` run there too, not only in the docs workflow: without
  MkDocs they skip, which once let a help topic missing from the site's navigation reach `main`.
- **The landing page, pymetrix.org, is in the repository** (`site/pymetrix.org/index.html`, one self-contained file in
  the documentation site's colours, linking into docs.pymetrix.org; its README says how to deploy it to Cloudflare
  Pages). The `docs` workflow deploys it with the documentation site once the repository variable
  `LANDING_PAGES_PROJECT` names its Pages project (skipped with a notice until then). `tests/test_docs_site.py` checks
  that each of its links names a page the documentation site builds.
- **API pages on the documentation site** (Reference → API by area). Every public class and function with its full
  docstring, signature and public methods (a result's `.irf`, `.forecast`, `.test`, its properties): a page per row of
  Analytical tools, one for the session's settings, records and errors, one for the extension API, and one per
  first-party plugin, labelled as a plugin with its install line. Generated from the code when the site is built
  (`scripts/make_api_pages.py`, rendered by mkdocstrings from griffe's static analysis of the source); each area
  page links to its help topics and How do I pages, and the API reference's rows link to the entries.
  `tests/test_api_pages.py` fails when a public name has no docstring or is on no page (37 objects have none today,
  listed with their reasons). Six docstrings' reST `::` and one `<shock>` that Markdown would hide are fixed.
  `docs/requirements.txt` adds mkdocstrings 1.0.8, mkdocstrings-python 2.0.11, mkdocs-autorefs 1.4.5 and griffelib
  2.4.1 (all ISC).
- **The documentation site publishes pymetrix's own help topics only.** Whichever plugins the process had imported,
  their help topics were published too, under "Other topics" (so `tests/test_docs_site.py` failed after
  `tests/test_capabilities.py` in one run). `help.add_topic` now records the module that added each topic, and
  `scripts/build_docs_site.py` leaves out the topics added outside pymetrix, as the docs workflow's site always had
  them; a test assembles the topics in a fresh process and after importing the plugins: the same set, all grouped.
- **Published checks against the IMF Quarterly National Accounts Manual (2017 edition)**
  (`tests/test_qna_manual_examples.py`, `tests/fixtures/reference/imf_qna_2017.json`). Example 6.2 (chapter 6,
  p. 95): the proportional Denton method reproduces all 16 benchmarked quarters, the 2013 extrapolation and the
  quarterly benchmark-to-indicator ratios. Examples 8.6 (pp. 187-188) and 8.7 (p. 190): `chain_link`'s annual and
  one-quarter overlaps reproduce the chain volumes (1,524.7 and 1,560.2; 1,524.1 and 1,556.3), chain indices and
  discrepancies, quarterly and annual, from Example 8.2's prices. Each within half the last printed digit.

- **An "Analytical tools" page (docs/reference/capabilities.md, with .csv and .json beside it)**: one row per functional
  group (16), each with a basic, a mid-level and a cutting-edge example linked to its help topic, and the number of
  functions and menu dialogs in the group. `scripts/make_capabilities.py` writes it from the code;
  tests/test_capabilities.py fails when it is out of date, when a public function or dialog is in no group or in two,
  and when an example names something the code does not have.
- **First-party plugins use only the public surface (`tests/test_plugin_imports.py`).** Every import of pymetrix in
  `packages/*/src` must come from `pymetrix.extension` or a module in `extension.STABLE`, and take no private name.
  It reads the source, so it covers plugins that are not installed. Today's exceptions would go in an allow-list
  with a reason each, which can only shrink; it is empty, as extension API 1.13 removed all 16 (the assistant's
  `disclosure`, `schema`, `views` and `wording`; the EViews plugin's `io.registry`, `models` and `models.eviews`; the
  heterogeneous-agent plugin's `_capture`, `threads`, `models.solvers`, `models.solution` and `var`; the lab book's
  `adapters`; PSETS's `plugins` and `io.registry`; the R plugin's `io.registry`).
- **Saved type names survive lazy exports.** `codec.type_name` found `pymetrix:Name` only for classes in
  `pymetrix`'s own namespace, so moving an exported class behind a lazy stub (`pymetrix.__getattr__`, as the macro
  split will) would have saved its settings under the module's path from then on. It now also finds names in
  `pymetrix.__all__` that load on first use. Nothing saves differently today: the finance and seasonal plugins'
  forwarded names, which are not in `__all__`, keep their module paths. `tests/test_codec_type_names.py` checks
  that every class in `__all__` is saved as `pymetrix:Name` and reads back, that exported settings round-trip
  through JSON, and that a class made lazy keeps its name.
- **Early-warning signals are tested against R's pROC.** `tests/test_signals.py` records pROC 1.19.1's numbers with the
  R calls that made them, and checks the rest against scikit-learn, statsmodels, brute-force searches and hand-built
  event windows; `scripts/make_examples.py crisis` rebuilds only the new `crisis_panel` dataset.
- **`pymetrix-fiscal` in CI and the release workflow.** CI installs it with the other plugins and runs its tests
  (`testpaths`). It is a first-party plugin (`pymetrix.plugins.FIRST_PARTY`), with icons, window titles and gallery
  examples for its results. The release workflow can publish it; its first release needs pending trusted publishers
  ([releasing](docs/releasing.md)).
- **Every slow test runs nightly.** The seven older long tests (the Dynare posteriors and the finance plugin's copula
  and vine goodness-of-fit sizes) were skipped unless `PYMETRIX_SLOW` was set, so the nightly run (`-m slow`) left
  them out; they carry the `slow` marker now, like the rest.
- **`assert_same` compares estimates** whose `params` are a `PointEstimate` (by name, then value): before, it failed
  on them, and the R plugin's tests worked around it.
- **Trademarks.** The name PyMetrix™ and the logo are trademarks, not covered by the BSD-3-Clause licence;
  [`TRADEMARKS.md`](TRADEMARKS.md) says how they may be used (plugins, courses and reviews may name PyMetrix freely;
  the logo, and the name on a fork or product, need asking). It ships in the sdist and the wheel's licence files, and
  the README, the PyPI page and the documentation site's footer point to it. Its "Other people's trademarks" section, the site's footer and the EViews and R
  plugins' descriptions say PyMetrix is not affiliated with or endorsed by the owners of the products it names.
- **A documentation site, docs.pymetrix.org.** `scripts/build_docs_site.py` assembles `docs/`, the How do I pages, the
  root's README, CHANGELOG and project pages and every in-app help topic into one folder, with links rewritten to the
  site's pages or to GitHub, and MkDocs with the Material theme builds it (`mkdocs.yml`, `docs/requirements.txt`).
  The new `docs` workflow builds it with `mkdocs build --strict` on every push and pull request and deploys it to
  Cloudflare Pages on each published release ([releasing](docs/releasing.md#the-documentation-site));
  `tests/test_docs_site.py` checks that every link resolves and the internal notes stay out.
- **The documentation site has pictures, and a home page.** A designed home page (`docs/index.md`: the tagline, the
  install line, the three demo tracks, what's inside, a strip of charts and where the numbers are checked; the README
  is now the site's Overview page); a gallery page; on each How do I page a picture of the result's window at the top
  and of the dialog under In the app, whose In the app and In code sections are now two tabs. No picture is drawn by
  hand or kept in the repository: `scripts/make_docs_images.py` renders the app's real dialogs and windows off-screen
  from each page's steps in the app (the `STEPS` of `tests/test_how_do_i.py`) and pymetrix's own figures (PNG and
  SVG), as `docs/images.toml` lists them, in about a minute when the `docs` workflow builds the site; without PySide6
  the app's pictures are left out and the site still builds. `tests/test_docs_site.py` checks that each image is
  placed, exists and has alternative text, and that the home page's cards link to pages that exist.
- **Why PyMetrix, and How PyMetrix works.** Two documentation pages, under Get started: the mission (`docs/why.md`: a
  public good for institutions with limited resources, teaching, communities of practice, and work that people and AI
  agents leave replayable and auditable) and the design in plain terms (`docs/how-it-works.md`, from
  `docs/concepts.md`), with a mission strip on the home page and its trust strip linking to the second. Their
  diagrams are inline SVG and HTML in the site's colours, for the light and dark schemes and a phone
  (`docs/assets/diagrams/`); the anatomy of a result and "one result, every surface" are drawn from a real fitted
  equation by `scripts/make_docs_images.py` (`[[card]]` in `docs/images.toml`). `tests/test_docs_site.py` checks that
  every diagram has a text alternative and that the audit trail's numbers are the example's.
- **A validation register.** Tests that check an estimator against something outside pymetrix carry a marker,
  `@pytest.mark.reference("OLS", ref="statsmodels OLS", what=..., tol=...)`, on 215 tests;
  `scripts/make_validation_register.py` reads them into
  [docs/reference/validation-register.md](docs/reference/validation-register.md) and its CSV: the estimator, the
  reference, what is compared, the tolerance, the test and the extras it needs. 192 of the 202 public estimators have
  an outside check; the 10 that are checked only against pymetrix's own pieces (`ols`, `backtest`, `sweep`, ...) are
  listed with the reason. `tests/test_validation_register.py` fails when the register is stale or an estimator is in
  neither list.
- **Completeness tests (`tests/test_completeness.py`).** Every result type has provenance, `summary()`, a view, a
  gallery example and an icon; every dialog names help topics that exist; every public function has help; every
  dialog field has help text. Today's exceptions are allow-listed with a reason each (provenance 88, icons 63,
  function help 62, dialog topics 24, field help 9, summary 3, gallery 3, views 1); the counts print with each run,
  and a list can only shrink.
- **Slow tests run nightly.** Tests marked `@pytest.mark.slow` (over about 20 seconds after trimming) are skipped
  unless `--run-slow` or `PYMETRIX_SLOW=1` is given; CI runs them nightly (scope `slow`) and with the `release` scope.
  Several long tests are cheaper with the same checks (fewer Monte Carlo replications with tolerances in their standard
  errors, fewer posterior draws or particles where only reproducibility is checked, a coarser exact-posterior grid).
- **Weekly Windows run.** The Monday scheduled run of the tests workflow now uses the `release` scope, Windows included.
- **`scripts/oldest_env.py`** builds CI's oldest-supported-versions environment locally (Python 3.11, the pins in
  `.github/oldest-supported.txt`).
- **Parallel equals serial to rounding.** Tests comparing `workers=` runs with serial ones use
  `assert_close_to_rounding` (`tests/_helpers.py`): on macOS they agree only to rounding.
- **Docs readability.** Paragraphs that ran long lists of functions, options or features through prose (the guide,
  other docs pages, the README, a How do I page and the help topics) give them as bulleted lists or tables instead.

## 0.1.0a23: nowcasting workflow, bootstrap, model selection and one name per concept (30 November 2026)

### Changed results

Two defaults that had drifted are now one rule each (docs/notes/api-conventions.md, section 3). Saved projects and
recorded calls keep what they saved.

- **`seed=0` where a random draw had `seed=None`**: MCMC, SMC and NUTS (`mcmc`, `smc`, `nuts`, `FittedModel.mcmc`,
  `.smc`, `FittedDSGEVAR.mcmc`), posterior forecasts and draws (`Posterior.forecast`, `FittedModel.forecast`,
  `FittedDSGEVAR.forecast`, `.irf`, `.var_draws`), multi-start estimation (`estimate_model`, `Model.estimate`),
  stochastic solutions and simulations (`Model.solve`, `LinearSolution.solve`, `.simulate`, the second- and third-order
  `simulate`), `occbin_forecast`, `stability_mapping`, `nuts.sample` and `ShapValues`. What users see: the same call twice
  gives the same numbers (before, a new draw each time); the Estimate model, MCMC and SMC dialogs start at seed 0 (was
  1; steps saved before keep their seed).
- **`workers` means one thing**: `None` this process, `"auto"` as many processes as pay, `n` that many. MCMC, SMC, NUTS
  and multi-start estimation default to `"auto"`, as their `None` did, so nothing runs differently by default; an
  explicit `workers=None` (or a call recorded with it) now runs in this process, with the same draws. In the dialogs 1
  is this process and an empty box automatic: the MCMC and SMC dialogs' 0 (automatic) is now empty, the Solve model
  dialog's 0 (this process) is now 1; steps saved before are read that way.

Every new option is off by default. One change shows in the last digits only:

- **The panel (Chamberlain) conditional logit** gives the old recursion's numbers to about 1e-12, not bit for bit (see
  Faster).

Kept as they were, bit for bit: a VAR's and a VECM's bands with `bootstrap=None` (tested), local projections' analytic
bands, the unscrambled Halton draws of the mixed logit, the factor model's sample (`full_sample=False`), nowcasting
models without masks, and `nowcast_backtest`'s outturn (`"latest"`).

### Renamed (old names still work)

One name per concept (docs/notes/api-conventions.md): `coverage` for bands and prediction intervals, `alpha` for tests
and parameter intervals, `periods` for a path's length, `horizon` for steps ahead, `draws` for simulation counts,
`outcome`, `regressors` and `controls` for an estimator's variables. Each old keyword still works with a
DeprecationWarning (a converted value says so: `alpha=0.32 is coverage=0.68`); old saved settings, recorded calls and
dialog steps open and replay silently, with the same numbers.

- **Bands and forecasts, `alpha` -> `coverage` (1 - alpha)**: `irf`, `fevd`, `girf`, `historical_decomposition`,
  `proxy_svar` and `conditional_forecast` of the VAR family (VAR, VECM, BVAR, FAVAR, panel VAR, proxy SVAR),
  `LocalProjection.fit` and `.fit_smooth` (`coverage=0.9`), and `forecast` on 16 fitted types (`FittedEquation`, VAR,
  VECM, BVAR, SARIMA, Theta, STL, ETS, state space, BMA, threshold and smooth-transition AR, transfer functions,
  learners, Bayesian ARMA, DSGE-VAR). The Local projection and Proxy SVAR dialogs ask for the coverage; the Forecast,
  Impulse responses, Variance and Historical decomposition dialogs, which already did, now write `coverage=` in their
  code.
- **Nowcast densities, `level` -> `coverage`** (same value): `nowcast_density` on the bridge, factor, MIDAS,
  mixed-frequency BVAR and targeted-predictor models, `FittedMixedFrequencyBVAR.monthly`, `NowcastDensity`.
- **Parameter intervals, `level` -> `alpha` (1 - level)**: `coefficient_figure` (and the Coefficient plot dialog: 95%
  is alpha 0.05), `dml_sensitivity`, `FittedDoubleML.sensitivity`, `DoubleMLSensitivity`. Test levels:
  `vine_copula(level=)` -> `alpha`, `specification_grid(level=)` -> `diagnostics_alpha`.
- **Paths and steps**: the nonlinear models' GIRFs `horizons` -> `periods` (and their dialog); the finance plugin's
  `forecast(h=)` -> `horizon`; `sensitivity.irf(h=)` -> `horizon`.
- **Simulation counts -> `draws`**: `reps` of `spa`, `model_confidence_set`, `stepm`, `Backtest.spa`, `gregory_hansen`,
  `linearity_test`, `treatment_effect`, `PerronBreak`; the copulas' `n_boot`; `replications` of
  `ThirdOrderSolution.irf` and the Pedroni, Westerlund, CIPS and IPS tests; four dialogs.
- **Variables**: `y`, `x` -> `outcome`, `regressors` on `cointegrating_regression`, `gregory_hansen`,
  `kernel_regression`, `mean_group`, `pooled_mean_group`, `cce`, `spatial_regression` and `spatial_diagnostics` (four
  dialogs); `covariates` -> `controls` (`treatment_effect`, `staggered_did`); `predictors` -> `regressors`
  (`growth_at_risk`).
- Results renamed with them (`TreatmentEffect.controls`, `.draws`, `GrowthAtRisk.regressors`,
  `NowcastDensity.coverage`, `SpecificationResults.diagnostics_alpha`, `DoubleMLSensitivity.alpha`) keep the old
  attribute as a deprecated alias, and read results cached before the rename.
- **pymetrix-finance 0.1.0a2** carries its renames (the copulas' `n_boot` -> `draws`, `forecast(h=)` -> `horizon`; old
  names still work) and still needs only pymetrix 0.1.0a8 or later.
- For plugins (extension API 1.12, additive): `renamed_arguments(old=("new", convert))`, `renamed_call`,
  `renamed_fields` and `complement`. `tests/test_api_conventions.py` now fails on a name the conventions rule out.
- **Also new: `summary()` on every derived result, and real `params`.** `IRF`, `FEVD`, `Decomposition`, `ForecastRound`,
  `SteadyState`, `ParameterSet`, `ModelCheck` and `MeasurementMap` answer `summary()` with their default `table()`, and
  `Backtest` with its `evaluation()`. `FittedVARMA`, `FittedPanelVAR`, `FittedThresholdAR`, `FittedSmoothTransitionAR`,
  `FittedThresholdVAR` and `FittedMSVAR` give their coefficients as `params` (a `PointEstimate`, with the covariance where
  one is estimated) in place of an error.

### Microeconometrics

- **Margins at chosen values after the choice models (`choice_margins`).** After `choice_logit`, `nested_logit` and
  `mixed_logit`: effects on the choice probabilities at `at=` profiles (all alternatives, or one with `alternative=`),
  discrete changes (`change=`), predictive margins (`predict=True`), `contrast=True` and `atmeans=`, with delta-method
  standard errors (the mixed logit's over its simulated probabilities). Without profiles the numbers are
  `clogit_effects`' (to 1e-12). Estimate → Microeconometrics → Choice model margins…, and a next step after the three
  fits.
- **Discrete changes after the nested and mixed logits:** `marginal_effects(dummy=..., changes=...)`, as
  `clogit_effects` gives them.
- **The Hausman–McFadden test of IIA (`hausman_mcfadden`)** after `choice_logit`: the model refitted without the named
  alternatives and Hausman's quadratic form, with a generalised inverse (reported) where the covariance difference is
  not positive definite, as Stata's `hausman`. A `TestResult`; Estimate → Microeconometrics → Choice model IIA test
  (Hausman-McFadden)…, and a next step. On Greene and Hensher's mode choice data without air: 29.4977 on 2 df, equal
  to statsmodels' `spec_hausman`.
- **Predictions for new choice data:** `FittedNestedLogit.predict(data)` and `FittedMixedLogit.predict(data)`, the
  mixed logit remaking the fit's draws or new ones from `seed=`.
- **Scrambled Halton and Sobol draws for the mixed logit:** `draw_type="scrambled_halton"` or `"sobol"`
  (scipy.stats.qmc); the default stays unscrambled Halton.

### Time series and macro

- **Generalised impulse responses of nonlinear models (`girf`).** Koop, Pesaran and Potter's (1996) responses by
  simulation for `ThresholdAR`, `SmoothTransitionAR`, `threshold_var` and `MSVAR` fits (`fit.girf(shock=..., size=(1,
  -1, 2), history="regimes", horizons=20, draws=500, seed=0, regime="evolve", bands=0)`): histories grouped by the
  regime the shock arrives in (or a date, or all), the regime evolving after the shock (`"evolve"`) or held
  (`"fixed"`), recursive shocks of any size and sign, bands from parameter draws; a `GeneralisedIRF` with group
  differences, tables and a figure. Shared, antithetic future shocks make a linear model's responses its impulse
  responses exactly; an MS-VAR's held-regime responses equal `irf(regime=...)` to 1e-12. Estimate → VARs and local
  projections → Generalised impulse responses…, Next ▸ from the four fits; a help topic.
- **Bayesian ARMA and regressions with ARMA errors.** `Equation("y ~ x", errors=ARMA(p, q))` (or `errors="arma(1,1)"`)
  now fits with `method=Bayes(...)`: the exact likelihood by the Kalman filter, the AR and MA polynomials sampled
  through their partial autocorrelations (always stationary and invertible) by adaptive Metropolis, the coefficients
  and variance by Gibbs steps; priors `Normal` or flat on the coefficients, `Uniform`, truncated `Normal` or `Beta` on
  each partial autocorrelation, inverse gamma on the variance; `Bayes(likelihood="conditional")` (a new last field)
  for exact conditional AR steps. `FittedBayesARMA` adds density forecasts (see Forecasting and evaluation). Posterior
  means within three posterior sd of SARIMAX's maximum likelihood on 400 periods; the conditional AR(2) matches the
  normal-inverse-gamma posterior. The equation dialog's AR and MA orders now show for Bayes.
- **Intervention regressors in formulas:** `pulse("2024Q1")`, `step("2024Q1")` (`step(x)` of a number is still the
  Heaviside step), `ramp(start[, end])`, `temporary(date, decay=d)` and `seasonal_pulse(date)`; `intervention(kind,
  date, index)` gives one as a series.
- **Interventions with ARIMA errors and transfer functions.** `SARIMA(..., interventions=[...])` (Interventions on the
  Seasonal ARIMA dialog), whose forecasts extend them; `TransferFunction` with `Transfer(input, num, den, delay)`, by
  exact maximum likelihood: the effect path, long-run gains, half-lives, the counterfactual, and forecasts that carry
  the effect as it unwinds. Estimate → Time series → Transfer function (intervention model)…; Forecast takes it.

### Nowcasting

- **Nowcasts with bands.** `nowcast_density` on `FittedDynamicFactor`, `FittedBridge` and `FittedMIDAS` gives a
  `NowcastDensity`: the nowcast, its standard error, an interval, and `log_score`, `crps`, `pit` and `scores` against
  the outturn. The factor model's variance equals `DynamicFactorMQ`'s `var_pred_mean` (1e-10); the bridge's adds the
  AR-filled months' uncertainty by the delta method to OLS's `se_obs`. The factor model's window has a Nowcast tab.
- **Block factors in the dynamic factor model:** `DynamicFactor(..., factors={series: [blocks]})`, equal to
  `DynamicFactorMQ` with the same blocks; Factor blocks on the dialog.
- **The factor model's full sample:** `DynamicFactor(..., full_sample=True)` starts in the first month any series has
  data (Keep each series' full history, under Advanced); the default is unchanged.
- **Nowcast backtests by release day (`nowcast_backtest`)**: each quarter nowcast on a grid of days around its end
  from the data as known on each day, re-estimated each day or less often (`reestimate=`); RMSE and MAE by horizon
  against an AR(1) or mean benchmark with Diebold–Mariano tests, and `as_backtest()`. For `Bridge`, `MIDAS`,
  `DynamicFactor`, `QuantileBridge`, `TargetedPredictors` or a function; `workers=` runs in processes. A series made
  by `with_series` without a publication lag of its own is published with its sources (in these functions only).
  Estimate → Mixed frequency → Nowcast backtest by release day….
- **Nowcast tracking (`nowcast_tracking`)**: one quarter's nowcast day by day, each change split into the news of
  every new figure (chained factor-model news, by series or group), revisions and re-estimation, adding up exactly;
  the tracking chart. Bridge equations and MIDAS split changes into new data and re-estimation. `weekly=` (a new last
  argument) makes weekly and daily series monthly on each day. Estimate → Mixed frequency → Track a nowcast….
- **Masks and outliers.** `DynamicFactor(mask=, outliers=, outlier_method=)` sets chosen periods and outlying values
  to missing before EM (equal to `DynamicFactorMQ` on that data, 1e-10), recorded in `masked`, the summary, a Masked
  tab and the provenance; `Bridge(mask=)` and `MIDAS(mask=)` drop masked quarters from the sample. Masked periods
  under Advanced on all three dialogs. Defaults unchanged.
- **Real-time backtests.** `nowcast_backtest(..., vintages=)` uses on each day the vintage published by then (recorded
  in a `vintage` column and the provenance); `outturn=` (a new last argument) scores against `"latest"` (the default),
  `"first"` or the k-th release, derived targets recomputed in each vintage.
- **Quantile nowcasts and growth at risk (`QuantileBridge`, `nowcast_quantiles`)**: quantile regressions on monthly
  indicators (bridge or U-MIDAS form), the skewed t matched to the quantiles as in `growth_at_risk` (Adrian,
  Boyarchenko and Giannone 2019): growth at risk, expected shortfall and the density (`QuantileNowcast`);
  `form="umidas"` for each month of the quarter.
- **Targeted predictors (`TargetedPredictors`, Bai and Ng 2008)**: hard thresholding, least angle regression or the
  elastic net (`[ml]`), then a factor model or bridge; reselected at each estimation in a backtest (`selected()`).
- **Weekly and daily data (`weekly_to_monthly`)**: complete months' means up to the ragged edge and a month-to-date
  (`name_mtd`) series, as known on a day; `nowcast_backtest(weekly=)` (a new argument) does it afresh each day.
- **A mixed-frequency BVAR (`MixedFrequencyBVAR`, Schorfheide and Song 2015)**: a monthly VAR with the quarterly
  variables' months latent, the Minnesota prior of `pymetrix.bvar` (fixed, or chosen by the marginal likelihood) and a
  simulation smoother that imposes the quarterly averages exactly; `nowcast`, `nowcast_density`, `predictive_draws`.
- **A headless nowcast refresh (`nowcast_refresh`, `pymetrix-nowcast refresh`)**: from a TOML or JSON specification,
  each quarter's nowcast, band and change since the last run (split into news, revisions and the rest) appended to a
  CSV or Parquet store, with a Markdown report; for cron or a scheduled CI job (an example workflow in the guide).

### Forecasting and evaluation

- **Density scores for nowcast backtests.** `nowcast_backtest` records a quantile model's quantiles and skewed t
  (`NowcastBacktest.densities`, a new last field) and scores them by `quantile_scores` (pinball loss and coverage by
  horizon), `density_scores` (CRPS, log score, PITs) and `pit`.
- **Density forecasts from Bayesian ARMA models.** `FittedBayesARMA.posterior_predictive`, `forecast(dynamic=True)`
  (mean, sd, median and interval from the predictive draws), `fan_chart`, `replicates` and `predictive_checks`
  (posterior predictive p-values).

### Inference and model selection

- **Specification sensitivity (`specification_grid`).** Refits an `Equation`, `VAR`, `VECM` or `LocalProjection` (or a
  fitted one) for every combination of lags, samples (spans, `Windows("rolling", 40)`), deterministic terms, rank,
  identification, controls, estimator or any field, and reports one quantity from each (a coefficient, a response, a
  long-run effect, a forecast or a function). `SpecificationResults`: a table with criteria and checks, `summary`,
  `by_dimension`, the specification curve (`curve`; Simonsohn, Simmons and Nelson 2020) and `fan`; `workers=n`. Each
  estimate equals its specification fitted directly to 1e-12. Estimate → Model selection → Specification sensitivity…,
  Next ▸ from an equation, VAR, VECM or local projection; a help topic and task page 18.
- **General-to-specific selection (`gets`)**, as Autometrics and R's gets: a multi-path search from a general model,
  each deletion checked by the encompassing F test and a diagnostic battery, with backtracking, and the terminal
  models chosen by BIC, AIC or Hannan-Quinn. Options: `t_pval`, the diagnostics (Breusch-Godfrey's F and ARCH by
  default; Jarque-Bera, White, Breusch-Pagan, RESET) and their level, terms to keep, the criterion, the most paths; a
  diagnostic the general model fails is dropped with a warning. `GetsSelection` holds the final fit, every path's
  deletions and the terminal models. Estimate → Model selection → General to specific (GETS)…, and Next from a fitted
  equation.
- **Indicator saturation (`isat`)**: impulse (IIS) and step (SIS) indicators for every date, selected by GETS in
  blocks; the retained outliers and breaks, a figure, and the final equation with `pulse("date")` and `step("date")`
  terms. Estimate → Model selection → Indicator saturation (outliers and breaks)….

### Bootstrap

- **Bootstrap bands for VARs and VECMs (`Bootstrap`, `bootstrap=`).** One settings object for `FittedVAR.irf`, `girf`,
  `fevd` and `historical_decomposition` and `FittedVECM.irf`: residual, wild (Gonçalves and Kilian 2004), block
  (moving or stationary), parametric or pairs draws, Kilian's (1998) bias correction, recursive or fixed design,
  percentile or Hall intervals, explosive draws kept or redrawn, `workers=n` with the same bands. A VECM keeps its
  rank and relations. Every banded result carries a `BootstrapReport` (`irf.bootstrap`; draws, failures, explosive
  draws) in its provenance, notes and a Bootstrap tab; a VAR's FEVD has bands for the first time. `IRF`, `FEVD` and
  `Decomposition` gain `bootstrap` (IRF and FEVD also `provenance`) as last fields. Draws equal a hand-written loop to
  1e-12; 90% bands cover 84% (residual) and 83% (wild) in a Monte Carlo with T = 100, and under GARCH errors 73%
  (wild) against 68%. A Bootstrap group under Advanced in Impulse responses…, Variance decomposition… and Historical
  decomposition…; a help topic; the design note `docs/design/bootstrap.md`.
- **Bootstrap for local projections and single equations.** `LocalProjection.fit(data, bootstrap=...)` draws every
  horizon together (wild, as Montiel Olea and Plagborg-Møller 2021; block; pairs; residual), state-dependent
  projections too, not panels or LP-IV; `se` stays analytic, with a `bootstrap se` column and the report
  (`FittedLocalProjection.bootstrap`, a new last field). `FittedEquation.bootstrap(kind="pairs", draws=999, ...)`
  bootstraps an OLS fit's coefficients (pairs, residual, wild or block) into a `CoefficientBootstrap` table with
  percentile, Hall's and bootstrap-t intervals; `Bootstrap(interval="studentized")` is new (VARs and VECMs refuse it).
  Draws equal hand-written loops to 1e-12; coverage in docs/validation.md. A Bootstrap group in Local projections…,
  and Estimate → Bootstrap intervals…, a Next step after an equation. Phase 2 of the design note.

### Data and connectors

- **Release calendars (`ReleaseCalendar`)**: the day each figure was published, by series or by release, from a table,
  fixed lags or ALFRED's vintage dates. `as_of(..., calendar=)` uses it (fixed lags give exactly today's `as_of`), and
  so do `nowcast_backtest` and `nowcast_tracking` (news by release, `step=0` on release days); `between`, `upcoming`,
  `release_days`.
- **ALFRED vintages and revision analysis.** `read_vintages("GDPC1")` reads every vintage of a FRED series (a FRED API
  key, never kept) into a `VintageTable` (`as_of`, `release(k)`, `first_release`, `latest`, `triangle`, `transform`).
  `revision_analysis`: revision statistics, Mankiw and Shapiro's news and noise regressions (equal to statsmodels OLS,
  1e-10) and a revision-triangle figure.
- **Transformation codes (`apply_tcodes`)**: FRED-MD's codes 1 to 7 per series, from a mapping or a FRED-MD file's
  Transform row (`read_tcodes`), each series keeping its metadata and recording its code; `tcode_transform` does one.

### App and dialogs

- **Dialogs for the newer nowcasting tools.** Estimate → Mixed frequency gains Quantile bridge equation (growth at
  risk)…, Quantile nowcast and growth at risk…, Targeted predictors…, Mixed-frequency BVAR…, Weekly to monthly…,
  Vintages from ALFRED… (the API key from `FRED_API_KEY` or File → Browse series…, never in the step's code), Revision
  analysis… and Release calendar from a table…; Data → Transform gains Apply transformation codes…. Each records its
  API call, so the code replays to the same result (tested), with Next ▸ steps between them and display names and
  icons. The bridge equation and MIDAS dialogs gain Masked periods under Advanced.
- **Dialogs for the other new tools:** Generalised impulse responses…, Choice model margins…, Choice model IIA test
  (Hausman-McFadden)…, Specification sensitivity…, General to specific, Indicator saturation, Transfer function,
  Bootstrap intervals…, and the Bootstrap groups; see each entry above.
- **How do I… pages:** Nowcast GDP (the data as known on a day, a block factor model, the band, the news, and growth
  at risk); estimate the effect of a policy change like a VAT increase (page 17); check whether a result survives
  other specifications (page 18).
- **Known gaps** has a Nowcasting section.

### Fixed

- `FittedBridge.provenance` was defined twice; the later definition (which failed for an equation without provenance)
  is gone, and the documented one, which returns None then, is kept.

### Faster

- **The panel (Chamberlain) conditional logit's recursion** runs in numpy over every group and subset size at once, in
  log space: long groups are many times faster, the numbers the old recursion's to about 1e-12.

### Deprecated

- **`pymetrix.simulation.Bootstrap`** (with `reps`) warns and gives `pymetrix.Bootstrap` with `reps` as `draws`;
  settings saved with it are read as `pymetrix.Bootstrap`. Use `pymetrix.Bootstrap(kind, draws=...)`.

## 0.1.0a22: microeconometrics, forecast uncertainty, survival and inference (29 November 2026)

### Changed results

Four changes give different numbers from 0.1.0a21 for the same call; each is described in full below.

- **Marginal effects in models with `x^2`, `x*z` or `log(x)` terms** now go through every term the variable appears in,
  as Stata's `margins` (before, each term was varied on its own; `marginal_effects(..., terms=True)` still gives those
  numbers). Models whose terms are all plain variables give exactly the numbers they did.
- **`GARCH(dist="skewt")` and `dist="ged"`** are now estimated natively instead of through `arch` (`backend="arch"`
  still uses it): the same model, with estimates that agree with arch's to about 1e-4; multi-step forecasts of a GJR
  model with skewed-t errors use the distribution's own share of variance below zero, where arch assumes one half.
- **`x == na` and `x != na` in formulas** are 1 or 0 (is x missing), as EViews' `x = na`, where they were missing
  everywhere; a dataset with a series named `na` now raises an error in a formula that uses `na`.
- **Cox models with entry times** (`cox_ph(..., entry=...)`): robust and clustered errors are Lin and Wei's sandwich
  from the correct risk sets, a subject is at risk in (entry, stop] (estimates change where an entry time equals an
  event time), and an entry equal to the duration is an error; without entry times, robust or clustered errors that
  statsmodels left NaN are now finite.

### New

- **Fix that changes results: Cox models with entry times (`cox_ph(..., entry=...)` without `id=`).**
  - Robust or clustered errors: standard errors were statsmodels' (whose score residuals keep rows that have not yet
    entered in the risk set: a subject whose (entry, stop] holds no event time stays at risk at every earlier event
    time); they are now the Lin–Wei sandwich from the correct risk sets, the one the `id=` (counting-process) path
    already used, each subject its own cluster unless `cluster=` is given. On the data of
    `test_entry_strata_and_clusters_against_statsmodels` (300 subjects, entry times, three strata, Efron's ties),
    clustered by firm: age 0.0882 before, 0.0886 now; treated 0.1495 before, 0.1507 now (robust: 0.0819 and 0.1523
    before, 0.0818 and 0.1522 now). Where every subject is at risk at some event time the two agree to rounding.
  - Point estimates where an entry time equals an event time: a subject is now at risk in (entry, stop], as R's coxph
    and Stata's stcox (statsmodels' PHReg counts it at risk at its own entry time; pymetrix moves each entry to the
    next float, as the `id=` path does). With entries on event times (`_late()` in the survival tests, 200 subjects),
    the treated coefficient was -0.6028 (robust s.e. 0.1918) and is now -0.5991 (0.1912); age is 0.5607 either way
    (s.e. 0.1255, now 0.1257). Entry times strictly between event times give the same estimates as before.
  - An entry time equal to the duration is now an error (such a subject is never at risk; R's coxph refuses it too).
  - Without entry times the fit is statsmodels' PHReg, bit for bit, except where its robust or clustered errors were
    NaN: a subject censored before its stratum's first event time leaves statsmodels' score residual undefined (it is
    zero), and those errors are now Lin and Wei's sandwich, finite.

- **Survival analysis, completed.** After Cox's model, `fit.survival_curves(at={"age": [40, 60], "treated": [0, 1]})`
  (or `cox_survival_curves`) gives S(t | x) = exp(-H0(t) exp(x'beta)) at every combination of the values (others at
  their means), Breslow's baseline, with pointwise intervals from Tsiatis' delta-method variance and each profile's
  median; a step figure. `cox_ph(..., entry="start", id="subject")` takes time-varying covariates in counting-process
  form: each spell is at risk in (start, stop], as R's coxph and Stata's stcox (statsmodels' PHReg counts a spell at
  risk at its start, which double-counts subjects at a cut on an event time; pymetrix moves the starts to the next
  float), and robust errors cluster on the subject with score residuals over the right risk sets (statsmodels'
  sandwich keeps a row at risk before its entry). Kaplan-Meier results carry the Nelson-Aalen cumulative hazard with
  Aalen's errors and log-scale intervals (`cumulative_hazard()`, `plot_hazard()`, a tab). `duration_model` fits the
  exponential, Weibull, log-normal and log-logistic by maximum likelihood, in accelerated-failure-time form and, for
  the Weibull and exponential, proportional-hazards form, with censoring and delayed entry; it reports coefficients,
  sigma and the shape, standard errors, log likelihood and AIC, and predicts medians, means, survival and hazards, with
  survival and hazard curves at profiles. `cumulative_incidence` gives Aalen-Johansen cumulative incidence functions of
  competing risks with the delta-method (Greenwood-type) variance. In the app: **Estimate → Microeconometrics → Cox
  survival curves…** (also Next ▸ after a Cox fit), **Parametric survival (duration model)…** and **Competing risks
  (cumulative incidence)…**, and Subject (spells) on the Cox dialog. Checked against statsmodels (PHReg's baseline and
  likelihood, a Poisson GLM with offset, SurvfuncRight), scipy.stats' fits and distributions, and by hand.

- **Regression inference.**
  - HC2 and HC3 with absorbed fixed effects: `Equation("y ~ x + fe(firm)").fit(data, method=OLS(cov="hc3"))` now
    uses the leverage of the regression with the effects as dummies (the demeaned regressors' plus 1/n_g for one
    `fe()` term, exactly; for several, from the dummies' sparse matrix, up to 5000 levels in all) instead of
    refusing. Checked against statsmodels' HC2 and HC3 on the dummy regression, to 1e-10.
  - Cribari-Neto's HC4 and HC5 (`cov="hc4"`, `"hc5"`; Standard errors in Estimate → Equation…), as R's
    `sandwich::vcovHC(type="HC4")` and `"HC5"`, for OLS (weighted, restricted, with `fe()`) and `pymetrix.ols`.
  - A fit with restrictions (`OLS(restrictions=...)`, `IV(restrictions=...)`) reports the test of them: the Wald test
    of R b = r on the unrestricted fit, with the fit's kind of standard errors, in its summary and statistics
    (`restrictions_f`, `restrictions_f_pvalue`, `restrictions_wald`, `restrictions_wald_pvalue`, `restrictions_q`,
    `restrictions_df`). Equal to statsmodels' `f_test` on the unrestricted OLS.
  - Breusch-Godfrey reports its F form in the result's details (`F`, `F df`, `F p-value`), equal to statsmodels'
    `acorr_breusch_godfrey`; `presample="drop"` (new, last; the default `"zero"` is unchanged) drops the first
    `lags` observations instead of setting their lagged residuals to zero.
  - The omitted-variables test (EViews' `testadd`): `omitted_variables(eq, data, "x2, x3[-1]", method=...)` fits the
    equation and again with the added regressors on the same observations, and reports the Wald F (the method's own
    standard errors), Wald chi-squared, likelihood-ratio and LM forms as a TestResult. Equal to statsmodels'
    `compare_f_test`, `compare_lr_test` and `compare_lm_test`. In the app: **Test → Omitted variables (add
    regressors)…**, and **Next → Omitted variables…** from a fitted equation.
  - The complementary log-log link: `family=CLogLog()` for 0/1 outcomes and `OrderedCLogLog()` for ordered ones, by
    `ML`, with predictions and margins; families cloglog and ordered cloglog (new, last in the list) in Estimate →
    Equation…. Equal to statsmodels' GLM `Binomial(link=CLogLog())` fitted by Newton and its `OrderedModel` with
    `distr=gumbel_l`. EViews programs' `binary(d=x)` and `ordered(d=x)` are now translated to them (with a note to
    verify); `censored(d=x)` stays a gap.
  - Shift-share IV clustered by region: `shift_share(..., region_clusters="state")` (new, last) adds errors
    clustered across groups of regions beside the robust, AKM and BHJ ones, equal to pymetrix's IV with
    `cov=Cluster("state")`; `se="cluster"` makes the coefficient carry them. In the dialog: Region clusters.
- **Comparing with the missing value.** `x == na` in a formula is 1 where x is missing and 0 elsewhere, never
  missing (EViews' `x = na`), and `x != na` the reverse, in data, derived series and models alike; other
  comparisons with `na` stay missing. Before, `x == na` was missing everywhere. A dataset with a series named `na`
  now refuses `na` in a formula, with a message to rename the series, instead of reading it silently as the missing
  value.
- **Stochastic simulation draws a system's coefficients jointly.** With `coefficients=True`, the equations of a
  system estimated together (SUR, 3SLS, FIML: `FittedSystem.model()`, or its equations in a `Model`) have their
  coefficients drawn together from the system's covariance, cross-equation blocks included, and a parameter shared
  between equations takes one value per draw. Equations fitted one at a time are drawn as before, from the same
  random stream. A system's equations carry the system's estimates in `extra["system_params"]` (with
  `extra["system_param_names"]`, the system's names of the equation's own coefficients).

- **Causal forests.** `causal_forest(data, outcome, treatment, modifiers, confounders=..., cluster=...)` estimates
  heterogeneous treatment effects by an honest, generalized-random-forest-style causal forest (Wager and Athey 2018;
  Athey, Tibshirani and Wager 2019) next to double ML: the outcome and treatment are residualised by cross-fitting
  with double ML's learners, honest trees (scikit-learn's CART on GRF's gradient pseudo-outcomes) give each
  observation's conditional average treatment effect (or partial effect, for a continuous treatment) out of bag with
  bootstrap-of-little-bags intervals, and the result gives the ATE and ATT from doubly robust scores, the best linear
  projection of the effect on chosen covariates (`blp`), the calibration test (`calibration`), variable importance and
  effects at new values (`predict`). Written natively on scikit-learn (the `[ml]` extra); no new dependency. In the
  app: **Estimate → Microeconometrics → Causal forest…**.
- **Double ML: the IV-type score, two-way clusters and sensitivity to omitted confounding.**
  - `double_ml(..., score="IV-type")` for the partially linear regression and IV models (Chernozhukov et al. 2018):
    g(X) = E[Y - theta D|X] is learned on Y - theta0 D, theta0 the partialling-out estimate on the same folds, as
    DoubleML does. The default stays the partialling-out score.
  - `cluster=["firm", "year"]`: two-way clustering (Chiang, Kato, Ma and Sasaki 2022). Each dimension's clusters are
    split into K folds, a test fold is a pair (K^2 in all), its learners train on observations sharing neither, and
    the variance is the multiway estimator, as DoubleML's. One cluster is unchanged. The result's `cluster_counts`
    gives the clusters in each dimension.
  - `dml_sensitivity(fit, cf_y, cf_d, rho, level, null, benchmark, data)` (or `fit.sensitivity()`; Estimate →
    Double ML sensitivity analysis, also a next step after double ML): Chernozhukov, Cinelli, Newey, Sharma and
    Syrgkanis's (2022) bounds on the effect under an omitted confounder, their one-sided confidence bounds, the
    robustness values RV and RVa, benchmarks against observed controls (the model refitted without each, same folds
    and learners) and a contour plot over cf_y and cf_d. For the partially linear regression (both scores) and the
    interactive model's ATE and ATT. A `DoubleMLSensitivity` result.
  - Checked against DoubleML 0.11.4 with the same folds and least-squares learners: the IV-type PLR and PLIV, the
    two-way clustered PLR, PLIV and IRM, and `sensitivity_analysis` and `sensitivity_benchmark`, to 1e-8 or better
    (IRM about 1e-5: our logit's tiny ridge). DoubleML's sensitivity standard errors come out swapped (lower for
    upper): it scales the score by +1/J, so ours use the bound's own influence function. A help topic update
    (*Double/debiased machine learning*).
- **Dynamic forecasts from regressions with a lagged target have standard errors, intervals and density scores.**
  `FittedEquation.forecast(..., dynamic=True)` used to give NaN standard errors for an equation without ARMA or GARCH
  errors. Where the equation is linear in the target's lags (`c ~ c[-1] + y`) they are now analytic: the shocks
  through the moving-average weights of the lag polynomial, plus the coefficients' uncertainty by the delta method
  along the forecast path (equal to statsmodels' `AutoReg` forecast standard errors with `coefficients=False`, after
  its SSR/n variance). Otherwise (`dlog(c) ~ dlog(c)[-1]`) they come from a stochastic simulation of the equation as
  a one-equation model, the interval from the draws' quantiles. New arguments, last: `uncertainty` (`"auto"`,
  `"analytic"`, `"simulation"`), `draws`, `seed` (0), `errors` (`"normal"`, `"bootstrap"`), `coefficients` (True:
  `False` leaves the coefficients' uncertainty out, of static forecasts too) and `unseen`. Static forecasts are
  unchanged. Backtests of such equations now have a predictive standard deviation and normal density scores (log
  score, CRPS, PIT) where they had none. The Forecast dialog gains Uncertainty, Errors and Coefficients under
  Advanced settings (Draws and Seed now apply to single equations too).
- **Prediction and forecasts with `C()` and `fe()` terms.** They were refused. A fit now keeps the levels of its
  `C()` and `fe()` terms and its estimated fixed effects (`extra["levels"]`, `extra["fixed_effects"]`: recovered from
  the fitted values on the estimation sample, several `fe()` terms split by alternating projections). `predict` and
  `forecast` rebuild the dummies for new rows and add the effects; in the sample they reproduce the fitted values,
  and the forecasts and intervals equal statsmodels' `get_prediction` with `C()` in a formula. A `C()` level the fit
  did not see is a `SpecificationError` naming it; an `fe()` level gives a missing value (`unseen="nan"`, the default)
  or an error (`unseen="raise"`). Dynamic forecasts work for such equations when they are linear in the target's lags.
  Fits made before this change have no levels kept: estimate them again to predict.
- **Backtests of Logit and Probit probability forecasts.** `backtest` (Forecast → Backtest…) of a logit or probit
  equation used to fail; it now forecasts the event's probability at each origin from the re-estimated equation and
  the regressors in each target period. Each row has the log score of what happened (`density` is
  `"probability"`), its squared error is the Brier score, so the Diebold-Mariano test with squared loss compares
  Brier scores. New `Backtest` methods: `probability_scores` (Brier, the base rate's, the Brier skill score, log
  score, ROC area by variable and horizon; equal to `binary_scores` on the same forecasts) and `probability_accuracy`,
  `calibration` and `calibration_table` (equal-width bins: count, mean forecast, share of events) and
  `plot_calibration` (the reliability diagram). The result window gains Probability scores, Calibration and
  Reliability tabs for such backtests.
- **Posterior forecasts can draw measurement errors.** `Posterior.forecast(..., measurement_errors=True)` (Model →
  Forecast from estimated model…, Measurement errors under Advanced settings) adds to each draw's observed series a
  path of measurement errors from that draw's measurement-error covariance (the map's `errors` and `error_corr`,
  estimated or given), before any raw series is rebuilt from them, so the bands are those of the data. Off by
  default: earlier forecasts are unchanged. Not with OccBin (refused).

- **Bootstrap bands for a point-identified VAR's historical decomposition.** `FittedVAR.historical_decomposition(
  draws=n)` under Cholesky, long-run, A-B, max-share or news identification now gives bands from the parametric
  bootstrap that gives `irf`'s bands (it refused before): each replication's re-estimated coefficients, deterministic
  terms and impact matrix applied to the data, so every replication's parts still add up to the data. The point
  decomposition is unchanged, and so are the bands of Bayesian VARs and sign-identified sets. The Historical
  decomposition dialog's Draws now reaches it. VECMs still have no bands.
- **Generalised variance decompositions for quantile VARs.** `FittedQuantileVAR.fevd(periods, generalised=True)` gives
  Pesaran and Shin's (1998) generalised forecast-error variance decomposition of the quantile system, each row
  normalised to add up to one (Diebold and Yilmaz 2012), as Ando, Greenwood-Nimmo and Shin's quantile connectedness
  uses it; it does not depend on the variables' order. The default stays Cholesky. In the app: Estimate → Variance
  decomposition…, Generalised (order-free), for a quantile VAR (`VarianceDecomposition(generalised=True)`).
- **Monte Carlo standard errors for Bayesian VARs and DSGE posteriors, and for posterior quantiles.** `mcse()` on a
  Bayesian VAR (`FittedBVAR`), a DSGE posterior (`Posterior`, from `mcmc()`, NUTS or SMC) and a Bayesian single
  equation gives a table of each parameter's posterior mean, standard deviation, effective sample size and the Monte
  Carlo standard errors of its mean and of its quantiles (5%, 50% and 95% by default; `quantiles=`), from the draws'
  autocorrelations (`method="ess"`) or batch means (`method="batch"`, Flegal and Jones 2010). A quantile's error is
  the standard error of the share of draws below it (the indicator's effective sample size, or its batch means)
  times the derivative of the draws' quantile function (Flegal and Jones 2011; Bofinger's bandwidth). A Bayesian
  VAR's table includes its hyperparameters when GLP sampled them. The DSGE posterior's summary gains an MCSE column
  (of the mean) after `eff. draws`, and a Bayesian VAR's summary a note with the largest error relative to the
  posterior standard deviation; their result windows (and a DSGE-VAR's) gain a *Monte Carlo errors* view. New
  functions in `pymetrix.models.bayes`: `mcse_batch`, `ess_quantile`, `mcse_quantile` and `monte_carlo_errors`.
- **The lag decay as a GLP hyperparameter.** `GLP(decay_hyperprior=True)` estimates the Minnesota prior's lag-decay
  exponent with the other hyperparameters, under a gamma hyperprior (`decay_mode` 1, GLP's fixed value, and
  `decay_sd` 0.5; searched in [0.01, 4]), at the posterior mode or by MCMC with them; the fitted decay is reported
  among the hyperparameters (and their draws) and is used by conditional forecasts that update the posterior. The
  default is unchanged (the decay fixed at `decay`). In the app: Estimate → VAR…, Bayesian, Hierarchical, Estimate
  the lag decay (`FitVAR(hyper_decay=True)`).
- **Skewed-t and GED errors for GARCH and ARMA-GARCH, natively.** `GARCH(dist="skewt")` (Hansen's 1994 skewed t,
  shape parameters `eta` and `lambda`) and `GARCH(dist="ged")` (the generalised error distribution, shape `nu`), each
  standardised to variance 1, are now estimated by pymetrix's own likelihood, with the shape parameters reported with
  standard errors; ARMA errors with GARCH variance take them too (they were refused). Their forecasts' bands use the
  distribution's own quantiles (asymmetric for the skewed t), and a GJR term's expectation uses the skewed t's own
  share of variance below zero rather than one half. The parameters keep arch's names and order, so results are as
  before (log likelihoods agree with arch's to 1e-5 on simulated returns); `backend="arch"` still uses arch, and the
  native path no longer needs it. New functions `std_logpdf`, `std_ppf` and `negative_share` in
  `pymetrix.estimation.timeseries` give the standardised densities and quantiles. The arch backend's help text now
  reads "our implementation or the arch package".
- **Margins, as Stata's `margins`.** `marginal_effects(fit, at={"age": [30, 40, 50], "female": 1})` gives effects at
  chosen values, one row per profile, the other variables at their observed values (or at their means with
  `atmeans=True`); `change={"income": (10, 20), "educ": 1, "age": "sd"}` gives discrete changes between two values,
  by an amount or by one standard deviation; `dydx=` picks the variables and `contrast=True` adds each profile less
  the first (the effect of x at z = 1 less at z = 0) with its standard error. `predictive_margins(fit, at=...)`
  gives the predicted outcome itself. Effects are now with respect to the variables the terms are built from: in
  `y ~ x + x^2 + x*z` the effect of x goes through all three terms (the design is rebuilt from the equation's own
  expressions; `data=` for a variable that is not a term on its own, as w in `log(w)`). **This changes the default
  results of models with such terms** (before, x and x^2 were each varied on their own, which `terms=True` still
  gives); models whose terms are all plain variables give exactly the numbers they did. Linear equations now have
  margins too (the identity link) where `marginal_effects` refused them. `clogit_effects` takes a change between two
  values, `changes={"cost": (2, 4)}`. In the app: **Estimate → Margins…**, also offered after an equation. Checked
  against statsmodels' `get_margeff` and the closed forms for squares and interactions.
- **Heterogeneous-agent models: a new plugin, `pymetrix-ha`** (`packages/pymetrix-ha`, 0.1.0a1; `pymetrix[ha]`, not in
  `[all]`: it brings numba). It wraps sequence-jacobian 1.0 (Auclert, Bardóczy, Rognlie and Straub 2021), phase 1 of
  docs/design/heterogeneous-agents.md, in code only:
  - `HAModel` over sequence-jacobian's blocks, with the calibration, steady-state and equilibrium problems and AR(1)
    shocks; the blocks are checked when the model is made.
  - Its results are pymetrix objects. The steady state (`HASteadyState`) is a table with its checks; block and
    general-equilibrium Jacobians are arrays by output and input. Impulse responses are an `IRF`; a nonlinear
    perfect-foresight transition is a `Solution`, with the linear one beside it.
  - Every tolerance is passed explicitly (`HAOptions`, the library's own defaults), and the library's printing is
    kept in provenance. Provenance also records the grids and each block's source fingerprint.
  - Blocks run by `exec`, which the library cannot read, work through `blocks_from_source`.
  - The Krusell-Smith example reproduces the numbers the package's notebook prints, and equals the library called
    directly. A help topic, *Heterogeneous-agent models*.
- **Extension API 1.11** (additive): **`pymetrix.translation`**, the translation framework, for a plugin that
  translates programs written for other software (docs/design/r-translator.md, phase 0). The EViews plugin's
  translator machinery that is not about EViews moved into core: the intermediate representation a statement
  becomes, the report with a row per line (`ReportRow.source`; its column named by the language), `Translation`
  (subclassed per language: its steps' source and project key), the readable script, steps mode, the outcome and its
  statuses, the name allocator, the translation panel (`PanelSpec`, `translation_panel`) and checks for a front
  end's tests (`pymetrix.translation.testing`). `Def` gains `result`, the one value a function returns.
  `pymetrix.translation` is a stable module (`pymetrix.extension.STABLE`); `Translation`, `TranslationReport`,
  `TranslationOutcome`, `TranslationPanelSpec` and `translation_panel` are also in `pymetrix.extension`. The help
  topic "Writing a translator for another language" and `examples/translation_toy.py`, a toy language of two
  statements, show a front end end to end. `pymetrix-eviews` now builds on it, with no change in what it does (its
  modules keep their names; `ReportRow.eviews` stays). `plugins.API` is now `"1.11"`.
- **HC0, HC2 and HC3 standard errors, and a time axis from a first period** (R's `vcovHC` and `ts`). `OLS(cov="hc3")`
  (and `"hc0"`, `"hc2"`; Standard errors in Estimate → Equation…) gives R's `sandwich::vcovHC` default; `"white"` is
  still HC1, and no default changed. HC2 and HC3 are for linear OLS, weighted or restricted; HC0 also for IV.
  `Dataset.from_frame(df, start="1990Q1", freq="Q")` dates a frame without dates one period per row, as
  `ts(x, start = c(1990, 1), frequency = 4)`; `Dataset.read` takes the same `start=` for CSV and Excel files, as
  does File → Load data… (Dates start at). A statsmodels result imported with HC0, HC2 or HC3 now says so in its
  summary, not "White (HC1)".
- **Prior stability mapping** (Model → Analysis → Stability mapping…, `stability_mapping`): global sensitivity
  analysis of a linearised model, as Dynare's `dynare_sensitivity` (Ratto 2008). Parameters drawn from their priors
  are classified as determinate, indeterminate, explosive, without a steady state or without a solution, and each
  parameter's Smirnov test (SciPy's `ks_2samp`) compares its determinate draws with the others; the results show the
  shares, the tests and each parameter's cumulative distributions. A steady state whose residuals are not numbers
  (the log of a negative value) is now refused, where it was accepted before.
- **Dynare files: correlated measurement errors, generalised priors, Dynare 6's macro operations.** `corr y, c = r`
  (or a covariance) on two observed variables in a shocks block is the correlation of their measurement errors, used
  by the Kalman filter, estimation and its analytic gradient; `corr y, c, ...` in `estimated_params` estimates it
  (`corr_y_c`; for any model, `MeasurementMap(error_corr=...)`, estimated when `corr_<series>_<series>` is named).
  Priors with a third and fourth parameter are Dynare's generalised distributions (`GeneralisedBeta`,
  `ShiftedGamma`, `ShiftedInvGamma1`, `ShiftedInvGamma2`; a normal's are bounds), and `prior_trunc` bounds the
  parameters by their priors' quantiles. The macro processor reads set operations on arrays (`|`, `&`, `-`, `*`,
  `^`), type tests, casts, `sum`, `gamma`, `erf`, `normcdf`/`normpdf` and `@#line`. Two changes to what macros write:
  `@{...}` writes numbers to 15 significant digits and strings inside arrays without quotes, and `==` compares type
  and value (`1 == true` is false), as Dynare 6.0's preprocessor does. Checked against Dynare 6.0's likelihood,
  prior densities, prior bounds and preprocessor.
- **Third-order perturbation.** `solve(order=3)` on a template, a Dynare or an IRIS model (or `third_order(model,
  shocks, shock_sd)`) gives Dynare's `stoch_simul(order=3)` decision rules: the cubic terms and the corrections for
  risk to the responses to states and shocks (ghxxx, ghxxu, ghxuu, ghuuu, ghxss, ghuss). Simulations are pruned
  (Andreasen, Fernández-Villaverde and Rubio-Ramírez 2018) unless `pruning=False`; responses start from the
  stochastic steady state or a given state, and are generalised with `replications`; `moments()` simulates. Every
  term, and simulated paths, agree with Dynare 6.0's to about 1e-13. In the app: Model → Solution → Second-order
  solution…, Order 3. Not estimated at third order.
- **Reading part of a large Parquet file.** `Dataset.read("big.parquet", columns=[...], where="year >= 2015", span=(...))`
  reads only the columns asked for and, through `pyarrow.dataset`, skips the partition folders (a folder partitioned
  as `year=2010/country=DEU/` reads too) and row groups whose statistics rule the condition out; the condition is
  pymetrix's row-condition syntax, pushed down where it translates (comparisons, `in [...]`, and/or) and applied
  exactly afterwards, so the rows are those reading everything and selecting gives. The load's provenance records the
  filter pushed down, what was applied after reading, and the rows and row groups read against those in the file.
  `pymetrix.io.scan(path)` gives the rows, row groups and each column's type, min, max and missing values from the
  metadata only. File → Load data… on a Parquet file over 100 MB shows Part of a large file (columns, Rows where,
  From, To). Projects save a selection as read; untick Keep a copy in the project (`embed=False`) to keep only the
  file's path and fingerprint, and opening refuses a changed file (`load_project(path, changed_data="read")` reads
  it as it is).
- **LightGBM and XGBoost learners, SHAP values and conformal intervals.** `LightGBM()` and `XGBoost()` (extras
  `[lightgbm]`, `[xgboost]`) fit equations as the scikit-learn learners do, on one thread in the libraries'
  reproducible modes, and are double ML's learners `"lightgbm"` and `"xgboost"`. `shap_values(fit)` or `fit.shap()`
  (extra `[shap]`) gives each regressor's contribution to each prediction: TreeSHAP for trees, exact or seeded
  permutation explainers otherwise. `conformal(fit, data, span)` gives split-conformal intervals for any estimated
  equation, conformalised quantile regression for boosted trees, and adaptive conformal inference for series that
  are not exchangeable. Estimate → Machine learning → SHAP values… and Conformal intervals…; a learner's Next ▸
  menu offers them, with Forecast… and Backtest….
- **Nested and mixed logits, Kaplan-Meier and Cox models.** `nested_logit(data, choice, regressors, nests=...)` fits a
  nested logit by full-information maximum likelihood in the form consistent with utility maximisation (RU2), with a
  lambda per nest or one shared, and the likelihood-ratio test of IIA (every lambda 1 is the conditional logit,
  exactly). `mixed_logit(..., random={"price": "lognormal", "time": "normal"}, panel="person", correlated=True)` fits
  a random-parameters logit by simulated maximum likelihood with Halton or seeded pseudo-random draws (the number of
  draws in `provenance.resolved`), with the coefficients' moments and each decision maker's conditional means. Both
  take the conditional logit's long data and give its marginal effects and elasticities. `kaplan_meier` (curves by
  group, intervals, medians, log-rank and weighted tests) and `cox_ph` (Breslow or Efron ties, strata, left
  truncation, robust and clustered errors, baseline survival, Grambsch-Therneau tests) wrap `statsmodels.duration`.
  In the app: **Estimate → Microeconometrics → Nested logit…**, **Mixed logit…**, **Kaplan-Meier survival…** and
  **Cox proportional hazards…**. Checked against Biogeme's and xlogit's recorded estimates, lifelines', statsmodels and
  the published Freireich leukaemia results.
- **The task pages from a result and from a dialog's help.** A result's Next ▸ menu lists, after its next dialogs,
  the How do I… pages that carry on from that kind of result (an equation: estimate and test it, check its forecast
  record, make a report; a VAR: estimate a VAR, run a forecast round, check its record...), each opening in the
  help. A dialog's help lists the pages whose steps open it, found from the menu paths the pages write.
- **`pymetrix[eviews]`** installs the EViews plugin with pymetrix, as `pymetrix[finance]` and the others do.
- **CI on Node 24.** The workflows use `actions/checkout@v5`, `setup-python@v6`, `setup-java@v5`, `cache@v5`,
  `upload-artifact@v6` and `download-artifact@v7`, the first versions that run on Node 24, before GitHub stops
  running Node 20.
- **The FRB/US tests no longer fix numbers of one release of LONGBASE** (they run only with `PYMETRIX_FRBUS` set):
  the optimal-control loss, the direction of the optimal funds rate in its first year and the size of the
  threshold rule's leak at liftoff changed with the Fed's current data; the first-order conditions, the threshold
  logic and the equations along each path are still checked.

## 0.1.0a21: the EViews plugin, more expression functions and task pages (27 November 2026)

- **Projects keep data from a data service as it was read; File → Refresh data… reads it again.** A dataset from
  File → Load from connector… (or Browse series…) was downloaded again whenever its project opened, so its numbers
  could change with the provider's revisions. It is now saved in the project, as a loaded file's data is, and opening
  uses that copy. File → Refresh data… (`Session.refresh`) reads chosen datasets again from their files or services,
  runs again the later steps that changed them in place (series generated or added), and recomputes what was computed
  from them (Automatic mode) or marks it out of date (Manual); it refuses a dataset that typed code changed, naming the
  step. Projects saved before keep downloading on opening until they are saved again.
- **Rounding, missing values, the calendar and random draws in formulas.** Expressions gain `round(x, n)` (halves
  away from zero, on the number as written: `round(2.5)` is 3, `round(1.005, 2)` is 1.01), `floor`, `ceil` and
  `log10`; the missing value `na`, `isna(x)` and `fillna(x, v)`; the conditional `iif(c, a, b)`, missing where c is;
  and, on data only, `year()`, `quarter()`, `month()`, `day()` (of each period's first day), `obsnum()` (within
  each entity) and the seeded draws `normrnd(mu, sigma, seed=s)` and `unifrnd(a, b, seed=s)`, from the generator
  `set_random_generator` chose. They work in Generate series, derived series (draws excepted: they are values, not a
  recipe), `data.eval` and regressors written in an equation; rounding, `iif` and the missing-value functions also
  in models, compiled and differentiated (rounding is flat, as `step` is); models refuse the calendar and draws.
  Dynare and IRIS exports write `log10` and refuse the rest. Other packages' names (`ceiling`, `ifelse`, `isnan`,
  `rnorm` ...) give a "did you mean" hint. The calendar and draws cannot be lagged or differenced in a formula
  (`d(year())`): make them a series first.
- **EViews: the new expression functions, random numbers and dates** (`pymetrix-eviews`, the core EViews reader).
  `@log10`, `@floor`, `@ceiling`, `@round`, `@isna`, `@nan`, `@iif` and `na` translate in series formulas and model
  text, and `@recode(c, a, b)` other than max/min is now `iif`. In data work only (models refuse them, saying why):
  `@year`, `@quarter`, `@month`, `@day`, `@obsnum`/`@obsid`, `@cumsum`, `@sumsby`/`@meansby`/`@minsby`/`@maxsby`,
  and `nrnd`, `rnd`, `@rnorm`, `@runif` as seeded `normrnd`/`unifrnd` (`rndseed n` gives n·1000 + 1, + 2 ...;
  translated with a note "to check"). EViews's date functions (`@dateval`, `@datestr`, `@dateadd`, `@datediff`,
  `@dtoo`, `@otod`) are worked out as the program's values by `pymetrix_eviews.dates`, so FRB/US's `dateshift`
  translates as written. `convert_expression` takes `data=` and `seed=`, and `render_eviews_expression` takes
  `data=` and `seeds=`; the EViews writer writes the new functions back.
- **How do I… task pages: the rest of the plan, and one for EViews programs.** Eleven more pages, each one task from
  start to finish in the app and in code, with the numbers to expect and the pitfalls (`src/pymetrix/howto/`): load
  data with Browse series; estimate a VAR, then impulse responses and a forecast; run a forecast round (baseline,
  judgement, a scenario, the store, the report); save, reopen and share a project and replay its script; seasonally
  adjust a series; bring an EViews model across, then check and solve it; run a script in the app; make a report;
  check a forecast's record (backtest); reconcile national accounts components to a total; and translate an EViews
  program, a page in the core help for a task of the `pymetrix-eviews` plugin, which it says how to install (its
  front matter names the plugin, and the index says the task needs it). Solving large backward-looking models moves
  from `docs/solving-large-models.md` into the same template as the task page "Solve a large backward-looking model";
  its separate summary topic (`large-model-solution`) is gone, as the help shows the page itself. The pages are
  numbered in the plan's order. A test runs every page's code (the connector page's against recorded responses, never
  the network; the EViews page's where the plugin is installed), runs its steps in the app as the dialogs' commands
  with the fields as the page names them, and checks the numbers it quotes against an independent calculation.
  Help text that named a dialog's fields by old labels now uses the dialogs' own: Hold only where given (was
  Partial), Error draws: The data's residuals (was Errors: sample) and Parallel processes (was Workers), and Model >
  Solution > Add factors; STL's trend smoother length is labelled Trend length (it read Deterministic terms).
- **Issue templates and a defaults page.** `.github/ISSUE_TEMPLATE` has forms for a bug report, a numerical
  discrepancy (the pymetrix version, the other tool and its version, the inputs, both outputs and the tolerance
  expected), a feature request and a validation case, beside the review-feedback form; `config.yml` sends security
  reports to the Security tab, as SECURITY.md asks. `docs/defaults.md` is the in-app help page on defaults that differ
  from EViews, Stata, statsmodels and linearmodels, written from it by `scripts/make_defaults_page.py`, and a test
  keeps the two the same; the README and the guide link it.
- **CI now that the repository is public.** Every push to `main` and every pull request run the tests; macOS (Python
  3.13) is back in the everyday set, and the `release` scope adds the installed wheel on macOS
  (`.github/workflows/tests.yml`, `docs/releasing.md`).
- **The first-party plugins go to PyPI at 0.1.0a1:** pymetrix-assistant, pymetrix-finance, pymetrix-guide,
  pymetrix-labbook and pymetrix-seasonal (`pip install --pre pymetrix-seasonal`, say). The finance plugin's README
  links to the repository with full addresses, so they work on its PyPI page.

- **A new first-party plugin, `pymetrix-eviews`: EViews workfiles through a bundle** (`packages/pymetrix-eviews`, data
  route 1 of `docs/design/eviews-plugin.md`). An export program, `pymetrix_export.prg`, run once in the user's own
  EViews, writes the open workfile as a bundle: each page's series as CSV and a JSON manifest (format version 1, with
  a JSON Schema) with the labels, units and sources, groups, samples, scalars, strings, matrices, value maps,
  equations with EViews's estimates, and models. `Dataset.read("macro.evbundle", page="quarterly")` reads a page,
  recorded and replayed like any read: dated (annual, quarterly, monthly, weekly, five- and seven-day), panel
  (balanced or not) and undated pages; NA and empty fields as missing; alpha series as text; value maps in
  `Variable.extra`; the rest in `meta.extra["eviews"]`. `eviews_objects(data)` gives the groups as selections, the
  samples, scalars, strings, matrices and models (read by `read_eviews`, their equations fitted to the page), and
  `compare_estimates(data)` refits each least-squares equation and sets pymetrix's estimates beside EViews's. What
  does not read is refused at its place: a folder without its manifest, a newer format version, a missing column,
  semi-annual and other frequencies pandas has no period for (`undated=True` reads those pages undated). **File →
  Import EViews workfile…** reads a bundle's pages (one `Dataset.read` line each; *Save the data as Parquet* reads them from
  Parquet copies, so the script replays without the plugin) or saves a copy of the export program. **The export
  program is experimental: it has never been run in EViews** (the project has no licence), and every point to check
  is marked `(verify)` in it; saving the workfile from EViews as CSV or Excel stays the supported way in. Running
  EViews through COM is later work.
- **EViews programs translated, phase 1: data work** (`pymetrix-eviews`, section 2 of `docs/design/eviews-plugin.md`).
  `translate_program("macro.prg", bundle="macro.evbundle")` reads a `.prg` and returns a `ProgramTranslation`: `.script`,
  readable Python using pymetrix's public API with each EViews line above what it became; `.report`, a row per line
  with text (translated, translated with a note, left out, error; the EViews text, the Python and the reason, with
  pymetrix's equivalent), `report.summary()` a `Table`; and `.run(session)`, the same work as recorded steps
  (`make_call`), with the script and the report kept in the project (`session.attachments["pymetrix-eviews"]`). Both
  come from one intermediate representation, and the tests require the script and the steps to give equal objects.
  Translated: `wfopen` (of the bundle, or of a CSV or Excel file saved from EViews, with `read_options`), `wfcreate`
  and `pagecreate` (`Dataset.empty`), `pageselect`; `smpl` (dates, `@first`/`@last`, offsets, `if` conditions, named
  samples) and `sample` (`Sample`, `with_sample`); `series`, `genr` and plain assignments through the core expression
  converter, within the current sample (`with_series(within=)`), a formula that uses its own series worked out period
  by period as EViews does; `series y` and `y = na`; `frml` (`derive`); `group` and `g.add`/`g.drop` (`data.series`);
  `x.label`, `x.displayname`, `x.setattr` (`with_info`); `rename`, `delete`, `x.fill(o=...)` (`edit`); scalars,
  `!` numbers and `%` strings as Python variables, worked out where they are known before the program runs, so
  `{%s}` and `{!i}` in names are put in; `@mean`, `@sum`, `@min`, `@max`, `@stdev`, `@median` and `@obs` as a scalar's
  value over the sample; `vector`, `matrix`, `sym` and `fill` (`Matrix`). Names follow the bundle reader's rules, and
  a Python word or pymetrix name gets `_v`. Estimation, tests and models (phase 2) and loops, `if` blocks,
  subroutines and `include` (phase 3) are left out with that reason, and so is what has no equivalent (graphs,
  tables, spools, display, databases, add-ins), each with the pymetrix way where there is one: nothing is dropped
  silently. The expression functions pymetrix lacks are listed in known gaps (`@year`, `@quarter`, `@month`,
  `@date`, `@obsnum`, `@round`, `@floor`, `@ceiling`, `@nan`, `@isna`, `@iif`, `nrnd`, `rnd`, ...); none was added
  to core. Checked on hand-written programs with every value worked out by hand, and on the Brillet and FRB/US
  programs with the count of each status fixed. Not in the app yet: translate in code.
- **EViews programs translated, phase 2: estimation, tests and models** (`pymetrix-eviews`, the phase 2 table of
  `docs/design/eviews-plugin.md`). `translate_program` now turns `ls`, `tsls`, `gmm`, `liml`, `arch`, `binary`,
  `ordered`, `censored`, `count`, `qreg`, `heckit` and `ardl` (as `equation eq.ls ...`, `eq.ls ...` or bare) into a
  fitted `Equation` (or `ARDL`) with the method the options map to: `cov=white` (HC1) and `cov=hac`, the older `h`
  and `n`, `ar(k)`/`ma(k)` terms (`errors=ARMA(...)`, `method=ML()`), instruments after `@` (`IV`, `GMM`, `LIML`),
  `arch(p,q)` with `tdist`, `ged`, `egarch` and `thrsh=` (`GARCH`, `EGARCH`), `d=l`/`d=n` (`Logit`, `Probit`,
  `OrderedLogit`, `OrderedProbit`), `censored(l=, r=)` (`Tobit`), `count(d=p|n)` (`Poisson`, `NegativeBinomial`),
  `qreg(quant=)` (`Quantile`), `heckit ... @ selection` (`Heckman`), `ardl(deplags=, reglags=, fixed, trend=, ic=)`.
  A list specification `y c x y(-1)` becomes `y ~ x + y[-1]` (`- 1` without `c`), an expression specification
  `y = c(1) + c(2)*x` an explicit form with parameters `c_1`, `c_2`; each estimate keeps its coefficient map
  (EViews's `c(i)` against pymetrix's coefficient), which later lines use: `eq.@coefs(i)`, `@stderrs`, `@tstats`,
  `@r2`, `@rbar2`, `@se`, `@ssr`, `@dw`, `@regobs`, `@logl`, `@ncoef`, `@aic`/`@schwarz`/`@hq` (per observation, as
  EViews), and `c(i)` after an estimation (the last one that fills `c`), as scalars' values. `var v.ls 1 4 y1 y2 @ c x`
  (`VAR`), `v.ec(case, rank)` (`VECM`); `system` with `append` and `@inst`, then `sur`, `3sls`, `fiml`, `tsls`
  (`System` with `SUR`, `ThreeSLS`, `FIML`, `TwoSLS`). Tests: `wald` (through the coefficient map, `eq.test("wald",
  ...)`), `testdrop`, `auto`, `hettest`, `archtest`, `reset`, `chow`, `hist`, `rls`; `x.uroot(adf|pp|kpss|dfgls|ers|np,
  ...)` (`data.test`) and `g.coint(a|c, lags)` (`data.johansen`). `eq.forecast`, `eq.fit` and `eq.makeresids` add
  the forecast, its standard error and the residuals to the page (Add to dataset). Models: `model`, `append`, `merge`
  of a least-squares equation, `@identity`, `@add` and `@innov` are collected into one text, read by
  `read_eviews(text, data=..., params=...)` before the model is first used (or after its last line), the core
  reader's refusals passed into the report at their lines; `solve` and `solveopt` (`o=g|n|b`, `m=`, `c=`),
  `addassign @all` and `addinit(v=n) @all` (`Model.add_factors`, then `Scenario(adjust=...)`), `scenario(n, a=_1)`,
  `override` (the alias series) and `exclude` (`Scenario(fix=...)`), the solution's endogenous series added to the
  page under the scenario's alias (`y_0`, `y_1`). Known default differences (the HAC bandwidth, the ARMA and GARCH
  estimators, information criteria per observation, the default solver) and every *(verify)* item of the design are
  translated with a note saying what to check; an option that is not mapped leaves the line out, naming it.
  `stepls`, `breakls`, `threshold`, `switchreg`, `glm` and `nls` are left out naming pymetrix's equivalents;
  `testadd` and the extreme-value link (`d=x`) are gaps. Checked against NumPy least squares, two-stage least
  squares, a Newton logit, the Wald and White formulas, an ADF regression, a model's response worked out by hand
  and the bundle fixture's EViews estimates; the script and the steps give equal objects.
- **EViews programs translated, phase 3: control flow** (`pymetrix-eviews`, the phase 3 table of
  `docs/design/eviews-plugin.md`). Loops stay loops in the script: `for !i = 1 to n step k` (`for i in range(1, n +
  1, k):`, a negative step too), `for %s a b {%names}` (`for s in [...]`), `while ... wend`; `if ... else ... endif`;
  `exitloop` (`break`), `return`, `stop` (`raise SystemExit`). Subroutines are functions defined first, with
  `string` and `scalar` parameters; EViews passes arguments by reference, so a parameter the subroutine assigns is
  returned to the caller's variable (`simend = dateshift(simstart, simend, 23)`); one that is not `local` shares the
  program's names (`global`), a `local` one shares none (its data and estimation lines are left out: EViews deletes
  what it makes). `include` translates the included program in line, its rows in the report under its name
  (`report.line(3, file="lib.prg")`, `report.files()`); a subroutine's body is translated at its first `call`. Names
  made from the program's variables (`series y_{%s} = log(x_{%s})`, `equation eq_{%c}.ls ...`) are f-strings in the
  script (`**{f"y_{s}": f"log(x_{s})"}`, `globals()[f"eq_{c}"]`) and plain names in the steps. The program's
  values: conditions and bounds with `and`, `or`, `not`, string comparison and `+`, `@word`, `@wcount`, `@wfind`,
  `@wlookup` (the page's series), `@isobject`, `@lower`, `@upper`, `@replace`, `@trim`, `@left`, `@right`, `@mid`,
  `@instr`, `@len`, `@str`, `@val`, the sample's statistics and `@obssmpl` (worked out from the data when the line
  runs), a group's `@count`, `@seriesname(i)` and `@members`, an equation's `@r2` and the other phase 2 members, so
  `if eq.@r2 > 0.5` is decided by the equation just estimated. `makegroup` of a model's `@endog`/`@exog`. The
  program's arguments (`%0`, `%1`) are the script's parameters (`arg0 = "us"` at its top; `translate_program(...,
  args="us 2020q1")`, `run(args=...)`). `objects=` gives what the program uses but does not make (a model an add-in
  reads, a page a database fills). Steps mode runs the control flow in Python and records only the steps, flat, each
  undoable; a `while` loop stops after `while_cap` passes (10,000; `run(while_cap=...)`); `run(run=...)` runs each
  step through another runner (the app's). Inside a block the sample is the one the page has when the line runs
  (`within=data.sample`). Left out with the reason: EViews's date numbers (`@dateval`, `@dateadd`, `@datestr`),
  object parameters of subroutines (`series s`), names with `$`, a group's i-th series `g(i)`, `{!i+1}`, pages and
  models made inside a block. Checked on programs written for the tests with every value worked out by hand
  (loops with steps, while, exitloop, if on strings and on an estimate's R-squared against NumPy, subroutines by
  reference, local and returning early, include, arguments, stop), the script and the steps giving equal objects;
  and on the Fed's example1.prg with its library, the model and LONGBASE given as `tests/test_frbus_example.py` does:
  the funds-rate shock's responses equal to the hand-written simulation to the last bit (1e-8 required), both ways.
  The FRB/US and Brillet counts are updated, errors still 0.
- **File → Translate EViews program… and the EViews translation panel** (`pymetrix-eviews`, section 3 of
  `docs/design/eviews-plugin.md`). The dialog asks for the program, the workfile data its `wfopen` opens (the bundle,
  or a CSV or Excel file with its date column and frequency) and the program's arguments (`%0`, `%1`); its step
  (`eviews:translate_program`, fixed in the plugin's `command_ids.json`) translates, keeps the program, its script
  and its report in the project, and changes no data; its code is `translate_program(...)`. The docked panel (View →
  EViews translation, at the bottom) lists the session's translations and shows the report: a row per line (an
  included program's under its name), the status in words and in colour, the EViews text, the Python and the reason;
  the program and the script side by side, both scrolled to the selected row's line; a filter for each status with
  its count; **Copy** (the selected rows, or the whole report) and **Copy script**; and **Run as steps**, which runs
  the translation's steps through `AppInterface.run`, so each is recorded and undoable, stopping at the first that
  fails and marking its row. The panel uses only `AppInterface`. Undoing the translate step removes it from the
  panel; a reopened project's translations come back from its History (from the program the project keeps, when the
  file has moved). Tested offscreen and under the Windows font emulation.
- **Assigning a series within a sample** (EViews' `smpl 2000q1 2010q4` then `y = ...`). `data.with_series(y="...",
  within=Sample(...))` assigns only the rows the sample selects and keeps the others' values; a new series is missing
  outside it. `within` takes a `Sample` (periods, a panel's entities, `where=` conditions, windows per entity), a
  `(start, end)` span or `"start:end"`. Lags reach outside the sample, and a formula that uses the series it assigns
  is computed one period at a time, as EViews does, so `gdp="gdp[-1]*1.02"` extends `gdp` by 2% a period.
  `with_series(y=None)` makes a series of missing values (EViews' `series y`). **Data → Generate series…** has
  **Within** under Advanced, a named sample or a first and last period (step schema 3; older steps open unchanged);
  `with_each(..., within=...)` too. Without `within`, `with_series` is unchanged.
- **An empty dataset: `Dataset.empty("Q", "1990Q1", "2030Q4")`** (EViews' `wfcreate q 1990q1 2030q4`), every period of
  the frequency from the first to the last and no series, recorded and replayed; **File → New dataset…**.
- **Extension API 1.10** (additive): the core EViews reader's text helpers under public names in
  `pymetrix.extension`, for a plugin that translates EViews programs: `eviews_blank_comments`, `eviews_statements`
  (statements with their offsets), `parse_eviews_expression` and the tree's node classes (`EViewsNumber`,
  `EViewsName`, `EViewsCoefficient`, `EViewsCall`, `EViewsNegative`, `EViewsBinary`, `EViewsBrackets`),
  `walk_eviews_expression`, `render_eviews_expression` (as `convert_expression` writes), `EViewsExpressionError`,
  `Diagnostic` and `line_and_column`. They are the reader's own helpers; the reader is unchanged. The command and
  function reference gains section 6, the extension API's names (`docs/reference/extension.csv`). `plugins.API` is
  now `"1.10"`: compare versions as numbers.
- **Impulse responses by name: `irf.paths`.** Every impulse-response result (VARs, VECMs, local projections' and
  solved models' `irf(...)`) has a `paths` attribute: a DataFrame with a column per response and shock labelled
  `"y <- shock"` (the response, then the shock, the labels `to_frame()` and `irf["y", "shock"]` already used) and a
  row per horizon, so `irf.paths["y <- ei"][2]` reads what `irf.values[2, 0, 2]` reads by position. The bands stay in
  `to_frame()`; `values` is unchanged. Exercise checks can use it by name, `value = "paths.y <- ei.2"`, as well as
  `values.2.0.2` (docs/exercise-packs.md lists both, checked against the New Keynesian template).

### Removed (breaking)

- **`bandwidth_rule="legacy"` of cointegrating regressions is gone**, as 0.1.0a19 announced: it reproduced
  pymetrix 0.1.0a18's automatic Bartlett bandwidth and lags (arch's before 9.0), which leave out a lag of a
  fractional bandwidth and can give a negative long-run variance. FMOLS, CCR and DOLS use Newey and West's (1994)
  rule, as arch 9 and R's sandwich, the default since 0.1.0a19; results that left the rule out do not change. The
  argument stays and accepts only `"newey-west"`, so scripts that spell out the default still run; asking for
  `"legacy"` (`cointegrating_regression`, `long_run_covariance` and its helpers), including in a replayed script or
  recorded call, raises a `SpecificationError` that says the rule was removed and that pymetrix 0.1.0a20 still has
  it. The dialog loses its **Bandwidth rule** field under Advanced (step schema 2): a step saved by 0.1.0a19 or
  0.1.0a20 with the default rule opens as before, and one saved with legacy stops with an error naming the rule
  rather than giving other numbers. With arch 7 or 8 installed, the tests compare with arch by handing it a
  whole-number bandwidth, under which the two use the same lags.

## 0.1.0a20: first public release (24 November 2026)

The first public release: material that pymetrix may not redistribute leaves the repository, and what
stays is attributed.

- **The Fama-French example is downloaded on first use, not shipped.** Kenneth R. French's data library marks its
  files as Eugene F. Fama's and Kenneth R. French's copyright and gives no licence to redistribute them, so
  `pymetrix-finance` no longer bundles `french.parquet`. The first `Dataset.example("french")` downloads five of the
  library's CSV files, builds the same 35 columns over January 1949 to March 2017 and keeps the dataset in
  `~/.pymetrix/cache/datasets/` (`$PYMETRIX_HOME/cache/...`); later loads need no network. Offline, the first load
  raises a `DataError` that names the library and the cache folder. The library revises its history, so the values
  differ slightly from the copy shipped before (correlations above 0.97 column by column); the tutorial's claims
  still hold on the September 2026 release. The tests need no network: they serve a simulated stand-in in the
  library's file layout, and check the tutorial's claims about the real data only with `PYMETRIX_FRENCH` set to a
  downloaded copy. A plugin's `ExampleDataset.path` may be any path-like object, resolved only when the dataset is
  loaded.
- **Brillet's book excerpts are out of the repository.** The two short excerpts of J.-L. Brillet's *Structural
  Econometric Modelling* (EViews) used in the tests are its author's copyright, shipped without permission, and are
  removed. The three Brillet tests now read the reader's own copies of the book's programs from the folder named by
  `PYMETRIX_BRILLET` (`brillet_basic.prg`, `brillet_small_model.txt`, `structmodel.txt`; or the path of
  `structmodel.txt` itself, as before) and skip without it. `Model.from_file`'s EViews test reads a small model of
  pymetrix's own instead (`tests/fixtures/eviews/small_model.prg`), and checks its equations.
- **Third-party notices.** The FRB/US excerpts in the tests are kept, with their source and terms: the Federal
  Reserve Board's website terms put its information in the public domain, to be cited to the Board, and its FRB/US
  disclaimer asks that the model not be presented as official government material; the fixtures' headers say so.
  `THIRD-PARTY-NOTICES.md` (and the finance plugin's) list the Fama-French data under "downloaded at run time" and
  cite the Board's terms for the H.15 yields. They now also list the recorded data-connector responses the tests
  use (FRED, the World Bank, the IMF, the ECB, Eurostat and the BIS), each with its source and reuse terms.
- **Neutral plugin examples.** The PSETS plugin's tests and the lab book's example brief use a made-up country and
  statistics office (Norland, the Norland Statistics Office) instead of a real one.
- **Release workflow.** `pypa/gh-action-pypi-publish` is pinned to the commit of its v1.14.3 release rather than to
  its `release/v1` branch.
- **Public wording.** The README, GOVERNANCE.md, the objectives page and the release notes for maintainers no longer
  speak of the project as private or invitation-only.

### Fixes

- **The model editor's impulse-response panels (Solution tab, after Check solution) have their titles and tick labels
  in the app's text size again.** The loop over panels reused the name of the text scale, so each panel's title and
  tick labels were sized by its position (0, 8, 16... points; the first drawn at matplotlib's 1-point minimum) and the
  figure's title by the last panel's; they are now 8 and 7 points, and the figure's title 9, times the text scale.

## 0.1.0a19: development build (15 November 2026)

The long-run variance of DOLS and of any fractional bandwidth is fixed (it left out a Bartlett lag and could be
negative, a correctness fix), and FMOLS, CCR and DOLS now choose their bandwidth by Newey and West's (1994) rule as arch
9 and R's sandwich do, so their standard errors change (`bandwidth_rule="legacy"` keeps 0.1.0a18's); exercise packs can
name their models and reach integer labels in checks, Check model shows the code it records, and Model → Analysis →
Impulse responses… gives a solved model's responses.

### Changed

- **FMOLS, CCR and DOLS choose their automatic Bartlett bandwidth by Newey and West's (1994) rule as arch 9 and R's
  sandwich compute it**: the pilot lag is the integer part of 4 (T/100)^(2/9) rather than rounded up, Newey and West's
  S is the bandwidth of the kernel k(j/S) (the weights 1 - j/(b+1) with b = S - 1, rather than b = S), and FMOLS and
  CCR use ceil(S) - 1 rather than ceil(S). Results equal arch 9's `FullyModifiedOLS`, `CanonicalCointegratingReg`
  and `DynamicOLS` and sandwich's `kernHAC` and `NeweyWest` to 1e-10. Standard errors move: with a constant, by up to
  about 8-9% on the examples checked (DOLS -8% to +3%, FMOLS -6% to +9%, CCR -4% to +11%); with a trend, where the
  bandwidth moves more, by -12% to +13%, and by -36% where FMOLS's and CCR's bandwidth fell from 4 to 0 (a simulated
  400-row system). FMOLS and CCR coefficients move by up to about 0.1 standard errors with a constant and 0.6 with a
  trend; DOLS coefficients do not change. `cointegrating_regression(..., bandwidth_rule="legacy")`, or Advanced →
  **Bandwidth rule** = legacy in Estimate → Cointegrating regression…, restores 0.1.0a18's numbers exactly; it will
  be removed in a later release. The reported bandwidth is the b of the weights, as arch 9's `bandwidth`, now usually
  about one less. Scripts and saved steps that leave the rule out use the new rule.
- **Phillips-Ouliaris** (computed by arch) records arch's version in its details: arch 9 chooses the automatic
  bandwidth differently from arch 7 and 8, so the same data can give a different statistic and p-value (US
  consumption on income: p = 0.105 with arch 8, 0.052 with arch 9). Give a bandwidth to repeat a result.

### Teaching

- **Exercise packs name their models.** A `[models.<file stem>]` table in `pack.toml` with `name = "..."` gives the
  session name a model of `models/` is imported under (`[models.nk_2019]` with `name = "nk"` imports
  `models/nk_2019.model` as `nk`), so a walkthrough no longer has to ask users to rename it. The Exercise panel's
  Import…, `model_command()` and `load_model()` use it, and default to the file's stem as before; `load_model`,
  `model_command` and an exercise's `models:` take either name, and `Pack.model_name()` gives it. A table naming
  no file, a name that is not a Python name, or two models with the same name are listed as problems.
- **Check paths reach integer labels.** A part of a check's `value` path that is a whole number is now tried as the
  string key, then as an int key (a label of a Series or a column of a DataFrame with an integer index, such as
  `mroz.wage.2` for woman 2, or a dict's int key), then, for a list, tuple or array, as a position. Before, `"1"` was
  never an int label, so checks fell back to `values.<n>`, a position. Series are still never read by position, and
  calls and `__` names are still refused.

### Models & DSGE

- **Model → Analysis → Impulse responses…** for a solved linear (rational-expectations) model: the solution, the
  shock (listed from the solution), its size, the horizon and the result's name. It records
  `irf = sol.irf(periods=12, shock_sd={'ei': 0.25}, shocks=['ei'])`, so exercises and scripts no longer need the
  Immediate window for a model's responses; the result is the usual impulse-response result (graph and tables), and
  a solution's next steps offer the dialog. `LinearSolution.irf` is now a recorded call and takes `shocks=`, the
  shocks whose responses to keep (each as among all of them, correlated shocks orthogonalised over all), and refuses
  a negative or fractional horizon and unknown shocks with a `SpecificationError`.

### Fixes

- **The long-run variance of DOLS (and of any fractional bandwidth given) can no longer be negative.** With a
  fractional bandwidth b, the Bartlett long-run covariance left out lag floor(b) + 1, whose weight 1 - j/(b+1) is
  positive, so the weights were not a kernel and the estimate was not positive semi-definite: an AR(1) with
  phi = -0.9 at b = 1.5 gave -0.54 (standard errors NaN) where the Bartlett kernel gives +1.40. Every lag j < b + 1
  is now used, as the documented formula, arch 9 and R's sandwich have it. DOLS standard errors move by up to about
  1% from this alone; FMOLS and CCR (whole-number bandwidths) are unchanged by it.
- **Model → Check model…: the code shown is the code recorded.** Show the code built the step as if a dataset called
  `data` existed: with no dataset in the session it showed `check(data)` (and, with a period, `check(, span=...)`,
  which is not Python), and it left out an imported model's own shocks and guesses, which the recorded step has.
  Dialogs whose code depends on the session now show it built from the session's own objects, as the step records
  it; a notebook form shows the recorded code too, and `CheckModel(data="").to_code()` leaves the data out.

## 0.1.0a18: development build (14 November 2026)

Exercise packs bring guided estimation exercises to the app and the `pymetrix-exercises` command; ADF and
Engle-Granger no longer report a statistic of 0.0 in short samples (a correctness fix), the Wald test takes
coefficient names such as `dlog(y)`, and formulas take seasonal dummies by `seasonal()`, `C(quarter)` and `C(month)`.

### Estimation & tests

- **Seasonal dummies in formulas: `seasonal()`, `C(quarter)` and `C(month)`.** `y ~ x + seasonal()` adds one 0/1
  dummy per period of the year (quarters of quarterly data, months of monthly data), named `seasonal[Q2]` ...
  `seasonal[Q4]` or `seasonal[M2]` ... `seasonal[M12]`: the first season is left out when the equation has an
  intercept, and every season has one when it has none (`- 1`), as `C()` does. `C(quarter)` and `C(month)` now work
  too: with no series of that name, the quarter or month comes from the time axis (fiscal quarters for a `Q-JUN`
  axis), in quarterly or finer data for `quarter` and monthly or finer for `month`, ordered by number. The dummies
  follow each row's period, so a sample that starts mid-year or has gaps gets the right ones, and their names work
  in the Wald test and restricted least squares. Estimate → Equation's formula check accepts them; on annual data
  they are refused with the reason. Previously `C(quarter)` failed with "'quarter' is neither a series nor an axis".

### Teaching

- **Exercise packs (provisional).** Guided estimation exercises that ship on their own, as a folder or in a plugin
  (entry-point group `pymetrix.exercises`). Help → Exercises… lists the packs, with Open folder… to add one; Start
  loads the exercise's data into the session once you agree (as File → Load data… steps, undoable) and docks the
  Exercise panel: each step's instructions, Show hint, Show the code, and Check, which runs the step's checks
  against the session and shows each green or red with its message. Checks are data (`checks.toml`): a value is read
  by attribute and key lookup only, never calling anything, so a pack from any folder runs nothing in the app. The
  `pymetrix-exercises` command checks a pack against its reference solutions in a fresh session (`check`, exit code
  1 on a failed check, for a pack's own CI) and scaffolds a new one (`new`). In code, `pymetrix.exercises`:
  `load_pack`, `installed_packs`, `check`, `load_data`, `load_model`. A pack can carry models (`models/`: Dynare
  `.mod`, IRIS `.model`, pymetrix `.pymodel`), which the panel's Import… opens in their import dialogs filled in; a
  reference solution runs with the pack's folder as its working directory and `PACK_DIR` defined. Packs show their
  audience and an optional, informational classification; exercises have a level (beginner, intermediate,
  advanced). Value paths read a result's standard errors, t statistics and p-values by parameter name (`se.x1`,
  `tvalues.x1`, `pvalues.x1`) and `nobs`. The format is in `docs/exercise-packs.md`, with every documented path
  checked on real results; the guide has "Writing an exercise pack".

### Fixes

- **Engle-Granger and ADF no longer return a statistic of 0.0 in short samples.** With Maximum lags left empty on 16
  annual observations, Engle-Granger searched up to 7 lags (statsmodels' default, `min(ceil(12 (n/100)^(1/4)),
  n//2 - terms - 1)`), which leaves the residuals' ADF regression 8 rows and 8 regressors: no residual degrees of
  freedom, a zero sum of squares that the information criterion picks, and a t-ratio of 0.0, reported without an
  error; with simulated critical values every draw was degenerate the same way, so the critical values were 0 too.
  The same happened with 20 observations, with ADF without deterministic terms on an even number of observations,
  and in the Fisher-type and Pedroni panel tests on short series. The default largest lag is now Schwert's rule
  capped so that the largest search regression keeps 4 residual degrees of freedom, counting, for Engle-Granger and
  Pedroni, the cointegrating regression's columns as used: `min(ceil(12 (n/100)^(1/4)), n//2 - terms - 1,
  (n - 2 - terms - used - 4) // 2)` (4 lags at 16 observations). It is statsmodels' rule from about 26 observations
  on, so longer samples give the same results as before. A lag or largest lag given that leaves no residual degree of
  freedom is refused with a `SpecificationError` that gives the largest allowed, and a statistic of exactly zero or
  undefined from the data is refused rather than reported. The fixed results equal statsmodels' `coint` and
  `adfuller` given the capped largest lag, and arch's `engle_granger` and `ADF` at the lag chosen.
- **The Wald test takes coefficient names with parentheses.** A coefficient named after a formula term such as
  `dlog(y)` or `log(P)` gave "unknown coefficient(s) ['y']": the Wald test parsed the hypothesis as a formula, so
  `dlog(y)` was read as the function dlog of a series y. Restricted least squares accepted the same names. The Wald
  test (`fit.test("wald", ...)`, `fit.wald(...)`, Test → Run test…) now reads hypotheses with restricted least
  squares' parser: any coefficient name is matched whole (`dlog(y)`, `x[-1]`, `log(P)`, `const`, a name with a comma
  such as `L(x, 1)`, whose spaces are optional), and a name may be put in backticks (`` `dlog(y)` ``), in the Wald
  test, restricted least squares and system restrictions alike. A system's Wald test reads `c.dlog(y) = i.dlog(y)`
  too, which also failed. Results equal those of the same hypothesis written with plain names.

## 0.1.0a17: development build (13 November 2026)

Projects with deferred steps reopen, Check model takes imported models, and heatmaps colour each column on its own
scale; row conditions and model-file expressions are checked before they run (a project's row condition could run
code on opening), dependency floors are raised past known advisories, the repository is public, and the first How
do I… task pages are in the help.

### Fixes

- **A project with a step added deferred reopens after what it uses is redefined.** With `Session.add(cmd,
  deferred=True)` followed by a step that makes one of its inputs again (a model defined, an estimate added deferred,
  the model defined again), saving marked the first definition as a dead end, since a step that has not run had no
  recorded inputs, and opening the project failed with "no object named 'm'". A deferred step's inputs are now told
  from its command when it is added (the objects its fields name and its call's references): the steps that make them
  are kept, and `Session.compute()` runs it against them as they were at its place in the history, as if it had run
  there (a later redefinition then makes its result out of date, as it would have). On opening, a deferred step whose
  inputs are missing stays deferred with a note (History's tooltip, the Problems list), in either calculation mode;
  a step that uses a result not computed yet waits for it, even when a later step changes its other inputs; opening
  a project never fails because of a pending step. Projects saved by 0.1.0a16 with such a step marked dead open, the
  step run again. `Session.add(..., deferred=True)` now refuses a step whose dialog names an object that does not
  exist, as running it would.
- **Model → Check model… takes an imported model.** Its model picker offered only equations, so a model read by
  Model → Import IRIS file… or Import Dynare file… (`read_iris`, `read_mod`) was not listed; typed in, it was checked
  without its shocks or steady-state guesses (no shocks row, and a steady state searched from zero). The picker now
  lists every whole model in the session, however it was made (imported from IRIS, Dynare or EViews, or built), and an
  imported model is checked with its own shocks and guesses unless Shocks are given: the result equals the
  template's own `check()`, and the script (`Model([iris]).check(shocks=(...))`) replays.
- **The simulation estimators take a pandas Series.** `indirect_inference`, `simulated_moments` and
  `efficient_method_of_moments` accept arrays, but a Series (a dataset's column) or a DataFrame failed: the recorded
  call turned plain pandas `data` into a `Dataset`, which the estimators could not read as numbers ("setting an array
  element with a sequence"), and a Series without periods was refused outright. A Series, a one-column DataFrame or a
  one-series Dataset is now read as a vector (a wider one as periods by series), and gives the same estimates as the
  same numbers in an ndarray.
- **Solve model: the solver's own settings with the other solver settings.** Newton's Tolerance, Convergence, Line
  search and Refresh were at the foot of the Advanced settings, under a second "Solver settings" label, away from
  Ordering and Fallback under the first. They now follow those, under the name of the solver chosen ("Newton"), and
  change with it (Gauss-Seidel's own, none for First order). The step the dialog makes is unchanged.
- **Browse series: one "Provider".** With SDMX chosen, File → Browse series… labelled both the service and the
  SDMX provider (ECB, IMF...) "Provider". The second is now "Source", as for the World Bank's sources and as
  `connectors.search(..., source=...)` calls it.
- **Heatmaps of tables whose columns are in different units.** The Heatmap button coloured a whole table on one
  scale, so a posterior summary's effective draws (in the hundreds) took every colour and its means, HPD bounds and
  R-hat (0 to 1) were all white. `heatmap_figure` and the `Heatmap` layer take `scale`: `"table"` (one scale, the
  default, as before), `"column"` (each column on its own: its smallest value at one end of the colour map and its
  largest at the other; the cells still show their values, and a note, "each column coloured on its own scale",
  replaces the colour bar) or `"auto"`, which picks `"column"` when one column's typical size (the median of its
  absolute values) is more than ten times the largest absolute value in another, and `"table"` otherwise and always
  for a square matrix with the same labels on rows and columns (correlations, covariances), columns that are
  horizons or dates, columns that all take both signs (responses, residuals) and shares (rows or columns adding up
  to the same multiple of 1 or 100: variance decompositions). The button uses `"auto"`, and leaves out a posterior
  table's R-hat, effective-draws, ESS and MCSE columns (`diagnostics=False`), which describe the sampler rather than
  the posterior; recorded as `heatmap_figure(posterior, view='Summary', scale='auto', diagnostics=False)`. The hover
  readout and a click give the cell's value, not its shade, and `fig.matplotlib_code()` draws the same.
- **Readable numbers in heatmap cells.** The values were pale grey on pale cells. Each is now dark grey or white,
  whichever has the higher contrast with its cell (WCAG 2), and black where dark grey falls short of 4.5:1, so every
  number reads at 4.5:1 or more on any colour map.
- **The Heatmap button on a table with repeated column names** (a VAR's Summary: `(se)` after each variable) no
  longer fails with "The truth value of a Series is ambiguous".

### Security and licensing

- **The repository is public.** The README, PyPI page, known gaps, roadmap, pitch, install guide, contributing
  guide, how-to-help page, review issue form and release workflow now say so, and no longer describe a closed review.
  `pymetrix` and each plugin now give PyPI their project URLs (Homepage, Source, Issues, Changelog) on
  github.com/GeoffHeenan/pymetrix.
- **Each plugin ships its licence.** The first-party plugins in `packages/` (finance, lab book, guide, assistant,
  problem sets, seasonal) carry a copy of the BSD-3-Clause `LICENSE` and name it in `license-files`, so their sdists
  and wheels include it.
- **Plugins ship their notices; new plugins get a licence.** `pymetrix-finance` ships a `THIRD-PARTY-NOTICES.md` in
  its sdist and wheel for the datasets it bundles from elsewhere (the Ken French data, with linearmodels' NCSA notice;
  the H.15 Treasury yields through FRED), and `pymetrix-seasonal` one for the JDemetra+ libraries it downloads when
  asked and the X-13 program it runs. `pymetrix-new-plugin` now writes a BSD-3-Clause `LICENSE` in the author's name
  and names it in the new plugin's `license-files`.
- **Third-party notices.** `THIRD-PARTY-NOTICES.md` lists the bundled datasets and test fixtures that come from
  elsewhere, with their sources and licences (the Wooldridge sets through linearmodels, NCSA; statsmodels' public
  domain sets; the Ken French data; Federal Reserve H.15 yields through FRED; the FRB/US and Brillet excerpts used in
  tests), and the JDemetra+ libraries that `pymetrix-seasonal` downloads when asked (EUPL 1.2). It is included in the
  `pymetrix` sdist and wheel. The simulated `sample_macro` and `sample_monthly` datasets now state their licence
  (BSD-3-Clause) in their metadata, like the other examples; their values are unchanged.
- **Higher dependency floors for known advisories.** `pyarrow>=17` (PYSEC-2024-161, fixed in 17.0.0) and
  `scikit-learn>=1.5` (PYSEC-2024-110, fixed in 1.5.0) in the package's requirements and extras; `pytest>=9.0.3`
  (PYSEC-2026-1845) for development and in the plugins' test extras and the plugin template. The oldest-versions CI
  job installs pyarrow 17.0.0 and scikit-learn 1.5.0.
- **Expressions in model files are checked before they run.** Dynare parameter, `initval` and shock values, IRIS
  `!if` conditions and `!parameters` values, the model editor's Dynare check and simple MATLAB data files were
  evaluated with Python's `eval` and no built-ins, which an expression such as
  `().__class__.__bases__[0].__subclasses__()` can get around. Each is now parsed and checked first
  (`pymetrix.models.safe_eval`): numbers, the file's own names, arithmetic, comparisons, calls to the functions
  Dynare allows (`exp`, `log`, `normcdf`, ...), `and`/`or`/`not` in IRIS conditions and `x(:,k)` columns in MATLAB
  files. Attribute access, other indexing, `lambda`, comprehensions, keyword arguments, strings and names starting
  with `__` are refused with a `ModelError` saying what was found. Whole numbers are evaluated as floats, so a value
  such as `9^9^9^9` overflows at once instead of running for ever. Every expression the Dynare, IRIS, EViews and
  model-editor tests evaluate gives the same result as before.
- **Row conditions are checked before they run.** A sample's or a step's row condition (`Sample(where=...)`,
  `data.select(where=...)`, `where=` in estimation, the dialogs' **Rows where**) was handed to pandas'
  `DataFrame.eval`, which can reach Python variables with `@` and call methods on them: a condition such as
  `@self.write('file')` in a project from someone else wrote a file when the project was opened, even with its typed
  code not trusted, as did one saved in a dataset's active sample. Each condition is now parsed and checked first
  (`pymetrix.data.conditions`): column and axis names, numbers, text and dates in quotes, comparisons, `in` and
  `not in` with a list, `and`/`or`/`not` (and `&`, `|`, `~`), arithmetic and pandas' functions (`abs`, `sqrt`, `log`,
  `exp`, ...). `@` references, attribute access, indexing, other calls and names starting with `__` are refused with
  a `ConditionError` (a `SpecificationError`) before anything runs; a project step that has such a condition is kept,
  not run, and the project still opens. A condition that passes selects the same rows as before: every condition in
  the documentation, the help and the tests was compared with the old evaluation.
  0.1.0a16 and earlier let a project's row condition run code when the project was opened, even with
  `load_project(trust=False)`; 0.1.0a17 fixes it.

### Documentation

- **How do I… task pages.** Pages that each take one task from start to finish: the steps in the app (menu paths
  and fields as the dialogs show them), the same in code, how to check the result, and the pitfalls. The first
  three: estimate an equation and test its residuals; bring an IRIS or Dynare model across, then check and solve
  it; test for cointegration in a short annual sample, with simulated critical values. Help → How do I… opens their
  index, the help contents list them first, and Ctrl+K finds them. They are Markdown files in the package
  (`src/pymetrix/howto/`), shown by the help as they are; `docs/how-do-i/README.md` has the plan for the rest. A test
  runs every page's code, and runs its steps in the app as dialog commands to check they give the same results.
- The Critical values choice of ADF and Engle-Granger reads "MacKinnon (asymptotic)" and "Simulated for this
  sample" (was "Mackinnon" and "Simulated"); help text that named Model > State space > now names Model > Analysis >,
  where those dialogs are.

## 0.1.0a16: development build (10 November 2026)

### Fixes

- **A Dynare `long_name` with parentheses or a % sign.** `var y (long_name='Output gap (% of potential)') pi;` ended
  the description at its first ")", so `read_mod` lost the names after it ("2 equations for 3 variables"), and the
  model editor's check took the % for a comment ("pi is not declared"). Both now read the quoted text whole. The QPM
  toolkit's IRIS model, written as Dynare from the model editor (Write as → Dynare), had 13 errors and was "not
  checked against the original"; it now reads back and gives the same decision rules.
- **A wide result table opens in seconds.** Sizing each column of a result table refitted every row, once a column,
  so a table of hundreds of columns took quadratic time: the solution of a 200-equation model took about 27 seconds
  to open, and as long again at each change of View → Text size. The rows are now fitted once, after the columns
  (about 2.5 seconds for that solution); a column widened by hand still makes the table's frame follow.
- **Model editor: Check solution is not called stale at once.** Check solution within a moment of the text changing
  (a file just opened, typing just stopped) was followed by the check still due from the typing, which said "The
  text has changed since the last check" though nothing had. A check now takes the place of one due, and the
  Solution tab is called stale only when the text or its syntax differs from what was solved.

## 0.1.0a15: development build (9 November 2026)

### Models & DSGE

- **A convergence test that does not depend on the equations' units.** `Newton(convergence=...)` and
  `GaussSeidel(convergence=...)`: `"residual"` (the default, as before: the largest residual below `tol`), `"step"`
  (the largest scaled step `|x_new - x_old| / (1 + |x_old|)` below `tol`) or `"both"`. An equation multiplied by a
  million takes the same number of iterations under `"step"`. With a test other than the residual's,
  `Solution.convergence` records which test stopped each period (`test`), the solver (`solver`) and the Jacobians
  evaluated (`jacobians`). Model → Solution → Solve model: Solver settings, Convergence.
- **A failed period retried by other solvers.** `Fallback(GaussSeidel(), GaussSeidel(damping=0.5, max_iter=400),
  Newton())` tries its solvers in order on a period the first cannot solve, from that period's starting values;
  periods the first solves are as before. `Solution.convergence`'s `solver` column names the solver that solved each
  period; when every one fails, the error lists each attempt with its worst equation. Solve model: **Fallback**
  (Advanced) retries with damped Gauss-Seidel, then Newton with a line search.
- **Newton with a line search.** `Newton(line_search=True)` backtracks (Armijo) when the full step does not reduce
  the residuals enough, so a start far from the solution, where plain Newton overshoots, still converges. Off by
  default.
- **Newton keeping its Jacobian.** `Newton(refresh="period")` evaluates and factorises the Jacobian once a period and
  keeps it while each step cuts the largest residual to a quarter or less (a modified Newton), evaluating it again
  when convergence slows; `"iteration"` (the default) is as before. The Jacobians evaluated are counted in
  `Solution.convergence` (`jacobians`).
- **Block-recursive solution.** `Model.solve(..., ordering="blocks")` splits each period's equations into blocks
  (the strongly connected components, with holds and free variables paired by matching), solves each recursive
  equation once, in order, and iterates only within the simultaneous blocks, with the solver given (Newton,
  Gauss-Seidel or a Fallback, block by block). The same solution with far fewer equations evaluated when most
  equations are recursive; `Solution.convergence` gives the blocks and recursive equations by period and the blocks
  themselves in `.attrs["blocks"]`. `ordering="joint"` (the default) is as before. Solve model: **Ordering**
  (Advanced).
- **The seconds each period's solve took.** A period-by-period solve (Newton, Gauss-Seidel, a Fallback, with or
  without blocks) records them in `Solution.convergence.attrs["seconds"]`, one a period, timed by
  `time.perf_counter` around the solver's call; the table's columns and every result are as before. Kept with a
  solution kept in a project; a `.pymxr` file keeps the Convergence table without them. Perfect foresight, which
  solves all periods at once, does not record them.
- **How-to: solving large backward-looking models** (docs/solving-large-models.md, and the help topic of the same
  name): when to use `ordering="blocks"`, `Fallback(...)`, `convergence="step"`, `Newton(line_search=True)` and
  `Newton(refresh="period")`, how they combine, a recommended starting configuration for a model of mostly
  identities with a few simultaneous blocks, and how to read `Solution.convergence`. A test runs the page's code.
- **Benchmark of the solver options** (`python benchmarks/solve_options.py`): a generated model of 200 equations
  (a recursive chain of identities and two small nonlinear simultaneous blocks) over 40 quarters, solved by default,
  with `ordering="blocks"`, with `Newton(refresh="period")` and with the recommended configuration: median wall time,
  time in the periods' solves, equations and Jacobians evaluated, and the largest difference from the default's
  solution. `--model`, `--data` and `--span` time a model of your own.

### Estimation & tests

- **Robust regression (M-estimation): `method=RobustLS(norm="huber" | "bisquare", tuning=None, scale=None)`.**
  Huber's norm down-weights large residuals; Tukey's bisquare gives residuals beyond its tuning constant no weight
  (defaults 1.345 and 4.685, 95% efficient with normal errors). Estimated by iteratively reweighted least squares from
  the least-squares start, with the scale re-estimated each round by the MAD of the residuals (or held at a given
  `scale`); standard errors are Huber's H1, as statsmodels' RLM computes them. `fit.extra["robust_weights"]` gives each
  observation's final weight; the summary notes the norm, the scale and the iterations. Estimate → Equation offers it
  as **Robust regression (M)**, with the norm in Method settings and the tuning constant, a fixed scale, the iterations
  and the tolerance under Advanced. Checked against statsmodels' `RLM` with `HuberT()` and `TukeyBiweight()`
  (default and other tuning constants): coefficients, standard errors and scale to 1e-8; with a fixed scale, the
  estimating equations and the H1 formula.
  Help topic "Robust regression".
- **Restricted least squares: `OLS(restrictions=[...])` and `IV(restrictions=[...])`.** Linear restrictions on a
  linear-form equation's coefficients, such as `"y + c[-1] = 1"` or `"const = 0"` (several in a list, or separated by
  commas), are imposed in estimation: `b_r = b - A R' (R A R')^-1 (R b - r)` with `A = (X'X)^-1` (2SLS:
  `(Xhat'Xhat)^-1`), and the covariance of the chosen kind (classic, White, HAC, clustered) from the restricted
  residuals, mapped by `M = I - A R' (R A R')^-1 R`, with one more residual degree of freedom per restriction: the
  substitution estimate and its covariance. Coefficients are named as in the summary; a restriction that cannot be
  read, names an unknown coefficient, is not linear, involves no coefficient, or repeats or contradicts another raises
  an error that quotes it. The parser is the one system estimation uses (`pymetrix.estimation.restrictions`), shared
  now. Estimate → Equation: **Restrictions** in OLS's and IV's Method settings; the step records
  `OLS(restrictions=[...])`. Without restrictions (the default) results are unchanged. Checked against the
  substitution estimate and its delta-method covariance for OLS (classic, White, HAC, clustered) and IV (classic,
  White), to 1e-12 (coefficients) and 1e-10 (covariance, relatively).
- **Estimate → Cointegrating regression: Start, End and a row condition.** The dialog gains **Start** and **End**
  (recorded as `span=`) and, under Advanced, **Rows where** (`where=`); `cointegrating_regression` and
  `gregory_hansen` take `where=` (a condition on the rows, as elsewhere), the rows kept taken as consecutive periods,
  as rows with missing values already were. Empty boxes record nothing and give today's results.
- **Small-sample critical values for ADF and Engle-Granger: `critical_values="simulated"`, with `draws=2000` and
  `seed=0`.** MacKinnon's response surfaces are asymptotic, and with 13 to 30 observations they are far off (the lag
  search moves them further). With the option, the null is simulated for the sample at hand: independent Gaussian
  random walks of the sample's length (one for ADF, one per variable for Engle-Granger), each tested exactly as the
  data are, with the same trend terms, the same ADF regression on the residuals and the same lag rule (`autolag`,
  `max_lags`), searched and refitted. The result reports the 1, 5 and 10% critical values, the simulated p-value (the
  share of draws at or below the statistic) with its Monte Carlo standard error, the draws and the seed, and a note
  that the values are simulated for this sample; the provenance records the seed, the draws and the random
  generator. Engle-Granger also takes `exog=`: fixed regressors that are not I(1) (impulse or break dummies) in the
  levels regression of the data and of every draw. Each draw's statistic comes from `pymetrix.stats.adf_arrays`, an
  ADF on NumPy arrays that reproduces statsmodels' `adfuller` and `coint` lag for lag (statistics within 1e-9) and computes 2,000
  draws at n = 20 in a few hundredths of a second. In code:
  `data.test("engle_granger", "lc, ly", critical_values="simulated", exog="d2008")`; in the app, **Run test…**'s Test
  settings. The default, `"mackinnon"`, gives exactly today's results.
- **Monte Carlo standard errors of posterior means in Bayesian equations.** A Bayes fit's posterior table and summary
  gain an MCSE column beside the ESS: the standard deviation of the draws over the square root of their effective
  sample size, how far the mean of the draws may be from the posterior mean itself (as Stan and ArviZ report it).
  `fit.stats` gains `mcse_<name>` and `ess_<name>` for each parameter, and `pymetrix.models.bayes.mcse(chains)`
  computes it for any draws. The estimates and the other columns are unchanged.

### Sessions, projects and saved results

- **A step can be recorded without running it: `Session.add(cmd, deferred=True)`.** The step is added as Manual
  mode defers a slow step when a project is opened: listed as not computed (`session.pending()`, History, the
  Objects panel), marked in the script, saved deferred in the project, and run in its place by `session.compute()`
  (Calculate → Compute). What it will make is read from the step (a call's `output`, a dialog's `name`, the names
  typed code assigns) or given as `outputs=`; it is checked as far as it can be without running, and Undo takes it
  back. `Session.add(cmd)` without `deferred` runs the step, exactly as `Session.run(cmd)`. History now shows a
  deferred step as "not computed" (grey) rather than as failed.
- **A saved result keeps the call that made it.** `save_result` (File → Save result…) writes the call a session step
  made the result with into its provenance: `provenance["call"]` (the function's ID, its arguments as recorded,
  with the span and row condition as given, and the name it was kept under) and `provenance["call_uses"]` (the
  datasets and results it read, by name), so `Call(**provenance["call"]).invoke({"data": data})` makes the same
  numbers again. A result made outside a session can be given its call (`save_result(fit, path, call=make_call(...))`);
  otherwise the file is as before. `pymetrix.calls.call_of(result)` gives the call a session step made a result with.
- **The pymetrix commit beside the version.** Run from a checkout of its source, pymetrix records the git commit and
  whether files under the package differed from it (`dirty`) in each result's provenance (`provenance.build`, shown
  on the Provenance tab), at each save in a project's `save_log`, and in a saved result's manifest (shown on its
  Saved tab). An installed package records `"commit": None` and a note that the version identifies the code. It is
  read once per process (`pymetrix.build.build_info()`), only when the package's folder is tracked by git, with a
  two-second limit and without taking git's locks; it never raises. Results saved before keep no commit rather than
  taking today's.
- **Reading and writing projects from programs: a documented public interface, provisional before 1.0.** `Call`
  (`invoke`, `to_code`), `make_call`, `call_of` and `call_record` (`pymetrix.calls`), the codec's `encode`, `decode`
  and `Ref`, `Session` with `attachments`, `save_project`/`load_project` and `save_result`/`load_result` are listed
  in their modules' `__all__` (`pymetrix.commands.session` now has one; `pymetrix.saved` adds `result_bytes` and
  `result_from_bytes`) and documented together, with examples that are run by the tests, in the user guide's new
  section "Reading and writing projects from programs" and the help topic of the same name. They are public, and may
  still change before 1.0.

### Data & dialogs

- **Weighted least-squares reconciliation.** `reconcile(..., method="weighted")` minimises
  sum_c sum_t e_ct^2 / w_c: each component's adjustments have a constant variance, its weight from `weights=`
  (default 1 each), whatever the component's level and sign, so a component entering with a negative sign (imports)
  is adjusted as one with a positive sign, and with equal weights the adjustment is the minimum-norm one. The
  constraints are those of the other methods (the components add up to the total, keep their low-frequency totals,
  fixed ones held exactly). Weights must be positive; a component that should not move goes in `fixed`. The default
  (`denton`) and the other methods give the same results as before. **Data → Transform → Reconcile components…**
  offers it as a choice of Method (no change to the step's fields).
- **File → Browse series… groups an SDMX provider's dataflows into folders.** The IMF lists hundreds of dataflows,
  unsorted; they are now sorted (ignoring case) and grouped by family, the leading name with its abbreviation
  ("Monetary and Financial Statistics (MFS)"), each dataflow labelled by the rest of its name ("Interest Rates",
  "2026 January"). In a family the dataflow with the family's name alone comes first, then the others by label, each
  label's dated releases newest first (the dates are read, not sorted as text). A family of one stays a single row,
  and a provider whose names have no families (the ECB's) gets a flat, sorted list. Every row's tooltip gives the full
  name and the dataflow's ID. The words in the search box filter the list as they are typed, opening the folders with
  matches. What is loaded and recorded is unchanged (`Dataset.read(address)`). The grouping is a function of the
  names alone (`pymetrix.ext.dataflow_groups.group_dataflows`), so it applies to any SDMX provider.
- **Browse series shows an SDMX provider's own folders.** The provider's category schemes and categorisations
  (`categoryscheme/{agency}/all/latest?references=parentsandsiblings`, kept a week like other metadata) put its
  dataflows in its own nested folders, such as the ECB's "Monetary and financial statistics › Balance sheet items" or
  Eurostat's "Economy and finance › Prices › HICP"; dataflows in no category go in "Other", and a dataflow in two
  categories is in both. Where a provider publishes no categories, the request fails, or its categories are not
  useful, the dataflows are grouped by name family as before, else by the first part of their ID (Eurostat's
  `nama_`, `prc_`, `une_`, `ei_`, named by theme), else listed flat. The rule is explicit: a grouping is used when it
  has at least two folders, its folders hold at least half the dataflows and no folder holds more than four fifths,
  so a coarse IMF scheme gives way to the name families. The tree's header says which ("Browse · by category"; its
  tooltip says why another was not used). The search box's words filter the tree at any depth, opening the folders
  down to each match, and what is loaded is still `Dataset.read(address)`. In code:
  `pymetrix.ext.connector_search.dataflow_tree("ECB")`. Tested on hand-written ECB-, Eurostat- and IMF-like answers,
  not yet on the providers' own.
- **A long World Bank topic or source has a folder per indicator-code prefix** (`NY.`, `SL.`, `SP.`, `NE.`…, named
  from a small map, such as "NY. National accounts: income and GDP", else the prefix itself), when it lists more than
  40 indicators; the topic itself still lists them all. In code: `connectors.browse("worldbank", "topic/1/AG")`.
- **Browse series' result columns sort by clicking their headings**: ascending, then descending, then back to the
  provider's order (for FRED, its relevance order, `search_rank`, which is now asked for explicitly and kept; FRED
  gives no score to sort ties by). Ties keep the provider's order, empty cells go last, and the selection follows its
  rows. The tree has a little more of the window's width.
- **SDMX dimensions' codes are found however the provider gives them.** Choosing the IMF's World Economic Outlook
  showed its dimensions with empty lists of codes. A dimension's codes are now found as SDMX 2.1 allows: the
  dimension's own code list (by agency, id and version), its concept's representation, a code list of the same id
  kept by another agency, or the code list asked for on its own (`codelist/{agency}/{id}/{version}`); references
  may be URNs; and the dataflow's content constraints narrow them to the codes it has. A dimension whose codes still
  cannot be loaded says so, and why, in its box, and takes typed codes (`Dimension.note` gives the reason in code;
  `Dimension.descriptions` the codes' descriptions). Tested on hand-written structures, not yet on the IMF's answer.
- **Search inside the chosen dataflow.** With a dataflow chosen, the search box searches the names and descriptions
  of its codes ("current account" finds BCA and BCA_NGDPD under WEO's INDICATOR), listed with their dimension;
  double-click a code, or press Enter, to choose it. A tick box beside Search ("In WEO's codes") shows the mode;
  untick it to search the provider's dataflows again. Choosing another provider forgets the dataflow chosen.
- **Browse series' Series key box says what goes in it** before a dataflow is chosen.

### App & figures

- **Icons by object kind.** The Objects panel's rows, the windows' title bars (and tabs) and the objects in Find
  anything (Ctrl+K) show a small icon of the object's kind: dataset, series, equation, system or VAR, model (with its
  solutions and scenarios), forecast, figure, report, test result, table or matrix, or a generic one. They are drawn
  in code (`pymetrix.ui.icons`, no picture files or new dependencies) at each size a screen needs, in the theme's
  colours on light and dark palettes, with shapes that differ so they tell apart without colour. The kind comes from
  one table keyed by class (`icons.CLASS_KINDS`); plugins' objects get the generic icon unless they subclass a known
  kind. The rows' text is unchanged. The icons grow and shrink with View → Text size (below).
- **One text size for the whole app: View → Text size** (Smaller, Normal, Larger, Largest: 85%, 100%, 115% and 130%
  of the system's font). Dialogs, panels, tables, result windows, help, the code editors and the Immediate console all
  follow, and so do charts on screen and the objects' icons; exported and copied figures keep their fixed sizes. The choice is kept for the
  next start and applies at once, without a restart; windows reflow and still fit (a dialog scrolls up and down on a
  small screen, never sideways). The per-window zoom (Ctrl+=, Ctrl+-, Ctrl+0) is unchanged and multiplies the text
  size. No shortcut of its own: the zoom keys are taken.
- **Consistent spacing.** Margins and spacing in the app come from a few named sizes on a 4-pixel grid that scale with
  the text size (`pymetrix.ui.metrics`). Every dialog has the same margins; a section heading (a form's "Sample"),
  the Advanced settings and Show the code toggles, the Start window's headings and a group box all have the same room
  above them; the deliberate exceptions say why where they are set.
- **The model editor reads the QPM toolkit's IRIS dialect, as `read_iris` does.** A file that `read_iris` built
  (`!modelname`, hyphenated or aliased sections such as `!Transition-Variables` and `!dynamic-equations`, `!shocks:transition`,
  `//` and `#` comments, `name:` equation labels, descriptions after names, `!parameter-values`) failed in
  `ModelSource(text, "iris")` with "unknown section !modelname": the editor's check had its own section list and
  splitting. It now uses `read_iris`'s own (one section table, comment stripping, declaration and equation-name
  reading, with places kept), so `check()` is clean and `build()` gives `read_iris`'s model; errors in the dialect are
  still placed at their line and column, and a `%` inside a quoted description is no longer taken for a comment.

### Mac

- **Message boxes say what failed on a Mac.** macOS draws message boxes without a title (Qt drops it there), so a
  failed dialog step's "Estimate an equation: could not run", and "Could not save the project", "Could not open the
  project" and the app's other failure titles, were lost on a Mac, leaving only the bare error. There the title is now
  the first line of the box's text; other systems are unchanged.
- **One BLAS thread on a Mac too.** NumPy on a Mac uses Apple's Accelerate, which threadpoolctl cannot limit, so
  estimation, sampling, identification and sweeps ran with Accelerate's own threading there. On macOS 15 or later
  pymetrix now sets Accelerate's own switch (single-threaded for a limit of one, restored afterwards); before macOS
  15 the limit still does nothing there (docs/known-gaps.md).
- **Help → Keyboard shortcuts gives a Mac's keys everywhere.** The Code windows' Find was listed as Ctrl+F; it now
  reads ⌘F on a Mac, as the menus' keys already did.
- **Tooltips name a Mac's keys.** The workspace buttons (⌘1 to ⌘9, ⌘` for Code), the Code window's Save, Find,
  Replace and Comment, the spreadsheet's Apply (⌘↵), a result's list of views (⌘⇟, ⌘⇞) and the Start window's tour
  (⌘K finds any command) said Ctrl+… on a Mac; they now say the keys as the platform does, through one helper
  (`pymetrix.ui.keys.key_text`, Qt's native text, which the Keyboard shortcuts list also uses). Linux and Windows
  read as before (the Apply tooltip says Ctrl+Return, its key; Replace shows the platform's own Replace key, or none
  where the platform has no Replace key). A test keeps "Ctrl+" out of the app's text outside a short list of reasons.

### Assistant (plugin)

- **Full context to a model on this computer.** Under the local model's address, **Full context (it stays on this
  computer)** also sends the steps' code and lets the model read an object's tables when it asks, without asking
  each time, since nothing leaves the computer. The record keeps what was sent. It is the project's choice, off
  until ticked.
- **Continue where you left off.** A reopened project offers its last conversation with the assistant (**Continue
  where I left off**). It is put back on screen from the project's record and given to the model with the next
  question. It is only offered when questions go to the same place, with the same mode and full-context choice, as
  when it was held, so answers made from full context never go to a destination told less. **New conversation**
  starts afresh; the record numbers each conversation.
- **Proposal cards show their whole reason.** They sit below the conversation in a split you can drag, and scroll;
  a long reason (as local models give) was cut off to one line.

### Project

- **CI on a push to `main` includes one macOS job** (full, macOS, Python 3.13) beside Windows, so a change that breaks
  only on a Mac shows on the merge rather than at the weekly run. Pull requests still run the Linux subset;
  docs/releasing.md now lists which jobs run on each event.
- **Plugins can be released to PyPI.** The `release` workflow asks which package to release: pymetrix or one of the
  plugins in `packages/`. A plugin is tagged `<plugin>-v<version>`; the workflow checks the tag against the plugin's
  version, builds it, publishes it to TestPyPI, installs it from there and loads its entry points before PyPI.
  docs/releasing.md has the steps.
- **The R comparison for TRAMO-SEATS runs on a pull request only when it touches seasonal adjustment** (the plugin,
  `seasonal.py`, `jdemetra.py`, `extension.py` or the workflow). Every push to `main` still runs it, as do the weekly
  and on-demand runs.

### Fixes

- **No crash on ticking a series in a list.** Ticking an entry in a dialog's list (Regressors in Estimate →
  Cointegrating regression, for one) refilled the list while Qt was still telling the dialog's other handlers about
  the tick, so a handler after the refill was handed an entry already deleted: a crash with PySide6 6.6 and on macOS
  once the dialog had a row condition. A list now keeps its entries when its choices have not changed, and one
  handler per list runs the others in turn.
- **`show()` goes to a window still open.** With two app windows, closing the older one first left `show()`, once
  the other closed too, sending results to the closed window: nothing was shown or printed. A result now opens in the
  newest window still open, whichever closes first, and `show()` prints again once every window has closed.
- **Every field in view in a dialog has its access key.** When a dialog has more fields than free letters, the
  letters went to fields in the order they were first given out, so a field in view could be left without one while
  a hidden setting had a letter it could have taken (Estimate → Equation with GMM: Steps). The fields in view now
  keep their keys, and hidden settings take the letters left.
- **Opening or closing a dialog's Advanced settings refits the window with PySide6 6.6.** The section scheduled the
  refit (and a hidden field's access key its second focus) with `QTimer.singleShot(0, dialog, callable)`, a form
  PySide6 6.6.0, the oldest supported version, does not have: it raised TypeError in the slot, so the dialog kept its
  old size. A new helper, `pymetrix.ui.timers.single_shot`, uses that form where PySide6 has it and otherwise a
  single-shot timer owned by the dialog, so the callable still never runs once the dialog is gone.
- **Closing a window no longer leaves two threads behind.** The Immediate window's in-process Jupyter kernel keeps a
  ZeroMQ context of its own, with an I/O thread and a reaper; stopping the kernel never ended it, so every window
  closed kept both threads for as long as the app ran (a Windows test worker had over 200). The console now terminates
  the context when it shuts down, and the test suite shuts down consoles its tests leave open.
- **No crash after TRAMO-SEATS when a window with a timer is freed.** Once Java was running, JPype ran Python's garbage
  collector on a Java thread whenever Java's had run; a window or dialog freed there was destroyed on that thread with
  its timers still registered, and the next timer event crashed the app (an access violation on Windows). While the app
  runs, Python's automatic collection is now off and the GUI thread collects instead, a few times a second
  (`pymetrix.ui.collector`); the test suite does the same once it has made a QApplication.
- **CI on Windows names the C/C++ code behind a crashed test worker.** The Windows jobs turn on Windows Error
  Reporting's crash dumps for python.exe before the tests (clearing the runner's SEM_NOGPFAULTERRORBOX, which kept
  crashes from it); when a worker dies of a native fault (an access violation, 0xC0000005), the job prints the
  faulting thread's native stack with cdb and keeps the dump as a `crash-dumps-…` artifact for five days. A passing
  run pays only the few seconds of setting this up.
- **CI's native stacks put the faulting thread first.** The Windows jobs' crash-dump step prints each dump's exception
  and faulting thread in full, then every thread summarised (counts by module, each distinct stack once), then
  `!analyze -v`, from separate debugger runs: a worker's hundreds of threads had pushed the faulting one out of the log.
- **The assistant's server answers a wrong address every time.** It sent its "404 Not Found" before reading the
  request's body and then closed the connection, which reset it when the body had just arrived; on Windows the reset
  could lose the answer, and the client saw "connection aborted" (WinError 10053) in a few requests in a hundred.
  The body is now read first, and the answer is the same 404 as before.
- **The JDemetra+ reference job installs libcurl's headers before pak**, which it has to build from source when
  CRAN has a newer pak than Posit's binaries for the runner's Ubuntu (pak 0.11.2 broke it on 8 November 2026); the job
  also names its runner image (ubuntu-26.04) and R (4.6.2).

## 0.1.0a14: development build (6 November 2026)

### Estimation & tests

- **Regression without a formula: `pymetrix.ols(y, X, cov=..., constant=True, weights=None, clusters=None,
  hac_lags=None, hac_correction=True, missing="drop", names=None)`.** For code that runs many small regressions
  (loops, simulations, model building): `y` a Series or 1-d array, `X` a DataFrame, Series, mapping of named
  columns or 2-d array (named by `names=`, else `x1`, `x2`...). It returns the `FittedEquation` that
  `Equation("y ~ x1 + x2").fit(data, method=OLS(cov=...))` gives on the same data: the same least-squares code, so the
  same coefficients, standard errors (classic, White, HAC with its lags and correction, one- and two-way clusters by
  columns of `clusters=` or index levels), statistics, residuals, views, tests, diagnostics and forecasts, and the same
  provenance (fingerprint of the data used, rows used and why others were not, method, backend), except
  `vintage_request = {"policy": "direct"}`: the data were passed directly. A `PeriodIndex` (or dates with a frequency)
  makes the data a time series, as in a dataset. In a session the call is recorded as Python code; the arrays are not
  copied into the project. 10,000 regressions of 40 observations on 3 to 6 regressors: 6.1 ms each by formula and
  `Dataset`, 1.0 ms by `ols` on pandas (6x), 0.8 ms on numpy arrays (8x); `benchmarks/ols_arrays.py`.
- **Breusch-Godfrey without a constant: `auxiliary_constant=`.** pymetrix's auxiliary regression has exactly the
  equation's regressors (Breusch 1978; Godfrey 1978; Greene), with zeros for the missing initial lags and R-squared
  about the residuals' mean; statsmodels' `acorr_breusch_godfrey` always adds a constant, so for an equation without
  one the two differed. `BreuschGodfrey(lags, auxiliary_constant=True)` (Run test → Test settings, **Add a constant
  to the auxiliary regression**) adds it, matching statsmodels; the default, and every result with a constant in
  the equation, is unchanged. The test's help says which convention it follows.
- **The diffuse log likelihood's constant terms, documented, and statsmodels' convention as an option.** With diffuse
  (non-stationary) states, pymetrix's log likelihood is the exact diffuse likelihood of Durbin and Koopman (2012,
  section 7.2.2): the first `d` (diffuse) periods contribute `-1/2 (log 2 pi + log F_inf)` per observation, and every
  observation counts `log 2 pi`. statsmodels' `UnobservedComponents` and `SARIMAX` report by default the likelihood of
  the later observations given the first `d` (Harvey's; their approximately diffuse start drops the first `d`
  periods), so their log likelihood is higher by `d/2 log 2 pi + 1/2 sum log F_inf`, the same at every parameter value
  where the diffuse part of the system has no parameters: 7.367 for a local linear trend with a quarterly seasonal
  (`d = 5`, `5/2 log 2 pi + log 16`), 1.838 for a local linear trend, 0.919 for a local level. Estimates and standard
  errors are the same either way; the log likelihood, AIC, BIC and HQ move by the constant (twice it). New
  `diffuse_terms="include" | "exclude"` (default `"include"`, today's results) on `StateSpace.fit`, `.loglike`,
  `.filter`, `UnobservedComponents.fit`, `StateSpaceSystem.loglike` / `loglike_observed`, `statespace.loglike` and
  `diffuse_loglike`, and `Model.estimate` (Kalman filter only); `FittedStateSpace.criteria(diffuse_terms=)` gives the
  log likelihood, AIC, BIC and Hannan-Quinn in either convention from any fit; a non-default choice is recorded in
  `provenance.method["diffuse_terms"]`. Dialogs: **Diffuse periods in the likelihood** under Advanced in Unobserved
  components, State space model and Estimate model. Checked against statsmodels (exact diffuse filter with its
  burn-in) to 1e-8 on a local level, a local linear trend, a seasonal UC model and an ARIMA(1,1,1), and the offset
  against `d/2 log 2 pi + 1/2 log det(X X')` (rows of `X`: `Z T^(t-1)`) for `d` = 1, 2, 3 and 5. Help topic
  "State space and the Kalman filter"; `docs/guide.md` (State space) and `docs/validation.md`.

### Data & dialogs

- **Temporal disaggregation, extended.** `TemporalDisaggregation(...).fit(low, high, aggregation=C)` takes any
  aggregation matrix in place of the conversion, so calendar- and fiscal-year totals (or quarters) can be mixed and
  can overlap; C·y = Y holds exactly. `aggregation_matrix(high, periods)` builds one from periods of any frequency
  (`pd.Period("2020", "Y-JUN")`); a Matrix, a DataFrame, a high-frequency dataset of weights (one series per value),
  a CSV, Excel or Parquet file or an array also do. Rows with no low-frequency value are dropped; the rest are
  checked (independent, within the indicators' sample). **Soft constraints** (`soft=` a standard deviation, or
  `{period: sd}` with the rest exact): the regression methods treat it as measurement error on the aggregates
  (GLS, its scale by maximum likelihood), Denton as a penalty; as it goes to zero the result is the exact one, as it
  grows the indicator path. **Litterman** (`litterman`, `litterman-minrss`: a random walk with AR(1) increments;
  rho = 0 is Fernández). **Denton in seasonal differences** (`differences="seasonal"`, lag 4 or 12, with
  `level_penalty=`, by default 0.001, on first differences) keeps the indicator's seasonal pattern. Chow-Lin's and
  Litterman's rho is searched in [0, 0.999] by default, as in R's tempdisagg; `rho_bounds=(-0.999, 0.999)` allows
  negative values, and an estimate at an end of the range is now noted in the summary and the provenance. Defaults
  are unchanged, and so are the results they give. The Temporal disaggregation dialog has the new methods and
  options (aggregation matrix from a workspace matrix or dataset, or a file; soft constraints; seasonal
  differences).
- **Two-way reconciliation.** `reconcile(data, components, total, low=None, fixed=(), method="denton")` moves
  components (disaggregated series, say) as little as possible so that they add up to their high-frequency total
  every period while each keeps its own low-frequency totals; fixed components are not moved. Methods: Di Fonzo and
  Marini's multivariate Denton, proportional (`denton`) or additive, and least-squares balancing in proportion to
  the values; `weights=` sets how much each component moves. The constraints hold to rounding error, contradictory
  ones are reported, and `Reconciliation.diagnostics()` gives each component's adjustments and gaps before and
  after. **Data → Transform → Reconcile components…**.

### Models & DSGE

- **A loss to rank a scenario set's scenarios.** `ScenarioSet.with_loss(loss, desired=None, discount=1.0)` sets a
  quadratic loss as optimal control's: the sum over the periods solved and the variables weighted of discount^t ×
  weight × (value − desired)². `losses()` gives each scenario's loss, split by variable, and less the baseline's
  (negative: better than the baseline); the scenarios' summary lists it. The window has a **Loss** tab and the
  `policy_brief` report template includes it. In the app: **Loss**, **Desired values** and **Discount** in Compare
  scenarios, recorded as `scenarios(...).with_loss(...)` (or `compare_solutions(...).with_loss(...)`).
- **Sequential Monte Carlo: `target` is now `ess_fraction`.** `FittedModel.smc(ess_fraction=0.5)` and
  `pymetrix.models.bayes.smc(..., ess_fraction=)`: the share of the particles that the weights' conditional
  effective sample size is kept at in each tempering step (higher means more, smaller steps). Same default and
  meaning; no argument is named `target`. The Model → Sequential Monte Carlo… dialog's advanced field is now
  **Effective sample fraction** (`RunSMC.ess_fraction`, schema 2): projects and scripts saved with `target` open
  and replay unchanged.
- **Deprecated:** `smc(target=...)` still works for one release, with a DeprecationWarning saying to use
  `ess_fraction`; giving both raises a SpecificationError.

### App & figures

- **The window in front is obvious.** Its title bar takes the theme's accent colour (the palette's Highlight, the
  title in HighlightedText) with a thin frame of the same colour; the other windows' titles are muted. It follows
  whichever window comes to the front, on the Fusion, Windows, windowsvista and windows11 styles and on light and
  dark themes alike: the colours are the palette's (the bar darkened a little where the palette's own pair would read
  at less than 4.5:1). The panel with the keyboard focus gets a thin accent line along its top.
- **One set of colours.** Errors, warnings, successes, links and secondary text take named colours from one place
  (`pymetrix.ui.theme`), each with a light-theme and a dark-theme value, rather than a dozen slightly different reds,
  greens and blues written where they were used. Each reads at 4.5:1 or more on the window and list backgrounds (the
  old error red, link blue and warning amber did not on a light grey window), and secondary text is a grey derived to
  read at 4.5:1 too: the palette's placeholder text it used, half-opaque black on Qt's default palette, was 3.9:1.
- **Dialogs show the essentials; expert options fold into Advanced settings.** Each command dialog shows the data
  or object it acts on, the formula, variables or series, the method, the sample and the result's name; settings most
  steps leave alone sit in the collapsed **▸ Advanced settings** section: VAR's lag search limit and Bayesian prior
  variants, draw counts and burn-in (impulse responses, historical decomposition, TVP-VAR, BVAR-SV, forecasts,
  bootstrap tests), seeds, double machine learning's folds, repeats and treatment learner, the breaks' trimming,
  long-memory bandwidths, Plot series' shading, events, reference lines and value labels, axis splits and annotation
  geometry, report themes, and plugins' tuning (vine copula selection, Black-Litterman's tau and delta). No field,
  default or argument changed, and a field without a default is never folded away (a test checks every command).
  The section opens by itself when a reopened step changed one of its settings or one is not valid, and its header
  counts the changes (**Advanced settings (2 changed)**); it has its own access key, a hidden field's key opens it
  and goes to the field, and whether it was left open is remembered for each dialog (closed at first).
- **Show the code, in every dialog.** Under each dialog's fields, **Show the code** gives the Python the step will
  record, following the fields as they change, with Copy; folded by default, and kept open in every dialog once an
  expert opens it. The figure's Format… form shows its change as matplotlib's keywords, which can be typed over: what
  is typed is what OK runs. In the figure's right-click menu, **All its properties…** is now **Edit as code (every
  property)…**.
  Open, the code takes its height from the form's share of the screen, so a dialog still opens within a 1024 by
  600 screen with the Advanced section open too; folded, the form has its share back.
- **Summary statistics grouped, not listed.** Under a result's table, the "Label: value" lines (Method, Sample,
  R-squared, S.E. of regression, Log likelihood, the information criteria, Durbin-Watson, a test's distribution...)
  are grouped under small headings: Estimation, Fit, Information criteria, Residual checks, and Other for a label
  not recognised. Labels are muted on the left, values on the right, numbers right-aligned so their decimals line
  up. A wide window puts the groups side by side, two or three across; a narrow one stacks them. Notes that are
  sentences (warnings, explanations, a test's null hypothesis) follow as text; none is left out. The coefficient
  table fits its columns, with more room in each cell, a bold header and every other row shaded. The same layout
  is in a notebook (`_repr_html_` of a fit, a test and every other result shown through a table) and in an HTML
  report. The plain text (`print(fit)`, Copy summary), CSV and Markdown are unchanged. The grouping of labels is
  one table in `pymetrix.wording` (`STAT_GROUP_PREFIXES`, `stat_group`).
- **One statistic a line in more summaries.** Results that wrote their statistics in one line ("Log likelihood
  -280.58; AIC 565.17; BIC 570.38") now write one "Label: value" line each, with a fitted equation's names (Log
  likelihood, Akaike info criterion, Schwarz criterion, S.E. of regression...), so they are grouped too: ARIMA,
  exponential smoothing, ARDL, MIDAS, Markov switching, Markov-switching VAR, systems of equations, VAR (and a
  FAVAR's VAR: its criteria one a line, its largest root), VARMA, VECM, structural VAR estimates, DSGE estimation,
  the OccBin filter, count series models, spatial models, conditional logit, dynamic factor models, pooled mean
  group, and in Finance the copulas (constant, time-varying, DCC), vines, multivariate GARCH and dynamic
  Nelson-Siegel. Their printed summaries and Copy summary change accordingly; the values are the same.
- **A test's values right-aligned.** The value column of a test's table (statistic, df, p-value) is right-aligned
  in its window and in HTML, as a coefficient table's numbers are, also where the df is written as text.
- **Coming from EViews, MATLAB/IRIS or Dynare.** Two help pages, **Help → Coming from EViews** and **Help → Coming
  from MATLAB/IRIS** (also linked at the top of the help contents), map the familiar objects to pymetrix's
  (workfile and page to a project and a Dataset, equation object to FittedEquation, model object to Model, spool to
  Report; IRIS's `model`, `sstate`, `solve`, `simulate`, `filter`, `estimate` and databanks; Dynare's blocks and
  commands), with a table of commands and menu items: where each is in the app and the Python call. They link the
  defaults that differ, say what is different by design (recorded steps, scripts, Undo, projects) and how to bring
  models across (`read_eviews`, `read_iris`, `read_mod`, the model editor's Write as). **Find anything** (Ctrl+K)
  knows the familiar names from the same tables (`pymetrix.coming_from`): typing `genr`, `smpl`, `ls`, `wfopen`,
  `freeze`, `spool`, `sstate`, `dbload`, `stoch_simul` or `estimated_params` offers the command, as "Generate
  series… (EViews: genr)", after whatever pymetrix's own names match. The X-13 and TRAMO-SEATS rows name the
  seasonal plugin (`pymetrix_seasonal.X13()`, `pymetrix_seasonal.TramoSeats()`) and point to the core's Seasonal
  adjustment dialog; EViews' `seas` is classical decomposition, which needs no plugin.
- **One house look for every chart.** Every pymetrix figure is drawn with one set of matplotlib settings
  (`pymetrix.figure_style`), in the app, scripts, notebooks, reports and exported files alike: the default theme's
  Okabe-Ito colours in a fixed order (safe with the common colour-vision deficiencies), a light grey grid of major
  lines behind the data (on bar charts across the values only), no top or right spines, short ticks pointing
  outwards, and the same sizes for titles, labels, ticks and legends. Type is DejaVu Sans, which matplotlib always
  ships, so a chart looks the same on every machine; in the app it is the app's own font when matplotlib has it
  (the family Qt really draws in, else the one the app asks for), and DejaVu Sans when it has neither: an alias
  ("Sans Serif"), or nothing at all where Qt finds no fonts, is never handed to matplotlib to log "font not found".
  The settings apply to pymetrix's figures only: your own matplotlib plots and `rcParams` are untouched. A theme's
  style sheet still has the last word, and `fig.matplotlib_code()` writes the same settings into its script.
- **Charts follow a dark theme, and are sharp on high-resolution screens.** Under a dark palette a chart is drawn on
  the window's own colour with light text and a subdued grid; its dark greys (an "actual" line, reference lines,
  notes) turn light so they still read, and colours stay as they are. Copied and saved images stay light. The
  canvas draws at the screen's device pixel ratio from the start (and zoom keeps it), with the figure's size in
  inches unchanged, so saved projects and layouts do not shift.
- **Fan chart legends shade as the chart does.** A fan's bands overlap, so the inner ones are darker on the chart;
  their legend keys now show that shading (90%, 60%, 30% from light to dark) rather than three equal swatches.
- **Format… and a right-click menu on figures.** A right-click on a figure (a two-finger click or Ctrl+click on a
  Mac) opens a menu for what is under the mouse. On an arrow, note, text box, line, band or change marker: **Format…**,
  **Edit the words…**, **Bring to front**, **Send to back**, **Edit as code (every property)…** and **Delete**. On a series:
  **Format series…**, Figure style filled in with the series. Anywhere in a panel: **Format axes…**, **Draw an
  arrow**, **Add a note here…**. And always the figure's titles and shading, Copy image and Save. **Format…** is a
  form in words and lists, not keywords: an arrow's colour (with a colour picker), line width, head, head size and
  curve; a text box's box shape, fill and edge; a line's style; a band's opacity; a change marker's shape and label.
  A double-click on an item opens it too. Each change is a Change a style step, so Undo, replay, reports and the
  figure's matplotlib code follow (`pymetrix.ui.chart_format`).
- **Right-click menus in Problems, the Report panel, Code windows, the Script panel, the Lab book and on windows.**
  Problems: for a step, Show the step in History, Open its dialog filled in, Copy its code; for an out-of-date
  result, Open and Recalculate; for a plugin, Plugins…; and Copy the problem (a double-click does the first). The
  Report panel: edit, open the result, move (up, down, to the top or the end), add a heading or paragraph after,
  remove. A Code window: Run this line or the selection, Run the whole script, Comment, Find and **Help on "name"**,
  the documentation of the name under the mouse. The Script panel: Copy the whole script, Open in a Code window. The
  Lab book's entries: a note on that entry (recording its number), or the entry copied. A window's title bar, or its
  tab: Copy the window as an image, Add to the report, Close the other windows, Tile, Cascade.
- **Right-click menus in the spreadsheet and on result tables.** In the data window, a right-click on the cells
  offers Copy, Paste, **Fill down** and **Clear (make missing)**, each one change for Undo and pending until Apply,
  then the selected series' **Plot…**, **Describe…**, **New series from it…**, **Keep as a new dataset…**,
  **Rename…**, **Remove**, **Freeze** and **Series info**; on a series' heading, the same and **Copy the column**.
  A right-click on a result's table adds **Sort by** the column under the mouse (the rows shown only; **Back to the
  table's order** undoes it), **Show as a heatmap** and **Add to report** to its copy options.

### Seasonal adjustment (plugin)

- **X-13ARIMA-SEATS and TRAMO-SEATS move to a plugin, `pymetrix-seasonal`** (`packages/pymetrix-seasonal`; the first
  split in `docs/design/plugin-split.md`). They need programs outside Python (x13as; Java and JDemetra+), so the core
  no longer carries that install risk. STL and classical decomposition stay in the core.
  - **Installed:** nothing changes for users. The methods appear in the Seasonal adjustment dialog as before, and
    `from pymetrix import X13`, `from pymetrix.seasonal import X13` and `pymetrix.jdemetra.install()` still work.
    Recorded scripts import them from the plugin.
  - **Not installed:** a project that used them opens with that step kept, not run, and the plugin named.
  - **Install:** from the repository, `pip install -e "packages/pymetrix-seasonal[jdemetra]"`. `pymetrix[jdemetra]`
    now means the plugin's extra, and JPype is no longer in `[all]`.
  - **For other plugins:** a seasonal method can be given the series' periods (`needs_periods`; Extension API,
    below).

### Assistant (plugin)

- **What an assistant may be told, in one tested place** (`pymetrix.disclosure`; stage 2 of the assistant design,
  its core part). `describe_session(session)` describes a project in `metadata_only` terms: each object's name, kind,
  series and variable names, counts, sizes, period labels and settings that are identifiers, whole numbers or
  true/false, and the latest steps by dialog and what they made. It is an allow-list: data values, numbers with
  decimals, formulas, file paths, labels and other free text, report text and the code of steps never appear, and a
  name that is not an identifier is counted, not quoted. `MODES` lists the confidentiality modes (`off`, the
  default; `metadata_only`; `full_context`; `local_model`). A test fills a project with marked values, a formula,
  a path, labels, report text and typed code and checks none reaches the description.
- **Ask Claude in the app** (`pymetrix-assistant`, the Assistant panel's new **Ask** tab; stage 2, step 2). A
  question goes to Anthropic's API with the project in metadata only. The answer comes with proposals: **Open…**
  opens the step's dialog filled in, for you to run with OK, and **Skip** drops it. The model runs nothing and sees no
  result, and it never proposes Python.
  - What is sent is the project's choice, off until chosen: the panel asks the first time, and **What is sent…**
    shows the exact text.
  - The API key is kept in the system keychain (**API key…**).
  - The Allow connections controls of stage 1 are on the **Connect** tab.
- **What the assistant proposed stays visible** (stage 2, step 3).
  - A step an assistant proposed, and you ran from its dialog, says "proposed" in History. A comment above it in
    the script names who proposed it, and the lab book records it. The mark is saved with the project.
  - Extension API 1.9 carries the mark (`Session.proposing`, below).
  - The Ask tab keeps a record in the project: each question, the exact text sent, the answer, and what became of
    each proposal (run as step N and which settings you changed first, closed, or skipped). **Record…** shows it.
- **Ask a model on your own computer** (the `local_model` mode): Ollama, LM Studio or another OpenAI-compatible
  server, for those without an Anthropic account. Nothing leaves the machine: only a localhost address is accepted,
  and requests bypass proxies and refuse redirects. It gets the same metadata, tools, proposals, record and History
  mark as Claude. **Find models** lists the server's models.
- **Full context, to Anthropic** (the `full_context` mode). With each question the assistant is also sent the code
  of the project's steps, and it can ask to see one of an object's tables (estimates, tests, data). Each send is
  shown to you first and goes only if you press **Send**; the record keeps what was sent.
  `pymetrix.disclosure.describe_session` takes the mode.
- **Course mode for the assistant.** A course note can say `assistant: explain`. While that course is loaded, the
  assistant explains methods and results but proposes no steps, and an outside assistant cannot connect.
  `assistant: off` turns the assistant off. The rule is `pymetrix.help.Course.assistant`, and the panel names the
  course that set it.

### Extension API

- **Extension API 1.9** (additive): `Session.proposing(CommandClass, by)` and `CommandRecord.proposed_by`, which
  mark a step an assistant proposed. The Assistant plugin uses it, and now requires pymetrix 0.1.0a14.
- **Seasonal methods given the series' periods.** A seasonal method class can set `needs_periods = True` to be
  given the series' periods and a dict for its provenance notes. X-13 and TRAMO-SEATS in `pymetrix-seasonal` use it,
  so that plugin requires pymetrix 0.1.0a14.

### Fixes

- **Narrow windows with a large font (Windows): words break, choices wrap.** A dialog's radio choices (Method,
  Standard errors, What switches, Objective, ...) go onto more lines where the form is narrower than them side by
  side, so a large font no longer makes System of equations, Cointegrating regression, Markov-switching VAR, VECM
  restrictions or Optimize portfolio scroll sideways on a laptop screen; where there is room they stay on one line.
  A field too wide to sit beside the labels goes under its own label rather than holding the form wider than the
  window (Reconcile's method, VECM's deterministic terms with the Advanced section open).
  In the Start window, a word wider than the room (in a demo's description, the title, the gallery line) breaks
  where it must, so the window keeps to a narrow workspace without cutting text off.
- **Fixed, on Python 3.11 the desktop app could end with "Fatal Python error: none_dealloc: deallocating None"** after
  a while in use. PySide6 6.12.0 drops a reference to `None` on every Qt call that returns nothing (a setter,
  `update()`), harmless where `None` is immortal (Python 3.12 and later) but fatal on 3.11 once enough calls have run.
  The `qt` and `all` extras now leave PySide6 6.12.0 out on Python 3.11 (6.11.3 is the newest release without the
  fault there); later Pythons keep it. A test checks that the installed binding keeps `None`'s reference count.
- **Fixed, a crash with no message after TRAMO-SEATS had run (Linux).** Java, started from the main thread, took
  that thread's stack to be its default thread stack size, 1 MB rather than the usual 8, and put its guard pages
  there, so later work in the same session (the app's windows, a script) could overflow the stack and end the
  process without a word. Java now starts with a thread stack size as large as the main thread's (`ulimit -s`).
- **Tests: a test process that crashes says why.** Each pytest-xdist worker keeps a crash report (its last steps,
  every thread's stack on a fatal signal, and what it wrote to stderr last, Python's own fatal-error message among it),
  and CI prints the reports, with the worker's exit status, Java's error file and the kernel's crash lines, when a job
  fails.

## 0.1.0a13: development build (5 November 2026)

### Models & DSGE

- **A scenario set: several named scenarios against one baseline, compared side by side and reported together.**
  `ScenarioSet` has a `baseline`: the one given (`scenarios(..., baseline="tight")`, the Baseline field of
  **Model → Scenarios → Compare scenarios…**), else one named "baseline", else the first; `with_baseline(name)` compares the same
  scenarios with another. `deviations(variable, percent=False)` gives each scenario less the baseline;
  `impact(variables, at="average" | "end" | "peak" | a period)` a scenario per row and a variable per column, how far
  each departs from the baseline; `plot(variables, deviations=True)` the departures, the baseline drawn first in the
  paths. Its window adds the **Impact** table, a **Less the baseline** graph and every scenario less the baseline (it
  showed the second less the first only). A new report template, `policy_brief`, puts the scenarios, the Impact
  table and both graphs in a report. `difference(scenario)` now defaults to the baseline.

### App & figures

- **Split axes.** `ybreak=(low, high)` (or `"6:12"`) splits a figure's value axis, leaving out the values
  between: each panel they fall inside is drawn in two parts, one above the other, each as tall as its range, with
  break marks, so a spike no longer squashes the rest. `xbreak=(first, last)` (or `"1986Q1:2004Q4"`) splits the time
  axis, leaving out those periods: two spans side by side on one value scale. Panels the break does not reach are
  drawn whole. Recorded styles reach both parts, the title and legend go on the first; saved results keep the split
  and `matplotlib_code()` writes it. In the app: **Split values** and **Split dates** in Plot series' Advanced
  settings and in Edit… → Titles, shading and marks.
- **Arrows drawn on a figure as in a spreadsheet's chart.** An **Arrow** button on the figure's toolbar: press
  where the arrow starts and drag to where it points. The arrow is drawn as you drag, added at once when you let go
  (an Add a note step, no dialog; two clicks still work) and left selected, its ends ready to drag. A double-click on
  an arrow, line or band opens Change a style on it.
- **Formulas are checked as you type.** Formula fields (Generate series, Derived series, Estimate → Equation and the
  other estimators that take one, Define equation, the templates of Equation for each selected series, and Rows where)
  were checked only when OK was pressed. A moment (300 ms) after typing stops, the formula is parsed as the step will
  read it (nothing is computed): a mistake shows in red under the field with the parser's reason and where ("Expected
  ')' at character 16, after “log(consumption”"), and OK waits until it is fixed; a name the dataset does not have is a
  grey hint with the nearest name ("Not in the data: incme (did you mean income?)"), which does not hold OK
  (`pymetrix.ui.formula_check`).
- **Open demo project lists the demos.** File → Open demo project… was a dropdown of cut-off lines. It is now a small
  dialog listing each demo with what it shows and which windows it opens, in the Start window's list: Up and Down
  move, Enter or a click opens, Esc cancels (`pymetrix.ui.demo_chooser`). `pymetrix-gui --demo NAME` and Reload demo
  are unchanged.
- **No dialog scrolls sideways at 1366 by 768.** System of equations and Equation for each selected series (and, with
  a larger font, seven more) opened with a sideways scroll bar one scroll bar wide: their forms open shorter than their
  content, and the vertical scroll bar took its width from the fields. A form's least width now leaves room for its
  vertical scroll bar whenever that shows (checked for every dialog with this machine's font, a wider one and
  Windows' style).
- **Access keys on dialog fields.** Each field label of a dialog has an access key (Alt and the underlined letter goes
  to the field), from the label's own words, unique within the dialog and none of OK's, Cancel's or Help's
  (`pymetrix.forms.access_keys`); each label's buddy is the field's input itself (the text box, a file's path, the
  chosen radio button).
- **The Model menu follows the modelling workflow.** Its 23 top-level lines become 12: write the model (Model editor,
  Define equation, Template model, Import, Export model), Check model, then one submenu per stage: **Solution** (Solve
  model, Add factors; Rational expectations, Second-order solution; Occasionally binding constraints, OccBin filter),
  **Estimation** (Calibrate model; Estimate model, Metropolis-Hastings, Sequential Monte Carlo; Estimate DSGE-VAR),
  **Analysis** (Identification; State-space form, Kalman filter, Data contributions, Shock decomposition; Forecast from
  estimated model; the former State space submenu), then Policy, Scenarios and Matrix. The submenus are named by nouns, so
  "Model → Estimation → Estimate model…" never reads like the Estimate menu. Estimate → VARs and local projections
  now lists the estimators first (TVP-VAR next to the other VARs), then VECM and cointegrating regression, local
  projections, then identification and what it shows (Structural VAR, Proxy SVAR, Impulse responses, Variance and
  Historical decomposition), and the lag-order searches last. Command ids are unchanged; the docs' paths follow.
- **Every menu line has an access key.** Each line of every menu (core and plugins', and the lines a menu adds as it
  opens: recent projects, open windows, Undo's step) has an underlined letter unique within its menu (Alt+M, S, R:
  Model → Solution → Rational expectations…). Keys are given from the label: the first free first letter of a
  significant word, then any free letter, rearranging earlier lines when that frees one; a label that marks its own
  (E&xit) keeps it (`pymetrix.commands.menus.with_access_keys`). History's and the dialogs' menu paths now name the
  submenu too ("Model → Solution → Rational expectations…").
- **A demo opens with its results in view.** Opening a demo project (File → Open demo project…, the Start window, a
  Guide case study) left the workspace empty. It now opens the demo's headline results, each on the view that shows
  the work (forecast_round: the round's fan chart, the VAR behind it; consumption: the dynamic consumption function;
  nk_estimation: the posterior; policy_and_nonlinear: the zero-lower-bound episode), selects it in Objects, and says in
  the status bar what is open and where to look next (`pymetrix.demos.headline(name)`).
- **The Start window puts the demos first.** At 125% scaling on a 1366×768 laptop the demo list started below the
  fold. The Start window now opens with one line of introduction, the four ways to start two by two, and the demo
  projects; the tour of the workspaces and scripts is folded under **About this window** (the chart gallery link stays under the buttons).
- **The Guide's buttons stay in view.** Open…, Show me, Back, Next and Start over sit under the part of the Guide that
  scrolls (the step's text and the list of steps), so a short dock no longer scrolls them away; a long case-study
  title shortens rather than pushing the reload button off the edge.
- **OK waits for the fields a step needs.** 165 of 166 dialogs that open with a required field empty let OK run the
  step anyway: it failed, and a broken line of Python (`forecast = .forecast(data, span=('', ''))`) went into History
  and Problems. OK is now disabled until every field marked * has a value, and a line above the buttons (and OK's
  tooltip) names what is missing ("Choose Fit; fill in Start and End to run this step."). The * marks exactly those
  fields (`pymetrix.forms.needs_value`; a field whose empty value means something, as Solve's Start and End, is not
  marked). A step whose code is not Python is refused before it runs and never recorded. A start or end period's
  default (the sample's first or last period) reads in the text's colour, as "2000Q1 (first period)", not in the grey
  that looked disabled.
- **A picker with nothing to pick says so.** An object field with no object of its kinds showed internal class names,
  "(no FittedEquation,FittedVAR,… available)", which opened Forecast 1,278 px wide. It now says what is missing in
  words, under the field ("No estimated models yet: make one first (Estimate → Equation… or Estimate → VAR…)"), with a
  button that opens the dialog that makes one, and the dialog keeps a normal width.
- **Template models solve from Model → Rational expectations….** After Model → Template model…, Solve and Rational
  expectations showed an empty Equations list. Rational expectations now takes a template or Dynare model (recorded as
  `re = nk.solve()`) and picks the newest one; Solve says that a template is solved with Rational expectations, with a
  button to it.
- **Failed steps in plain words.** Every error box was titled "Error" and showed the library's text ("[Errno 21] Is a
  directory: '.'", "zero-size array to reduction operation maximum which has no identity"). A failed step's box is now
  titled after its dialog ("Forecast: could not run"), says what went wrong in plain words with a next step (a folder
  for a file, no observations in the sample, series that do not cover the sample, nothing left after missing values,
  a division by zero), and keeps the technical text under **Show Details…**; pymetrix's own messages are kept as they
  are (`pymetrix.ui.messages.explain`). The box opens over the dialog, which stays as it was, to correct.
- **Fan charts start at the last actual, with the legend clear of the data.** The forecast round's graph (Lab 3's
  headline figure) had its legend over the data and the dates, and a gap between the history and the fan. Fan charts
  (`ForecastRound.plot`, `fan_figure`, a stochastic simulation's fan) and forecast intervals (`forecast_figure`: a
  forecast's or a BVAR's predictive Graph) now start at the last actual value, the bands opening from it, and show one
  legend in a row above the first panel. A panel's new `legend_loc` places its legend: `""` the best place inside
  (as before), `"above"`, or any matplotlib `loc`; it is saved with the figure and in its matplotlib code.
- **Result windows list their views down the side.** A fitted equation's 13 tabs and a VAR's 9 ran behind scroll
  arrows, even maximised at 1366×768; at 125% scaling only three or four showed. A result window now lists its views
  down its left side (`pymetrix.ui.view_switcher.ViewSwitcher`), every one in view and named in full, grouped under
  Summary, Tables, Graphs, Diagnostics and Provenance when there are six or more; Up and Down (and Ctrl+PgDown,
  Ctrl+PgUp) move between them; the view picked last is where the next window of that kind of result opens, and a
  window keeps its view when its result is recalculated. The switcher takes `QTabWidget`'s calls (`count`, `tabText`,
  `widget`, `setCurrentIndex`...), plus `titles()`, `select(title)` and `current_title()`.
- **Guided case studies, as a plugin** (`pymetrix-guide`, in `packages/pymetrix-guide`; first version, experimental;
  `pip install pymetrix[guide]`). A case study is a Markdown note in a course folder with fenced `pymetrix-step`
  blocks: a dialog, its settings and a declarative check (an object exists or has a type, a series is in a dataset,
  a dialog's step ran), with optional `title`, `summary`, `demo` and `level` front matter. `##` sections before the
  first step make an introduction, shown as pages before step 1; each step can name its `stage` of the workflow and
  say `why` it is done and what to `look` for in its result. The **Guide** panel (View → Guide) shows the
  introduction, then one step at a time with a strip of the workflow's stages ("Stage: Judgement — step 8 of 19");
  **Open…** fills in the step's dialog, **Show me** runs it, and each step ticks itself when its check passes,
  following the history (Undo takes the tick back, Redo gives it again). The steps are ordinary recorded steps, so
  the script, the project and the lab book keep them. Lab 3, the forecast round, ships as the first case study: an
  overview of the forecast workflow, the scenario it illustrates, and 19 steps in seven stages. `check_case_study`
  reports bad blocks with their line, and warns about a case study with no introduction or a step with no text.
  [Writing a case study](docs/case-studies.md).
- **The Start window's chart gallery line is a link.** It named a repository path
  (`examples/gallery/chart_gallery.ipynb`) that meant nothing in an installed app and could not be clicked. Run
  from a checkout, it is now a **Chart gallery** link that opens the notebook in the system's default application;
  an installed copy, which does not ship the repository's examples, leaves the line out. It sits under the
  buttons, so it shows at any window size (at the foot of the window it was cut off when the window was short).
- **Dialogs speak in words.** 1,284 of the 1,493 field labels in the menu dialogs were Python argument names ("Var",
  "Exog", "Dist", "Reps", "Rf", "Mce", "Low", "High"). One display-name table (`pymetrix.wording`) now labels every
  field of every registered dialog, the core's, the finance plugin's and the settings sub-forms of every test,
  method, filter and variance model: 614 argument names, with 352 per-command overrides where one name means
  different things ("Low-frequency data" in MIDAS, "Horizon" for an impulse response's `periods`). Labels are in
  sentence case, with no colons and units where they help (Expiry (years), Width (inches)). Each field's tooltip,
  and its label's, ends with the Python argument it sets (*Python: exog=*). A plugin's field the table does not know
  reads as its name's words.
- **Choices show names, scripts keep codes.** Method `fmols / ccr / dols` reads "FM-OLS (fully modified)", "CCR
  (canonical)", "DOLS (dynamic)"; Missing `drop / raise` reads "Drop rows with missing
  values" / "Stop with an error"; copula families, GARCH errors, MGARCH models, learners and dozens more read as
  names, in sentence case, each with its code in its tooltip. The step, the history and the script record the code
  as before (`method='dols'`). A series' adjustment shows as "Not seasonally adjusted" (not `nsa`) in the
  spreadsheet's description panel and the dataset's data dictionary.
- **One Advanced settings section per dialog.** Dialogs had an Advanced tab and, on Main, a sub-form's own
  "▸ Advanced settings" expander (Equation's method settings, Run test's test settings). Every dialog now has one
  collapsed **▸ Advanced settings** section at the bottom of its form, shown only while something in it applies; it
  holds the command's advanced fields and the chosen method's or test's, under the sub-form's label. Reopening a step
  that changed an advanced setting opens it. The Jupyter forms follow suit. The fields, and what steps record, are
  unchanged.
- **Dialog titles say what the dialog does.** Titles come from the menu item, less its "…": Model → Import → FRB/US
  XML file… was titled "US XML file" (the title was cut at the last "/" of the menu path; only the first "/" now
  separates a menu from its label, in titles, history, workspace buttons and help). The Model menu's **Check
  model…**, **Solve model…** and **Calibrate model…** (were Check…, Solve…, Calibrate…) and Data → **Derived series
  for each selected series…**; one-word titles that said too little now say more (Estimate an equation, Spectral
  analysis, Identification check, Compute returns, Forecast backtest).
- **Terms used in pymetrix.** The app's words follow one glossary (series for a column of data, variable for a
  model's, sample, Start and End, estimate, estimated model, horizon, draws and replications, British spelling):
  the in-app help topic *Terms used in pymetrix* and [the guide's section](docs/guide.md#terms-used-in-pymetrix).
  Calculate's mode items read **Recalculate automatically** and **Recalculate on request (F9)**, and the Start
  window's **Load example data…** has the ellipsis of a button that opens a dialog.
- **Menus where they are looked for.** **Forecast…** (a forecast from an estimated model) moved from Estimate to the
  top of the **Forecast** menu, which now lists forecasts, then rounds, then their evaluation; **Gregory-Hansen
  cointegration test…** moved from Estimate → VARs and local projections to **Test**, beside Johansen; **Random
  generator** moved from View to **Calculate**. The finance plugin's 28 items, one list that ran off a laptop's
  screen, are grouped under **Risk**, **Copulas**, **Portfolios**, **Options**, **Fixed income** and **Credit**
  (Returns… and Performance… stay at the top). Command ids, steps and scripts are unchanged.
- **File → Exit (Ctrl+Q)**, Quit on macOS, last in the File menu; it asks to save unsaved work as closing the window
  does. The menu bar has access keys (Alt+F for File, Alt+S for Estimate, Alt+O for Forecast...; a plugin's menu takes
  a free letter, Alt+I for Finance).
- **Keyboard shortcuts lists Redo's two keys.** Redo answered, and the list showed, the platform's every binding
  ("Ctrl+Y, Alt+Shift+Backspace, Ctrl+Shift+Z, Redo"), which pushed the Command column out of view; it is Ctrl+Y and
  Ctrl+Shift+Z, and Command takes the width. The core workspaces keep **Ctrl+1 to Ctrl+6** whatever plugins are
  installed (Finance moved Report to Ctrl+7); a plugin's workspace takes Ctrl+7 on.
- **Panels that say what they are empty of, in one pattern.** Objects, History, Problems, Report, Script and the
  Model editor's Problems tab now say "No … yet: how to get some" inside their own view, at its top (Objects put its
  line under an empty list with a sideways scroll bar; the Model editor's Problems tab was blank). The Objects list
  shows its Status column only once a result is out of date, not computed or frozen, and never scrolls sideways.
  History hides # and Time at first, so Code has room in a 270-pixel panel (right-click the header to show them);
  From's tooltip gives the menu path, the step's number and its time.
- **A status bar that fits and follows.** While the status bar says something (a step's outcome, a demo's guide),
  the last step's line gives it the room (messages were cut off); with no dataset, no empty cell is left; the window
  brought to the front is selected in Objects and named in the status bar, which said "No object selected" while a
  result was in front. A time series counts periods, not rows, in the status bar, a dataset's overview and status
  line, and the spreadsheet.
- **Result windows open at the workspace's size** (most of it, up to 1100 by 760 pixels), not a fixed 680 by 460
  that left a 3-by-3 grid of impulse responses 70-pixel panels. The app's icon replaces Qt's wherever the window is
  built (the launcher set it already).
- **Result windows in plain words.** Copy producer command reads **Copy the step's code** (and in Objects' menu,
  **Show the step in History**); Copy matplotlib code reads **Copy plotting code**; the figure toolbar's Values toggle
  reads **Show values**; the Fields view is **Python access**; the corner's Add to report, which adds the whole
  result, reads **Add result to report** beside each view's own Add to report. Table columns are as wide as their
  headers ("imaginary", "modulus", "converged" were cut), each header in full in its tooltip. A VAR's summary names
  its criteria (AIC (total), not AIC_TOTAL) and shows them to six significant figures (FPE 8.84e-14, not 0.0000);
  impulse responses are titled "Impulse responses: Cholesky (VAR order)", not with parentheses inside parentheses.
- **Counts and plugins in words.** The Model editor says "1 equation for 1 endogenous variable"; Help → Plugins says
  what a plugin provides in words ("1 panel, 2 report notes, 1 step observer", not registry names), its Provides
  column wrapping instead of scrolling. Help's contents follow the page shown (its entry selected, its section open),
  and a dialog's Settings table shows defaults as words (data, not 'data') and descriptions in sentence case.
- **A dialog opens with the keyboard on its first field.** It went to the form's scroll area, an extra Tab stop
  before the first field (and the tab bar another); the scroll area takes no focus now.
- **A demo is built in the background.** Opening a demo (File → Open demo project…, Reload demo project, the Start
  window) ran its steps with the window frozen; nk_estimation, which estimates a model, froze it for over ten
  seconds. Its steps now run as a long step does: the window stays live, the status bar shows progress and Cancel,
  and a cancelled demo leaves the work open as it was.
- **The Lab book panel explains its lists.** Its objectives list says what it is for while there are none ("No
  objectives yet: a brief's objectives and hypotheses are listed here, to tick…"), Checks and Latest lab-book
  entries wrap (in full in their tooltips) instead of scrolling sideways, the first entry reads "lab book started"
  rather than "0 start · not recorded", and Curve… reads **Specification curve…**.
- **Find anything lists commands before help pages.** On a like match a menu item now comes before a help page, and
  a dialog's own help page (reached by F1 in the dialog) no longer sits beside its menu item: "var" gave
  "VAR · Help (Commands)" and "VAR · Help (Models)" among the commands.
- **The Code toggle gives All its panels back.** Turning Code on and off in All hid the Immediate panel a first run
  shows; Code off now puts back the code panels All showed before it was turned on.
- **The Immediate window follows a dark palette** (qtconsole's dark colours); it stayed white. Figures keep their
  white background, as they print and export.
- **Smaller things in dialogs and data windows.** A text field's grey hint is short ("e.g. recession == 0", not "a
  condition on the rows, e.g. recession == 0 or year >= 19…"), the full help in its tooltip and F1; an End before
  Start shows in End's text colour (with its reason above the buttons and for screen readers), not a style-sheet
  border that replaced the spin box's arrows. An unknown function in a formula says "did you mean log()?" without
  the 150 function names (the error box points to the help instead; the names stay under Details). The series
  browser gives FRED's results the window's width (a third was left empty), its note in sentence case and the
  "Enter a FRED API key" line in full; a dataset's Variables view heads its columns in words (Source key, not
  source_key) and says to select series before its buttons act. The demo picker (File → Open demo project…)
  lists short lines: it was 1,081 pixels wide.
- **Window titles in one pattern, "name — kind".** A VAR's window read "var — VAR" beside "bvar — Fitted BVAR": it is
  "var — Fitted VAR" (and "Fitted VECM"); the model editor's "Model editor: model" is "model — Model editor"; a
  solution's overview is headed "Solution g_solution", not "Dataset g_solution".
- **A dialog that opens a little too tall has room for its scroll bar.** A form a few pixels taller than its share
  of the screen (Solve model, State space model, Compare scenarios at 1366 by 768) opened without room for the
  vertical scroll bar, which then covered the right edge of its fields.
- **Generate series for each.** **Data → Generate series…** has a **For each** field: names (`gdp cons inv`),
  wildcards (`*_sa`, `ip_*`) or both, or the series picked in a dataset's series list (**Generate for each…**). Series
  and Formula are then templates: `{x}` is each series (`{x}_g`, `100*d(log({x}))`), `{1}`, `{2}`... the parts a
  wildcard matched (`ip_*` with `{1}_growth` makes `us_growth` from `ip_us`), `{{` and `}}` literal braces. A preview
  table lists every new series and its formula before it is made, flagging invalid names, formulas that do not parse
  or use missing series, names made twice and series that exist (Replace decides), and says so when nothing matches;
  OK waits until it is clean. The step records the expansion as one ordinary call listing every new series
  (`data = data.with_series(gdp_g='100*d(log(gdp))', ...)`, or `derive` with Keep updated), so scripts replay exactly
  whatever series are added later; the step keeps the templates, so reopening it (History, projects) shows them.
  Empty For each is the single series, as before; steps saved earlier open unchanged. In code,
  `data.with_each(series, name, formula, derived=False, replace=False)` does the same and is recorded as the same
  expanded call; `pymetrix.data.each.expand_each` and `preview_each` give the expansion and its checks. Panels:
  computed within each entity. A dialog whose step is built from the workspace now records the call as it was
  before the step ran (a wildcard's matches, not the series the step added). Help topic "Generate series for each".
- **An AI assistant in the open app** (`pymetrix-assistant`, a plugin; stage 1 of `docs/design/assistant-plugin.md`).
  View → Assistant, **Allow connections**: an assistant on this computer (Claude Code, VS Code, other MCP clients)
  works in the window's own session through pymetrix's MCP tools, at an address with a secret in it, which the panel
  shows and copies (with the Claude Code command). Its steps run as yours do: one at a time, in the background, in
  History, undoable, and recorded by a lab book as an agent's; the panel lists them. No Python, no file writes, no
  network data. Unticking it, or closing the app, stops it (extension API 1.8, below).

### Extension API

- **Extension API 1.7** (additive): `AppInterface.open_demo(name)`, so a plugin's panel opens a demo project as
  **File → Open demo project…** does, asking to save unsaved work first; an unknown name raises `NotFoundError` with
  the demos there are, and an interface made without the app raises `NotSupportedError`. The Guide panel uses it for
  a case study's demo and **Start over**, and still points to the File menu with an earlier extension API (1.5 or 1.6).
- **Extension API 1.8** (additive): `build_mcp_server(session_of=, run=, call=)` and `MCPPolicy`, pymetrix's MCP
  tools over a session that lives elsewhere. The Assistant plugin uses it.

### Fixes

- **Fixed, an arrow with no words could not be selected, moved or resized** on the figure: matplotlib's hit test
  misses a thin arrow line. An arrow is now picked within a few pixels of its line.
- **Fixed, a second arrow drawn on a result's graph replaced the first:** it now joins the figure already made from
  it (`<result>_graph`).
- **Fixed, `AppPanel` with an unknown dock area** raised an `ImportError` instead of its `SpecificationError`.
- **Fixed, a backtest's sample in a report's appendix** (and its Provenance tab) was its first two origins, "2015Q1 to
  2015Q2" in Lab 3's report for origins running to 2022Q4: `provenance.sample` took the second origin, not the last.
  It now reads "origins 2015Q1 to 2022Q4 (32 re-estimates), estimated on 2000Q3 to 2015Q1 at the first and 2000Q3 to
  2022Q4 at the last" (the re-estimates are recorded in `provenance.spec["re-estimates"]`); a backtest saved before
  shows its origins from its specification. Combinations say they combine backtests over those origins. Rolling and
  recursive fits and quantile processes, which had no row, now gather their fits' provenance (`RollingFit.provenance`:
  the windows' ends and the first and last estimation samples; `QuantileProcess.provenance`) and show it in the
  appendix and a Provenance tab.
- **Fixed, the Start window was hidden under the panels.** It opened at a fixed 560 by 560 pixels at the
  workspace's corner, so where the workspace was smaller (the Report workspace on a laptop: Objects and History on
  the left, Report on the right) Qt moved it partly under the Objects panel, cutting off its text and buttons, and
  the demo list scrolled sideways. It now opens sized to the workspace's visible area and centred in it: at its
  natural size where there is room, no larger than the area, never under a panel, and it scrolls when the area is
  smaller than its least size. It follows the area as panels are shown, docked or resized, and the window is
  resized, until it is moved, resized or maximized. The demo list wraps its entries (the full text is also in the
  tooltip) with no sideways scroll bar. Checked at 1366 by 768, 1280 by 720 and 1920 by 1080 in every workspace,
  and beside the Guide panel.
- **Fixed, the Assistant panel's server could not start in an app opened from the desktop shortcut** ("Unable to
  configure formatter 'default'"): uvicorn's logging set-up needs a console, which an app started without one has
  not. The server now leaves logging to the app.
- **The Start window's demo list on Windows.** At 1024 by 600 with every panel open, Windows' list items kept a
  width wider than the list (its style's item padding on top of text wrapped to the list's width), so every demo was
  cut off at the right and the window scrolled sideways. The demo and recent-project lists are now a column of
  wrapped entries (`pymetrix.ui.fit.EntryList`) laid out like any wrapped label, the same in every style: a click,
  Enter or Space opens an entry, Tab and Up/Down move between them, and the tooltip holds the full text.
- **The Start window never scrolls sideways.** Where the workspace is narrower than the page's longest word (Windows
  CI at 1024 by 600 with every panel open), the page was held at that word's width and a sideways scroll bar
  appeared. Its scroll area now never scrolls sideways (`scroll_area(..., sideways=False)`): the page is always as
  wide as the window and its text and buttons wrap to it, and a demo's text breaks after hyphens as well as
  underscores (`2025Q1-2026Q4`), with the full text in each entry's tooltip.
- **Running code after another window had closed could crash the app.** Every window's console shares IPython's one
  shell, and a closed window's console left its hooks on it, so code run in a later window also refreshed the closed
  window and its plugins' panels (the Guide's, the Lab book's), whose widgets Qt might have deleted: a segmentation
  fault. A window's console now takes its hooks off the shell when the window closes (or the console is deleted),
  a closed window's panels stop following the history, and the extension API drops a panel's `refresh` once Qt
  deletes the panel; the Guide and Lab book panels also check that their widgets are still there.
- **Tests: the window-fit check left layout items behind.** It walked layouts with `itemAt`, whose items PySide6 6.6
  keeps referenced; once Qt deleted one, a widget made later at its address came back as a `QWidgetItem` ("no
  attribute 'installEventFilter'", the oldest-versions job). It now finds a layout's widgets without `itemAt`.
- **Switching workspaces could stop with an error.** The workspace's tools bar took the action that
  `QToolBar.addAction(text)` returned, which PySide6 could hand back as the wrapper of a toolbar layout item deleted
  at the same address ("'QWidgetItem' object has no attribute 'setToolTip'"). Each tool's action is now made, then
  added.
- **Undo and Redo in every workspace.** Ctrl+Z and Ctrl+Y did nothing outside All: the Edit menu was hidden there,
  and an action in a hidden menu does not answer its keys. Edit is now shown in every workspace, and every menu
  action with a shortcut (Undo, Redo, Save, Open, Find anything, Recalculate...) is also added to the window, so its
  keys work whichever menus the workspace shows.
- **The progress bar of the window that is open.** Closing a window cleared the app's progress bar and menus even when
  a newer window had registered its own since, so a step then ran with no progress bar or Cancel. A window now
  clears only its own. This was also why a background-step test failed now and then in CI.
- **A folder chosen as a file, on Windows.** Opening a folder as a file is refused there (PermissionError) rather
  than reported as a folder, so the message said permission was refused. A path that is a folder now says "Choose a
  file, not a folder" whatever the error.
- **The Start window's demo list at its narrowest.** A demo's name with no space in it (`policy_and_nonlinear`) did
  not wrap, so with a wider font in a narrow workspace its entry was wider than the list; names now break after an
  underscore. The list also lays its entries out again at once when its width changes (not 100 ms later), and the
  ways to start go in two columns only where the page's own margins and spacing leave room for them (they were
  counted as a fixed 24 pixels, and a style that spaces by the kind of widget gave no spacing to count, so the
  buttons could go in two columns a few pixels short and the window scroll sideways).
- **The Start window in a very narrow workspace.** At 1024 by 600 with every panel open the workspace is
  about 200 pixels wide, and with a larger font (DejaVu Sans on Linux, Segoe UI on Windows) the ways to start and the
  "About this window" toggle, each on one line, were wider than that, so the window scrolled sideways. Their text now
  wraps onto a second line where one is too narrow (`pymetrix.ui.fit.WrapButton`), the lists' headings wrap too, and
  the ways to start go in two columns only where each has its text on one line.
- **The Guide's buttons in a narrow dock.** Where Back, Next and Start over are too wide to sit side by side (Windows'
  wider buttons in a dock 300 pixels wide), Start over goes on a row of its own instead of the buttons scrolling
  sideways.

## 0.1.0a12: development build (3 November 2026)

### Models & DSGE

- **Fixing or holding a variable in some periods only.** `Scenario(..., partial=True)` (or `partial=["x"]` for some
  variables) applies `fix=` and `hold=` only in the periods their paths give a value: there the variable is exogenous
  at it and its equation is dropped (or its free variable solved for); elsewhere (no value, or NaN) its equation
  determines it as usual, and a held variable's free partner keeps its data. Newton and Gauss-Seidel, compiled or
  interpreted, solve each period's own equations, so the result equals solving the fixed periods and then the rest;
  stochastic draws follow the same equations. `PerfectForesight` takes partial fixes (the variable's equation is
  `x = value` in the fixed periods) and refuses partial holds; optimal control refuses both. Without `partial` a
  fix or hold with gaps is the same error as before. Model → Solve: Partial (Advanced) for its holds.
- **Missing inputs before solving.** `Model.missing_inputs(data, span, scenario=None)` lists each period, equation
  and input (`x`, `c[-1]`) an equation lacks: exogenous series and starting values before the span, after the
  scenario's paths, fixes (partial ones too), holds and free variables; values the solve determines are not inputs.
  `Model.check(data, span)` keeps it as `ModelCheck.missing` (`scenario=` optional; the check's rows are unchanged),
  shown as Missing inputs in its result window.
- **Convergence by period.** `Solution.convergence`: a DataFrame by solved period of the solver's iterations, the
  largest absolute residual at the end and its equation, and whether the period converged (Newton, Gauss-Seidel and
  the compiled period solvers; perfect foresight with each period's residuals and the stacked iterations in every
  row; `None` for a first-order solution). `converged` and `iterations` are unchanged. A period that does not converge
  raises as before, the `ModelError` carrying `convergence` with that period marked `False`. With draws, the table
  is the deterministic solution's. Shown as Convergence in the solution's window and kept with a saved solution.
- **`Model.from_file` reads model files.** It used to say reading `.model` files was planned; it now reads by the
  file's extension: `.mod` (Dynare, `read_mod`), `.model` (IRIS, `read_iris`), `.prg` (an EViews program,
  `read_eviews`) and `.xml` (an FRB/US-style model file, `read_eviews_xml`), returning the `Model` the reader's result
  holds. Keyword options go to the reader (`params=`, `mce=`, ...); another extension is refused with the ones it
  reads, and a missing file raises `FileNotFoundError`. The readers themselves still give the template, with its
  shocks, their sizes and the measurement.

### App & figures

- **The default layout fits a laptop screen.** At 1366 by 768 (or 1280 by 720) the Script, Immediate and Problems
  panels took about half the height, leaving the result windows some 250 to 380 pixels. In a default arrangement (a
  first run, a workspace not yet arranged, **View → Reset layout**) the bottom panels now take a fifth of the window's
  height (120 to 240 pixels) and the left panels a fifth of its width (260 to 360), kept so as the window is resized
  until a panel's edge is dragged or a panel moved; the result windows get about two thirds of the height in every
  workspace. A saved arrangement is never changed.
- **The Objects panel keeps each object's type in view.** In a narrow panel a long name is shortened (in full in its
  tooltip) rather than pushing the Type column out of sight.
- **A failed step run again successfully is no longer a problem.** When a dialog fails and the same dialog then runs
  successfully on the same target (the object it makes, or else the one it works on), the failure is resolved: it
  stays in History, greyed and marked "failed, resolved" (its tooltip names the step that resolved it), and no longer
  counts in Problems. Undoing that step makes the failure count again; typed code is never resolved this way.
  Projects and replay are unchanged (failed steps are neither saved nor replayed).

### Speed

- **A quicker `import pymetrix`.** `scipy.stats` and `scipy.signal` (which imports it) are loaded on first use, not
  when pymetrix is imported (`pymetrix._lazy`): about 1.6 s to 1.1 s warm, more on a cold start.
- **Multivariate GARCH, panel VARs, long expressions and lags are faster, with the same results.** The BEKK, VECH
  and DCC likelihoods run their recursions over all periods at once: a full VECH fit takes about 30 s instead of
  260 s, and diagonal VECH, BEKK and asymmetric DCC fits about a tenth of the time. A panel VAR splits its sample by
  entity once (the wage panel's historical decomposition with 20 draws: about 3 s instead of 22 s; panel VAR fits
  several times faster). Differentiating a long expression no longer walks each subtree again (the Jacobian of a
  240-term sum: 0.5 s instead of 24 s), and `Dataset.lagged` shifts consecutive periods by position, which speeds
  up estimation, forecasting and backtests that take many lags.

### Lab book (plugin)

- **The project brief in the lab book** (`pymetrix-labbook`, research-audit stage 3, first part). `brief(...)` records
  the project's question, objectives, hypotheses (with what would support or contradict each), outcomes, intended
  data and methods before the work; calling it again amends it, with a reason, and both stay in the chain.
  `skip_brief` records that there is none. `note(...)` records the reasoning behind a choice. Steps run inside
  `objective("O1", "H1")` are linked to what they address. `verify` reports a brief written after the work began,
  objectives with no analysis, analyses linked to none (exploratory) and hypotheses added after results on them.
  In the app, the Lab book panel (View → Lab book) writes the brief, its amendments and notes, links the steps run
  to the objectives ticked, and shows the brief's checks and the latest entries as the work goes on.
- **The pre-registered analysis plan** (`pymetrix-labbook`). `lock_plan(...)` locks the exact specifications, the
  datasets, the sample and exclusion rules, the hypotheses and the primary outcomes before the data are read, with a
  hash of the plan; changing it needs a reason. Each later step is labelled planned or exploratory, and `verify`
  reports the deviations: planned data read before the lock, planned specifications not run, exploratory steps, and
  each change with the work done before it. **Plan…** in the Lab book panel does the same in the app.
- **A private brief, proved by its date** (`pymetrix-labbook`). `commit_brief(...)` keeps the brief in a private file,
  with a random salt, and puts only its hash in the lab book, for time-stamping outside pymetrix; `reveal_brief(...)`
  discloses it at publication, checked against the commitment and counted as written when committed. In the app:
  "Keep it private" in the brief form, and Reveal… in the Lab book panel.
- **Counting what was tried** (`pymetrix-labbook`). Each fit's outcome, sample and estimates go into the lab book;
  `tried(session, "fit")` says where a result stands among the specifications fitted for its outcome ("1 of 23"),
  every fit counting, kept or not; `specification_curve(...)` draws them. `verify`, the panel's checks and its
  Curve… window show the same.
- **An AI auditor's tools** (`pymetrix-labbook audit study.pymx`, research-audit stage 5). A read-only MCP server
  over a project's lab book: summary, entries (by kind, outcome or range), the brief, deviations from the brief and
  plan, each fit of an outcome, and the verify report. The assistant is told to cite entries, flag patterns for a
  person to judge and give no verdict. It never writes the project, and it is separate from the researcher's own
  assistant. Needs `pymetrix-labbook[audit]`.

### Extension API

- **Report notes** (extension API 1.6). A plugin registers a `ReportNote` (`report_notes` group): a line about each
  result a report exports, under its own heading, before the appendix. Export report's new **Plugins' notes** option
  (Advanced; `plugin_notes=True`) adds them; it is off by default, because the notes come from the session's record
  and a report's recorded script cannot write them again. The lab book's note says how many specifications of the
  result's outcome were tried.

### Fixes

- **docs/features.md** has a row for second-order estimation and the particle filter (bootstrap or guided, particle
  marginal Metropolis-Hastings, the particle smoother; experimental), taken out of the OccBin row, and rows of their
  own for the No-U-Turn sampler and the analytic Kalman-filter gradient (beta), taken out of the Bayesian
  estimation row.
- **A step run in the background** (the progress bar and Cancel) no longer lets Python's garbage collector run on its
  worker thread, where it could free Qt objects left from earlier windows off the GUI thread: a crash, or the window's
  timers stopping. Collection waits for the GUI thread while the step runs.
- **A step run in the background** also keeps a collection started on another thread from freeing those Qt objects:
  JPype runs one on a Java thread whenever Java's collector has run (after TRAMO-SEATS has started Java), and a
  library can turn automatic collection back on during the step. The objects that exist when a step starts are
  frozen until it ends, and the collector is turned off again if something turned it on.
- **The default panel layout** fits again a workspace left before its panels were sized to the window (on a slow
  machine), and sizes the Objects panel and the bottom panels from the font, scroll bar and toolbars as they are, so
  the Type column stays in view and the result windows keep most of the height with a larger font (as on Windows).

## 0.1.0a11: development build (3 November 2026)

### Data & dialogs

- **Load from connector, and a series browser to find the codes.**
  - **File → Load from connector…** reads from FRED, the World Bank, SDMX services or a plugin's connector: the
    provider (the installed connectors, `pymetrix.io.connectors()`), series codes, first and last periods and, where
    the connector keeps them (FRED, through ALFRED), a vintage date; it writes the address `Dataset.read` takes
    (`fred://GDPC1?start=1990Q1`), so the step replays in code. FRED addresses take `start=` and `end=` (the periods
    kept after the download) and World Bank addresses `start=` and `end=` (for `date=`). Readers describe their
    addresses with `register_reader(scheme, reader, Connector(...))`.
  - **File → Browse series…** searches and browses FRED (series search and categories; FRED's web service needs an
    API key, from `FRED_API_KEY` or typed in the browser for the session only, while reading series by ID still needs
    none), the World Bank (the indicators of a source, the World Development Indicators by default; sources, topics
    and countries) and SDMX providers (a provider's dataflows, then a picker per dimension of the chosen dataflow's
    data structure, with the series key previewed as it is built). Results show title, code, frequency, units, first
    and last period and last update, with the provider's notes beside them; several can be selected. **Load** reads
    them as a recorded `Dataset.read(address)` step (replay needs neither the browser nor the cache); **Add to Load
    from connector…** opens that dialog with the codes filled in.
  - In code: `pymetrix.connectors.search("worldbank", "gdp per capita")`, `browse(...)`, `structure("sdmx",
    "ECB/EXR").key(...)` and `to_frame(...)`, all answering with one `SeriesInfo` type. Searches are kept on disk for
    a day and metadata for a week in `~/.pymetrix/cache/connectors` (`refresh=True`, or "Ask again" in the browser,
    skips them; `configure_cache`, `cache_entries`, `clear_cache`); requests are kept without their credentials and no
    key is ever written. `Connector` descriptions say whether a connector can be searched (`search=`,
    `search_note=`); plugins add searchers with `pymetrix.connectors.register_searcher`.
    `register_sdmx_provider(..., structure_url=, agency=)` makes an institution's own SDMX service searchable. Help
    topic "Data connectors".
- **Dialogs for frequency conversion and aggregation.** **Data → Transform → Convert frequency…** (`data.to_freq`:
  to quarterly, annual, a July-June fiscal year, monthly or weekly; sum, average, first or last for every series, or
  each series by its measure with rules for some under Advanced; to a higher frequency it points to Temporal
  disaggregation) and **Data → Panel → Aggregate over entities…** (`data.aggregate`: totals or averages by period, or
  by a category and period). `to_freq` and `aggregate` are now recorded calls, so typed code and the dialogs record
  the same step. Help topic "Changing frequency and aggregating".

### Estimation & tests

- **New dialogs: tests that need the data.**
  - **Test → Weak-instrument tests…**: Anderson-Rubin (a test of one coefficient, or its confidence set over a grid),
    Stock-Wright S and the C (difference-in-Sargan) test, on an equation estimated by IV or GMM (its equation,
    instruments and sample are used), with the fields each test needs.
  - **Test → Non-nested tests (J, Cox)…**: one fitted equation against another.
  - **Estimate → VARs and local projections → Gregory-Hansen cointegration test…**, beside Cointegrating regression.
  - **Estimate → Quantile process…**: a fitted equation's coefficients across quantiles, with bands and least squares.
  - `anderson_rubin`, `anderson_rubin_set`, `stock_wright`, `c_test`, `j_test`, `cox_test` and `quantile_process` are
    now recorded calls, so typing them records the same step as the dialogs.
- **Dialogs for principal components and factor analysis**, in **Estimate → Factors**: **Principal components…**
  (`PCA`: components kept, standardized or not, sample) and **Factor analysis…** (`FactorModel`: number of factors,
  no, varimax or promax rotation, sample); the result windows show the loadings, the number-of-factors criteria or
  test and the scores. **Data → Add results to dataset…** (Next ▸ on the results) adds the components, or regression
  or Bartlett factor scores, as series. Scripts using the core `FactorModel` no longer import the finance plugin's
  result class of the same name over it. Help topic "Principal components and factor analysis".
- **New dialog: heterogeneous panels.** **Estimate → VARs and local projections → Panel mean group and CCE…**: mean
  group, CCE mean group, CCE pooled or the pooled mean group (whose window has its Hausman test).
- **Spectra and long memory dialogs.** **Test → Spectrum…**: the periodogram, a smoothed spectrum or the
  cross-spectrum (coherence, phase and gain) of two series, with the bandwidth. **Estimate → Time series → Long
  memory…**: d by GPH or the local Whittle (each with its power), or an ARFIMA(p, d, q).

### VARs & identification

- **Dialogs for more VAR identification and VAR types** (Estimate → VARs and local projections):
  - **Impulse responses…**, **Variance decomposition…** and **Historical decomposition…** add the schemes MaxShare
    (the shock explaining most of a variable's forecast-error variance up to a horizon: Variable, Horizon and,
    advanced, the first horizon) and News (the same with no impact effect, Barsky and Sims); responses and variance
    decompositions add Heteroskedasticity (Rigobon: Breaks, the first period of each new variance regime), and
    responses Generalised (`var.girf`, Pesaran and Shin). `HeteroskedasticitySVAR.fevd(periods)` (new) gives the
    variance decomposition in the first variance regime.
  - **BVAR with stochastic volatility…** (`BVARSV`), **Markov-switching VAR…** (`MSVAR`: what switches, the number of
    regimes, starts) and **Quantile VAR…** (`QuantileVAR`). **Impulse responses…** takes their results, with Period
    (the BVAR-SV's volatilities) and Regime (the MS-VAR's) under Advanced, and their windows offer it under Next ▸.
  - **VARMA…** (`varma`), and under Estimate → Nonlinear **Threshold VAR…** (`threshold_var`) and **Bilinear
    model…** (`bilinear`); **Test → Threshold VAR linearity (Tsay)…** (`tvar.test`, also Next ▸ on the result).
- **VECM tests dialog.** **Test → VECM restrictions and stability…** (also Next ▸ on a VECM): Johansen's tests on the
  cointegrating vectors (`test_beta`, H written `1 0; -1 0; 0 1`) and of weak exogeneity (`test_weak_exogeneity`), and
  the eigenvalue fluctuation test (`fluctuation_test`, with Start, Draws and Seed).
- **Zero and sign restrictions together** (Arias, Rubio-Ramírez and Waggoner 2018). `SignRestrictions` takes
  `zeros={"monetary": ["gy", "pi"]}` (variables a shock does not move on impact) and `long_run_zeros={...}` (nor in the
  long run, the cumulated response), with or without signs; a shock may have zeros alone. Rotations are drawn
  column by column in the null space of the zeros (ARW's algorithm), signed by each shock's first sign and kept when
  every sign holds, with ARW's importance weights (the volume-element ratio, computed numerically) so that the kept
  draws come from the posterior conditional on the zeros; they are resampled by weight. It works wherever sign
  restrictions do: median and median-target responses, bands across the set, from bootstrap draws or from a
  Bayesian VAR's posterior draws (ARW's one rotation per draw, in passes, weighted), variance and historical
  decompositions, narrative restrictions. New module `pymetrix.zerosign`; new **Zeros** field (and **Long-run
  zeros**, advanced) in the Impulse responses, Variance decomposition and Historical decomposition dialogs, written
  `monetary: gy, pi`. Sign restrictions without zeros are unchanged.
- **Historical decompositions: bands, and more kinds of VAR.**
  - Bands: `historical_decomposition(draws=..., alpha=0.05, seed=0)` gives pointwise quantiles of each shock's
    contribution over a Bayesian VAR's posterior draws (each draw with its own coefficients, residuals, baseline and
    impact matrix; under sign or zero-sign restrictions a rotation accepted for that draw), or over the identified set
    at the estimates under sign restrictions. The result's `lower`, `median` and `upper`, `bands_table(variable)` and
    `plot_bands()` (shaded bands, median, point); the result window adds the bands' graph and tables. The default
    (`draws=0`) is the point decomposition as before (a BVAR's at the posterior mean).
  - Panel VARs: `pvar.historical_decomposition(draws=0, alpha=0.05, seed=0, entity=None)` decomposes each entity's
    data (GMM on forward orthogonal deviations or within least squares) into the identified shocks' contributions
    (Cholesky by default, or `pvar.identify(...)`) and the baseline from the entity's first lags and its fixed effect;
    a `PanelDecomposition` holds one `Decomposition` per entity (`hd[entity]`, `hd.select(entity)` for the views of
    another, `hd.summary()` with each entity's sample and fixed effects, `hd.to_frame()` long). Bands are quantiles
    over the coefficient draws the panel VAR's impulse-response bands use. `FittedPanelVAR` keeps its rows in levels
    (`levels`) and `identify` is a recorded call.
  - Proxy SVARs: `psvar.historical_decomposition(draws=0, alpha=0.05, seed=0)` splits each variable into the
    proxy-identified shock's contribution, the other shocks' together and the baseline, with bands from Jentsch and
    Lunsford's moving-block bootstrap draws (the same draws as the responses' bands for the same seed). `ProxySVAR`
    keeps its proxy (`z`) and block length for the bootstrap.
  - BVAR-SV: `FittedBVARSV.historical_decomposition(coverage=, draws=)`, draw by draw, each period's shocks through
    that period's impact matrix A^-1 D_t, the mean over draws with bands. MS-VAR:
    `FittedMSVAR.historical_decomposition()` along the most likely regime path (`regime_path()`: the regime with the
    highest smoothed probability each period supplies the intercepts, dynamics and impact; its intercepts are in the
    baseline). No historical decomposition for quantile VARs (see known gaps).
  - Every entity's and every draw's parts add up to the data. **Historical decomposition…** takes all of these, with
    **Draws** (default 0) and, advanced, **Coverage** and **Seed**, and a new **Entity** field for panel VARs.
- **Variance decompositions of BVAR-SV, MS-VAR and quantile VAR results.** `FittedBVARSV.fevd(periods, period=,
  coverage=)`: the shares with the volatilities of a date (as `irf`), posterior means with bands over the draws.
  `FittedMSVAR.fevd(regime, periods)` within a regime held fixed. `FittedQuantileVAR.fevd(periods)`: quantile
  connectedness (Ando, Greenwood-Nimmo and Shin), orthogonalised by Cholesky; `residuals()`. `FEVD` gains optional
  bands (`lower`, `upper`, `coverage`, `band_source`, `bands_table(variable)`, shown in its window). **Variance
  decomposition…** takes these results (Period, Coverage, Regime, Draws and Seed under Advanced), and their windows
  offer it and Historical decomposition… under Next ▸. The fitted MS-VAR and quantile VAR keep the data fitted, with
  the first lags' observations, as `sample_rows`.
- **Markov-switching VARs find clearly separated regimes, in seconds.** `MSVAR.fit` could miss regimes that stand far
  apart: its random soft splits of the sample start the regimes alike and EM keeps them alike, so on a simulated VAR
  whose intercepts switch by 4 and 3 standard deviations it stopped at a log likelihood of -892.8 (69% of periods
  classified right) where the maximum is -791.5. It now also starts from regime paths read off the data (each
  variable split at its quantiles, raw and as a rolling mean; rolling variances of the linear VAR's residuals;
  k-means on the data and its lags and on the residuals; a one-variable Markov-switching fit of each variable),
  screens every start by a short EM run, restarts any that collapsed (identical regimes, or one never in effect)
  from a perturbation of the best, and runs the best few to convergence. The final polish is BFGS on the exact
  likelihood over all the parameters (was Nelder-Mead on the transition matrix, alternating with EM steps), and the
  Hamilton filter and Kim smoother are vectorised over time (prefix products of the transition-density matrices):
  the tests' fits that took 1 to 35 seconds take 0.3 to 2. On every fit of the earlier tests the log likelihood is
  the same or higher (by up to 3e-8). Arguments are unchanged: `starts` now counts the random splits among the starts
  (`starts - 1` of them, as before), so results with the same seed can differ slightly from earlier versions'.
- **Bands for Markov-switching VAR responses and decompositions.** `FittedMSVAR.irf`, `fevd` and
  `historical_decomposition` take `draws=`, `coverage=` (default 0.68) and `seed=`: pointwise quantiles over draws of
  the parameters from the ML estimates' asymptotic normal distribution, on a scale where every draw has valid
  covariance and transition matrices (Cholesky factors with log diagonals, transition logits). The covariance is the
  inverse of minus the numerical Hessian of the exact log likelihood (`parameter_covariance()`, equal to statsmodels'
  for one equation); `parameter_draws(draws, seed)` gives the draws. The historical decomposition's bands hold the
  most likely regime path fixed, so they leave out the uncertainty about the regimes; a transition row with a
  probability at 0 or 1 is held at its estimates. Point estimates are unchanged. **Impulse responses…**,
  **Variance decomposition…** and **Historical decomposition…** pass Draws, Coverage and Seed to an MS-VAR (Impulse
  responses' default of 500 draws now gives an MS-VAR bands).

### Forecasting

- **Richer conditional forecasts: ranges, structural scenarios, the posterior updated by the conditions, conditions
  in forecast rounds.**
  - VAR and Bayesian VAR conditional forecasts take ranges as well as exact values: `Bounds(3, 4)` ("between 3 and
    4"), `Bounds(lower=3)`, `Bounds(upper=4)`, `(3, 4)` or `{"lower": 3, "upper": 4}`, for every period or some.
    Given the exact conditions, the bounded values are drawn from their normal distribution truncated to the bounds
    by Gibbs sampling (Geweke 1991), and the rest of the path from its distribution given them; every draw meets
    every bound. A VAR's forecast with a range is simulated (`draws=`, default 5,000; `seed=`): mean, sd, median and
    quantile interval. Exact conditions alone give the same results as before.
  - Structural scenarios (Antolín-Díaz, Petrella and Rubio-Ramírez 2021): `shocks=[...]` names the identified shocks
    that may move to meet the conditions, the others keeping their usual distribution (minimum-norm when there are
    many ways to meet them, refused when there are none); `shock_conditions=` conditions the structural shocks
    themselves (`{"y": 0.0}`: no demand shocks; `Bounds(lower=0)`: positive ones only).
  - Bayesian VARs: `update_posterior=True` runs Waggoner and Zha's (1999) Gibbs sampler, which alternates the path
    given the parameters and the conditions with the parameters given the data and the path, so the conditions also
    inform the posterior (conjugate Minnesota, GLP and independent normal-Wishart priors, under the hyperparameters
    the fit reports: the searched tightness and cross-tightness of `NormalWishart(optimize=True)`, GLP's estimated
    psi). Without it, as before, each posterior draw is conditioned in turn.
  - First-order model plans keep variables within ranges: `Scenario(hold_lower=..., hold_upper=..., free=[...])`,
    the least-norm free shocks with the bounds as constraints (a range that does not bind changes nothing); the
    Solve and Forecast from estimated model dialogs gain Hold lower and Hold upper.
  - Forecasts record their conditions (`meta.extra["conditions"]`), and forecast rounds keep them in their record:
    `ForecastRound.conditions`, `conditions_table()`, the round's view, `from_forecast(conditions=...)`, saved in the
    store (rounds saved before load with none) and replayed with the project. A model plan's holds and ranges are
    recorded too.
  - The Conditional forecast dialog takes ranges (`pi=3..4`, `pi>=3`, `pi[2026Q1:2026Q4]<=4`) and, under Structural
    scenario, the shocks that may move and conditions on the shocks; Update posterior for Bayesian VARs.
- **New dialogs: forecast evaluation.**
  - **Forecast → Superior predictive ability…** (Hansen's SPA test against a benchmark backtest) and **Forecast →
    Binary forecast scores…**, after Compare many forecasts. New `Backtest.spa(models, variable, horizon, ...)`;
    `binary_scores` takes `data=` (its arguments then name series) and is importable from `pymetrix`.
  - **Forecast → Backtest…** has a **Vintages** field for real-time backtests: `origin=dataset` for every origin.
  - **Estimate → Forecast…** offers smooth-transition autoregressions.
- **Dialogs for the nowcasting data tools**, in **Estimate → Mixed frequency** after the bridge and dynamic factor
  models: **Ragged edge…** (`data.ragged_edge`), **Data as known on a day…** (`data.as_of`), **Fill the ragged
  edge…** (new `data.fill_edge`, as `nowcast.fill_edge`), **Realign the ragged edge…** (new `data.realign`) and
  **Combine nowcasts…** (`nowcast.combine` of bridge equations' and dynamic factor models' nowcasts, equal or given
  weights). Publication lags can be overridden under Advanced. `as_of`, `ragged_edge`, `FittedBridge.nowcast`,
  `FittedDynamicFactor.nowcast` and `nowcast.combine` are recorded calls, and `from pymetrix import *` now gives the
  `nowcast` module, as scripts name it (`nowcast.combine(...)`). Next ▸ on bridge and dynamic factor results opens
  Combine nowcasts. Help topic "Nowcasting and the ragged edge".

### Models & DSGE

- **Model dialogs: shock decompositions, exporting and importing models, add factors, optimal control and residual
  samples in Solve.**
  - **Model → State space → Shock decomposition…** splits an estimated model's smoothed history into each shock's
    contribution and the starting point (`FittedModel.decompose`, now a recorded call), with **Start** (first period
    or presample) and, advanced, **OccBin** (the OccBin-smoothed path with the regimes held at the smoothed ones;
    by default when the model was estimated with the OccBin filter). A model estimated with known-date regimes is
    decomposed through their rules. Next ▸ on an estimated model offers it.
  - **Model → Export model…** writes a template, Dynare model or Model in pymetrix's, Dynare's, IRIS's or EViews's
    syntax (`export_model`; EViews as a program or the model's text, and the origin, advanced): the result has the
    translation notes, the check against the original and the text. (The model editor's **Write as** button already
    does this from the text being edited; the editor has a toolbar, not a menu bar.)
  - **Model → Import → FRB/US XML file…** (`read_eviews_xml`, with the model-consistent-expectations groups to use)
    and **EViews state-space object…** (`read_eviews_sspace`, with starting values as `c(4)=1.1` or `c_4=1.1`), next
    to the Dynare and IRIS imports. The XML model's window lists each variable's kind, sector, MCE group, stochastic
    type and definition, and its equations; Next ▸ offers Add factors, Solve and Optimal control. A state-space
    object read shows its equations and starting values.
  - **Model → Add factors…** (`Model.add_factors`, now a recorded call): each equation's residual at the data over a
    span, so the model solved with them tracks the data. **Model → Solve…** takes them under Scenario, advanced,
    **Add factors** (`Scenario(adjust=...)`).
  - **Model → Policy → Optimal control…** (`optimal_control`): instruments, loss weights, desired values, span,
    discount; advanced, the control span, add factors for the baseline, Newton or Gauss-Seidel, tolerance and
    iterations. The window shows the loss with and without the moves, the moves, the loss's variables on both paths
    and the gradient.
  - **Model → Solve…**, Stochastic simulation: **Errors** gains **sample**, a sample of residuals resampled a period at
    a time: a dataset's series named by equation (**Residual series**, empty = all) over chosen periods, or add
    factors over a historical span; **Error scale** (`2026Q2=0.5`) and **Workers**. `Model.solve(errors=...)` now
    also takes a Dataset (its series over its active sample) or add factors by equation (the periods they all have)
    besides a DataFrame. The **Equations** box (Solve, Add factors, Optimal control) takes a model read (an FRB/US
    XML model) too: `Model([...])` takes Models, and templates or XML models holding one, bringing their equations,
    parameter values and roles. `Dataset.keep` is a recorded call.
- **The particle filter and smoother, and estimation of second-order solutions.**
  - `SecondOrderSolution.particle_filter(data, measurement)` (and `LinearSolution.particle_filter`,
    `pymetrix.particle_filter`) runs a bootstrap filter (systematic resampling when the effective sample size falls
    below half the particles; `proposal="guided"` draws the shocks from the conditional normal of the measurement
    equations linearised at the steady state) on the pruned second-order state (Kim-Kim-Schaumburg-Sims;
    Andreasen-Fernández-Villaverde-Rubio-Ramírez), with the measurement equations evaluated exactly on each particle
    (transforms, deterministic trends, lags and reported series) and Gaussian measurement errors. A `ParticleFilter`:
    the log likelihood estimate and its path, filtered means and weighted quantiles, the effective sample size and
    resampling by period, provenance with the seed and generator.
  - The particle smoother: `particle_filter(..., smooth_paths=N)` (and on first- and second-order solutions) draws N
    paths by backward simulation in the shocks (Godsill, Doucet and West 2004; for degenerate transitions as Lindsten
    and Schön 2013 set out): `ParticleFilter.smoothed`, `smoothed_quantiles`, `smoothed_shocks`.
  - `Model.estimate(..., order=2, filter="particle" | "guided", particles=N)` (templates and Dynare models too)
    estimates on it with common random numbers from `seed`: Nelder-Mead on transformed parameters, restarted, and
    standard errors from a Hessian over about one standard error; `FittedModel.nonlinear` and `.particle` keep the
    solution and the filter at the estimates, and `smoothed` holds smoothed values (`estimate(...,
    smooth_paths=100)`; 0 keeps the filtered means). `fit.mcmc` on such an estimate is particle marginal
    Metropolis-Hastings (a fresh likelihood estimate at each proposal, the current draw's kept); `fit.smc` and NUTS
    refuse it. New options under Advanced in **Model → Estimate model…** (order, filter, particles, smooth paths).
  - Checked against the Kalman filter and smoother on a linear model (the likelihood converges as 1/sqrt(N), the
    filtered means agree), grid filters and smoothers for a nonlinear measurement and for pruned second-order
    dynamics, the second-order simulation path for path, and parameter recovery on simulated data. Existing results
    are unchanged.
- **DSGE-VAR(lambda) (Del Negro and Schorfheide 2004; Del Negro, Schorfheide, Smets and Wouters 2007).**
  `model.dsge_var(data, measurement, lags=4, lambda_=...)` (also `template.dsge_var(data, ...)` and, for a Dynare file,
  `dyn.dsge_var()`): a VAR(p) with a constant in the observables whose normal-inverse-Wishart prior comes from the
  linearised model's population moments (`G_yy`, `G_xy`, `G_xx`, uncentred, from the first-order solution and the
  measurement equations), weighted as lambda T observations; the model's parameters estimated by the closed-form
  `p(Y | theta, lambda)` (posterior mode, then `.mcmc(...)`, with the parameters' priors, bounds and transforms of
  `Model.estimate`; numerical gradients, as the analytic one is the Kalman filter's). `lambda_` is fixed (at least
  `(k + n) / T`), chosen on a grid by the marginal data density (`"grid"`, lambda-hat; `lambdas()` and
  `lambda_plot()` show the hump), or estimated with a prior (`Gamma(1, 0.5)`). The result, `FittedDSGEVAR`, gives
  the VAR's prior centre and posterior given theta (`var_prior`, `var_posterior`, `moments`), draws of the VAR given
  theta's draws (`var_draws`), impulse responses identified by the model's rotation (QR of the model's impact matrix
  mapped onto the VAR's Cholesky factor) with posterior bands beside the model's own (`irf`, `dsge_irf`), variance
  decompositions (`fevd`) and predictive forecasts with bands (`forecast`). New dialog **Model → Estimate
  DSGE-VAR…**; **Model → Metropolis-Hastings…** takes the result. Dynare's `estimation(dsge_var=..., dsge_varlag=...)`
  and `dsge_prior_weight` in `estimated_params` are read by `DynareModel.dsge_var()`. Checked against a long
  simulation of the model (moments), the normal-inverse-Wishart identity (marginal likelihood), the limits in lambda
  (least squares and the model's VAR) and the model's own responses at a very large lambda (see validation.md).
  Existing results are unchanged.

### Bayesian

- **The analytic gradient of a linearised model's Kalman-filter likelihood.** The steady state (implicit-function
  theorem), the linearised equations (symbolic second derivatives), the first-order solution (Iskrev's
  implicit-function derivatives of `P` and `Q`, a Sylvester-type equation solved on the Schur form, by triangular
  systems), the measurement equations, shock sizes and correlations, measurement errors, the stationary initial
  variance (a Lyapunov equation) and the Kalman recursion are differentiated exactly (`pymetrix.models.kalman_score`).
  The filter's derivatives are taken in reverse mode (the filter forwards, its adjoint backwards, each state's periods
  summed directly, then one contraction with every parameter's derivatives of the system matrices), so a period's
  work does not grow with the number of parameters; the filter calls LAPACK directly and does everything that does
  not need the loop for all periods at once. Compiled model expressions (`pymetrix.expr.compile`) work out repeated
  subexpressions once and run on Python floats when given plain numbers (steady states, linearisations), and
  `InvGamma1` finds its parameters once. Estimation uses the gradient in BFGS through the parameter transforms and for
  the Hessian (differences of the exact gradient); NUTS (`fit.mcmc(sampler="nuts")`) uses it at every leapfrog step.
  `fit.gradient(at=..., method="analytic" | "numerical")` shows it; `gradient="auto" | "analytic" | "numerical"` in
  `estimate` and `mcmc` (Gradient, Advanced, in **Model → Estimate model…** and **Metropolis-Hastings…**). Where it
  does not apply (known-date regimes, OccBin, a DSGE-VAR's likelihood, diffuse starts, growth models) central
  differences are used as before. Checked against five-point differences to 1e-6 relative on the New Keynesian
  template (measurement errors, correlated shocks), Smets and Wouters (2007), a Dynare cash-in-advance model, the
  growth model and a model with lags, statics, missing data, presample and each start.
- **The Kalman filter's loops compiled, optionally.** With numba installed (`pip install pymetrix[fast]`, never
  required) the filter's period-by-period loops run compiled (`pymetrix.models._kalman_compiled`): the analytic
  gradient's filter and adjoint, and the plain log likelihood where no state starts diffuse (instead of statsmodels'
  filter, whose set-up dominated it). Equal to the NumPy path to 1e-10 (tested; the tests skip without numba).
  Timings, with and without numba, measured together on a loaded machine: a gradient on the New Keynesian template
  (7 parameters) 4.4 ms (8.0 without) and a log posterior 2.3 ms (4.3); on Smets and Wouters (2007) (36 parameters)
  40 and 7.2 ms (49 and 13.4). Measured alone without numba: 6.7 and 3.3 ms on the template, 41 and 11.6 ms on Smets
  and Wouters. Without numba, the Sylvester step on the Schur form by triangular systems and the adjoint's sums over
  each state's periods gain a few percent.
- **The No-U-Turn sampler** (`pymetrix.nuts`): Hoffman and Gelman's NUTS as Stan runs it (multinomial sampling, the
  generalised no-U-turn criterion with Stan's extra checks, dual-averaging step size, the mass matrix adapted in
  Stan's warmup windows, divergences reported), in NumPy, several chains with their own random streams.
  - Bayesian single equations: `Bayes(..., sampler="nuts")`, with analytic gradients for Gaussian, logit, probit and
    Poisson equations (log sigma sampled; bounded priors through the logistic or log, with the Jacobian).
  - Linearised models: `fit.mcmc(..., sampler="nuts", target_accept=0.8, max_depth=10)`, with the analytic gradient
    above, or central differences on the transformed parameters where it does not apply (2k + 1 evaluations a
    leapfrog step); a particle-filter estimate is refused. `fit.mcmc(sampler="nuts", workers=...)` runs chains at once
    in other processes, as Metropolis-Hastings chains run (by default when the run is long enough), with the same
    draws. **Model → Metropolis-Hastings…** has a sampler choice.
  - The mass matrix: `metric=` in `fit.mcmc(sampler="nuts")` and `Bayes(sampler="nuts")`. `"dense"` adapts the
    posterior's whole covariance in Stan's warmup windows (each window's sample covariance regularised as Stan's,
    `n/(n+5) S + 1e-3 5/(n+5) I`), starting from the inverse Hessian at the mode; `"diag"` its variances; `"mode"`
    keeps the mode's inverse Hessian and adapts the step size alone (a short warmup then suffices). Linearised models
    default to `"dense"`; single equations and `pymetrix.nuts.sample(metric="diag" | "dense")` to the diagonal.
    **Metric** (Advanced) in **Model → Metropolis-Hastings…** and the Bayes method's settings.
  - Smallest effective sample a second (docs/validation.md, and the guide on which to use): on the New Keynesian
    template, one chain, dense 10.5, diagonal 4.2, Metropolis-Hastings 4.1; four chains in parallel, dense 13.1,
    diagonal 4.9, Metropolis-Hastings 7.1. On Smets and Wouters (2007), dense 0.023, diagonal 0.010,
    Metropolis-Hastings 0.005.
  - Checked on a correlated, ill-scaled Gaussian, the conjugate regression's closed-form posterior, least squares and
    the t variance, a logit against random-walk Metropolis-Hastings, an AR(1) model's posterior on a grid, and the New
    Keynesian template against Metropolis-Hastings. Existing samplers are unchanged.
- **Bayesian VARs: the hierarchical prior of Giannone, Lenza and Primiceri, and a marginal likelihood for the
  independent normal-Wishart prior.**
  - `Bayes(prior=GLP())`: the conjugate Minnesota prior with the sum-of-coefficients and single-unit-root dummy
    observations whose hyperparameters have hyperpriors, as in Giannone, Lenza and Primiceri (2015): gamma on the
    tightness (mode 0.2, s.d. 0.4), the sum-of-coefficients and the single-unit-root hyperparameters (mode 1, s.d. 1),
    inverse gamma (0.02^2, 0.02^2) on the prior scales psi, which are estimated too; the authors' bounds. By default
    the hyperparameters are at their posterior mode (marginal likelihood times hyperpriors); `GLP(mcmc=True)` draws
    them by random-walk Metropolis-Hastings, and the coefficients and covariance given each draw, so forecasts,
    responses and their bands integrate over them (`fit.hyperparameter_draws`). The marginal likelihood is GLP's
    eigenvalue formula (`bvar_hierarchical.glp_log_ml`), equal to the conjugate one at fixed hyperparameters.
  - `NormalWishart` fits now report a log marginal likelihood: Chib's (1995) estimate from the Gibbs draws (two
    blocks, Rao-Blackwellised; the dummy observations' own normalisation by a second run). `NormalWishart(optimize=True)`
    chooses the tightness, cross-tightness and any dummy hyperparameters by it. The VAR dialog offers both (the
    hierarchical prior, with MCMC over its hyperparameters; the search for the independent prior, which it refused).
  - Checked against the conjugate marginal likelihood (exact), quadrature and importance sampling (Chib's estimate),
    and the hyperparameters' posterior on a grid (the MCMC). Existing results are unchanged, except that
    `NormalWishart` fits have a finite `log_ml` where it was NaN.
- `priors.Beta` and `priors.Gamma` have docstrings (shown in notebooks' reference cells).

### Applied micro

- **Applied microeconometrics.** `double_ml(data, outcome, treatment, controls)`: double/debiased machine learning
  (Chernozhukov et al. 2018) for the partially linear model (`model="plr"`), partially linear IV (`"pliv"`,
  `instrument=`) and the interactive model's ATE or ATT by the doubly robust score (`"irm"`, `score=`), with K-fold
  cross-fitting (`folds=`), repeated splits aggregated by the median (`repeats=`), clustered errors and folds
  (`cluster=`), and learners `"ols"` (least squares and logit, always available), `"lasso"`, `"forest"`,
  `"boosting"` or pymetrix's `Lasso()`, `RandomForest()`, `GradientBoosting()` (scikit-learn, `[ml]`).
  `shift_share(data, outcome, treatment, shares, shocks)`: Bartik IV by 2SLS with robust, Adao-Kolesar-Morales (AKM,
  AKM0) and Borusyak-Hull-Jaravel shock-level standard errors (optionally clustered by groups of industries) and
  Goldsmith-Pinkham-Sorkin-Swift Rotemberg weights; its `summary()` and `shock_level()` tables name the interval
  computed (`[0.05` and `0.95]` for `alpha=0.1`). `interactive_fe(panel, outcome, regressors, factors=)`: Bai's
  (2009) interactive fixed effects with additive effects, Bai and Ng's criteria (`factors="auto"`), Bai's standard
  errors and bias correction. `conditional_logit(panel, outcome, regressors)` (Chamberlain's fixed-effects logit) and
  `choice_logit(data, choice, regressors, case=, alternative=)` (McFadden's conditional logit, with alternative
  constants and case variables), on one likelihood. Dialogs under Estimate → Microeconometrics; help topics
  `double-ml`, `shift-share`, `interactive-fixed-effects`, `conditional-logit`.
- **Marginal effects and discrete changes after the conditional logits.** `clogit_effects(fit)` (also
  `fit.marginal_effects()`): after `choice_logit`, own and cross derivatives of each alternative's probability in each
  attribute (beta P_j (delta_jk - P_k)) and in each characteristic of the case (P_j (gamma_j - sum_k P_k gamma_k)),
  with elasticities, averaged over the cases (`at="average"`) or at the means (`"mean"`), delta-method standard errors
  and tables alternatives by alternatives (`.table("cost")`, `.table("cost", "elasticity")`). With `dummy=True` and
  `changes={"cost": 1}`, beside the derivatives, the change in each alternative's probability when a 0/1 variable goes
  from 0 to 1 (`dummy=True` finds them, as statsmodels' `get_margeff(dummy=True)`) or a variable from its value to
  the value plus a chosen amount (`changes`); for an attribute, one alternative's value at a time (own and cross
  changes, alternatives by alternatives: `.table("wifi", "discrete change")`), for a characteristic of the case, the
  case's; computed from the probabilities themselves, with delta-method standard errors. They replace the
  derivatives in the summary and get a view per variable. After `conditional_logit` the probabilities depend on the
  fixed effects, so it gives odds ratios with standard errors and, with `fixed_effect=` (e.g. 0), effects and
  discrete changes for a unit with that fixed effect, labelled as such. Dialog **Estimate → Microeconometrics →
  Conditional logit marginal effects…** (with **0/1 variables** and **Changes**), and **Next ▸ Marginal effects…** on
  a conditional logit's window; the choice logit's window has a Marginal effects tab.

### Finance plugin

- **New finance dialogs.** **Finance → Black-Litterman…** (views written as `a - b = 0.002`, their variances, tau),
  **Bond measures…** (price, yield, duration, convexity from zero rates), **Heston option price…**, **Merton at a
  point…** and **Copula portfolio VaR…** (weights for a fitted copula; also a copula window's Next step).
  `black_litterman` takes a pymetrix table as the covariance (`data.cov([...])`), `bond_measures` takes lists and is
  exported, and these, `heston_price`, `merton_point` and `FittedCopula.portfolio_var` are recorded calls. Results
  that are a dict of numbers or a tuple of arrays show as tables.
- **Black-Litterman returns a result.** `black_litterman(...)` gives a `BlackLittermanPosterior`: the implied
  equilibrium returns (`prior`), `posterior_mean` and `posterior_cov` labelled by asset (from the covariance's names,
  e.g. `data.cov([...])`), the views labelled as written (`a - b`) with `q` and `omega` (`confidences`), the
  unconstrained optimal weights `(delta Sigma)^-1 mu` (`weights`), `summary()`, `views_table()`, a prior-versus-posterior
  bar chart and provenance. Its window has Summary, Views, Graph, Posterior covariance, View weights and Provenance in
  place of "Item 0" and "Item 1". It still unpacks as `mu, sigma = black_litterman(...)` (and `bl[0]`, `bl[1]`), with
  the same numbers.

### App & figures

- **Edit → Redo.** Next to Undo: Ctrl+Y or Ctrl+Shift+Z (and the platform's own Redo keys) run the step undone again,
  as recorded, with the recalculation after it; the menu names the step. Several undone steps redo in order; a new
  step clears what can be redone, and Redo refuses, saying why, once objects have changed since the Undo.
  `session.redo()`, `redo_label()` and `redo_blocked()` in code. Figure edits are steps, so Undo and Redo cover them
  too, including those made on the figure.
- **Arrows, text boxes and change markers on figures.** Edit… → **Add an arrow…** (style ->, -|>, <->, fancy or
  wedge; straight or curved; colour, width, head size; optional words) and **Add a text box…** (round, square,
  sawtooth or no box; fill and edge colours, padding, font size, alignment), recorded as `annotate` and `text` with
  `arrowprops` and `bbox`; **Draw an arrow on the figure** takes its ends from two clicks. **Mark a change…** (or two
  clicks on a series) draws an arrow or bracket between two points labelled with the change, the percent change or
  both, in percentage points for a rate, optionally with the rate a year: `fig.change(series, start, end, show=,
  units=, annualise=)`, recomputed from the data whenever the figure is drawn and written out by
  `matplotlib_code()`.
- **Edit notes, arrows, lines, bands and change markers on the figure.** Click one to select it (handles show),
  drag it or a handle (an arrow's head or tail, a band's edge, a change marker's end) to move it, with Shift to keep
  it level or upright; dates snap to periods and change-marker ends to the series' data points (the label is
  recomputed). Delete removes it, a double-click edits its words, Esc puts a drag back. Each edit is recorded as the
  step's new arguments (Change a style, Recorded styles), so it replays, exports and appears in reports; the
  handles never do.
- **Click on a chart to see what is there.** In a figure window, a click on a series (line, step, area, band, bar
  or scatter points, within a few pixels) shows a small box with its name; a click on or near one of its data
  points shows the period as the axis writes it (2020Q1) and the value, with the point circled. Bars give their
  period or category and value, heatmap cells their row, column and value, in every panel; 3-D panels are left out
  (a drag turns them). Empty space or Esc takes the box away. It is drawn on the window only: never recorded as a
  style step, and not in saved or copied images or reports. The running x, y readout as the mouse moves (the
  toolbar's and the line under the figure) is now off; **Values** on the figure's toolbar turns the value under the
  mouse back on.
- **Small windows scroll instead of overlapping.** A result window made small no longer draws its buttons over the
  figure or table: the buttons under a figure or table, and those beside the tabs (Copy summary, Next ▸, Add to
  report, the dataset's status line), fold into a **»** menu when there is no room, and come back when there is.
  Below a figure's readable size (320 by 220) the window scrolls, sideways when narrow and up and down when short,
  each on its own; above it the figure still follows the window. Table tabs, the dataset window's series browser,
  File → Browse series… (its buttons fold into » too), the model editor's Solution tab and the Start window scroll
  the same way, and the spreadsheet's edit line no longer runs over its ✓ and ✗ buttons. A long command dialog keeps
  its size on a normal screen and scrolls on a small one (1024 by 600); Help, Plugins, Keyboard shortcuts, the
  command palette, course folders and the app's window open no bigger than the screen.
- **Window fit holds with other fonts and styles.** A form whose fields need more than its set minimum width (a
  command dialog's 420 pixels, with a wider font or another style) is no longer squashed to that width in its scroll
  area with no scroll bar: the content keeps its layout's minimum, re-checked whenever the layout changes (a field
  shown, a longer choice, a tab's first showing), and the dialog's least size grows with it. The button row under a
  figure or table folds again when a button's size hint changes (its text, font, zoom or style), not only on resize.

### Extension API

- Session observers hear of a redone step (Edit → Redo, `session.redo()`) as a `step` event, as of any step run;
  the extension API is unchanged.
- **Course reference cells list classes made through renamed arguments.** `write_api_reference` traced a call such as
  `Scenario()`, whose `__init__` carries `@renamed_arguments`, as `Scenario.__init__` and then dropped it as private, so
  the class never reached the lab's reference cell (the crash on such calls was fixed earlier). `stats.available_tests`
  and `stats.run_test` gained the docstrings `check_api_reference` needs. Reported by the monetary-model-laboratory
  course pack.

### Fixes

- **Fixed, a plugin that is installed but cannot be imported now says why and what to do.** "could not be imported:
  No module named 'pymetrix_finance'" told nothing of the usual cause: the plugin's metadata is installed but its code
  is not, typically an editable install (`pip install -e packages/...`) whose folder was moved, deleted or checked out
  at a branch without it. The Problems line now says so in one line; **Help → Plugins** (the plugin's details) and
  **Check plugin** give the package and version, whether it is an editable install and from which folder (and whether
  that folder exists), the Python in use, and the command to reinstall or remove it with that Python (**Copy command**
  copies it). A missing library the plugin imports is told apart: "the finance plugin needs *module*, which isn't
  installed", with the pip command (the package name from the plugin's requirements when they name it). A plugin that
  failed this way is listed once, by its package name, and is now shown in Help → Plugins. New:
  `pymetrix.plugins.import_problem` and `problem_detail`.
- **Fixed, the Conditional forecast dialog's conditions:** a condition on a variable for every period and another on
  the same variable for some periods (`pi[2026Q1]=3, pi<=4`) kept only the one written last, silently. Mixing the two
  for one variable is now refused with a message; write them all for the periods they cover.
- **Fixed, an unknown function in an expression now suggests pymetrix's name for it.** `diff(log(y))` in Data →
  Generate series gave "unknown function" and a list of 120 names. Other packages' names (`diff`, `ln`, `lag`,
  `lead`, `pct_change`, `std`, `mavg`, ...) now say what to write instead ("did you mean d(x) (the first difference;
  ...)?"), and a close misspelling names the function (`movavgg` → `movavg()`); the list follows.
- **Fixed, Test → Run test… with a required setting missing names it.** The ADF test with no variable under Test
  settings failed with Python's "ADF.__init__() missing 1 required positional argument: 'variable'". `run_test` now
  checks the test's required settings first and says "the adf test needs variable: give variable=... (in the Run test
  dialog, under Test settings)", in the dialog and in code.

## 0.1.0a10: private review build (November 2026)

- **Copulas: BB6, BB8 and Tawn pairs, a goodness-of-fit test for vines, DCC copulas, the multiplier bootstrap**
  (finance plugin).
  - New bivariate families: `bb6` (Joe-Gumbel), `bb8` (Joe-Frank), Tawn's asymmetric extreme-value copulas `tawn1`
    and `tawn2`, and the rotations of BB1, BB6, BB7, BB8 and Tawn (`bb1_180`, `bb7_90`, `tawn1_270`, ...): density,
    CDF, h-functions and inverses, Kendall's tau, tail dependence, simulation and maximum likelihood, in `copula`,
    `compare_copulas` (when listed) and as vine pair copulas (`families=[...]` or `families="all"`; VineCopula's
    codes 8, 10, 17-40, 104-134, 204-234 read and written). The default family sets are unchanged.
  - `vine_copula(..., gof=True)` and `FittedVine.goodness_of_fit()`: the vine's Rosenblatt transform
    (`FittedVine.rosenblatt()`) tested against independence by VineCopula's ECP2 Cramer-von Mises statistic, with a
    parametric bootstrap p-value that refits the vine's parameters on each sample.
  - `dcc_copula(data, series, family="gaussian" | "t")`: a Gaussian or t copula of two or more series whose
    correlation matrix follows Engle's DCC recursion on the copula's scores (mgarch's recursion, now also as
    `mgarch.dcc_path_linear`); maximum likelihood with standard errors, the constant copula's likelihood beside,
    filtered correlations, forecasts, forward simulation and portfolio VaR and ES. New dialog **Finance → DCC
    copula…**.
  - `copula(..., gof=True, bootstrap="multiplier")` and `compare_copulas(..., bootstrap="multiplier")`: Kojadinovic
    and Yan's (2011) multiplier bootstrap for the Cramer-von Mises test, as R's `gofCopula(..., simulation = "mult")`
    (not for the t copula). The copula dialogs take the option; the vine dialog takes the goodness-of-fit test.
  - `FittedVine.matrix()` and `to_vinecopula()["matrix"]` have zeros above the diagonal (they had ones), as R's
    `RVineMatrix` requires.
  - Checked against R's VineCopula 2.6.1 (BiCopPDF, BiCopCDF, BiCopHfunc, BiCopPar2Tau, BiCopPar2TailDep,
    RVineLogLik, RVinePIT, RVineGofTest ECP2) and copula 1.1-7 (gofCopula's multiplier statistic and p-value), the
    values written into the tests; by integration, finite differences, simulation, parameter recovery, size and power
    studies, and loops written in the tests. Existing results are unchanged.

- **FRB/US worked example: stochastic simulations (stochsim.prg) and optimal-control policy (ocpolicy.prg).** The
  tutorial ([docs/tutorials/frbus.md](docs/tutorials/frbus.md), sections 11 and 12) runs both programs of the
  Federal Reserve Board's public FRB/US package under VAR expectations.
  - stochsim.prg: 1000 draws over 24 quarters, each quarter's shocks one historical quarter's de-meaned errors of
    the 51 stochastic equations (1970Q1-2014Q4), the first quarter's halved, with the funds rate floored at 0.25.
    About 105 s. The floor binds at least once in six years in 16 percent of the draws.
  - ocpolicy.prg: the funds-rate path (`rfftay_aerr`, 60 quarters) that minimises the discounted squared
    unemployment gap, inflation gap and rate changes over 80 quarters. 3 Gauss-Newton iterations, 12 s; the loss
    falls from 11.76 under the Taylor rule to 10.81.
  - `Model.solve(errors=<DataFrame>)`: a sample of residuals given by equation (as `Model.add_factors` returns them
    for a historical span), resampled a whole period at a time; the equations shocked are its columns, fitted or
    not. `error_scale={"2026Q2": 0.5}` multiplies the errors of some periods. `workers=n` solves the draws in `n`
    processes, the errors drawn first so the draws are the same.
  - `Simulations.errors`, `Simulations.error_names` and `Simulations.error(equation)`: the errors each draw used.
  - Stochastic simulation of backward-looking models evaluates the compiled equations for all the draws at once and
    solves each period first by the chord method with the draws' mean Jacobian, then by Newton's method for the
    draws that need it. FRB/US: 500 draws over 40 quarters in 96 s.
  - `optimal_control(model, data, span, instruments, loss, desired=, control=, discount=)` and `OptimalControl`: the
    paths of exogenous instruments that minimise a discounted quadratic loss, the model (backward-looking) solved as
    the constraint, by Gauss-Newton with the derivatives from the model linearised along its solution (the method
    of the Fed's MCE Solve Users' Guide, section 5).
  - `EViewsXmlModel.stochastic`: each equation's `<stochastic_type>` in an FRB/US XML model file.
  - Checked (`tests/test_frbus_example.py`):
    - Stochastic simulation: with zero errors every draw is the baseline (1e-8 relative). The draws are
      reproducible by seed and generator. Each quarter's errors are exactly one historical quarter's. The add
      factors a draw's solution implies are the tracking ones plus its errors (1e-6). The median stays within 0.1 of
      the baseline for the funds rate, unemployment and inflation. On y = 0.5 y[-1] + e, the simulated variance is
      within 5 percent of the analytic one (2.3 percent found).
    - Optimal control: on a small linear-quadratic model, the path equals `optimal_policy`'s commitment solution
      (1e-6; 5e-15 found). On FRB/US, the gradient at the optimum is 2e-7 of its size at the baseline, and the
      gradient equals central differences of the loss (1e-4; 1e-6 found).

## 0.1.0a10: development build (1 November 2026)

- **Regimes: surprises with perfect foresight and OccBin, constraints that change, identification.**
  - A surprise regime (`Regime(..., expected=False)`, or `surprise` after its start in text: `"2026Q1 surprise:
    phi_pi=2"`, which the Solve and Forecast dialogs take) now works with perfect foresight and OccBin, which refused
    it before. The path believed before the surprise is kept until it starts, and the model is solved again from the
    state reached, the regime believed to hold for good. Several surprises are solved one after another, and they
    combine with unanticipated shocks. On a model whose equations are linear, perfect foresight gives the first-order
    solution with the same surprises. OccBin with shocks known in advance solves again when each surprise starts; the
    OccBin filter, estimation and forecasts take surprise regimes too. OccBin forecasts that hold targets refuse them.
  - OccBin regimes may now switch a model's max or min off for a while, rewrite it, or bring one in (refused before).
    The guess-and-check runs over the constraints of all the regimes, matched by the equation each is in. A constraint
    a period's regime lacks is slack there.
  - Identification of a model estimated with regimes (refused before) differentiates the observables' means, variances
    and autocovariances of every period of the sample, through the regimes' time-varying rules (`bayes.regime_moments`).
    With regimes equal to the base it is the check without them, exactly. `Model.identification` and
    `Template.identification` take `regimes=` and `span=` to run the same check before any data exist; a parameter of
    a regime that starts after the sample is reported as not identified.

- **PSETS databases as `psets://` addresses (the `pymetrix-psets` plugin).** `Dataset.read("psets://forecasts/CPI.M")`
  reads series from a PSETS database through PSETS's read-only plug-in API (`psets` 1.x).
  - **What it reads:** each series with its metadata, the publisher's release as its vintage, and a reference back
    (`psets://forecasts/CPI.M@2024-08-15`). The figures as released on any earlier date come from
    `vintage="2024-07-31"`, and PSETS's own downward conversion from `?freq=Q&agg=avg`.
  - **What it warns about:** open publisher issues PSETS knows about.
  - **Backtests:** `psets_vintages` builds real-time data for them.
  - **Where it lives:** the earlier sketch (`examples/plugins/pymetrix-psets`) is now a package of its own,
    `packages/pymetrix-psets` (`pip install "pymetrix[psets]"`; PSETS installs from its repository).
  - **Testing:** against a stand-in for `psets` in CI, and against PSETS itself, with a real database built by its
    migrations, wherever PSETS is installed.

- **Who acted, in the lab book.** Session events now say who took each step (`SessionEvent.actor`, extension API
  1.5): the person at the machine, through the app or Python, or an AI agent through the MCP server, named by its
  client. `pymetrix-labbook` records it in every entry, hashed with the rest, counts each actor's steps in `verify`
  and lists them in `show`. The lab book stays a separate add-in (`pip install pymetrix[labbook]`).

- **A new icon, and a shortcut that runs the latest build.** The icon is the first step from data to information: a
  field of data points and a magnifying glass that finds f(x), ink on paper with the x in amber
  (`scripts/make_icon.py` draws it, with simpler 16 to 24 pixel versions); the opening screen takes its colours.
  `pymetrix-gui --latest` updates a git checkout (`git pull --ff-only`) before pymetrix loads, saying on the opening
  screen what it did; offline, with local commits in the way, or installed from a wheel, the app starts as it is.
  `pymetrix-gui --shortcut --latest` makes a desktop shortcut that does this each time.

- **FRB/US worked example: the zero lower bound and liftoff thresholds (example3.prg), and a new policy rule
  (example4.prg).** The tutorial ([docs/tutorials/frbus.md](docs/tutorials/frbus.md), sections 9 and 10) runs both
  programs of the Federal Reserve Board's public FRB/US package.
  - example3.prg: demand and risk-premium shocks from 2003Q3 under VAR expectations and the Taylor rule, with the
    funds rate floored at 0.125 (`rffmin`) and liftoff held back until unemployment falls below 7 or expected
    inflation rises above 3 (`dmptrsh`, `lurtrsh`, `pitrsh`). Newton solves the `max` kinks, 24 quarters in about
    1 s. The floor binds from 2003Q3 to 2005Q2 and from 2008Q4; without it the rate goes to -5.2. The thresholds
    delay liftoff by one quarter, to 2005Q4.
  - example4.prg: a first-difference rule (`rffgen`) with two new model-consistent expectations (`zgap3`, `zpic43`),
    selected by `dmpgen` and added by building a `Model` from the edited equations. In the model of October 2026,
    `rffrule` has lost its `dmpgen*rffgen` term, so the term is added back. Each 240-quarter solution takes about
    7 s.
  - `Newton` (period by period): a derivative that does not evaluate is replaced by a forward difference. This
    covers the overflowing `exp` of a saturated logistic switch, such as FRB/US's thresholds parked at -9999 and
    9999, whose analytic derivative is inf/inf. Before, Newton failed with a non-finite residual.
  - `PerfectForesight`: the line search and the chord steps judge a step by each equation's residual relative to the
    size of its terms (the largest |derivative x value| in its row of the Jacobian, at least 1), not by the raw
    norm. Convergence is still judged on the residuals as written. Before, a 1 percent consumption shock in FRB/US
    stalled: the Newton step left second-order residuals of about 0.7 in identities with levels in the thousands,
    and the steps were cut until the iterations ran out. It now converges in 2 iterations, and the funds-rate shock
    of example2.prg takes 6 s and 2 iterations instead of 11 s and 3.
  - Checked (`tests/test_frbus_example.py`, with the packages):
    - The floor: never breached (1e-8), and binding where the rule is below it. Every equation holds in every
      quarter (1e-8). Gauss-Seidel (damped by 0.5) agrees with Newton (1e-8).
    - The switches, quarter by quarter: `dmptlur` above 1/2 exactly when unemployment is below 7, `dmptpi` exactly
      when `zpic58` is above 3, and `dmptr` the max of `dmptmax` and its lag. The funds rate stays at the floor until
      the quarter after the switch.
    - The appended rule holds along the solution. With the inertial Taylor rule's coefficients it gives the
      `dmpintay` solution (1e-8 relative to the levels; 1.3e-12 in the funds rate, yield, unemployment, inflation
      and output gap). The new rule raises the funds rate to 0.50 after three quarters, against 0.20.
    - Without the packages: a saturated logistic switch solved by Newton, and a stacked level identity converging in
      2 iterations.

- **FRB/US worked example: the Fed's simulations in pymetrix, VAR and model-consistent expectations.** A tutorial
  ([docs/tutorials/frbus.md](docs/tutorials/frbus.md)) runs the example programs of the Federal Reserve Board's
  public FRB/US package with pymetrix. It covers the baseline tracked with add factors from LONGBASE, a funds-rate
  shock (example1.prg), a federal-purchases shock of 1 percent of GDP (pings.prg), a switch of policy rule
  (`dmpex`, `dmptay`), and the model-consistent-expectations version (asset pricing and price-wage setting,
  example2.prg) solved by `PerfectForesight` over 240 quarters against VAR expectations. Figures are made with
  `pymetrix.figures`. The model, equations and data are the Federal Reserve's public packages and are not shipped with
  pymetrix: the tutorial and the tests read them from `PYMETRIX_FRBUS` and `PYMETRIX_FRBUS_DATA`.
  - `Model.add_factors(data, span=None)`: tracking add factors, by equation name, each equation's residual at the
    data (as EViews's `addinit`). With `Scenario(adjust=...)` every solver reproduces the data.
  - Period-by-period solvers (Newton, Gauss-Seidel) evaluate the compiled equations (`pymetrix.models.fast`), the
    residuals and the Jacobian each in one call per period, with the interpreter kept as the reference. They also run
    with one BLAS thread, as estimation does. FRB/US's 284 equations over 40 quarters by Newton now take 1.7 s; they
    took 4.1 s with one BLAS thread and 104 s with the library's default threads on the test machine.
  - Perfect foresight at FRB/US's scale: the stacked Jacobian is factorised with the periods kept in time order
    (natural ordering, its fill-in confined to the band of lags and leads), not reordered by COLAMD. Each Newton
    iteration's factorisation is reused for further steps while each cuts the residuals tenfold. Derivatives are no
    longer also taken symbolically when the compiled ones are used. The 284-equation model-consistent model over 240
    quarters (68,160 unknowns) takes 16 s and 4 iterations, against 169 s and 6 iterations before, with a peak memory
    of 0.83 GB against 0.94 GB; over 80 quarters it takes 5.1 s against 22.7 s. Results are unchanged: the existing
    perfect-foresight tests pass as they were.
  - Checked (`tests/test_frbus_example.py`, with the packages):
    - VAR tracking: the baseline is reproduced from blanked values to 2.1e-8 relative.
    - Solvers: Newton and Gauss-Seidel agree on a funds-rate shock (6e-10 relative).
    - Funds-rate shock: the output gap's trough is -0.50 in the 8th quarter.
    - Federal purchases: 0.80 points of output gap per point of GDP on impact, turning negative in the third year,
      against about 1.0 and the third year in the Fed's own figure (Brayton, *A New FRB/US Price-Wage Sector*,
      Figure 3, p. 16). A doubled shock is within 0.7 percent of twice the response for the output gap, and 3 percent
      at worst, for inflation.
    - Policy rule: the funds rate held raises output more (4.5 against 3.5 point-quarters over two years).
    - Model-consistent expectations: the baseline is reproduced from blanked starting values to 8e-9 relative, and
      every equation holds in every period to 1e-8. The funds-rate shock moves the 10-year yield by 0.15 against
      0.33 under VAR expectations.
    - Without the packages, the excerpt in the repository is tracked by Newton, Gauss-Seidel and perfect foresight
      (1e-9), and the compiled period solvers equal the interpreted ones (1e-11, same iterations).

- **EViews syntax in the model editor; FRB/US's XML model files and state-space objects.** `ModelSource(text,
  "eviews")` and `read_eviews(text, params=, data=, span=)` read an EViews model's text (what its Text view shows and
  `m.append` takes: equations with lags `x(-1)` and leads `x(+1)`, `@identity`, coefficients `c(1)` and named vectors
  `beta(1)` as parameters `c_1` and `beta_1`, `@add` add factors, `@innov` shocks, `:eq` linked equations) and a
  program subset (`model m`, `m.append`, `m.merge`, `equation eq.ls` specifications fitted to `data=` by least squares
  on their `smpl`, `scalar`, `coef`, `param`, `c(1) = ...`, constant series as values and guesses) into a `Template`.
  Functions: `log`, `exp`, `abs`, `sqr`, `@inv`, `d(x, n, s)`, `dlog(x, n, s)`, `@pch`, `@movav`, `@movsum`,
  `@movmax`, `@movmin`, the normal, t, chi-squared and F distribution functions, and `@recode(a > b, a, b)` as
  `max`/`min`; everything else (`@pchy`, `@elem`, `@trend`, other `@recode` forms, EViews's programming language,
  other estimation methods) refused at its line and column, workfile and display commands ignored with a note. The
  editor checks the text as typed (problems placed, unknown names with suggestions, symbols with roles, completions
  and hover help), highlights it, and **Write as → EViews** writes any template, Dynare or IRIS model as a program
  (or the model's text alone: `export_model(..., "eviews", form="text")`), shocks that end an equation as its
  `@innov`, with notes on what does not carry across (measurement, priors, regimes, reported series, descriptions,
  other shocks' sizes; names renamed for EViews's reserved words). `read_eviews_xml` reads the XML model format of
  the Federal Reserve's public FRB/US package (`mods/model.xml`: equations, coefficients, definitions, sectors, the
  model-consistent-expectations versions with `mce=`), and `read_eviews_sspace` an EViews state-space object
  (`@signal`, `@state`, `@ename`, `@evar`, `[var = ...]`) as a `StateSpace`, where it maps. Written without EViews or
  its documentation to hand (the network was closed): the subset is kept conservative, and the documentation says so.
  - Checked: a small macro model in EViews's text against the same Model written by hand (equations, parameters and
    Newton path, 1e-12); its program form's specifications fitted against the pymetrix Equations fitted directly
    (1e-10); every function against the pymetrix expression or arithmetic it stands for (1e-12); round trips EViews
    -> pymetrix -> EViews and the templates -> EViews -> pymetrix (steady states and responses); planted problems
    each once at their line and column. FRB/US: all 309 equations of model.xml (284 standard, 25 model-consistent)
    read, each with the same residual as the Fed's own Python version of it (1e-13 at worst, on random data); the
    284-equation standard model compiled, and with add factors computed from LONGBASE it reproduces the baseline
    when solved by Newton over the 40 quarters after the history ends (2.1e-8 relative at worst, `fynin`; behind
    `PYMETRIX_FRBUS` and `PYMETRIX_FRBUS_DATA`, as the packages are not in the repository); a state-space object
    against the `StateSpace` written by hand (log likelihood, 1e-10), and FRB/US's supply-side `estimation_code.prg`
    read as far as it maps (25 states and 4 of 8 signals; the regressions in signals and a variance in a program
    scalar refused where they are).
  - Confirmed and widened against J.-L. Brillet's *Structural Econometric Modelling: Methodology and Tools with
    Applications under EViews*: comparisons in brackets (`(t <= 2004)`), `@recode` in general, `@pc`, and with the
    data's frequency (`frequency=`, `wfcreate`, a dated `smpl`, the data) `@pchy`, `@pcy`, `@pcha`, `@pca`; `@trend`,
    `@seas` and `@elem` as series made from the data's dates (`eviews_series`), `@elem(@trend(...), date)` as its
    number; `scalar f` without a value. The book's very basic model and estimated small model read without refusals
    and solve; its 83-equation model reads and compiles. Still refused: moving variances and standard deviations,
    `and`/`or`, `@add(v)` inside a function, the programming language.

- **Vine copulas, time-varying copulas and goodness of fit in any dimension (finance plugin).** `vine_copula(data,
  series)` fits an R-vine of pair copulas (C- and D-vines with `structure="cvine"`/`"dvine"`, a path or roots by
  `order=`, any R-vine by a VineCopula `matrix=`): Dissmann et al.'s (2013) maximum spanning trees of |Kendall's tau|,
  each edge's family by AIC or BIC among the plugin's bivariate families, their rotations and independence (with an
  optional independence test), estimated tree by tree from the h-functions' pseudo-observations and optionally all
  together (`method="joint"`); `trunc_level` makes the higher trees independence. A fitted vine has its log
  likelihood, AIC and BIC, density (`logpdf`), simulation by the inverse Rosenblatt transform, a summary of each
  edge's family, parameters, Kendall's tau and tail dependence, the R-vine matrix in VineCopula's codes, and portfolio
  VaR and ES through the margins (ranks, fitted or GARCH, as for `copula`). `tv_copula(data, [a, b])` is Patton's
  (2006) time-varying copula: the Gaussian or t (constant degrees of freedom) correlation by his modified-logistic
  ARMA-type recursion, or the Clayton, Gumbel or symmetrised Joe-Clayton tail dependence by his logistic one; by
  maximum likelihood with standard errors, the filtered path as series, next period's forecast, forward simulation
  and portfolio VaR. The Cramer-von Mises goodness-of-fit test now takes the Gaussian and t copulas of more than two
  series (their CDFs by Genz's separation of variables over a fixed scrambled Sobol sample; the parametric
  bootstrap as before). In the app: **Finance → Vine copula…** and **Finance → Time-varying copula…**. Existing
  copula results are unchanged.
  - Checked: against R's VineCopula 2.6.1 (numbers written into the tests): the h-functions of every pair family
    (1e-9), RVineLogLik at given parameters (1e-8), RVineStructureSelect's trees and families exactly with the
    parameters within 1e-3 (R-vine, C-vine, BIC with truncation), RVineSim's pairwise Kendall's taus within three
    standard errors; Gaussian D-, C- and R-vines with partial correlations equal to the Gaussian copula (1e-10);
    simulated taus and recovered sequential parameters within three standard errors. Patton's path against a loop
    written in the test (1e-12), the constant copula when alpha = beta = 0 (1e-12), simulated parameters recovered
    within three standard errors. The d-dimensional CDF against R's mvtnorm (2e-5; 2e-6 with more points) and
    scipy, S_n against R (relative 2e-3), the test's size on null data and power against a wrong family.
    Not done: goodness of fit for vines, time-varying vines or copulas of more than two series (DCC is in
    `mgarch`), the multiplier bootstrap ([docs/known-gaps.md](docs/known-gaps.md)).

- **A choice of random generator.** `set_random_generator("mt19937")` (also `"philox"`, `"sfc64"`; `"pcg64"`, NumPy's
  default, is the default), `get_random_generator()` and the `random_generator(...)` context manager choose the bit
  generator under every random draw pymetrix makes: stochastic simulation, bootstraps, Metropolis-Hastings chains,
  SMC, Monte Carlo replications, sign-restriction rotations, copula draws in the finance plugin. Every place that
  made a NumPy Generator or SeedSequence now goes through one helper, and the setting reaches chains, particle
  blocks and replications run in other processes. Results record it beside the seed (`provenance.random_generator`,
  shown in the Provenance view), and a project saves it with each step run with another generator and replays the
  step with it whatever is chosen when it is opened (its script sets it; a generator the opening version lacks is
  warned about). In the app: View → Random generator, remembered between sessions. The Mersenne Twister does not
  reproduce MATLAB's or Dynare's draws (NumPy seeds it and makes normal draws differently); the `arch` bootstraps,
  statsmodels' Markov-switching starts and scikit-learn's `random_state` use `RandomState`, already MT19937, and do
  not change. With the default every result is as before, bit for bit.
  - Checked: raw draws of each generator against NumPy's Generator over that bit generator called directly (integer
    seeds, seed lists, spawned streams; exact), the default against `np.random.default_rng`; a scan of the source
    for any other constructor; with MT19937 chosen, seeded simulation, a VAR bootstrap, MCMC, SMC and a copula
    simulation build MT19937s and never call `default_rng`, repeat for the same seed and differ from PCG64; chains in
    two processes equal one; under the default, the same features bit-identical to before the change; provenance
    through a save and a load (old saves read as PCG64); a project round trip (check_project) opened under another
    setting; unknown names refused.

- **Co-skewness and co-kurtosis.** `Dataset.coskewness(names, standardized=True, form="matrix")` and
  `Dataset.cokurtosis(...)` give the standardized co-moments used in portfolio choice, over the periods every series
  has in the active sample: S_ijk = mean(e_i e_j e_k) and K_ijkl = mean(e_i e_j e_k e_l), e the deviations from the
  means divided by the standard deviations (moments over T), as the matrices M3 = E[e (e ⊗ e)'] (n x n², columns
  `"j,k"`) and M4 (n x n³), or with `form="pairs"` the n x n tables mean(e_i² e_j) and mean(e_i³ e_j);
  `standardized=False` gives the co-moments in the series' units. The diagonal is each series' skewness and (not
  excess) kurtosis with the T denominator; `describe()` keeps its bias-corrected skewness and excess kurtosis, and
  the notes give the conversion. `Dataset.systematic_comoments(names, market)` gives each series' beta, co-skewness
  and co-kurtosis with a market series and its co-skewness and co-kurtosis betas. Data → Statistics → Correlations…
  offers all three, recording the call.
  - Checked: every element against means of products of deviations computed by hand (1e-12), both forms,
    standardized or not; M3 and M4 unchanged by every permutation of their indices; the diagonal against scipy's
    skew and kurtosis (bias=True) and, converted, against `describe()` (1e-12); the standardized versions unchanged by
    location and scale; the systematic co-moments against their definitions and beta against a least-squares slope;
    the dialog's recorded code reproducing its tables, and a project round trip.

- **Regimes with OccBin, perfect foresight, posteriors and decompositions; correlated shocks with OccBin.** Known-date
  regimes now reach the nonlinear solutions: `Model.solve(..., solver=PerfectForesight(), regimes=)` switches the
  stacked system's equations at the regimes' dates (the nonlinear model's own, the terminal steady state the last
  regime's), and `occbin(regimes=)` (periods numbered from 1: `Regime(5, {...})`), `occbin_filter(regimes=)`,
  estimation with `occbin=True` and regimes, and OccBin forecasts combine them with the occasionally binding
  constraints: each period's matrices come from its known regime and the constraint's guessed regime, and each
  period's max or min is checked with its regime's parameters. Both take regimes known in advance; with OccBin a
  regime keeps the model's constraints. A posterior's forecasts (`Posterior.forecast(regimes=)`) solve, filter and
  forecast each draw with its own values of the regimes' parameters; `FittedModel.decompose` and the new
  `RegimeFilter.decompose` and `LinearSolution.decompose(regimes=)` go through the regimes' time-varying rules, their
  constants a part of their own (`"regimes"`), the parts adding up to the path; `FittedModel.moments(regime=)` and
  `fevd(regime=)` give one regime's own stationary moments (the identification check still refuses regimes).
  Correlated shocks now work with OccBin: the OccBin filter and smoother with the full covariance (the smoothed shocks
  the likeliest given the states), estimation with the OccBin filter and `corr_` parameters, OccBin forecast draws
  through the Cholesky factor, and decompositions of the shocks orthogonalised by Cholesky as impulse responses are
  (`decompose(orthogonal=False)` for the shocks' own). The Solve dialog takes regimes with perfect foresight and the
  Forecast dialog with a posterior. Without regimes or correlations every result is as before, bit for bit.
  - Checked: perfect foresight with five regimes against the time-varying first-order solution on a linear model
    (1e-8), and the nonlinear growth model against stacked Newton with its parameters as series in the data (1e-8);
    OccBin with regimes against perfect foresight of the model with its max and the same regime dates, anticipated
    shocks and repeated surprises (1e-8); the OccBin filter with correlations against the linear Kalman filter when
    nothing binds (1e-8), and with regimes and correlations on data where the floor binds against statsmodels given
    time-varying matrices built by hand (1e-8); correlated OccBin draws' sample covariance; each posterior draw
    against the regime forecast worked out again at its parameters (1e-10); regime decompositions adding up (1e-10)
    and equal to the linear one when the regimes equal the base (exact).

- **More copulas in the finance plugin, with fitted margins and model checking.** `copula` gains the Frank and Joe
  families, and Clayton, Gumbel, Frank and Joe now take any number of series (exchangeable: one parameter for every
  pair); BB1 (Clayton-Gumbel), BB7 (Joe-Clayton), the survival copulas `clayton180`, `gumbel180`, `joe180` and the
  rotations `clayton90`, `clayton270`, `gumbel90`, ... (negative dependence; Frank takes it directly) for two. Each
  family has its density, CDF, h-functions and their inverses, Kendall's tau both ways and its tail dependence;
  draws are Marshall-Olkin (gamma, positive stable, logarithmic-series and Sibuya frailties) or by conditional
  inversion. Margins are the ranks (as before) or fitted: `margins="normal"`, `"t"` or `"skewt"` (Hansen's skewed
  t), and with `garch=True` the GARCH's own normal or t errors; `method="ml"` (IFM with fitted margins), `"itau"`
  (Kendall's tau) or `"joint"` (margins and copula together, from IFM). Every fit has standard errors from the
  observed information (IFM's ignore the margins' estimation; joint's do not), log likelihood, AIC and BIC; `gof=True`
  or `fit.goodness_of_fit()` adds the Cramer-von Mises test against the empirical copula with a seeded parametric
  bootstrap p-value (Genest, Remillard and Beaudoin 2009); `compare_copulas(data, series, families=...)` fits several
  families to the same data side by side. `portfolio_var` maps draws back through the fitted margins. In the app the
  Copula dialog has the families, margins, method and goodness of fit, and **Finance → Compare copula families…** is
  new. Results of the Gaussian, t, Clayton and Gumbel copulas with rank margins are unchanged (to the last digit).
  - Checked: every family's density, CDF, h-function and inverse against R's copula 1.1-7 and VineCopula 2.6.1
    (1e-8 to 1e-9; values written into the tests); densities integrating to one and equal to the CDF's mixed
    derivative; Kendall's tau against closed forms, Frank's Debye series, Joe's series, BB7's Beta form and 200,000
    draws; tail dependence against the CDF's limit and simulated exceedances; Marshall-Olkin against conditional
    inversion; parameters recovered within three standard errors; R's fitCopula and gofCopula statistic (1e-6);
    the test's size on null data and power against a wrong family; Hansen's skewed t by quadrature; IFM, joint and
    GARCH-t margins recovered from simulated data; portfolio VaR against a direct simulation written in the test.
    Not done: vines and time-varying copulas, the Godambe sandwich ([docs/known-gaps.md](docs/known-gaps.md)).

- **Impulse responses in the model editor; matrix expressions checked as typed; `poissinv` and `binoinv`; centred
  and expanding windows.** The model editor's Solution tab draws the impulse responses when Check solution finds a
  unique solution: a shock chooser, the variables to draw (the first six endogenous ones ticked), 20 periods,
  one-standard-deviation shocks with correlated ones orthogonalised as `LinearSolution.irf` does; a model with regimes
  shows its base regime's, and says so (`SolutionCheck.irf`, `SolutionCheck.solution`, `.shock_sd`, `.shock_corr`,
  `.regimes`). Model > Matrix > Expression… checks the expression a moment after typing stops: unknown names with
  a suggestion, constructs not allowed, parse errors with their column and evaluation errors under the field, with
  OK disabled until fixed; when it is cheap to compute, the result's shape and row and column names, or a
  decomposition's factors (`pymetrix.matrix_expr.preview`, `ExpressionPreview`, `commands.matrices.live_check`).
  `poissinv(p, lambda)` and `binoinv(p, n, p)` join the distribution functions (MATLAB's: the smallest integer k with
  cdf(k) >= p), with no derivative: linearising through one is refused with a message. Every moving function gets a
  centred form, `cmovavg(x, 5)` (x[+2] ... x[-2]; an even n one more lag than leads, as pandas' `center=True`), which
  a model reads as leads, with the trailing form's derivatives; and an expanding form, `cumavg(x)`, `cumsum`, `cumsd`,
  `cumvar`, `cummin`, `cummax`, `cumcov(x, y)`, `cumcorr(x, y)`, `cumbeta(y, x)`, within each entity as pandas'
  `expanding()`, for data only (refused in models, in differentiation and on arrays). Help, completion and hover
  in the model editor list the new functions (the expanding ones left out of model completion).
  - Checked: the preview's responses against `LinearSolution.irf` of the template's solution for every shock, with
    correlated shocks (1e-12), and the base regime's with regimes (offscreen Qt); twelve expressions typed into the
    matrix dialog, their messages and OK's state; `poissinv` and `binoinv` against scipy's `ppf` at 405
    probabilities including 0, 1 and 1e-300 for seven parameter sets (exact), the definition and the edges; centred
    and expanding windows against pandas' `rolling(center=True)` and `expanding()` per entity in a three-country
    panel with a missing value (1e-9), centred derivatives against finite differences, and the refusals.

- **Correlogram bands are ±1.96/√T throughout (behaviour change).** The approximate 95% band in the notes of
  `Dataset.correlogram`, an equation's `correlogram` (and its Correlogram tab and chart) and the band of VAR and VECM
  `residual_correlogram` (its table's count of correlations outside the band, and the dashed lines of its figure)
  were ±2/√T; they are now ±1.96/√T, as `crosscorrelogram` already was. A correlation between the two is now counted
  as outside the band. Help text and the guide say 1.96/sqrt(T).

- **A matrix window's "Copy as CSV" and "Copy as tab-separated (for Excel)", and a figure window's "Copy data", end
  lines with `\n` on every platform.** pandas' `to_csv` ends them with the platform's own line ending, so on Windows the
  copied text had `\r\n` and differed from Linux and macOS (and from tables' copies, which already used `\n`); Excel
  pastes either. The matrix copies were the one test failing main's Windows job.
  - Checked: each copy with pandas made to use `\r\n` (Windows' ending, simulated on Linux) holds no `\r` and equals
    the frame written with `\n`.

- **Regimes and shock correlations in the model text; completion and hover help in the model editor.** pymetrix's
  model syntax gets a `regimes` section, one regime a line: `2009Q1 post: phi_pi = 1.2  "post-crisis rule"`,
  `2025Q1..2026Q4: rho = 1, phi_pi = 0` (temporary), `2030Q1 alt: policy: i = 0.9*i[-1] + 0.2*pi + ei` (an equation
  replaced by name), `2031Q1 hawk surprise: ...` (`expected=False`), parameter values and equations together separated
  by `;`. And correlations of shocks in `shocks`: `corr ey, ei = 0.3  prior uniform(-0.9, 0.9)` (estimation settings
  on `corr_ey_ei`, as a shock's on its size). Both are checked as typed, each problem at its line and column
  (unknown parameters, equations and shocks with the nearest known name, periods that are not periods, regimes out of
  order, overlapping a temporary one, named twice or of another frequency, a replacement that determines another
  variable, values outside (-1, 1), correlations that are not positive definite together). They become the
  template's `shock_corr` and a new `Template.regimes`: `Template.solve()` gives a solution whose `solve(data, span)`
  follows them (`LinearSolution.regimes`), `Template.estimate` estimates with those that start inside the sample and
  keeps those after it for the fit's forecasts (`FittedModel.ahead`), and `regime_filter(template, data)` filters
  through them, now with the template's (or fit's) correlations. `Regime` gets a `description`. The pymetrix writer
  writes both back (the text round-trips); IRIS's `corr_<a>__<b>` parameters are read into `shock_corr`, checked and
  written; the Dynare writer already wrote `corr`; Dynare and IRIS have no place for regimes (a note says so). The
  model editor completes the names the text declares, equation names, functions and keywords (after two characters,
  or Ctrl+Space; not in comments or descriptions), shows a function's signature at its bracket, and on hover shows a
  name's role, value, description, estimation settings and the lines that use it, or a function's signature and what
  it does (`ModelSource.completions`, `ModelSource.hover`, `function_help`); an underlined problem still shows its
  message. A parameter a regime's equation brings in is kept by the regimes after it (`regime_model(carried=)`).
  - Checked: a text with regimes and correlations against the same model built in code with `Regime(...)` and
    `shock_corr`: the path through four regimes (1e-12), the regime filter's log likelihood on data simulated with
    correlated shocks (1e-9), an estimate and its forecast (1e-8); the text built and written back is the same text;
    seventeen planted problems each reported once at their line and column; IRIS correlations read, written and read
    again, and the Dynare text written from them read back by `read_mod` with the same correlations and prior;
    completions and hover help in code and in the editor (offscreen Qt).

- **Matrices in the app** (Model > Matrix, and a Matrix menu on every matrix's window). A named matrix is made as a
  step in three ways: from an **expression** in the package's matrix syntax using the session's objects by name
  (`(X.T @ X).inv() @ X.T @ y`, `Matrix.cov(fit)`, `V.chol(upper=True)`, `A.svd()`); **from data or a result** (a
  fit's coefficients or covariance matrix, a VAR's lag matrix or error covariance, a dataset's series over a span, a
  formula's regressors and dependent variable); or by **entering values** in a grid, typed or pasted from Excel
  (tabs, semicolons, commas or spaces; decimal commas; a first row or column of names), its rows and columns named
  by double-clicking their headers. A matrix window's Matrix menu makes a new named matrix by Transpose, Inverse,
  Pseudo-inverse, Cholesky (lower or upper), Decompose (SVD, eigenvalues, QR, LU, Schur: a table for each factor),
  Power and Solve Lyapunov (Q chosen from the session's matrices), and copies the matrix as LaTeX (a plain `bmatrix`,
  or a `tabular` with the names), CSV or tab-separated text, or exports it to Excel; a decomposition's window makes
  each factor a matrix. A fitted equation, system, VAR or VECM offers its matrices from the workspace's right-click
  menu (As matrix) and its window's Next menu. Each step records `name = <expression>` (`V = Matrix.cov(fit)`,
  `M = Matrix([[1, 0.5], [0.5, 1]], rows=['a', 'b'], cols=['a', 'b'])`), runs exactly that expression, is saved with
  the project and recomputed when the objects it uses change. Expressions are checked before they run
  (`pymetrix.matrix_expr`): names, attribute access, calls, operators, indexing and literals only, so imports,
  `lambda`, attributes starting with `_`, `exec`/`eval`/`open` and file input or output are refused with a message,
  and a project with matrix steps opens without the trust typed code needs. `Matrix.to_latex(names=False)` is new.
  Commands `DefineMatrix`, `MatrixFrom` and `EnterMatrix` (`pymetrix:define_matrix`, `pymetrix:matrix_from`,
  `pymetrix:enter_matrix`); help topic "Matrices with names".
  - Checked: each dialog and action gives the same matrix (names and values) as its recorded script run in a fresh
    namespace; each command round-trips through a saved project; forbidden constructs, unknown names and syntax
    errors are refused; paste parsing, grid sizes and names; the window's menu in the app.

- **OccBin: the path without constraints, with anticipated shocks** (`occbin(..., anticipated=True).linear`, dashed in
  the graph) is now the linear model's perfect-foresight path with the same shocks known from the first period. It
  was simulated with the shocks as surprises, so it was not the counterfactual of the constrained path: in the
  `policy_and_nonlinear` demo it fell only to -0.43 while the constrained rate was held at the floor of -0.75 (the
  linear path with the shocks known goes to -1.0). The constrained path was right. Paths with surprises are
  unchanged.
  - Checked: against Dynare 6.0 on the New Keynesian template with a zero lower bound (pymetrix's own model files,
    `tests/fixtures/dynare/nk_zlb.mod` and `nk_zlb_pf.mod`; the dynare-reference workflow, case `occbin_zlb`, makes
    the reference): `occbin_solver` with surprises, both paths, and `perfect_foresight_solver` with the shocks known,
    with the floor as `max` and without it (1e-9); and against pymetrix's own perfect-foresight solver (1e-10).
- **Data contributions and parameter sweeps: checked, not changed.** Two results of the modelling demos that looked
  wrong are right, and the help now says why. Contributions are checked against the smoothed-state weights
  calculated directly (`Cov(a, y) Var(y)^-1`, no Kalman recursion; 1e-8), with and without measurement errors:
  without them, a variable observed as it is comes from its own series alone. A sweep over `phi_pi` is checked
  against impulse responses by hand (undetermined coefficients; 1e-10): output's response to a demand shock moves by
  under 1% across the sweep, so the four lines overlap.
- **Sweeps choose the impulse response their graph shows**: `sweep(..., response="y", shock="epi")`, and Response
  and Shock in the Parameter sweep dialog; `plot()` and the app's Graph tab draw that pair, and its table comes first
  (unknown names are refused). The `policy_and_nonlinear` demo's sweep over `phi_pi` now opens on output's response
  to the cost-push shock, which doubles across the sweep, rather than to the demand shock, which barely moves.

- **Correlated shocks** (`corr` in Dynare files; `shock_corr={("ey", "ei"): 0.3}` for any first-order model). Dynare's
  shocks block is read with `corr e1, e2 = 0.3;` and `var e1, e2 = covariance;` (`DynareModel.shock_corr`), and
  `estimated_params` with `corr e1, e2, ...` in all three forms: an estimated `corr_e1_e2` (the shocks in `varexo`
  order), within (-1, 1), with its prior and bounds. The covariance reaches everything that uses shock sizes: the
  state-space form (off `Q`'s diagonal: the filter, likelihood and smoother), `estimate` (correlations given are
  estimated by default, as shock sizes; a correlation matrix that is not positive definite is penalised), draws
  (normal with the full covariance), theoretical moments, the second-order risk terms, and posterior IRF bands.
  Impulse responses and variance decompositions with correlated shocks are orthogonalised by Cholesky in the
  shocks' order, as Dynare's `stoch_simul`; without correlations, nothing changes. `Model.estimate`, `Model.solve`
  (first-order draws), `Template` (a `shock_corr` field) and `LinearSolution.system`, `irf`, `simulate`,
  `moments`, `fevd` and `solve` take `shock_corr`; `Param("corr_ey_ei", prior=...)` specs carry their metadata. The
  Dynare writer writes `corr` in the shocks block and in `estimated_params`. See `pymetrix.models.covariance`.
  - Checked: the log likelihood against statsmodels' Kalman filter on the same system (1e-9), the covariance `D C D`
    by hand, draws' sample covariance within four standard errors, responses against `Q chol(Σ)` and moments
    against the Lyapunov equation (1e-10); a correlation of 0.5 estimated from 600 simulated periods within three
    standard errors; without correlations, estimates identical to the last bit.

- **Dynare's macro processor** (`@#define`, `@{...}`, `@#if`/`@#ifdef`/`@#ifndef`/`@#elseif`/`@#else`, `@#for x in
  ...` and `@#for (a, b) in ...` with `when`, `@#include` and `@#includepath`, `@#echo`, `@#error`, macro functions;
  numbers, strings, booleans, arrays, tuples, ranges `1:5`, comprehensions, `+ - * / ^`, comparisons, `&&`, `||`,
  `!`, `in`, indexing): `read_mod` carries the directives out before reading the file, as Dynare's preprocessor does,
  with includes found next to the model file. Unknown directives, unclosed blocks, includes not found (or text read
  without a file) and `@#error` are refused with their line. The model editor's Dynare check expands first and puts
  each problem at the line it comes from (a macro error at its directive). See `pymetrix.models.dynare_macros`.
  - Checked: each directive against text expanded by hand; a three-country model written with `@#define`, `@#for`
    loops over the countries, `@#if` on a define and an `@#include`d calibration solves as its hand-written twin
    (decision rules to 1e-12).

- **Regimes with known dates: parameter changes and alternative policies** (`Regime("2009Q1", {"phi_pi": 1.2})`,
  `Regime("2025Q1", {"rho": 1, "phi_pi": 0}, end="2026Q4")`, `Regime(..., equations={"policy": "i = ..."})`; as text
  `"2009Q1: phi_pi=1.2; 2025Q1..2026Q4: rho=1, phi_pi=0"`), after DSGE.jl's regime-switching parameters and temporary
  alternative policies. Regimes go in order of their starts; each changes the parameters and equations it names and
  holds until the next (a temporary one until its `end`, when the regime before it resumes).
  - **Solutions and forecasts:** `LinearSolution.solve(data, span, scenario, regimes=)`, `Model.solve(...,
    solver=FirstOrder(), regimes=)` and `FittedModel.forecast(span, regimes=)` follow time-varying decision rules found
    backwards from the last regime, which holds for good, with agents knowing the regime path (a credible
    announcement); `expected=False` makes a regime a surprise, believed permanent when it arrives. Every regime is
    linearised at the steady state of the one in force before the first period, with the constant its equations leave
    there, so a new inflation target moves the path to its own steady state; a regime in between needs no stable
    solution (a peg for a while). Scenarios (shock paths, holds with free shocks) and draws work through the regimes;
    `Solution.provenance.method["regimes"]` says which holds when.
  - **Filtering and estimation:** `regime_filter(fit_or_model, data, regimes)` runs the Kalman filter and smoother
    through the time-varying rules and reports the regime of each period; `estimate(..., regimes=)` maximises its
    likelihood, with each regime's values estimated as `<parameter>@<regime>` (`phi_pi@2009Q1`, or the regime's name),
    with the parameter's own bounds and prior unless `specs`, `priors` or `bounds` name them. The fitted model keeps its
    regimes at the estimates, and its forecasts continue from the last of them.
  - **In the app:** Regimes (under Advanced) in **Model → Estimate model…**, **Model → Analysis → Forecast from estimated model…**
    and **Model → Solve…** (first-order solver), as text, recorded as `regimes="..."`.
  - Checked: regimes equal to the base model, or one regime throughout, give exactly the results without them (path,
    likelihood, estimates, forecast); a path through a new policy response, a temporary peg, a new inflation target and
    an alternative rule is the nonlinear perfect-foresight solution of the model with the regimes' parameters as
    exogenous series (to 1e-8; 1e-15 found); the filter's likelihood is statsmodels' Kalman filter with the
    time-varying matrices built by hand (1e-8); estimation recovers a regime's policy response from simulated data
    (within three standard errors), and the dialogs give the same estimates and forecasts as code.

- **OccBin: the iterated smoother, posterior forecasts, held targets and shock decompositions.** The remaining parts
  of a model with occasionally binding constraints now respect them.
  - **Iterated smoother** (`occbin_filter(model, data, smoother="iterated")`; Model → OccBin filter, Advanced), as
    Dynare 6's OccBin smoother: each period's regimes are worked out again from the smoothed state and shock (with
    the regimes expected after it), the Kalman filter and smoother run again with them, until they settle (a cycle
    keeps the regimes the smoothed path contradicts least). Shocks a binding regime mutes (a policy shock at the
    floor) take the values nearest zero consistent with the regime. `result.regimes` gives the settled regimes
    beside the filter's `binding`; the default smoother is unchanged.
  - **Posterior forecasts** (`Posterior.forecast(..., occbin=)`): at each posterior draw, the OccBin-smoothed state
    and OccBin's forecast at that draw's parameters, shocks drawn as surprises; the default follows the estimation.
  - **Targets held by free shocks** in OccBin forecasts (`Scenario(hold=, free=)`, anticipated): Newton's method on
    the free shocks through the piecewise solution; a target the shock cannot reach while a constraint binds is
    refused with a message.
  - **Shock decompositions** (`OccBinFilter.decompose()`, and `FittedModel.decompose()` for a model estimated with
    the OccBin filter): the shocks' contributions through the smoother's time-varying rules, with the regimes held at
    the smoothed ones, and the binding regimes' constants as a part of their own, so the parts add up to the path.
    Moments still use the linear solution.
  - Checked: when nothing binds, the iterated smoother is the linear smoother and the decomposition the linear one
    (1e-10); on simulated data the iterated smoother's regimes agree with the truth at least as often as the
    filter's, and its smoothed path satisfies the model's max period by period (1e-8); each posterior draw equals
    OccBin's own simulation from the OccBin-smoothed state at that draw's parameters (1e-10), and the floor holds in
    every draw; held targets equal the nonlinear perfect-foresight solution with the same holds (1e-8); the
    decomposition adds up (1e-10).

- **Fixed, normcdf in models:** the model editor's checker and the Dynare reader accepted `normcdf`, `normpdf` and
  `erf`, but nothing evaluated them, so a model using them checked and then failed when solved. They now evaluate and
  differentiate (Dynare's meaning: `normcdf(x)` standard, `normcdf(x, mu, sigma)` too), in models, Dynare files
  (parameter values included), data and equations. Checked: a probit-style rule `p = normcdf(a + b*y)` solved and
  linearised against its decision rules by hand (1e-8), and the same model from a Dynare file (1e-10).

- **Distribution functions in expressions** (MATLAB's names and parameterisations): `normpdf/normcdf/norminv(x, mu,
  sigma)`, `tpdf/tcdf/tinv(x, df)`, `chi2pdf/chi2cdf/chi2inv(x, df)`, `fpdf/fcdf/finv(x, d1, d2)`,
  `gampdf/gamcdf/gaminv(x, a, b)` (shape a, scale b), `betapdf/betacdf/betainv(x, a, b)`,
  `lognpdf/logncdf/logninv(x, mu, sigma)`, `unifpdf/unifcdf/unifinv(x, a, b)`, `exppdf/expcdf/expinv(x, mu)` (mu the
  mean), `poisspdf/poisscdf(k, lambda)`, `binopdf/binocdf(k, n, p)`, `erf`, `erfc`. They work in derived series,
  equations, measurement maps and model text, with exact derivatives in x and in the parameters where they are simple;
  otherwise linearisation is refused with a message. Algebraic notation shows Φ, φ and Φ⁻¹; Dynare and IRIS export
  writes `normcdf`, `normpdf` and `erf` and refuses the rest. Checked: against scipy.stats at many points (1e-12),
  inv(cdf(x)) = x, derivatives against finite differences.

- **Moving-window statistics in expressions:** `movavg(x, n)`, `movsum`, `movsd`, `movvar`, `movmin`, `movmax`,
  `movcov(x, y, n)`, `movcorr(x, y, n)` and `movbeta(y, x, n)` (the rolling regression slope): trailing windows over
  the time axis, within each entity of a panel, missing until a full window (and across gaps in the dates). Checked
  against pandas' rolling functions, per entity.

- **Moments of series:** `Dataset.describe(names=None, percentiles=(0.25, 0.5, 0.75))` adds `skewness` and `kurtosis`
  (bias-corrected sample statistics as pandas and Excel compute them; kurtosis is excess kurtosis), keeping its
  columns; `corr(names, method="pearson" | "spearman" | "kendall")`; `cov(names)`; `partial_corr(names, given=)`;
  `crosscorrelogram(x, y, lags=12)` (corr(x(t), y(t+k)) for k = -lags ... lags, band ±1.96/√T); `autocov(name,
  lags=20)`. In the app: Data → Statistics → Descriptive statistics… and Correlations…, Test → Cross-correlogram…,
  each recording the call it stands for. Checked against scipy, pandas, statsmodels and OLS residuals by hand.

- **Deprecated, `**` on a square matrix as the matrix power:** `Matrix`'s `**` moves to NumPy's convention, element
  by element. For now `A ** n` on a square matrix (larger than 1 x 1) with a whole n still gives the matrix power,
  with a DeprecationWarning; a later build makes it element by element. Use `A.power(n)` (or `A.matrix_power(n)`)
  for the matrix power, negative n through the inverse, and `A * A` or `np.square(A)` element by element. Other
  powers were already element by element and do not warn.

- **`Matrix.chol(upper=True)`:** the upper triangular factor R with `R.T @ R = A` (MATLAB's `chol`), named as the
  matrix; checked against `scipy.linalg.cholesky(lower=False)` (1e-12).

- **Matrices with names, extended** (`Matrix`): every result keeps names that meet, and products that do not meet
  are refused as before.
  - Factors: `svd()` (U, s, V named s1, s2, ...), `qr()`, `lu()` (P, L, U; L's rows are the rows in pivot order),
    `schur()`, `qz(B)`, and `eig()` for any square matrix. A general matrix's complex eigenvalues are now returned
    (complex matrices), where they used to be refused; a symmetric matrix's results are unchanged, and
    `eigh()` or `eig(symmetric=True/False)` choose the method. Factors come as named tuples (`A.svd().U`) whose
    window shows a table for each.
  - Functions of a matrix: `expm`, `logm`, `sqrtm`, `norm(kind)`, `cond()`, `null()`, `orth()` and `perp()`, the
    orthogonal complement as for a VECM's alpha-perp (orthonormal columns, as MATLAB's `null(A')`).
  - `vech()`, `Matrix.unvech`, `Matrix.commutation`, `Matrix.duplication`, `Matrix.elimination`; the solvers
    `Matrix.lyapunov` (discrete, as a VAR's unconditional variance, or continuous), `Matrix.sylvester` and
    `Matrix.riccati` (discrete algebraic).
  - Assembly: `Matrix.hcat`, `Matrix.vcat` (refusing clashing names), `set` (an element or a block by name, as a new
    matrix), `sum`/`mean` by row or column, `outer`, `inner`, `Matrix.from_dataset` and `to_dataset`.
  - NumPy's element-wise functions keep the names (`np.log(m)`, `np.exp`, `np.sqrt`, `abs`; also as methods). An
    array on the left of `+`, `-`, `*`, `/` or `@` with a Matrix now gives a named Matrix rather than a plain array.
  - Checked against NumPy and SciPy and by reconstruction (1e-12), the Lyapunov solution against a VAR(2)'s
    unconditional covariance by the vec formula (1e-10), the Riccati solution against the Kalman filter's covariance
    recursion (1e-10), and the commutation, duplication and elimination matrices by their defining identities.

## 0.1.0a9: development build (30 October 2026)

- **In the dialogs:** Model → Solve and Model → Forecast from estimated model take soft holds (`hold_sd`, e.g.
  `y[2025Q4]=0.25`) and least-norm weights (`free_sd`, e.g. `ei=0.2, ey=0.5`) under Advanced; Estimate equation has
  *small-sample correction* beside HAC lags (untick for statsmodels' HAC); Model → Identification has *elasticities*.
  Each records the call it stands for, and the script reproduces it.

- **Fixed, the app's version:** the opening screen and About box read the version from the installed package's
  metadata first, so an editable install showed the version it was installed at (0.1.0a8) after its source moved on.
  They now read `_version.py` beside the app (the code that runs, from a clone or a wheel), and the metadata only
  when that file is missing.

- **Identification without data** (`Template.identification(params, lags=4, at=None)`,
  `Model.identification(measurement, params, shocks=, shock_sd=, lags=4, at=None)`): Iskrev's test at the calibration
  (or `at`), before any data exist, so a calibrated model need not be fitted on something first. `params` are named
  as in `estimate` (default: the calibrated parameters and every `sd_<shock>`). Checked: the same Identification as
  fitting and then testing at the same point (1e-12), and a product a*b of two parameters found one short of full rank.

- **Pairwise collinearity, elasticities and public moments** (`Identification.pairwise`,
  `identification(..., elasticity=True)` on fitted models, models and templates, `pymetrix.models.bayes.moments`):
  - The multiple correlation (`collinearity`) is near one for most parameters of a large model, so it does not say
    which parameters the data confuse. `pairwise` gives each parameter's |cosine| with the one it is most like
    (`closest`), as Dynare's pairwise measure.
  - `elasticity=True` measures each moment's change relative to its size, leaving out moments near zero, so that
    the largest variances do not make every pair look alike.
  - The moments vector (means, covariances, autocovariances) is public as `moments(system, lags)`; `_moments`
    still works.
  - Existing fields and defaults are unchanged; the summary gains a "pairwise" column.
  - Checked: pairwise and closest by hand in both modes, and the moments against an AR(1)'s.

- **The QPM toolkit's dialect in `read_iris`:** the IRIS-style files of `qpm_model_toolkit` read
  directly: section names in any case, hyphenated, aliased or as `!variables:transition`; `//` and `#`
  comments (comment markers inside descriptions kept); descriptions after names; equation names (`is_curve: y = ...`);
  `!modelname`; `!parameter-values`. Checks: the New Keynesian test model in that dialect gives the same state-space
  form as in IRIS's; a country QPM written in that dialect solves to its own QZ solution (P and Q to 5e-15).

- **Least-norm conditional forecasts and soft holds** (`Scenario(hold=..., free=[...], free_sd=..., hold_sd=...)`, on
  first-order solutions: `LinearSolution.solve`, `Model.solve(..., solver=FirstOrder())`, `FittedModel.forecast`):
  with more free shocks than holds, or with `free_sd` (weights) or `hold_sd` (soft holds), every free shock is free in
  each period up to the last held one, and the plan takes the smallest shocks, in units of `free_sd`, that meet the
  holds, as Waggoner and Zha's conditional forecasts. A hold with a standard deviation is soft, met more closely the
  smaller it is; 0 or none is exact. One free shock per hold, without `free_sd` or `hold_sd`, is solved exactly as
  before (a different number of free shocks than holds was refused, and is now a least-norm plan). The nonlinear
  solvers refuse `hold_sd` and `free_sd`. Checked: the weighted minimum-norm and the soft solutions equal numpy's on
  the responses taken from separate simulations (1e-10); square plans reproduce the paired solution.

- **The version is written once**, in `src/pymetrix/_version.py`: `pyproject.toml` reads it (hatch's dynamic
  version, as the plugin packages already do), and the release workflow and the review-repository script check the
  tag against it. The install guide says when to run `pip install -e` again in a clone (after a pull that changes the
  version or the dependencies: pip's record is made at install time), and the release workflow lists the release
  steps. No version change.

- **Import cost, measured and guarded:** `import pymetrix` takes about 1.7 s here, 1.4 s of it numpy, pandas and
  scipy, which it needs; statsmodels, matplotlib, linearmodels, PySide6, jpype and the other optional libraries are
  already imported only where used, and a test now keeps it so. The top-level names stay eager: making them lazy
  would save a few tenths of a second and change how the registries fill.

- **Measurement errors in Dynare files** (`read_mod`): `stderr` (or a variance) on a `varobs` variable in the
  `shocks` block is that series' measurement error (`DynareModel.measurement_sd`), and `stderr <variable>` in
  `estimated_params` estimates it as `sd_<variable>`, as Dynare reads them; `estimate` and `log_posterior` use them.
  Before, the first was taken as a shock size and ignored, and the second refused. A measurement error on a variable
  not in `varobs` is refused. Checked: the same log posterior and estimates as the model written by hand with a
  `MeasurementMap` carrying the errors.

- **Blanchard-Kahn counts on a solution** (`LinearSolution.n_stable`, `LinearSolution.n_predetermined`): the stable
  roots, unit roots included as the solver counts them, and the variables that appear lagged; the roots table states
  both, and labels roots within 1e-6 of one "unit root" (they were labelled "unstable", though the solver kept them
  as stable). A model that fails the conditions is still refused by `solve`, with both counts in the message.

- **Model estimation without the Hessian** (`Model.estimate(..., cov="none")`, and through `Template.estimate` and
  `DynareModel.estimate`): the same mode with no standard errors, skipping the inverse Hessian, for speed when only the
  mode is wanted; the summary says so, and `mcmc` starts from its diagonal proposal. `cov="classic"`, the default, is
  the inverse Hessian, as before; any other value is refused (it was silently treated as "none").

- **HAC without the small-sample factor** (`OLS(cov="hac", hac_correction=False)`, `IV(..., hac_correction=False)`):
  the Newey-West covariance without the n / (n - k) factor, statsmodels' default. `hac_correction=True`, the default,
  keeps the factor, as before (and as EViews and Stata's newey); the summary's covariance note says when it is left
  out. Other covariances ignore the option. Checked: both settings equal statsmodels' HAC with `use_correction` set
  to match (1e-10).

- **Decompositions from a pre-sample state** (`LinearSolution.decompose(levels, start="presample")`, and
  `FittedModel.decompose(start=...)`): the first period of the paths is the pre-sample state x(-1), and the
  decomposition starts in the next period, so that period's shocks are counted as the shocks' (the initial condition
  is P x(-1), carried forward). `start="first"`, the default, counts the first period's state, shocks included, as the
  initial condition, as before. Checked: the parts add up to the path in both modes, and the two converge as P^t.

- **Soft filter tunes** (`StateSpaceSystem.filter(data, tunes=..., tune_sd=...)`, and `contributions`): a tune can carry
  a standard deviation, `{"y_gap": {"2024Q4": (-1.0, 0.25)}}` (a list `[-1.0, 0.25]` as well, as a saved call has it)
  or `tune_sd={"y_gap": {"2024Q4": 0.25}}` (or one number for all of a variable's tunes). A soft tune is an extra
  measurement row seen only in its own period, with variance sd**2; None or 0 is exact, and a variable whose tunes
  are all exact is filtered exactly as before. In `contributions`, a variable's soft tunes add up to one part.
- **Smoothed shocks** (`StateSpaceSystem.filter(data, ..., shocks=True)`): the smoothed shocks e(t) of
  x(t) = P x(t-1) + Q e(t) as extra columns named after the shocks, as a solution's paths carry them, without carrying
  the shocks as states; `shocks=False`, the default, gives the same columns as before. The Kalman run gains
  `eta_smooth`, the smoothed state disturbances: statsmodels' `smoothed_state_disturbance` on that engine, a
  disturbance smoother on the native one. e(0) comes from the start: E[e(0) | y] through the states that start from
  their stationary distribution. Checked: x(t) - P x(t-1) = Q e(t) to rounding error on both engines, with and
  without tunes, and the shocks equal the smoothed states of the same model with the shocks as states (e(0) included).

- **IRIS files fill the new fields; draws of linked entities.**
  - **IRIS `!reporting_equations`** (`name = expression;`, with descriptions, `x{-1}` timing and log variables as in
    measurement equations) are read into the measurement map's reported series (`reported`), so they appear with the
    smoothed history, forecasts and draws; a later one may use an earlier one. A file with reporting equations but no
    measurement equations gets a map that only reports: it gives no state-space form and cannot be estimated, and says
    so. The model editor's IRIS check takes the block (each name on the left a reported series in Symbols), and
    writing a model to IRIS writes its reported series as `!reporting_equations` instead of a note.
  - **IRIS parameter descriptions** become the model's parameter metadata (`Param(name, label=...)`, `model.spec`),
    and those of `std_<shock>` the labels of the shock sizes (`sd_<shock>`) and measurement errors (`sd_<series>`);
    `labels` keeps them too. Writing IRIS puts the shock sizes' labels back on `std_<shock>`.
  - **Stochastic simulation of linked entities** (`model.solve(panel, span, draws=..., seed=...)` with `links`): each
    entity's errors are drawn as when solved alone (seed + its position), and each draw is the joint solution of all
    the entities with that draw's errors as add factors, links included in the draws. Backward-looking models;
    coefficient draws, GARCH errors and first-order solutions are refused with links.
  - Checked: reported series against the same quantities worked out by hand from given paths (a lag, a log variable
    in levels, an earlier reported series put in); an IRIS file written and read again keeps its reported series,
    labels and descriptions; each draw of a three-country linked model against the stacked model solved with the same
    errors as add factors (1e-8), and the seed reproducing the draws.

- **Parameter metadata on models** (`Model(..., specs=[Param("rho", prior=Beta(0.7, 0.1), bounds=(0, 1), label=...,
  symbol="ρ", start=0.75, fixed=False)])`, after DSGE.jl's parameter objects): every parameter of a model, and its
  shock sizes and measurement errors (`sd_<shock>`, `sd_<series>`), can carry its prior, bounds, starting value, a
  description, its symbol and whether it is fixed. `estimate()` takes them all from there, so a model carries its
  estimation set-up: explicit `priors=` and `bounds=` still override, `fixed` parameters are left out, and
  `transform="log"` or `"logit"` bound a parameter that has no bounds. The parameter table and the fitted summary show
  priors and descriptions, and algebraic notation uses the symbols. `Model.spec(name)` gives a parameter's merged
  metadata (the model's over its equation's).
  - **Read and written:** Dynare's `$\rho$` names (turned into Unicode), `long_name` descriptions and
    `estimated_params` become specs, and the variables' descriptions are kept (`DynareModel.labels`); writing Dynare
    puts them back, with an `estimated_params` block. In the model text, a parameter or shock takes `bounds 0 1`,
    `prior beta(0.7, 0.1)`, `start 0.8`, `fixed` and `symbol ρ` after its value (a shock's apply to its size), shown
    in the editor's Symbols, with problems placed where they are (an unknown prior shape, a misspelt keyword). IRIS
    files get the descriptions; priors and symbols are noted as not written.
  - Checked: estimating with specs equals estimating with the same priors, bounds, starts and parameter list given to
    `estimate` (to 1e-10); a Dynare file's specs written and read again are the same; the model text written back is
    the text.

- **Measurement from raw data and back, and reported series** (`MeasurementMap(..., transforms={"growth":
  "400*dlog(gdp)"}, reported=["gap = 100*y"])`; in the model text, `growth = ... from 400*dlog(gdp)` and a `reported`
  section; Model → State-space form, Advanced). After DSGE.jl's observable mappings and pseudo-observables.
  - **Transforms:** an observed series made from raw data. The filter, the likelihood and estimation take the raw
    data (GDP and CPI levels, not growth rates). Forecasts and every draw of a stochastic forecast report the raw
    series too, rebuilt beyond the data by solving the transform each period, so no inverse is written: four-quarter
    changes and per-capita transforms work as well.
  - **Reported series:** quantities in the model's variables reported but never fitted (the output gap, real rates),
    with the smoothed history (Kalman and OccBin filters), forecasts, draws and posterior forecasts.
  - Exported to Dynare, neither carries across: the notes say so. IRIS takes the reported series (see above).
  - **Fixed:** the deterministic trends of observed series (IRIS `!dtrends`) were left out of the observed series in
    each draw of a stochastic forecast.
  - Checked: estimating from levels equals estimating from growth rates worked out beforehand (likelihood to 1e-6);
    rebuilt levels equal levels compounded by hand, in forecasts and each draw (1e-12); four-quarter and per-capita
    transforms rebuilt by hand; reported series equal their expressions of the smoothed and forecast paths.

- **Links between the entities of a model solved per entity** (`Model([...], over="country", links=[Link("ys", "y",
  trade)])`; Model → Solve, Advanced → Panel → Links: `ys = trade @ y`): foreign variables and world aggregates, as in
  a global VAR or a multi-country model. Each country's `ys` is a weighted sum of the other countries' `y`, with a
  weight matrix (a `Matrix`, a DataFrame or nested dicts, a row per country) or one set of weights for all (an
  aggregate). Before the span the links come from the data, so their lags are there; over the span the countries
  are solved jointly, each with its links as given paths, until the links settle (fixed-point rounds with Anderson
  acceleration). A link may also be made from data (an oil price weighted by shares). Works with Newton,
  Gauss-Seidel and perfect foresight, each country's own parameters and scenarios; `PanelSolution.links` and
  `rounds` say what was linked and how many rounds it took. Draws with links: see above. Checked: the same
  three-country model written out by hand as one stacked model and solved by Newton, backward-looking with lags of
  two links and forward-looking by perfect foresight, agree to 1e-8 or better; a pair of countries with no joint
  solution is refused.

- **The model editor shows the equations and checks the solution** (`src.algebraic()`, `src.latex()`,
  `src.check_solution()`; `pymetrix.models.algebraic_equations`, `write_latex`, `check_solution` for any template,
  Dynare model or Model): an Equations tab beside the text shows each equation in algebraic notation (yₜ = yₜ₊₁ −
  (1 / σ) (iₜ − πₜ₊₁) + eyₜ; a click goes to its line), and Copy LaTeX puts them on the clipboard as `align` blocks
  tagged with their names. Check solution finds the steady state and the roots of the model linearised there and says
  whether there is a unique stable solution, none, or many (Blanchard-Kahn), with the roots shown even when the
  conditions fail. `LinearModel.roots()` gives the roots without solving. In Unicode notation a division multiplied
  by a bracket keeps its own brackets, (1 / σ) (iₜ − πₜ₊₁), and LaTeX writes `\max` and `\min`. Checked: the roots
  against the eigenvalues of the model written out by hand (determinate and indeterminate Taylor rules), an explosive
  model with no stable solution, and the New Keynesian model's roots and Dynare's steady state against the solvers'.

- **The model editor in IRIS's syntax, and models written in other syntaxes** (`ModelSource(text, "iris")`;
  `src.export("dynare")`, `export_model(model, syntax)`; Model editor → Write as): IRIS's `.model`
  text is checked as it is typed, as pymetrix's and Dynare's are (unknown sections with the nearest known one,
  declarations with their descriptions, each equation parsed alone, then built by `read_iris`). Any template, Dynare
  model or `Model` with named parameters can be written in pymetrix's syntax, Dynare's or IRIS's: a `Translation` with
  the text, notes on what does not carry across (comments, `!for` loops written out, Dynare's estimation settings and
  commands, measurement equations as observed variables in Dynare, `max` constraints) and the check that the written
  text builds and solves to the same model (impulse responses and steady state). The editor opens the written text in
  a second editor with the notes beside it. Checked: every pair of the three syntaxes for the New Keynesian model
  agrees to 2e-15, and IRIS's RBC model with log variables to 1e-13.

- **Models written as text, and the model editor** (`ModelSource(text, syntax="pymetrix"|"dynare")`, `.check()`,
  `.build()`; Model → Model editor): a model typed in pymetrix's syntax (sections for parameters, shocks, exogenous
  variables, variables, equations and measurement, with descriptions in quotes and `#` comments) or Dynare's, checked as
  it is typed. Each problem is shown at its line and column and underlined there: an unknown name with the nearest
  declared one, an unclosed bracket, an equation for a variable another already determines, a left-hand side that is
  not a variable, a value that uses a parameter not yet given, unused parameters and shocks. One mistake gives one
  error, not a cascade through the lines after it. Beside the text, the Problems (click to go there) and the Symbols
  (role, value, description, the lines that use each). Apply builds a `Template` (pymetrix's syntax) or a
  `DynareModel` as a step that keeps the text as written, comments and all: a project saves the text and builds the
  model from it when it opens. Checked: the New Keynesian model in pymetrix's syntax solves to the template's
  solution, and Dynare's text to `read_mod`'s.

- **Sequential Monte Carlo** (`fit.smc(particles=2000, steps=2, target=0.5)`, a `Posterior`; Model → Sequential Monte
  Carlo): Herbst and Schorfheide's sampler, as Dynare 6's. Particles from the prior move to the posterior through the
  likelihood raised to rising powers, each step chosen to keep the weights' conditional effective sample size at
  `target`; systematic resampling below half; random-walk moves with the particles' covariance, scaled towards an
  acceptance of 0.25. The log marginal data density comes from the same run (`marginal_likelihood()`; the modified
  harmonic mean with `method="mhm"`). It needs no starting point and finds several modes where a Metropolis-Hastings
  chain stays in one. Particles move in fixed blocks with their own random streams, in other processes when a stage is
  long: the same draws either way. Checked: an AR(1) posterior and marginal density against the exact ones on a grid
  (0.08); both modes of a coefficient that enters squared; the New Keynesian posterior and density against
  Metropolis-Hastings and Laplace.

- **Forecasts that respect occasionally binding constraints** (`fit.forecast(span, scenario, occbin=True)`; the default
  for a model estimated with the OccBin filter; OccBin under Advanced in Model → Forecast from estimated model): OccBin
  from the OccBin-smoothed state at the end of the data (newer `data` filtered again with the OccBin filter), with the
  scenario's shock paths, anticipated unless all are named unanticipated; with `draws`, shocks drawn in each period as
  surprises, each draw solved by OccBin. `provenance.method["binding"]` says when each constraint binds. Holds and free
  shocks stay with linear forecasts. Checked: with an anticipated shock path the forecast is the nonlinear
  perfect-foresight solution of the model with its max (1e-8); a constraint that never binds gives the linear forecast;
  the floor holds in the forecast and every draw, where the linear forecast breaks it.

- **The OccBin filter and estimation with occasionally binding constraints** (`occbin_filter(model, data)`, an
  `OccBinFilter`; `model.estimate(..., occbin=True)`, also from templates and Dynare files; Model → OccBin filter, and
  OccBin under Advanced in Model → Estimate model): the Kalman filter and smoother of Dynare 6's piecewise approach
  (Giovannini, Pfeiffer and Ratto 2021). Each period uses the decision rule of the regimes expected from the filtered
  state, re-solved with the estimated shock until the regimes settle; where the guesses cycle (an observation near
  the bound), the regime under which the period is likelier is taken. The result has the smoothed and filtered
  variables, the smoothed shocks, the regimes used, the constraint checked on the smoothed path and the likelihood,
  which posterior-mode estimation and Metropolis-Hastings use. A series fixed at the bound and observed without
  error is allowed (the density of the others). Checked: a constraint that never binds gives the linear Kalman
  filter (1e-9); given its regimes, the likelihood and filtered states are statsmodels' time-varying Kalman filter
  (1e-9); on data simulated by OccBin and observed without error, the true states, binding periods and shocks.
  `occbin` keeps its results; its solver is now shared with the filter.

- **Fixed, `pymetrix.testing.check_project`:** on a busy machine a step can take long enough to count as expensive, and
  opening the project in Manual mode then defers it unless its result was saved, so the check found the result
  missing (seen as an intermittent failure of the nowcasting dialog test). It now computes deferred steps after
  reopening, as Compute does, before comparing.

- **TRAMO-SEATS with interventions and user regressors** (`TramoSeats(interventions="ls 2020Q2, ao 2008Q4",
  regressors="holidays, strike=irregular")`): outliers known in advance (additive, level shift, transitory change,
  seasonal), kept without testing; and series of the dataset as regressors (holidays, strikes, policy changes), each
  effect assigned to a component: calendar (the default, removed from the adjusted series with the seasonal),
  irregular, trend or seasonal. The adjusted series records the effects (`tramo_regression`), and a derived adjusted
  series recomputes when a regressor changes. Under Advanced, Regression, in the Seasonal adjustment dialog. Checked:
  the regression effects equal generalised least squares by hand given TRAMO's ARIMA parameters (1e-6); an effect in
  the irregular changes the adjusted series by exactly the effect; planted effects recovered.

- **Restricted VARs** (`VAR([...], lags=2).fit(data, method=Restricted(zeros={"pi": ["r"]}, block_exogenous=["oil"]))`,
  which was a placeholder for methods other than least squares and Bayes): coefficients restricted to zero, a whole
  variable's lags, one lag or a deterministic term, or every other variable's lags for block-exogenous ones; feasible
  GLS (SUR), iterated to maximum likelihood with `iterate=True`; standard errors, impulse responses and their
  bootstrap bands (each draw re-estimated under the restrictions) follow. The VAR dialog's Restrictions group.
  Checked against linearmodels' SUR (estimates and standard errors to 1e-10, one-step and iterated); with no
  restrictions the coefficients are least squares'.

- **Maximum likelihood for explicit-form equations** (`Equation("y ~ a + b*x^c", params=["a", "b", "c"],
  family=Logit()).fit(data, method=ML(start={...}))`, which was a placeholder): the right-hand side as the Logit,
  Probit or Poisson index; quasi-Newton with the analytic score, within any bounds; classic standard errors from the
  exact Hessian (with the index's second derivatives), white, OPG and clustered ones from the scores; `ML(start=)`.
  Checked: a linear index written out equals the linear-form fit (1e-8), and nonlinear indexes (a power in a logit, an
  identity-link Poisson) match statsmodels' GenericLikelihoodModel (estimates 1e-6, standard errors 1e-5).

- **Models solved for each entity of a panel** (`Model([...], over="country").solve(panel, span)`, which was a
  placeholder): each entity on its own time series, with the same parameters or its own (`entity_params`), one
  scenario or one per entity, draws with a seed per entity; a `PanelSolution` holds the panel of solutions and each
  entity's `Solution` (`solution("UK")`). The Solve dialog takes the entity axis under Advanced. Checked against each
  country's recursion by hand, with its own parameters and scenario.

- **A fluctuation test of the cointegrating eigenvalues** (`vecm.fluctuation_test(draws=199)`,
  `fluctuation_plot()`): Hansen and Johansen's statistic, the largest sqrt(T) (t/T) |xi(t) - xi(T)| over the
  recursions of xi = ln(lambda / (1 - lambda)) with the short run at the full-sample estimates, for each of the first
  rank eigenvalues and their sum, with p-values from a bootstrap of the fitted VECM (constant parameters). The
  asymptotic critical values (an absolute Brownian bridge's supremum) proved unreliable here: with the variance of the
  eigenvalue's influence function the test hardly ever rejected, and even with the true variance it rejected 12% of
  the time at 5%. The bootstrap version rejects 3% at 5% and 7% at 10% under constant parameters, and 54% and 69%
  after a mid-sample fall in adjustment (200 samples of 200 periods).

- **A command and function reference** (`docs/reference/reference.md`, with CSV tables), built from the code by
  `scripts/make_api_reference.py`: every dialog (menu, settings, the API call it records), every API call (signature,
  return type, the dialog that records it), every method, test, filter and solver, and the other public names. Each says
  whether it wraps a library function (which, and which library, from the adapter specs) or is PyMetrix's own code
  (with the library functions it uses), and a last table lists each statsmodels, SciPy, linearmodels, arch and
  scikit-learn function PyMetrix calls, with the PyMetrix code calling it.

- **Lag selection for panel VARs** (`VAR([...], lags="bic", max_lags=4, by="firm").select_order(panel)` or `.fit(panel)`,
  which was a placeholder): Andrews and Lu's MBIC, MAIC and MQIC from Hansen's J, with the J test and the overall
  coefficient of determination, every lag length estimated with the same instruments on the same rows, as Abrigo
  and Love's pvarsoc; Lutkepohl's criteria for `transform="within"`. The Panel VAR dialog chooses the lags under
  Advanced, and VAR lag selection takes a panel's entity axis. Checked: the criteria from each fit's J by their
  formulas (1e-10), CD by hand, and the true lags found in simulated VAR(1) and VAR(2) panels.

- **FAVARs, filled out:** the number of factors by Bai and Ng's ICp1, ICp2 or ICp3 (`favar(..., factors="icp2")`,
  `factor_criteria`), the VAR's lags by a criterion (`lags="bic"`); bands that bootstrap the whole two-step procedure
  (`fv.irf(series, 48, draws=500)`, as Bernanke, Boivin and Eliasz; `bootstrap="var"` holds the factors fixed);
  variance decompositions of panel series' common components (`fv.fevd`); a Factor-augmented VAR dialog; tabs for
  the factors, each series' R-squared and the factor criteria. `VAR(..., factors=)` now points to `favar`. Principal
  components come from the smaller cross-product's eigenvectors (equal to the SVD's to 1e-13, seven times faster
  here). Checked: Bai-Ng's criteria by hand, the lags as `select_order` on the factor block, the bootstrap's VAR as
  `VAR.fit`, the decomposition by hand.
- **Fixed, FAVARs:** bands with `draws` were the VAR's band ends mapped through the loadings, which is not a
  quantile and gave lower above upper for negatively loaded series; they are now each draw mapped, then quantiles.
  The purge failed with fewer slow series than factors; it now uses as many of their components as they have.

- **Residual correlograms for VARs and VECMs** (`var.residual_correlogram(12)`, also Bayesian VARs): each residual's
  correlation with each residual h periods earlier, with the ±2/sqrt(T) band and a count of those outside it, as a
  table (a column per pair) and a panel per pair (`plot()`); Residual correlogram tabs in their result windows.
  Checked against statsmodels' resid_acorr (1e-12).

- **Lag search for single equations** (`Equation("dly ~ dlx").select_lags(data, max_lags=8, of=None)`): lags 1 to p
  of the left-hand side as written (or of the variables in `of`, for distributed lags) added for p = 0 ... max_lags,
  every candidate fitted on the sample the largest allows by the equation's own method (least squares, or maximum
  likelihood with ARMA errors or GARCH), compared by AIC, BIC and Hannan-Quinn; `best`, `equation("bic")`. Lags the
  equation already has are not added again. Estimate → Time series → Equation lag search…. Checked against
  statsmodels' ar_select_order (criteria differences to 1e-8, the same lags chosen).

- **Recursive Johansen eigenvalues** (`vecm.recursive_eigenvalues(start=None, base="Z")`, Hansen and Johansen
  1999): the eigenvalues on samples ending each period from a third of the way in (or `start`), everything
  re-estimated (`"Z"`) or the short run held at the full-sample estimates (`"R"`); seasons, exogenous and restricted
  terms as in the fit. `recursive_eigenvalues_plot()` draws the first rank, also as the VECM's Recursive eigenvalues
  tab. Checked against R's urca on truncated samples (1e-9).

- **Roots plots and cointegrating relations:** VARs and VECMs have `eigenvalues` (the companion matrix's, complex)
  and `roots_plot()`, the roots against the unit circle (a VECM's levels VAR has K - rank on it), with Roots and Roots
  graph tabs; the roots table now gives the real and imaginary parts. VECMs have `relations()`, the cointegrating
  relations beta' y(t - 1) with any constant, trend or exogenous terms restricted to them, and `relations_plot()`, in
  Relations tabs. Checked against R's urca (1e-8) and statsmodels' VAR roots (1e-10).

- **A Correlogram tab on equations fitted to a time series:** the residuals' autocorrelations, partial
  autocorrelations and Q-statistics up to 20 lags (a quarter of the observations if fewer; standardised residuals and
  ARMA-adjusted degrees of freedom after ARMA errors), with a chart; with a GARCH variance, the squared residuals' too.
- **The Hannan-Quinn criterion** (`fit.stats["hq"]`, -2 log L + 2k ln ln n) among equations' statistics and in their
  summaries, beside AIC and BIC: least squares, maximum likelihood (logit, probit, counts, Tobit, Heckman), ARMA
  errors and GARCH. Checked against statsmodels ARIMA's hqic.

- **Historical decompositions of VECMs** (`vecm.identify(Cholesky([...])).historical_decomposition()`): the levels
  split into the identified shocks' contributions, through the levels VAR (permanent shocks keep contributing), and
  the baseline the VECM gives from its first observations and deterministic terms; the parts add up to the data.
  Estimate → Historical decomposition… and Next ▸ take VECMs too. Checked against each shock's contribution rebuilt in
  error-correction form from statsmodels' alpha, beta and gamma, in the five deterministic cases (1e-8).

- **Bootstrap bands for VECM impulse responses** (`vecm.irf(20, draws=500, alpha=0.05, seed=0)`, which was a
  placeholder): a residual bootstrap as in JMulTi and R's vars, each series rebuilt from the estimated VECM (its
  deterministic and exogenous terms in every case) and re-estimated with the same rank, lags and case; percentile
  bands. The Impulse responses dialog now draws them for VECMs too (its Draws setting, 500 by default); `irf()` in code
  still draws none unless asked. Checked against statsmodels' asymptotic standard errors of the levels-VAR
  coefficients (within 10%).

- **PyMetrix, as the app calls itself:** window titles, the start page, the file dialogs, the help window and its
  pages, the Immediate window, the plugin manager, the desktop shortcut and the codespace say PyMetrix. The package,
  `import pymetrix` and the commands keep their names.
- **An opening screen, at once:** `pymetrix-gui` now starts in a small launcher (`pymetrix_app`) that needs only Qt, so
  a screen with the name, version and copyright (the holder left blank until settled) appears within about a second,
  while pandas, SciPy and statsmodels load behind it; it says what is loading and gives way to the main window.
  **Help → About PyMetrix** shows the same. Shortcuts start the launcher (`python -m pymetrix_app`).
- **An icon, and its own taskbar entry:** the window, the taskbar and the desktop shortcuts show PyMetrix's icon (a
  rising line on the opening screen's blue), not Qt's or Python's. On Windows the app has its own taskbar entry
  instead of being grouped with Python.
- **Menus end every dialog entry with "…"**: commands and plugins still write `"Data/Set sample..."`, and the menus,
  Find anything and the help's command lists show `Set sample…`, as the app's own entries already did.
- **Secondary text follows the light or dark theme:** notes, counts and hints that were a fixed grey (hard to read on
  a dark theme) use the theme's own muted colour.

- **Historical decompositions of VARs** (`var.identify(Cholesky([...])).historical_decomposition()`, which was a
  placeholder): each variable over the estimation sample split into the contributions of the identified shocks and
  the baseline (deterministic terms and initial conditions), adding up to the data exactly; under any identification
  with as many shocks as variables (sign restrictions at the median-target member), and for Bayesian VARs at the
  posterior mean. A `Decomposition`, as models' shock decompositions: `contributions`, `baseline`, `shocks`,
  `table`, and `plot()` as stacked bars. In the app: Estimate → Historical decomposition…, and Next ▸ on a VAR.
  Checked against a companion-form recursion from statsmodels' estimates (1e-10).

- **Dynamic forecasts of equations with lags of the dependent variable and ARMA errors or GARCH variance**
  (`Equation("y ~ y[-1] + x", errors=ARMA(1, 1)).fit(data).forecast(data, span, dynamic=True)`, which was a
  placeholder): each forecast feeds the next period's lags, and the standard errors combine the equation's own
  lags with the ARMA weights and the GARCH variance path. Lags of a transformed left-hand side work the same way
  (`dlog(y) ~ dlog(y)[-1]`); other functions of the dependent variable (`y ~ d(y)[-1]`) are solved as a model, without
  standard errors. Checked against statsmodels' ARIMA(2, 0, 1) and arch's AR-GARCH at the same parameters, and against
  the equation solved as a model.
- **Fixed:** static forecasts of equations with ARMA errors or GARCH variance and a lagged dependent variable were all
  missing (the first estimation period's lags were not looked up). Stochastic simulation no longer drops draws
  whose Newton steps reach where an equation is undefined, such as the log of a negative level: the step is
  halved (a log equation over twelve periods lost a fifth of its draws).

- **Fixed:** seasonal ARIMA could stop short of the maximum likelihood. statsmodels' default optimiser (L-BFGS)
  declared convergence early on flat likelihoods, by an amount that depended on the CPU: with statsmodels 0.14 the
  airline model's MA(1) came out as -0.4135 on some machines, where R gives -0.4018. `SARIMA` now fits with BFGS,
  which reaches R's estimates on every CPU and version tried; `backend_options={"method": "lbfgs"}` restores the old
  optimiser. Estimates that were already at the maximum change only in the fourth decimal or beyond.

- **Renamed:** `Equation.require_target()` is now `require_dependent()`, the last name with `target` in it;
  the old name still works, with a DeprecationWarning.

- **Equations with ARMA errors or GARCH variance in models:** a fitted `Equation(..., errors=ARMA(p, q),
  variance=GARCH(...))` can be used in a `Model`. AR terms enter the equation's residual; MA terms through the
  equation's innovations, a variable of the model (`e_<equation>`, zero ahead), whose history comes from the fit and
  is continued from the data over any gap before the span. Solved, the model gives the equation's dynamic forecast.
  Stochastic simulation follows each draw's GARCH variance path; errors are correlated (or bootstrapped) in
  standardised units, and t errors are drawn through a Gaussian copula. An unfitted equation with such errors is
  refused. Checked: the model's solution equals the equation's dynamic forecast (1e-10), and the simulated
  variances its forecast variances (5%).

- **Renamed: the last `target` arguments and fields.** Each old keyword still works, with a DeprecationWarning, and
  saved projects (settings, calls and dialog steps) open and replay unchanged:
  - `backtest(..., variable=)`: the column name for a single-equation forecast.
  - `BMA(outcome, candidates, ...)`, and the Bayesian model averaging dialog's field.
  - `MaxShare(variable, ...)`.
  - `Dataset.write(path)` and `pymetrix.io.write(dataset, path)`.
  - `run_test(obj, test)`, `available_tests(obj)`, `Test.run(obj)` and `help_page(obj)`; `show_help(topic)` in notebooks.
  - The Correlogram and Run test dialogs' object field is now `source`, as in other dialogs.
  - Smaller helpers: `proxy_impact(..., normalise_on, ...)`, `pymetrix_name(name, variable)` and
    `pymetrix.testing.check_help(obj)`.
  - Results: the dependent variable is `dependent` on equations and their fits (`Equation`, `FittedEquation`,
    the Bayesian fit) and on ARDL, SARIMA, theta, STL, exponential smoothing, threshold and smooth-transition
    autoregressions, model averaging, scikit-learn learners and growth at risk; `ProxySVAR.normalise_on`. Reading
    `.target` still works, with a DeprecationWarning, and results cached in saved projects load.
  - Records: a recorded call's object is `Call.receiver`, a figure style call's name `StyleCall.kind`, and the
    variable a model equation determines `dependent`. Projects, result files and house styles saved with the old
    names open unchanged.

- **Bayesian equations in the Equation dialog:** method Bayes, with the family (Gaussian, logit, probit, Poisson) and
  the priors typed under Method settings (`x=Normal(0.5, 0.1); sigma=InvGamma1(1, 1)`), the draws and chains (seed,
  sampler and burn-in under Advanced). The recorded code is the full `Bayes(prior={...})`; `Bayes(prior="...")`
  takes the same text in code. A help topic on Bayesian estimation of an equation.

- **GMM on moment conditions written in Python** (`MomentGMM(moments, start={...}).fit(data)`): the function returns
  each row's moment contributions; one-step, two-step, iterated or continuously updated, robust or Newey-West
  weighting (optionally centred), bounds, Hansen's J, and the moments at the estimates (`FittedGMM`). Checked
  against statsmodels' generic GMM on a consumption Euler equation (estimates, standard errors and J to 1e-6), and
  least squares written as moments against OLS with White errors.

- **TRAMO-SEATS, set up where it runs:** the codespace now has Java 21 and fetches JDemetra+'s libraries when it is
  built, so TRAMO-SEATS works there (Debian's own Java, 17, is too old). The full test job installs Java 21, JPype and
  the libraries, so the TRAMO-SEATS tests run in CI instead of being skipped. `pymetrix.jdemetra.install()` waits and
  tries again when Maven Central turns requests away (429, or 5xx), and says which jar failed.
- **The app stops Java as it quits** (`pymetrix.jdemetra.shutdown()`), before Qt's windows are destroyed: on Windows
  CI, a process that had run TRAMO-SEATS and loaded Qt crashed as Qt was torn down, after every test had passed.
- **TRAMO-SEATS checked against Eurostat's R interface** (rjd3tramoseats, the same JDemetra+ code, so a check of
  pymetrix's bridge): a new workflow, `jdemetra-reference.yml`, runs `tests/fixtures/reference/make_rjd3tramoseats.R` on
  five of R's datasets with each predefined specification, then pymetrix on the same 35 cases, on every pull request and push to main: the same
  adjusted series (to 1e-8, relative), model, logs and outliers.

- **ARMA errors with GARCH variance** (`Equation("r ~ 1", errors=ARMA(1, 1), variance=GARCH(1, 1))`, which was a
  placeholder): conditional maximum likelihood, as fGarch and rugarch, with normal or t errors, GJR terms and subset
  lags; static and dynamic forecasts (multi-step variances from the GARCH path and the ARMA weights). Checked against
  the arch package with AR terms (log likelihood to 1e-6, forecasts to 1e-4) and R's fGarch with MA terms (within 0.2
  of a standard error), and the forecast variances against simulation.

- **Renamed:** the proxy SVAR's `target` argument is now `normalise_on`
  (`var.proxy_svar(data, "ff4", normalise_on="ff")`): the variable whose shock the instrument identifies, and which a
  `scale="unit"` shock moves by one on impact. The Proxy SVAR dialog's field is renamed too. `target=` still works,
  with a DeprecationWarning; scripts that use it record the new name, and saved projects with the old name open and
  replay unchanged.
  `Scenario`'s `target` is now `hold` too (`Scenario(hold={"i": 0.5}, free=["ei"])`: the variables held to a path,
  each by a free variable), and so is the Solve and Forecast from estimated model dialogs' field. `Scenario(target=...)`
  still works, with a DeprecationWarning, and saved projects open with the old names.
- **Renamed, in the finance plugin:** `optimize_portfolio`'s `target` is now `target_return` (the mean return per
  period for `objective="target_return"`), and so is the Portfolio dialog's field. `target=` still works, with a
  DeprecationWarning, and saved projects replay.
- **Extension API 1.4** (additive): `migration`, `call_migration` and `renamed_arguments` in `pymetrix.extension`,
  so a plugin can rename a dialog's fields or a call's arguments and keep saved projects and scripts working.

- **Plugins' report templates and added themes in the dialogs:** the report dialog's template and theme, and the
  figure options' theme, list the templates and themes pymetrix knows now (`report_templates()`, `themes()`): those
  plugins register and those added with `Theme.from_style` or `set_theme`, after the built-in ones. The empty choice
  still means the summary and graph, or the session's default; the recorded code is unchanged.

- **Forecasts with parameter uncertainty** (`post.forecast(span, draws=500)` on a Metropolis-Hastings posterior; in
  Model → Forecast from estimated model, choose the posterior): at posterior draws spread over the chains, the model
  is solved and its variables filtered from the data again, and one path of its shocks drawn (`shocks=False`:
  parameter uncertainty alone). The result is the forecast at the posterior mode with the draws, for fan charts and
  quantiles. Checked on an AR(1): each draw's forecast is rho^h y_T at that draw, exactly, and the one-step
  predictive mean and variance are E[rho] y_T and E[sd^2] + Var(rho y_T).

- **Stochastic simulation of models** (`model.solve(data, span, draws=1000, seed=1)`, which was a placeholder):
  - **Backward-looking models:** each draw adds errors to the fitted equations as add factors and solves the model
    again, nonlinear equations included, all draws at once period by period. Errors are normal (each equation's
    standard error, the residuals' correlations) or bootstrapped (whole periods of residuals). `shock_sd` sets an
    equation's size, or gives one to a calibrated equation; `coefficients=True` draws the coefficients too. Fixed
    variables and targets hold in every draw; draws that cannot be solved are dropped and counted.
  - **First-order solutions** (`solver=FirstOrder()`, `LinearSolution.solve(..., draws=, shock_sd=)`): shocks drawn
    in each period around the deterministic path, exactly, by the decision rules.
  - **Forecasts from an estimated model** (`fit.forecast(span, draws=1000)`, and a new dialog, Model → Forecast from
    estimated model): the estimated shocks drawn, with each draw's observed series through the measurement
    equations.
  - **Results:** the `Solution` keeps the deterministic path and gains the draws, with `quantiles()`, `mean()`,
    `sd()`, `bands()` and `fan()`, and Fan chart and Quantiles tabs. Model → Solve has the settings under
    Stochastic simulation.
  - **Checked** against the exact distributions (an AR(1)'s forecasts, a log random walk's lognormal quantiles, the
    one-step variance with coefficient uncertainty), statsmodels' VAR forecast MSE, and the theoretical moments of a
    first-order solution.

- **TRAMO-SEATS** (`TramoSeats()`, and in the Seasonal adjustment dialog): the Bank of Spain's method as Eurostat's
  JDemetra+ 3.9 computes it, run in Java through JPype (`pip install pymetrix[jdemetra]`; Java 21; the JDemetra+
  libraries, about 7 MB, fetched by `pymetrix.jdemetra.install()` and checked against recorded SHA-1s, or found in
  `JDPLUS_PATH`). JDemetra+'s predefined specifications RSA0 to RSAfull, changed by settings for logs, the ARIMA model,
  outliers (types, critical value), trading days (working days, six contrasts, or chosen by an F-test), Easter, and
  SEATS's approximation, algorithm and root boundaries. Adjusted series record the model, outliers and calendar effects
  TRAMO found. Checked against statsmodels (TRAMO's ARIMA, trading-day and leap-year estimates, to 2e-4 and 1e-5) and
  against x13as's SEATS given the same model (adjusted series to 2e-4, monthly and quarterly, logs and levels).

- **A research lab book, as a plugin** (`pymetrix-labbook`, in `packages/pymetrix-labbook`; first version):
  - **What it records:** installed, it keeps an append-only, hash-chained record of every session in the project:
    each step run, failed, cancelled, undone or removed, and each open and save.
  - **`pymetrix-labbook verify`** checks the chain, the save log's coverage, the steps against those recorded at
    the last save, and a replay against the results' recorded fingerprints. It lists what it could not check.
  - **`pymetrix-labbook show`** lists the entries.
  - **No data values:** entries hold code, names, versions and fingerprints, so a lab book can go to a reviewer
    without the data.
- **Extension API 1.3, for plugins that keep a record of the work** (the planned lab book,
  [docs/design/research-audit.md](docs/design/research-audit.md)):
  - **Session observers:** a plugin registers a `SessionObserver` in the new `observers` group. Every session, in
    scripts, notebooks, the app and the MCP server, then tells it each step run, failed, cancelled, undone or
    removed, and each project opened or about to be saved, with whether it happened during work, a recalculation or
    opening.
  - **Project attachments:** `session.attachments` holds a plugin's own files, saved in the project and reopened
    with it, and kept unchanged when the plugin is missing.
  - **A save log:** each project records every save, with the pymetrix version and the recording observers
    active, so work done without them shows.
- **Ready for PyPI, not published:** the package has PyPI metadata and its own page (`PYPI.md`), the source
  distribution holds the package and its licence only, and a release workflow (run by hand) publishes through
  TestPyPI to PyPI. Publishing waits for the decision on when pymetrix goes public.
- **The procedures' other settings in their dialogs**, on the Advanced tab: a condition on the rows for equations
  (`where`); bandwidth, leads and lags (and a quadratic trend) for cointegrating regressions; the TVP-VAR's prior scales
  and thinning; the proxy SVAR's block length, band level and seed; multi-start ML for structural VARs; for sign
  restrictions the rotations, tries, their own seed and narrative restrictions; forecast draws and seeds for Bayesian
  VARs and threshold models; the model confidence set's bootstrap; the event study's reference period, staggered DiD's
  window and seed, propensity weighting's seed, synthetic DiD's standard error, placebos and seed; other statsmodels
  arguments for seasonal ARIMA, theta and STL forecasting; local projections' band level and the smooth projection's
  penalty, order and folds; Chow-Lin's rho (fixed, or its range); the Kalman filter's start, presample, iterations,
  bounds, workers, seed and balanced growth for model estimation; Metropolis-Hastings' proposal scale, tuning and mode
  jumps; identification at other values; contributions on newer data; template shock sizes; equation labels, starting
  values, bounds and priors; per-entity sample windows; the panel axis for variation; state-space covariance and
  iterations; the density grid; occbin's horizon and iterations; growth-at-risk quantiles; the data check's outlier
  threshold and strict mode; IRIS's trend base; a report's date and figure width (and any result in a report); a
  figure's dates, theme, columns, shared scale, bar labels and house style. Each is passed only when changed.
- **Fixed:** the impulse-response and variance-decomposition dialogs' seed set only the bootstrap; the sign-restriction
  rotations always used seed 0. They now have their own seed. Model estimation with several starts was always seeded 1;
  the seed is now a setting (default 1).

- **The learners' settings in their dialogs:** random forests gain depth, split size, criterion, bootstrap, sample share and
  pruning; boosted trees their loss (absolute error, Huber, a quantile), leaf and split sizes, the share of regressors per
  split, early stopping and pruning; neural networks their activation, solver, learning rate, batch size, iterations and
  early stopping; nearest neighbours the distance's power. Each is passed to scikit-learn only when changed, so fits
  that leave them alone are as before. Checked against scikit-learn given the same arguments directly.

- **Every seasonal-adjustment setting in the dialog:** X-13 runs the `x13as` program directly on a specification pymetrix
  writes, so the dialog (and `X13(...)`) offers X-11's mode (multiplicative, additive, pseudo-additive, log-additive),
  seasonal and Henderson trend filters and sigma limits, SEATS instead of X-11, an ARIMA model or the automatic search's
  limits, outlier types and critical value, Easter effects, a forecast extension and any other specification text; the
  rarer ones on the Advanced tab. With the defaults the result is as before (statsmodels' specification). STL gains its
  low-pass filter, LOESS degrees, jumps and iterations; the classical decomposition one-sided averages and trend
  extrapolation. Checked against the program run on specifications written by hand, and statsmodels called directly.
- **Fixed:** an optional number left empty in a dialog or Jupyter form (STL's trend length, "empty = automatic") was sent
  as the spin box's minimum (3); it is now left empty.

- **A desktop shortcut:** `pymetrix-gui --shortcut` makes one to the app, on the desktop and in the Start menu on
  Windows (run by pythonw.exe, so no console window; the desktop Windows reports, a OneDrive desktop included), as a
  `.desktop` launcher on Linux and a `.command` file on macOS. It starts the Python it was made with.

- **Bayesian single equations** (`Equation(...).fit(data, method=Bayes(prior={"x": Normal(0.5, 0.1), "sigma":
  InvGamma1(1, 1)}))`, which was a placeholder): Gaussian, logit, probit and Poisson equations; Gibbs sampling where it is
  exact, random-walk Metropolis-Hastings otherwise; posterior summaries with HPD intervals, R-hat and effective sample
  sizes. `Bayes` gains `chains` and `burn`, and its `sampler` defaults to "auto" (NUTS was never built). Checked against
  exact posteriors (least squares and the t distribution; quadrature; two-parameter grids).
- **Fixed:** an `InvGamma1` prior with a mean of 1 or more was a near point mass (its degrees of freedom were solved as
  about 2e17); it now has the mean and standard deviation asked for. Priors with smaller means were right.

- **Monte Carlo experiments** (`MonteCarlo(dgp, estimator, reps=1000, truth={...}).run()`, which was a placeholder):
  one random stream per replication, so results do not depend on `workers` (replications run in other processes when
  the functions can be sent there); moments, bias, RMSE and rejection rates; failed replications counted and kept.

- **Maximum-likelihood factor analysis** (`FactorModel(variables, factors, rotation="varimax")`, which was a
  placeholder): loadings, uniquenesses (Heywood cases flagged), varimax and promax rotations with the factors'
  correlations, regression and Bartlett scores, and the test that the number of factors is enough. Matches R's
  factanal (to 1e-8 on mroz with two factors).

- **The independent normal-Wishart prior for Bayesian VARs** (`Bayes(prior=NormalWishart(tightness=0.2,
  cross_tightness=0.5))`; Independent prior in the VAR dialog): other variables' lags shrunk harder than a variable's
  own, sampled by Gibbs. Responses, forecasts and conditional forecasts work as for the conjugate prior. Checked
  against an AR(1)'s exact posterior (by quadrature) and a two-variable VAR's closed-form posterior given Sigma.

- **Panel unit roots and cointegration:** Breitung's test (`data.test("breitung", "y")`; `robust=True` for Breitung and
  Das's version under a common factor); CIPS on unbalanced panels (as R's plm computes it, with the null simulated for the
  same missing periods); and panel cointegration tests: Pedroni's seven statistics (`"pedroni"`, variables as
  `"y, x1, x2"`), Kao's (`"kao"`) and Westerlund's error-correction tests Gt, Ga, Pt and Pa (`"westerlund"`). Checks:
  CIPS against plm's `cipstest` (balanced and unbalanced, to 1e-9); Breitung written out by hand and its null
  distribution simulated; Pedroni's simulated moments against his Table 2; Kao's and Westerlund's regressions against
  statsmodels; every test's size and power in repeated samples.

- **3-D charts, contours, violins and hexagonal bins.** New figure layers, each one matplotlib call: `Surface`
  (`plot_surface` with a colour bar, or `plot_wireframe`), `Line3d` and `Scatter3d` on 3-D panels (a panel's
  `projection="3d"`, set by its layers), with dates on any axis labelled as periods; `Contour` (`contourf` or
  `contour`, `levels`, `clabel`, a colour bar); `Violin` (`violinplot`) and `Hexbin` (`hexbin`). A table over a
  grid is drawn by `surface_figure(values, kind="surface" | "wireframe" | "contourf" | "contour")`; `data.plot`
  takes `kind="violin"`, `"hexbin"` (`bins`: hexagons across) and `"surface"` (series side by side by date, e.g. a
  yield curve over time), as does **Plot series**. `fig.view_init(elev=, azim=)` turns a 3-D panel, recorded as a
  style call; `set(zlim=...)`, `ticks(axis="z")` and `line(...)` on 3-D lines work too. All save in projects and
  saved results (periods as values too), and `matplotlib_code()` writes each. In results: a volatility surface's
  **Surface** tab (`FittedVolSurface.plot_surface`, `grid`; by strike or log moneyness) and a TVP-VAR's
  **Responses over time** (`irf_surface`, `irf_over_time`, `irf_paths`: median responses at every date). In the
  app, clicking a 3-D panel to place a note says notes go on flat panels; the hover readout reads 3-D panes.
  Checks: surface faces against the mean of each cell's corners, wireframe rows against the table, contour lines on
  their circles, filled levels against MaxNLocator, violin outlines against SciPy's Scott-bandwidth KDE, hexagon
  counts against nearest-centre assignment, the standalone scripts drawing the same artists; TVP-VAR paths against
  `irf` at each date, the vol surface against Hagan's SABR formula.
- **Fixed:** a scatter plot or 2-D histogram whose series had whole-number labels got whole-number x ticks.

- **Quantile VARs, spatial models and the full VECH:** recursive quantile VARs with quantile impulse responses
  (`QuantileVAR`, Chavleishvili and Manganelli; quantile regressions as linear programmes); spatial weights
  (`knn_weights`), Moran's I and Anselin's LM tests (`spatial_diagnostics`) and the spatial lag and error models by
  maximum likelihood (`spatial_regression`); and the full VECH in the finance plugin (`mgarch(..., model="vech")`).
  Checks: each quantile equation against statsmodels' QuantReg, the median system near the OLS VAR, a location-scale
  model's quantile responses; spatial estimates, standard errors, log likelihoods, Moran's I and all four LM tests
  against spreg (to 1e-6 or better), the weights against libpysal; the full VECH's likelihood by a loop and no lower
  than the diagonal VECH it nests.

- **Spectra and long memory:** the periodogram and Daniell-smoothed spectrum (`periodogram`, `spectrum`), the
  cross-spectrum with coherence, phase and gain (`cross_spectrum`), the GPH and local Whittle estimators of d (`gph`,
  `local_whittle`) and ARFIMA by conditional sum of squares (`arfima`). Checks: the periodogram against scipy, the
  variance recovered, an AR(1)'s spectrum, coherence and gain for a noisy multiple, GPH by hand, the local Whittle
  objective minimised, d recovered from a simulated fractional process by all three, ARFIMA on an AR(1) finding no
  long memory.

- **Larger and switching VARs:** a Bayesian VAR with stochastic volatility (`BVARSV`, Gibbs sampling with a Minnesota
  prior), factor-augmented VARs (`favar`, Bernanke, Boivin and Eliasz's two-step method, with their slow-variable
  purge; responses of any panel series), and Markov-switching VARs (`MSVAR`, switching intercepts, variances or
  everything, by EM with an exact-likelihood polish). Checks: the BVAR-SV coefficient step equal to SUR least squares
  and its covariance to the SUR formula, a volatility break recovered; the FAVAR's factors spanning the principal
  components, loadings and responses by hand, the purge leaving nothing to the observed variable; a one-equation
  MS-VAR equal to statsmodels' MarkovRegression (likelihood to 1e-6), a simulated VAR's regimes recovered.

- **More SVAR identification:** the max-share shock (`var.identify(MaxShare("tfp", horizon=40))`; with
  `zero_impact=True` a Barsky-Sims news shock), narrative sign restrictions (`SignRestrictions(...,
  narrative_signs=..., narrative_major=...)`, Antolín-Díaz and Rubio-Ramírez, with their importance weights), and
  identification through heteroskedasticity (`var.heteroskedasticity_svar(["1984Q1"])`, Rigobon). Checks: max share at
  horizon 0 equal to Cholesky with the target first, no rotation explaining more, its share equal to the FEVD's; the
  news shock's zero impact; every narrative rotation satisfying the narrative by hand and drawn from the sign set; both
  regimes' covariances reproduced exactly and a simulated impact matrix recovered.

- **Cointegrating regressions and heterogeneous panels:** FMOLS, CCR and DOLS (`cointegrating_regression`, Estimate →
  VARs and local projections → Cointegrating regression…), the Gregory-Hansen test with a break (`gregory_hansen`),
  and for panels the mean group (`mean_group`), common correlated effects (`cce`, mean group or pooled) and pooled
  mean group (`pooled_mean_group`, with a Hausman test against MG). Checks: the long-run covariance and all three
  estimators (with DOLS's lead and lag choice) against arch to rounding; Gregory-Hansen by statsmodels' ADF at its
  break and its simulated critical values against the published table; MG by per-unit OLS, CCE by hand and near the
  truth where MG is biased, standard errors against their spread; PMG's likelihood by hand, equal to one unit's own
  ARDL long run, and its Hausman test's size.

- **Autoregressive conditional hazard** (`ach`, Hamilton and Jorda 2002): the probability of an event each period as
  the inverse of an ACD of the durations between events. Checks: its likelihood by a loop over periods, no duration
  dependence found in independent events, simulated parameters recovered.

- **Synthetic difference-in-differences** (`synthetic_did`, Estimate → Treatment effects → Synthetic DiD…): unit and
  time weights (Arkhangelsky, Athey, Hirshberg, Imbens and Wager 2021), with DiD and the synthetic control beside it,
  jackknife or placebo standard errors. **Diffusions by exact maximum likelihood** (`diffusion`: Vasicek, CIR, GBM).
  Checks: the estimate equal to weighted two-way fixed effects (statsmodels WLS), DiD by hand, the unit weights
  against an independent Frank-Wolfe solution, DiD biased and SDID right in a factor model; Vasicek equal to the mapped
  AR(1) least squares, CIR's likelihood by scipy's noncentral chi-squared, GBM's closed forms and their standard
  errors against the spread over simulated samples.

- **The rest of the Martin et al. list:** threshold VARs (`threshold_var`, with Tsay's bootstrapped sup-LR test),
  bilinear models (`bilinear`), VARMA by conditional maximum likelihood (`varma`), BHHH (`ML(optimizer="bhhh")`) and
  outer-product-of-gradients standard errors (`ML(cov="opg")`), and in the finance plugin dynamic equicorrelation and
  the diagonal VECH (`mgarch(..., model="deco" | "diagonal_vech")`). Checks: the threshold VAR's regimes and its
  brute-force threshold by hand, the bootstrap test rejecting a threshold model but not a linear VAR; the bilinear
  residual recursion by a loop; VARMA(p, 0) equal to the VAR and VARMA(1, 1) near statsmodels' VARMAX; BHHH reaching
  Newton's estimates and OPG errors by hand; DECO with two series equal to DCC and its closed-form likelihood against
  numpy; the diagonal VECH's likelihood by a loop and no lower than the scalar BEKK it nests.

- **Unit roots and regression details:** Ng and Perron's M tests (`data.test("ng_perron", ...)`: MZa, MZt, MSB, MPT),
  Elliott, Rothenberg and Stock's point-optimal test (`"ers_point_optimal"`), both on GLS-detrended data with the
  modified AIC, and Perron's test with a break at a known date (`"perron_break"`, models A, B, C, simulated p-values);
  AR(1) errors by **Cochrane-Orcutt** and **Prais-Winsten**, **multiplicative heteroskedasticity** (Harvey), the
  **stochastic frontier** (normal-half-normal, production or cost, with JLMS inefficiencies), as methods for
  `Equation.fit`; and the non-nested **J** and **Cox** tests (`j_test`, `cox_test`). Checks: the GLS detrending through
  arch's DF-GLS, the M statistics by formula, their size and power, Perron's tables, Cochrane-Orcutt against
  statsmodels' GLSAR, Prais-Winsten against GLS, the likelihoods maximised independently, J and Cox against
  statsmodels.
- **Nonparametric estimation:** kernel densities (`kde`; Silverman, Scott or cross-validated bandwidths), kernel
  regression (`kernel_regression`; Nadaraya-Watson or local linear, several regressors, cross-validated bandwidths),
  Robinson's partially linear model (`partially_linear`), nonparametric autoregression, and the semiparametric GARCH
  of Engle and Gonzalez-Rivera (`semiparametric_garch`, bootstrap standard errors); Estimate → Nonparametric in the app.
  Checks against statsmodels' KDEUnivariate, KDEMultivariate and KernelReg (to rounding), by hand, and in repeated
  samples.
- **Counts and durations:** INAR(1) (`inar`), the Poisson autoregression with feedback (`poisson_autoregression`), the
  ACD model with exponential or Weibull errors (`acd`); the dynamic probit is a probit with a lagged outcome. Checks:
  transition probabilities by explicit summation, likelihoods by loops, the exponential ACD as twice the Gaussian
  GARCH quasi-likelihood on square-root durations (near arch), simulated parameters recovered.
- **More nonlinear and VAR tools:** generalised impulse responses (`var.girf()`, Pesaran-Shin), GARCH-in-mean
  (`garch_in_mean`), and Lee, White and Granger's neural-network test (`fit.test("neural_network")`). Checks: each
  generalised response equal to the Cholesky response with that variable first, GARCH-in-mean without its in-mean term
  equal to arch's GARCH, the neural-network F by hand with its size and power.

- **Structural identification:** SVARs by restrictions on A and B (`var.identify(AB(A=..., B=...))`, Estimate →
  Structural VAR (A-B)…), estimated by maximum likelihood with standard errors and the over-identification LR test
  (`var.structural()`), and with zeros of the long-run effects combined with zeros on impact (`AB(B=..., long_run=...)`);
  **FIML** for simultaneous systems (`System(...).fit(data, method=FIML())`, identities included); and tests on a
  VECM's cointegrating vectors (`vecm.test_beta(H)`) and of **weak exogeneity** (`vecm.test_weak_exogeneity([...])`).
  Checks: recursive A-B and B models equal to Cholesky, long-run restrictions equal to Blanchard-Quah, an
  over-identified model against statsmodels' SVAR, B's standard errors against b / sqrt(2T), the LR test's size;
  FIML equal to 2SLS when exactly identified, to LIML (linearmodels) beside the reduced form and to iterated SUR without
  endogenous regressors; the VECM's reduced-rank regression equal to statsmodels' in all five cases, the beta test
  against least squares with the restricted beta, weak exogeneity against a conditional regression by hand, and both
  tests' size.
- **Fixed:** the Proxy SVAR dialog failed: it named a recorded call that does not exist, and a target variable clashed
  with the call builder's own `target`. A contract test now checks every call a dialog names.

- **GMM flavours:** the continuously updated estimator (`GMM(..., steps="cue")`, Hansen, Heaton and Yaron); the
  **C test** (`c_test`, difference-in-Sargan) that some instruments are valid; the weak-instrument-robust
  **Anderson-Rubin** test and confidence set (`anderson_rubin`, `anderson_rubin_set`) and **Stock-Wright S test**
  (`stock_wright`); and **classical minimum distance** (`minimum_distance`). Checks: CUE with homoskedastic S equal to
  LIML (linearmodels), the C test by hand and near linearmodels' `c_stat`, an invalid instrument found, the
  Anderson-Rubin F by hand with its 5% size kept under weak instruments where the t test over-rejects, Stock-Wright as
  the CUE objective by hand, and minimum distance equal to GLS in the linear case.

- **Estimation by simulation** (`indirect_inference`, `simulated_moments`, `efficient_method_of_moments`): for models
  that can be simulated but whose likelihood cannot be written down, the parameters whose simulated data match the
  real data's auxiliary estimates, moments or auxiliary score, with common random numbers, sandwich standard errors
  inflated by (1 + 1/S) and the J test; continuous-time models through their discretisation. Checks: an MA(1) by
  indirect inference and EMM near exact maximum likelihood (statsmodels), geometric Brownian motion equal to its
  closed-form estimates, a normal's mean and standard deviation by simulated moments, and the standard errors against
  the spread of estimates over 40 simulated samples.

- **TVP-VARs with stochastic volatility** (`TVPVAR`, Estimate → TVP-VAR with stochastic volatility…): Primiceri's
  model by Gibbs sampling in Del Negro and Primiceri's corrected order, forward-filtering backward-sampling paths and
  Kim, Shephard and Chib's mixture for the volatilities, priors from a training sample; volatility paths,
  coefficient paths and responses at any date. Checks: the mixture against the exact density, the sampler against
  the Kalman smoother, a simulated volatility break recovered.

- **Smooth local projections** (`LocalProjection(...).fit_smooth(data)`; Smooth in the Local projection dialog):
  Barnichon and Brownlees's penalised B-spline response, all horizons together, the penalty chosen by blocked
  cross-validation, Newey-West errors. Checks: with no penalty exactly the ordinary local projection, a large penalty
  giving a straight line (or a constant), errors by hand, and responses nearer the truth on average.
- **Covariates in staggered DiD** (`staggered_did(..., covariates=["x"], estimator="dr")`): conditional parallel
  trends by outcome regression, inverse probability weighting or the doubly robust estimator (Sant'Anna and Zhao
  2020). Checks: an uninformative covariate reproduces the unconditional estimate exactly, outcome regression by hand,
  and the true effect recovered where trends depend on the covariate and the unconditional estimate is biased.

- **Staggered difference-in-differences** (`staggered_did`, Estimate → Staggered DiD…): Callaway and Sant'Anna's
  group-time effects against never-treated or not-yet-treated units, aggregated by event time, cohort and overall
  with a bootstrap over units, or Sun and Abraham's interaction-weighted event study; and the **Goodman-Bacon
  decomposition** (`bacon_decomposition`, Estimate → Bacon decomposition…) of the two-way fixed effects estimate.
  Checks: ATT(g, t) by hand, Sun-Abraham equal to Callaway-Sant'Anna, the decomposition summing exactly to the
  two-way estimate (itself checked against linearmodels), and growing effects recovered where two-way fixed effects
  understates them.

- **Proxy SVARs** (`var.proxy_svar(data, "ff4", target="ff")`, Estimate → Proxy SVAR…): one shock of a fitted VAR
  identified by an external instrument (Stock and Watson; Mertens and Ravn), as a one-standard-deviation or unit
  shock, with moving-block bootstrap bands (Jentsch and Lunsford) and the first-stage F. Checks: the impact by hand,
  a simulated non-recursive SVAR's column recovered, and the identity with LP-IV at horizon 0.

- **Smooth-transition autoregressions** (`SmoothTransitionAR`, Estimate → Smooth-transition autoregression…):
  logistic (LSTAR) and exponential (ESTAR) transitions in a lag of the series, by least squares concentrated on the
  transition's speed and centre, with Gauss-Newton standard errors, simulated forecasts and Teräsvirta's test.
  Checks: known parameters recovered, the very-fast-transition limit equal to the threshold AR, the covariance against
  the Hessian.
- **LP-IV:** `LocalProjection(..., instruments=["surprise"])` estimates each horizon by two-stage least squares, the
  shock instrumented externally (Stock and Watson 2018), with the same HAC or clustered errors and each horizon's
  first-stage F; the dialog has the field. Checks: the shock as its own instrument equals least squares, each
  horizon against linearmodels' IV2SLS, the true responses recovered where least squares is biased.
- **Growth at risk** (`growth_at_risk`, Estimate → Growth at risk…): quantile local projections of future growth on
  today's conditions, rearranged so quantiles never cross, and Azzalini-Capitanio skewed t distributions matched to
  each period's quantiles, giving growth at risk, expected shortfall and the predictive density (Adrian,
  Boyarchenko and Giannone 2019). Checks: the skewed t against Student's t, the skew normal and numerical
  integration, parameters recovered from quantiles, the regressions against statsmodels' QuantReg.

- **Panel VARs** (`VAR(..., by="firm").fit(panel)`, Estimate → Panel VAR…): GMM on forward orthogonal deviations
  with the lags' levels as instruments (Love and Zicchino; Abrigo and Love's pvar), two-step with Hansen's J when
  over-identified, or least squares on demeaned data; standard errors clustered by entity; Granger tests, impulse
  responses with bands from coefficient draws, and variance decompositions. Checks: the within estimator against
  linearmodels' PanelOLS, the GMM estimate against linearmodels' IV2SLS on hand-transformed data, the transform by its
  formula, and known coefficients recovered.

- **More outside checks for the finance plugin:** Black-Litterman against He and Litterman's (1999) published
  seven-country example, the CDS bootstrap against QuantLib's hazard-rate bootstrap, and the copula densities against
  statsmodels' copulas (`test_finance_outside.py`); [docs/validation.md](docs/validation.md) updated.

- **The plugins' public surface:** `pymetrix.extension` now offers, under stable public names, everything a plugin
  needs from pymetrix's inside (registration, recorded calls, dialogs, views, progress, help, report templates,
  example datasets, numerical helpers), and `pymetrix.extension.STABLE` names the modules a plugin may import from
  besides. The finance plugin now uses only these, and a test keeps it so.
- **A plugin template:** `pymetrix-new-plugin pymetrix-myname` (or `pymetrix.plugin_template.new_plugin`) writes a
  working plugin laid out as the finance plugin is, with its entry points, a call, a result with views, a dialog,
  help, tests, a tutorial run as a test and a validation table; a test makes one and runs its tests in a fresh process.
- **Fixed:** the finance plugin reported pymetrix's version as its own.
- **Fixed: Cancel in the status bar could be lost** when pressed before the progress bar had appeared (it
  appears after 0.4 s): the step then ran on. It now stops the running step either way. This also fixes a test
  that hung intermittently.
- **The finance plugin is its own package, `pymetrix-finance`** (in `packages/pymetrix-finance`, with its own
  version, README, tests, tutorial and dataset script), installed with `pip install pymetrix[finance]` or from its
  folder. It loads through entry points like any plugin. `from pymetrix import value_at_risk` (and the other 39
  finance names) still works when it is installed; the canonical import is `from pymetrix_finance import ...`.
  Recorded projects replay unchanged (their steps are by call ID); without the plugin, their finance steps are kept
  as missing steps, as for any plugin.
- **Extension API 1.2** also adds **example datasets** from plugins (`register("datasets", ExampleDataset(...))`):
  `Dataset.example("french")` finds the finance plugin's six datasets, which moved with it.

- **Validation of the finance plugin** documented: [docs/validation.md](docs/validation.md) lists what each finance
  method is checked against (arch, QuantLib, statsmodels, Hull's examples, closed forms, simulation) and how closely,
  and which finance pieces have no outside reference yet.
- **Volatility surfaces** in the finance plugin (`vol_surface`, Finance → Volatility surface…): SVI (with butterfly
  and calendar arbitrage checks) and SABR smiles for each expiry, and the Heston model for the whole surface, priced
  by Lewis's integral of the characteristic function; `heston_price`. Checks: Heston prices against QuantLib's
  analytic engine and the Black-Scholes limit, SABR against QuantLib's `sabrVolatility`, SVI's butterfly function
  against the density from call prices, each model recovering the parameters of its own quotes, and the arbitrage
  checks catching calendar arbitrage. QuantLib is a test oracle only, not a dependency.

- **Extension API 1.2** (additive): plugins add report templates (`register("report_templates", ReportTemplate(...))`),
  which `report_templates()` and `Report.from_template` find beside the built-in ones.
- **The finance plugin, finished off:** a `finance_summary` report template; the Finance workspace's toolbar has
  Returns, Performance, Value at risk, Portfolio, Strategy backtest and Yield curve; a help overview, "Finance: which
  tool for which question"; and the tutorial as a notebook (`packages/pymetrix-finance/docs/tutorial.ipynb`, made from the page by
  `scripts/make_tutorial_notebook.py` and checked against it).
- **Fixed:** the value-at-risk graph failed to draw (saving a report, exporting the figure): a scatter of dated points
  now draws on the dated axis. A test now draws every finance result's figures.

- **Credit risk** in the finance plugin: `merton` (Finance → Merton distance to default…) backs out asset values and
  volatility from equity by the KMV iteration and gives distances to default and default probabilities by period;
  `merton_point` does one firm at one date; `cds_curve` (Finance → CDS curve…) bootstraps piecewise-constant default
  intensities from CDS spreads with quarterly premiums and accrual. Checks: Merton's equations round-tripped through
  Black-Scholes, a simulated firm's assets and volatility recovered, every CDS repriced at zero, and the credit
  triangle exact on a flat curve.

- **Copulas** in the finance plugin (`copula`, Finance → Copula…): Gaussian and t for any number of series, Clayton
  and Gumbel for two, on the ranks of the returns or of GARCH(1,1) standardised residuals; tail dependence, draws, and
  a portfolio's VaR and ES by simulation through empirical or normal margins. Checks: densities integrating to one
  and matching scipy's, parameters recovered from simulated copulas, the samplers' Kendall's tau, the t's tail
  dependence by simulation, and the Gaussian copula giving the closed-form normal VaR.

- **Fat tails and asymmetry in the finance plugin's GARCH:** `value_at_risk(method="garch" or "fhs", dist="t",
  asymmetric=True)` uses Student-t errors and the GJR form (the Value at risk dialog has both); `mgarch(model="adcc")`
  is Cappiello, Engle and Sheppard's asymmetric DCC, and `asymmetric=True` gives the correlation models GJR
  volatilities. Checks: the GJR-t fit and its VaR against the arch package, the variance update by hand, the
  standardised t's VaR and ES by simulation, asymmetric DCC nesting DCC, its stationarity bound, and its asymmetry
  recovered from a simulated process. The tutorial now shows that on monthly market returns t-GJR GARCH cuts the
  violations but still fails at 99%, while Cornish-Fisher passes.

- **Portfolio strategy backtests** in the finance plugin (`backtest_strategy`, Finance → Strategy backtest…): equal
  weight, inverse volatility, minimum variance, maximum Sharpe and risk parity, rebalanced every k periods from the
  window before, with drifting weights, turnover and proportional costs; `risk_parity_weights` (Spinu's convex
  problem) and `black_litterman`; `optimize_portfolio(mu=...)` takes given means. Checks: buy-and-hold and costs by
  hand, no look-ahead against the public optimiser, equal risk shares, and Black-Litterman's two forms agreeing.
- **Bonds and the dynamic Nelson-Siegel model** in the finance plugin: a fitted yield curve's `forwards`,
  `discount`, `bond` (price, yield, duration, convexity, Fisher-Weil duration) and `par_coupon`; and
  `dynamic_nelson_siegel` (Finance → Dynamic Nelson-Siegel…), estimated in one step by maximum likelihood with the
  Kalman filter. Checks: forwards averaging to yields, par bonds at 100, durations against finite differences, the
  likelihood against statsmodels' Kalman filter with missing yields, simulated parameters recovered.
- **Fixed:** maximum-Sharpe portfolios no longer fail when the optimiser stops at a solution for numerical precision;
  the Sharpe ratio's gradient is now exact.

- **Realised volatility and HAR** in the finance plugin (Finance → Realised volatility…, HAR model…):
  `realized_measures` turns intraday returns into daily realised variance, bipower variation, tripower quarticity,
  the Barndorff-Nielsen-Shephard jump test and annualised volatility; `har` fits Corsi's HAR (levels or logs) with
  Newey-West errors, forecasts and a one-day VaR. Checks: each measure against its formula, the measures against a
  simulated diffusion's known variance, the jump test's size and power, the HAR against least squares.
- **Finance example datasets:** `french` (Fama-French factors and portfolios, 1949-2017, real), `treasury_yields`
  (US Treasury constant-maturity yields from FRED, 1982-2026, real), and simulated `yield_curves`, `option_chain`,
  `intraday_returns` and `event_returns` with their true values stated.
- **A finance tutorial** ([docs/finance-tutorial.md](packages/pymetrix-finance/docs/tutorial.md)) from returns to options on those
  datasets; a test runs it as written.
- Portfolio weights the optimiser leaves below 1e-10 are now exactly zero.

- **Risk contributions** in the finance plugin (`risk_contributions`, Finance → Risk contributions…): each asset's
  marginal and component VaR and ES, normal (sample, given or multivariate GARCH covariance) or historical, with
  components that add up to the portfolio's VaR and ES. Checks: Euler's additivity, the marginal values against
  finite differences, and the GARCH case against its own portfolio VaR.
- **Event studies of returns** in the finance plugin (`abnormal_returns`, Finance → Event study of returns…): abnormal returns
  around events from the market model, a factor model or the mean return; AAR and CAAR with a band; the
  cross-sectional, Patell, Boehmer-Musumeci-Poulsen and Corrado rank tests. Checks: the market model against
  numpy, Patell's standardisation against its textbook formula, a known effect recovered, and each test's size near
  5% by simulation.

- **Options** in the finance plugin (Finance → Option price…, Implied volatility…):
  - `option_price`: Black-Scholes-Merton prices and Greeks for European options, and a Cox-Ross-Rubinstein tree
    for American ones (delta, gamma and theta from the tree's nodes, vega and rho by re-pricing);
  - `implied_volatility` of a dataset of quotes (calls, puts or both), with the smile by strike and expiry and the
    volatility surface;
  - checks: Hull's worked examples (including the five-step American put, 4.49), put-call parity, the tree
    converging to Black-Scholes, the Greeks against finite differences, and implied volatility recovering the
    volatility that made each price.
- **Yield curves** in the finance plugin (Finance → Yield curve…): `yield_curve` fits Nelson-Siegel or Svensson
  level, slope and curvature period by period (Diebold-Li), with the decay given or estimated over the sample, and
  forecasts the curve from an AR(1) for each factor. Checks: known factors and decays recovered exactly from
  noise-free curves, the loadings' limits, Svensson nesting Nelson-Siegel, and the AR(1)s against statsmodels.

- **Returns and performance** in the finance plugin (Finance → Returns…, Performance…):
  - `returns(data, prices, kind, periods)` adds log or simple returns from prices;
  - `performance(data, series, rf, benchmark)` gives annual return and volatility, the Sharpe ratio with Lo's
    standard error, the Sortino and Calmar ratios, maximum drawdown, hit rate, skewness and kurtosis, and, against a
    benchmark, alpha, beta, tracking error and the information ratio, with the growth of 1 and drawdowns drawn;
  - checks: every measure from its definition by hand, the drawdown by a plain loop.
- **Factor models and portfolios** in the finance plugin (Finance → Factor model…, Portfolio…):
  - `factor_model(data, assets, factors, rf)`: CAPM or Fama-French regressions with Newey-West errors, the
    Gibbons-Ross-Shanken test that every alpha is zero, and rolling betas;
  - `optimize_portfolio(data, assets, objective)`: minimum variance, maximum Sharpe ratio or a target return, long
    only or within bounds, from the sample covariance or a multivariate GARCH's forecast, with the efficient
    frontier;
  - checks: GRS against alpha's squared t statistic (one asset) and the maximum-Sharpe-ratio identity (several);
    weights against their closed forms, and long-only weights against a grid search.

- **Multivariate GARCH** in the finance plugin (`mgarch`, Finance → Multivariate GARCH…):
  - models: CCC, DCC (Engle 2002), and scalar and diagonal BEKK with variance targeting;
  - results: conditional covariances, correlations and volatilities, forecasts h periods ahead, and a portfolio's
    next-period VaR and ES from the forecast covariance;
  - checks: simulated DCC and BEKK parameters recovered, the DCC likelihood against a plain loop, DCC with no
    dynamics equal to CCC, and forecasts tending to their long-run values.

- **Unit-root and cointegration tests go through the statsmodels adapter** (ADF, KPSS, Engle-Granger, Fisher ADF,
  Johansen), and so does VECM lag selection: their provenance records the arguments statsmodels was given and its
  warnings (KPSS's p-value at the edge of its table). The single-series and Fisher tests take `backend_options` for
  other statsmodels arguments. Johansen results and VECM lag selections now carry provenance, with the rows the
  lagged differences take as presample.
- **Seasonally adjusted series record the statsmodels call that made them** (STL, classical decomposition or
  X-13): in their variables' `extra`, `backend` (library, version and function), `backend_options` (its arguments)
  and any `backend_warnings`, beside X-13's own notes.
- **Dynamic factor nowcasts go through the statsmodels adapter,** and take `backend_options`. **Fixed:** a model
  `update`d with newer figures kept the original fit's provenance; it now records the newer data's sample and
  fingerprint, and that its parameters come from the earlier fit.
- **arch's tests go through the arch adapter:** Phillips-Perron, Zivot-Andrews, DF-GLS, variance ratio and
  Phillips-Ouliaris record arch's arguments and warnings in their provenance and take `backend_options`. `spa`
  results now carry provenance (the losses, settings, seed and arch's arguments), and the model confidence set and
  StepM tables say which arch computed them.
- **Backtests record how their forecasts were made:** the model and method re-estimated, the library and its
  options, the re-estimates' warnings and messages (with the origins where they arose), whether every one converged,
  the forecasts not yet scored (no outcome), and which data were asked for, at each origin too. A forecast
  combination names each member's backend. `nobs` is now the forecasts scored, and `dropped` those still to come.
- **Fixed: real-time backtests of an equation with a lag of its target** failed whenever each vintage ended at its
  origin (the usual real-time case): the empty static forecast past the data's end was compared with the dynamic one.
- **An example plugin for PSETS:** `examples/plugins/pymetrix-psets`, a sketch of a `psets://` reader over PSETS's
  plug-in API, with metadata, vintages, provenance and known publisher issues; `docs/design/plugins.md` explains it.
- **The finance plugin** (`pymetrix-finance`, bundled, built on the extension API alone, with a Finance menu and
  workspace), first piece: **value at risk and expected shortfall** (`value_at_risk`, Finance → Value at risk…).
  - **Methods:** one period ahead, from historical simulation, normal, Student-t, Cornish-Fisher, GARCH(1,1) or
    filtered historical simulation, each from the returns before it only.
  - **Backtests:** Kupiec, Christoffersen (independence and conditional coverage), Engle-Manganelli's dynamic
    quantile test, McNeil-Frey for shortfall, and the Basel zone.
  - **Checks:** the closed forms against numerical integration, the tests against hand counts and statsmodels, and
    the GARCH forecast against the arch package.

- **Extension API 1.1** (additive; plugins written for 1.0 are unchanged): plugins can
  - add a **workspace** to the stage bar (`workspaces`);
  - lay out their own top **menu** (`menus`, `MenuLayout`);
  - dock a **panel** (`panels`, `AppPanel`), which works the app through `AppInterface`: the session, the
    selection, `open_dialog`, `run` (through the app's runner, with Cancel and Undo), `on_history_changed` and
    `status`;
  - give their results a **stage** and **next steps** as class attributes.
- **Plugins in the app:**
  - plugins that could not load are listed in Problems and noted in the status bar at start-up;
  - a plugin's dialogs and History steps say which plugin they come from;
  - Help → Plugins has **Check plugin**, which runs the conformance kit;
  - steps kept as not run show in Problems as such, not as failures.

- **Autosave and recovery:**
  - every 2 minutes, a copy of unsaved work goes to `~/.pymetrix/recovery`, an ordinary project file, leaving the
    session's own path and unsaved state alone;
  - after a crash, the next start offers it back, with its original path, marked unsaved;
  - the copy is deleted when the work is saved, closed or replaced;
  - on or off with File → Autosave for recovery (`pymetrix.recovery`).
- **Load data previews the file:** the first rows, the time column and its frequency, and the column identifying
  the units, guessed and filled into the fields still empty (`pymetrix.io.registry.sniff`).
- **The Estimate dialog suggests a family from the outcome:**
  - a 0/1 variable: logit or probit;
  - a count: Poisson or negative binomial;
  - a few ordered values: ordered models;
  - a pile-up at the lowest value: Tobit.
  It is a hint with a button; nothing changes unless the button is pressed.

- **Projects open when a plugin is missing or disabled:**
  - a step from a plugin that isn't here, a recorded call it provides, or a step using a method it provides is kept
    in the History, marked as not run, with what to install;
  - the steps that use what it made are kept the same way;
  - saving writes them back unchanged;
  - the app says which plugins the project needs.
  (Before, the whole project failed to open.)
- **Plugin manager** (Help → Plugins…):
  - each plugin's status and what it provides, including a data plugin's address schemes;
  - enable, disable, and copy an install command;
  - the app and scripts share the choices.
- **New plugins ask first:** the app asks before a new plugin first runs, from its package's metadata alone; scripts
  load it with a warning.
- **Example cross-section and panel datasets** (`Dataset.example(...)`, File → Load example data):
  - real: `mroz`, `card`, `wage_panel` and `jobtraining` (from linearmodels, NCSA licence), and `nile`, `randhie`,
    `anes96` and `grunfeld` (statsmodels, public domain);
  - simulated, with known effects: `policy_panel`, `rd_sample` and `synth_panel`.
  Each dataset's `license` says where it comes from; `scripts/make_examples.py` builds them.
- **GMM with your own moments** (`GMM(instruments=...)`): linear or explicit-form equations, such as Euler
  equations; one-step, two-step or iterated weighting; robust, homoskedastic or HAC weighting; Hansen's J.
  Matches pymetrix's 2SLS and linearmodels' IV-GMM.
- **Treatment effects** (Estimate → Treatment effects):
  - `did` (two-way fixed effects, clustered errors) and `event_study` (leads and lags around adoption);
  - `rdd` (local linear, triangular kernel, bandwidth by cross-validation, sensitivity to the bandwidth);
  - `treatment_effect` (inverse probability or doubly robust weighting, bootstrap errors);
  - `synthetic_control` (donor weights, gaps and in-space placebo p-values).
- Bai-Perron finds the Nile's break where R's strucchange does (1898), now tested on the bundled data.

- **Limited dependent variables**, by maximum likelihood (`ML()`), written in pymetrix and checked against
  statsmodels and Wooldridge:
  - counts: `NegativeBinomial` (NB2) and `ZeroInflatedPoisson(inflate=...)`;
  - choices: `OrderedLogit`, `OrderedProbit` and `Multinomial` (multinomial logit);
  - censoring: `Tobit(left=, right=)`;
  - sample selection: `Heckman(selection=..., estimator="twostep" | "ml")`, the two-step version with Heckman's
    corrected covariance.
  In the Estimate dialog's family choice and methods.
- **Marginal effects** (`fit.marginal_effects(at="average" | "mean")`) for these and for logit, probit and Poisson:
  0/1 regressors as discrete changes, delta-method standard errors; a Marginal effects tab in the result window.
- **Structural breaks at unknown dates:**
  - the Quandt-Andrews sup-F test (`fit.test("quandt_andrews")`), its p-value from Andrews' limiting
    distribution, simulated;
  - Bai-Perron multiple breaks (`fit.breaks()`, `bai_perron`, **Test → Structural breaks (Bai-Perron)…**), the
    number chosen by BIC, with each regime's coefficients.

- **Seasonal ARIMA** (`SARIMA`, statsmodels' SARIMAX): ARIMA(p, d, q)(P, D, Q)s with optional regressors, exact
  maximum likelihood, standard errors from the numerical Hessian (as R's `arima`), forecasts with intervals.
  Checked against R on the airline model. **The theta method** (`Theta`) and **STL forecasting** (`STLForecast`,
  STL then ARIMA or ETS of the adjusted series) as benchmarks. All three in **Estimate → Time series**, in Forecast
  and in backtests.
- **`Matrix`:** matrices with named rows and columns. Products check that the names meet; `inv`, `pinv`,
  `solve`, `det`, `trace`, `rank`, `chol`, `eig`, `kron`, `vec`, `diag` and `T` keep them. Made from results
  (`Matrix.coef`, `Matrix.cov`, `Matrix.var_lag`, `Matrix.var_sigma`), formulas (`Matrix.design`) and pandas
  tables. Shown as a table and a heatmap in its window.
- **Sign-restricted VARs** (`SignRestrictions`): shocks named by the signs of their responses on impact and for a
  number of periods after, by random rotations (Rubio-Ramírez, Waggoner and Zha 2010). Responses are the median of
  the accepted rotations, with bands across the identified set or across bootstrap or posterior draws; variance
  decompositions use the median-target rotation (Fry and Pagan 2011). Bayesian VARs take them too. In the app:
  SignRestrictions in the Impulse responses and Variance decomposition dialogs.
- **Fixed:** a saved result's table column that held only missing numbers came back as `None` instead of NaN.

- **Edit → Undo** (Ctrl+Z) takes back the last dialog step: the objects as they were before it, and its record (with
  the recalculation it caused) out of the history; up to 20 steps. It refuses, saying why, when objects changed since
  (typed code, or by hand), since that work would be lost; typed code and opening a project start afresh. Ctrl+Z
  stays with text fields, the spreadsheet and Code windows while they have the focus and something to undo. Undo
  also refuses after Clean up history or a freeze, and asks before closing a spreadsheet with edits not applied. In
  code: `session.undo()`.
- **Cancel reaches more long steps:** model estimation, state-space fits and optimal simple rules stop within one
  likelihood (or loss) evaluation, seasonal adjustment between series, and the Kalman filter every 50 periods.
- **matplotlib 3.9 or later is required** (was 3.8): IPython 9 removed `backend2gui`, which matplotlib 3.8's pyplot
  imports when it runs under IPython (a notebook, the Immediate window), so plotting there failed with IPython 9.
  matplotlib 3.9 imports it only from older IPython.

- A step that cannot stop (it has no check for Cancel) and finishes after Cancel was pressed now says it was recorded,
  instead of closing without a word; the status bar shows "Cancelling…" when Cancel came before the progress bar.

- **Help → Keyboard shortcuts:** every shortcut, read from the menus as they are, with the keys of dialogs and
  panels, in a table to filter. The spreadsheet edit line's ✓ and ✗ buttons, its value field and the progress bar
  have names for screen readers.
- **Fixed** (from a review of the background steps, the start page and the stage bar): a dialog's OK pressed again
  while its step ran ran it twice, and Cancel, Esc or closing hid the dialog while the step went on and was recorded;
  OK now waits and Cancel stops the step. Cancel during the automatic recalculation after a step said nothing was
  recorded: the step is kept, and the dialog says the results after it are out of date. Export report's recorded
  code used the template with the outline on. Results not computed yet counted under Estimate on the stage bar,
  whatever their stage. A value typed in the edit line was lost on moving to another cell; it is accepted first. New
  session stacked Start windows and opening a project left one open. Code turned off in All did not hide the code
  panels. The Report panel had no View-menu toggle. Dropping several files opened one without a word, and a dropped
  file's name could clash; the status bar says what was left, and the name is one not taken.

- **Long steps in the background:** a dialog's step runs on a worker thread while the window stays live; after a
  moment the status bar shows its progress, what it is doing and **Cancel**. MCMC chains, bootstrap draws, backtest
  origins, sweeps and rolling windows report progress and stop when cancelled (`pymetrix.progress`); a cancelled
  step is not recorded. While a step runs, starting another is refused and the Immediate window waits.
- **The start page** lists recent projects and the demo projects, introduces the workspaces and Ctrl+K, and points to
  the chart gallery. **Drop a file on the window:** a project opens; a data file opens Load data filled in.
- **Badges on the stage bar:** each stage shows how many of its results are out of date or not computed ("Forecast ·
  3"), with their names in the tooltip; choosing a stage with a badge opens the Problems panel.

- **Next steps:** each result window, and a dataset's, has **Next ▸**: the steps that usually follow (testing,
  plotting, forecasting, backtesting, impulse responses, estimating a model...), each opening its dialog with the
  result filled in and, from a stage's workspace, moving to the step's own.

- **A report outline:** **Add to report** under every figure and table and in every result window collects items from
  any workspace; the **Report** panel (the Report workspace) orders them, adds headings and text, and exports them
  with **Export report**, whose recorded code writes every item out. Saved with the project.
- Dialogs keep the fields that have no editor (set in code) of the command they were opened on, instead of dropping
  them.

- **Workspaces:** a stage bar under the menus, **All · Explore · Estimate · Model · Forecast · Report** (Ctrl+1 to
  Ctrl+6, View → Workspace), shows each stage's menus, panels and most used commands, and hides the rest; **Code**
  (Ctrl+\`) adds the Script, Immediate and Problems panels to any of them; each remembers its arrangement. Find
  anything still reaches every menu.
- **Fixed:** submenus could be deleted under older PySide6 (6.6); they are owned by their menus now. The notebook help
  test skips without IPython.

- **Find anything (Ctrl+K):** **View → Find anything…** searches every menu item (with its place in the menus), the
  workspace's objects and the help pages by a few letters of any words; Enter opens the best match.
- **A series browser:** a dataset window's **Variables** tab is a table to filter (any column) and sort (numbers as
  numbers), with **Plot…**, **Edit in spreadsheet** (only those series), **New selection…** and **Use as working set**
  for the series picked.

- **Working sets for large datasets:** right-click a dataset → **Working set…** (names, patterns or a selection)
  limits the series shown in every dialog's lists, the spreadsheet and the dataset's window, with the count and
  **Show all**; right-click a selection → **Use as working set…**. A view, saved with the project; commands still
  name their series (`Session.set_working_set`, `working_set`).
- **Searchable series lists:** a filter, **Ticked only** and a count above every list of series; single-series
  dropdowns narrow as you type.

- **An edit line in the spreadsheet editor:** above the table, the selected cell's name and value in full; ✓ or
  Enter accepts a new value (Enter moves down a row), ✗ or Esc puts the old one back; a pending edit as typing in a
  cell makes. Apply takes a value still in the line.
- **Help contents, one page per line, in sections that fold:** the contents page's headings open and close their
  sections (Open all, Close all; the open sections are in the link, so Back works); notebooks show the sections as
  `<details>`; the MCP server's contents have every section open.

- **The Data, Estimate, Model and Test menus, grouped by task.**
  - **Data:** Plot series and the spreadsheet editor first; making series; checking data and the **Sample**
    submenu; **Transform** (filters, seasonal adjustment, calendar regressors, temporal disaggregation) and
    **Panel** submenus. 11 lines instead of 21.
  - **Estimate:** single equations first, then **Time series**, **Nonlinear**, **Mixed frequency** and **VARs and
    local projections** submenus, then Forecast and Coefficient plot.
  - **Model:** defining (with an **Import** submenu), solving, estimating, then **State space**, **Policy** and
    **Scenarios** submenus.
  - **Test:** Correlogram moves here from Data.
  - The layout is one table (`pymetrix.commands.menus`); a plugin's commands are added at the end of their menu. The
    notebook's list of commands follows the same order and shows each one's place.

- **Mixed frequencies in a panel:** the date axis takes the finest frequency and every value is drawn at the
  middle of its period when frequencies mix; a span given in another frequency covers whole periods (a monthly
  series clipped to 2023Q4 now keeps November and December).
- **A chart gallery:** `examples/gallery/chart_gallery.ipynb`, every kind of chart with its code; a test runs it and
  each figure's standalone matplotlib script.
- **Fixed, from a review of the charting code:**
  - the standalone matplotlib script for: calls on every panel (`ax="all"`); restyled legends (a repeated
    `frameon`, right-hand entries, series styled before the legend); horizontal panels (the log scale, limits and
    reference lines on the x-axis; one flip for several bar series); shading on panels without a line; a band and
    a line sharing a name; empty histograms and distributions; constant Q-Q data; scatter labels;
  - notes on annual figures (a year typed as 2007 was day 2007 of 1970) and on number axes; a band "through
    2013Q4" on a monthly axis now ends with December;
  - event lines and a fan's start line outside the dates shown no longer widen the axis;
  - Figure style with only a width keeps the figure's height (`layout(figwidth=...)`, `figheight`);
  - Recorded styles refuses steps out of range instead of wrapping round;
  - Figure options keeps every digit of values it fills in;
  - copying a style reaches series on the right-hand axis; a span limits histograms, distributions and x-y
    layers; saved heatmaps keep their column labels' types;
  - empty histograms and distributions draw nothing instead of failing.
- `VAR.fit` has a docstring.

- **The new charts in results:** equations have a **Q-Q plot** tab (a `QQ` layer; `fit.qq_plot()`); impulse
  responses and variance decompositions a **Heatmap** tab (`irf.heatmap()`, `fevd.heatmap()`); any table of numbers
  opens as a heatmap (the **Heatmap** button; `heatmap_figure(result, view=...)`, step `TableHeatmap`).
- **A house style:** `set_house_style(figure)` starts every figure from one figure's style calls, where they apply;
  **Edit… → Use as house style…** (step `UseHouseStyle`); opening a project sets its own.
- **Hover readout** in the app: the nearest point, bar or cell under the mouse, with its period.
- **Reports:** figures drawn at the size they appear (`Report(figure_size=...)`), with alt text from
  `fig.describe(technical=False)` in Word, HTML and Markdown. A result whose first view is its graph adds no
  second figure by default.
- Heatmap values that round to zero are written without a sign ("0.00", not "-0.00").

- **Distributions:** `kind="ecdf"` (an `Ecdf` layer, matplotlib's `ecdf`: empirical distributions in one panel)
  and `kind="hist2d"` (a `Hist2d` layer, `hist2d` with a colour bar); histograms take `bins`. All in **Plot series**.
- **Fixed:** scatter plots of dated series had a date axis (an x tick reading "1970Q1"); their axes are numbers.

- **Coefficient plots and heatmaps.**
  - **Coefficient plots:** `coefficient_figure(results, terms=None, level=0.95)` draws estimates with their
    intervals (an `Estimates` layer, matplotlib's `errorbar`), several results side by side. In the app:
    **Estimate → Coefficient plot…**.
  - **Heatmaps:** `heatmap_figure(table)` (a `Heatmap` layer, `imshow` with a colour bar and the values in their
    cells), and `data.plot(names, kind="correlation")`.
  - Both save with results, style, and write as standalone matplotlib code.

- **Macro charts.**
  - **Contributions:** `data.plot(parts, kind="contributions", total="dy")` and `contributions_figure` draw the
    parts as stacked bars with the total as a line; any part of the total the parts leave unexplained is drawn as
    other. Shock and data decompositions use it.
  - **Fans:** a `Fan` layer (`Fan.normal`, `Fan.from_frame`) draws graded bands at each coverage and a dashed line
    where the forecast starts; `kind="fan"` reads the bands from `_lo90`/`_hi90` or `_se` columns. Forecast rounds'
    fan charts are drawn with it.
  - **Vintages:** `kind="vintages"` and `vintages_figure` draw each release lighter to darker, the latest thickest.
  - In the app: three more kinds in **Plot series**, with a total and coverages.
- **Saving for publication:** `fig.save(path, size=..., dpi=..., transparent=..., editable_text=...)` with sizes
  for journals and slides (`SIZES`) or in mm, cm or inches; PDF and EPS embed TrueType fonts; files record what
  made them (`fig.describe()`) and are the same for the same figure. In the app, **Save…** opens **Save figure**,
  recorded as a step.

- **Managing a figure's recorded styles.**
  - **Listed:** `fig.style_steps()` writes each recorded style call as the call that records it.
  - **Changed:** `without_style(*steps)`, `reorder_style(order)` and `restyle(step, **props)` remove, reorder and
    change them. In the app: **Edit… → Recorded styles…** (Up, Down, Remove, Change…).
  - **Copied:** `fig.with_style_of(other)` adds another figure's style calls where they apply (its series, panels
    and right-hand axes; notes only with `notes=True`), and `style_skipped` lists those left out. In the app:
    **Edit… → Apply style from…**.

- **The rest of matplotlib on figures** (phase D of [docs/notes/figure-styling.md](docs/notes/figure-styling.md)).
  - **Any Axes method:** `fig.call("ticklabel_format", axis="y", style="sci")` records any `Axes` method that styles
    or annotates a panel, checked against its signature. In the app: **Edit… → matplotlib method…**.
  - **Style sheets:** `Theme.from_mplstyle(path)` turns a `.mplstyle` file into a theme; settings the theme has no
    field for are applied while drawing.
  - **matplotlib alone:** `fig.matplotlib_code()` writes a standalone script (NumPy, pandas and matplotlib only)
    that draws the same chart; **Copy matplotlib code** under a figure copies it. `fig.to_matplotlib()` returns the
    drawn figure.

- **Notes, lines and bands on figures** (phase C of [docs/notes/figure-styling.md](docs/notes/figure-styling.md)).
  - **The calls:** `fig.annotate`, `text`, `axhline`, `axvline`, `axhspan` and `axvspan` take matplotlib's own
    arguments, with dates as the data's periods (`xy=("2008Q3", 3.2)`). A band covers its last period in full.
  - **Clicking:** in the app, **Add a note** under a figure waits for a click, then opens **Add a note** with the
    panel, date and value there filled in. **Edit… → Add a note…** opens it without clicking.
  - **Recorded:** each note is recorded as the matplotlib call, in data coordinates, so it replays at any size and
    survives saved results.

- **Every style property matplotlib has, in the app** (phase B of
  [docs/notes/figure-styling.md](docs/notes/figure-styling.md)).
  - **Figure properties:** **Edit… → All properties…** lists every property matplotlib can set on a series' line,
    bars or band, or on a panel's axes. The list is generated from matplotlib's own `ArtistInspector`, with its
    note on each property's valid values. Properties holding the plotted data or positions are left out.
  - **Recorded:** each change is one recorded call, such as `figure_of(fit).line('actual', drawstyle='steps-post')`,
    which replays.
  - **In code:** `pymetrix.figure_properties.properties(part)` and `property_table(part)` give the same catalogue.
  - **Tabs:** **Figure style** now puts its Series, Axes, Legend and Layout sections on tabs (a dialog can ask for
    this with `group_tabs = True`).

- **Styling figures in matplotlib's terms** (phase A of [docs/notes/figure-styling.md](docs/notes/figure-styling.md)).
  - **The calls:** `fig.line(label, ...)`, `bars`, `band`, `set(ax=..., ...)`, `ticks`, `grid`, `spines`, `legend` and
    `layout` take matplotlib's own keyword arguments (`color`, `linestyle`, `yscale`, `loc`, `ncols`...), and
    resolve its aliases (`lw`, `ls`).
  - **Recorded:** each call is kept on the figure as data and applied when it is drawn, so styles replay in scripts
    and projects and survive saved results.
  - **Checked:** matplotlib checks every value when it is set, and an unknown series or panel is named.
  - **In the app:** **Edit… → Style** opens **Figure style** (series, axes, legend, size). It records the chain of
    calls, such as `fit_graph = figure_of(fit).line('actual', color='C3').set(ax=0, yscale='log')`.
- **Fixed:** Figure options (Edit… → Titles, shading and marks) failed to open in the app, because it has no menu
  item to take its title from. A dialog without one is now titled from its command.
- **Fixed:** saved results (`.pymxr`) kept a figure's panels but lost its shading, events, reference lines, scales,
  labels, right-axis label and box-plot layers. They now keep every option, and the styles.

- **Recession dates built in:** the NBER's US business-cycle dates (monthly and quarterly, from 1948) and the CEPR's
  euro-area dates (quarterly, from 1974).
  - **Shading:** `shade="nber"` or `shade="cepr"` shades the recessions on any figure, in code and in both
    dialogs, dated at the chart's own frequency. Only those within the data's dates are drawn.
  - **Spans and dummies:** `recessions("nber", "Q")` gives the spans, and `recession_series(data, "nber")` gives a
    0/1 series for a dataset.
  - **Dating:** a recession runs from the period after the peak through the trough, as in FRED's recession
    indicators.
- **Lines named at their ends:** `line_labels=True` (or the tick box in Plot series and Figure options) writes each
  line's name at its last value, in its colour, instead of in a legend. Names that would overlap are moved apart,
  and the date axis stops where the data do.
- **Shading never widens a chart's date axis,** and a labelled shading is explained in a legend even on a
  one-series chart.

- **Zoom and pan in the app's chart windows:** a toolbar above every figure, with Home, Back, Forward, Pan and Zoom,
  showing the values under the mouse.
- **Conditions in formulas:**
  - **Operators:** `<`, `<=`, `>`, `>=`, `==` and `!=`, joined with `and`, `or` and `not`. Each gives 1 where it
    holds and 0 where it doesn't.
  - **Missing values:** the result is missing where an input is missing.
  - **Examples:**
    - a recession dummy, `recession = gy < 0`;
    - a regressor in the equation, `c ~ y + (gy < 0)`;
    - a switch in a model.
  - **Everywhere formulas go:** they work in data, equations and models (compiled, and with zero derivatives, as
    `step()` has), and print as ≥ and ≠ in algebraic notation.

- **Edit… on every figure in the app**, beside Copy image, Save… and Copy data.
  - **Plot series figures:** it reopens the Plot series dialog as the figure was made. That dialog now also has a
    subtitle and a footnote (Advanced tab).
  - **Any other figure,** such as an equation's Graph tab, a forecast's fan chart or impulse responses: it opens
    the new **Figure options** dialog, filled in with how the figure is drawn now. It covers the title, subtitle,
    footnote, shading, events, reference lines, log scale and limits.
  - **A result's figure is kept as a new object** (`fit_graph`), so the result is untouched. A workspace figure is
    changed in place.
  - **Recorded as a step:** for example `fit_graph = figure_of(fit).with_options(...)`, so it replays.
- **`figure_of(result, tab="Graph")`** returns the figure on a result's tab, to change with `with_options`.
- **Shading from a series in code:** `with_options(shade=data["recession"])` shades a 0/1 series' runs.

- **More kinds of series plot** (`data.plot`, **Data → Plot series…**):
  - **New kinds:** stacked bars (negative values below zero, as contributions to growth are drawn), horizontal bars
    (plain or stacked), stacked areas, step lines and box plots.
  - **A right-hand axis:** `right=` names series to draw against a second scale.
  - **Transforms:** `transform=` plots series as an index (first period shown = 100), their change, their growth
    on the previous period or on a year earlier, or their log. Changes use the periods before the first one
    shown.
  - **Zero line:** added where bars, areas or changes cross zero.
  - **Cross-sections:** their bars are labelled with the entities' names.
  - **Shading:** marks periods such as recessions. Give them as `shade="2008Q3:2009Q2=GFC, 2020Q1:2020Q2"` (labels
    go in the legend), or as the name of a 0/1 series, whose runs of ones are shaded. It works on any figure
    (`fit.plot().with_options(shade=...)`), in every dated panel, and in the dialog.
  - **Events and reference lines:** `events="2016Q2=Brexit vote, 2020Q1=COVID"` draws a labelled dashed line at
    each date, and `reference="2=inflation target"` a labelled dotted line at each value.
  - **Scales:** `log=True` gives a log scale labelled in plain numbers, `ylim=(0, None)` fixes either end of the
    values shown, and `sharey=True` gives one scale for all panels.
  - **Values on bars:** `bar_labels=True` writes each bar's value on it, with one number format per chart, inside
    stacked segments.
  - These are figure options, so they work on any figure and in **Data → Plot series…**.
  - **Fixed:** bars for several series stood at the same place, so each hid the ones behind; they now stand side
    by side.

- **An MCP server for AI assistants** (`pip install pymetrix[mcp]`, the `pymetrix-mcp` command; stage 1 of
  [docs/notes/mcp-server.md](docs/notes/mcp-server.md)).
  - An assistant that speaks the Model Context Protocol (Claude Desktop, Claude Code, VS Code and others) can
    discover pymetrix's commands and run them by name in one session, with the settings their dialogs take.
  - It reads the results as pymetrix's own tables and charts, and searches the help.
  - Every step is recorded, so the session exports as a Python script and saves as a project that replays.
  - Closed by default: no Python, no file writes and no network data without `--allow-code`, `--allow-writes` or
    `--allow-network`, and files only inside the `--root` folder.
  - Tested through the MCP SDK's own client, in-process and over standard input and output.

- **The forecasting course pack is easier to use in Jupyter:**
  - `00_start_here.ipynb`, the README as a notebook, opens formatted; Jupyter opens Markdown files as plain text. It
    is built from the README, and a test keeps the two in step.
  - The labs keep their help front matter in the notebook metadata, so each opens on its title.
  - Each lab says how to get help (`backtest?`, Shift+Tab). Its last cell lists every pymetrix function, class and
    method it uses, with their arguments and what they do.
  - Tests fail if a lab's list falls out of date or a lab is saved with its outputs.
- **`pymetrix.testing.write_api_reference` and `check_api_reference`**, for instructors' own labs:
  - `write_api_reference` runs a notebook and writes that reference cell, from the docstrings;
  - `check_api_reference` says when the cell needs rewriting.
- **Docstrings for `Equation`, `Equation.fit`, `FittedEquation.test`, `PCA` and more**, which had none. The reference
  cells showed the gaps.

- **A guide to wrapping another library** ([docs/wrappers.md](docs/wrappers.md)).
  - It covers the six parts every wrapper has: settings, lazy import, data in, the call, results out, and
    registration.
  - It covers the three shapes a wrapper takes: an estimation method, a model with its own fit, or a test.
  - It ends with a checklist and a table of the bundled wrappers.
  - The worked example, `examples/custom_wrapper.py`, wraps statsmodels' robust regression as an equation method
    and its Theta forecasting method as a model with a menu command. A test checks both against statsmodels
    directly, and shows that they pass the plugin checks and work in scripts, projects and backtests.
- **Fixed:** when scikit-learn is missing, the error now says `pip install pymetrix[ml]`. It used to say
  `pip install sklearn`, which is the wrong package. A test checks that every bundled plugin's library maps to
  an install extra.

- **A forecasting course pack** (`examples/forecasting/`), six lab notebooks following the topics of Elliott and
  Timmermann's *Economic Forecasting* (2016):
  - F1, loss functions and efficiency;
  - F2, comparing forecasts, with a Monte Carlo of the Diebold-Mariano and Clark-West tests;
  - F3, combination and Bayesian model averaging;
  - F4, density and probability forecasts;
  - F5, many predictors: factors, shrinkage and bagging;
  - F6, breaks and nonlinearity.

  Each lab simulates its data from a stated model, so the right answers are known, and checks pymetrix by hand,
  by numerical integration or with statsmodels. The README maps every chapter of the book to pymetrix, the labs,
  and what is not covered yet. The labs run in the test suite and load into the app's help (**Help → Course
  material…**).

- **Shrinkage and machine learning** (Elliott and Timmermann, chapters 5, 6 and 11), a new scikit-learn plugin
  (`pip install pymetrix[ml]`), as estimation methods for equations:
  - `Ridge`, `Lasso` and `ElasticNet`, with the penalty chosen by time-series cross-validation (expanding windows,
    each validated on the periods after it), and `Bagging` (Inoue-Kilian bagged pretest, no extra dependency). They
    return ordinary fitted equations, so forecasts, backtests, combinations and reports work as for least squares.
  - `RandomForest`, `GradientBoosting` (boosted trees), `NeuralNetwork` and `NearestNeighbours` return a
    `FittedLearner`: cross-validated error (the forecast standard error), permutation importance, and static or
    dynamic forecasts (a transformed left-hand side such as dlog(c) is solved for the series). Backtests re-estimate
    them like equations.
  - In the app: the Method list of **Estimate → Equation…** offers them when scikit-learn is installed.
  - Checked against ridge's closed form, the lasso's and elastic net's optimality conditions, cross-validation and
    bagging redone by hand, scikit-learn called directly, and the recursions by hand.
  - The custom-estimator example and Lab 4 now call their teaching estimator `MyRidge` ("My ridge"), since pymetrix
    has a `Ridge` of its own.

- **Asymmetric losses** (Elliott and Timmermann, chapter 2): `linlin_loss` (the check loss, whose optimal forecast is a
  quantile) and `linex_loss`; backtests compare forecasts under them (`compare(..., loss="linex", a=0.5)`), in code
  and in the Compare backtests and Compare many forecasts dialogs.
- **Binary and directional forecasts** (chapter 12): `binary_scores` (Brier score against the base rate's, log score,
  ROC area, hit and false-alarm rates, Kuipers score), `roc_curve`, and the Pesaran-Timmermann test of directional
  accuracy.
- **Romano-Wolf StepM** (section 17.7): which models beat a benchmark, with the familywise error rate controlled
  (through arch).
- **Exponential smoothing** (section 7.5): `ExponentialSmoothing` (simple, Holt, damped trend, Holt-Winters, additive
  or multiplicative errors) through statsmodels' ETS models, with forecast standard errors. **Estimate → Exponential
  smoothing…**; it forecasts from the Forecast dialog and is re-estimated in backtests like equations and VARs, so its
  densities are scored and it can be combined and compared.
- The Combine forecasts and Compare many forecasts dialogs pick backtests from a list.
- **Conditional forecasts** from VARs and Bayesian VARs (section 9.5): `var.conditional_forecast(data, span,
  {"r": {"2025Q1": 2.0, ...}})` forecasts the other variables given paths for some, such as an assumed policy
  rate (Waggoner and Zha 1999: the most likely shocks that meet the conditions, so identification does not matter).
  Bayesian VARs impose the conditions draw by draw, so the intervals include parameter uncertainty.
  **Forecast → Conditional forecast…**, with the scenario syntax `r[2025Q1:2025Q4]=2.0`.
- **Bayesian model averaging** (section 14.6): `BMA(target, candidates)` weighs every regression on a subset of up to
  15 candidate regressors by its posterior probability (Zellner's g-prior, the Fernandez-Ley-Steel benchmark g).
  It reports inclusion probabilities, averaged coefficients and the most probable models, and averages the
  models' forecasts, which backtests evaluate like any other. **Estimate → Bayesian model averaging…**
- Backtests compare forecasts of an expression, such as `dlog(c)`, with the expression evaluated on the latest data.
- **Number of factors** (section 10.3): `pca.factor_criteria()` gives Bai and Ng's IC_p1, IC_p2 and IC_p3 and the number
  of factors each picks; principal-component windows have a Number of factors tab.
- **Threshold autoregressions** (chapter 8): `ThresholdAR(series, lags)` estimates a two-regime SETAR by least squares
  over the threshold and the delay, with Hansen's sup-F test (bootstrap p-value) and Teräsvirta's test against smooth
  transition (`terasvirta`). Forecasts are simulated, so multi-step forecasts follow the regimes, and backtests score
  the simulated draws. **Estimate → Threshold autoregression…**
- **Forecast evaluation** (Elliott and Timmermann, *Economic Forecasting*, chapters 14-18):
  - Backtests score each forecast's density against the outcome: log score, CRPS and PIT, as a normal from the
    forecast's standard error or from a Bayesian VAR's simulated draws. `density_accuracy()` reports them with the
    coverage of the 50% and 90% intervals; `plot_pit()` draws PIT histograms.
  - Tests: Mincer-Zarnowitz efficiency, Berkowitz (PITs), Christoffersen (interval coverage), Harvey-Leybourne-
    Newbold encompassing, Giacomini-White and Clark-West (nested models), and Diebold-Mariano on any loss, including
    CRPS and the log score. `evaluation()` gives the p-values at a glance. For any forecasts they are functions in
    `pymetrix.stats`.
  - Many forecasts at once: Hansen's SPA test (with White's Reality Check) and the model confidence set, through arch.
  - `combine_forecasts`: equal, inverse-MSE or regression weights, estimated in real time; the combination is a
    backtest of its own, and its density is the linear pool of its members'.
  - Backtests can use a rolling estimation window (`window=`).
  - New dialogs under **Forecast**: Combine forecasts, Compare backtests, Compare many forecasts; Backtest has a
    rolling-window option. Backtest windows gain Density scores, PIT, Tests and (for combinations) Weights tabs.
  - Every number is checked against an independent calculation: numerical integration, brute force, statsmodels'
    regressions, hand counts, and simulated size.
- **Save a single result** to a file, to send or keep outside a project: **File → Save result…** or
  `save_result(fit, "consumption.pymxr")`. **File → Open result…** or `load_result(...)` reads it back with the same
  tabs, summary and provenance, plus a Saved tab saying what it was and when. Figures redraw from their series. The
  file is JSON and text only, so opening one runs nothing. It is a record, not the live object: it cannot be
  forecast from or estimated again (the project that made it can). Projects keep a copy of each result they open.
  Every kind of result comes back with the same numbers.
- When X-13 cannot adjust a series, the error names the series and gives the program's own message on one line
  (a `DataError`); it was statsmodels' `X13Error`, which also escaped the recomputation of derived series.

## 0.1.0a8: private review build (October 2026)

Recent projects, a Copy summary button, faster steady states, and X-13's model in the provenance of adjusted series.
Install as before ([docs/install.md](docs/install.md)); projects saved with earlier builds open unchanged.

- **File → Open recent**: the last eight projects opened or saved, newest first; files that no longer exist drop out,
  and Clear recent empties the list.
- **Copy summary** on result windows: the result as text, as `print(result.summary())` shows it, for an email or notes.
- Steady states start with one exact Newton step: a linear model, as most Dynare imports are, is solved without a
  root search. On Smets and Wouters (2007) a log-posterior evaluation is 16% faster (16.7 ms against 19.9 ms), with
  the same values.
- Tests keep the app's settings in a folder of their own, not the user's.
- Series adjusted by X-13 record what the program did: its version (`x13_version`, e.g. "1.1 Build 62"), the ARIMA
  model it estimated (`x13_model`), and the outliers it found (`x13_outliers`), beside its folder (`x13_program`).
  In a panel, a note that differs between entities names each. The notes follow the series when it is recomputed,
  are kept in Parquet files and projects, and show in the dataset's Variables tab. Checked against x13as 1.1 Build 62
  run directly on a spec of its own: the same model and outliers, and the adjusted series equal to its D11 table.

## 0.1.0a7: private review build (October 2026)

Every kind of result now opens in the app and reaches its views from Python, with a crash fixed on the way.
Install as before ([docs/install.md](docs/install.md)); projects saved with earlier builds open unchanged.

**The desktop app, third readability pass**
- The Script pane shows Python in a fixed-width font, as the code editor does.
- The spreadsheet shows numbers as the result tables do: four decimals, with thousands separators above a million.
  Copy in the spreadsheet gives the values at full precision (it copied the text shown).
- Spreadsheets and code editors open in cascade inside the workspace, like result windows.
- History and Problems show their empty states across the whole row. The Problems pane said "No problems_view:" when
  empty; it now says "No problems:". In History, the Code column takes the spare width.

**Every result from Python**
- Every result gives any of its table views as a DataFrame: `to_frame(view)`, by the names of its window's tabs, in
  any case. It was `FittedEquation` only. `IRF`, `Posterior` and `Results` keep their own default and also take a
  view name. Results without a notebook display show their first table in Jupyter, and datasets show their data
  with a one-line description.
- tests/test_result_views.py checks every table view of every kind of result, without Qt.

**Every kind of result opens in a window**
- Fixed: a temporal disaggregation result could not be opened. Its Fields tab stopped on a pandas index, whose
  `.names` are level names, often missing.
- A table with no rows says so instead of showing a blank grid. Short tables no longer leave an empty strip below
  their last row.
- tests/test_result_windows.py opens one object of each of the 54 kinds that have a window, every tab, from
  tests/_gallery.py and the demo projects. It fails if a new kind gains a window without an example.

## 0.1.0a6: private review build (October 2026)

A simpler install, a clearer desktop app, and Smets and Wouters checked against Dynare away from the modes. Install
as before ([docs/install.md](docs/install.md)); projects saved with earlier builds open unchanged.

**statsmodels and matplotlib are core dependencies.** A plain `pip install pymetrix` now includes them: unit-root
tests, diagnostics, seasonal adjustment, the compiled Kalman filter and every figure (Graph tabs, `.plot()`, report
figures) work without an extra. `[stats]` and `[plot]` are kept, empty, so older install commands still work. `[all]`
is unchanged in what it installs.

Found rehearsing the reviewer demo on 0.1.0a5:
- The Hausman test refuses to compare a fit with itself, or two fits with nothing to test between them. The dialog's
  defaults used to give a statistic of 0 on 0 degrees of freedom.
- The posterior summary shows effective draws as whole numbers.
- Opening or reloading a demo shows a busy cursor and a message while it builds (`nk_estimation` takes about 20
  seconds) instead of freezing silently.
- New result windows open in cascade inside the workspace; on a small screen one could open partly off its edge or
  exactly over the last.
- Dialogs with two fields picking the same kind of object (Hausman's two fits) start on different objects.
- The review brief points to **Test → Run test…** for a test on your own equation.
- The demo path is a test: tests/test_demo_rehearsal.py drives the desktop app through the 15-minute demo script.
- The install page states system requirements, with disk and memory measured on 0.1.0a5.

**Readability in the desktop app**
- Result tables: numbers right-aligned with their headers, compact rows (about twice as many on screen), and
  p-values below 0.0001 shown as `<0.0001`. That is on screen only: every copy, including Copy selected cells,
  now gives the numbers themselves at full precision.
- Short tables take only the height they need, so their notes (R-squared, sample, acceptance rates...) follow them
  instead of sitting at the foot of the window. Very wide text wraps.
- Provenance reads as text: "2000Q2 to 2024Q4", "OLS; cov: classic", a time to the minute, yes and no. Row numbers
  are hidden where the first column already names each row.
- Parameter bounds read `[0, ∞)` instead of `[0, 1e+09]`.
- **Fixed: Data → Seasonal adjustment… crashed in every project.** Its log setting (yes, no or automatic) had no
  choices. Such settings now offer automatic / yes / no, and a test opens every menu dialog, with data and without.
- Dialogs are wide enough for their hints. A 0 that means something says so ("automatic", "as many as kept"), and a
  blank choice says what it means ("(none)", "(summary and graph)").
- Graphs: horizons and periods have whole-number ticks (0, 5, 10), not 2.5 and 7.5. A response to a shock reads
  "y, shock to ey" in every view (sweeps said "y <- ey" and "y after a shock to ey"). Model impulse responses are
  titled "(rational-expectations solution)", without nested brackets. The chains' axis is labelled "draw".
- Help contents name each test, then give the code scripts use: "Augmented Dickey-Fuller test (adf)".
- The Immediate window opens with one line, not Python's and IPython's banners. The status bar names the frequency
  ("quarterly") and shortens a long last step with "…". The Objects pane shows types in full. The dataset overview
  reads "4 (4 original, 0 derived)".

**Validation**
- Smets and Wouters' log posterior agrees with Dynare 6.0's own at sixteen points to 2e-8. Ten of the points are in the
  crhopinf tail where pymetrix's chains put more weight than Dynare's run. So the two compute the same posterior, and
  the difference is in the sampling: Dynare's two random-walk chains visit that tail less. The Dynare reference
  workflow gains a case for it (sw2007_points), and a fast test checks the points.

## 0.1.0a5: private review build (October 2026)

Faster model estimation, and Metropolis-Hastings that handles posteriors with several modes. Install as before
([docs/install.md](docs/install.md)); projects saved with earlier builds open unchanged.

**Speed**
- Estimation and Metropolis-Hastings no longer rebuild the model at each trial value. `Model.with_parameters(values)`
  gives the same model at other values and shares the compiled equations and the linearisation's structure. On Smets and
  Wouters (2007), one log-posterior evaluation takes 12 ms instead of 24.5 ms, with the same value (to 3e-11).
- Normal, beta, gamma and inverse-gamma prior densities are computed in closed form instead of through SciPy (equal to
  SciPy to 1e-11).

**Posteriors with several modes**
- Metropolis-Hastings jumps between modes. When the estimate's starts found more than one mode (`estimate(...,
  starts=n)`), or `mcmc(modes=[...])` names others, 5% of steps (`jump=`) propose moving the draw by the difference
  between two modes. The move is symmetric, so the draws keep each mode's share exactly, and chains start around the
  modes in turn. The summary and provenance report the modes and the jumps accepted; `modes=False` turns jumps off.
- Smets and Wouters (2007) has two modes of almost equal height (log posterior -1484.28 and -1484.82; risk-premium
  persistence 0.14 and 0.82). Dynare 6.0 finds the same two (its 90% interval for that persistence: 0.08 to 0.82).
  Four chains of 40,000 draws now cross about 40 times each and reached R-hat 1.03 in one run, against 1.43 without jumps.
  Eight starts find both modes. The modes jumped between by default are those within 5 of the best log posterior,
  highest first, which leaves out a minor third mode 6 below.
- Still open on Smets and Wouters: a thin tail in the price-markup shock's persistence, which chains enter rarely and
  leave slowly, holds R-hat between 1.03 and 1.22 at these lengths. pymetrix gives that tail more weight than Dynare's
  run does. (Since settled: see the next build.)

**Validation**
- The Smets and Wouters reference now holds Dynare 6.0's Metropolis-Hastings with 2 x 200,000 draws (was 2 x 20,000).
- A slow test (`PYMETRIX_SLOW=1`, about 45 minutes) estimates Smets and Wouters with eight starts. It requires both
  modes, then compares the posterior with Dynare's: means, the risk-premium persistence's interval and the marginal
  data density.
- New checks of the sampler against exact answers: a two-component normal mixture with known weights, and a posterior
  with two modes computed on a grid.

## 0.1.0a4: private review build (October 2026)

Provenance that records what was actually used, and a bridge to NumPy, pandas and statsmodels. Install as before
([docs/install.md](docs/install.md)); projects saved with earlier builds open unchanged.

**Provenance**
- Results record choices made automatically next to what was asked for (`provenance.resolved`): the HAC lag used,
  a VAR's lags chosen by AIC, the lag a unit-root test chose.
- Results say how their rows were chosen (`sample_source`, `sample_definition`): an explicit span, the dataset's
  active sample in full (conditions included, not only its first and last period), or all observations.
- MIDAS now applies the dataset's active sample (it used only an explicitly given span) and records its indicators'
  vintages; each data load is listed with the dataset; scripts name the Kalman filter engine when one was chosen;
  seasonally adjusted series name the X-13 program used.
- Defaults are guarded: a test fails if a default of a command, method or test changes without a migration or a
  changelog entry, since scripts leave defaults out.

**NumPy, pandas and statsmodels**
- `Dataset.to_frame`, `to_numpy` and `design(y, x)`: data on pymetrix's sample and missing-value rules, and a
  labelled `y` and `X` built by pymetrix's own formula language, for statsmodels, SciPy or scikit-learn.
- `add_series`, `apply_np`, `apply_pd`, `transform_each` and `Dataset.from_frame(source=)`: data back in, refusing
  an existing name unless asked and a series of another frequency, recording where each series came from.
- `FittedEquation.from_statsmodels`: a statsmodels regression as an ordinary pymetrix result, with its views and
  provenance; statsmodels OLS on `design`'s output reproduces pymetrix's own OLS.

**For reviewers:** the review brief, a 15-minute demo script, an invitation template and a feedback form
(**Issues → New issue → Review feedback**).

## 0.1.0a3: private review build (October 2026)

Metropolis-Hastings on models with long, curved posterior ridges, found checking Smets-Wouters against Dynare.
Install as before ([docs/install.md](docs/install.md)); projects saved with earlier builds open unchanged.

- Halfway through burn-in, each chain's proposal takes the shape of its own draws so far (`adapt=False` turns this
  off; nothing adapts while draws are kept). On Smets-Wouters, one chain had started in the model's second mode
  and taken about 8,000 kept draws to reach the main one; now both chains move along the ridge between the modes
  (R-hat for the risk-premium shock's persistence 1.74 → 1.07, and its 90% range, 0.06-0.70, matches Dynare's
  0.05-0.70). Smets-Wouters still needs longer chains than 2 × 20,000 draws for every parameter to converge.
- The posterior summary names any parameter whose chains disagree (R-hat above 1.1) and suggests longer chains or
  several estimation starts.
- A demo project opened or reloaded is no longer marked as having unsaved changes.

## 0.1.0a2: private review build (October 2026)

Fixes and polish from a reviewer walkthrough of 0.1.0a1, and from an audit of settings, provenance and data
handling. Install as before ([docs/install.md](docs/install.md)); projects saved with 0.1.0a1 open unchanged.

**Estimation in the app**
- Model → Estimate model now accepts a Dynare file imported with Model → Import Dynare file (in 0.1.0a1 it offered
  only template models): leave the data empty to use the file's own datafile, priors and options. Starts (under
  Advanced) optimises from several points and reports other modes, as `estimate(..., starts=n)` does in code.
- Model → Metropolis-Hastings gains burn-in and parallel-workers settings.
- Smets-Wouters measured against Dynare 6.0: the mode from the file's starting values within 0.002 standard
  errors, standard errors within 0.5%, the Laplace density 0.013 apart (a slow test checks these).

**Data safety**
- Setting a new sample marks results estimated on the old one as out of date.
- Generate series, Derived series, Add to dataset and Derive for each series refuse an existing name unless
  Replace is ticked; a replaced series no longer keeps the old values' source and vintage.
- A series of another frequency is refused instead of becoming a column of missing values.
- Each series records where it came from: source, ID there, release date where the provider gives one, and when
  it was fetched or imported; `external_ref` holds a reference for plugins with their own source system.

**The desktop app**
- Zoom acts on the active window (tables, figures, the spreadsheet, Code windows).
- A Problems panel; a status bar (dataset, sample, selection, last step); Show producer step and Copy producer
  command; the Fields tab lists entries such as `fit.stats["aic"]`; right-click copies table cells.
- A one-line dataset header, clearer window titles, empty-pane text, and File → Reload demo project.

## 0.1.0a1: private review build (October 2026)

The first build shared outside the project, with a few econometricians and policy modellers, before
a public 0.1. The API may still change; saved projects are versioned and migrated when opened.

**What is in it.** Data handling with metadata and vintages; single equations (OLS, IV, ML, NLS,
quantile, ARMA and GARCH errors), systems, panels and dynamic panel GMM; unit-root and
cointegration tests; VARs, Bayesian VARs and VECMs; temporal disaggregation, MIDAS and
nowcasting; seasonal adjustment and filters; model solving (Newton, Gauss-Seidel, scenarios) and
forward-looking models (perfect foresight, rational expectations, simulation plans); state space
and unobserved components; forecast rounds with judgement, backtests and reports; data from FRED,
the World Bank and SDMX services; a desktop app whose every dialog records the Python it runs, and
projects that rebuild their results. [features.md](docs/features.md) has the full list.

**Model builders** (new since the first demos):

- Dynare `.mod` and IRIS `.model` files read directly, estimation options included.
- Bayesian estimation of linearised models: posterior mode by BFGS on transformed parameters, from
  several starting points if asked; Metropolis-Hastings with parallel chains; Laplace and
  harmonic-mean data densities; Iskrev identification; shock decompositions and data contributions.
- OccBin for occasionally binding constraints, second-order perturbation, optimal policy under
  commitment and discretion, optimal simple rules, parameter sweeps and scenario lists.
- First-order solutions on Dynare's reduced pencil, warm-started from the previous draw in
  estimation; the likelihood filters only the states the data need; one BLAS thread during
  estimation (threadpoolctl). A 300-equation model's estimation step takes about 0.3-0.6 s.

**Checked against Dynare 6.0** (reference runs in CI, numbers only kept):

- fs2000: posterior mode, log posterior, standard errors and Laplace density; Metropolis-Hastings
  posterior means.
- Smets and Wouters (2007): decision rules to 1e-12, log posterior to 2e-10 at Dynare's mode, and
  Dynare's mode reached from the file's starting values.
- Second-order solutions to 1e-14; OccBin against nonlinear perfect foresight; optimal policy
  against closed forms. [validation.md](docs/validation.md) lists every check.

**Known gaps** are in [known-gaps.md](docs/known-gaps.md): among them `corr` priors and
generalised prior bounds in Dynare files, third-order perturbation, a reference manual, and an
installer for locked-down machines.

Installing: [docs/install.md](docs/install.md).
