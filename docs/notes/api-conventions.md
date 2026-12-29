# One name per concept: conventions for pymetrix's public vocabulary

Design note, 30 November 2026. **Status: phases 0 to 3 approved and landed; phase 4 not approved.** What landed:

- the converting mechanism (`renamed_arguments(old=(new, convert))`, `__renamed__`, `renamed_call`, `renamed_fields`,
  converting `codec.FIELD_ALIASES`)
- every group of the rename table but V1 (I1-I6, H1-H3, S1-S5, R1-R4, and P1 since 26 December 2026: the old names
  still work, saved calls, settings and dialog steps migrate)
- `summary()` on the nine derived results of section 6 and real `params` on six of the eight types listed there
- the two drifts of section 3 (`seed=0` on 22 callables and the three dialogs, and one meaning for `workers`)
- since then (see the CHANGELOG), `provenance` and a Provenance tab on the 32 types of section 6
  (`Provenance.from_data` for the finance plugin's) and then on every other result type but `Results`
  (`Provenance.from_inputs` for results made from numbers given directly), and `params` on `FittedVECM` (with its
  covariance) and `FittedQuantileVAR` (none is estimated), and `bootstrap=` on the panel VAR's `irf` and
  `historical_decomposition` (entities resampled) and on `FittedVAR.conditional_forecast`
- error messages that still named the old arguments now name the new ones

Not done:

- V1 (`variable` -> `series`), dropped for good by the owner's decision for the beta (docs/design/beta-plan.md,
  decision 15). P1 was landed then, with `IV` and `System.fit` too, which take the same starting values
- `bootstrap=` on `FittedEquation.forecast`, decided against (its `errors="bootstrap"` is the residual kind for the
  shocks; see the bootstrap design note, section 10)

The three variance-hook `forecast(..., alpha)` functions of I2 stay as they are: they are a plugin
protocol, called positionally with the size, and are listed in the test's `ALLOWED`. The enforcement test is on.
The text below is the proposal as reviewed. It audits
the public API as it is on `integrate/followups` (after the bootstrap rollout) and proposes one name for each concept,
the renames that follow, the verbs to add, the defaults to keep, and a test that keeps new code to the conventions.
The renames use the mechanism that renamed `target` ([tests/test_target_renames.py](../../tests/test_target_renames.py)):
`pymetrix._api.renamed_arguments` for keywords, `codec.FIELD_ALIASES` for saved settings, `call_migration` for
recorded calls and the command registry's `migration` for dialog steps. The test is
[tests/test_api_conventions.py](../../tests/test_api_conventions.py), on since the note was approved.

## The problem

Features were added in parallel and their argument names drifted. The same choice is spelled differently on methods
that sit side by side:

```python
var.irf(20, alpha=0.05)                 # 95% bands, given as 1 - coverage
msvar.irf(periods=20, coverage=0.68)    # 68% bands, given as the coverage
bridge.nowcast_density(low, high, level=0.9)
msvar.girf(shock="u", horizons=20)      # var.girf(periods=20)
spa(benchmark, models, reps=1000)       # Bootstrap(draws=999)
copula(data, series, n_boot=100)
cointegrating_regression(data, y="c", x=["y"])    # double_ml(data, outcome=..., controls=...)
```

The dialogs already settled some of these one way while the code went another: the Forecast, Impulse responses and
Historical decomposition dialogs ask for a **coverage** (0.95) and turn it into `alpha=round(1 - coverage, 6)` in the
code they write (six places in `commands/builtin.py`). And the results themselves record bands by coverage: `IRF`,
`FEVD`, `GeneralisedIRF`, `Decomposition`, `PanelDecomposition` and `BootstrapReport` all have a `coverage` field,
whichever argument made them.

## How the audit was done

By introspection of the installed package with every plugin loaded (`plugins.load_all()`), not by reading code:

- **functions and classes:** the 433 names in `pymetrix.__all__`; every public name of `estimation`, `models`, the
  eight `nowcast*` modules, `bootstrap`, `sensitivity`, `girf` and `forecasting`; and all 372 recorded calls in
  `pymetrix._api.API_CALLS` (functions and methods);
- **result types:** the 174 types with views (`views.sections.registry`) plus every `Fitted*` class in a loaded
  module, after `views._attach_all()` has added the generic verbs, with every public method's signature;
- **dialogs:** all 240 commands in `pymetrix.commands.COMMANDS` (core and plugins), through `form_spec`.

Each parameter was recorded with its name, default and annotation, de-duplicated by the function that defines it
(a method inherited by twenty classes counts once): 7,077 rows. The enforcement test then walks every public module
(not only those above) and, with a search of the examples, found 15 further occurrences, which the rename table includes (`stats.evaluation.stepm`,
`estimation.timeseries`, `ext.arch`, the panel unit-root tests, three copula tests). Uses in the repository were
counted with a regex over keyword arguments in calls (`name(... old=`) in `examples/`, `docs/`, `tests/` and the
sources; positional uses are not counted, since a rename does not break them.

## 1. What the audit found, by concept

Counts are of distinct callables (Python) and dialog fields. "Homonyms" are the same name for something else; they
are not drift and are left out of the counts that matter.

| Concept | Variants (Python / dialogs) | Where | Homonyms |
| --- | --- | --- | --- |
| Interval width | `alpha` 84 / 9; `coverage` 25 / 7; `level` 26 / 5 | `alpha`: forecasts (19 methods), VAR-family bands (17), margins, treatment effects, survival, tests. `coverage`: BVAR-SV, MS-VAR, TVP-VAR, GIRFs, DSGE posterior, backtest interval tests, and the band dialogs. `level`: nowcast densities (7, 0.9), VaR and risk (11, 0.99), DML sensitivity and coefficient plots (0.95), specification grid and vine copulas (0.05, a test level) | `alpha` is also opacity (figures), a penalty (`Ridge`, `Lasso`, `ElasticNet`) and a capital share (`rbc`); `level` is also a log level (`simulate(levels=)`), `gregory_hansen(model="level")` |
| Horizon count | `periods` 53 / 7; `horizon` 52 / 10; `horizons` 10 / 3; `h` 8 / 0; `steps` 7 / 2 | `periods`: the length of every IRF, FEVD and simulated path (20 by default). `horizon`: one horizon of a backtest, MaxShare, forecast evaluation, ARIMA forecasts. `horizons`: local projections and growth at risk (one regression per horizon) and the GIRFs of nonlinear models (a path length). `h`: three finance forecasts, `sensitivity.irf` | `steps` are GMM steps, SMC tempering steps and option-tree steps; `h` is Hamilton's filter parameter, Bai-Perron's minimum segment and leverage |
| Simulation | `draws` 72 / 23; `seed` 115 / 35; `workers` 11 / 8; `reps` 10 / 4 (+4 found later); `n_boot` 5 (+3); `replications` 1 (+4); `burn` 15 / 4; `chains` 3 / 1; `rng` 3 | `draws` is the rule (and `Bootstrap(draws=)`; the old `simulation.Bootstrap` already moved `reps` to `draws`). `reps`: SPA, MCS, StepM, Gregory-Hansen, Hansen's linearity test, IPW bootstrap, Perron's simulated critical values. `n_boot`: the finance copulas. `replications`: third-order IRFs, panel unit-root tests. No `n_jobs`, `random_state` or `burnin` anywhere | `rng` is a `Generator` object in the bootstrap's low-level helpers, not a seed; `reps` of `MonteCarlo` (a study's replications), `Bagging` (models) and `importance` (permutation repeats) |
| Sample | `span` 142 / 0; `start`/`end` 37+6 / 70+66; `sample` 8 / 1; `window` 15 / 6; `first`/`last` 4+3 / 6+4; `period` 18 / 6 | `span=(start, end)` in Python; the dialogs show the same span as two boxes, `start` and `end`. `sample` is a dataset's active sample (EViews' `smpl`, possibly not contiguous). `window` is a rolling window's length, or an event window `(-5, 5)`. `first`/`last` are event times or release dates | `start` is also an optimiser's **starting values** (`OLS`, `ML`, `GMM`, `MomentGMM`, `StateSpace.fit`); `period` is a seasonal period or one date |
| Variable naming | `variable` 70 / 15; `series` 34 / 40; `outcome` 30 / 14; `y` 27 / 6; `dependent` 5 / 1; `endog` 7 / 2; `response` 9 / 2; `name` 52 / 220 | `series`: univariate model specs (`SARIMA`, `ExponentialSmoothing`, `Theta`, `UnobservedComponents`, `ThresholdAR`, `TransferFunction`), the finance plugin, and 40 data dialogs. `variable`: picking one variable of a result (`Backtest.pit(variable=)`, `FEVD.table(variable=)`, nowcasts) **and** the one series of 19 one-shot functions (`spectrum`, `kde`, `acd`, `garch_in_mean`, ...). `outcome`: causal and choice estimators. `y`/`x`: 8 data-taking estimators (cointegrating regression, kernel regression, mean group, CCE, spatial) and array functions. `dependent`: model and system equations (chosen in the `target` rename) | `response` is the responding variable of an IRF (with `shock`); `name` is "Save as" in dialogs and a label in Python |
| Regressors | `regressors` 12 / 7; `controls` 9 / 7; `x` 19 / 6; `exog` 4 / 6; `covariates` 4 / 2; `instruments` 9 / 5; `candidates` 7 / 2; `predictors` 2 / 1; `exogenous` 4 / 0 | `regressors`: choice models, survival, interactive FE. `controls`: DiD, event studies, DML, causal forests, shift-share, local projections (beside a treatment or shock). `exog`: exogenous series of a VAR, VECM or SARIMA. `covariates`: IPW and staggered DiD. `predictors`: growth at risk. `candidates`: BMA and targeted predictors (a set to choose from) | `exogenous` is a DSGE model's exogenous variables; `x` is also a figure coordinate |
| Shock | `shocks` 32 / 7; `shock` 17 / 5; `impulse` 0 | consistent: `shock` is one shock, `shocks` several (or their paths), responses are `response`/`responses`. No `impulse` | `shocks=True` on `Posterior.forecast` (draw shocks or not); Bartik `shocks` in shift-share |
| Data arguments | `data` 228 / 152; `low`/`high` 26 / 12; `monthly`/`quarterly` 2 / 2; `frame` 9; `panel` 6 / 6 | consistent: `data` is a `Dataset`; `low` and `high` the two datasets of every mixed-frequency tool; `monthly` and `quarterly` are lists of series names in the two monthly-quarterly models (`DynamicFactor`, `MixedFrequencyBVAR`) | `low`/`high` are also a band-pass filter's periods and a uniform prior's bounds |
| Output naming | dialogs: `name` in 220 of 240; Python: results are returned | consistent. Exceptions: `Returns` writes series with a `suffix`; `Call` has `output` (internal) | `DeriveEach.name` is a name *template* (`d{s}`), not "Save as" |

Three findings stand out:

- **intervals:** the code says `alpha` where the dialogs and the result records say `coverage`, and nowcasting says
  `level`. A 68% band given as `alpha=0.32` is unidiomatic, and the same dialog field (`coverage`) is written to code
  as `alpha` for some models and `coverage` for others;
- **simulation counts:** `draws` is already the rule (95 places, and the new `Bootstrap`); the rest are stragglers;
- **`workers=0`** means "this process" in the Solve model dialog and "automatic" in the MCMC and SMC dialogs.

## 2. Result types against the common verbs

174 result types. In the matrix, **O** = defined by the type (method, property or field), **g** = the generic one
`pymetrix.results.attach_verbs` or `views.attach_view_methods` adds, **x** = a stub that raises `NotSupportedError`
naming what to use instead, **.** = absent.

| Verb | O | g | x | absent | Notes |
| --- | --- | --- | --- | --- | --- |
| `summary` | 142 | 1 | 0 | 31 | every `Fitted*` has its own; absent on `IRF`, `FEVD`, `Decomposition`, `Backtest`, `ForecastRound`, `TestResult`, `Solution` and model objects |
| `table` | 33 | 0 | 0 | 141 | on derived results that are grids (`IRF`, `FEVD`, `GeneralisedIRF`, `Decomposition`, survival curves) |
| `to_frame` | 98 | 75 | 0 | 1 | everywhere (generic: a view as a frame); absent only on `Figure`, by design (`.data()`) |
| `plot` | 110 | 15 | 0 | 49 | generic on 15 `Fitted*` (VAR, VECM, FAVAR, PanelVAR, VARMA, ...): the first figure view; absent on `FittedGMM` |
| `forecast` | 27 | 0 | 0 | 147 | see gaps below |
| `predict` | 9 | 0 | 54 | 111 | the stub is deliberate: `predict` is for cross-section estimators |
| `scores` | 8 | 0 | 0 | 166 | **a homonym**: forecast scoring rules (`Backtest`, `NowcastBacktest`, `NowcastDensity`, `QuantileNowcast`), factor scores (`FittedFactorModel`, `FittedPCA`), doubly robust scores (`FittedCausalForest`), nonconformity scores (`ConformalIntervals`) |
| `provenance` | 63 | 0 | 0 | 111 | absent on 19 `Fitted*` types and most derived results except `IRF`, `FEVD` and `CoefficientBootstrap` |
| `params` | 50 | 0 | 25 | 99 | stubs on 24 `Fitted*` types, among them VECM, VARMA, PanelVAR, MS-VAR and the threshold models |
| `_repr_html_` | 68 | 105 | 0 | 1 | everywhere |

The 61 `Fitted*` types (`f` = a dataclass field, `i` = inherited; the finance plugin's types are marked):

| Type | `summary` | `table` | `to_frame` | `plot` | `forecast` | `predict` | `scores` | `provenance` | `params` | `_repr_html_` |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `FittedARDL` (ardl) | O | . | g | O | . | x | . | O | f | O |
| `FittedARFIMA` (spectral) | O | . | O | g | . | x | . | . | f | g |
| `FittedBMA` (bma) | O | . | g | O | O | x | . | O | x | g |
| `FittedBVAR` (bvar) | O | . | i | i | O | x | . | i | O | i |
| `FittedBVARSV` (bvar_sv) | O | . | O | O | . | x | . | . | x | g |
| `FittedBayesARMA` (estimation.bayes_arma) | i | . | i | i | O | i | . | i | f | i |
| `FittedBayesEquation` (estimation.bayes_equation) | O | . | i | i | i | i | . | i | f | i |
| `FittedBridge` (nowcast) | O | . | g | g | . | x | . | O | O | O |
| `FittedCausalForest` (causal_forest) | O | . | O | O | . | O | O | O | O | g |
| `FittedConditionalLogit` (clogit) | O | . | O | O | . | x | . | O | O | g |
| `FittedCopula` (finance: copulas) | O | . | O | O | . | x | . | . | f | g |
| `FittedCoxPH` (survival) | O | . | O | O | . | x | . | O | O | g |
| `FittedCumulativeIncidence` (survival) | O | f | O | O | . | x | . | O | x | g |
| `FittedDCCCopula` (finance: tvcopulas) | O | . | O | O | O | x | . | . | f | g |
| `FittedDNS` (finance: termstructure) | O | . | O | O | O | x | . | . | x | g |
| `FittedDSGEVAR` (models.dsge_var) | O | . | O | g | O | x | . | O | O | O |
| `FittedDisaggregation` (disaggregation) | O | . | g | O | . | x | . | O | f | O |
| `FittedDoubleML` (dml) | O | . | O | O | . | x | . | O | O | g |
| `FittedDurationModel` (parametric_survival) | O | . | O | O | . | O | . | O | O | g |
| `FittedDynamicFactor` (nowcast) | O | . | g | O | . | x | . | O | x | O |
| `FittedEquation` (estimation.fitted) | O | . | O | O | O | O | . | O | f | O |
| `FittedExponentialSmoothing` (ets) | O | . | g | O | O | x | . | O | x | g |
| `FittedFAVAR` (favar) | O | . | O | g | . | x | . | . | x | g |
| `FittedFactorModel` (factors) | O | . | g | g | . | x | O | O | x | O |
| `FittedGMM` (estimation.gmm) | O | . | O | . | . | . | . | O | f | O |
| `FittedHAR` (finance: realized) | O | . | O | O | O | x | . | . | O | g |
| `FittedInteractiveFE` (interactive_fe) | O | . | O | O | . | x | . | O | O | g |
| `FittedKaplanMeier` (survival) | O | f | O | O | . | x | . | O | x | g |
| `FittedLearner` (ext.sklearn) | O | . | g | O | O | O | . | O | x | g |
| `FittedLocalProjection` (projections) | O | O | g | O | . | x | . | O | x | O |
| `FittedMGARCH` (finance: mgarch) | O | . | O | O | O | x | . | . | O | g |
| `FittedMIDAS` (midas) | O | . | g | O | . | x | . | O | f | O |
| `FittedMSVAR` (ms_var) | O | . | O | O | . | x | . | . | x | g |
| `FittedMarkovSwitching` (markov) | O | . | g | O | . | x | . | O | f | O |
| `FittedMixedFrequencyBVAR` (mfbvar) | O | . | g | O | . | x | . | O | O | O |
| `FittedMixedLogit` (mixed_logit) | O | . | O | O | . | O | . | O | O | g |
| `FittedModel` (models.estimation) | O | . | g | g | O | x | . | O | f | O |
| `FittedNestedLogit` (nested_logit) | O | . | O | O | . | O | . | O | O | g |
| `FittedPCA` (factors) | O | . | g | g | . | x | O | O | x | O |
| `FittedPanelVAR` (panelvar) | O | . | O | g | . | x | . | . | x | g |
| `FittedQuantileBridge` (nowcast_quantile) | O | . | g | g | . | x | . | O | O | O |
| `FittedQuantileVAR` (quantile_var) | O | . | O | g | . | x | . | . | x | g |
| `FittedSARIMA` (arima) | O | . | g | O | O | x | . | O | O | g |
| `FittedSTLForecast` (arima) | O | . | g | O | O | x | . | O | O | g |
| `FittedShiftShare` (shiftshare) | O | . | O | O | . | x | . | O | O | g |
| `FittedSmoothLocalProjection` (smooth_lp) | O | . | O | O | . | x | . | . | x | g |
| `FittedSmoothTransitionAR` (smooth_transition) | O | . | O | O | O | x | . | . | x | g |
| `FittedStateSpace` (statespace) | O | . | g | O | O | x | . | O | f | O |
| `FittedSystem` (systems) | O | . | g | O | . | x | . | f | f | O |
| `FittedTVCopula` (finance: tvcopulas) | O | . | O | O | O | x | . | . | f | g |
| `FittedTVPVAR` (tvpvar) | O | . | O | O | . | x | . | . | x | g |
| `FittedTargetedPredictors` (nowcast_targeted) | O | . | g | g | . | x | . | O | x | O |
| `FittedTheta` (arima) | O | . | g | O | O | x | . | O | O | g |
| `FittedThresholdAR` (nonlinear) | O | . | g | O | O | x | . | O | x | g |
| `FittedThresholdVAR` (nonlinear_extra) | O | . | O | g | . | x | . | . | x | g |
| `FittedTransferFunction` (interventions) | O | . | g | O | O | x | . | O | O | g |
| `FittedVAR` (var) | O | . | g | g | O | x | . | O | O | O |
| `FittedVARMA` (varma) | O | . | O | g | . | x | . | . | x | g |
| `FittedVECM` (vecm) | O | . | g | g | O | x | . | O | x | O |
| `FittedVine` (finance: vines) | O | . | O | O | . | x | . | . | x | g |
| `FittedVolSurface` (finance: surface) | O | . | O | O | . | x | . | . | f | g |



**`bootstrap=`** is taken by:

- `FittedVAR.irf`, `.fevd`, `.girf`, `.historical_decomposition`
- `FittedVECM.irf`
- `FittedFAVAR.irf` (a kind string, `"favar"`)
- `LocalProjection.fit`

Methods that make frequentist bands from draws without it:

- `FittedPanelVAR.irf` and `.historical_decomposition`
- `FittedVAR.proxy_svar` and `ProxySVAR.historical_decomposition`
- `FittedMSVAR.irf`, `.fevd` and `.historical_decomposition` (the last four are the bootstrap note's section 7)
- `FittedVAR.conditional_forecast`
- `FittedEquation.forecast`

Bayesian bands
(BVAR, BVAR-SV, TVP-VAR, DSGE posteriors) do not take it, rightly: their bands come from the posterior.

## 3. Defaults that differ for the same concept

| Concept | Defaults found | Verdict |
| --- | --- | --- |
| Band coverage | 68%: BVAR-SV, MS-VAR, TVP-VAR (IRF, FEVD, HD, volatilities, coefficient paths), every GIRF, the Variance decomposition dialog's BVAR-SV/MS-VAR group | **deliberate**: the macro convention for posterior and simulated response bands (one standard deviation; Sims and Zha 1999, Primiceri 2005) |
| | 90%: DSGE posterior and DSGE-VAR IRFs, `FittedBayesEquation.posterior`, nowcast densities, `Backtest.interval_test` and `.evaluation`, `LocalProjection.fit` (`alpha=0.1`), `quantile_process` (`alpha=0.1`), `conformal` (`alpha=0.1`), `FittedDSGEVAR.forecast` (`alpha=0.1`) | **deliberate**: Dynare's `mh_conf_sig=0.9`; central banks' 90% fan charts; local projections and quantile-process plots are reported at 90% in their literatures; conformal prediction's standard example |
| | 95%: VAR, VECM, BVAR and panel-VAR bootstrap bands, every frequentist forecast, coefficient tables, margins, treatment effects, survival curves, the Forecast, Impulse response and Historical decomposition dialogs | **deliberate**: the frequentist default (statsmodels, Stata) |
| Test level | 5% everywhere; 10% for `model_confidence_set` | **deliberate**: Hansen, Lunde and Nason (2011) report 10% and 25% sets |
| Risk level | 99% VaR and expected shortfall (finance); 5% growth at risk | **deliberate**: Basel's VaR level; Adrian, Boyarchenko and Giannone's (2019) 5% quantile. Both are quantile levels, not intervals |
| Draws | `FittedVAR.irf` 500, `FittedVECM.irf` 0 (bands only when asked), `FittedBVAR.irf` None (the posterior's), GIRFs 500, MCMC 5,000-10,000, bootstrap intervals 999, Hansen tests 199-500 | **deliberate**, and pinned by [bootstrap.md](../design/bootstrap.md) ("defaults do not move") |
| Path length | `periods=20` on 40 callables; `FittedPanelVAR.irf` and `.fevd` 10; occasionally binding paths 40; `MaxShare(horizon=40)` | 20 and 40 **deliberate** (occasionally binding regimes need long paths; Barsky and Sims's 40 quarters). Panel VAR's 10 is **minor drift** (Stata's `pvar` default, kept from a translation): leave it, note it in `docs/defaults.md` |
| Seed | `seed=0` on 124 callables; `seed=None` on 23 (all of `models.*`'s MCMC, SMC, NUTS, particle filter, posterior forecasts; `ShapValues`, `StabilityMapping`); the Estimate model, MCMC and SMC dialogs `seed=1` | **drift**: a recorded call with `seed=None` does not replay. Proposed separately (not a rename): `seed=0` in Python, the dialogs following. Results that were random become fixed, so no one's numbers break, but say so in the CHANGELOG |
| Workers | Python `None` (10) or `1` (6), both "in this process"; dialogs `1` (5), or `0` meaning "this process" (Solve model) or "automatic" (MCMC, SMC) | **drift** in meaning, not only in value: `0` must mean one thing. Proposed: `None` in this process everywhere in Python, and an explicit `"auto"`; the dialogs' `0` becomes `"auto"` only where it means that today |

## 4. The conventions

One rule per concept, each the name already most used where it is unambiguous.

1. **Intervals: `coverage` for bands, `alpha` for inference on parameters and tests, `level` for risk quantiles.**
   - `coverage` (0.68, 0.9, 0.95: the probability the band covers) on every band or interval around a *prediction or
     a response path*: forecasts, conditional forecasts, nowcast densities, IRFs, FEVDs, GIRFs, historical
     decompositions, local projections, posterior bands. It is what the dialogs ask for, what the result records
     store, and how macro reports bands ("68% bands"); and it is the same number the user reads off the chart.
   - `alpha` (0.05: the size) on tests and on intervals that invert one about a *parameter or estimand*: coefficient
     tables, margins, treatment effects, hazard ratios, survival curves, confidence sets, `TestResult.reject`. That is
     statsmodels' and the inference literature's usage (`conf_int(alpha=)`), and conformal prediction's (its guarantee
     is 1 - alpha).
   - `level` only for the quantile level of a risk measure (VaR, expected shortfall, growth at risk), as finance and
     the growth-at-risk literature use it.
   - Why not one name everywhere: `alpha` everywhere means 68% bands as `alpha=0.32` and undoing the dialogs' and
     records' `coverage`; `coverage` everywhere means `TestResult.reject(coverage=0.95)`, which reads wrong. The split
     follows a line users already draw: a band versus a test.
2. **Horizons: `periods` for a path's length, `horizon` for one horizon, `horizons` for estimators with one fit per
   horizon.** `periods` on every IRF, FEVD, GIRF and simulation (as `FittedVAR.girf` already does); `horizon` for
   steps ahead (backtests, MaxShare, forecast evaluation, `forecast(horizon=)` shortcuts); `horizons` for local
   projections and growth at risk, where each horizon is a separate regression. Out-of-sample periods stay `span`.
   `h` only as a paper's own symbol (Hamilton's filter).
3. **Simulation: `draws`, `seed`, `workers`, `burn`, `bootstrap`.** `draws` for every count of draws, resamples or
   simulated replications of a statistic; `seed` an int (an `rng` argument only where a `Generator` object is passed
   in); `workers` for processes. A method that makes frequentist bands from resamples takes `bootstrap=` (a
   `Bootstrap` or its kind as a string), and keeps `draws=` and `seed=` as shortcuts that fill a `Bootstrap` whose own
   are `None`, as [bootstrap.md](../design/bootstrap.md) already specifies. `reps` stays only where the thing
   repeated is not a draw: a Monte Carlo study's replications, a bagging ensemble's models, permutation repeats.
4. **Sample: `span` in Python, `start` and `end` in dialogs, `sample` for a dataset's active sample.** Unchanged;
   the dialogs' two boxes write `span=(start, end)`. `start` as an optimiser's starting values becomes
   `start_params` (statsmodels' name), so `start` means a period everywhere (optional, phase 4).
5. **Variables: `series` for the one series a univariate tool models; `variable`/`variables` to pick from a result or
   a multivariate model; `outcome` for an estimator's left-hand side; `dependent` for a model equation's.**
   `SARIMA(series=)` and the 40 data dialogs set the precedent; `variable` keeps its other job, choosing one of
   several (`Backtest.pit(variable=)`, `nowcast(variable=)`, `FEVD.table(variable=)`). Data-taking estimators use
   `outcome` (causal and choice models already do); `y` and `x` stay on functions that take arrays (`ols(y, x)`).
   This is the weakest of the calls (19 functions, little used); the owner may prefer to leave `variable` there.
6. **Regressors: `regressors` for an estimator's right-hand side, `controls` beside a treatment or shock, `exog` for
   exogenous series of a time-series system, `instruments`, `candidates` for sets to choose from.** `covariates`
   becomes `controls`; `predictors` and data-taking estimators' `x` become `regressors`. `endog` (IV and GMM) is the
   endogenous regressors, a different role, and stays; so does `exogenous` in DSGE models.
7. **Shocks: `shock`, `shocks`, `response`, `responses`.** Already consistent; no `impulse`.
8. **Data: `data`, and `low`/`high` for the two datasets of a mixed-frequency tool.** Already consistent.
   `monthly`/`quarterly` stay on the two models that are monthly-quarterly by construction.
9. **Output: `name` is a dialog's "Save as".** Already consistent; `DeriveEach.name` (a template) is the one homonym,
   worth renaming to `template` when that dialog is next touched.

## 5. The rename table

152 renames: 128 Python arguments and settings fields, 24 dialog fields, in 20 groups. Every one keeps the old name
working. The groups, with their weight:

| Group | Rename | Python / dialogs | Value converted | Keyword uses: examples, docs, tests | Risk |
| --- | --- | --- | --- | --- | --- |
| I1 | band methods `alpha` → `coverage` | 17 / 2 | yes, 1 - x | 0, 14, 15 | **high**: `var.irf(alpha=)` is in user scripts and saved projects' recorded calls |
| I2 | forecasts `alpha` → `coverage` | 19 / 0 | yes, 1 - x | 0, 15, 2 | **high**: the most used verb; every forecasting script |
| I3 | nowcast densities `level` → `coverage` | 8 / 0 | no | 0, 6, 0 | low: new code; `NowcastDensity.level` is a saved field |
| I4 | parameter intervals `level` → `alpha` | 4 / 2 | yes, 1 - x (`CoefficientPlot`: 1 - x/100) | 1, 3, 4 | **medium**: `coefficient_figure(level=0.9)` is in `examples/gallery/chart_gallery.ipynb` |
| I5 | `vine_copula(level=)` → `alpha` | 1 / 0 | no | 0, 1, 0 | low |
| I6 | `specification_grid(level=)` → `diagnostics_alpha` | 2 / 0 | no | 0, 2, 0 | low |
| H1 | GIRFs `horizons` → `periods` | 5 / 1 | no | 0, 5, 23 | low (tests only) |
| H2 | finance forecasts `h` → `horizon` | 3 / 0 | no | 0, 1, 0 | low |
| H3 | `sensitivity.irf(h=)` → `horizon` | 1 / 0 | no | 0, 2, 9 | low |
| S1 | bootstrap `reps` → `draws` | 8 / 4 | no | 4, 6, 17 | **medium**: `spa`, `model_confidence_set`, `stepm` and `linearity_test` in `examples/forecasting/F2` and `F6` |
| S2 | copulas `n_boot` → `draws` | 8 / 0 | no | 0, 6, 12 | low |
| S3 | `ThirdOrderSolution.irf(replications=)` → `draws` | 1 / 0 | no | 0, 1, 1 | low |
| S4 | panel unit-root tests `replications` → `draws` | 4 / 0 | no | 0, 6, 0 | low (settings: `FIELD_ALIASES`) |
| S5 | Perron's `reps` → `draws` | 2 / 0 | no | 0, 1, 1 | low |
| R1 | data-taking estimators `y` → `outcome` | 8 / 4 | no | 0, 0, 2 | low (used positionally) |
| R2 | data-taking estimators `x` → `regressors` | 8 / 4 | no | 0, 0, 2 | low |
| R3 | `covariates` → `controls` | 3 / 2 | no | 0, 1, 4 | low |
| R4 | `predictors` → `regressors` | 2 / 1 | no | 0, 0, 0 | low |
| V1 | univariate tools `variable` → `series` | 19 / 4 | no | 0, 0, 0 | low use, but the most churn for the least gain: optional |
| P1 | optimiser `start` → `start_params` | 5 / 0 | no | 0, 9, 11 | low; optional |

Top ten by impact (uses outside `src/`, how widely the verb is used, saved calls affected):

1. I2 `forecast(alpha=)` → `coverage` on 19 forecast methods (`FittedEquation`, `FittedVAR`, `FittedSARIMA`, ...).
2. I1 `FittedVAR.irf`, `.fevd`, `.girf`, `.historical_decomposition`, `.proxy_svar` `alpha` → `coverage`.
3. I1 the rest of the VAR family (VECM, BVAR, FAVAR, panel VAR, proxy SVAR) and `LocalProjection.fit` (`alpha=0.1` →
   `coverage=0.9`), with the Local projection and Proxy SVAR dialogs.
4. S1 `spa`, `model_confidence_set`, `stepm`, `Backtest.spa` `reps` → `draws` (in the forecasting course notebooks).
5. I4 `coefficient_figure(level=0.95)` → `alpha=0.05`, and the Coefficient plot dialog's `'95'`.
6. H1 the GIRFs' `horizons` → `periods` (`generalised_irf` and four `girf` methods, one dialog).
7. I3 `nowcast_density(level=)` → `coverage` on five nowcasting models and `NowcastDensity`.
8. S1 `gregory_hansen`, `FittedThresholdAR.linearity_test`, `treatment_effect` `reps` → `draws`, four dialogs.
9. R1/R2 `cointegrating_regression`, `gregory_hansen`, `kernel_regression`, mean group, CCE and spatial models
   `y`/`x` → `outcome`/`regressors`, four dialogs.
10. S2 the copulas' `n_boot` → `draws` (eight functions in the finance plugin).

**How each kind of rename is carried** (the column "Migration" below):

- *`renamed_arguments` only*: a keyword on a function that is not recorded. The old keyword warns.
- *`renamed_arguments` + `call_migration`*: a recorded call (`@api`). Its schema version goes up by one and a
  `call_migration` turns old saved arguments into new, as `backtest`'s `target` did (version 2).
- *on `__init__` + `codec.FIELD_ALIASES`*: a settings or record class saved by its fields.
- *dialog-step `migration`*: a dialog field; its `schema_version` goes up and `registry.migration` maps the old
  field.
- *converting*: the value changes too (`alpha=0.05` is `coverage=0.95`). `renamed_arguments` renames only, so phase 0
  extends it to take `old=(new, convert)`; the `call_migration` converts the same way. Saved results are not
  affected: their records already store `coverage`.

The full table (`where` is the module path under `pymetrix`, or `pymetrix_finance:` for the finance plugin):

| Group | Where | Rename | Migration |
| --- | --- | --- | --- |
| I1 | `var.FittedVAR.irf` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I1 | `var.FittedVAR.fevd` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I1 | `var.FittedVAR.girf` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I1 | `var.FittedVAR.historical_decomposition` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I1 | `var.FittedVAR.proxy_svar` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I1 | `var.FittedVAR.conditional_forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I1 | `vecm.FittedVECM.irf` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I1 | `bvar.FittedBVAR.irf` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I1 | `bvar.FittedBVAR.conditional_forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I1 | `favar.FittedFAVAR.irf` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` only |
| I1 | `panelvar.FittedPanelVAR.irf` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` only |
| I1 | `panelvar.FittedPanelVAR.historical_decomposition` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I1 | `proxy.ProxySVAR.historical_decomposition` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I1 | `projections.LocalProjection.fit` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I1 | `projections.LocalProjection.fit_smooth` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I1 | `smooth_lp.fit_smooth` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` only |
| I1 | `proxy.proxy_svar` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` only |
| I2 | `var.FittedVAR.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I2 | `vecm.FittedVECM.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I2 | `bvar.FittedBVAR.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I2 | `estimation.fitted.FittedEquation.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I2 | `estimation.bayes_arma.FittedBayesARMA.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` only |
| I2 | `statespace.FittedStateSpace.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I2 | `ets.FittedExponentialSmoothing.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I2 | `arima.FittedSARIMA.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I2 | `arima.FittedTheta.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I2 | `arima.FittedSTLForecast.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I2 | `bma.FittedBMA.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I2 | `nonlinear.FittedThresholdAR.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I2 | `smooth_transition.FittedSmoothTransitionAR.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I2 | `interventions.FittedTransferFunction.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I2 | `ext.sklearn.FittedLearner.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I2 | `models.dsge_var.FittedDSGEVAR.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I2 | `estimation.timeseries.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` only |
| I2 | `estimation.timeseries.GARCH.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` only |
| I2 | `ext.arch.forecast` | `alpha` → `coverage` (value 1 − x) | converting `renamed_arguments` only |
| I3 | `nowcast.FittedBridge.nowcast_density` | `level` → `coverage` | `renamed_arguments` + `call_migration` |
| I3 | `nowcast.FittedDynamicFactor.nowcast_density` | `level` → `coverage` | `renamed_arguments` + `call_migration` |
| I3 | `midas.FittedMIDAS.nowcast_density` | `level` → `coverage` | `renamed_arguments` only |
| I3 | `mfbvar.FittedMixedFrequencyBVAR.nowcast_density` | `level` → `coverage` | `renamed_arguments` + `call_migration` |
| I3 | `nowcast_targeted.FittedTargetedPredictors.nowcast_density` | `level` → `coverage` | `renamed_arguments` + `call_migration` |
| I3 | `mfbvar.FittedMixedFrequencyBVAR.monthly` | `level` → `coverage` | `renamed_arguments` only |
| I3 | `nowcast.NowcastDensity` | `level` → `coverage` | `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| I3 | `nowcast.NowcastDensity.interval` | `level` → `coverage` | `renamed_arguments` only |
| I4 | `figures.coefficient_figure` | `level` → `alpha` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I4 | `dml.dml_sensitivity` | `level` → `alpha` (value 1 − x) | converting `renamed_arguments` + `call_migration` |
| I4 | `dml.FittedDoubleML.sensitivity` | `level` → `alpha` (value 1 − x) | converting `renamed_arguments` only |
| I4 | `dml.DoubleMLSensitivity` | `level` → `alpha` (value 1 − x) | converting `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| I5 | `pymetrix_finance:vines.vine_copula` | `level` → `alpha` | `renamed_arguments` + `call_migration` |
| I6 | `sensitivity.specification_grid` | `level` → `diagnostics_alpha` | `renamed_arguments` + `call_migration` |
| I6 | `sensitivity.SpecificationResults` | `level` → `diagnostics_alpha` | `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| H1 | `girf.generalised_irf` | `horizons` → `periods` | `renamed_arguments` only |
| H1 | `ms_var.FittedMSVAR.girf` | `horizons` → `periods` | `renamed_arguments` + `call_migration` |
| H1 | `nonlinear.FittedThresholdAR.girf` | `horizons` → `periods` | `renamed_arguments` + `call_migration` |
| H1 | `nonlinear_extra.FittedThresholdVAR.girf` | `horizons` → `periods` | `renamed_arguments` + `call_migration` |
| H1 | `smooth_transition.FittedSmoothTransitionAR.girf` | `horizons` → `periods` | `renamed_arguments` + `call_migration` |
| H2 | `pymetrix_finance:realized.FittedHAR.forecast` | `h` → `horizon` | `renamed_arguments` only |
| H2 | `pymetrix_finance:termstructure.FittedDNS.forecast` | `h` → `horizon` | `renamed_arguments` only |
| H2 | `pymetrix_finance:yields.YieldCurve.forecast` | `h` → `horizon` | `renamed_arguments` only |
| H3 | `sensitivity.irf` | `h` → `horizon` | `renamed_arguments` only |
| S1 | `stats.evaluation.spa` | `reps` → `draws` | `renamed_arguments` only |
| S1 | `stats.evaluation.model_confidence_set` | `reps` → `draws` | `renamed_arguments` only |
| S1 | `stats.evaluation.stepm` | `reps` → `draws` | `renamed_arguments` only |
| S1 | `forecasting.Backtest.spa` | `reps` → `draws` | `renamed_arguments` + `call_migration` |
| S1 | `cointegrating_regression.gregory_hansen` | `reps` → `draws` | `renamed_arguments` + `call_migration` |
| S1 | `nonlinear.FittedThresholdAR.linearity_test` | `reps` → `draws` | `renamed_arguments` only |
| S1 | `treatment.treatment_effect` | `reps` → `draws` | `renamed_arguments` + `call_migration` |
| S1 | `treatment.TreatmentEffect` | `reps` → `draws` | `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| S2 | `pymetrix_finance:copulas.copula` | `n_boot` → `draws` | `renamed_arguments` + `call_migration` |
| S2 | `pymetrix_finance:copulas.compare_copulas` | `n_boot` → `draws` | `renamed_arguments` + `call_migration` |
| S2 | `pymetrix_finance:copulas.FittedCopula.goodness_of_fit` | `n_boot` → `draws` | `renamed_arguments` only |
| S2 | `pymetrix_finance:vines.vine_copula` | `n_boot` → `draws` | `renamed_arguments` + `call_migration` |
| S2 | `pymetrix_finance:vines.FittedVine.goodness_of_fit` | `n_boot` → `draws` | `renamed_arguments` only |
| S2 | `pymetrix_finance:copulas.gof_test` | `n_boot` → `draws` | `renamed_arguments` only |
| S2 | `pymetrix_finance:copulas.multiplier_test` | `n_boot` → `draws` | `renamed_arguments` only |
| S2 | `pymetrix_finance:vines.vine_gof_test` | `n_boot` → `draws` | `renamed_arguments` only |
| S4 | `stats.panel_cointegration.Pedroni` | `replications` → `draws` | `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| S4 | `stats.panel_cointegration.Westerlund` | `replications` → `draws` | `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| S4 | `stats.panel_tests.CIPS` | `replications` → `draws` | `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| S4 | `stats.panel_tests.ImPesaranShin` | `replications` → `draws` | `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| S5 | `stats.unit_root_extra.PerronBreak` | `reps` → `draws` | `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| S5 | `stats.unit_root_extra.perron_simulated` | `reps` → `draws` | `renamed_arguments` only |
| S3 | `models.third_order.ThirdOrderSolution.irf` | `replications` → `draws` | `renamed_arguments` only |
| R1 | `cointegrating_regression.cointegrating_regression` | `y` → `outcome` | `renamed_arguments` + `call_migration` |
| R1 | `cointegrating_regression.gregory_hansen` | `y` → `outcome` | `renamed_arguments` + `call_migration` |
| R1 | `nonparametric.kernel_regression` | `y` → `outcome` | `renamed_arguments` + `call_migration` |
| R1 | `panel_time_series.mean_group` | `y` → `outcome` | `renamed_arguments` + `call_migration` |
| R1 | `panel_time_series.pooled_mean_group` | `y` → `outcome` | `renamed_arguments` + `call_migration` |
| R1 | `panel_time_series.cce` | `y` → `outcome` | `renamed_arguments` + `call_migration` |
| R1 | `spatial.spatial_regression` | `y` → `outcome` | `renamed_arguments` + `call_migration` |
| R1 | `spatial.spatial_diagnostics` | `y` → `outcome` | `renamed_arguments` + `call_migration` |
| R2 | `cointegrating_regression.cointegrating_regression` | `x` → `regressors` | `renamed_arguments` + `call_migration` |
| R2 | `cointegrating_regression.gregory_hansen` | `x` → `regressors` | `renamed_arguments` + `call_migration` |
| R2 | `nonparametric.kernel_regression` | `x` → `regressors` | `renamed_arguments` + `call_migration` |
| R2 | `panel_time_series.mean_group` | `x` → `regressors` | `renamed_arguments` + `call_migration` |
| R2 | `panel_time_series.pooled_mean_group` | `x` → `regressors` | `renamed_arguments` + `call_migration` |
| R2 | `panel_time_series.cce` | `x` → `regressors` | `renamed_arguments` + `call_migration` |
| R2 | `spatial.spatial_regression` | `x` → `regressors` | `renamed_arguments` + `call_migration` |
| R2 | `spatial.spatial_diagnostics` | `x` → `regressors` | `renamed_arguments` + `call_migration` |
| R3 | `treatment.treatment_effect` | `covariates` → `controls` | `renamed_arguments` + `call_migration` |
| R3 | `treatment.TreatmentEffect` | `covariates` → `controls` | `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| R3 | `staggered.staggered_did` | `covariates` → `controls` | `renamed_arguments` + `call_migration` |
| V1 | `count_series.acd` | `variable` → `series` | `renamed_arguments` + `call_migration` |
| V1 | `count_series.ach` | `variable` → `series` | `renamed_arguments` + `call_migration` |
| V1 | `count_series.inar` | `variable` → `series` | `renamed_arguments` + `call_migration` |
| V1 | `count_series.poisson_autoregression` | `variable` → `series` | `renamed_arguments` + `call_migration` |
| V1 | `count_series.SeriesModel` | `variable` → `series` | `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| V1 | `diffusion.diffusion` | `variable` → `series` | `renamed_arguments` + `call_migration` |
| V1 | `garch_in_mean.garch_in_mean` | `variable` → `series` | `renamed_arguments` + `call_migration` |
| V1 | `nonlinear_extra.bilinear` | `variable` → `series` | `renamed_arguments` + `call_migration` |
| V1 | `nonparametric.kde` | `variable` → `series` | `renamed_arguments` + `call_migration` |
| V1 | `nonparametric.KernelDensity` | `variable` → `series` | `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| V1 | `nonparametric.nonparametric_autoregression` | `variable` → `series` | `renamed_arguments` + `call_migration` |
| V1 | `nonparametric.semiparametric_garch` | `variable` → `series` | `renamed_arguments` + `call_migration` |
| V1 | `nonparametric.SemiparametricGARCH` | `variable` → `series` | `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| V1 | `spectral.arfima` | `variable` → `series` | `renamed_arguments` + `call_migration` |
| V1 | `spectral.gph` | `variable` → `series` | `renamed_arguments` + `call_migration` |
| V1 | `spectral.local_whittle` | `variable` → `series` | `renamed_arguments` + `call_migration` |
| V1 | `spectral.periodogram` | `variable` → `series` | `renamed_arguments` + `call_migration` |
| V1 | `spectral.spectrum` | `variable` → `series` | `renamed_arguments` + `call_migration` |
| V1 | `spectral.Spectrum` | `variable` → `series` | `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| P1 | `estimation.methods.OLS` | `start` → `start_params` | `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| P1 | `estimation.ml.ML` | `start` → `start_params` | `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| P1 | `estimation.gmm.GMM` | `start` → `start_params` | `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| P1 | `estimation.gmm.MomentGMM` | `start` → `start_params` | `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| P1 | `estimation.methods.IV` | `start` → `start_params` | `renamed_arguments` on `__init__` + `codec.FIELD_ALIASES` |
| P1 | `systems.System.fit` | `start` → `start_params` | `renamed_arguments` + `call_migration` |
| P1 | `statespace.StateSpace.fit` | `start` → `start_params` | `renamed_arguments` + `call_migration` |
| I1 | dialog FitLocalProjection (pymetrix:fit_local_projection) | `alpha` → `coverage` (value 1 − x) | dialog-step `migration` |
| I1 | dialog ProxySVARCommand (pymetrix:proxy_svar) | `alpha` → `coverage` (value 1 − x) | dialog-step `migration` |
| I4 | dialog CoefficientPlot (pymetrix:coefficient_plot) | `level` → `alpha` (value 1 − x/100) | dialog-step `migration` |
| I4 | dialog DoubleMLSensitivityAnalysis (pymetrix:double_ml_sensitivity_analysis) | `level` → `alpha` (value 1 − x) | dialog-step `migration` |
| H1 | dialog GeneralisedImpulseResponses (pymetrix:generalised_impulse_responses) | `horizons` → `periods` | dialog-step `migration` |
| S1 | dialog CompareManyForecasts (pymetrix:compare_many_forecasts) | `reps` → `draws` | dialog-step `migration` |
| S1 | dialog SuperiorPredictiveAbility (pymetrix:superior_predictive_ability) | `reps` → `draws` | dialog-step `migration` |
| S1 | dialog GregoryHansenTest (pymetrix:gregory_hansen_test) | `reps` → `draws` | dialog-step `migration` |
| S1 | dialog PropensityWeighting (pymetrix:propensity_weighting) | `reps` → `draws` | dialog-step `migration` |
| R1 | dialog FitCointegratingRegression (pymetrix:fit_cointegrating_regression) | `y` → `outcome` | dialog-step `migration` |
| R1 | dialog FitKernelRegression (pymetrix:fit_kernel_regression) | `y` → `outcome` | dialog-step `migration` |
| R1 | dialog FitPanelMeanGroup (pymetrix:fit_panel_mean_group) | `y` → `outcome` | dialog-step `migration` |
| R1 | dialog GregoryHansenTest (pymetrix:gregory_hansen_test) | `y` → `outcome` | dialog-step `migration` |
| R2 | dialog FitCointegratingRegression (pymetrix:fit_cointegrating_regression) | `x` → `regressors` | dialog-step `migration` |
| R2 | dialog FitKernelRegression (pymetrix:fit_kernel_regression) | `x` → `regressors` | dialog-step `migration` |
| R2 | dialog FitPanelMeanGroup (pymetrix:fit_panel_mean_group) | `x` → `regressors` | dialog-step `migration` |
| R2 | dialog GregoryHansenTest (pymetrix:gregory_hansen_test) | `x` → `regressors` | dialog-step `migration` |
| R3 | dialog FitStaggeredDiD (pymetrix:fit_staggered_did) | `covariates` → `controls` | dialog-step `migration` |
| R3 | dialog PropensityWeighting (pymetrix:propensity_weighting) | `covariates` → `controls` | dialog-step `migration` |
| R4 | dialog FitGrowthAtRisk (pymetrix:fit_growth_at_risk) | `predictors` → `regressors`; removed in 0.1.0a31 with `growth_at_risk`, which `at_risk` and the dialog FitAtRisk (pymetrix:fit_at_risk) replaced outright | none (no migration) |
| V1 | dialog FitBilinear (pymetrix:fit_bilinear) | `variable` → `series` | dialog-step `migration` |
| V1 | dialog FitKernelDensity (pymetrix:fit_kernel_density) | `variable` → `series` | dialog-step `migration` |
| V1 | dialog LongMemory (pymetrix:long_memory) | `variable` → `series` | dialog-step `migration` |
| V1 | dialog SpectralAnalysis (pymetrix:spectral_analysis) | `variable` → `series` | dialog-step `migration` |

Two things the table does not change, on purpose: the dialogs whose fields are already canonical (Forecast, Impulse
responses, Historical decomposition and Variance decomposition ask for `coverage`) keep their fields and saved steps
as they are, and only the code they write changes (`coverage=0.95` instead of `alpha=0.05`); and result records,
which already store `coverage`, need no `FIELD_ALIASES`.

## 6. Verbs to add (additive only)

Nothing here renames or removes; each is a method that returns what the type's views already hold.

| Verb | Add to | What it returns |
| --- | --- | --- |
| `provenance` | the 11 core `Fitted*` types without it: `FittedBVARSV`, `FittedMSVAR`, `FittedTVPVAR`, `FittedFAVAR`, `FittedPanelVAR`, `FittedQuantileVAR`, `FittedVARMA`, `FittedThresholdVAR`, `FittedSmoothTransitionAR`, `FittedSmoothLocalProjection`, `FittedARFIMA`; then the finance plugin's 8 (`FittedCopula`, `FittedDCCCopula`, `FittedDNS`, `FittedHAR`, `FittedMGARCH`, `FittedTVCopula`, `FittedVine`, `FittedVolSurface`) | the `Provenance` their fit makes, as `FittedVAR`'s; it also gives them the Provenance view and `method["bootstrap"]` |
| `provenance` | band results that lack it, as `IRF` and `FEVD` have it: `GeneralisedIRF`, `ProxySVAR`, `PanelDecomposition`, `NowcastDensity`, `QuantileNowcast`; the treatment results (`DiD`, `EventStudy`, `RDD`, `SyntheticControl`, `SyntheticDiD`, `StaggeredDiD`, `TreatmentEffect`, `BaconDecomposition`) | the estimate's provenance, with the band's method |
| `summary` | `IRF`, `FEVD`, `Decomposition`, `ForecastRound`, `SteadyState`, `ParameterSet`, `ModelCheck`, `MeasurementMap` (they have `table()` and no `summary()`); `Backtest` | `table()` with its defaults (for `Backtest`, its evaluation table), so every result answers `summary()` |
| `params` | `FittedVECM`, `FittedVARMA`, `FittedPanelVAR`, `FittedQuantileVAR`, `FittedThresholdAR`, `FittedThresholdVAR`, `FittedSmoothTransitionAR`, `FittedMSVAR` (by regime) | a `PointEstimate`, replacing the stub; these have coefficient vectors |
| `bootstrap=` | `FittedPanelVAR.irf` and `.historical_decomposition`, `FittedVAR.conditional_forecast`, `FittedEquation.forecast`; `FittedMSVAR` and the proxy SVAR as [bootstrap.md](../design/bootstrap.md) section 7 plans | bands from the common engine; `bootstrap=None` keeps today's bands bit for bit |
| `plot` | `FittedGMM` | the generic first figure, once it has one (a coefficient plot) |

**Not to add, and why:**

- `predict` stays a stub on time-series estimators: `forecast` is their verb, and the stub names it.
- `scores` is not added anywhere else. It is a homonym (forecast scoring rules, factor scores, doubly robust scores,
  nonconformity scores), each the standard name in its field; adding it more widely would spread the ambiguity. New
  forecast-evaluation results take `scores` for scoring rules; nothing else does.
- `table` is not added to estimates: `summary()` and `to_frame(view)` cover them; `table(...)` is for derived grids
  that take a selector (`IRF.table(shock=)`, `FEVD.table(variable=)`).
- `forecast` is missing on `FittedVARMA`, `FittedPanelVAR`, `FittedMSVAR`, `FittedTVPVAR`, `FittedBVARSV`,
  `FittedQuantileVAR`, `FittedThresholdVAR`, `FittedFAVAR`, `FittedARFIMA`, `FittedMarkovSwitching` and `FittedARDL`.
  These are features (each needs its model's forecast), not vocabulary: they belong in `docs/known-gaps.md`, not here.

## 7. Defaults to leave as they are

- **68% bands** for BVAR-SV, MS-VAR, TVP-VAR and every GIRF: the macro convention for posterior and simulated
  responses. Changing them to 95% would change every chart these users compare with published ones.
- **90%** for DSGE posteriors and DSGE-VAR (Dynare's default), nowcast densities (central banks' fan charts), local
  projections, quantile processes and conformal intervals (their literatures), and backtest interval tests.
- **95%** for frequentist bands, forecasts, coefficients, margins and treatment effects (statsmodels, Stata).
- **10%** for the model confidence set (Hansen, Lunde and Nason); **99%** VaR (Basel); **5%** growth at risk.
- **Draws** as [bootstrap.md](../design/bootstrap.md) pins them (`FittedVAR.irf` 500, `FittedVECM.irf` 0, Bayesian
  `None` = the posterior's), and each method's own simulation counts.
- **`periods=20`**, 40 for occasionally binding paths and `MaxShare`, and the panel VAR's 10 (Stata's `pvar`; worth a
  line in `docs/defaults.md`, not a change).
- **`span`** in Python with **`start`/`end`** in dialogs: one concept shown two ways, deliberately.

Two defaults are drift and are proposed for a separate, owner-approved change (they alter behaviour, so they are not
part of the renames): `seed=None` to `seed=0` on the 23 callables in `models.*` and elsewhere (and the three dialogs'
`seed=1`), and one meaning for `workers` (`None` = this process, `"auto"` = choose), with the MCMC and SMC dialogs'
`0` becoming `"auto"`.

## 8. Enforcement: `tests/test_api_conventions.py`

Modelled on [tests/test_target_renames.py](../../tests/test_target_renames.py), but general. It is in this branch,
skipped (`pytest.mark.skip(reason="awaiting approval of docs/notes/api-conventions.md")`), and passes when the skip is
removed, so it can be turned on the day this note is approved, before any rename lands.

- **What it walks:** every public module of `pymetrix` and of installed `pymetrix_*` plugins (`pkgutil`, not only
  `__all__`), every public function, class and method in them, and every dialog's fields (`form_spec`). Result
  constructors (`Fitted*`) are left out: fits make them, users do not call them.
- **The rules:** `NEVER`, names that are never canonical (`n_boot`, `n_draws`, `replications`, `random_state`,
  `n_jobs`, `nahead`, `ci`, `conf`, `covariates`, `predictors`, `impulse`, `burnin`, ...), each with its
  replacement; and `BY_ROLE`, names that are wrong on a kind of callable (`alpha` or `level` on `irf`, `fevd`, `girf`,
  `forecast`, `nowcast_density`, `fit`; `horizons` on a GIRF; `h` on `forecast` or `irf`; `reps` anywhere).
- **The allow-lists:** `ALLOWED`, the deliberate exceptions, each keyed by `module.Qualname` and argument and
  carrying its reason (conformal `alpha`, `MonteCarlo.reps`, `Bagging.reps`, permutation-importance `reps`, the
  causal forest's `blp(covariates=)`); and `PROPOSED`, this note's 152 renames as `(group, where, old, new)`. A
  proposed rename is tolerated until its group is listed in `LANDED`.
- **The checks:** (1) no rule hit outside the allow-lists, so new code with a non-canonical name fails, with the
  canonical name in the message; (2) for each landed group, the new name is in the signature, the old one is not, and
  the old one is a deprecated alias: `renamed_arguments` gains a `__renamed__` attribute (`{old: new}`) for this
  (phase 0), and dialog fields are checked by name; (3) every `ALLOWED` entry still exists, so the list shrinks with
  the code.
- Run today with the skip removed, the rules find 85 hits, all in `PROPOSED`; the other 67 proposed renames are
  context-specific (`y`/`x`, `variable`/`series`, `level` → `alpha`, `start`) and are checked once landed.

Saved projects and recorded calls are tested per group as `test_target_renames.py` does: a value saved under the old
name decodes, an old dialog step opens, an old recorded call replays to the same numbers.

## 9. Effort and order

About seven working days, in five phases, each a separate PR that lands its group(s) in `LANDED`:

| Phase | Content | Effort | Why this order |
| --- | --- | --- | --- |
| 0 | `renamed_arguments` takes `old=(new, convert)` and records `__renamed__`; a `call_migration` helper for renamed or converted arguments; enable the enforcement test | 0.5 day | everything else uses it; the test stops new drift at once |
| 1 | Plain, low-use renames: H1, H2, H3, S2-S5, R3, R4, I5, I6 (32 Python, 4 dialog) | 1 day | no value conversion, few users; proves the pattern |
| 2 | S1 (`reps` → `draws`, the forecasting notebooks F2 and F6) and R1/R2 (`y`/`x` → `outcome`/`regressors`, four dialogs) | 1 day | dialog-step migrations; examples to update and re-run |
| 3 | The intervals: I3 (nowcasts, no conversion), then I1, I2, I4 (converting), with the dialogs' generated code, the docs' 38 keyword uses and the gallery notebook | 2 days | the most used and the riskiest; its call migrations convert values, so it goes once phase 0 is proven |
| 4 | Optional, owner's choice: V1 (`variable` → `series`), P1 (`start` → `start_params`) | 1 day | least gain per rename |
| + | Verbs (section 6): `provenance` and `summary` first, `params` and `bootstrap=` after | 1.5 days | additive, any time; `provenance` first because the bootstrap reports rely on it |

The deprecated names stay for at least two minor releases with a `DeprecationWarning`, as `target` does; the forecast
and band `alpha` (I1, I2) may start with a `PendingDeprecationWarning` for one release, since they are in most users'
scripts.

## Appendix: reproducing the audit

The inventory was made with small scripts outside the repository; the enforcement test contains the same walk
(`public_callables()`, `dialog_fields()`), and `violations(pending=False)` lists every rule hit. The counts in
section 1 de-duplicate callables by their defining function, count dialog fields per dialog, and leave out the
homonyms named in the table.
