# Temporal disaggregation and mixed-frequency econometrics: gap analysis of an outside proposal

Research note, 19 December 2026 · pymetrix `main` at efbd2e5 (0.1.0a30) · extension API as in `src/pymetrix/extension.py`.
Status: **research only, no code changed.** Follow-up: the Stage 0 design note, `docs/design/temporal-disaggregation-stage0.md`, which answers the fuller development brief in `docs/design/temporal-disaggregation-and-mixed-frequency.md`.

## 0. Summary

An outside proposal (written without looking at the repository) asks for a large temporal-disaggregation and
mixed-frequency programme: classical disaggregation, multivariate reconciliation, mixed-frequency state-space models,
conditional simulation, temporal aggregation of econometric models, and evaluation diagnostics. This note checks each
item against what pymetrix already has.

**pymetrix already has most of the proposal's "essential" first stage.** Core `TemporalDisaggregation` covers every
classical method the proposal lists except the regularised and sparse ones. It has any aggregation matrix (so
calendar and fiscal years can be mixed), soft constraints and extrapolation. Core `reconcile` and `solve_balancing`
do two-way multivariate Denton and least-squares balancing. `MixedFrequencyBVAR`, `DynamicFactor` (statsmodels'
`DynamicFactorMQ`), `MIDAS`, a general equation-written `StateSpace` with an exact diffuse Kalman filter, and a mature
nowcast, backtest and real-time toolchain are all in core. The official-statistics plugin composes these into a QNA
compilation round that has been checked against the IMF QNA Manual.

**Count of the 71 proposal items classified in section 2:** 25 present, 20 partial, 26 absent.

**The real gaps are:**

1. **Validation against an outside implementation.** `docs/known-gaps.md` and `docs/validation.md` both say the
   disaggregation and reconciliation checks are against formulas written in the tests, not against R tempdisagg or
   any other package. Given the owner's consolidation and QA direction, this is the first thing to fix.
2. **Uncertainty for a disaggregated path:** standard errors, intervals and conditional draws of the series. Today
   only the coefficient covariance is reported.
3. **Pseudo-disaggregation and interpolation-bias diagnostics**, and the circularity (indicator-overlap) check.
4. **Small follow-ups in the official-stats plugin.** Its floor is now 0.1.0a30, but `BENCHMARKING` still leaves out
   `cholette-dagum`, and the app's help text still lists it as "Not yet".
5. **Long-term research items:** mixed-frequency ECMs, temporal aggregation of ARMA and VAR models, multivariate
   (Di Fonzo) Chow-Lin, and stochastic, covariance-weighted cross-temporal reconciliation.

**Recommendation.** Do not adopt the proposal's per-method classes or its five new subpackages. Extend the existing
`TemporalDisaggregation` / `FittedDisaggregation` / `reconcile` / `solve_balancing` objects and conventions. Spend the
next increment on validation and on uncertainty for the existing methods. The distinctive research items should be
treated as a separate, opt-in programme.

---

## 1. Inventory: what exists, where

### 1.1 Core (`src/pymetrix`)

| Area | Where | What it does | How it is checked |
|---|---|---|---|
| Temporal disaggregation | `disaggregation.py`: `TemporalDisaggregation` (spec, frozen dataclass), `.fit(low, high, aggregation=None, span=None)` → `FittedDisaggregation` | Methods `chow-lin` (AR(1), rho by ML), `chow-lin-minrss`, `fernandez`, `litterman`, `litterman-minrss`, `denton` (proportional Denton-Cholette), `denton-additive`, `cholette-dagum`. Formula interface `"gdp ~ ip + emp"`. `conversion` = sum / average / first / last. Any aggregation matrix C (`aggregation_matrix`, `conversion_matrix`), which allows calendar and fiscal years together, overlapping or not. Soft constraints (`soft=`, an sd per low-frequency value). First or seasonal differences for Denton, with `level_penalty`. `rho_bounds` (default [0, 0.999] as in tempdisagg) with a note when rho is at the bound. Extrapolation past the last benchmark for the regression methods and Cholette-Dagum. Provenance on the result. | `tests/test_disaggregation.py` (Chow-Lin GLS step against statsmodels GLS at fixed rho; Denton closed form). `tests/test_disaggregation_extensions.py` (aggregation matrices, fiscal years, soft constraints, against independent NumPy formulas). `tests/test_disaggregation_cholette_dagum.py` (KKT system; rho → 1 gives Denton; error decays at rho^k). `tests/test_qna_manual_examples.py`: **IMF QNA Manual 2017 Example 6.2 (proportional Denton) and Example 6.3 (proportional Cholette-Dagum), to the decimals printed**. **Not checked against R tempdisagg** (`docs/known-gaps.md` §"Temporal disaggregation and reconciliation"; `docs/validation.md` "Disaggregation"). |
| Result object | `FittedDisaggregation`: `.series`, `.params`, `.cov`, `.rho`, `.gaps`, `.check`, `.summary()` (Table), `.plot()` (Figure), `.provenance`, `_repr_html_` | Coefficient table with t and p values, method notes, rho and criterion, bias for Cholette-Dagum, soft-constraint misses | As above |
| Reconciliation | `reconciliation.py`: `reconcile(data, components, total, low=None, fixed=, method=, conversion=, weights=)` → `Reconciliation` (`.adjustments`, `.frame`, `.total_gaps`, `.low_gaps`, `.check`, `.diagnostics()`, `.summary()`, `.plot()`). `solve_balancing(criterion, constraints, initial, weights=, fixed=)` for any linear constraints. Recorded as `@api("pymetrix:reconcile")`. | Two-way reconciliation: components add up to a high-frequency total and meet their own low-frequency totals. Multivariate Denton (Di Fonzo and Marini 2011), proportional or additive; least-squares balancing (Stone, Champernowne and Meade); weighted. Fixed components. Contradictory constraints reported, not spread. Exact null-space solution. | `tests/test_reconcile_weighted.py`, `tests/test_qa_seasonal_reconcile.py`, `tests/test_dfm_news_reconcile.py`; formulas only. Known gaps: exact constraints only, no covariances, no RAS, no non-negativity, dense matrices. |
| Extension API | `extension.py` exports `conversion_matrix` and `solve_balancing` (API 1.14) | For plugins' own benchmarking and balancing | — |
| Mixed-frequency BVAR | `mfbvar.py`: `MixedFrequencyBVAR(monthly=, quarterly=, lags=, prior=Minnesota(...), aggregation="mean"/"growth")` | Schorfheide and Song (2015). Monthly VAR with latent monthly versions of quarterly variables. Mariano-Murasawa weights for growth rates. Gibbs sampler with a precision-based simulation smoother (Chan and Jeliazkov 2009). `.nowcast()`, `.nowcast_density()`, `.predictive_draws()`, `.monthly()` (posterior mean and band of the latent monthly path). | `tests/test_mfbvar.py`. Known gaps: monthly and quarterly only, conjugate Minnesota prior only, no stochastic volatility, slow for long samples. |
| Dynamic factor model | `nowcast.py`: `DynamicFactor` on statsmodels `DynamicFactorMQ` | Monthly and quarterly DFM, ragged edge, news, bands | `tests/test_factor_model.py`, `test_nowcast*.py` |
| MIDAS / bridge | `midas.py` (`MIDAS`: exponential Almon, Beta, U-MIDAS); `nowcast.py` (`Bridge`); `nowcast_quantile.py` | Single-equation mixed-frequency regressions | `tests/test_midas.py`. Known gap: not checked against another MIDAS implementation. |
| State space | `statespace.py`: `StateSpace` (equations as text, declared params, priors), `FittedStateSpace` (`.filtered`, `.smoothed`, `.forecast(coverage=)`, `.simulate`), `UnobservedComponents`, `kalman_filter`, `kalman_smoother`, `disturbance_smoother`, exact diffuse likelihood | Own Kalman filter with an optional compiled statsmodels or numba path. Missing values are handled. Lagged states let a measurement equation be a sum of states, so an annual flow can be observed in Q4 with NaN in the other quarters. **No simulation smoother, constant measurement intercept d (no observed regressors in the equations), no built-in cumulator or aggregation templates.** | `tests/test_statespace*.py` (against statsmodels) |
| Nowcast and real-time toolchain | `nowcast.py` (`as_of`, `ragged_edge`, `fill_edge`, `realign`), `nowcast_backtest.py`, `nowcast_news.py`, `real_time_study.py` (`real_time`), `vintages.py` (`VintageTable`, `revision_analysis`: Mankiw-Shapiro news and noise), `release_calendar.py` | Pseudo-real-time and real-time evaluation by release day; filtered-versus-smoothed end-point revisions | Extensive tests |
| Simulation and evaluation building blocks | `simulation.py` (`MonteCarlo(dgp, estimator, reps, truth=)`: bias and RMSE, reproducible spawned seeds, workers), `sweeps.py`, `sensitivity.py`, `spectral.py` (`spectrum`, `cross_spectrum`), `cycles.py` (`date_cycles` BBQ / Bry-Boschan, `concordance`), `stats/evaluation.py` (Diebold-Mariano, Mincer-Zarnowitz, Christoffersen coverage test), `bma.py`, `gets.py`, `selection*.py`, `_lineage.py` / provenance | Everything a pseudo-disaggregation harness needs except the harness itself | — |

### 1.2 Plugins

| Plugin | Relevant content | Notes |
|---|---|---|
| `pymetrix-official-stats` | `qna.py`: `QNAAggregate`, `QNARound`, `compile_qna` → `QNAResult`. These compose core `TemporalDisaggregation`, `chain_link`, `contributions_to_growth` and `seasonal_adjust`; flash estimates. `revisions.py`: `qna_revisions` (QNA Manual chapter 12 triangles and indicators). | `BENCHMARKING` (qna.py:63) still excludes `cholette-dagum`, with the comment "pymetrix 0.1.0a25 on". The plugin's floor is now `pymetrix>=0.1.0a30` (pyproject), and Cholette-Dagum shipped in 0.1.0a26 (CHANGELOG line ~2065), so the exclusion is now stale. `qna_app.py:85` still lists as "Not yet" Cholette-Dagum and the reconciliation of components with a separately benchmarked total. `docs/design/official-statistics.md` §Phase 2 says the same. |
| `pymetrix-macro` | DSGE `MeasurementMap` (annualised and year-on-year transforms), Kalman, particle filters | No temporal aggregation of flows in measurement beyond transforms. Not a home for disaggregation. |
| `pymetrix-fiscal` | DSA, structural balances (`cab.py`), assumptions | Consumes annual or fiscal-year data. No disaggregation of its own. A natural *user* of fiscal-year aggregation matrices. |

### 1.3 Documents

- `docs/known-gaps.md`, "Temporal disaggregation and reconciliation": lists no tempdisagg validation, no Santos
  Silva-Cardoso, no multivariate Chow-Lin, reconciliation exact-only with no covariances, no RAS and no non-negativity,
  and dense matrices. Under "Nowcasting" it covers the MF-BVAR's limits (monthly and quarterly only, Minnesota prior
  only).
- `docs/validation.md`, "not yet checked" list: Chow-Lin ML, Fernández, Litterman and additive Denton against
  tempdisagg; reconciliation against R `tsbalancing` or Di Fonzo and Marini's own examples.
- `docs/design/official-statistics.md`: tempdisagg (R 1.2.0, GPL-3) and tempdisagg (Python 0.6.6, MIT) are named as
  recorded oracles. JDemetra+ 3 benchmarking (EUPL) is a second reference. RAS and GRAS are planned ("build"). Phase 2
  QNA is built.
- `docs/roadmap.md`: 0.1.0a30 is "mainly checks and consolidation". The project aim is an integrated workbench, judged
  by end-to-end workflows rather than the length of its estimator list.

---

## 2. Classification of every proposal item

Key: **Present** = exists in pymetrix (where, and the validation); **Partial** = exists in part (what is missing);
**Absent** = not there.

### 2.1 Section 1: temporal disaggregation

| # | Item | Status | Where / what is missing |
|---|---|---|---|
| 1 | Denton additive | Present | `method="denton-additive"`. Checked against a formula, not tempdisagg. |
| 2 | Denton proportional | Present | `method="denton"`. **Validated: QNA Manual Example 6.2** (published). |
| 3 | Denton-Cholette | Present | pymetrix's Denton *is* the Cholette variant: no fixed starting value; first or seasonal differences. Not checked against tempdisagg's `denton-cholette`. |
| 4 | Cholette-Dagum (stochastic errors) | Partial | `method="cholette-dagum"`. **Validated: QNA Manual Example 6.3.** Missing: rho is fixed (0.84 by default), not estimated; no soft benchmarks; no variance of the benchmarked series; not exposed in the QNA plugin. |
| 5 | Chow-Lin | Present | ML and min-RSS. GLS step matches statsmodels GLS at fixed rho. ML rho not checked against tempdisagg. |
| 6 | Fernández | Present | Formula-checked only. |
| 7 | Litterman | Present | ML and min-RSS. Formula-checked only. |
| 8 | Sparse Chow-Lin | Absent | No penalised GLS. (Santos Silva-Cardoso, not in the proposal, is also absent: known gap.) |
| 9 | Ridge / elastic-net disaggregation | Absent | The `[ml]` extra brings scikit-learn, but there is no GLS-aware penalised path. |
| 10 | Model averaging | Absent | `bma.py` exists for regressions but is not wired to disaggregation. |
| 11 | Annual, quarterly and monthly frequencies | Present | Any pair of pandas period frequencies; seasonal Denton for quarterly and monthly. |
| 12 | Fiscal-year support | Present | Aggregation matrix rows for fiscal years (`tests/test_disaggregation_extensions.py::test_mixed_calendar_and_fiscal_years_hold_exactly`). No `fiscal_year="July"` shorthand. |
| 13 | Interpolation (stocks, averages) | Present | `conversion="first"/"last"/"average"`. |
| 14 | Extrapolation | Present | The regression methods and Cholette-Dagum extrapolate past the last benchmark. Denton carries the last ratio forward in the QNA workflow. |
| 15 | Missing low-frequency observations | Present | Rows without a value are dropped (conversion path and aggregation matrix). |
| 16 | Incomplete indicator histories | Partial | Indicators must be unbroken over a common span ("the indicators have gaps" is refused). With several indicators, the span is their common one. Missing: indicators that start at different dates, and gaps inside the span. |
| 17 | `.summary()`, `.plot()` | Present | `FittedDisaggregation`. |
| 18 | Confidence intervals of the disaggregated series | Absent | Only the coefficient covariance. The GLS conditional covariance of the series is not computed. |
| 19 | Regression diagnostics | Partial | Coefficient table and rho at bound. Missing: log likelihood, AIC/BIC, R² on the low-frequency regression, residual tests. |
| 20 | Estimated residual dynamics | Partial | `rho` is reported. Missing: the high-frequency residual series, its ACF, and a likelihood profile in rho. |
| 21 | Indicator contributions | Absent | No split of the path into β_k·x_k plus the distributed residual. |
| 22 | Benchmarking errors | Present | `.gaps`, `.check`, soft-constraint z-scores. |

### 2.2 Section 2: multivariate benchmarking and reconciliation

| # | Item | Status | Where / what is missing |
|---|---|---|---|
| 23 | Several series under simultaneous temporal and contemporaneous constraints | Partial | `reconcile` (one total plus components, each with its own annual benchmark) and `solve_balancing` (any linear constraints). Missing: several identities at once over time series; the one-step multivariate Chow-Lin of Di Fonzo (1990). |
| 24 | Exact constraints | Present | Null-space solution, met to rounding error. |
| 25 | Stochastic (soft) constraints | Absent | In reconciliation (known gap). Univariate disaggregation has `soft=`. |
| 26 | Covariance-weighted adjustments | Partial | Proportional or constant variance per component (`weights=`). Missing: period-varying variances, covariances between components and periods, and MinT-style covariance estimates. |
| 27 | Temporal and cross-sectional aggregation | Present | Two-way reconciliation (`reconcile`). |
| 28 | Smoothness penalties | Present | Denton first-difference criteria (`denton`, `denton-additive`). |
| 29 | Non-negativity and bounds | Absent | Known gap. Needs a QP. |
| 30 | Detection of redundant or inconsistent constraints | Partial | Inconsistent benchmark totals are reported (`Reconciliation.diagnostics()`). Redundancy is absorbed by the null-space solver but not reported to the user. |
| 31 | Fixed observations | Present | `fixed=` components in `reconcile`; `fixed=` cells in `solve_balancing`. |
| 32 | Identity strings (`"GDP = C + I + G + X - M"`) | Absent | Components are summed without signs. (The QNA plugin's `QNAAggregate(sign=-1)` handles signs at aggregation, not in reconciliation.) |
| 33 | Forecast reconciliation (hierarchical, temporal hierarchies, MinT) | Absent | — |
| 34 | RAS / GRAS | Absent | Planned in `docs/design/official-statistics.md` ("build"). |
| 35 | Sparse or large systems | Absent | Dense matrices (known gap). |

### 2.3 Section 3: mixed-frequency state-space models

| # | Item | Status | Where / what is missing |
|---|---|---|---|
| 36 | A state-space engine (statsmodels or own) | Present | `statespace.StateSpace` / `FittedStateSpace`: own exact-diffuse Kalman filter, statsmodels-checked, with a compiled path. The proposal's "extend statsmodels" advice is already partly the design (statsmodels for the DFM and the compiled filter). |
| 37 | Unobserved components | Partial | `statespace.UnobservedComponents` (single frequency). Missing: low-frequency flow observations. |
| 38 | Mixed-frequency dynamic regression (state-space Chow-Lin / ADL; Proietti 2006) | Absent | `StateSpace` has no observed regressors in measurement (constant d). |
| 39 | Mixed-frequency DFM | Present | `nowcast.DynamicFactor` (statsmodels `DynamicFactorMQ`), monthly and quarterly only. No annual. |
| 40 | Multivariate structural time series (Moauro-Savio) | Partial | Writable as a `StateSpace`, with lags as cumulators. No template, and no tests at mixed frequency. |
| 41 | MF-VAR (frequentist, stacked or state-space) | Absent | MIDAS and U-MIDAS cover single equations. |
| 42 | Bayesian MF-VAR | Present | `mfbvar.MixedFrequencyBVAR`, monthly and quarterly only, Minnesota prior (known gaps). |
| 43 | Annual flow aggregation in the engine | Partial | The MF-BVAR (mean or growth weights) and the DFM do monthly-to-quarterly. Generic `StateSpace` can express a sum of lagged states with NaN rows. Missing: annual-to-quarterly or annual-to-monthly templates, and log-level aggregation (Proietti and Moauro 2006). |
| 44 | Stock observations | Partial | Expressible in `StateSpace` (observe the state in the last period); no template. |
| 45 | Ragged edges | Present | `nowcast` toolchain, DFM, MF-BVAR. |
| 46 | Missing data | Present | Kalman filter skips NaN; MF-BVAR draws the missing months. |
| 47 | Linear accounting constraints inside the state-space model | Absent | — |
| 48 | Filtered, smoothed and forecast estimates distinguished | Present | `FittedStateSpace.filtered` / `.smoothed` / `.forecast`; `real_time_study`; nowcast backtests. |

### 2.4 Section 4: conditional simulation and uncertainty propagation

| # | Item | Status | Where / what is missing |
|---|---|---|---|
| 49 | Conditional draws of the high-frequency path given low-frequency data | Partial | MF-BVAR draws the latent monthly path (`.monthly()`, posterior draws). `TemporalDisaggregation` has no draws. `StateSpace.simulate` is unconditional (no simulation smoother). |
| 50 | Parameter uncertainty in the draws | Partial | MF-BVAR yes (Gibbs). Disaggregation: β covariance only, rho and σ² fixed. |
| 51 | Re-estimating behavioural equations across draws | Partial | `simulation.MonteCarlo`, `sweeps`, `sensitivity` can loop an estimator over datasets. No driver that does this from a disaggregation result. |
| 52 | Multiple-imputation combination (Rubin's rules) | Absent | — |
| 53 | Joint estimation of the latent path and behavioural parameters | Absent | Except inside the MF-BVAR, where the VAR *is* the behavioural model. |

### 2.5 Section 5: temporal aggregation of econometric models

| # | Item | Status | Where / what is missing |
|---|---|---|---|
| 54 | Temporal aggregation of ARMA processes | Absent | — |
| 55 | Temporal aggregation of VARs | Absent | — |
| 56 | Mixed-frequency ECMs | Absent | — |
| 57 | Frequency conversion of parameters | Absent | — |
| 58 | Continuous-time parameterisation | Absent | — |
| 59 | Identification diagnostics for weakly identified high-frequency parameters | Partial | Disaggregation notes rho at its bound. `structural.py` checks rank for SVARs only. Missing: likelihood profiles, rank or curvature checks, and a weak-identification warning for quarterly parameters from annual data. |

### 2.6 Section 6: evaluation and diagnostics

| # | Item | Status | Where / what is missing |
|---|---|---|---|
| 60 | Automated pseudo-disaggregation experiments | Absent | All the building blocks exist (`Dataset.to_freq`, `TemporalDisaggregation`, `MonteCarlo`, the `real_time_study` pattern). |
| 61 | Level and growth RMSE | Partial | Forecast-evaluation metrics exist (`stats/evaluation.py`, backtests); none is applied to reconstructions. |
| 62 | Turning-point accuracy | Partial | `cycles.date_cycles` and `concordance` (Harding-Pagan index with HAC test) exist; not wired to a reconstruction comparison. |
| 63 | Volatility ratio (excess smoothing) | Absent | Trivial to add. |
| 64 | Autocorrelation distortion | Absent | ACFs exist elsewhere; no comparison. |
| 65 | Cross-correlation distortion | Absent | — |
| 66 | Spectral distortion | Partial | `spectral.spectrum` and `cross_spectrum` exist; no gain or ratio comparison. |
| 67 | Parameter recovery | Partial | `MonteCarlo(..., truth=)` reports bias and RMSE; no disaggregate-then-estimate driver. |
| 68 | Revision analysis | Present | `vintages.revision_analysis`, official-stats `qna_revisions`, `real_time_study`. |
| 69 | Interval coverage | Partial | `stats/evaluation.christoffersen` and nowcast bands exist, but disaggregation has no intervals to cover (item 18). |
| 70 | Pseudo-real-time forecasts | Present | `nowcast_backtest`, `real_time_study`. |
| 71 | Indicator-overlap (circularity) diagnostic | Absent | Building block: provenance and lineage (`_lineage.py`, `Provenance`) already record which series a result was made from, so the check can be a provenance query rather than a new mechanism. |

**Totals: 25 present, 20 partial, 26 absent (71 items).**

### 2.7 Conflicts with pymetrix conventions (sections 1, 2, 4 and 7 of the proposal)

| Proposal | pymetrix convention | Recommendation |
|---|---|---|
| One class per method (`ChowLin(...)`, `Denton(...)`) | One spec per concept with `method=` (`TemporalDisaggregation("gdp ~ ip", method="chow-lin")`), as set by `docs/notes/api-conventions.md` ("one name per concept") | Keep `TemporalDisaggregation`. Add methods as `method=` values. |
| `.fit(benchmark=..., indicators=...)` | `.fit(low, high, aggregation=, span=)`, a formula naming series in `Dataset`s, active samples honoured | Keep. |
| `aggregation="sum"`, `target_frequency="Q"`, `residual="ar1"` | `conversion=` (sum/average/first/last) or an aggregation matrix; the frequency comes from the datasets; the residual model is implied by `method` | Keep. |
| `.disaggregated`, `.confidence_intervals` | `.series`; intervals elsewhere are `coverage=` arguments returning a frame with bounds (e.g. `FittedStateSpace.forecast(coverage=0.95)`) | Add `FittedDisaggregation.intervals(coverage=0.9)` or a `bands(coverage=)` method, not an attribute. |
| `simulate(n_draws=1000, conditional=True, parameter_uncertainty=True, seed=42)` | `draws=` is the project's name for replications (`pymetrix.Bootstrap(kind, draws=...)`); `seed=` is standard | Use `FittedDisaggregation.draws(draws=1000, parameters=True, seed=...)` returning a `Dataset` or frame of paths with provenance. |
| `Reconciler()` builder with `add_identity`, `add_benchmarks`, `add_observations`, `fit(...)` | Function verbs (`reconcile`, `solve_balancing`) returning frozen result objects with `.summary()`, `.plot()`, `.diagnostics()`, `.provenance`, recorded with `@api(...)` | Extend `reconcile` / `solve_balancing` (identity strings parsed by the existing `expr` machinery into constraint rows). A mutable builder would be a new idiom; avoid it. |
| New subpackages `disaggregation/`, `reconciliation/`, `mixed_frequency/`, `simulation/`, `diagnostics/` | Core is flat modules (`disaggregation.py`, `reconciliation.py`, `mfbvar.py`, `midas.py`, `simulation.py` already exist; `simulation` is already taken by `MonteCarlo`); domain toolkits start as plugins (`docs/design/plugin-split.md`); public helpers for plugins go through `pymetrix.extension` | Keep flat core modules. Put national-accounts workflow in `pymetrix-official-stats`. Put the research estimators (MF-ECM, temporal-aggregation likelihoods) in a new plugin, if they are built at all. |
| Shared "result conventions" | Already exist: frozen `Fitted*` dataclasses, `Table` summaries, `Figure` plots, `Provenance`, `_repr_html_`, saved-call codec, dialog plus script replay | Follow them. Each new result needs a provenance tab, a recorded call and a reference-marked test (`@pytest.mark.reference`). |

---

## 3. Assessment of the proposal's technical claims

**(a) "ρ_Q = ρ_A^{1/4} does not generally apply with aggregated flows."** This is broadly correct, but the precise
statement matters.

- For a **stock** sampled every fourth quarter (skip sampling), a quarterly AR(1) with coefficient ρ gives an annual
  AR(1) with coefficient ρ⁴, so ρ_Q = ρ_A^{1/4} holds up to sign.
- For a **flow** (the annual sum of quarters), the AR *root* of the aggregate is still ρ⁴, but the aggregate gains an
  MA(1) component whose coefficient depends on ρ. The aggregate is ARMA(1,1), not AR(1) (Amemiya and Wu 1972; Brewer
  1973; Wei 1981; Stram and Wei 1986). So the annual first-order autocorrelation, or an annual AR(1) fitted to the
  aggregate, is **not** ρ⁴, and taking its fourth root is biased.
- Two further caveats the proposal omits:
  - With skip sampling, ρ⁴ cannot identify the sign of ρ. With flows, the MA part can in principle recover it.
  - Aggregation can also make the aggregate's MA part non-invertible or nearly cancel it, which weakens
    identification.

This is also why Chow and Lin's (1971) original mapping from the annual residual autocorrelation to the quarterly ρ
is specific to the aggregation scheme. pymetrix already avoids the shortcut: it maximises the likelihood of the
low-frequency GLS model with covariance C Σ(ρ) C′ directly, as tempdisagg does.

**(b) Identification of quarterly parameters from annual data.** The proposal is right to flag it. Palm and Nijman
(1984) and Nijman and Palm (1990) show that high-frequency ARMA and dynamic-regression parameters can be unidentified
or weakly identified from regularly but incompletely sampled data. Identification depends on the aggregation scheme,
on the lag orders, and on whether high-frequency regressors are observed (they help a lot). In practice, Chow-Lin's ρ
from 15 to 30 annual observations has a flat likelihood and often ends at a bound. Litterman's ρ is notoriously
erratic. Monte Carlo comparisons (e.g. Ciammola, Di Palma and Marini 2005, for Eurostat) document this. Diagnostics
the package could add are a likelihood profile in ρ, a curvature or rank check of the information matrix at the
optimum, and a "bound hit" warning, which pymetrix already gives. Bayesian or penalised priors are a remedy only when
they are reported as such.

**(c) Multiple imputation versus sensitivity analysis.** This claim is correct and important.

- Draws of the quarterly path from the disaggregation model's conditional distribution restore the *variance* that a
  single smoothed path understates (the excess-smoothing problem).
- If the imputation model is not "congenial" with the analysis model (Meng 1994), Rubin's rules do not give valid
  inference (Rubin 1987). An example of non-congenial imputation: Chow-Lin on indicators *z*, followed by a behavioural
  regression of y on *x* with x not among the indicators. The imputations carry the imputation model's correlation
  structure, so coefficients on variables left out of it are attenuated, and coefficients on variables in it are
  inflated.
- "Proper" imputations also need parameter uncertainty: draws of β, ρ and σ², not just the residual.
- So the honest labels are:
  - (i) **sensitivity analysis**: paths drawn from the disaggregation model, analysis re-run;
  - (ii) **multiple imputation**: valid only when the imputation model includes the analysis variables and draws the
    parameters;
  - (iii) **joint estimation**: a state-space or Bayesian model in which the latent quarterly series and the
    behavioural parameters are estimated together. It is coherent, but most expensive.
- The generated-regressor literature (Pagan 1984) gives the analogous warning for using a disaggregated series as a
  regressor.

pymetrix should ship (i) with that label, offer (ii) only with an explicit check that the analysis variables are in
the imputation model, and treat (iii) as research.

**(d) The circularity (indicator-overlap) problem.** This is real. If quarterly y was built from indicator z and y is
then regressed on z, the fit is mechanically inflated and residual dynamics are distorted. The diagnostic is cheap in
pymetrix because provenance already records a series' inputs.

**(e) "Extend statsmodels' state-space infrastructure rather than write a new Kalman engine."** This is already
moot. pymetrix has its own checked engine and uses statsmodels where it fits (`DynamicFactorMQ`, the compiled
filter). The relevant gaps are a simulation smoother (Durbin and Koopman 2002) and time-varying or regressor
measurement terms, not a new engine.

**(f) Practical-value and research-potential table.**

- "Classical disaggregation: very high practical value / low research" agrees with this inventory; it is largely done.
- "Mixed-frequency state-space: very high / high" overstates the novelty. MF-DFMs (Mariano and Murasawa 2003;
  Bańbura and Modugno 2014) and MF-BVARs (Schorfheide and Song 2015) are mainstream, and pymetrix has them.
- The distinctive items are the ones the proposal names: multivariate reconciliation *with uncertainty*,
  mixed-frequency ECMs, and interpolation-bias diagnostics. Each has an existing literature, so the novelty is in
  integration and in evidence for low-income-country data, not in the methods.

### Key references by area (paraphrased)

- **Regression-based disaggregation.**
  - Chow and Lin (1971): BLUE interpolation with an AR(1) residual.
  - Fernández (1981): random-walk residual.
  - Litterman (1983): random walk with AR(1) increments.
  - Santos Silva and Cardoso (2001): dynamic Chow-Lin.
  - Proietti (2006): these methods as state-space models, with diagnostics and logs.
  - Sax and Steiner (2013, R Journal): the tempdisagg package.
- **Benchmarking.**
  - Denton (1971): movement preservation.
  - Cholette (1984): the modification without a fixed start.
  - Dagum and Cholette (2006, book): regression-based benchmarking, reconciliation and their variances.
  - IMF QNA Manual (2017), chapter 6.
  - Eurostat ESS guidelines on temporal disaggregation, benchmarking and reconciliation (2018).
- **Multivariate and reconciliation.**
  - Stone, Champernowne and Meade (1942).
  - Di Fonzo (1990): multivariate Chow-Lin with contemporaneous and temporal constraints.
  - Di Fonzo and Marini (2011): simultaneous and two-step reconciliation; multivariate Denton.
  - Wickramasuriya, Athanasopoulos and Hyndman (2019): MinT.
  - Athanasopoulos et al. (2017): temporal hierarchies.
  - Di Fonzo and Girolimetto (2023): cross-temporal forecast reconciliation.
  - Quenneville and Fortier (Statistics Canada): tsbalancing.
- **Sparse and regularised.** Mosley, Eckley and Gibberd (2022): sparse temporal disaggregation, with the
  DisaggregateTS R package.
- **Mixed-frequency models.**
  - Harvey (1989), Harvey and Chung (2000): cumulators and mixed-frequency structural models.
  - Moauro and Savio (2005): multivariate structural disaggregation.
  - Proietti and Moauro (2006): nonlinear (log) aggregation constraints in dynamic factor models.
  - Mariano and Murasawa (2003, 2010).
  - Mitchell, Smith, Weale, Wright and Salazar (2005): monthly GDP with indicators and its uncertainty.
  - Ghysels, Santa-Clara and Valkanov (MIDAS).
  - Schorfheide and Song (2015); Ghysels (2016); Bańbura and Modugno (2014).
- **Temporal aggregation of ARMA and VAR processes and ECMs.**
  - Amemiya and Wu (1972); Brewer (1973); Tiao (1972); Wei (1981, and his textbook); Stram and Wei (1986).
  - Lütkepohl (1987): aggregated VARMA processes.
  - Marcellino (1999): consequences of temporal aggregation for empirical analysis, including cointegration and
    causality.
  - Granger and Siklos (1995).
  - Palm and Nijman (1984); Nijman and Palm (1990): identification.
  - Zadrozny (1988): Gaussian likelihood of continuous-time models with mixed stock and flow data.
  - Seong, Ahn and Zadrozny (2013): VECMs with mixed-frequency data.
  - Miller (2014); Ghysels and Miller (2015): mixed-frequency cointegration.
- **Imputation.** Rubin (1987); Meng (1994), congeniality; Pagan (1984), generated regressors.
- **Pseudo-disaggregation evaluation.** Ciammola, Di Palma and Marini (2005); Pavía-Miralles (2010), survey; Angelini,
  Henry and Marcellino (2006), interpolation and backdating with large information sets.

---

## 4. Gap-driven plan

Ranking weighs value to users, fit with the current consolidation and QA direction, and cost. Licences: core
dependencies stay NumPy, SciPy, pandas and statsmodels (all BSD-3). Optional extras must be BSD-3-compatible:
scikit-learn (BSD-3), cvxpy (Apache-2.0), osqp (Apache-2.0) and PyMC (Apache-2.0) are all permissive and fine as
optional extras. GPL packages (R tempdisagg GPL-3; R FoReco and, to be verified, DisaggregateTS) are **recorded test
oracles only**: output is recorded in a fixture, no code is copied, and nothing is imported at run time. This is the
pattern already used (`tests/fixtures/reference/*.R` and `*.json`, `make_reference.py`).

### Small, high-value next steps (fit the consolidation and QA direction)

**WP1. Validate disaggregation against tempdisagg. Size S. Core (tests and docs only).**
- **Scope.** Record R tempdisagg 1.2.0 output (and, as a cross-check, Python tempdisagg 0.6.6, MIT) for chow-lin-maxlog,
  chow-lin-minrss-ecotrim and -quilis, fernandez, litterman-maxlog, denton-cholette (first differences, additive and
  proportional) and denton. Use tempdisagg's own `swisspharma` example (already a recorded oracle per the design note)
  plus one monthly-from-quarterly case and one `conversion="average"` and one `"last"` case. Compare coefficients, ρ,
  standard errors and the series. Add a fixture in `tests/fixtures/reference/` with a `.R` script, a `@pytest.mark.reference`
  test, and update `docs/validation.md` and `docs/known-gaps.md`.
- **Watch for.** The min-RSS variants (tempdisagg has two: Ecotrim's and Quilis's), and tempdisagg's ρ truncation.
  Document any deliberate difference.
- **Also.** JDemetra+ benchmarking (EUPL; through `pymetrix-seasonal`'s JPype bridge) as a second Cholette-Dagum
  oracle beyond Example 6.3.
- **Dependencies.** None at run time.
- **Novelty.** None, but it closes the most visible gap in the validation register.

**WP2. Official-stats follow-ups. Size S. Plugin `pymetrix-official-stats`.**
- Add `cholette-dagum` to `BENCHMARKING` (the floor is now 0.1.0a30).
- Refresh `qna_app.py`'s "Not yet" text and the design note's phase 2 status.
- Wire core `reconcile` as an optional QNA step: components reconciled to a separately benchmarked total (QNA Manual
  Examples 6.5 to 6.9, which the design note says were read), validated against those examples.
- **Dependencies.** None.
- **Validation.** The Manual's printed numbers.

**WP3. Uncertainty for a disaggregated path. Size S to M. Core (`disaggregation.py`).**
- **Intervals.** For the regression methods, the GLS conditional covariance of the series given Y is closed form:
  Var(y|Y) = σ²[Σ − ΣC′(CΣC′)⁻¹CΣ] plus the term for β's estimation error (Chow and Lin 1971 give it).
  Add `FittedDisaggregation.intervals(coverage=0.9)` (a frame with the bounds), and the series' standard errors in
  `.summary()` notes.
- **Draws.** Add `.draws(draws=, parameters=True, seed=)`, which returns conditional paths. With `parameters=True`,
  β is drawn from its GLS distribution and σ² from its scaled χ². ρ is drawn from its profile likelihood on a grid, or
  held fixed with a note.
- **Cholette-Dagum.** Its covariance (Dagum and Cholette 2006) gives the same for that method.
- **Denton.** No intervals: it has no stochastic model. Say so, rather than inventing one.
- **Diagnostics.** Add log likelihood, AIC/BIC, the high-frequency residual series and indicator contributions
  (items 19 to 21).
- **Dependencies.** None.
- **Validation.**
  - Closed form against simulated truth: coverage in a `MonteCarlo` check, using the existing Christoffersen test.
  - tempdisagg's `predict` where it overlaps.
  - The draws' mean equals `.series` and their aggregates equal Y exactly.
- **Novelty.** Low, but it is the prerequisite for WP4 and WP6, and for any honest sensitivity analysis.

**WP4. Pseudo-disaggregation harness and reconstruction diagnostics. Size M. Core (a new module, e.g.
`disaggregation_study.py`, in the style of `real_time_study.py`).**
- **Harness.** `pseudo_disaggregation(specs, data, series, low_freq="Y")` takes observed high-frequency series, makes
  the low-frequency aggregates with the same C, reconstructs with each spec (any `TemporalDisaggregation`, and later
  state-space specs), and compares.
- **Metrics.**
  - Level and growth RMSE and MAE.
  - Volatility ratio of growth rates.
  - ACF and cross-correlation distortion at lags 1 to k.
  - Spectral gain ratio (`spectral.spectrum`).
  - Turning-point concordance (`cycles.concordance`).
  - Interval coverage once WP3 lands.
- **Returns** `.statistics()`, `.compare()`, `.plot()` and provenance, mirroring `RealTimeStudy`.
- **Parameter recovery.** Add `recovery(estimator)`, which fits a behavioural model on true versus reconstructed (or
  drawn) data and reports the differences in coefficients, via `MonteCarlo`'s bias and RMSE.
- **Circularity check.** `indicator_overlap(fit_or_dataset, regressors)` reads provenance and lineage and warns when a
  regressor (or a series derived from one) was an indicator used to build the dependent variable. This should also
  surface as a warning in `Equation.fit` when the lineage shows it.
- **Dependencies.** None.
- **Validation.** Synthetic DGPs with known answers (for example, a perfectly proportional indicator gives zero
  distortion; the Denton smoothing gain matches its analytic filter). Re-run the published Monte Carlo design of
  Ciammola, Di Palma and Marini (2005) or Pavía-Miralles for a qualitative match.
- **Novelty: medium to high.** A standardised, reproducible "interpolation-bias report" on real data for a panel of
  countries (quarterly GDP aggregated to annual, then reconstructed) is a working-paper-sized contribution, especially
  the parameter-recovery and circularity parts.

### Medium-term (after consolidation)

**WP5. Reconciliation: soft constraints, covariances, bounds, identities. Size M. Core (`reconciliation.py`,
`solve_balancing`).**
- **Covariance.** A general quadratic loss with a user-given covariance (period-varying variances, block covariances).
  Exact or soft constraints (soft constraints as observations with variances, the Dagum-Cholette or Di Fonzo-Marini
  form).
- **Identities.** Identity strings parsed by `expr` into signed constraint rows (`"gdp = c + i + g + x - m"`).
- **Constraint report.** Redundancy reported (the rank of the constraint matrix) as well as inconsistency.
- **Large systems.** Sparse matrices (`scipy.sparse`).
- **Bounds and non-negativity.** These need a QP. An optional `[qp]` extra with osqp or cvxpy (Apache-2.0) is
  imported only when `bounds=` is given. A SciPy fallback (`optimize.minimize(method="trust-constr")` or `lsq_linear`
  for simple bounds) keeps it usable without the extra.
- **RAS and GRAS** as planned (small iterative algorithms, no dependency); they belong in official-stats or core's
  `solve_balancing`, per the design note.
- **Validation.**
  - QNA Manual Examples 6.5 to 6.9.
  - Di Fonzo and Marini's published examples.
  - Recorded output of R tsbalancing (verify the licence).
  - For forecast reconciliation, hierarchicalforecast (Apache-2.0, Python) and FoReco (GPL, recorded only).
- **Novelty: medium.** Cross-temporal reconciliation with estimated covariances *and* stochastic benchmarks, in one
  framework used both for statistics production and for forecasts, is less common in open source. A methods note is
  possible.

**WP6. Sensitivity and imputation driver. Size S to M. Core, after WP3.**
- `propagate(fit_or_draws, estimator, draws=, seed=)` re-runs an estimator over drawn paths and reports the
  distribution of selected statistics (coefficients, IRFs, multipliers).
- **Labelling.**
  - It is labelled *sensitivity analysis* by default.
  - Rubin's-rules combination is reported only when the analysis variables are among the imputation model's
    indicators (checked through provenance), with the fraction of missing information.
  - Otherwise it says why the combination is not offered.
- **Dependencies.** None.
- **Validation.**
  - A DGP where the congenial case should cover at nominal rates, and the non-congenial case shows the bias.
  - This doubles as WP4 evidence.
- **Novelty: medium to high**, combined with WP4, for the low-income-country use case the proposal targets.

**WP7. Regularised and sparse disaggregation. Size M. Core, with an optional scikit-learn extra (already `[ml]`).**
- Ridge, lasso and elastic net on the GLS-transformed low-frequency regression (whiten by (CΣC′)^{-1/2}, then penalise),
  with ρ profiled. Tuning by information criterion or rolling-origin CV on the low-frequency data.
- Model averaging across indicator sets via `bma.py`.
- **Dependencies.** Plain NumPy coordinate descent is feasible; scikit-learn is optional.
- **Validation.** Recorded output from DisaggregateTS (licence to be verified; recorded only), plus WP4 experiments.
- **Novelty: low to medium.** Sparse Chow-Lin is published; the comparison under short annual samples, with WP4's
  diagnostics, is a modest contribution.

**WP8. Multivariate Chow-Lin (Di Fonzo 1990) and Santos Silva-Cardoso. Size M. Core.**
- These close two items in `known-gaps.md`.
- **Validation.** tempdisagg for Santos Silva-Cardoso (recorded). Di Fonzo's published example for the multivariate
  case.

### Long-term programme (research; opt-in plugin)

**WP9. State-space disaggregation and mixed-frequency structural models. Size L. Core engine changes, plus templates
(possibly a `pymetrix-mixedfreq` plugin).**
- **Engine prerequisites in `statespace.py`:**
  - a time-varying or observed-regressor measurement intercept (d_t = X_t β);
  - optional time-varying Z_t and T_t (cumulators for flows);
  - a simulation smoother (Durbin and Koopman 2002), which also gives WP3-style draws for every state-space model.
- **Then templates:**
  - Chow-Lin, Fernández and ADL disaggregation in state-space form (Proietti 2006), with log-level aggregation;
  - multivariate structural models (Moauro and Savio 2005);
  - annual-to-quarterly and annual-to-monthly MF-DFM and MF-BVAR (extending `mfbvar.py`'s aggregation weights beyond
    monthly-to-quarterly).
- **Dependencies.** None (statsmodels optional, as now).
- **Validation.**
  - The state-space Chow-Lin must equal GLS Chow-Lin exactly; Proietti shows the equivalence.
  - statsmodels for the filters.
  - WP4 experiments.
- **Novelty: medium**, mostly in the integration.

**WP10. Temporal aggregation of ARMA and VAR models, and mixed-frequency ECMs. Size L. A new research plugin.**
- **ARMA and VAR.** Exact Gaussian likelihood of a quarterly ARMA, VAR or ECM given annual flow aggregates of y and
  quarterly x, via WP9's state-space form (the likelihood route of Zadrozny 1988 and Seong, Ahn and Zadrozny 2013).
- **Implied aggregates.** Implied-aggregate ARMA and VAR orders and parameters (Amemiya-Wu, Brewer, Lütkepohl).
- **Identification diagnostics.** Profile likelihoods, information-matrix rank and curvature, and simulated
  identification checks.
- **Optional extras.** A Bayesian variant (PyMC, Apache-2.0, optional extra) or the existing `pymetrix.mcmc` and NUTS
  code, which avoids a heavy dependency.
- **Continuous-time parameterisation** is lower priority.
- **Validation.**
  - Simulation: parameter recovery from a quarterly DGP aggregated to annual, with known identification failures
    reproduced (sign of ρ under skip sampling).
  - Published examples where available.
- **Novelty: high.** A usable, validated mixed-frequency ECM estimator with identification diagnostics, applied to
  data-constrained economies, is the strongest working-paper candidate in the proposal.

**WP11. Joint latent-path and behavioural estimation, and multi-country priors. Size L. Research plugin, after
WP9 and WP10.**
- Leave until WP4 and WP6 show where sensitivity analysis is not enough.

### Ranked list at a glance

| Rank | WP | Size | Home | Dependencies | Validation | Novel? |
|---|---|---|---|---|---|---|
| 1 | WP1 tempdisagg validation | S | core tests and docs | none (GPL R recorded only) | R tempdisagg 1.2.0, Python tempdisagg 0.6.6, JDemetra+ | no |
| 2 | WP2 QNA follow-ups (Cholette-Dagum, reconcile step) | S | official-stats | none | QNA Manual Examples 6.3 to 6.9 | no |
| 3 | WP3 intervals, draws, diagnostics for `FittedDisaggregation` | S to M | core | none | closed form, Monte Carlo coverage | low |
| 4 | WP4 pseudo-disaggregation harness, distortion metrics, circularity check | M | core | none | synthetic DGPs, published Monte Carlo designs | **medium to high** (interpolation-bias diagnostics) |
| 5 | WP5 reconciliation: covariances, soft constraints, identities, bounds, RAS | M | core (+ official-stats for RAS/SUT) | optional osqp or cvxpy (Apache-2.0) | QNA Manual, Di Fonzo-Marini, tsbalancing, hierarchicalforecast | medium (cross-temporal with uncertainty) |
| 6 | WP6 sensitivity / multiple-imputation driver | S to M | core | none | congenial versus non-congenial DGPs | medium to high |
| 7 | WP7 regularised and sparse disaggregation, BMA | M | core | optional scikit-learn (BSD-3) | DisaggregateTS (recorded), WP4 | low to medium |
| 8 | WP8 multivariate Chow-Lin, Santos Silva-Cardoso | M | core | none | tempdisagg, Di Fonzo (1990) | low |
| 9 | WP9 state-space disaggregation, simulation smoother, annual MF models | L | core engine + templates | none | GLS equivalence, statsmodels | medium |
| 10 | WP10 temporal aggregation of ARMA/VAR; mixed-frequency ECM | L | research plugin | optional PyMC (Apache-2.0) | simulation, identification experiments | **high** (mixed-frequency ECMs) |
| 11 | WP11 joint latent and behavioural estimation, multi-country priors | L | research plugin | optional PyMC | simulation | high, speculative |

**Advice on sequencing.** WP1 to WP3 fit inside the current consolidation and QA phase. They are mostly validation,
honest labelling and filling holes in result objects that already exist, and need no new dependencies. WP4 and WP6
are the bridge to research output and reuse existing machinery (`MonteCarlo`, `spectral`, `cycles`, provenance).
WP5 to WP8 are feature work for after the consolidation phase. WP9 to WP11 are a multi-release research programme and
should not be started until the earlier work packages have produced evidence on where reconstruction error matters.

### Candidate working papers

1. **Interpolation bias in applied macro** (WP4 + WP6): how much Denton, Chow-Lin and Cholette-Dagum reconstructions
   distort volatility, persistence, cross-correlations, turning points and behavioural parameters. Evidence from
   pseudo-disaggregation across countries, plus the circularity problem. The highest return for the least new
   machinery.
2. **Mixed-frequency ECMs with annual targets** (WP9 + WP10): quarterly adjustment speeds and long-run elasticities
   estimated from annual flows and quarterly regressors, with identification diagnostics. Compared against
   interpolate-then-estimate.
3. **Cross-temporal reconciliation with stochastic benchmarks and estimated covariances** (WP5), applied to fiscal
   or national-accounts systems: a methods and software note.
