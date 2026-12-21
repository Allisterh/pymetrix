# IMFNow: what pymetrix should take from it

Research note, December 2026. It began as an evaluation only; what was built from it afterwards is under "What was
built" in section 4.

## 1. The paper and its releases

**Citation (best match; see the caveats).** Abdel-Latif, Hany, Samuele Centorrino and Max-Sebastian Dovi (2026),
*IMFNow: The IMF Nowcasting Framework in R*, IMF Working Paper WP/26/240 (October 2026), International Monetary Fund,
Washington, DC. DOI 10.5089/9798229065092.001. Companion code: <https://github.com/HanomicsIMF/IMFNow>.

Caveats on the citation:

- I found only one candidate, and it is the November 2026 paper the project owner expected: no other IMF paper,
  older or newer, uses the name IMFNow. The title, the authors and the abstract
  (sixteen learners, circular block-bootstrap cross-validation, conformal intervals, the functions `macroNowcast`
  and `outputNowcast`, applications to Uganda and Tunisia) agree across three sources: a listing on imf.org's
  low-income-countries topic page, as summarised by a search engine; a third-party index (ScholarBro), which dates
  the paper November 2026; and the package's own repository.
- The WP number (2026/240) and the DOI come from secondary indexes reached through a search engine (a RePEc series
  listing and ScholarBro). **I could not confirm them on imf.org or elibrary.imf.org.** The imf.org landing page and
  PDF did not turn up, the guessed `wpiea2026240` PDF addresses returned 404, and elibrary.imf.org, doi.org and
  ideas.repec.org are not reachable from this environment. Check the number and add the landing-page URL before
  citing it.
- **Update, 21 December 2026: the paper's PDF has now been read** (see "The paper itself" at the end of section 4). It
  confirms the number WP/26/240 and dates the paper **October 2026**, not November; it prints no DOI or landing-page
  URL, so the DOI above is still from a secondary index. It describes IMFNow **0.0.7.1**, not 0.0.9.9.
- **Sections 2 and 3 were written before the paper was read.** The method summary below therefore comes from the abstract and from reading
  the released package (version 0.0.9.9, packaged 16 December 2026): its R code, its three vignettes and its NEWS
  file. It does not report the paper's Uganda and Tunisia results. The package itself bundles Uganda and Brazil
  data, not Tunisia's.

**Code and data released.**

| Item | Where | Licence |
|---|---|---|
| R package `IMFNow` 0.0.9.9 | github.com/HanomicsIMF/IMFNow | `GPL (>= 3)` in DESCRIPTION; **the repository has no LICENSE file** |
| Dependency `rangerts` (block-bootstrap random forest) | github.com/hyanworkspace/rangerts (not on CRAN) | not checked |
| `data_example`: quarterly panels for Uganda (2013Q1–2026Q2) and Brazil (2013Q1–2026Q3), snapshot of 23 Oct 2026 | in the package (`data/`) | no statement. It redistributes third-party series: UBOS, Bank of Uganda, World Uncertainty Index, FRED/OECD/IMF IFS, and satellite aggregates the authors computed from FAO/NOAA, Sentinel-5P/OMI and VIIRS |

What this means for pymetrix, which is BSD-3-Clause: **no IMFNow code should be copied or ported into pymetrix.**
Ideas, algorithms and published methods can be re-implemented from their descriptions and original references.
pymetrix should not vendor `data_example` either. Its Brazil series can be read from FRED directly (§5).

## 2. The method, summarised

IMFNow is built for economies with short, noisy quarterly samples, such as low-income and fragile states. It
replaces a single favourite model with a **tabular machine-learning horse race on one quarterly frame**, wrapped in
model selection, pooling and distribution-free intervals.

**Data.**

- **One quarterly table.** The user supplies a single quarterly table: a date, the target (year-on-year real GDP
  growth in the examples) and the predictors. The final row or rows have the target missing; these are the quarters
  to nowcast.
- **No mixed-frequency machinery.** Monthly and higher-frequency indicators are aggregated to quarters by the user
  beforehand: a quarterly mean, end-of-quarter for stocks, a median for satellite data.
- **Stationarity is decided automatically.** For each series, a KPSS-based `auto.arima` (BIC) chooses whether to
  first-difference it. A predictor with three or fewer distinct values is never differenced. A differenced target
  is transformed back to levels at the end.
- **Scaling.** Predictors are centred and scaled, and near-zero-variance predictors are dropped, inside the
  modelling recipe. The target is not scaled.
- **Lags.** The target and the predictors can be lagged, by default not at all. With several nowcast quarters, a
  lagged target is filled recursively from each model's own predictions.
- **Ragged edge (default).** A missing predictor in a nowcast row is imputed. When two or more are missing, each
  gap is regressed on the predictors observed in that row, and the imputed value is kept within the predictor's
  range in the fitted sample, with a forward fill as fallback. Historical rows with a gap are dropped, not filled,
  so imputed values never train or calibrate a model. Other choices are available: forward fill, dropping the row,
  dropping the predictor.
- **No input outlier treatment.** Robustness comes from guards on the ensemble's outputs (see below).
- **No real-time vintages.** All evaluation is pseudo-out-of-sample on the latest vintage, and the package's
  documentation says that revisions are not reproduced.

**Models.** There are sixteen learners in total. Eight are in the default suite:

- an elastic net (glmnet)
- sparse partial least squares
- a random forest with block bootstrap (rangerts)
- XGBoost
- BART (dbarts)
- Cubist rules
- an autoregressive neural network (NNETAR)
- a dynamic factor model (the `dfms` package)

The DFM is estimated on the quarterly panel with the target as one of its series. The nowcast is the target's
Kalman-smoothed common component, with the target set to missing in the new rows. It is not a factor regression.

Eight more are in an extended suite: an ARIMAX, linear, polynomial and RBF support vector machines, k-nearest
neighbours, a decision tree, bagged trees and a multilayer perceptron.

**Tuning and selection.**

- **Cross-validation is a circular block bootstrap, not a rolling origin.** The block length follows Patton,
  Politis and White (2009), computed on the target; it is at least 4 and at most n/4. Each of the 99 resamples
  holds out up to four observations from one block, drops the blocks that overlap it, and resamples the training
  rows from the remaining blocks. Training rows can therefore come from after the held-out quarter.
- **Grid search.** Each learner is tuned over a space-filling grid of about 100 candidate settings.
- **Selection.** The best mean cross-validated RMSE (by default) selects one model. Models within one standard
  error of the best are flagged as ties, but the choice is not changed.

**Pooling.**

- **Ensemble weights** are the models' normalised inverse cross-validated losses. Equal weights or a median are
  options.
- **Guards** protect the ensemble:
  - A model whose CV loss is more than three times the suite's median leaves the ensemble.
  - At each date, a prediction more than three training ranges from that date's median is dropped.
  - A date enters the ensemble only if at least half of the models, and at least two, predicted there.
- **Headline nowcast.** Since 0.0.9.9 the headline is an **AR-anchored ensemble**: w × AR(1) + (1 − w) ×
  ensemble. The weight w is chosen on a grid from 0 to 1 in steps of 0.1 to minimise past out-of-sample squared
  error, needs at least eight prior errors, and ties go to the smaller w.

**Uncertainty and evaluation.**

- **Intervals: expanding-window ("leave-future-out") conformal.**
  - Each model's chosen configuration is refitted on the data up to t − 1 and predicts t.
  - The band is the point ± the ⌈level·(n+1)⌉-th smallest absolute error.
  - It is symmetric and needs 19 scores for a finite 95% band.
  - The configuration is chosen once on the full sample, so the package itself claims no formal coverage.
- **The ensemble's band** is a multiplicative, asymmetric "PCS-UQ" band built from the top configurations
  (Agarwal et al. 2025).
- **Calibration pool.** Dates can be dropped from the calibration pool, for example 2020–21.
- **Model confidence set.** The R `MCS` package is run on the out-of-sample squared errors of every model and of
  the ensemble.
- **Benchmarks.** Naive, MA(4) and AR(1) forecasts are scored on the same dates.
- **Explanations.** SHAP values (DALEX) are computed for the three best models.
- **Sensitivity check.** A ragged-edge exercise compares the nowcast under imputation and under forward fill.

**Evaluation design and results.** According to the abstract, the paper evaluates point accuracy and interval
coverage for Uganda and Tunisia with a rolling-origin pseudo-real-time design. **I could not obtain the paper's
numbers** (RMSE relative to the benchmarks, coverage) and do not report any.

## 3. Against pymetrix

Sources read: `src/pymetrix/nowcast*.py`, `midas.py`, `mfbvar.py`, `vintages.py`, `vintage_files.py`,
`release_calendar.py`, `tcodes.py`, `ml_conformal.py`, `ml_explain.py`, `ml_tuning.py`, `ext/sklearn.py`,
`ext/boosting.py`, `stats/evaluation.py`, `stats/data_tests.py`, `forecasting.py`, `bootstrap.py`;
`docs/known-gaps.md` (Nowcasting, Machine learning), `docs/roadmap.md`, `docs/teaching-forecasting.md`,
`howto/nowcast-gdp.md` and the `gdp_nowcast` demo (`demos.py`).

(a) = already in pymetrix, (b) = partly there, (c) = absent.

This table is pymetrix as it was when evaluated. Most (b) and (c) rows have since been built: see
[What was built](#what-was-built).

| IMFNow component | | pymetrix today |
|---|---|---|
| Elastic net | a | `ext.sklearn.ElasticNet` (also `Lasso`, `Ridge`), the penalty chosen by time-series CV |
| Random forest | b | `ext.sklearn.RandomForest` (iid bootstrap); no block-bootstrap forest like rangerts |
| XGBoost | a | `ext.boosting.XGBoost` (and `LightGBM`) |
| SVM (linear, poly, RBF), kNN, decision tree, bagged trees, MLP | a | `SupportVectorMachine`, `NearestNeighbours`, `DecisionTree`, `Bagging`, `NeuralNetwork` in `ext.sklearn` |
| ARIMAX | a | `arima.py` with regressors; also `Equation` with lags |
| Sparse partial least squares | c | no PLS learner (scikit-learn's `PLSRegression` would cover plain PLS) |
| BART | c | none |
| Cubist rules | c | none |
| NNETAR (autoregressive neural net) | b | `NeuralNetwork` on an `Equation` with the target's lags; no NNETAR-style ensemble of 20 networks |
| DFM | b | `nowcast.DynamicFactor` is a richer mixed-frequency DFM (monthly and quarterly, blocks, EM plus L-BFGS, news). It is not offered as one learner among others on a quarterly frame. `factors.FactorModel` gives principal components |
| Bridge / MIDAS | a (beyond IMFNow) | `Bridge`, `MIDAS`, `QuantileBridge`, `TargetedPredictors`, `MixedFrequencyBVAR`, `ComponentBridge`. IMFNow has none of these |
| Mixed frequency and ragged edge | a (beyond IMFNow) | `as_of`, `ragged_edge`, `fill_edge` (AR), `fill_edge_var`, `realign`, `ReleaseCalendar`, `weekly_to_monthly` |
| Conditional linear imputation of the nowcast row, clipped to the range | c | the edge is filled by each indicator's own AR or a VAR (`fill_edge*`), not cross-sectionally from same-quarter predictors |
| Real-time vintages | a (beyond IMFNow) | `read_vintages` (ALFRED, Philadelphia RTDSM), `VintageArchive`, `revision_analysis`, a vintage-aware `nowcast_backtest` |
| Automatic stationarity decision and differencing | b | `ADF`, `KPSS` tests and FRED-MD `apply_tcodes`. No automatic per-series rule and no panel table of tests (known gap: "Building large panels") |
| Scaling inside the CV fold | a | `ext.sklearn` standardises within each training window |
| Hyperparameter grid by CV | a | `ml_tuning.tune_learner` (a full grid; no space-filling or random grid) |
| Circular block-bootstrap CV with automatic block length | c | CV is expanding-window (`ext.sklearn.time_series_folds`, i.e. `TimeSeriesSplit`). `bootstrap.Bootstrap("block")` has moving and stationary blocks for VARs and `selection_stability`, not for CV |
| A horse race over many learners, with one model selected | b | each learner fits separately. `forecasting.backtest` plus **Forecast → Evaluate → Compare many forecasts** compare them, but there is no single call that fits a suite, ranks it and selects |
| One-SE near-tie flag | c | none |
| Ensemble with inverse-loss weights | b | `forecasting.combine_forecasts` (`equal`, `inverse_mse`, `regression`) on backtests; `nowcast.combine` (points only, given weights) |
| Ensemble guards (CV-loss guard, per-date outlier guard, minimum share) | c | none |
| AR-anchored combination (shrinkage towards AR(1), w chosen on past errors) | c | none (`regression` weights are a cousin, but unrestricted) |
| Univariate benchmarks (naive, MA4, AR1) | a | `nowcast_backtest`'s `benchmark` and `backtest(...)` with AR and mean models; Diebold-Mariano via `bt.compare()` |
| Expanding-window conformal intervals | b | `ml_conformal.conformal` (split, CQR, ACI): calibration on the end of the sample with one refit, not refitted at every date (known gap). `NowcastDensity.with_past_errors` turns a backtest's errors into an asymmetric band with split-conformal ranks, which is close in spirit and, for backtests, already done better |
| PCS-UQ multiplicative ensemble band | c | none; `nowcast.combine` gives no density of a combination (known gap) |
| Calibration-pool exclusion (drop 2020–21) | b | nowcast `mask` and `outliers` exclude periods from *estimation*. `with_past_errors` takes the errors given, so the user can filter them, but there is no argument for it |
| Model confidence set | a | `stats.evaluation.model_confidence_set` (arch's `MCS`) and the app's **Compare many forecasts…** |
| SHAP | a | `ml_explain.shap_values` and `fit.shap()` for `FittedLearner`s (TreeSHAP or permutation) |
| Ragged-edge sensitivity (imputation against forward fill) | b | possible by hand (`fill_edge` against `realign`); no helper |
| Scheduled refresh and reports | a (beyond IMFNow) | `nowcast_refresh`, `pymetrix-nowcast refresh` |

**Methodological differences that would change results.** These matter if anyone compares pymetrix numbers with
IMFNow numbers, or adopts a piece of IMFNow.

1. **Cross-validation design.**
   - **What differs.** IMFNow's circular block bootstrap trains on blocks drawn from both before and after the
     held-out quarter. pymetrix's expanding windows never look ahead.
   - **Effect.** The two give different CV losses and can rank models differently. IMFNow's losses are likely to
     look better for flexible learners when the sample is short.
   - **Leakage.** IMFNow chooses each model's configuration once on the full sample and then uses it inside the
     expanding-window conformal refits. That leaks future information into the "out-of-sample" errors, and with
     them into the MCS, the ensemble weights and the anchor weight.
2. **Target transformation.**
   - **What differs.** The IMFNow examples use year-on-year growth in levels, with differencing decided by KPSS.
     pymetrix's nowcasting examples and demo use annualised quarter-on-quarter growth (`400*dlog(y)`).
   - **Effect.** Year-on-year targets are smooth and persistent, which flatters persistence-based learners and the
     AR anchor. RMSEs are not comparable across the two.
   - **Automatic differencing.** It can also flip between runs as the sample grows, changing a series'
     transformation from one vintage to the next. pymetrix requires the transformation to be explicit.
3. **Edge filling.**
   - **IMFNow** fills a missing predictor from the other predictors in the same quarter.
   - **pymetrix** forecasts each indicator from its own past (AR or VAR) at monthly frequency.
   - **Effect.** With few released indicators the two disagree most, and IMFNow's range clip bounds its imputations
     where an AR forecast is not bounded.
4. **Frequency.** IMFNow's quarterly averaging throws away within-quarter timing. pymetrix's DFM, MIDAS and bridge
   equations use it. A pymetrix DFM nowcast and IMFNow's "DFM" are different models: IMFNow's is a quarterly-panel
   DFM including the target.
5. **Outliers.**
   - **IMFNow** handles outliers only at the output: the ensemble guards and the calibration-pool exclusion.
   - **pymetrix** handles them at the input: `mask` and `outliers=k` (IQR) in the DFM, and quarters left out of a
     bridge equation's sample.
   - **Effect.** With a 2020 shock in the sample, the two treatments give materially different parameters and
     bands.
6. **Pooling weights.**
   - **IMFNow** uses inverse *CV* loss, with the guards and the AR anchor.
   - **pymetrix's** `combine_forecasts` uses inverse *backtest* MSE, equal weights or regression weights, with no
     guards.
   - **Effect.** On short samples, inverse-loss weights are noisy. The AR anchor is a shrinkage device that
     pymetrix lacks.
7. **Interval construction.**
   - **IMFNow**: symmetric |error| quantile at rank ⌈level·(n+1)⌉.
   - **pymetrix's** `with_past_errors`: an asymmetric two-tailed rank, needing 19 errors for 90%.
   - **pymetrix's** `ml_conformal` split method: symmetric, with a single calibration block at the end.
   - **Effect.** The same errors give different bands. pymetrix's asymmetric bands keep the bias, and IMFNow's do
     not.
8. **Model confidence set statistic.** pymetrix calls arch's MCS with the range statistic and the stationary
   bootstrap (1,000 draws by default). IMFNow calls R's `MCS::MCSprocedure` with B = 5000; I believe its default
   statistic is Tmax, but have not verified it. With few out-of-sample dates the survivor sets can differ.

## 4. Recommendations (ranked)

All recommendations are clean-room re-implementations from the published methods and their original references,
never ports of the GPL code.

| # | Addition | Size | Core or plugin | Dependencies (licence) |
|---|---|---|---|---|
| 1 | **A learner horse race for quarterly nowcasts**: fit a suite of `Equation` learners on one quarterly frame, score them by expanding-window CV, rank them with a one-SE near-tie flag, run the MCS on their out-of-sample errors, give SHAP for the leaders, and return a result that `nowcast_backtest` and the report accept. It mostly composes what already exists (`tune_learner`, `combine_forecasts`, `model_confidence_set`, `shap_values`, `with_past_errors`) | M | core (behind the existing `[ml]`, `[arch]`, `[shap]` extras) | scikit-learn (BSD-3), arch (NCSA, BSD-style), shap (MIT): compatible, and already optional extras |
| 2 | **A guarded and anchored combination**: an `"anchored"` method in `combine_forecasts` and `nowcast.combine` (w·AR + (1 − w)·combination, w on a grid chosen from past errors only, with a minimum history), plus optional guards (drop models whose loss exceeds k × the median; per-date outlier rule; minimum share of models present) | S | core | none |
| 3 | **Expanding-window (leave-future-out) conformal for learners**: `conformal(..., method="expanding")`, refitting at every calibration date *with the settings re-chosen inside each window* (fixing the leak noted in §3), plus a `calibration_exclude=` option for `conformal` and `with_past_errors`. It closes the known gap "the calibration periods are the end of the sample" | S–M | core | none (scikit-learn already optional) |
| 4 | **A panel stationarity table with an optional automatic rule**: ADF/KPSS for every column, a suggested transformation code, and an explicit `auto_difference` that records its choice in provenance, so that a later run can replay it. It closes the "Building large panels" known gap | S | core | none (statsmodels, BSD-3) |
| 5 | **Block-bootstrap CV as an option** in `time_series_folds` and `tune_learner` (circular or stationary blocks, block length by Politis–White/Patton–Politis–White), documented as a short-sample alternative whose folds look ahead | S | core | arch's `optimal_block_length` (NCSA), or a short native implementation |
| 6 | **Cross-sectional edge imputation**: `fill_edge(method="cross")`, which regresses a missing quarterly predictor on the same quarter's released ones, clipped to the fitted range, beside AR and VAR filling; also a ragged-edge sensitivity helper | S | core | none |
| 7 | **Missing learners**: `PLS` (scikit-learn `PLSRegression`; plain PLS, not sparse) in core; BART on stochtree as an optional `[bart]` extra; Cubist only as a separate GPL-3 plugin, not scheduled | S for PLS; M for BART | PLS and BART core; Cubist separate package | Licences checked on 20 December 2026 (`docs/design/pls-bart-cubist.md`): scikit-learn BSD-3; stochtree MIT (pymc-bart Apache-2.0 but brings PyMC and numba); `cubist` GPL-3.0, since it compiles RuleQuest's GPL edition of Cubist, so it cannot be a dependency of the BSD core |

### What was built

All seven recommendations were built on this branch on 19 and 20 December 2026, as clean-room implementations;
the commits name each. What each covers, and what it leaves out:

| # | Built | Left out (see `docs/known-gaps.md`) |
|---|---|---|
| 1 | `learner_race(formula, data, origins)` and **Forecast → Learner race…**: pseudo-real-time backtests of a suite of learners (OLS, elastic net, random forest, boosted trees, nearest neighbours by default; any learner by name), RMSE with its standard error, a one-SE near-tie flag, the MCS, combined weights, SHAP for the leaders | ranks at one horizon on point errors. Added after: tuning inside the race (`tune=`, settings chosen again at every origin), forecasting models such as an AR(1) by maximum likelihood beside the learners, ranking by the mean CRPS or log score (`score=`) |
| 2 | `combine_forecasts(anchor=...)`: shrinkage of the combination towards an anchor backtest, the weight chosen on a grid from the errors known at each origin, with a minimum history; guards `guard_loss` and `guard_spread` | not in `nowcast.combine`, which still takes given weights; no minimum-share guard |
| 3 | `conformal(..., method="expanding")`: each calibration error from a refit on the periods before it, a penalty left to CV chosen again in each window; `exclude=` leaves calibration periods out | `with_past_errors` has no `exclude` (filter the errors given) |
| 4 | `stationarity_table(data)`: ADF and KPSS for every column, a suggested transformation code, `apply()` to transform, recorded in provenance | — |
| 5 | `tune_learner(..., cv="block_bootstrap")` and `block_bootstrap_splits`: circular blocks, out-of-bag scoring | Added after: `block="auto"`, the Politis–White length (checked against R's `np::b.star`); rounded as `b.star` does, not IMFNow's round-up with at least 4 and at most n/4 |
| 6 | `data.fill_edge_cross()` and **Data → Fill the ragged edge… (Method: cross)**: a regression on the series published in the same period, clipped to the range; `cross_edge_fills` says how each cell was filled | no ragged-edge sensitivity helper |
| 7 | `PLS` (plain) in `[ml]`; `BART` on stochtree in a new `[bart]` extra (experimental, not in `[all]`), with `posterior_draws`, `predictive_draws` scored as densities by backtests, and posterior intervals in `forecast(uncertainty="simulation")`; the licences in `docs/design/pls-bart-cubist.md` | sparse PLS; Cubist (GPL-3, a separate plugin only, not scheduled) |

### Brazil cross-check (20 and 21 December 2026)

IMFNow ships the Brazil frame it documents (`data_example$BRA` in `data/data_example.rda`: 55 quarters, 2013Q1 to
2026Q3, year-on-year growth, GDP missing in the nowcast quarter), so FRED was not needed. The frame was read from the
`.rda` with the `rdata` Python package.

What was run: `learner_race("gdp ~ <the 14 predictors>", origins=("2015Q2", "2026Q1"), horizon=1)`, the record
IMFNow uses (an expanding window from its first 10 quarters, max(10, models + 2), each target quarter's predictors
observed), with IMFNow's default members that pymetrix has: elastic net, a random forest, boosted trees (scikit-learn's,
for XGBoost) and BART (`min_leaf=1, folds=3`, for the 10-quarter first windows). Untuned defaults, unlike IMFNow's
tuned grids.

| Learner | RMSE (44 quarters) | se | MCS (10%) |
|---|---|---|---|
| Elastic net | 1.47 | 0.22 | in |
| Inverse-MSE combination | 1.90 | 0.39 | in |
| BART | 2.01 | 0.48 | in |
| Boosted trees | 2.18 | 0.50 | in |
| Random forest | 2.84 | 0.55 | out |
| AR(1) | 2.79 | | |
| Combination anchored on the AR(1) | 2.07 | | |

OLS cannot be estimated on the early windows (14 regressors, 10 quarters). The anchor did not help here: the weight
on the AR(1) is 0 at the last five origins, and the anchored combination's RMSE is above the plain combination's.

**Exact checks against IMFNow's rules**, as read from its source (`anchored_nowcast.R`), on this run's errors:

- **Anchor weight.** IMFNow picks the weight on the grid 0, 0.1, ..., 1 with the least squared error over the dates
  before (first minimum), from 8 prior dates. pymetrix's `combine_forecasts(anchor=..., anchor_history=8)` gives the
  same weight at all 36 dates where the rule applies, and its anchored forecast is w·AR + (1 − w)·combination to
  machine precision. Before 8 dates IMFNow gives no anchored forecast; pymetrix uses the combination (weight 0).
- **Conformal half-width.** IMFNow's is the ceiling(level·(n + 1))-th smallest absolute error (infinite past n, none
  with fewer than 5); pymetrix's `conformal_quantile` gives the same at 50%, 68%, 80%, 90% and 95% for every n from 5
  to 44 (200 comparisons). The rules differ only through floating point: pymetrix subtracts 1e-12 before the ceiling,
  so at 68% with n = 74, 149 or 174 (below 200) it takes one rank lower than a plain ceiling; at 50%, 80%, 90% and
  95% they never differ below 200.

**Bugs found and fixed** (commit `7171ae5`): an elastic net keeping as many coefficients as observations raised
`ZeroDivisionError` (the standard error of the regression with no residual degrees of freedom), which stopped its
backtest at the first window; and BART on a window too small for its leaf size gave stochtree's error, not
pymetrix's.

**IMFNow on the same frame.** `macroNowcast(gdp ~ ., data = data_example$BRA, models_list =
.default_models[c("Elast", "RF", "XGboost", "BART")], seed = 1234, grid_levels = 10, compute_shap = FALSE,
difference = "none")`, on R 4.3.3 with IMFNow 0.0.9.9 (commit `29df6eb`), run outside this repository: 42 minutes.
Sparse PLS was left out (it needs `mixOmics`, from Bioconductor, which this environment could not reach; `plsmod` was
removed from a local copy's dependencies to install the package, nothing else changed). `difference = "none"` keeps
the record in year-on-year levels like pymetrix's; `grid_levels = 10` is a tenth of the default tuning grid.

| | IMFNow (tuned once, whole sample) | pymetrix (defaults) | pymetrix (tuned at each origin) |
|---|---|---|---|
| Elastic net | 1.23 | 1.47 | 1.29 |
| Combination (IMFNow's guarded inverse-loss Ensemble; pymetrix's inverse MSE) | 1.88 | 1.90 | 1.76 |
| BART (dbarts; stochtree) | 2.07 | 2.01 | 2.05 |
| XGBoost; boosted trees | 2.31 | 2.18 | 2.17 |
| AR(1) (pymetrix: least squares; by maximum likelihood, `SARIMA` in the race) | 2.71 | 2.79; 2.71 | |
| Random forest (rangerts block bootstrap; scikit-learn) | 2.75 | 2.84 | 2.29 |

RMSE over the same 44 quarters (2015Q3 to 2026Q2); the outturns agree exactly. **The ranking is the same** in both,
learner for learner. IMFNow's tuned elastic net is clearly better than pymetrix's untuned one; the rest are within
about 0.15.

**Tuned inside the race** (the last column; `learner_race(..., tune=...)`, added after this comparison, 21 minutes):
each learner's settings searched again at every origin by expanding-window cross-validation on the quarters up to
it only, so unlike IMFNow's record no settings were chosen with later data. Grids: elastic net penalty 0.01 to 3 by
roughly half-decades and mixing 0.1, 0.5, 0.9; forest leaf size 1, 3, 5 and share of regressors 0.3, 0.6, 1; boosted
trees depth 1 to 3 and learning rate 0.03, 0.1; BART 50 or 200 trees. The elastic net closes most of the gap to
IMFNow's (1.29 against 1.23, the rest plausibly IMFNow's whole-sample choice); the random forest improves most (2.84
to 2.29, with a small leaf and a third of the regressors at nearly every origin) and the combination with it; the
learners keep the same order. The AR(1)s differed (one-step forecasts up to 1.3 points apart on the first, short
windows): IMFNow fits `stats::arima(order = c(1, 0, 0))` by exact maximum likelihood, and pymetrix's benchmark here
was least squares. With the AR(1) by exact maximum likelihood in the race (`learners={..., "AR(1)": SARIMA(series="gdp")}`,
added after this comparison) the two records agree: the one-step forecasts are within 1e-4 of IMFNow's at 43 of the
44 dates (median gap 1.5e-5), and the RMSE is 2.708 against 2.712. The exception is 2016Q2, from a 13-quarter window
where R's optimiser runs to the unit-root boundary (AR 1.000, with a convergence warning) and pymetrix keeps the
model stationary (0.96): forecasts 0.19 apart.

**Faster tuning** (same race, on a 4-core machine). The 21 minutes above were one process with every candidate also
fitted on the whole window. Scoring candidates on the cross-validation's fits alone, with the searches in 8
processes (`workers=8`), took 5.6 minutes and gave the identical table, settings for settings. Searching only at every
fourth origin as well (`retune_every=4`) took 3.3 minutes, with RMSEs within 0.05 of every-origin tuning: elastic
net 1.24, combination 1.73, BART 2.02, boosted trees 2.18, random forest 2.29; the same order.

**Tuned as IMFNow tunes: held-out blocks** (21 December 2026). IMFNow chooses each learner's settings on held-out
blocks of the sample (appendix A; `block_holdout_splits` here), not on expanding windows. The race was run again with
the tree learners and BART searched that way at every fourth origin, and the elastic net still on expanding windows
(the race tunes a penalised regression only on those), the AR(1) by maximum likelihood as the benchmark:

| Learner | Expanding windows | Held-out blocks, `tune_block="auto"` | Held-out blocks, `tune_block="imfnow"` | IMFNow |
|---|---|---|---|---|
| Elastic net (expanding in every run) | 1.24 | 1.24 | 1.24 | 1.23 |
| Combination (inverse MSE) | 1.73 | 1.80 | 1.79 | 1.88 |
| BART | 2.02 | 2.15 | 2.15 | 2.07 |
| Boosted trees; XGBoost | 2.18 | 2.17 | 2.18 | 2.31 |
| Random forest | 2.29 | 2.29 | 2.29 | 2.75 |
| AR(1) | 2.71 | 2.71 | 2.71 | 2.71 |

RMSE over the same 44 quarters. The settings chosen changed (boosted trees of depth 1 at most origins instead of
about half; the forest using 0.6 of the regressors more often), the errors hardly did: within 0.01 for the trees, and
the same order of learners as IMFNow's. So on this sample the resampling does not explain why IMFNow's random forest
(2.75) is worse than pymetrix's (rangerts' block bootstrap inside the forest is the more likely difference). BART is
0.13 worse than with expanding windows; it is the one learner whose errors moved, and one seed of one chain.
`"auto"` and `"imfnow"` gave the same block (5 quarters) on the whole sample and nearly the same races; IMFNow's floor
and cap matter on the first, short windows (2 quarters at 10, a quarter of the sample). Each run took 16.5 to 17
minutes with `workers=8`: held-out blocks fit every candidate 50 times per search.

Three things this check found and fixed:

- **BART stopped on resampled data.** On a held-out-block sample that repeats a few quarters (4 distinct among 11
  rows), the trees fit every row, the error variance fell to zero under stochtree's improper default prior (shape and
  scale 0), and stochtree raised "`global_error_variance` must be a positive scalar" (5 of 100 fits at the 2016Q2
  origin). BART now has Chipman, George and McCulloch's prior, as dbarts (IMFNow's BART) and R's BART: 3 degrees of
  freedom, the least-squares residual standard deviation at its 90% quantile.
- **The race could not pass the block settings.** `learner_race` gains `tune_block` (a number, `"auto"` or
  `"imfnow"`), `tune_held_out` and `tune_draws`, which reach every search, in worker processes too, and a penalised
  regression in a block-tuned race is tuned on expanding windows instead of being refused. The first run here needed
  a script that replaced the race's search in one process: 40 minutes.
- **IMFNow's block rule.** `block="imfnow"` is IMFNow's `cv_plan_custom`: `np::b.star`'s circular length, rounded,
  at least 4, at most a quarter of the sample (rounded down). The paper says the length is rounded up (p. 39), and
  the first run's script did that; IMFNow's code rounds it (`b.star(round = TRUE)`, whose ceiling is of a whole
  number).

**BART's log score.** In these races BART's mean log score is about −4.8 against −1.7 to −2.9 for the others, though
its CRPS is the best of the tree learners. Two pandemic quarters decide it: BART's posterior predictive is narrow,
and it missed 2021Q2 by 9.7 points (log score −70.6) and 2020Q2 by 6.2 (−32.6); the other learners' normal densities,
with the cross-validated RMSE as standard error, are wider. It is not the new prior: with fixed settings over the same
quarters, the mean log score is −3.9 with it and −13.1 with stochtree's default (−323 at 2021Q2), and without those
two quarters about −1.65 against −1.88. On a sample with a pandemic, rank densities by CRPS, not the log score.

**Exact agreement on IMFNow's own records:**

- pymetrix's anchor weight (`forecasting._anchor_weight`, the rule behind `combine_forecasts(anchor=...)`), given
  IMFNow's Ensemble, AR(1) and outturns date by date, reproduces IMFNow's `w_ar` at all 36 dates (weights from 0 to
  0.5).
- pymetrix's `conformal_quantile`, given IMFNow's anchored absolute errors, reproduces IMFNow's own
  `.anchor_half_width` at 50%, 68%, 80%, 90% and 95% for every n from 5 to 36 (160 comparisons).

Only numbers are kept here; no IMFNow code or data is in the repository.

Not recommended:

- **Copying IMFNow's quarterly-only design over pymetrix's mixed-frequency tools.** pymetrix is ahead on mixed
  frequency, release calendars, vintages and news. The gain from IMFNow is the ML-suite workflow and pooling
  discipline for data-poor countries, not its data model.
- **PCS-UQ ensemble bands.** They are new (2025) and I have not checked them independently; revisit them after
  recommendation 3.

**Reproducing an exercise and validating against it.**

- **Uganda and Tunisia.** The paper's Uganda and Tunisia exercises are **not reproducible with public data through
  pymetrix's connectors**:
  - The Uganda inputs come from UBOS and the Bank of Uganda, which have no pymetrix connector, and from satellite
    aggregates the authors computed themselves.
  - I could not see the Tunisia data at all.
  - The IMF SDMX connector may carry some IFS quarterly series for these countries, but I have not checked
    coverage.
- **Brazil (feasible).** The package's Brazil example is built only from FRED, and pymetrix reads FRED (`fred://`,
  with an API key). The GDP series is `NGDPRSAXDCBRQ`. The other fifteen predictors are named and described
  (OECD industrial production, retail volume, confidence, capacity utilisation, interbank rate and share prices; IFS
  exports and imports; the H.10 exchange rate; IMF iron-ore and soybean prices; the World Uncertainty Index), but
  their FRED IDs are not all listed in `R/data.R`, so they would need to be looked up.
- **Suggested check: a Brazil cross-check against IMFNow.**
  1. Build the Brazil quarterly frame from FRED with pymetrix, as year-on-year growth for 2013Q1–2026Q3, matching
     `data_example$BRA`.
  2. In R, run `IMFNow::macroNowcast` on the default suite with `seed = 1234`, keeping `nowcast_oos`.
  3. In pymetrix, run the horse race from recommendation 1 with the matching learners: elastic net, random forest,
     XGBoost, MLP, plus an AR(1).
  4. Compare three things:
     - per-model out-of-sample RMSE at the shared calibration dates, expecting the same ranking rather than equal
       numbers, given the CV and leakage differences in §3;
     - the conformal half-widths for identical error vectors, which should match exactly when the same rank rule
       is used;
     - the AR-anchor weight w, which should match exactly given identical inputs, because the rule is
       deterministic.
  5. Run IMFNow outside the pymetrix repository and CI, since it is GPL R code. Store only the numbers as an
     external reference in the validation register.

### The paper itself (read 21 December 2026)

The PDF of WP/26/240 (45 pages) was read after everything above. Page numbers are the paper's own.

**It describes an earlier version, 0.0.7.1** (pp. 6, 39), so several things in sections 2 and 3 are 0.0.9.9's, not
the paper's:

- **No anchor and no guards.** The headline is the best model and the inverse-CV-loss ensemble; poorly performing
  models "receive smaller weights but are not discarded" (p. 10), and the ensemble exists only where all models
  predicted (p. 40). The AR-anchored combination and the guards (recommendation 2) are 0.0.9.9's.
- **Nine default models**, the ninth an ARIMAX with orders chosen by BIC (p. 14); the univariate benchmark is
  `auto.arima` by BIC, non-seasonal (p. 29), not an AR(1). SHAP is for the best model only (p. 12).
- **Edge imputation** regresses a missing predictor on all the others, re-estimated inside every resample and
  calibration window (p. 8); the paper does not mention the range clip.
- **Mixed frequency** is possible through U-MIDAS-style lags entered as regressors (pp. 4, 15), with no example.

**Confirmed from the text:**

- **The leak.** "Configurations are selected once, on the full sample, and refitted in each window, not
  re-selected; the usual finite-sample conformal coverage guarantee therefore does not apply exactly" (pp. 39–40).
  The record that feeds the model confidence set and the coverage checks carries it. The paper's rolling-origin
  backtest (section 6) is different: tuned once at the earliest origin with later rows dropped, then reused, so its
  settings see no later data but are not re-tuned (p. 28). pymetrix's `learner_race(tune=...)` re-tunes at every
  origin.
- **The block length** is `np::b.star`'s circular length of the target, rounded up, at least 4, at most ⌊n/4⌋
  (p. 39): 18 for Uganda, capped to 13, and 4 for Tunisia. (IMFNow's code rounds rather than rounds up: see the
  Brazil cross-check.) pymetrix's `block="auto"` gives the same unrounded length (checked against `b.star`), rounded
  as `b.star` does, without the floor or the cap; `block="imfnow"` adds them.
- **The resampling differs from pymetrix's.** Each replication holds out the first min(b, 4) periods of one random
  block, removes every block that touches them, and trains on n − a rows drawn from the rest (p. 39).
  `block_bootstrap_splits` instead scores every period a sample left out, with no blocks removed around them, so
  its training periods sit right next to its scored ones. IMFNow's leakage control is the better design; it was
  built afterwards as `tune_learner(cv="block_holdout")` and `block_holdout_splits` (also `tune_cv=` in the race).
- **Settings in the paper:** 49 resamples and 25 candidates per model from a space-filling design (pp. 18, 40);
  the model confidence set uses R's `MCS` package with 5,000 seeded block-bootstrap replications (p. 23). The test
  statistic is not stated.
- **Conformal details:** the first calibration window is max(10, M + 2) = 11 periods; fewer than five scores give no
  interval; the ensemble's score is studentised by the spread of the top 10 configurations of every model, with a
  floor of 1% of the target's standard deviation (pp. 39–40).

**The results** (year-on-year real GDP growth, 53 quarters to 2026Q1, 14 predictors; pp. 17–30):

| | Uganda | Tunisia |
|---|---|---|
| Best model by CV (RMSE) | random forest, 2.15 | PLS, 2.43 |
| Nowcast for 2026Q2 (outturn) | 5.51 best, 5.21 ensemble (6.8) | 2.64 best, 2.38 ensemble (2.3) |
| 8-origin backtest RMSE: best, ensemble, univariate ARIMA | 1.59, 2.15, 1.83 | 0.83, 0.71, 1.41 |
| Ensemble's 95% interval, median width | 22.3 points | 351.8 points |
| Coverage of 80% intervals, 17 dates, best; ensemble | 100; 94 | 88; 82 |

The authors draw the same lesson as the Brazil check above: in a fifty-quarter panel "the ranking of best model
against ensemble is not stable" (p. 29). Tunisia's very wide ensemble bands come from the pandemic errors left in
the calibration pool, which the paper leaves to the analyst (pp. 27–31). Eight origins cannot tell nominal from
conservative coverage, as the paper says. A companion paper, *Nowcasting GDP in a data-poor environment*, studies
the design by Monte Carlo and across about 60 economies (pp. 6, 34).

**What it changes here.** Recommendation 3, re-tuning inside each window, stands, and the authors' own words now
support it. Recommendation 2 and the anchor rows describe 0.0.9.9, not the paper. One new gap, since built: the leakage-controlled
held-out window in the block bootstrap (`cv="block_holdout"`). The paper's results cannot be reproduced: its data come from the IMF's
NowHub pipeline and Haver (pp. 16, 41–43).

## 5. Uncertainties to resolve

- **Citation.** The paper confirms WP/26/240 and October 2026. The DOI is from a secondary index (the paper
  prints none), and the imf.org landing-page URL is unknown.
- **The paper itself.** Read on 21 December 2026 (end of section 4); resolved, including how its rolling-origin
  backtest relates to the conformal refits.
- **Package licence.** GPL-3+ is declared, but there is no LICENSE file. Treat it as GPL-3+ regardless.
- **Third-party licences.** `pymc-bart` (Apache-2.0) and the Python `cubist` wrapper (GPL-3.0) were checked on 20
  December 2026 (`docs/design/pls-bart-cubist.md`); `rangerts` is still unchecked. Verify it before adding it.
- **Defaults move.** Confirmed: the paper describes 0.0.7.1 (nine default models with an ARIMAX, no anchor, no
  guards), and 0.0.9.9 changed all three.
- **The R MCS default statistic** (Tmax) is from memory; the paper does not state it.
