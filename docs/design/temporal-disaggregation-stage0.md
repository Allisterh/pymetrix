# Temporal disaggregation and mixed-frequency econometrics: Stage 0 audit and plan

Design note, 19 December 2026 · pymetrix 0.1.0a30 at `main` efbd2e5 · **Status (22 December 2026): carried out for 0.1.0a31.
P1, P2 and P4 to P12 are done and P3 in part (section 7's table); `pymetrix-mixedfreq` (P11) is experimental and not
yet published. The rest of the note is the proposal as written.**

This note answers the brief in [temporal-disaggregation-and-mixed-frequency.md](temporal-disaggregation-and-mixed-frequency.md)
(the "brief"), section 43. It builds on the item-by-item inventory in
[research/temporal-disaggregation-gap-analysis.md](../../research/temporal-disaggregation-gap-analysis.md) (the
"gap analysis"), which classifies the 71 capabilities of an earlier version of the proposal as present, partial or
absent, with file and function names. This note does not repeat that inventory. It adds:

- what the brief asks for beyond that version (metadata, masks, constraint engine, conditional covariance, temporal
  aggregation utilities, CI tiers, integration boundaries);
- the architecture, API and plan the brief requests;
- the decisions the maintainer needs to take.

Sections follow the brief's list: 1 capability audit, 2 gap analysis, 3 architecture, 4 dependencies, 5 literature
mapping, 6 public API, 7 phased plan, 8 validation strategy, 9 decisions, 10 complexity and risk.

**The short version.**

- **Much of Stages 1 and 2 already exists.** Core `TemporalDisaggregation` already has every classical method in the
  brief's table, with any aggregation matrix (calendar and fiscal years, overlapping windows), soft constraints and
  extrapolation. `reconcile` and `solve_balancing` already do exact two-way reconciliation. The metadata the brief
  asks for (measure, prices including chained, seasonal adjustment status, units, release lag, observation status
  flags) is already on `Variable` and `Dataset.flags`.
- **The work in those stages is hardening:** validation against R tempdisagg, honest masks and flags, conversion
  taken from metadata rather than defaulted, conditional covariance, and a general constraint object with covariance
  weighting and soft constraints. It is not new estimators.
- **Brief PRs 1 to 4 therefore collapse into two smaller PRs**, and brief PRs 5 to 7 into two.
- **Stages 4 and 5 can reuse a lot:** `MonteCarlo`, the real-time study pattern, spectral and cycle-dating tools,
  provenance and lineage, and the Kalman engine.
- **Stages 6 and 7 are research.** They should live in a separate, experimental plugin.

---

## 1. Repository capability audit (beyond the gap analysis)

### 1.1 Architecture and conventions that bind the design

- **Flat core modules, one concept per spec.** A frozen spec dataclass with `.fit(...)` returns a frozen `Fitted*`
  result with `.summary()` (a `Table`), `.plot()` (a `Figure`), `.provenance`, `_repr_html_`, and usually `params`,
  `cov` and `check`/`diagnostics()`.
- **Public vocabulary** is governed by `docs/notes/api-conventions.md` ("one name per concept", enforced by a test):
  - `method=` chooses a variant;
  - `draws=` counts replications;
  - `seed=` is the seed;
  - `coverage=` sets interval width;
  - `span=` sets an estimation window.
  Renames go through `renamed_arguments`.
- **Provenance** (`metadata.Provenance`) already records most of what brief §3.5 asks for: data vintages, spec,
  method, sample and `sample_definition`, `rows`, `nobs`, `dropped`, `seed`, `converged`, `warnings`, `messages`,
  `resolved` (automatic choices), `options`, `backend`, a data fingerprint and the package version. Every result type
  but `Results` carries one.
- **Recorded calls.** `@api("pymetrix:...")` records calls for saved projects and script replay. Each dialog writes
  a script line that replays to the same numbers.
- **Plugins and the extension API.** Domain toolkits start as plugins (`docs/design/plugin-split.md`) and use only
  `pymetrix.extension` (versioned). `conversion_matrix` and `solve_balancing` are already exported there (API 1.14).
- **Formula and expression language** (`pymetrix.expr`). It is pymetrix's own parser, with no Python `eval`, and
  since 0.1.0a30 matrix expressions are evaluated from an allowlist. Model formulas already take:
  - lags (`L(x, k)`, `x[-1]`);
  - seasonal dummies (`seasonal()`);
  - interventions (`pulse("2020Q2")`, `step(...)`, `ramp(...)`, `temporary(...)`, `seasonal_pulse(...)`);
  - series operations (`deflate`, `rebase`, `splice`, `implicit_deflator`).
  Whether `TemporalDisaggregation` accepts each of these in its formula is untested. It is a Stage 1 test item.

### 1.2 Frequency, metadata and missing data

| Brief asks (§5.3, §3.1, §3.6) | Exists | Where |
|---|---|---|
| Observation frequency, reference period | Yes | pandas `PeriodIndex` on the time axis, any frequency including `Y-JUN` fiscal years (`Dataset.to_freq("Y-JUN")`) |
| Aggregation rule | Yes, per series | `Variable.measure` (`stock`, `flow`, `rate`, `index`, `ratio`, `count`). `Dataset.to_freq` uses it (flows and counts summed, stocks last, rates and indices averaged). **`TemporalDisaggregation` does not: it defaults to `conversion="sum"` whatever the measure.** |
| Seasonal adjustment status | Yes | `Variable.adjustment` (`nsa`, `sa`, `swda`, `trend`). Not read by disaggregation or reconciliation. |
| Units and scaling | Yes | `Variable.units`, `Variable.scale` |
| Prices: current, constant, chain-linked | Yes | `Variable.prices` (`current`, `constant`, `chained`, `none`). **Not read by `reconcile`**, so an additive identity on chained volumes is not refused. |
| Publication date | Yes | `Variable.release_lag`, `Variable.vintage`, `ReleaseCalendar`, `Dataset.as_of`, `VintageTable` |
| Observation status | Yes | `Dataset.flags` with `metadata.Status` (`normal`, `estimated`, `provisional`, `forecast`, `break`). **Disaggregation and reconciliation write-back do not set them**, so interpolated and extrapolated values look like observations once written into a dataset. |
| Explicit missing-data handling | Mostly | Disaggregation refuses indicators with gaps and drops low-frequency periods without values (both stated). `fill_edge` and `realign` are explicit, never automatic. |
| Sources and external references | Yes | `Variable.source`, `source_key`, `external_ref` (e.g. `tsdesk://...`), `derived_from`, `recipe` |

### 1.3 Estimation infrastructure relevant to the brief

| Area | Module(s) | Relevance |
|---|---|---|
| Disaggregation, GLS core | `disaggregation.py`: `_gls`, `_gls_soft`, `_ar1_cov`, `_rw_cov`, `_litterman_cov`, `_denton`, `_cholette_dagum` | The brief's §6.2 formulation is what `_gls` does (with `scipy.linalg` solves). Covariances are dense n×n. Denton has first or seasonal differences, **no second differences**. |
| Reconciliation | `reconciliation.py`: `reconcile`, `solve_balancing`, `_constrained_minimum` (particular solution plus null space) | Exact constraints only. Diagonal or proportional weights. Contradictions reported. Dense. |
| ECM, cointegration | `ardl.py`, `vecm.py`, `vecm_restrictions.py`, `cointegrating_regression.py`, `panel_time_series.py` | Single-frequency only. The natural comparison estimators for brief §17.4 (ECM on interpolated data). |
| VAR family | `var.py`, `bvar*.py`, `mfbvar.py`, `favar.py`, `tvpvar.py`, `varma.py` | `MixedFrequencyBVAR` is monthly and quarterly only. `varma.py` holds VARMA machinery useful for implied-aggregate checks. |
| State space | `statespace.py` (`StateSpace`, `FittedStateSpace`, `UnobservedComponents`, `kalman_filter`, `kalman_smoother`, `disturbance_smoother`, exact diffuse likelihood), `models/_kalman_compiled.py` | Constant system matrices (`d`, `Z`, `H`, `c`, `T`, `R`, `Q`). No observed regressors in measurement. No simulation smoother. `.simulate` is unconditional. Filtered and smoothed states exposed. Innovations through `KalmanOutput`. |
| Factor models, nowcasting | `nowcast.py` (`DynamicFactor` on statsmodels `DynamicFactorMQ`, `Bridge`), `midas.py`, `nowcast_*.py`, `real_time_study.py`, `vintages.py` | Monthly and quarterly. Real-time and pseudo-real-time distinction already made and labelled (`real_time` versus quasi-real time; "partial real time" coverage). |
| Bayesian | `mcmc.py`, `nuts.py`, `bvar*.py`, `bayes*` | Own samplers, so no PyMC is needed for Stage 7 prototypes. |
| Monte Carlo, sweeps | `simulation.MonteCarlo` (spawned seeds, workers, `truth=` bias and RMSE, failures kept), `sweeps.py`, `sensitivity.py` | The engine for brief §12 to §14. |
| Evaluation | `stats/evaluation.py` (DM, MZ, GW, Clark-West, Christoffersen coverage), `forecasting.py`, `spectral.py`, `cycles.py` (`date_cycles`, `concordance`) | The metric building blocks for brief §12.2. |
| Lineage | `_lineage.py`, `Provenance`, `Variable.derived_from` / `recipe` | The basis for the indicator-overlap diagnostic (brief §13). |

### 1.4 "PyMetricsModels", TimeSeriesDesk and SAMWISE

- **"PyMetricsModels" is not a separate package.** It is this package's former name: `io/parquet.py` keeps
  `LEGACY_KEYS = (b"pymetricsmodels",)` to read old files. Its model-level functionality is now:
  - core `pymetrix.models` and `statespace`;
  - the `pymetrix-macro` plugin (DSGE, measurement maps, Kalman and particle filters, moved out of core in 0.1.0a26).

  The brief's integration table (§34) should read "pymetrix-macro" for that row.
- **TimeSeriesDesk** is reached through the `pymetrix-timeseriesdesk` plugin (`tsdesk://` addresses; `Variable.external_ref`). It is
  not on PyPI, is optional, and is not a dependency of anything in the brief.
- **SAMWISE** is not referenced anywhere in the repository. Keeping it outside is the status quo.

### 1.5 Testing, CI and documentation conventions

- **Markers** (`pyproject.toml`):
  - `reference(*estimators, ref, what, tol)` feeds the validation register (`scripts/make_validation_register.py`
    → `docs/reference/validation-register.md`);
  - `slow` (over about 20 s; nightly, or with `--run-slow` / `PYMETRIX_SLOW=1`);
  - `timing`;
  - `network` (a network guard refuses outside hosts in tests).
- **Reference fixtures** live in `tests/fixtures/reference/` as a generating script (`.R`) plus a recorded `.json`,
  with `make_reference.py` (e.g. `glmnet_selection.R/.json`, `relaimpo_swiss.R/.json`, `imf_qna_2017.json`).
  **This is the pattern for tempdisagg and DisaggregateTS fixtures: GPL output recorded, no code copied, nothing
  imported at run time.**
- **CI** (`.github/workflows/tests.yml`):
  - a matrix of OS and Python versions;
  - a core-only install job (optional-dependency separation already exists);
  - a wheel-install job with plugins;
  - coverage;
  - the slow tier on schedule or on release.
  `references.yml` checks help-page references against Crossref weekly, so new references need DOIs.
  `dynare-reference.yml` and `jdemetra-reference.yml` run outside-software checks separately: the model for any
  JDemetra+ benchmarking check.
- **Benchmarks** live in `benchmarks/` (`model_speed.py` etc.). That is where brief §25's cases go.
- **Documentation:**
  - help topics with references;
  - How-do-I walkthroughs (`docs/how-do-i`);
  - tutorials, `docs/known-gaps.md` and `docs/validation.md`, updated in the same PR as the code;
  - the CHANGELOG.
  Design notes not listed in the site builder's `INCLUDED_DESIGN` stay internal, so this note and the brief need no
  navigation change.
- **Direction.** `docs/roadmap.md` describes 0.1.0a30 as "mainly checks and consolidation". The principle is
  "integrate, do not rewrite; validate native code".

---

## 2. Gap analysis against the brief

Legend: **Exists**, **Extend** (an existing object gains it), **New** (new code, possibly in an existing module),
**Conflict** (the brief's proposal clashes with an established convention).

| Brief § | Requirement | Status | Notes |
|---|---|---|---|
| 5.1 | One Y = Cy + e representation shared by all methods | Extend | `conversion_matrix` / aggregation matrices are shared by disaggregation and reconciliation. Soft e exists in disaggregation (`_gls_soft`). State space and conditional simulation do not use it yet. |
| 5.2 | Sum, average, first, last, weighted, user C | Exists | Weighted averages through a user C. |
| 5.2 | A→Q, A→M, Q→M, fiscal years ending any month, overlapping windows, missing benchmarks, partial coverage | Exists | Tests for mixed calendar and fiscal years. A low period not fully covered is refused (`conversion_matrix`) rather than silently partial. Brief: "irregular observation availability" works through a C with arbitrary rows. |
| 5.3 | Metadata | Exists (not used) | See §1.2. Disaggregation ignores `measure`, `adjustment` and `prices`. |
| 5.4 | Sparse; no inverses; conditioning diagnostics | Extend | Solves and Cholesky are used, but matrices are dense. No condition-number or rank report in results. |
| 6.1 | The six methods | Exists | Second-difference Denton: **New** (small). |
| 6.2 | Shared GLS infrastructure | Exists | `_gls`. |
| 6.3 | iid / AR(1) / RW / integrated AR(1) residuals; fixed, estimated, bounded parameters | Exists | iid is Chow-Lin with rho fixed at 0. Bounds are explicit (`rho_bounds`) and a bound hit is reported in the summary. **Extend:** also record it in `provenance.warnings`. |
| 6.4 | Trends, seasonal dummies, lags, interventions | Probably exists | The formula language has them; tests are needed. **New:** a warning for parameters close to the number of low-frequency observations (only "fewer than three periods" is refused today). |
| 6.4 | Mixed-frequency indicators aggregated to the target | Extend | `Dataset.to_freq` does it explicitly; a monthly indicator for quarterly targets is a user step today. |
| 6.5 | Backcast, extrapolate, flag extrapolated | Extend | Extrapolation exists. **No mask** of benchmarked, extrapolated or backcast periods on the result, and no `Dataset.flags` on write-back. |
| 6.5 | Updating with new benchmarks | Exists in effect | Refit. A revisions view through `VintageTable` / `qna_revisions`. |
| 6.6 | Preliminary series, adjustments, reconstructed Y, benchmark residuals, coefficients, residual parameters, parameter covariance | Mostly exists | `.series`, `.gaps`, `.params`, `.cov`, `.rho`. **Extend:** preliminary (Xβ̂ or the indicator) and adjustment series. |
| 6.6 | Conditional reconstruction covariance, labelled intervals (conditional versus with parameter uncertainty), optimisation diagnostics | New | See WP3 in the gap analysis. |
| 6.7 | `ChowLin(...)` class, `benchmark=`/`indicators=`, `.disaggregated` | Conflict | Keep `TemporalDisaggregation(formula, method=...)`, `.fit(low, high)`, `.series` (see §6). |
| 6.8 | Validation against tempdisagg | New | The most visible gap (`docs/known-gaps.md`, `docs/validation.md`). |
| 7.1–7.2 | Constraint engine: Ay = b and Hy = d + η, matrix and declarative forms, safe parser | Extend | `solve_balancing` takes matrix constraints, exact only. **New:** a structured constraint object, soft constraints, an identity parser on `pymetrix.expr`. |
| 7.3 | Constraint diagnostics | Extend | Contradictions reported. **New:** rank, redundancy, unidentified variables and infeasible bounds. |
| 8.1–8.2 | Covariance-weighted update, singular W*, mixed hard and soft | New | The null-space solver handles singular cases. The covariance form is new. |
| 8.3 | Covariance structures | New | Today there are only per-component weights and proportional variance. |
| 8.4 | Bounds, non-negativity (off by default), fixed values, smoothness | Partial | Fixed values and smoothness exist. Bounds are new and need a QP. |
| 8.5 | Forecast reconciliation including distributions and paths | New | Same engine. Paths are reconciled by conditioning each draw (exact for Gaussian linear constraints). |
| 9.1 | Sequential multivariate disaggregation and reconciliation | Extend | `reconcile` after `TemporalDisaggregation` per component is today's two-step route. It lacks covariance from step 1. |
| 9.2 | Joint multivariate estimation | New | Di Fonzo (1990); Proietti (2011). |
| 9.3 | National accounts example, chain-linking respected | Extend | The official-stats QNA round already separates current prices from chain-linked volumes (`QNAResult.discrepancy`). **New:** `reconcile` refusing an additive identity on `Prices.CHAINED` series unless asked. |
| 10 | Regularised, sparse, ensemble | New | — |
| 11 | Conditional simulation, simulation smoothing, parameter uncertainty | New | Except `MixedFrequencyBVAR`, which already draws latent monthly paths. |
| 12 | Pseudo-disaggregation, metrics, scarcity, real-time | New harness, existing parts | The pseudo-real-time versus real-time labelling convention exists (`real_time_study.py`). |
| 13 | Provenance and indicator overlap | Extend and new | Lineage exists; an indicator-level provenance record on disaggregated series and the overlap check are new. |
| 14 | Monte Carlo parameter recovery | Extend | `MonteCarlo(truth=)`; the DGP library is new. |
| 15 | State space: time-varying Z_t, B_t x_t, simulation smoother, cumulators, constraints, output masks | Extend | Engine changes in `statespace.py` (or statsmodels `MLEModel`; a decision). |
| 16–17 | Mixed-frequency dynamic regression and ECM | New, research | — |
| 18 | DFM with annual target and never-observed quarterly GDP | Extend | `DynamicFactorMQ` is monthly and quarterly only; annual needs an own model (after 15). |
| 19 | MF-VAR, BMF-VAR, priors, multi-country | Partial | `MixedFrequencyBVAR` (M/Q, Minnesota). |
| 20 | Temporal aggregation utilities (A^k, Q_k, ARMA and VAR aggregation, roots) | New | Small for point-sampled states; research for flows. |
| 21 | Five new subpackages | Conflict | Flat modules plus plugins (see §3). |
| 22 | Dependencies | See §4 | — |
| 23–24 | Result contents, errors | Extend | Error classes exist (`DataError`, `SpecificationError`, `NotFoundError`). Use them, not new hierarchies. |
| 25 | Benchmarks | New | Add to `benchmarks/`. |
| 26–30 | Tests and CI tiers | Exists (framework) | §8. |
| 31–33 | Documentation and examples | New content | Help topics, How-do-I pages, tutorials. Example data must be synthetic or licence-cleared. |
| 34 | Integration boundaries | Exists | §1.4. |

**Duplication risks if the brief were followed literally:**

- `pymetrix/simulation/` would collide with the existing `simulation.py` (`MonteCarlo`).
- `diagnostics/revision_analysis.py` would duplicate `vintages.revision_analysis` and official-stats `qna_revisions`.
- `mixed_frequency/dynamic_factor.py` would duplicate `nowcast.DynamicFactor`.
- `mixed_frequency/aggregation.py` would duplicate `conversion_matrix` and `Dataset.to_freq`.
- Per-method classes would duplicate `TemporalDisaggregation` and break saved projects and the dialog.

---

## 3. Proposed architecture

**Principle:** extend the existing objects and add a few private shared kernels, so every estimator uses the same
aggregation, conditioning and constraint code. No subpackages in core.

| Concern (brief §3.3) | Home | Contents |
|---|---|---|
| Frequency and aggregation operators | `disaggregation.py` today. **Proposed: a public `pymetrix/aggregation.py`**, re-exported from `disaggregation` and `extension` so nothing breaks | `conversion_matrix`, `aggregation_matrix`, a `measure`→conversion rule shared with `Dataset.to_freq`, an optional sparse return, row labels |
| Statistical estimation (classical) | `disaggregation.py` | Methods as `method=` values; second-difference Denton; preliminary and adjustment series; masks; conditional covariance |
| Constraint specification | **New public `Constraints` object** in `reconciliation.py` (or `pymetrix/constraints.py`) | A, b, H, d, R, row labels, the source text of each identity, which series and periods each row touches; built from matrices or from identity strings parsed by `pymetrix.expr` (linear only) |
| Numerical reconciliation and conditioning | **New private `pymetrix/_conditional.py`** | `condition(mean, cov, constraints)` → mean, conditional covariance (or a factor), and a report; `draw(...)` for constrained Gaussian draws. Uses Cholesky or QR of AWA′, a null-space route for singular W, and sequential soft-then-hard updates. Used by disaggregation (intervals and draws), `reconcile` / `solve_balancing` (covariance form), and later the state-space simulation smoother check. |
| Conditional simulation | Methods on results (`FittedDisaggregation.draws`, `Reconciliation.draws`) returning a **`Paths`** result | Paths plus seed, parameters drawn or fixed, constraint check, `quantiles()`, `to_dataset()`, `propagate(estimator)` |
| Diagnostics and evaluation | **New `pymetrix/disaggregation_study.py`**, modelled on `real_time_study.py` | `pseudo_disaggregation(...)` → `DisaggregationStudy` (`statistics()`, `compare()`, `recovery()`, `plot()`) |
| Indicator overlap | `_lineage.py` / provenance, plus a check in `Equation.fit` and the other regression fits | `indicator_overlap(result_or_dataset, regressors)` |
| Temporal aggregation of models | Small, established utilities in core (point-sampled AR and VAR: A^k, Q_k, roots with checks). Flow aggregation of ARMA and VAR in the research plugin. | — |
| State-space engine | `statespace.py` | Time-varying `d_t` from data (regressors), optional time-varying `Z_t` and `T_t` (cumulators), simulation smoother, masks on outputs |
| Mixed-frequency behavioural models | **New plugin `pymetrix-mixedfreq`** (working name), experimental label | MF dynamic regression, MF-ECM, annual-target DFM, flow-aggregation likelihoods, identification diagnostics |
| National-accounts workflow and examples | `pymetrix-official-stats` | Cholette-Dagum in `BENCHMARKING`, reconcile step in `QNARound`, expenditure-GDP example, chain-linked handling |
| Fiscal-year example | `pymetrix-fiscal` or a core How-do-I page | Monthly administrative data to fiscal-year totals |
| Country-specific anything | Outside the repository (country model repositories) | — |

How the brief's layout maps onto pymetrix:

| Brief path | pymetrix home |
|---|---|
| `disaggregation/{base,denton,cholette,chowlin,fernandez,litterman}.py` | `disaggregation.py` (exists) |
| `disaggregation/{regularized,ensemble}.py` | `disaggregation.py` methods, plus a `DisaggregationAverage` result, or `bma.py` reuse |
| `reconciliation/{constraints,covariance,temporal,cross_sectional,cross_temporal,solvers}.py` | `reconciliation.py` + `Constraints` + `_conditional.py` |
| `mixed_frequency/aggregation.py` | `aggregation.py` (moved from `disaggregation.py`) |
| `mixed_frequency/{state_space}.py` | `statespace.py` (extend) |
| `mixed_frequency/dynamic_factor.py` | `nowcast.DynamicFactor` (exists, M/Q) + plugin (annual target) |
| `mixed_frequency/{dynamic_regression,mfvar,mfecm}.py` | `pymetrix-mixedfreq` plugin; `mfbvar.py` (exists) |
| `simulation/{conditional,parameter_uncertainty}.py` | `_conditional.py` + result methods |
| `simulation/monte_carlo.py` | `simulation.py` (exists) |
| `diagnostics/{reconstruction,parameter_recovery}.py` | `disaggregation_study.py` |
| `diagnostics/indicator_overlap.py` | lineage and provenance |
| `diagnostics/revision_analysis.py` | `vintages.revision_analysis`, `qna_revisions` (exist) |

---

## 4. Dependency assessment

| Package | Licence | Status today | Role in this programme | Recommendation |
|---|---|---|---|---|
| NumPy, SciPy, pandas | BSD-3 | core | everything; `scipy.sparse`, `scipy.linalg` (Cholesky, QR, `null_space`), `scipy.optimize` (`lsq_linear`, `trust-constr`) | Enough for Stages 1 to 4, including simple bounds |
| statsmodels | BSD-3 | core | DFM (`DynamicFactorMQ`), compiled Kalman filter, `MLEModel` (time-varying matrices, simulation smoother) | Reuse where it fits (decision D9) |
| scikit-learn | BSD-3 | optional `[ml]` | penalised paths | Not needed: GLS-whitened ridge, lasso and elastic net are small (coordinate descent on at most ~50 columns). Use scikit-learn only as a test cross-check. |
| osqp | Apache-2.0 | none | QP for bounds and non-negativity in reconciliation | Optional extra `[qp]` if `scipy` proves too slow or inaccurate; imported only when `bounds=` is given |
| CVXPY | Apache-2.0 | none | general convex problems | Not recommended: it pulls several solvers. osqp covers the QP. |
| PyMC (PyTensor) | Apache-2.0 | none | Bayesian MF models | Not recommended for core: pymetrix has its own MCMC and NUTS (`mcmc.py`, `nuts.py`). Reconsider only in the research plugin. |
| R tempdisagg 1.2.0 | GPL-3 (CRAN) | design note names it as oracle | recorded fixtures | Recorded output only (precedent: `glmnet_selection.R`) |
| Python tempdisagg 0.6.6 | MIT | none | cross-check | Secondary only: it follows R tempdisagg's design, so agreement with it is not independent (brief §27) |
| R DisaggregateTS 3.0.1 | GPL-3 (CRAN, checked 19 December 2026) | none | sparse TD fixtures | Recorded output only |
| JDemetra+ 3 benchmarking | EUPL-1.2 | used by `pymetrix-seasonal` via JPype | Cholette-Dagum and Denton second reference | Separate workflow like `jdemetra-reference.yml` |
| hierarchicalforecast | Apache-2.0 (to confirm at use) | none | reconciliation reference | Recorded output, or a test-only optional import |
| FoReco (R) | GPL-3 (to confirm at use) | none | cross-temporal reconciliation reference | Recorded output only |
| macroframe-forecast (IMF; Ando, Das and Orazbayev, IMF WP/25/172) | to check | none | smooth forecast reconciliation reference | Recorded output, if the licence allows |

No new mandatory dependency is needed for any stage.

---

## 5. Literature-to-implementation mapping

Verification status:
- **(B)**: bibliographic details checked online on 19 December 2026 against publisher, IMF or RePEc listings. Full
  texts were not read for this note.
- **(S)**: a standard reference cited in the code or tests already, or well established. Re-check at implementation.

Rule for every implementation PR: implement from the original paper or manual, not from secondary descriptions, and
cite the equation numbers in the docstring and help topic.

| Reference | pymetrix estimator | Specification implemented or proposed | Reproducible example | Status |
|---|---|---|---|---|
| Denton (1971) (S) | `method="denton"`, `"denton-additive"` | Cholette's modification (no fixed initial value), first or seasonal differences; second differences proposed | IMF QNA Manual Example 6.2 (tested) | Implemented. Second differences are an extension of the same criterion. |
| Dagum and Cholette (2006) (S); IMF QNA Manual 2017 ch. 6 (S) | `method="cholette-dagum"`; `reconcile` | Regression-based benchmarking, AR(1) error, λ in [0, 1], bias options; covariance of the benchmarked series proposed | Example 6.3 (tested); Examples 6.4–6.9 (to add) | Implemented (rho fixed). Variance is proposed. |
| Chow and Lin (1971) (S) | `method="chow-lin"`, `"chow-lin-minrss"` | GLS with AR(1); rho by ML or min RSS | tempdisagg `swisspharma` (to record) | Implemented; unvalidated externally |
| Fernández (1981) (S) | `method="fernandez"` | Random-walk residual | tempdisagg (to record) | Implemented |
| Litterman (1983) (S) | `method="litterman"`, `"litterman-minrss"` | Random walk with AR(1) increments | tempdisagg (to record) | Implemented |
| Santos Silva and Cardoso (2001) (S) | — | Dynamic Chow-Lin | tempdisagg `dynamic` methods | Absent (known gap) |
| Sax and Steiner (2013, R Journal) (S) | — | tempdisagg's conventions (rho bounds, min-RSS variants) | — | The validation oracle |
| Di Fonzo (1990, REStat) (S) | proposed joint multivariate TD | Multivariate BLUE with temporal and contemporaneous constraints | Di Fonzo's example if published numerically | New, Stage 2b |
| Di Fonzo and Marini (2011) (S) | `reconcile(method="denton")` | Multivariate Denton; two-step reconciliation | Their examples (to record) | Implemented; unvalidated externally |
| Stone, Champernowne and Meade (1942) (S) | `reconcile(method="least-squares")`, `solve_balancing` | Least-squares balancing | QNA Manual 6.5 | Implemented |
| Proietti (2006, Econometrics Journal) (S) | proposed state-space TD | Chow-Lin, Fernández and ADL in state-space form, diffuse start, logs | Must equal GLS results exactly | New, Stage 5 |
| Proietti (2011), *Multivariate temporal disaggregation with cross-sectional constraints*, J. Applied Statistics 38(7), 1455–1466 (B) | proposed joint multivariate TD | Multivariate random-walk and integrated-random-walk models; binding constraints only for current-price aggregates | — | New, Stage 2b. **Correction to the brief:** the paper is about cross-sectional constraints, not common factors. Common factors with aggregation constraints are Proietti and Moauro (2006). |
| Mariano and Murasawa (2003) (S) | `MixedFrequencyBVAR(aggregation="growth")`, `DynamicFactorMQ` | Growth-rate aggregation weights | — | Implemented (M/Q) |
| Moauro and Savio (2005) (S) | proposed template | Multivariate structural TD | — | New, Stage 5 |
| Mosley, Eckley and Gibberd, *Sparse temporal disaggregation* (JRSS A, 2022) (S, re-check) | proposed `method="sparse-chow-lin"` | The published estimator (penalised GLS, its tuning rule) | DisaggregateTS output | New, Stage 3, named apart from generic penalties |
| Mosley et al., *Disaggregating Time-Series with Many Indicators: An Overview of the DisaggregateTS Package*, R Journal 16(4), 62–73 (2024) (B) | — | Package conventions | — | Validation source |
| Koop, McIntyre, Mitchell and Poon (2023), *Reconciled estimates of monthly GDP in the United States*, JBES 41(2), 563–577 (B) | research plugin | Bayesian MF-VAR with expenditure and income measures as noisy readings of true GDP | Their published data (figshare) | Stage 7 reference; also a test case for `MixedFrequencyBVAR` extensions |
| Girolimetto, Athanasopoulos, Di Fonzo and Hyndman (2024), *Cross-temporal probabilistic forecast reconciliation: methodological and practical issues*, IJF 40(3), 1134–1151 (B) | proposed `reconcile` on paths | Probabilistic cross-temporal reconciliation, covariance choices | Their replication code (licence to check) | New, Stage 2c |
| Athanasopoulos, Hyndman, Kourentzes and Panagiotelis (2024), *Forecast reconciliation: a review*, IJF 40(2), 430–456 (B) | — | Background, MinT | — | Reference |
| Ando (2024), *Smooth Forecast Reconciliation*, IMF WP/24/66 (B) | proposed smoothness option in `reconcile` | MinT plus HP penalty in one QP; closed form under linear constraints | macroframe-forecast package (WP/25/172) | Extension, Stage 2c. **Correction to the brief:** it is by Ando, not "IMF (2024)". |
| Barrett (2025), *Estimated Monthly National Accounts for the United States*, IMF WP/25/134 (B) | research plugin | Joint monthly GDP and eight components matching quarterly accounts; Kalman filter with GMM-estimated parameters | Published data (ZIP) | Stage 5 and 7 reference. **Correction:** author Barrett. |
| Akbal and Giannone (2026), *Nowcasting Low-Income Countries Through Global Linkages*, IMF WP/26/107 (B) | research plugin | DFM with global and regional components to estimate missing quarterly GDP | — | Stage 7 reference |
| Musa, Umba, Szabo et al. (2024), DRC projection model (DRCMOD), IMF WP/24/126 (B) | none (a country model) | Semi-structural quarterly projection model, with nowcasting and near-term models | — | An application context; out of scope for pymetrix code |
| Biljanovska and Meyer-Cirkel (2016), *Testing Shock Transmission Channels to Low-Income Developing Countries*, IMF WP/16/102 (B) | `docs/design/global-var.md` (a GVAR design note; no module yet) | GVAR with country ECMs, 24 LIDCs, 1990Q1–2013Q4 | — | Context. It uses quarterly data for LIDCs, which itself raises the interpolation question. |
| Amemiya and Wu (1972); Brewer (1973); Wei (1981); Stram and Wei (1986); Lütkepohl (1987); Marcellino (1999) (S) | proposed aggregation utilities | Implied ARMA and VAR orders and parameters under stock and flow aggregation | Analytic | New, Stage 6 |
| Palm and Nijman (1984); Nijman and Palm (1990) (S) | proposed identification diagnostics | Identification under incomplete sampling | — | New, Stage 6 |
| Zadrozny (1988); Seong, Ahn and Zadrozny (2013); Ghysels and Miller (2015) (S) | proposed MF-ECM | Likelihood with mixed stock and flow data; VECM with mixed frequencies; cointegration tests | — | New, Stage 6 |
| Rubin (1987); Meng (1994) (S) | proposed `propagate` | Rubin's rules only under congeniality | — | Stage 4 |
| Durbin and Koopman (2002) (S) | proposed simulation smoother | Simple and efficient simulation smoother | Agreement with statsmodels' | Stage 5 |

**Technical checks on the brief itself** (see also the gap analysis §3):

- **§6.2 and §8.1–8.2 formulas:** correct. Under exact constraints, W* is singular of rank n − rank(A), so the
  implementation must factor it through the null space rather than invert it. Conditioning first on soft and then on
  hard constraints gives the joint Gaussian answer, in either order.
- **§9.2, sequential versus joint:** sequential equals joint conditioning only if two things hold:
  1. the step-1 covariances W* are carried into step 2 (not heuristic weights);
  2. there is no prior cross-component covariance and β is treated as known.

  With GLS-estimated β per component, the two differ. Using W* from step 1 also avoids double-counting the annual
  benchmarks, because W* is already singular in those directions. Denton-based preliminaries have no covariance, so
  their reconciliation is a heuristic weighting and must be labelled so.
- **§20 (A^k and Q_k):** correct for point-sampled states. For flows, the aggregate is a sum of states: augment the
  state (a cumulator) and derive the implied ARMA rather than converting parameters.
- **§20.1 (ρ_Q = ρ_A^{1/4}):** correct for positive scalar point-sampled AR(1), as stated. For flows the annual AR
  root is still ρ⁴, but an MA term appears, so fitted annual autocorrelations are not ρ⁴.
- **§3.1** ("must not be presented as increasing the number of independently observed outcomes"): this implies a
  degrees-of-freedom caution on downstream regressions on disaggregated series. The overlap check (§13) can carry it.

---

## 6. Proposed public API (sketch, following conventions)

Names follow `docs/notes/api-conventions.md`. Everything is an extension of existing objects unless marked new.

```python
from pymetrix import TemporalDisaggregation, reconcile, Constraints   # Constraints: new

# Stage 1: classical disaggregation, hardened
td = TemporalDisaggregation("gdp ~ ip + seasonal()", method="chow-lin",
                            conversion=None)        # None (proposed default): from Variable.measure; refuses if unknown
fit = td.fit(annual, quarterly)                     # unchanged signature (aggregation=, span=)
fit.series             # unchanged
fit.preliminary        # new: X @ beta (regression methods) or the indicator (Denton, Cholette-Dagum)
fit.adjustment         # new: series - preliminary
fit.status             # new: per period "benchmarked" | "extrapolated" | "backcast"
fit.diagnostics()      # new Table: log likelihood, AIC/BIC, condition number of CX, rho profile, bound hits
fit.contributions()    # new: beta_k * x_k and the distributed residual, by period
fit.to_dataset()       # new: the series with Dataset.flags set (estimated / forecast) and Variable metadata
                       #      (derived_from, measure, prices, adjustment copied; extra["disaggregation"]= provenance id)

# Stage 4a: uncertainty
fit.intervals(coverage=0.9, parameters=False)   # DataFrame lower/upper; parameters=True adds beta (and sigma^2) error;
                                                # the frame's attrs and the summary say which
fit.covariance(parameters=False)                # the conditional covariance (dense n x n; a factor for large n)
paths = fit.draws(draws=1000, parameters=True, seed=1)   # new Paths result; every path meets C y = Y exactly
paths.frame; paths.check(); paths.quantiles([0.05, 0.5, 0.95]); paths.to_dataset(draw=17)
sens = paths.propagate(lambda d: Equation("c ~ gdp").fit(d))   # Sensitivity result: distributions, between/within
                                                               # variability; Rubin's rules only when checks pass

# Stage 2: constraints and covariance-weighted reconciliation
c = Constraints.from_identities(quarterly, ["gdp = cons + inv + gov + x - m + sd"],   # pymetrix.expr, linear only
                                low=annual, conversion=None)                         # temporal rows from metadata
c = c.soft({"gdp": 0.5})          # the gdp benchmark becomes H y = d + eta with sd 0.5
c.report()                        # rank, redundant rows (kept for audit), inconsistent rows, unidentified series
rec = reconcile(quarterly, constraints=c, covariance=W,     # W: matrix | "denton" | "least-squares" | fits' covariances
                fixed=["gov"], bounds={"m": (0, None)})     # bounds: optional QP extra
rec.check(); rec.diagnostics(); rec.draws(draws=500, seed=1)
reconcile(quarterly, ["cons", "inv", "gov"], "gdp", low=annual)   # today's call keeps working

# Stage 4b: evaluation
study = pseudo_disaggregation([TemporalDisaggregation("gdp ~ ip", method=m) for m in ("denton", "chow-lin", "fernandez")],
                              data, target="gdp", to="Y")     # aggregates, withholds, reconstructs
study.statistics()   # level/growth RMSE, MAE, bias, correlation, volatility ratio, ACF/CCF and spectral distortion,
                     # turning-point concordance, interval coverage and score; small-sample notes
study.recovery(lambda d: ARDL("c ~ gdp", lags=1).fit(d))   # coefficients on true vs reconstructed vs drawn data
indicator_overlap(Equation("gdp ~ credit").fit(data))      # new: flags regressors that built the dependent variable

# Stage 6 utilities (core part)
aggregate_var(A, Q, k=4, sampling="point")   # A^k, Q_k (point-sampled); sampling="flow" -> in the research plugin
```

API points needing approval are D2 to D6 in §9.

---

## 7. Phased implementation plan

The brief's PRs are regrouped to match what exists. Sizes: S ≈ under 1 week, M ≈ 1 to 3 weeks, L ≈ over 3 weeks
of focused work.

| New PR | Brief PRs | Contents | Size | Home | Prerequisites |
|---|---|---|---|---|---|
| **P1** | 1, 4 (validation) | **Done 19 December 2026:** `tests/test_disaggregation_tempdisagg.py` (15 matched cases plus documented differences); it found that min-RSS minimised the unweighted RSS, now fixed (CHANGELOG). This design note and the brief (done). Record R tempdisagg fixtures for chow-lin (maxlog, minrss variants), fernandez, litterman, denton-cholette and denton (additive and proportional, first differences), sum, average and last conversions, A→Q and Q→M. Add `@pytest.mark.reference` tests. Document every difference (rho bounds, min-RSS variant, initial conditions). Update `validation.md` and `known-gaps.md`. | S | core tests and docs | — |
| **P2** | 1, 2, 3 (hardening) | **Done 19 December 2026** (D3 with one deviation, see D3; benchmark figures in Appendix: P2 benchmarks). Move aggregation operators to `aggregation.py` (re-exported). `conversion=None` from `Variable.measure` (D3). `status` mask; `preliminary` / `adjustment`; `to_dataset()` writing `Dataset.flags`; bound hits into `provenance.warnings`; small-sample warning; formula tests for `seasonal()`, `L()`, `step()`; second-difference Denton; `diagnostics()`, `contributions()`; benchmarks for brief §25's first two cases. | M | core | P1 (so refactors are checked against the oracle) |
| **P3** | — | **Partly done 19 December 2026:** Cholette-Dagum in `BENCHMARKING` with Example 6.3 as a test, and "Not yet" texts refreshed; Examples 6.5, 6.6 and 6.9 checked against core `reconcile` (multivariate Denton); the Manual's two-step balancing criterion (equation 22) added as `reconcile(method="relative")` and checked against Examples 6.7 to 6.9; and the `QNARound` reconcile step (`reconcile="two-step"` or `"denton"`, with `controls=`) reproduces Examples 6.6 and 6.8 through `compile_qna`: **P3 done.** Official-stats: Cholette-Dagum in `BENCHMARKING`; reconcile step in `QNARound`; QNA Manual Examples 6.4 to 6.9 as tests; refresh "Not yet" texts. | S | official-stats | none (can run beside P2) |
| **P4** | 5, 6 | **Done 19 December 2026**, without bounds (P9) or `Reconciliation.draws` (P6, which has the `Paths` type); `_conditional.draw` exists and is tested. The sparse path is chosen from 300 unknowns; see Appendix: P4 benchmarks. `_conditional.py` (conditioning and draws, singular-safe). `Constraints` (matrix and identity forms, soft rows, `report()`). `reconcile` and `solve_balancing` take `constraints=` and `covariance=`; chained-volume refusal. Optional sparse path. Invariance and property tests. | M | core | P2 |
| **P5** | 7 | **Done 19 December 2026**: `reconcile(covariance={component: fit})`; equality with joint conditioning tested (and the differences: Denton weights, the coefficients' error); expenditure-GDP example in official-stats. Sequential multivariate disaggregation (each component's fit covariance → `reconcile`), documented equivalence conditions; expenditure-GDP example with current prices versus chained volumes (official-stats). | M | core + official-stats | P4 |
| **P6** | 9 (part) | **Done 19 December 2026.** Rho is held at its estimate (not drawn); the residual variance is drawn (multivariate t) with `parameters=True` where it is estimated with a degrees-of-freedom correction. `propagate` stays with Stage 4. `intervals`, `covariance`, `draws` on `FittedDisaggregation` (regression methods, Cholette-Dagum); `Paths` result; `Reconciliation.draws`. | S–M | core | P4 (uses `_conditional.py`) |
| **P7** | 10, 11 | **Done 19 December 2026.** `recovery` compares a regression on each method's reconstructions with the one on the withheld series; the §14 Monte Carlo (interpolation attenuating a regressor left out of the indicators; Rubin coverage) is a slow test, the mixed-frequency comparators staying with P11. Indicator provenance is also written by `Reconciliation.to_dataset`. `disaggregation_study.py`: pseudo-disaggregation, metrics, scarcity scenarios, `recovery`, `indicator_overlap` plus the `Equation.fit` caution, `Paths.propagate` with honest labelling. Slow Monte Carlo tier. | M | core | P6 |
| **P8** | 8 | **Done 20 December 2026.** `sparse-chow-lin` is DisaggregateTS's `spTD` (lasso path, least-squares refit of each step, BIC; rho by Brent) and matches its recorded output; the generic `penalty=` methods are checked against glmnet on the same whitened regression, with rho on a 41-point grid. Recorded difference: on one fixture DisaggregateTS's Chow-Lin stops at a local likelihood maximum. Ridge, lasso and elastic net on the GLS-whitened regression; the published sparse Chow-Lin as its own method; averaging over specs (benchmarks preserved by construction); time-series-aware tuning. DisaggregateTS fixtures. | M | core | P2; P7 for the evaluation |
| **P9** | 6 (bounds), forecast reconciliation | **Done 20 December 2026.** Bounds need no QP extra (D8): an exact active-set method over `_conditional`'s equality solver, a HiGHS feasible start, infeasibility reported as the least relaxation; truncated draws by rejection or Gibbs. `reconcile_paths`, `Paths.from_draws`, `shrinkage_covariance` (matched to FoReco 1.3.1: MinT ols/wls/sam/shr, immutable, non-negative, bounds). Smoothness checked against Ando's closed form (macroframe-forecast not run: it needs CVXPY). `JointDisaggregation`: Sigma (x) V with random walk, AR(1) or white noise, ML with an analytic gradient; equal to the univariate fits when diagonal without an identity; Monte Carlo against sequential (10 of 12 better, RMSE about 9% lower). No outside implementation to compare with. Bounds via optional QP; reconciliation of forecasts and paths; smoothness option (Ando 2024); joint multivariate TD (Di Fonzo 1990, Proietti 2011). | M–L | core | P4 |
| **P10** | 12 | **Done 20 December 2026.** A new private module, `statespace_tv` (the heavily used `statespace` is unchanged): time-varying `d_t`, `Z_t`, `H_t`, `c_t`, `T_t`, RQR_t; exact diffuse start by de Jong's augmented filter (profile and diffuse likelihoods); output masks with cross-period covariances; Durbin-Koopman simulation smoother (vectorised over draws). Chow-Lin and Fernández templates with a cumulator (separate spans) equal P2's GLS to about 1e-12 (series, β, covariances, likelihood), for sum, average, first, last; `engine="state-space"` on `TemporalDisaggregation`. Checked against statsmodels' exact diffuse smoother (1e-10) and dense conditioning. Logs (nonlinear aggregation) not attempted. State-space engine: time-varying `d_t` (regressors), `Z_t`, `T_t`; simulation smoother; output masks; state-space Chow-Lin and Fernández templates that must equal P2's GLS numbers. | L | core | P2, P6 |
| **P11** | 13, 14 | **Done 20 December 2026.** The plugin `pymetrix-mixedfreq` (experimental) on the P10 engine, reached through `pymetrix.extension.TimeVaryingSystem`: `MixedFrequencyRegression` (lags 0 to 2, AR(1) errors, indicators as measurement equations) and `MixedFrequencyECM`, equal to Chow-Lin to 1e-13 where they coincide; profile-likelihood identification diagnostics and a parametric bootstrap; `aggregate_arma` and `aggregate_var` (checked against statsmodels and simulation). The §14 Monte Carlo (`recovery_experiment`, 200 replications): interpolate-then-OLS rho bias -0.087, beta +0.162, 95% coverage 0.43 and 0.34; the direct likelihood with an indicator -0.026 and +0.020, coverage 0.95 and 0.96; without the indicator coverage 0.95 and 0.92 but rho RMSE 0.25. A 40-replication version is a slow test. Not done: MF-VAR estimation (P12). `pymetrix-mixedfreq` plugin (experimental): MF dynamic regression, MF-ECM, identification diagnostics, flow aggregation of ARMA and VAR; Monte Carlo per brief §14. | L | new plugin | P10, P7 |
| **P12** | 15 | **Done 20 December 2026.** MF-BVAR (core): months with years and quarters with years, sum aggregation, the sum-of-coefficients and initial-observation dummies, and a steady-state prior (`SteadyStatePrior`), its sampler checked by Geweke's joint-distribution test (which fails when a precision is planted wrong). `AnnualTargetDFM` (plugin): components never measured quarterly from indicators' factors, adding up across time and components; equal to Chow-Lin and Fernandez to 1e-9 with zero loadings; quarterly GDP-change errors 0.53 to 0.61 of Fernandez's on simulated data. `MultiCountryBVAR` (plugin): exchangeable prior with estimated tightness, Geweke-tested (a planted error gives z = -16), pooled and separate limits, short samples borrowing more, `prior_sensitivity()`. Reduced form only; no new dependency. Annual-target DFM, MF-BVAR extensions (annual, more priors), multi-country priors. | L | plugin | P11 |

**Release mapping** (brief §39 to §41):

- **First usable release:** P1 to P5. Most of the brief's MVR list is already shipped; P1 to P5 close validation,
  masks, constraints, covariance weighting and the worked example.
- **Second release:** P6 to P8.
- **Third release:** P9 to P11, then P12 when ready.

**Fit with the current consolidation phase:**

- P1 and P3 are pure QA and can start immediately on approval.
- P2 is hardening of existing code.
- P4 onwards is new feature work and should wait for the maintainer's call on when consolidation ends (D17).

---

## 8. Numerical validation strategy

1. **Tiers mapped to existing CI:**
   - fast unit and property tests run in the default `tests.yml` job;
   - reference tests carry `@pytest.mark.reference(...)` and so appear in the validation register;
   - Monte Carlo experiments carry `@pytest.mark.slow` (nightly or release);
   - optional-dependency tests (`[qp]`, scikit-learn cross-checks) use `pytest.importorskip` and run in the full-extras
     job, not the core-only job;
   - nothing reaches the network (the network guard).
2. **Reference fixtures:** a generating script plus recorded JSON in `tests/fixtures/reference/`, each with the
   package name, version, date, R or Python version and the exact call. Sources:
   - R tempdisagg 1.2.0 (primary);
   - R DisaggregateTS 3.0.1;
   - JDemetra+ benchmarking (separate workflow);
   - the IMF QNA Manual Examples 6.2 to 6.9;
   - Di Fonzo and Marini's published examples;
   - hierarchicalforecast or FoReco for reconciliation;
   - statsmodels for state-space filters and smoothers.

   Python tempdisagg agreeing with R tempdisagg does not count as two references.
3. **Analytic checks**, already the house style:
   - KKT systems for constrained problems;
   - closed forms (proportional indicator → Denton reproduces it; rho → 1 → Cholette-Dagum approaches Denton);
   - state-space versus GLS equivalence (P10).
4. **Properties** (seeded, parametrised random cases; no new test dependency):
   - benchmarks and identities hold to `rtol` scaled by the data's magnitude;
   - idempotence (reconciling a reconciled set changes nothing);
   - invariance to row and column reordering and to units (scaling all series by k scales the answer by k);
   - PSD conditional covariances;
   - singular W* handled;
   - sequential = joint conditioning where theory says so, and ≠ where it does not;
   - the same seed gives the same draws for any `workers`;
   - no future data in real-time studies (checked by construction, as in `real_time_study`).
5. **Tolerances:** relative to scale (e.g. `rtol=1e-10` on constraints, `atol = 1e-12 * max|Y|`). Reference
   comparisons use the decimals the reference prints or stores, recorded with the `tol=` in the marker.
6. **Edge cases (brief §29):** each becomes a named test. Collinear and constant indicators must give
   `SpecificationError` with the reason, not a pseudo-inverse answer.
7. **Monte Carlo evidence** (P7, P11): replications enough for Monte Carlo standard errors under a stated threshold.
   The results table reports those standard errors. Conclusions in docs are worded to their precision.

---

## 9. Decisions requiring maintainer approval

| # | Decision | Recommendation |
|---|---|---|
| D1 | Adopt the brief as a design document, with this note authoritative where they differ | Yes |
| D2 | Keep `TemporalDisaggregation(formula, method=...)`, `.fit(low, high)`, `.series`; no per-method classes | Yes (saved projects, dialogs and the naming test depend on it) |
| D3 | `conversion` default: `None` = from `Variable.measure` (as `to_freq` does), refusing when unknown. This is a behaviour change: today the default is `"sum"`. | Yes, with `renamed_arguments`-style migration: saved calls keep `"sum"` explicitly, and the CHANGELOG notes it. **As built:** a series with no measure is summed, with the reason in `provenance.resolved`, rather than refused (refusing would break nearly every existing call); the dialog writes `conversion='sum'` explicitly. |
| D4 | Move aggregation operators to a public `aggregation.py` (re-exported from `disaggregation` and `extension`) | Yes |
| D5 | A structured `Constraints` object and an identity parser on `pymetrix.expr` (linear, allowlisted) | Yes |
| D6 | `draws()` returning a new `Paths` result type (with provenance, saved like other results) | Yes |
| D7 | Sparse matrices: internal only, chosen by size; public returns stay dense unless asked | Yes |
| D8 | Bounds: SciPy first; optional `[qp]` extra with osqp only if needed; no CVXPY | Yes |
| D9 | State space: extend `statespace.py` (own engine) with time-varying terms and a simulation smoother, versus building MF models on statsmodels `MLEModel` | Extend own engine for templates that must match GLS exactly. Allow statsmodels-backed models where they already exist (DFM). |
| D10 | Write `Dataset.flags` (estimated, forecast) and copy metadata when a disaggregated series is written into a dataset, by default | Yes |
| D11 | The indicator-overlap check: a note in summaries and `provenance.warnings` (not an exception) | Yes |
| D12 | Rubin's rules: offered only when the analysis variables are among the imputation model's indicators and parameters are drawn; otherwise "sensitivity analysis" only | Yes |
| D13 | Name the published sparse estimator separately (`"sparse-chow-lin"`) from generic penalties (`penalty=`) | Yes |
| D14 | Mixed-frequency behavioural econometrics in a new experimental plugin, not core | Yes |
| D15 | Bayesian work uses pymetrix's own samplers; PyMC only inside the research plugin if ever | Yes |
| D16 | Example and tutorial data: synthetic, or public data whose licence allows redistribution (recorded in the dataset's metadata) | Yes |
| D17 | Timing: P1 and P3 now (QA); P2 now or after the consolidation phase; P4 onwards after it | Owner's call |
| D18 | The brief's §34 table: replace "PyMetricsModels" with `pymetrix-macro`; TimeSeriesDesk interop through `Variable.external_ref` and flags, with no dependency either way | Yes |

---

## 10. Development complexity and risks by stage

| Stage (brief) | New PRs | Complexity | Main risks | Mitigation |
|---|---|---|---|---|
| 0 Audit | (this note) | — | Brief and code diverge again as work proceeds | Update this note's tables in each PR |
| 1 Aggregation and classical TD | P1, P2, P3 | Low | Reference mismatches from conventions (rho bounds, min-RSS variants, Denton initial conditions); D3 breaking scripts | Record and document every difference; migrate saved calls |
| 2 Reconciliation | P4, P5, P9 | Medium | Singular covariances; heuristic weights mistaken for covariances; chained-volume identities; performance with many components | Null-space solver (exists); labels; refusal on `Prices.CHAINED`; sparse path and benchmarks |
| 3 Regularised and ensemble | P8 | Medium | Tuning with 15–25 annual points is fragile; annual fit does not mean quarterly accuracy (brief §10.4) | Evaluate only through P7's pseudo-disaggregation; say so in docs |
| 4 Simulation and evaluation | P6, P7 | Medium | Mislabelled inference (MI versus sensitivity); Monte Carlo cost in CI | D12; slow tier; seeds |
| 5 MF state space | P10 | High | Engine changes touch a heavily used module; diffuse initialisation with cumulators; log aggregation is nonlinear | Exact equivalence tests with GLS; statsmodels cross-checks; logs as an approximation only, documented and tested |
| 6 MF behavioural econometrics | P11 | High (research) | Weak identification of quarterly parameters from annual data; nonstandard inference for MF-ECMs | Experimental label; identification diagnostics; Monte Carlo before claims |
| 7 Bayesian and multi-country | P12 | High (research) | Priors doing the identification; compute cost | Prior-sensitivity reports; own samplers |

**Most important risk overall:** scope. The consolidation phase is valuable, and the strongest early contribution
is P1, P3 and P7 (validation, the QNA follow-ups, and interpolation-bias evidence), not new estimators.

## Appendix: P2 benchmarks

`python benchmarks/disaggregation_speed.py`, brief §25's first two cases, one indicator, rho estimated. Recorded 19
December 2026 on a 4-processor x86_64 Linux container (Python 3.13, NumPy 2.5, OpenBLAS 0.3.34); figures from other
machines differ.

| Method | 20 years, 80 quarters: ms | MB | 30 years, 360 months: ms | MB |
|---|---|---|---|---|
| chow-lin | 14 | 0.2 | 86 | 2.3 |
| chow-lin-minrss | 14 | 0.2 | 110 | 2.3 |
| fernandez | 8 | 0.2 | 12 | 2.2 |
| litterman | 18 | 0.2 | 249 | 3.4 |
| litterman-minrss | 16 | 0.3 | 136 | 3.4 |
| denton | 9 | 0.4 | 29 | 6.1 |
| denton-additive | 9 | 0.4 | 30 | 5.0 |
| cholette-dagum | 8 | 0.2 | 12 | 2.3 |

Before P2 built the Fernández and Litterman covariances in closed form, Litterman over 360 months took about 450 ms
and 7.4 MB, and Fernández 5.3 MB. Everything is dense: a 360-month fit holds a few 360 by 360 matrices. The sparse
path for large systems remains P4's.

## Appendix: P4 benchmarks

`python benchmarks/reconciliation_speed.py`, brief §25's fourth and fifth cases and one larger. Recorded 19 December
2026 on the same machine as the P2 figures.

| Case | Method | ms | MB |
|---|---|---|---|
| 10 components, 100 quarters, annual values for nine | denton, denton-additive, least-squares | 101 | 12 |
| | relative, weighted | 113 to 120 | 12 |
| | covariance (AR(1) per component, dense conditioning) | 321 | 43 |
| | 1,000 constrained draws (each meets the rows to 2e-12) | 241 | 43 |
| 20 components, 360 months (7,200 values) | denton, sparse KKT | 627 | 240 |

Before the sparse path the first case took about 450 ms (a dense null space of 1,000 columns). The covariance form
stays dense, since the covariance given is dense; a structured covariance (AR(1) blocks have banded inverses) could
use the criterion form's sparse path instead, if a case needs it. The 240 MB of the largest case is mostly the dense
constraint matrix and its copies; building it sparse is the next step if larger systems are needed.

What P4 found:

- Soft rows with a very small standard deviation lose precision if the criterion is formed around the preliminary
  values (`c - Q y` cancels): the solver works on the change `y - p`, which holds to about a standard deviation of
  1e-5 of values near 100; much tighter is ill-conditioned, and a hard row is the right tool.
- Conditioning a singular covariance needs no special route beyond a pseudo-inverse of `A S A'` on its positive
  eigenvalues; hard rows `S` cannot meet show as a gap, which `reconcile` refuses with the reason.
- Fixed series under a covariance are conditioned on (hard rows), not dropped: their correlated neighbours learn
  from them, through the Schur complement, while they stay as they are.
