# Development brief: temporal disaggregation, reconciliation and mixed-frequency econometrics

> **Status: a proposal as received (19 December 2026), kept as written.** It was drafted without inspecting the
> repository. The Stage 0 response,
> [temporal-disaggregation-stage0.md](temporal-disaggregation-stage0.md), audits it against pymetrix as it is
> (0.1.0a30). Where the two differ on what exists, on conventions or on bibliographic details, the Stage 0 note is the
> one to follow. Nothing here is approved for implementation.

Project: pymetrix
Repository: GeoffHeenan/pymetrix
Status: Proposed development programme
Primary application: Quarterly macroeconomic modelling in data-constrained economies
Suggested repository location: docs/design/temporal-disaggregation-and-mixed-frequency.md

⸻

## 1. Purpose and motivation

Extend pymetrix to provide a comprehensive, integrated set of econometric tools for:

1. Temporal disaggregation of low-frequency economic time series.
2. Benchmarking high-frequency indicators against low-frequency observations.
3. Multivariate reconciliation subject to temporal and contemporaneous accounting constraints.
4. Estimation of econometric models containing variables observed at different frequencies.
5. Conditional simulation and propagation of uncertainty associated with unobserved economic variables.
6. Evaluation of the effects of temporal disaggregation on subsequent econometric estimation, forecasting and policy analysis.

The primary motivating application is the development of quarterly macroeconomic models for low-income and developing economies where national accounts are available only annually, but other macroeconomic statistics are available at monthly or quarterly frequencies.

The package should nevertheless provide general-purpose econometric functionality. Country-specific national accounts definitions, indicators, behavioural equations and modelling assumptions must remain outside the core implementation.

## 2. Instructions before implementation

Do not begin by implementing the proposed directory structure or creating new estimators.

First undertake a systematic review of the existing pymetrix repository, including:

* Package architecture and public APIs.
* Existing temporal aggregation and frequency conversion utilities.
* Existing interpolation and missing-data functionality.
* State-space, dynamic factor, VAR, ECM and nowcasting capabilities.
* PyMetricsModels functionality and its relationship to the core package.
* Existing estimator and results-object conventions.
* Diagnostics, plotting and reporting infrastructure.
* Dependency management and optional dependencies.
* Testing conventions, CI workflows and numerical tolerances.
* Documentation and example conventions.
* Existing design decisions and development roadmap.

Produce a gap analysis identifying:

* Capabilities already implemented.
* Capabilities that can be extended.
* Capabilities requiring new implementation.
* Potential duplication or architectural conflicts.
* Dependencies between proposed development stages.
* Decisions requiring maintainer approval.

Do not assume that the module names or APIs in this brief should supersede established repository conventions.

Record the gap analysis and proposed implementation plan in the repository. Obtain maintainer approval before undertaking substantial architectural changes.

## 3. Design principles

### 3.1 Econometric correctness

The implementation must distinguish between:

* Observed economic data.
* Interpolated observations.
* Extrapolated observations.
* Filtered latent-state estimates.
* Smoothed latent-state estimates.
* Forecasts.
* Simulated conditional paths.

These distinctions should be retained in results objects and exported data.

Temporal disaggregation must not be presented as increasing the number of independently observed low-frequency economic outcomes.

### 3.2 Generality

The core implementation must not contain country-specific assumptions.

GDP reconstruction should be implemented through examples and configuration of general-purpose methods.

### 3.3 Modularity

Separate:

* Frequency and aggregation operators.
* Statistical estimation.
* Constraint specification.
* Numerical reconciliation.
* Conditional simulation.
* Diagnostics and evaluation.
* Country-specific model construction.

Shared mathematical infrastructure should not be independently reimplemented by different estimators.

### 3.4 Accessibility

The core methods should run on ordinary laptops without specialised hardware.

Prefer existing numerical dependencies. Avoid introducing large mandatory dependencies solely for advanced functionality.

Bayesian estimation, general-purpose quadratic programming and other computationally intensive capabilities should be optional where practicable.

### 3.5 Reproducibility

All estimators must provide sufficient information to reproduce their results, including:

* Input data and frequency conventions.
* Estimation sample.
* Indicator transformations.
* Model specification.
* Estimated parameters.
* Optimisation settings.
* Constraint definitions.
* Convergence status.
* Random seeds where relevant.
* Warnings and numerical diagnostics.

### 3.6 Explicit assumptions

Do not silently:

* Fill missing observations.
* Extrapolate missing indicators.
* Change frequency conventions.
* Convert stocks into flows.
* Treat annual averages as annual sums.
* Impose positivity.
* Replace failed estimates with alternative methods.
* Relax accounting constraints.
* Treat chain-linked national accounts as additive.
* Infer seasonal adjustment status.

Where assumptions are necessary, expose them through explicit configuration.

⸻

## 4. Proposed development stages

| Stage | Capability | Priority |
|---|---|---|
| 0 | Repository audit and detailed design | Mandatory |
| 1 | Frequency operators and classical temporal disaggregation | Essential |
| 2 | Multivariate benchmarking and reconciliation | Essential |
| 3 | Regularised and ensemble disaggregation | High |
| 4 | Conditional simulation and evaluation | High |
| 5 | Mixed-frequency state-space estimation | High |
| 6 | Mixed-frequency behavioural econometrics | Strategic |
| 7 | Bayesian and multi-country extensions | Research |

Each stage should be independently testable, documented and usable.

Do not undertake all stages in a single pull request.

⸻

## PART I — NUMERICAL AND ECONOMETRIC FOUNDATIONS

## 5. Shared temporal aggregation infrastructure

### 5.1 Objective

Develop or extend a common representation of relationships between observations at different frequencies.

For a latent high-frequency series y and observed low-frequency series Y, define:

Y = Cy + e

where C is a temporal aggregation matrix and e represents optional measurement error.

This representation should be shared by temporal disaggregation, reconciliation, state-space estimation and conditional simulation.

### 5.2 Supported aggregation conventions

Support at least:

* Sum: flow variables.
* Average: period-average variables.
* First observation.
* Last observation: end-period stocks.
* Weighted average.
* User-specified linear aggregation operators.

Support:

* Annual to quarterly.
* Annual to monthly.
* Quarterly to monthly.
* Calendar years.
* Fiscal years ending in any month.
* Non-overlapping and overlapping observation windows.
* Partial sample coverage.
* Missing benchmark periods.
* Irregular observation availability.

Do not assume every low-frequency observation corresponds to exactly four quarters or twelve months.

### 5.3 Frequency metadata

Reuse existing pymetrix frequency conventions where possible.

Ensure that metadata can distinguish:

* Observation frequency.
* Reference period.
* Publication date, where supplied.
* Fiscal-year convention.
* Aggregation rule.
* Seasonal adjustment status.
* Units and scaling.

The core package should not require a particular economic database or vintage storage system.

### 5.4 Numerical representation

Use sparse matrices where appropriate.

Avoid explicitly computing matrix inverses in production code. Prefer:

* Linear solves.
* Cholesky factorisation.
* QR decomposition.
* Rank-revealing decompositions.
* Sparse linear algebra.

Provide diagnostics for ill-conditioned and rank-deficient systems.

### 5.5 Acceptance criteria

Tests must demonstrate:

* Correct annual-to-quarterly and quarterly-to-monthly aggregation.
* Correct treatment of fiscal years.
* Correct stock and flow conventions.
* Correct alignment across missing periods.
* Correct handling of incomplete aggregation windows.
* Numerical agreement with independently constructed aggregation matrices.

⸻

## 6. Classical temporal disaggregation

### 6.1 Required estimators

Implement or extend the following methods:

| Method | Required functionality |
|---|---|
| Denton | Additive and proportional variants |
| Denton-Cholette | Movement-preserving benchmarking with appropriate initial-condition treatment |
| Cholette-Dagum | Regression-based benchmarking with stochastic error structures |
| Chow-Lin | GLS regression with AR(1) high-frequency disturbances |
| Fernández | Regression-based disaggregation with random-walk disturbances |
| Litterman | Regression-based disaggregation with integrated autoregressive disturbances |

Include first- and, where appropriate, second-difference movement-preservation criteria.

Document precisely which published variant of each method is implemented.

Do not use method names interchangeably when their mathematical objectives differ.

### 6.2 General regression formulation

Represent the high-frequency series as:

y = Xβ + u

with:

E(u) = 0

Var(u) = Σ(θ)

Observed low-frequency data satisfy:

Y = Cy

The corresponding low-frequency regression is:

Y = CXβ + Cu

with covariance:

V = CΣC′

The GLS coefficient estimator is:

β̂ = [(CX)′V⁻¹(CX)]⁻¹(CX)′V⁻¹Y

The conditional high-frequency estimate is:

ŷ = Xβ̂ + ΣC′V⁻¹(Y − CXβ̂)

Implement this using numerically stable linear solves rather than literal matrix inversion.

Different classical regression-based estimators should share this infrastructure where mathematically appropriate.

### 6.3 Residual dynamics

Provide covariance or state-space representations for:

* Independent disturbances.
* Stationary AR(1) disturbances.
* Random-walk disturbances.
* Integrated AR(1) disturbances.

Document initial-condition assumptions, including treatment of diffuse initial states where relevant.

Allow residual parameters to be:

* Estimated by supported likelihood or objective functions.
* Fixed by the user.
* Restricted to explicitly specified admissible regions.

Do not silently truncate estimated autocorrelation coefficients.

### 6.4 Indicator specification

Support:

* Single and multiple indicators.
* Intercepts and deterministic trends.
* Seasonal dummy variables.
* User-specified lagged indicators.
* Intervention variables.
* Structural-break indicators.
* Mixed-frequency indicators aggregated to the target frequency.

Provide warnings where the effective low-frequency sample is too small relative to the number of parameters.

### 6.5 Interpolation and extrapolation

Support:

* Historical interpolation between available benchmarks.
* Backcasting before the first benchmark, where identified.
* Extrapolation after the last benchmark.
* Updating estimates when new benchmarks become available.

Explicitly identify extrapolated observations in the results.

The uncertainty associated with extrapolation should not be treated as equivalent to uncertainty within benchmarked periods.

### 6.6 Results and diagnostics

Integrate with established pymetrix result conventions.

Results should expose:

* Disaggregated series.
* Preliminary indicator-based estimates.
* Benchmark adjustments.
* Reconstructed low-frequency series.
* Benchmark residuals.
* Estimated regression coefficients.
* Residual-process parameters.
* Parameter covariance where available.
* Conditional reconstruction covariance.
* Confidence or prediction intervals, clearly labelled.
* Estimation and extrapolation masks.
* Optimisation diagnostics.
* Indicator metadata and transformations.

Distinguish intervals conditional on estimated parameters from intervals incorporating parameter uncertainty.

### 6.7 Illustrative API

The following is conceptual and should be adapted to existing package conventions.

```python
from pymetrix.disaggregation import ChowLin
model = ChowLin(
    aggregation="sum",
    target_frequency="Q",
    residual="ar1"
)
result = model.fit(
    benchmark=annual_gdp,
    indicators=quarterly_indicators
)
result.summary()
result.plot()
quarterly_gdp = result.disaggregated
diagnostics = result.diagnostics
```

### 6.8 Validation

Validate against established reference implementations, particularly R tempdisagg, using reproducible fixtures.

Reference software should not become a mandatory runtime dependency.

Document differences attributable to:

* Initial conditions.
* Optimisation criteria.
* Parameter bounds.
* Sample alignment.
* Covariance conventions.
* Numerical tolerances.

⸻

## PART II — MULTIVARIATE ESTIMATION AND RECONCILIATION

## 7. General constraint engine

### 7.1 Objective

Provide a general-purpose constraint representation usable across multiple econometric methods.

Let y be a stacked vector of economic observations across variables and time periods.

Represent exact linear constraints as:

Ay = b

Represent stochastic constraints as:

Hy = d + η

where:

Var(η) = R

Examples include:

* Annual benchmarks.
* Quarterly accounting identities.
* Production and expenditure GDP reconciliation.
* Known quarterly observations.
* Sectoral aggregation.
* Fiscal accounting identities.
* Balance of payments identities.
* Stock-flow relationships.
* Forecast consistency across frequencies.

### 7.2 Constraint specification

Support both:

1. Direct matrix-based specification.
2. A higher-level declarative interface consistent with existing pymetrix model conventions.

The declarative interface should support expressions such as:

GDP = C + I + G + X − M + SD

where SD is an explicitly defined statistical discrepancy.

Do not evaluate arbitrary Python expressions from untrusted constraint strings.

Use a restricted expression parser or structured constraint objects.

### 7.3 Constraint diagnostics

Detect and report:

* Redundant constraints.
* Inconsistent constraints.
* Rank deficiency.
* Unidentified variables.
* Conflicting fixed observations.
* Incompatible annual benchmarks.
* Infeasible inequality restrictions.

Do not silently drop conflicting constraints.

Where redundant constraints can be safely removed, report the reduction and retain the original constraint definitions for audit purposes.

⸻

## 8. Covariance-weighted reconciliation

### 8.1 Core estimator

Given preliminary estimates ŷ and covariance matrix W, solve:

minimise (y − ŷ)′W⁻¹(y − ŷ)

subject to:

Ay = b

For the regular full-rank case:

y* = ŷ + WA′(AWA′)⁻¹(b − Aŷ)

The conditional covariance is:

W* = W − WA′(AWA′)⁻¹AW

Support singular conditional covariance matrices, which arise naturally when exact constraints are imposed.

### 8.2 Stochastic constraints

Allow constraints to have nonzero measurement-error variance.

For independent Gaussian measurement errors, the soft-constraint update is:

y* = ŷ + WH′(HWH′ + R)⁻¹(d − Hŷ)

Implement combinations of hard and soft constraints without relying on arbitrarily small variances to approximate exact constraints.

### 8.3 Covariance structures

Support:

* User-supplied covariance matrices.
* Diagonal measurement-error covariance.
* Component-specific reliability weights.
* Serial correlation.
* Cross-component correlation.
* Block-diagonal structures.
* Shrinkage covariance estimators.
* Sparse or structured covariance representations.

Clearly distinguish heuristic reconciliation weights from statistically estimated covariance matrices.

### 8.4 Additional restrictions

Where feasible, support:

* Non-negativity.
* Upper and lower bounds.
* Fixed observations.
* Smoothness penalties.
* Movement-preservation penalties.

Use optional optimisation dependencies for complex inequality-constrained problems if existing numerical infrastructure is insufficient.

Do not impose non-negativity by default. Inventories, statistical discrepancies and some net transactions can legitimately be negative.

### 8.5 Forecast reconciliation

Design the reconciliation engine so it can also be used to reconcile:

* Quarterly and annual forecasts.
* Aggregate and component forecasts.
* Sectoral projections.
* Forecast distributions and simulated paths.

The core implementation should not distinguish unnecessarily between historical reconstruction and forecast reconciliation.

⸻

## 9. Multivariate temporal disaggregation

Develop an integrated estimator that combines temporal disaggregation and cross-sectional reconciliation.

Support two approaches:

### 9.1 Sequential estimation and reconciliation

1. Estimate each component using an appropriate univariate method.
2. Construct the joint covariance or reliability structure.
3. Reconcile all components against temporal and contemporaneous constraints.
4. Return coherent estimates and reconciliation diagnostics.

### 9.2 Joint estimation

Estimate multiple latent series simultaneously, allowing:

* Cross-component residual covariance.
* Shared indicators.
* Common factors.
* Different indicator coverage by component.
* Different residual processes.
* Exact and stochastic benchmarks.

Document when sequential reconciliation is equivalent to joint Gaussian conditioning and when it is not.

In particular, avoid double-counting annual benchmarks already incorporated into preliminary estimates and their conditional covariance.

### 9.3 National accounts example

Provide a worked example involving annual observations of:

* Household consumption.
* Government consumption.
* Gross capital formation.
* Exports.
* Imports.
* Aggregate GDP.

Use partial monthly and quarterly indicators and impose appropriate accounting identities.

The example must distinguish between additive constant-price or current-price accounts and non-additive chain-linked volume measures.

For chain-linked measures, do not impose an additive GDP identity unless the underlying representation justifies it.

### 9.4 Acceptance criteria

Demonstrate that:

* Annual benchmarks are reproduced within scale-aware numerical tolerances.
* Quarterly accounting identities hold.
* Fixed observations remain unchanged.
* More reliable estimates receive appropriately smaller adjustments.
* Inconsistent constraints produce explicit errors.
* Uncertainty estimates respect the imposed constraints.
* Results are invariant to equivalent reordering of variables and constraints.

⸻

## PART III — MODERN TEMPORAL DISAGGREGATION

## 10. Regularised regression-based disaggregation

### 10.1 Motivation

Low-income countries may have only 15–25 annual observations but dozens of potential monthly and quarterly indicators.

Conventional multiple regression can be poorly identified or unstable in this setting.

### 10.2 Required methods

Implement or extend:

* Ridge-regularised temporal disaggregation.
* LASSO-based temporal disaggregation.
* Elastic Net temporal disaggregation.
* Sparse Chow-Lin methods consistent with the relevant literature.

Distinguish an implementation of the published sparse temporal disaggregation estimator from a generic penalised regression extension.

### 10.3 Statistical formulation

Regularisation should operate on the correctly aggregated regression and, where appropriate, the GLS-transformed design.

For example:

minimise (Y − CXβ)′V⁻¹(Y − CXβ) + λP(β)

where P is the selected penalty.

Handle:

* Standardisation.
* Unpenalised intercepts.
* Unpenalised deterministic terms.
* User-specified penalty weights.
* Correlated indicators.
* High-dimensional designs.
* Joint or conditional estimation of residual-process parameters.

### 10.4 Hyperparameter selection

Use time-series-aware validation procedures.

Do not use random cross-validation that leaks future observations into historical estimates.

Where quarterly outcomes are completely unobserved, distinguish:

* Validation of low-frequency prediction.
* Validation of high-frequency reconstruction.
* External validation using countries or series with observed high-frequency data.

Good annual predictive performance does not establish good quarterly reconstruction.

### 10.5 Ensemble methods

Provide model averaging across:

* Alternative indicators.
* Alternative indicator subsets.
* Alternative residual processes.
* Alternative disaggregation estimators.

Support transparent weighting rules, including equal weighting and validation-based weighting.

Ensure that averaging does not violate exact benchmarks.

⸻

## PART IV — UNCERTAINTY AND DIAGNOSTICS

## 11. Conditional simulation

### 11.1 Objective

Provide distributions of plausible high-frequency histories rather than only point estimates.

For a Gaussian latent series with conditional mean μ and covariance Σ, generate draws conditional on observed benchmarks and other constraints.

Each simulated path must satisfy all exact constraints.

### 11.2 Required functionality

Support:

* Conditional Gaussian simulation.
* Simulation smoothing for state-space models.
* Parameter uncertainty where statistically supported.
* User-controlled random seeds.
* Joint simulation across multiple variables.
* Simulation of extrapolated periods.
* Pointwise uncertainty intervals.
* Export of simulated paths for downstream modelling.

For linear exact constraints, simulated paths should lie in the appropriate affine constraint space.

Do not repair unconstrained draws through arbitrary scaling that changes their intended distribution.

### 11.3 Parameter uncertainty

Distinguish:

1. Conditional uncertainty given fixed parameters.
2. Uncertainty incorporating estimated parameter distributions.
3. Model specification uncertainty.
4. Indicator selection uncertainty.

Do not label conditional intervals as comprehensive uncertainty estimates.

### 11.4 Downstream econometric estimation

Provide an interface through which users can estimate an econometric model over alternative reconstructed datasets.

Return:

* Distribution of estimated coefficients.
* Distribution of forecast outcomes.
* Distribution of impulse responses, where supported.
* Between-reconstruction variability.
* Within-estimation variability, where available.

Distinguish sensitivity analysis from formal multiple-imputation inference.

Do not automatically apply Rubin's rules unless the imputation and analysis procedures meet the necessary assumptions.

⸻

## 12. Reconstruction evaluation framework

### 12.1 Pseudo-disaggregation experiments

Provide a reusable framework for evaluating disaggregation methods against observed high-frequency data.

The procedure should:

1. Begin with observed quarterly or monthly data.
2. Aggregate selected variables to a lower frequency.
3. Withhold the original high-frequency observations from the estimators.
4. Reconstruct the high-frequency series.
5. Compare reconstructed estimates with the withheld observations.
6. Repeat across methods, samples, indicator sets and data-availability scenarios.

Support both historical reconstruction and pseudo-real-time forecasting experiments.

### 12.2 Evaluation metrics

Include:

* Level RMSE and MAE.
* Growth-rate RMSE and MAE.
* Bias.
* Correlation.
* Volatility ratios.
* Autocorrelation distortion.
* Cross-correlation distortion.
* Turning-point accuracy.
* Spectral distortion, where appropriate.
* Annual benchmark consistency.
* Revision magnitude.
* Interval coverage.
* Interval scores.
* Forecast accuracy.

For short samples, report the limitations of diagnostics requiring substantial observations.

### 12.3 Data-scarcity experiments

Allow users to vary:

* Number of annual observations.
* Number of available indicators.
* Indicator measurement error.
* Indicator coverage.
* Publication lags.
* Missing observations.
* Structural breaks.
* Benchmark revisions.
* Relative availability of monthly and quarterly indicators.

### 12.4 Real-time evaluation

Support:

* Expanding-window estimation.
* Rolling-window estimation.
* Explicit forecast origins.
* Ragged-edge data.
* Publication-date metadata.
* Historical data vintages where supplied.

Do not use revised data or future benchmarks in experiments labelled real-time.

Where historical vintages are unavailable, label the experiment pseudo-real-time.

⸻

## 13. Interpolation-induced relationship diagnostics

### 13.1 Motivation

A major risk in quarterly macroeconomic modelling is that relationships introduced during GDP interpolation are subsequently interpreted as estimated economic behaviour.

For example, if quarterly GDP is reconstructed using credit and imports, a subsequent regression of reconstructed GDP on credit may partly recover the interpolation relationship rather than the underlying economic relationship.

### 13.2 Indicator provenance

Retain machine-readable information identifying:

* Indicators used to construct each series.
* Indicator transformations.
* Indicator lags.
* Shared factors.
* Benchmark observations.
* Reconciliation constraints.
* Indirect dependencies introduced through reconciliation.

Where possible, integrate this information with existing pymetrix model metadata.

### 13.3 Indicator overlap diagnostics

Provide a diagnostic that compares the provenance of reconstructed dependent variables with the regressors used in subsequent econometric models.

Flag:

* Direct indicator overlap.
* Lagged indicator overlap.
* Transformed indicator overlap.
* Shared indicator dependence.
* Indirect dependence through accounting constraints.
* Dependence introduced through common factors.

These warnings should identify potential circularity rather than assert that every overlapping relationship is invalid.

### 13.4 Sensitivity diagnostics

Allow users to compare behavioural estimates obtained using:

* Different disaggregation methods.
* Alternative indicator sets.
* Leave-one-indicator-out reconstructions.
* Conditional simulated paths.
* Annual-frequency estimation.
* Joint mixed-frequency estimation.

Report the sensitivity of coefficients, standard errors, forecasts and dynamic responses.

⸻

## 14. Monte Carlo parameter recovery

Develop a simulation framework in which the true high-frequency data-generating process and behavioural parameters are known.

### 14.1 Initial experiment

Simulate a quarterly dynamic regression or error-correction model containing:

* A latent dependent variable.
* Observed explanatory variables.
* Autocorrelated disturbances.
* Noisy partial indicators.
* Known structural parameters.

Aggregate the dependent variable to annual frequency.

Compare:

1. Interpolate first and estimate second.
2. Annual-frequency estimation.
3. Estimation across conditional reconstructed paths.
4. Direct mixed-frequency likelihood estimation.
5. Joint estimation with indicator measurement equations.

### 14.2 Evaluation

Assess:

* Parameter bias.
* Sampling variance.
* RMSE.
* Confidence interval coverage.
* Forecast performance.
* Recovery of dynamic responses.
* Sensitivity to indicator overlap.
* Sensitivity to model misspecification.

Use reproducible simulation seeds and report Monte Carlo uncertainty.

Do not present a small number of simulation replications as conclusive evidence.

⸻

## PART V — MIXED-FREQUENCY ECONOMETRICS

## 15. Shared state-space infrastructure

### 15.1 Objective

Extend existing state-space functionality to accommodate variables observed at different frequencies and variables that are never directly observed at the target frequency.

A general representation is:

State equation:

αₜ = Tₜαₜ₋₁ + Bₜxₜ + Rₜεₜ

Measurement equation:

zₜ = Zₜαₜ + ηₜ

The measurement system must accommodate annual, quarterly and monthly observations.

### 15.2 Temporal aggregation

Implement appropriate state augmentation or accumulator states for:

* Annual sums of quarterly flows.
* Annual averages.
* End-period stocks.
* Quarterly sums of monthly flows.
* Fiscal-year observations.
* Mixed aggregation conventions within one model.

Do not treat annual GDP as an observation of fourth-quarter GDP.

Where variables are modelled in logarithms, account explicitly for the distinction between aggregation in levels and aggregation in logs.

Any log-linear approximation must be documented and tested.

### 15.3 State-space operations

Support:

* Kalman filtering.
* Kalman smoothing.
* Missing observations.
* Diffuse initialisation.
* Time-varying measurement matrices.
* Maximum-likelihood estimation.
* Forecasting.
* Simulation smoothing.
* Exact and stochastic measurement constraints.
* Parameter restrictions.

Investigate whether existing pymetrix or statsmodels infrastructure can be extended before developing a new numerical engine.

### 15.4 Output conventions

Expose separately:

* Predicted states.
* Filtered states.
* Smoothed states.
* State covariance matrices.
* Innovations.
* Standardised innovations.
* Log-likelihood contributions.
* Forecasts.
* Conditional simulated paths.

Retain observation and information-availability masks.

⸻

## 16. Mixed-frequency dynamic regression

Implement models where a dependent variable is observed at a lower frequency than the underlying behavioural process.

For example:

yₜ = ρyₜ₋₁ + β′xₜ + εₜ

with annual observations:

Yₐ = Σ yₜ

The quarterly behavioural parameters should be estimated using the likelihood of the observed annual aggregates and available partial indicators.

The estimator must not require an independently interpolated quarterly dependent variable.

Support:

* Fixed and estimated parameters.
* Quarterly regressors.
* Lagged dependent variables.
* Distributed lags.
* Deterministic components.
* Indicator measurement equations.
* Autocorrelated disturbances.
* Parameter restrictions.

Provide identification diagnostics, including profile likelihoods or comparable tools where practical.

⸻

## 17. Mixed-frequency error-correction models

### 17.1 Strategic objective

Develop an ECM estimator in which the underlying economic process operates quarterly, while some variables are observed only annually.

For example:

Δyₜ = λ(yₜ₋₁ − β′xₜ₋₁) + Γ′Δxₜ + εₜ

The dependent variable may be latent at quarterly frequency.

### 17.2 Required functionality

Support progressively:

* Single-equation conditional ECMs.
* Fixed long-run coefficients.
* Estimated long-run coefficients.
* Fixed or calibrated adjustment speeds.
* Estimated short-run dynamics.
* Mixed-frequency explanatory variables.
* Indicator measurement equations.
* Parameter restrictions.
* Joint estimation of multiple latent variables.

Start with linear Gaussian specifications that can be represented in state-space form.

More complex nonlinear or Bayesian specifications should follow only after the linear implementation is validated.

### 17.3 Identification and inference

This is a research-sensitive area.

Do not assume that standard quarterly ECM inference remains valid when the dependent variable is observed only annually.

Investigate:

* Identification of quarterly adjustment speeds.
* Identification of long-run relationships.
* Effects of temporal aggregation on cointegration.
* Weak identification.
* Small-sample bias.
* Parameter uncertainty.
* Appropriate critical values and bootstrap procedures.

Where inference is not theoretically established, label the functionality experimental.

### 17.4 Initial applied example

Estimate a quarterly consumption equation using:

* Annual household consumption.
* Quarterly disposable-income proxies.
* Quarterly remittances.
* Quarterly real interest rates.
* Monthly retail or tax indicators.

Compare the direct mixed-frequency estimator with a conventional ECM estimated on Chow-Lin-interpolated consumption.

⸻

## 18. Mixed-frequency dynamic factor models

Review existing pymetrix dynamic factor and nowcasting capabilities before adding new implementations.

Extend them where necessary to support:

* Annual target variables.
* Quarterly and monthly indicators.
* Multiple latent GDP components.
* Component-specific measurement relationships.
* Common and idiosyncratic factors.
* Ragged-edge observations.
* Temporal aggregation constraints.
* Cross-sectional accounting constraints.
* Missing entire histories of high-frequency target observations.

The objective differs from standard GDP nowcasting, where a historical quarterly GDP series is generally available.

Provide an example where GDP has never been directly observed quarterly.

⸻

## 19. Mixed-frequency VAR and Bayesian extensions

Treat these as subsequent development stages.

Potential capabilities include:

* Mixed-frequency VAR estimation.
* Bayesian mixed-frequency VARs.
* Shrinkage priors.
* Informative priors on quarterly dynamics.
* Multi-country hierarchical priors.
* Regional and global factors.
* Conditional forecasting.
* Structural shock identification.

Distinguish reduced-form parameter estimation from structural identification.

Do not imply that mixed-frequency estimation automatically identifies fiscal or monetary policy shocks.

Keep advanced Bayesian dependencies optional.

⸻

## PART VI — FREQUENCY CONSISTENCY OF ECONOMETRIC MODELS

## 20. Temporal aggregation of dynamic models

Develop utilities for analysing how dynamic model parameters change with observation frequency.

Potential capabilities include:

* Temporal aggregation of AR processes.
* Temporal aggregation of ARMA processes.
* Temporal aggregation of VAR processes.
* Frequency conversion of state-transition matrices.
* Frequency conversion of innovation covariance matrices.
* Continuous-time parameterisations.
* Aggregation of impulse responses.

For a high-frequency state equation:

xₜ = Axₜ₋₁ + εₜ

the k-period transition matrix is:

Aₖ = Aᵏ

and, under independent innovations with covariance Q:

Qₖ = Σ AʲQ(Aʲ)′

where j ranges from zero to k−1.

Distinguish point-sampled states from temporally aggregated flow observations.

### 20.1 Annual-to-quarterly calibration

Provide carefully documented utilities for converting parameters where mathematically justified.

For example, a positive scalar annual persistence parameter can be converted under a compatible point-sampled AR(1) specification using:

ρQ = ρA^(1/4)

This relationship is not a general conversion rule for regressions involving annual flow aggregates.

Matrix roots may be nonunique or inadmissible. Do not silently select a root without checking the underlying model restrictions.

⸻

## PART VII — SOFTWARE ENGINEERING

## 21. Indicative package architecture

The following structure is illustrative. Adapt it to the repository's established organisation.

```
pymetrix/
    disaggregation/
        base.py
        denton.py
        cholette.py
        chowlin.py
        fernandez.py
        litterman.py
        regularized.py
        ensemble.py
    reconciliation/
        constraints.py
        covariance.py
        temporal.py
        cross_sectional.py
        cross_temporal.py
        solvers.py
    mixed_frequency/
        aggregation.py
        state_space.py
        dynamic_regression.py
        dynamic_factor.py
        mfvar.py
        mfecm.py
    simulation/
        conditional.py
        parameter_uncertainty.py
        monte_carlo.py
    diagnostics/
        reconstruction.py
        indicator_overlap.py
        parameter_recovery.py
        revision_analysis.py
```

Do not create parallel infrastructure where equivalent functionality already exists.

Prefer a shared internal implementation with a consistent public API.

## 22. Dependency policy

Potential dependencies include:

| Dependency | Role |
|---|---|
| NumPy | Core numerical operations |
| SciPy | Linear algebra, sparse matrices and optimisation |
| pandas | Time-series indexing and frequency handling |
| statsmodels | Existing econometric and state-space infrastructure |
| scikit-learn | Regularisation, where appropriate |
| CVXPY | Optional constrained optimisation |
| PyMC | Optional Bayesian estimation |

Review existing dependency policies before introducing any additional package.

Use external implementations as validation references where possible.

Do not require R or commercial econometric software at runtime.

## 23. Public API and results objects

Maintain consistency with existing pymetrix estimators.

Results objects should provide, where relevant:

* Fitted parameters.
* Parameter covariance.
* Fitted and reconstructed series.
* Forecasts.
* Standard errors.
* Conditional covariance.
* Diagnostics.
* Constraint residuals.
* Observation-status masks.
* Estimation metadata.
* Summary and plotting methods.
* Simulation methods.

Ensure that results can be exported using established repository conventions.

Provide a machine-readable representation of indicator provenance and constraint definitions.

## 24. Error handling

Define informative errors or warnings for:

* Invalid frequency combinations.
* Incompatible aggregation rules.
* Insufficient observations.
* Rank-deficient designs.
* Nonstationary parameter estimates.
* Non-convergence.
* Invalid covariance matrices.
* Inconsistent constraints.
* Unidentified model parameters.
* Unsupported nonlinear constraints.
* Missing extrapolation indicators.
* Numerical instability.

Avoid silently returning plausible-looking results after an estimation failure.

## 25. Performance requirements

The core methods should operate efficiently for realistic applied macroeconomic datasets.

Benchmark representative cases including:

* 20 annual observations and 80 quarterly periods.
* 30 annual observations and 360 monthly periods.
* 20 annual observations and 50 candidate indicators.
* 10 GDP components over 100 quarterly periods.
* 1,000 conditional simulated paths.

Record runtime and memory usage.

Optimise only where profiling identifies a meaningful bottleneck.

Avoid dense covariance construction where structured or sparse methods offer substantial advantages.

⸻

## PART VIII — TESTING AND VALIDATION

## 26. Unit tests

Include tests for:

* Aggregation matrix construction.
* Frequency alignment.
* Fiscal-year conventions.
* Stock and flow handling.
* Covariance construction.
* Regression coefficients.
* Constraint assembly.
* Reconciliation solutions.
* Conditional covariance.
* Simulation reproducibility.
* Missing-data treatment.
* Parameter restrictions.
* Error and warning conditions.

## 27. Reference validation

Validate against:

* Published numerical examples.
* Independently calculated analytical solutions.
* R tempdisagg.
* R DisaggregateTS.
* Established reconciliation implementations.
* Existing state-space implementations.

Record the source, version and generation procedure for each reference fixture.

Do not rely exclusively on agreement between two implementations sharing the same underlying code.

## 28. Property-based and invariance tests

Test mathematical properties including:

* Exact benchmark preservation.
* Exact accounting constraint preservation.
* Reconciliation idempotence.
* Invariance to equivalent constraint ordering.
* Appropriate invariance to changes in measurement units.
* Positive semidefiniteness of covariance matrices.
* Correct treatment of singular conditional covariance.
* Consistency between direct and equivalent sequential conditioning.
* Reproducibility under fixed seeds.
* Absence of future-data leakage.

Use scale-aware numerical tolerances rather than a single absolute tolerance for all datasets.

## 29. Edge cases

Explicitly test:

* Constant indicators.
* Perfectly collinear indicators.
* More indicators than annual observations.
* Zero and negative observations.
* Missing annual benchmarks.
* Missing quarterly indicators.
* Fiscal-year misalignment.
* Redundant constraints.
* Contradictory constraints.
* Near-singular covariance matrices.
* Residual parameters near admissible boundaries.
* Short estimation samples.
* Structural breaks.
* Large revisions to annual benchmarks.

## 30. CI requirements

Integrate tests into the existing CI workflow.

Separate:

* Fast unit tests.
* Numerical reference tests.
* Integration tests.
* Slow Monte Carlo experiments.
* Optional-dependency tests.

Routine CI must not require lengthy simulations, external API access or live economic data downloads.

⸻

## PART IX — DOCUMENTATION AND APPLICATIONS

## 31. Methodological documentation

For each estimator, provide:

* Economic and statistical motivation.
* Mathematical specification.
* Assumptions.
* Identification requirements.
* Estimation procedure.
* Parameter interpretation.
* Numerical implementation.
* Limitations.
* Relevant references.
* Worked examples.

Explicitly identify where the method is established in the literature and where pymetrix introduces a new or experimental extension.

## 32. Required examples

**Example 1: Classical annual-to-quarterly GDP disaggregation.** Compare Denton, Chow-Lin, Fernández and Litterman using the same dataset.

**Example 2: Fiscal-year benchmarking.** Reconstruct quarterly fiscal expenditure from fiscal-year totals and monthly administrative indicators.

**Example 3: Multivariate expenditure GDP.** Reconstruct consumption, investment, government expenditure, exports and imports subject to annual benchmarks and quarterly accounting identities.

**Example 4: Sparse indicator selection.** Use a short annual sample and a comparatively large set of quarterly indicators. Compare conventional and regularised estimators.

**Example 5: Conditional simulation.** Generate alternative quarterly GDP histories that all satisfy annual benchmarks. Demonstrate the uncertainty surrounding quarterly growth and turning points.

**Example 6: Interpolation-induced parameter bias.** Show how using credit or imports as GDP interpolation indicators can affect subsequent estimated behavioural coefficients.

**Example 7: Direct mixed-frequency estimation.** Estimate a quarterly dynamic regression using annual dependent-variable observations and quarterly explanatory variables.

**Example 8: Mixed-frequency ECM.** Compare direct mixed-frequency estimation with estimation using interpolated quarterly data.

**Example 9: Real-time reconstruction.** Demonstrate updating estimates as new monthly indicators, quarterly observations and annual benchmarks become available.

**Example 10: Forecast reconciliation.** Reconcile quarterly and annual forecasts across multiple GDP components.

## 33. Low-income-country application

Develop an end-to-end tutorial illustrating the construction of a quarterly macroeconomic modelling dataset for a hypothetical or appropriately documented real economy.

Assume:

* Annual GDP and GDP components.
* Monthly CPI.
* Monthly money and credit.
* Monthly fiscal statistics.
* Monthly merchandise trade.
* Quarterly balance of payments.
* Selected sectoral production indicators.
* No observed historical quarterly GDP.

The tutorial should demonstrate:

1. Data alignment.
2. Indicator assessment.
3. Classical temporal disaggregation.
4. Multivariate reconciliation.
5. Conditional uncertainty.
6. Behavioural equation estimation.
7. Indicator overlap diagnostics.
8. Quarterly forecasting.
9. Annual forecast consistency.
10. Updating as new data become available.

Use synthetic or redistributable public data with clear provenance.

⸻

## PART X — RELATIONSHIP TO OTHER PROJECTS

## 34. Integration boundaries

The implementation should remain independent of TimeSeriesDesk, SAMWISE and other country-model repositories.

The intended division of responsibilities is:

| System | Responsibility |
|---|---|
| TimeSeriesDesk | Official observations, source metadata, releases and vintages |
| pymetrix | Econometric estimation, disaggregation, reconciliation, simulation and diagnostics |
| PyMetricsModels | Model-level functionality consistent with its existing design |
| SAMWISE or other country models | Country-specific behavioural equations, accounting structures, calibration and forecasting |

Do not introduce a mandatory dependency on TimeSeriesDesk or SAMWISE.

Provide interoperable data interfaces using established Python and pymetrix conventions.

Reconstructed GDP should not be silently substituted for official observations.

Any downstream publication or storage of reconstructed series must preserve its estimated status and provenance.

⸻

## PART XI — METHODOLOGICAL REFERENCES

## 35. Foundational literature

Review the original literature before finalising estimator specifications.

Core references include:

* Denton (1971), Adjustment of Monthly or Quarterly Series to Annual Totals: An Approach Based on Quadratic Minimization.
* Chow and Lin (1971), Best Linear Unbiased Interpolation, Distribution, and Extrapolation of Time Series by Related Series.
* Fernández (1981), A Methodological Note on the Estimation of Time Series.
* Litterman (1983), A Random Walk, Markov Model for the Distribution of Time Series.
* Di Fonzo (1990), work on multivariate temporal disaggregation.
* Dagum and Cholette (2006), Benchmarking, Temporal Distribution, and Reconciliation Methods for Time Series.
* Proietti (2006), Temporal Disaggregation by State Space Methods: Dynamic Regression Methods Revisited.
* Proietti (2011), work on multivariate temporal disaggregation and common factors.
* Mariano and Murasawa (2003), A New Coincident Index of Business Cycles Based on Monthly and Quarterly Series.
* IMF (2017), Quarterly National Accounts Manual, particularly the benchmarking and reconciliation chapter.

## 36. Modern methodological literature

Review:

* Mosley, Eckley and Gibberd, Sparse Temporal Disaggregation.
* Mosley et al. (2024), Disaggregating Time-Series with Many Indicators.
* Koop, McIntyre, Mitchell and Poon (2023), Reconciled Estimates of Monthly GDP in the United States.
* Di Fonzo and Girolimetto, work on cross-temporal forecast reconciliation.
* Girolimetto et al. (2024), Cross-Temporal Probabilistic Forecast Reconciliation.
* Athanasopoulos et al. (2024), review of forecast reconciliation.
* IMF (2024), Smooth Forecast Reconciliation.
* IMF (2025), Estimated Monthly National Accounts for the United States.

## 37. Applied low-income-country literature

Review in particular:

* IMF Working Paper 2016/102, Testing Shock Transmission Channels to Low-Income Developing Countries.
* IMF Working Paper 2024/126, A Projection Model for Resource-rich and Dollarized Economy: The Democratic Republic of the Congo.
* IMF Working Paper 2026/107, Nowcasting Low-Income Countries Through Global Linkages.

Verify bibliographic details, publication status, equations and methodological claims against the original papers.

Create a literature-to-implementation mapping that identifies:

* Which estimator is based on which reference.
* Which mathematical specification is implemented.
* Which reference examples can be reproduced.
* Which functionality represents an extension.
* Which research questions remain unresolved.

Do not invent bibliographic details or implement methods solely from secondary descriptions.

⸻

## PART XII — IMPLEMENTATION GOVERNANCE

## 38. Pull request sequence

Subject to the repository audit, propose the following sequence:

| PR | Scope |
|---|---|
| 1 | Design documentation and shared aggregation operators |
| 2 | Denton and Denton-Cholette |
| 3 | Chow-Lin, Fernández and Litterman |
| 4 | Cholette-Dagum and reference validation |
| 5 | Constraint representation and diagnostics |
| 6 | Covariance-weighted reconciliation |
| 7 | Multivariate temporal disaggregation |
| 8 | Regularised and ensemble methods |
| 9 | Conditional simulation |
| 10 | Reconstruction evaluation framework |
| 11 | Indicator overlap and parameter recovery diagnostics |
| 12 | Mixed-frequency state-space infrastructure |
| 13 | Mixed-frequency dynamic regression |
| 14 | Mixed-frequency ECM |
| 15 | Advanced factor models and Bayesian extensions |

Combine or subdivide PRs where justified by existing infrastructure.

Each PR must include relevant tests, documentation and an explanation of methodological decisions.

## 39. Minimum viable release

The first usable release should include:

* Shared frequency and aggregation operators.
* Classical temporal disaggregation.
* Multiple-indicator regression.
* Calendar-year and fiscal-year support.
* Historical interpolation and extrapolation.
* Exact linear constraint specification.
* Covariance-weighted reconciliation.
* Multivariate temporal disaggregation.
* Core diagnostics.
* Reference validation.
* A worked quarterly GDP reconstruction example.

Do not delay this release until Bayesian or advanced structural estimation is available.

## 40. Second release

Add:

* Regularised disaggregation.
* Model averaging.
* Conditional simulation.
* Uncertainty propagation.
* Indicator overlap diagnostics.
* Pseudo-disaggregation experiments.
* Monte Carlo parameter recovery.
* Real-time reconstruction evaluation.

## 41. Third release

Add:

* Mixed-frequency state-space estimation.
* Direct mixed-frequency dynamic regression.
* Mixed-frequency ECMs.
* Integration with existing dynamic factor and forecasting infrastructure.

Advanced research capabilities should be introduced only after appropriate methodological validation.

## 42. Definition of done

A capability is complete when:

1. Its mathematical specification is documented.
2. Its implementation follows existing package conventions.
3. Relevant numerical tests pass.
4. Reference validation is completed where possible.
5. Edge cases are handled explicitly.
6. Public APIs are documented.
7. Worked examples are available.
8. Limitations and identification issues are stated.
9. Results retain appropriate provenance.
10. CI passes without regressions.

Passing unit tests alone is insufficient to establish econometric correctness.

## 43. Immediate instructions

For the initial development session, undertake Stage 0 only.

Deliver:

1. A detailed repository capability audit.
2. A gap analysis against this brief.
3. A proposed architecture consistent with existing pymetrix conventions.
4. A dependency assessment.
5. A literature-to-implementation mapping.
6. A proposed public API.
7. A phased implementation plan.
8. A numerical validation strategy.
9. A list of methodological and architectural decisions requiring maintainer approval.
10. An assessment of development complexity and risks by stage.

Identify existing modules that should be reused or extended.

Pay particular attention to existing frequency conversion, state-space, nowcasting, model estimation and PyMetricsModels capabilities.

Do not begin production implementation until the proposed architecture and first development stage have been reviewed.

The initial implementation priority, following approval, is a robust shared aggregation infrastructure and classical temporal disaggregation toolkit, followed by multivariate reconciliation.

The longer-term strategic objective is an integrated econometric framework that allows quarterly macroeconomic models to be estimated and operated in economies where GDP is observed only annually, while explicitly recognising the uncertainty and identification limitations of reconstructed quarterly economic data.

## Management note (from the brief's author)

Treat this as three related workstreams rather than one large feature.

- **Workstream A — Established econometric methods.** Classical disaggregation, regularisation and reconciliation. Relatively low methodological risk, with existing implementations against which to validate.
- **Workstream B — Evaluation and uncertainty.** Conditional simulation, reconstruction diagnostics, interpolation bias and parameter recovery. This could differentiate pymetrix from existing packages and support publishable applied research.
- **Workstream C — Advanced econometric research.** Mixed-frequency dynamic regression, ECMs and joint structural estimation. Higher methodological risk, requiring more careful theoretical development and Monte Carlo validation.

Prioritise A and B before committing substantial resources to C. The evaluation framework developed in B would provide the experimental infrastructure needed to assess whether the more sophisticated estimators in C actually improve macroeconomic modelling in LICs.

Reference materials: R tempdisagg (classical estimator validation); the DisaggregateTS paper (regularised disaggregation); Sparse Temporal Disaggregation (statistical methodology); IMF Quarterly National Accounts Manual (official benchmarking conventions); IMF DRC quarterly projection model (LIC modelling application); IMF monthly national accounts (joint state-space reconstruction); IMF Smooth Forecast Reconciliation (cross-temporal reconciliation); IMF LIC global linkages paper (annual-only GDP reconstruction); statsmodels state-space documentation (potential numerical infrastructure); HierarchicalForecast (reconciliation reference implementation).

The brief's author had not inspected the repository: the directory structure, API, PR sequence and release boundaries above are recommendations, not confirmed gaps.
