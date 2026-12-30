# Known gaps

pymetrix is at version 0.1.0a31, a development build. This page lists what is missing or rough, so nobody has to
discover it the hard way. After the project's own status, its sections follow the areas of [features.md](features.md). The [design document](design.md) has a "Not yet" list for each area;
this page collects the ones that matter most to a first-time user. If something here is
blocking you, say so: that is how priorities get set.

## Project and release

- **A development build, pre-release on PyPI.** pymetrix 0.1.0a31 is on PyPI (`pip install --pre pymetrix`), and so
  are the plugins pymetrix-finance (0.1.0a6), pymetrix-eviews (0.1.0a5), pymetrix-macro and pymetrix-guide (0.1.0a4),
  pymetrix-labbook, pymetrix-assistant, pymetrix-fiscal and pymetrix-seasonal (0.1.0a3; `pip install --pre pymetrix-seasonal`, say),
  and pymetrix-ha, pymetrix-r, pymetrix-official-stats and pymetrix-text (0.1.0a1); pymetrix-timeseriesdesk is installed from
  the repository. Alpha versions: APIs may still change. The Windows setup (`pymetrix-setup-<version>.exe`, see
  [installing pymetrix](install.md)) installs the desktop app for one account without administrator rights, but it is
  not yet signed, so SmartScreen warns before it runs, and it downloads Python and the libraries as it installs, so it
  needs the internet (no offline setup for locked-down machines yet). There is no installer for macOS or Linux:
  install with pip, and `pymetrix-gui --shortcut` makes a desktop shortcut.
- **One developer so far.** Most code was written quickly, with AI assistance, and checked
  against other implementations (see [validation](validation.md)). It has not yet been reviewed
  by anyone else, and some internals will change.
- **The course labs** are in the repository, not in the installed package.
- **The API may change** before 0.1. Saved projects are versioned, and older ones are
  migrated when opened, so projects should keep opening as it changes.

## Data and connectors

- **`!=` in a row condition keeps missing values:** `where="x != 4"` keeps the rows where `x` is missing, as pandas
  does, while a formula's `(x != 4)` is missing there. Write `x != 4 and x == x` to drop them. A later release will
  drop those rows, as formulas do.
- **A time axis from a first period** (`Dataset.from_frame(df, start=..., freq=...)`) dates every row of a frame or
  a CSV or Excel file one period apart: a time series only (no panels: give `time=` and `entity=` columns), with
  frequencies Y, Q, M, W and D as `Dataset.empty` (R's `frequency = 52`, 7 or 24 has no counterpart). There is no
  `Dataset.from_arrays`; make a DataFrame first.
- **Distribution and moving-window functions:** no other families (Weibull, negative binomial, noncentral t,
  chi-squared or F). No derivatives in the degrees of freedom of t, chi-squared and F, the shape parameters of gamma
  and beta, or a binomial's n: linearising a model in one of those (or estimating it by a method that needs that
  derivative) is refused. Moving minima and maxima, and the integer quantiles `poissinv` and `binoinv`, are not
  differentiable either. Only `normcdf`, `normpdf` and `erf` can be written to Dynare or IRIS. Moving windows
  (trailing or centred) are of a fixed length up to 1000 periods, with no `min_periods`; expanding windows (`cumavg`
  ...) work on data only (not in models or estimation by arrays), have no derivative, and skip missing values as
  pandas' `expanding()` does.
- **Co-skewness and co-kurtosis** use the periods every series has (no pairwise version) and the T denominator only
  (no bias-corrected co-moments, so their diagonal is g1 and b2 rather than `describe()`'s G1 and G2); no
  shrinkage or structured (single-factor, constant-correlation) estimators of M3 and M4, and no portfolio
  skewness or kurtosis from them. The full M4 has n³ columns: thirty series give 27,000.
- **Matrices with names** are dense, two-dimensional and real or complex; there are no sparse or three-dimensional
  ones. `qz` gives the real form without reordering (no `ordqz`), and the Riccati solver is discrete only. In the
  app, a matrix window's Matrix menu offers the common steps (transpose, inverse, Cholesky, SVD, eigenvalues, QR, LU,
  Schur, power, Lyapunov); QZ, the Sylvester and Riccati equations, `expm`/`logm`/`sqrtm`, null spaces and the
  matrices of matrix calculus are written as expressions (Model → Matrix → Expression…). An expression is one Python
  expression of names, calls, operators, indexing and literals: no comprehensions, conditionals or `lambda`.
- **Row conditions** (`where=`, a sample's condition) are pandas' `DataFrame.eval` syntax, checked first: pandas'
  `.str` and `.dt` accessors, `@` references to Python variables and functions other than pandas' maths functions
  are refused. A time axis compares with text in order (`time >= '2000Q1'`) but not with `==`, `!=` or `in`, as
  before. The dialogs' check as you type reads a condition with pymetrix's formula parser, so it can flag a valid
  condition (`country in ['DEU']`) that runs.
- **Large Parquet data** (`Dataset.read(path, columns=, where=, span=)`, `pymetrix.io.scan`) only reads less: what is
  read is held in memory as any dataset is, and estimation, models, matrices (dense: there are no sparse ones) and
  each calculation step work on it in memory, one step at a time. Only Parquet files and folders take a selection
  (read a CSV or Excel file whole, then `keep` and `select`); arithmetic, functions, `not`, comparisons of two
  columns and `==`, `!=` and `in` on periods and dates are applied after reading, not pushed down. A folder must be
  partitioned the hive way (`year=2010/`); the Load data dialog picks a file, not a folder (a folder is read in code),
  and offers its Part of a large file fields above a fixed 100 MB. Object stores and other URLs (`s3://`, `gs://`, `https://`) are not read: they are refused at once, naming
  the address; copy the data to this machine or a mounted drive first.
  A project's reference to a file (`embed=False`) is its absolute path, checked by a fingerprint of each file's size
  and footer, not a hash of every byte. There is no lazy engine: polars or DuckDB (not dependencies) would add
  group-bys, joins and aggregation over data larger than memory, computed before anything is loaded, which pymetrix
  does not do (aggregate after reading a selection).
- **Assignment within a sample and empty datasets** (`with_series(..., within=...)`, `Dataset.empty`). A formula that
  uses the series it assigns is computed one period at a time, so on a long daily series with a wide sample it is
  slower than one pass. The active sample (Set active sample) still does not limit Calculate series: give the sample under
  Within. `Dataset.empty` makes a dated time series only (no empty panel or undated page; `from_frame` builds those
  from their entities), with no dialog field to declare series: add them with Calculate series or the spreadsheet.
- **Data → Get data…** (catalogues) is the first phase of the design ([plugins.md](design/plugins.md), decision 1):
  saved requests (`DataRequest`, *Saved requests* in the dialog) and snapshots of the data read are not built. Cancel
  stops waiting for a request but cannot interrupt one already sent: its answer is dropped when it arrives. Paging is
  on the server for FRED only; the other stores' lists are found whole (and cached) and cut into pages. What Browse
  series… (in File until 0.1.0a30) alone did and Get data does not: its tree's filter as words were typed, its results
  sorted by a clicked column, and Add to Load from connector… (Load from connector… takes periods and options).
  Statistics Canada has no catalogue, and the Bank of Canada's only the ready-made series of the Rates and markets
  group. The Rates and markets readers keep no vintages (the services keep none) and read each source's whole history
  before cutting it to the periods asked for, except where the service takes dates (the New York Fed, Fiscal Data, the
  OFR); the Board's GSW files are 15 to 17 MB each. The group lists eleven of the Bank of Japan's databases, not all. The Emerging markets readers
  (`bcb://`, `bcrp://`, `hkma://`) keep no vintages either; their titles are the banks' own, in Portuguese and Spanish;
  the SGS gives units only for the series its open-data portal lists, and answers some date spans with an empty "304
  Not Modified" (asked again in two halves) and now and then a 403 (asked once more); BCRPData answers an unknown code
  with its bot-check page, reported as no such series; the HKMA's daily tables lag by up to a month, its terms allow
  non-commercial use only, and only six of its Bulletin's tables are read. The bundled catalogues were tested on recorded and
  hand-written answers only, not on the providers' live services; TimeSeriesDesk's on a stand-in for its API. A key is kept in
  the keychain only where the `keyring` package finds a working backend.
- **Data connectors** cache searches and metadata but not downloaded data (each `Dataset.read` asks the provider
  again). Vintages are under *Vintages beyond ALFRED* in Nowcasting. Get data searches FRED only with an API key (reading
  by ID needs none). World Bank search filters a source's indicator list locally (the World Development Indicators by
  default; "all" downloads every indicator once); SDMX search matches dataflow names and descriptions, not series
  titles, and the browser does not check that a key has data before Load; SDMX providers' structure queries follow
  SDMX 2.1 REST and were tested only against hand-written structure messages (the providers could not be reached from
  the build machine), and Eurostat's full dataflow list is large on first use. Searches are not recorded as steps.
  How a dimension's codes are found (a code list of another agency, a concept's representation, a code list asked for
  on its own, content constraints) follows the SDMX 2.1 standard and is tested on a hand-written World Economic
  Outlook structure, not yet on the IMF's own answer. The dataflow folders are the provider's own categories (SDMX 2.1
  category schemes and categorisations), else name families, ID prefixes or a flat list; the category trees are tested
  on hand-written ECB-, Eurostat- and IMF-like answers only, not yet on any provider's live answer, and the request
  used (`categoryscheme/{agency}/all/latest?references=parentsandsiblings`) has not been checked against each
  provider's documentation. A category tree is read whole, once a week; Eurostat's may be large on first use.
- **The Pacific Data Hub** (`sdmx://SPC/...`, SPC .Stat, an NSI web service) is read through its SDMX 2.1 REST
  service as SDMX-CSV 1.0 (`format=csvfile` in the URL; with no format it answers SDMX-ML generic data, which the
  SDMX reader does not read). Its SDMX 3.0 service (`/rest/v2`, SDMX-JSON 2.0 by default) is not used. Its answers
  carry no release date (no `LAST UPDATE` column; the HTTP `Last-Modified` header is not read), so its series have no
  vintage, and no titles, so a series is labelled by its key. Its full data structures are large (about 750 KB for
  `DF_CPI` with every code list), kept a week as other metadata. Its datasets record the Pacific Data Hub's terms of
  use by address only: the terms page (pacificdata.org) could not be reached from the build machine, and a dataflow's
  own licence, where it differs, is not read.
- **The ABS, the Bundesbank, the ILO and the UN Statistics Division** (`sdmx://ABS/...`, `BBK`, `ILO`, `UNSD`) are
  written from their published SDMX 2.1 REST conventions. The Bundesbank's, the ILO's and the UN's data (and the
  Bundesbank's dataflow and structure) are tested on their own answers, recorded in December 2026; the ABS's data and
  the four dataflow lists are still hand-written responses with illustrative values, and their terms pages have not
  been checked. The ABS Data API (`data.api.abs.gov.au/rest`, a .Stat service) is
  read as SDMX-CSV 1.0 with `format=csvfile` in the URL; the Bundesbank (`api.statistiken.bundesbank.de/rest`, its
  structures under `/rest/metadata`), the ILO (`sdmx.ilo.org/rest`) and UNSD are asked for SDMX-CSV 1.0 by the Accept
  header (`application/vnd.sdmx.data+csv;version=1.0.0`). For UNSD the endpoint used is `data.un.org/ws/rest`, its
  SDMX service for the SDG Global Database (`IAEG-SDGs,DF_SDG_GLH`) and UNdata's datasets; its dataflows are listed for
  every agency (`dataflow/all`). UNSD's other services (the SDG API at unstats.un.org/sdgapi, UNdata's own downloads)
  are not used. The Bundesbank's units, scale and English titles are read from `BBK_UNIT`, `BBK_UNIT_MULT` and
  `BBK_TITLE_ENG`, as its documentation names them; its own CSV format (`/rest/download`) is not read. The licences
  kept are CC BY 4.0 for the ABS and, for the other three, their terms of use by address with the attribution they
  ask for, not quoted: the ILOSTAT and Bundesbank terms in particular should be checked against their pages before a
  release, and a dataflow's own licence, where it differs (an SDG series' custodian agency's), is not read.
- **DBnomics** (`dbnomics://`, v22 API) reads series of one frequency at a time, at DBnomics' annual, quarterly,
  monthly, weekly or daily frequencies (bi-annual and other series are refused), up to 1000 series in one read. Its
  vintage is DBnomics' `updated_at` for the dataset, which for some providers is when DBnomics last fetched it rather
  than when the provider released it, and DBnomics may lag the provider. A unit comes only from a UNIT or
  UNIT_MEASURE dimension and a scale from a UNIT_MULT dimension or attribute: other datasets' units are in the series
  title only. The licence is each provider's terms-of-use address as DBnomics gives it (none for some providers),
  not the licence text. Search with no source finds datasets (DBnomics' own search), not series; series are searched
  within one dataset (Source: PROVIDER/DATASET). A dataset's series are listed up to the first 1000 (narrow them by a
  dimension's code in the tree, or search). DBnomics' observation-level attributes (flags, notes) are not kept.
- **Calculate series for each** (Data → Calculate series… with For each; `Dataset.with_each`) matches names with
  `*` and `?` only (no `[...]` sets or regular expressions) and does not take a named selection or metadata in the
  dialog: type the names, pick them in the series list, or pass `data.series(units=...)` to `with_each` in code. The
  preview checks names, parsing and that the series a formula uses exist; a formula that fails only when computed (a
  function given the wrong arguments) fails at OK, with the step not recorded.
- **Fiscal years in files**: a plain year at a fiscal frequency (`Y-MAR`, `Y-JUN`, `Y-SEP`) is the year the fiscal
  year *ends*, as pandas names it (with `Y-MAR`, 2023 is April 2022 to March 2023), and no warning is given. Data
  labelled by the start year (the IMF's WEO does so for India, though not for Pakistan or Egypt, whose July-June years
  it names by the end year; its methodology notes state each country's rule) need `fiscal_label="start"`
  (File → Load data…: Fiscal years named by). Labels such as `2021-22` say both years and are read as written. The
  Bank of Japan's fiscal years (`boj://`) follow the end-year rule and say so in their description.

## Single equations

- **Robust regression and restricted least squares:** `RobustLS` is M-estimation only (no S- or MM-estimators, so no
  protection against outlying regressors), with Huber's and Tukey's bisquare norms (not Hampel, Andrews or others),
  the MAD scale (not Huber's proposal 2) and the H1 covariance (not H2 or H3, nor robust or clustered sandwiches);
  linear-form equations without fixed effects or weights. Restrictions on OLS and IV are linear and on linear-form
  equations only (substitute nonlinear ones, or restrictions on explicit-form parameters, into the equation), and are
  not offered on GMM, ML or the wrapped estimators. The test of the restrictions reported with the fit is the Wald
  test on the unrestricted fit (no likelihood-ratio or LM form). A coefficient a restriction fixes has a zero
  standard error, so its t statistic is undefined.
- **HC0 and HC2 to HC5** (`cov="hc0"`, `"hc2"` ... `"hc5"`) are offered for OLS and, HC0 only, for IV. HC2 to HC5
  are refused for explicit-form (nonlinear) equations and for IV (2SLS has no standard hat matrix, and linearmodels
  offers none), when an observation has leverage 1 (a group of one under `fe()`), and with several `fe()` terms of
  more than 5000 levels in all (the dummies' leverage inverts their cross-product: put the smaller effects in as
  `C(...)` dummies). ML, GMM, systems and the estimators wrapped from linearmodels (LIML, IV-GMM, panels) keep their
  own choices: there, `cov="white"` with `debiased=False` is linearmodels' HC0. HC4m is not offered.
- **Weak-instrument diagnostics** (first-stage, Cragg-Donald, Kleibergen-Paap and effective F's, Stock-Yogo critical
  values, and the caution built on them) cover linear 2SLS, LIML, IV-GMM and linear GMM, LP-IV, shift-share IV and
  proxy SVARs. Not covered: explicit-form (nonlinear) IV and GMM, and `MomentGMM` (no first stage to read off),
  systems (3SLS, FIML) and panel IV. The Kleibergen-Paap F is not computed with two-way clustering, and its HAC form
  uses the fit's Bartlett lags (no automatic bandwidth of its own). The Stock-Yogo tables are Stock and Yogo's (2005):
  maximal size for 2SLS and LIML with one or two endogenous regressors, relative bias for 2SLS with up to three, 1 to 30
  instruments; there are no Fuller or k-class tables (those fits are held to the 2SLS values), and beyond the tables
  the caution falls back to 10. Stock-Yogo values assume i.i.d. errors: against the Kleibergen-Paap F they are
  indicative only (the caution says so). The effective F is Montiel Olea and Pflueger's with one endogenous regressor
  only, held to their conservative 23.1 (no K_eff-specific or TSLS-bias critical values), and the Sanderson-Windmeijer
  F's are not computed. GMM and IV-GMM are held to the 2SLS tables (Stock and Yogo give none for GMM). The proxy
  SVAR's weak-proxy caution has no weak-instrument-robust confidence sets for the responses (Montiel Olea, Stock and
  Watson 2021) to go with it: a response there is a ratio of two reduced-form quantities at every horizon and
  impulse, with the VAR's coefficients estimated too, so its Anderson-Rubin set is not the single-equation one and is
  not computed; its bootstrap bands are not robust to a weak proxy.
- **Weak-instrument-robust sets** (`fit.weak_iv_robust()`, `anderson_rubin_set`, `conditional_lr_set`, `tf_interval`) are for one
  endogenous regressor in a linear equation: with several, only the joint Anderson-Rubin test of all their
  coefficients is meaningful and there is no projection-based or subvector set (Guggenberger, Kleibergen and
  Mavroeidis), and nonlinear (explicit-form) IV and GMM, systems and panel IV have none. Moreira's CLR is given for
  homoskedastic (classic) errors only; there is no robust CLR (Kleibergen 2005, or Andrews' 2016 conditional linear
  combination tests), and no Kleibergen K (LM) or J test set apart from the LM statistic in `conditional_lr`'s
  details. The tF procedure (Lee, McCrary, Moreira and Porter 2022, `tf_interval`) is for one instrument and the 5%
  level only, that of the paper's table: no 1% or other levels, and no tF for several instruments (its extension
  to them is not computed). A weighted IV fit's sets use the weighted data; the standalone
  `anderson_rubin` functions take no weights. LP-IV has Anderson-Rubin sets by horizon but its bands are not drawn
  from them, and its bootstrap bands are not robust to weak instruments.
- **GMM on moment functions** (`MomentGMM`) is code only, with numerical derivatives, and has no dialog (a Python
  function cannot be a dialog field).
- **Regression without a formula** (`pymetrix.ols`) is least squares only (no IV, ML or fixed effects to absorb:
  put dummies in `X`, or use a formula), with the standard errors `OLS` has (White is HC1; HC0 and HC2 to HC5 as
  `Equation.fit`). It is for code, with no dialog. Column names must be plain series names (letters, digits and
  `_`); other names are refused, not rewritten. Data without a `PeriodIndex` (or dates with a frequency) are a
  cross-section, so HAC and Durbin-Watson need one. A row whose values are all present but infinite is dropped with
  the reason "lag", as a formula fit records it.
- **ARMA errors with GARCH variance** are estimated by conditional likelihood (the first p periods conditioned on),
  natively only (not through arch). Beyond one step ahead, the bands of GARCH forecasts with t, skewed-t or GED
  errors take the one-step distribution's quantiles, though the multi-step errors are mixtures. Dynamic forecasts
  of an equation with ARMA errors or a GARCH variance whose regressors depend on the dependent variable other than as
  lags of the left-hand side (`y ~ d(y)[-1]`) have no standard errors; stochastic simulation of the equation as a
  model gives them (plain regressions simulate them themselves: see Forecasting and evaluation).
- **Bayesian single equations** are linear (Gaussian, logit, probit, Poisson), without GARCH errors or explicit
  forms; samplers are Gibbs, random-walk Metropolis-Hastings and NUTS (diagonal or dense mass matrix; no
  Riemannian metric for funnels). ARMA errors (`Equation(..., errors=ARMA(p, q))` with `Bayes`) take consecutive
  lags only (no subset lags such as `ar=[1, 4]`), Gaussian errors, normal or flat priors on the coefficients and
  inverse gamma on the variance (no other families; no NUTS or a Gibbs step for the ARMA parameters themselves: they
  are sampled by adaptive random-walk Metropolis on their partial autocorrelations, which mixes more slowly near the
  unit circle and when AR and MA roots nearly cancel); the conditional likelihood is for AR errors only. Their
  posterior predictive paths (`posterior_predictive`, `forecast(dynamic=True)`, `fan_chart`) need regressors that
  are not lags of the left-hand side (the dynamics go in the AR terms), and are not yet used by backtests' density
  scores; posterior predictive checks use a fixed set of statistics. Monte Carlo standard errors are for means and quantiles (`mcse()`, also for
  Bayesian VARs and DSGE posteriors), not for HPD bounds; for sequential Monte Carlo they rest on the particles'
  effective sample size, not on a run-to-run variance.
- **Seasonal dummies (`seasonal()`, `C(quarter)`, `C(month)`):** quarterly and monthly seasons only (no weekly or
  daily seasons, and `seasonal()` on daily data is refused); fixed 0/1 dummies, not centred or sum-to-zero seasonal
  contrasts; like `C()` they cannot be used in explicit-form equations, models or GMM. Prediction and forecasts with
  `C()` and `fe()` terms take the fixed effects as known (their estimation error is not in the standard errors), and
  a dynamic forecast from such an equation needs it linear in the target's lags (no simulation for it).
- **Quantile regression** reports non-convergence only as a warning; the other iterative estimators record it with
  the result.

## Microeconometrics

- **Applied microeconometrics (double ML, shift-share IV, interactive fixed effects, conditional logit):** double ML
  takes one treatment at a time, clusters in one or two dimensions (not three or more), regression (not
  classification) learners for a 0/1 treatment in the partially linear models, no tuning of the learners' settings,
  no joint confidence bands or multiplier bootstrap; its sensitivity analysis covers the partially linear regression
  and the interactive model (not the partially linear IV model), benchmarks one set of controls per refit, and its
  one-way clustered variance keeps pymetrix's G / (G - 1) form rather than DoubleML's fold-wise one; IRM's
  propensities are trimmed, not normalised (Hajek). Shift-share IV has
  one endogenous regressor and one shift-share instrument (no overidentified or multiple-shock designs), region
  clusters in one dimension only (`region_clusters=`, not two-way), no shock-level controls in the BHJ regression (it has no
  constant, which is what makes it equal the regional IV; control for the sum of shares at the regional level), no
  AKM degrees-of-freedom correction, and Rotemberg weights without each share's first-stage F (the instrument's own
  first stage reports classic, robust, exposure-robust and Kleibergen-Paap F's); AKM needs no more
  industries than regions. Interactive fixed effects need a balanced panel without gaps; the bias correction covers
  heteroskedasticity across units and over time only (not serial or cross-sectional correlation, Bai's D term), and
  the number of factors is chosen from the residuals of the fit with the most factors; there is no dynamic-panel
  (Moon-Weidner) version or CCE comparison in one result. The conditional logits give no ranked or multiple choices
  per case (a case with other than one choice is dropped). Their margins (`clogit_effects`, `choice_margins`) have no
  second differences (interactions), no elasticities at `at()` profiles and no standard deviation changes; the panel
  logit has odds ratios, with effects and discrete changes only at a fixed effect the user chooses (the
  probabilities depend on the unidentified fixed effects). The Hausman–McFadden test refits McFadden's conditional
  logit only (no subset test after the nested or mixed logits, and no Small–Hsiao test).
- **Causal forests:** the trees are scikit-learn's CART on GRF's gradient pseudo-outcomes computed once per tree
  (GRF recomputes them at every node), with none of GRF's split balance (imbalance penalty) or minimum treated and
  control counts per leaf beyond `min_leaf`; one treatment at a time, no instrumental (IV) forest, no sample weights,
  no tuning of the forest's settings, no equal sampling per cluster, and no survival, quantile or local-linear
  forests. Intervals are pointwise (no uniform bands over observations); the variance falls back on the between-bag
  part where the bootstrap of little bags gives a negative estimate; the continuous treatment's conditional variance
  E[D~^2 | X, W] is learned by the treatment's learner and floored at 5% of its mean. There is no rank-weighted
  average treatment effect (RATE/TOC), no GATES or CLAN (sorted group effects), no policy trees, and `predict` gives
  effects at new modifier values (no average effects for a new sample).
- **Nested and mixed logit:** the nested logit has two levels (no three-level trees, no cross-nested or other GEV
  models), the RU2 form only (no RU1 or non-normalised form), FIML only (no sequential estimation); its effects are on the result's tab, in `marginal_effects()`
  and in `choice_margins` (Estimate → Microeconometrics → Choice model margins…, which takes all three choice models). The mixed logit's random
  coefficients are normal or lognormal only (no triangular, uniform or truncated normal), on attributes only (not on
  alternative constants or case characteristics, so no error components), with no willingness-to-pay space, no
  shuffled Halton or modified Latin hypercube draws, no weights, no latent classes, and no check of stability across
  numbers of draws (estimate again with more draws); its effects are averaged over the cases (not at the means).
  Predictions for new data (`predict`) give probabilities only (no conditional, choice-informed predictions for a
  decision maker seen in the estimation).
- **Margins** (`marginal_effects`, `predictive_margins`): for linear-form equations (no fe() terms, no error model),
  logit, probit, Poisson and the limited dependent variable models; not after Heckman, IV-probit, panel estimators
  with fixed effects, explicit-form (NLS) equations or systems. Averages are unweighted over the estimation sample
  (fit weights are ignored) and there is no `over()` (averages within groups of the sample: use `at=` profiles
  instead), no elasticities (Stata's `eyex`, `dyex`), no standard errors that allow for sampling of the covariates
  (`vce(unconditional)`), and no plot of margins against a variable (`marginsplot`). C() dummies are 0/1 columns of
  their own, each against the base category (no factor-level contrasts as Stata's `i.` gives); a lagged variable
  is a variable of its own (no long-run effect through all its lags); a term the equation's expressions cannot
  rebuild on the sample (a group-wise function) is taken as a variable of its own. Contrasts are against the first
  profile only (no pairwise or adjacent contrasts, no multiple-comparison adjustment). The conditional, nested and
  mixed logits have their own margins (`clogit_effects`, the fits' own `marginal_effects()` methods and
  `choice_margins`), not the `marginal_effects(fit, ...)` function.
- **Survival analysis:** no frailties (shared or individual random effects), no Fine-Gray subdistribution hazards
  regression and no Gray's test across groups for competing risks (cumulative incidence is Aalen-Johansen's only), no
  generalized gamma, Gompertz or piecewise-constant parametric models, no interval censoring, and no exact partial
  likelihood for tied times (Breslow's and Efron's only). Survival curves after Cox use Breslow's baseline hazard
  whichever ties (R's survfit uses Efron's after an Efron fit), and the Cox result's own `baseline` table is statsmodels'
  (the cumulative hazard just before each event time); a profile's regressors not given are at the means of the rows,
  which with counting-process data are spells, not subjects. Parametric models have no frailty, weights or clusters,
  and their `curves` intervals are pointwise. The Schoenfeld
  residuals are statsmodels' (Breslow's risk-set averages, whichever ties), and the proportional-hazards test is
  Grambsch and Therneau's approximation (as R's cox.zph before version 3 and lifelines), not the exact score test of
  cox.zph since. Hall-Wellner bands are 95% only, and the stratified log-rank test cannot be combined with entry times
  (statsmodels' survdiff mixes entry times across strata).
- **Panel unit roots and cointegration:** Breitung, Pedroni, Kao and Westerlund are checked by hand, against published
  moments and by simulation, not against another package's output; Westerlund's bootstrap for cross-section dependence
  and CIPS with several factors are not built. The Im-Pesaran-Shin, Pedroni and Westerlund moments and the CIPS
  critical values are simulated for each panel rather than read from published tables, so results differ from other
  packages by simulation error (reported with the result; typically under 0.02).

## Time series and macro

- **Surveillance heatmaps and k-means:** the heatmap takes time series, not a panel (take one entity first); a release
  calendar (`calendar=`) dates only the lower-frequency readings under `fill="latest"` (a series at the heatmap's own
  frequency is shown in its own period, as before); a window longer than a series' history leaves it blank rather than shortening the window; the
  composite's PCA weights come from the periods where every series is observed; the heatmap is a picture in reports,
  with its tables coloured cell by cell and ruled between the groups; in the app's window its tables have the lines
  between the groups (not when sorted) but not the colours (the chart has them); there is no interactive drill-down
  from a cell to its series. K-means uses
  Euclidean distances only (no k-medoids, Gaussian mixtures or other linkages), drops or refuses dates with missing
  values rather than imputing them, and its silhouette is O(n²) in memory (fine to some thousands of dates). The
  standing functions (`movzscore`...) have no derivative and no centred forms; `movquantile` has no expanding form.
- **Evidence for heatmaps and at-risk forecasts** (`SurveillanceHeatmap.diagnostics(max_age=)`, `coverage()`,
  `AtRisk.calibration()`, `tail_calibration`, #29). A heatmap's `max_age` leaves stale cells out of its group
  averages and composite only; the cells themselves are still coloured, and the latest table's changes still use
  them. A heatmap drawn before
  this release has no evidence kept, and says so (draw it again). The diagnostics cover the indicator rows; group
  averages and the composite are covered by `coverage`. The heatmap's one-sided flag is about the normalisation and
  the fill; a reading itself revised later is a matter of the data's vintage, which the heatmap does not track.
  Tail calibration scores the quantiles one horizon at a time with an unconditional (Kupiec) test and a Newey-West
  interval; there is no conditional coverage across horizons, no joint calibration of several tails, and in-sample
  calibration is a check of the fit (quantile regression matches its level in sample by construction). Colour
  bands, thresholds and overrides are left to the client. An at-risk backtest's `vintages=`/`outcomes=` choose the
  release of the outcome only: the regressions are still estimated on the data given, not on each origin's vintage,
  and the vintages must be of the dependent variable as it is modelled (a growth rate's own vintages, e.g. from
  `VintageTable.transform`). The historical benchmark has no panel form on `AtRisk` (`evaluate_tail_models` has one). The insufficient-evidence
  threshold (`min_forecasts`, 20) is one number for every tail level, not the sample a test needs at that level, and
  the exact interval takes the hits as independent (it ignores the overlap of h-step forecasts).

- **Interventions and transfer functions:** a transfer function's decays come from a short grid of the profile
  likelihood then a joint BFGS (a multimodal likelihood can need other starting decays, not settable yet); the
  filters start from zero before an input's first value (no backcasting of presample values for series inputs);
  no standard errors or intervals for the effect path, the counterfactual or the forecasts' effect column (the
  forecasts' own intervals are SARIMAX's, given the decays); Box-Tiao's iterative approach and rational transfer
  functions in the disturbance's seasonal part are not offered; the dialog takes first-order decays only (code takes
  `den` up to 4 and `num` and `delay`); seasonal_pulse is a seasonal step (every year from the date), not X-13's
  seasonal outlier. Intervention functions are refused in models and cannot be lagged (make them a series first).
- **Bayesian VARs** take the Minnesota prior in its conjugate form (`Minnesota`), its hierarchical form (`GLP`:
  Giannone, Lenza and Primiceri's hyperpriors, at the mode or by MCMC over the hyperparameters) or its independent
  normal-Wishart form (`NormalWishart`, by Gibbs, with Chib's marginal likelihood and a search over it). Not yet: GLP's
  MCMC for the independent form. The lag decay's hyperprior (`decay_hyperprior=True`) is a gamma on the exponent;
  GLP's own code fixes it, so no published numbers check it. The search for the independent
  form is slow (a Gibbs run for each trial, minutes on large VARs) and only as precise as Chib's estimate from its
  shorter runs. GLP's published replication results were not reproduced here (their data and code were not
  available offline); the marginal likelihood is checked against the conjugate one and the MCMC against a grid.
- **A quantile VAR's `params`** have no covariance (none is estimated).
- **The eigenvalue fluctuation test** (`vecm.fluctuation_test`) takes its p-values from a bootstrap, not Hansen and
  Johansen's asymptotic distribution, which could not be made to hold its size here; it costs a few seconds, and its
  power is moderate (54% at 5% for a large fall in adjustment, T = 200).
- **Historical decompositions** are for VARs, Bayesian VARs, VECMs, panel VARs, proxy SVARs, BVAR-SVs and MS-VARs (not
  quantile VARs or DSGE-VARs, below and above); bands come from a Bayesian VAR's or BVAR-SV's posterior draws, a
  sign-identified set, a panel VAR's coefficient draws (with the residual covariance held at its estimate, as its
  impulse-response bands do; or, with `bootstrap="pairs"`, from re-estimates on resampled entities), a proxy SVAR's moving-block bootstrap, an MS-VAR's draws from its estimates'
  asymptotic distribution or a point-identified VAR's bootstrap (parametric by default, as its responses' bands;
  residual, wild, block or pairs with `bootstrap=`); a VECM's have no bands. A panel VAR's are
  entity by entity (the result window shows one entity, chosen in the dialog or by `hd.select(entity)`, not with a
  picker in the window); its fixed effects are the entities' means of the data less the lags' effect, not estimated by
  GMM themselves. A proxy SVAR's other shocks are shown together, not one by one.
- **BVAR-SV, MS-VAR and quantile VAR decompositions** are recursive (Cholesky in the VAR's order) only. A BVAR-SV's
  variance decomposition holds the volatilities at one date's values over the horizon (not their expected future
  path); its point values are posterior means. An MS-VAR's variance decomposition holds the regime fixed (no
  switching over the horizon; its generalised impulse responses, `girf(regime="evolve")`, let it switch); its historical decomposition conditions on the most likely regime path (smoothed
  probabilities). An MS-VAR's bands (responses, variance and historical decompositions) come from draws of the
  parameters from the ML estimates' asymptotic normal distribution, not a bootstrap: they rest on the asymptotics
  (responses' 90% bands covered the truth 87 to 88% of the time in a 300-period Monte Carlo), keep the estimates'
  regime labels, hold a transition row with a probability at 0 or 1 fixed, and are refused when the likelihood is
  flat (regimes that barely differ); the historical decomposition's bands leave out the uncertainty about the regime
  path. An MS-VAR's fit is a local maximum still: its starts (regime paths read off the data, then random splits,
  each screened by a short EM run) find clearly separated regimes, but regimes that differ only in their lag
  coefficients, or only a little, can still be missed, and nothing searches for a higher maximum once the best few
  starts have converged; refit with more `starts` or another `seed` and compare log likelihoods. A regime whose own
  covariance rests on a handful of periods can make the likelihood unbounded (as in any switching-variance model);
  such starts are dropped as collapsed (under half a period of probability) but nothing bounds the covariances. A
  quantile VAR's variance decomposition orthogonalises the quantile residuals' covariance by Cholesky or, with
  `generalised=True`, by Pesaran and Shin's generalised decomposition (rows normalised), without bands in either; a quantile VAR has no historical
  decomposition: its residuals are not centred away from the median (at 0.1, nine in ten are positive), so a
  "baseline" quantile path plus shock contributions mixes location with shocks, and the literature has no
  established version.
- **Zero and sign restrictions** compute ARW's importance weights by numerical differentiation (a few milliseconds a
  draw for a few variables, growing with n^4); zeros are on impact and in the long run, not at other horizons or on
  A0's coefficients; a shock's columns are not searched over (each shock keeps its column, as in ARW). Draws are
  resampled by weight rather than kept with their weights. Not compared with the authors' MATLAB code.
- **Cointegrating regressions** take the rows a span and a row condition (`where=`) keep, and rows with missing values
  dropped, as consecutive periods: leaving rows out of the middle of the sample joins the periods either side.
  Their automatic Bartlett bandwidth is Newey and West's (1994), as arch 9.0 and R's sandwich choose it, and like any
  plug-in rule it is noisy: one more autocovariance in the pilot can move it by several lags, and it can be 0 (no
  serial-correlation correction at all) when the summed series' autocovariances cancel, as for FMOLS and CCR with a
  trend on the 400-row simulated system in the tests, whose errors are AR(1) with 0.5. Give a bandwidth and check that
  the conclusion survives a few (the CHANGELOG records the earlier rule's removal). Phillips-Ouliaris is computed by
  arch, and with the bandwidth left empty arch chooses it: arch 9.0 chooses it differently from arch 7 and 8 (Newey and West's rule as above), which can move the statistic and p-value a long way
  (US consumption on income, statsmodels' macrodata: Zt -3.03, p = 0.105 with arch 8; -3.33, p = 0.052 with arch 9).
  pymetrix supports arch 7 and later, so the details give arch's version and the bandwidth used; give a bandwidth to
  repeat a result under any version.
- **Simulated critical values (ADF, Engle-Granger):** the null is independent Gaussian random walks with no drift and
  i.i.d. normal increments; serially correlated or heavy-tailed increments, a drift under the null, or regressors with
  different variances are not simulated (the lag search absorbs some serial correlation, as it does in the data).
  `exog` is for Engle-Granger only (ADF's regression has no fixed regressors), and needs the simulated values. The
  p-value is the share of draws at or below the statistic, so it is zero when no draw is that small; it has a Monte
  Carlo standard error, and more draws narrow it. KPSS, Phillips-Perron, DF-GLS and Phillips-Ouliaris keep their
  tabulated or response-surface values.
- **Default largest lag of ADF and Engle-Granger in short samples:** capped so the largest search regression keeps 4
  residual degrees of freedom (counting Engle-Granger's levels regression); below about 26 observations this differs
  from statsmodels' and arch's defaults (arch caps at `(n - 1)//2 - 1 - terms`), so results there match theirs only
  given the same largest lag. Four degrees of freedom is a floor against a degenerate regression, not a guarantee
  that the information criteria choose well: in samples this short they still lean to long lags, and a small fixed
  `max_lags` is usually wiser. Pedroni's rule, `int(12 (T/100)^(1/4))`, is capped the same way; the
  Ng-Perron and ERS tests keep theirs (the modified AIC's penalty grows without bound as the fit becomes exact, so
  it does not pick a degenerate lag).
- **Seasonal adjustment:** STL, classical, X-13 (needs the X-13 binary) and TRAMO-SEATS (needs Java 21 and JDemetra+'s
  libraries); no JDemetra+ X-13, revision analysis or diagnostics tables beyond what each method records. TRAMO-SEATS
  takes interventions and user regressors (holidays as series of the dataset), but not JDemetra+'s national holiday
  calendars or fixed ARIMA coefficients.
- **Temporal disaggregation and reconciliation:** Chow-Lin, Fernández, Litterman and Denton-Cholette are checked
  against R's tempdisagg 1.2.0 (recorded output); Cholette-Dagum against the IMF QNA Manual's Example 6.3; soft
  constraints, seasonal-difference Denton and reconciliation against formulas written in the tests, not another
  package (the multivariate proportional Denton and the two-step procedure, `method="relative"`, also against the QNA
  Manual's Examples 6.6 to 6.9). `solve_balancing` does not yet offer the relative criterion by name (pass its matrix). Minimum-RSS rho is tempdisagg's Ecotrim variant (the correlation matrix); its Quilis variant (the covariance
  matrix) and the original Denton (fixed first period) are not offered, and minimum RSS needs exact constraints
  unless rho is fixed. Soft constraints take one standard deviation per low-frequency value
  (no correlated errors) in the data's units; for Denton it is a penalty against the Denton criterion, whose scale for
  proportional Denton is that of ratios, so the same `soft` is tighter there than for the regression methods. With
  soft constraints the regression methods' coefficient covariance is the maximum-likelihood one, without the
  degrees-of-freedom factor of the exact fit. Seasonal differences are for quarterly (lag 4) and monthly (lag 12) data
  only, and proportional Denton keeps the ratio's seasonal changes smooth rather than the pattern exactly; without the
  level penalty (`level_penalty=0`) the within-year pattern is the minimum-norm one. No Santos Silva-Cardoso dynamic method in the core (the experimental pymetrix-mixedfreq
  plugin's `MixedFrequencyRegression` with a lag of the outcome is that method, checked against tempdisagg); joint
  multivariate disaggregation (`JointDisaggregation`) is by maximum likelihood with one residual process for every component (a
  random walk, AR(1) or white noise). Reconciliation takes a method's criterion or any error covariance (`covariance=`), soft
  rows, bounds (non-negativity among them) and smoothness, but no ratio (RAS) balancing; from 300 values it is solved
  sparsely (twenty components over 360 months in about 0.6 s). `intervals` and `draws` of a disaggregation
  take rho as known, and those of penalised fits take the coefficients as known too. Denton
  with no low-frequency totals to meet has no unique answer (a constant can move between components), and the one
  returned depends on the linear-algebra library. An
  aggregation matrix entered in code is not part of a saved project unless a step made it.
- **Aggregating simulated paths** (`aggregate_paths`, `Paths.aggregate`, issue #28) is draw by draw with the
  caller's rules (sum, average, first, last) and a coverage table. Not yet: rules read from `Variable.measure`
  (`Paths` carry no variable metadata, so nothing is guessed); actual and forecast flags from per-observation
  `Status` (the caller gives the last actual period); a closure report in one form for reconciliation, model
  solutions and aggregation (client-integration R11); the annual constraints carried on the result as a matrix
  (they hold on each aggregated draw and are checked on the values). A contradiction or infeasible bound in
  `reconcile` now carries `code` and `details` on its `SpecificationError`; a `code` and `details` on every error
  is issue #22's. Paths have no dialog. Draw labels are kept from `Paths.from_draws` with DataFrames, through
  `reconcile_paths`, aggregation and a saved copy (`Paths.from_saved`); stable draw IDs from every simulator are issue #24's.
- **Threshold and smooth-transition autoregressions** have two regimes, split by a lag of the series itself; no neural
  networks; there is no smooth-transition VAR.
- **Generalised impulse responses** (`girf`, Koop, Pesaran and Potter) are for threshold and smooth-transition ARs,
  threshold VARs and Markov-switching VARs (`MSVAR`, an MS-AR with one variable; not the statsmodels-based
  `MarkovSwitching` regressions), with recursive (Cholesky) shocks only; a threshold VAR whose threshold variable
  is not one of its variables takes `regime="fixed"` only; bands hold the threshold, delay and error covariance at
  their estimates (and an MS-VAR's regime labels), and each parameter draw averages at most 50 histories per group;
  the regime groups are by the regime the shock arrives in (an MS-VAR's most likely, by the smoothed
  probabilities), not by a user-given dating such as NBER recessions.

## Nowcasting

What nowcasting does is in [features.md](features.md#nowcasting). What remains, most useful first (from
an audit of the nowcasting workflow against central-bank practice):

- **News for bridge equations and MIDAS** is taken figure by figure in publication order; the order-free split
  (`shapley=True`) is asked for, not the default, keeps each series' figures in period order (so it is a
  precedence-constrained Shapley value: a month never comes before the month ahead of it), and costs a nowcast for
  every set of releases an order can reach (exact up to 256 of them, sampled beyond; when there are too many orders
  even to count, over 200,000 such sets, the orders are drawn by a simpler rule that is not exactly uniform, and the
  method says so). Tracking and the refresh store recompute it on every day with new figures; a component bridge's
  tracking has no order-free split. Each series' revisions are applied together, so a bridge
  equation's revisions are by series, not by figure. Component bridges still split a non-factor component's change
  into new data and re-estimation only.
- **Frozen-parameter refreshes** (`nowcast_refresh(update_policy="frozen", fitted=...)`, `update(..., refit=)`, #27)
  hold a factor model's, bridge equation's or MIDAS model's estimated parameters, a bridge equation's fill models
  included, and a MIDAS model's news fill (its AR(2)) likewise (`FillModel`, held as estimated on the monthly data
  it was fitted on; an unfrozen fit still re-estimates them on each nowcast's data, as before). A bridge or MIDAS
  model fitted before fill models were kept, or on too few months to estimate them, cannot be updated frozen
  (refused, `NowcastRefreshError.code == "fills"` in a refresh). A MIDAS model's own nowcast does not fill missing
  months, so it gives no nowcast of a quarter whose months are not all out: on such days its refresh rows stop at the
  last complete quarter, with no nowcast or news for the current one. Where a refresh re-estimates an auxiliary model
  (under `update_policy="refit"`: a bridge's fill, a MIDAS model's news fill) it says so (the row's `auxiliary
  refit`, its `fills`, `summary()`) and books the effect under `parameters` (`auxiliary`), not news; under "refit"
  `parameters` holds the equation's re-estimation too. A fit made before transformations were recorded is not checked
  for them. A bridge's `fill="cross"` does not exist, so there is none to hold. The
  combined row's standard error is the weighted sum of the models' (their errors taken as perfectly correlated, an
  upper bound), and its band is normal around it; the weights are the caller's (no weights are estimated, and
  `nowcast.combine` is not used, since it rescales). A factor model's filled months are listed without values (they
  are its Kalman filter's). The command line cannot hold parameters or pass weights other than the specification's
  (fitted models are Python objects). The `parameters` part of the change reads the previous day's data as known
  today, so a source without vintages folds its revisions to that day's figures into it. A MIDAS refresh stores a
  row for every quarter it has a fitted value for, published ones included, without news for those.
  `NowcastRefreshError.code`'s values ("weights", "transformations", "fills", "specification") are the refresh's own,
  not yet in the core registry `pymetrix.errors.MODEL_ERROR_CODES` (`ModelError`'s); they are to be mapped into it,
  unrenamed, later.
- **Fat tails after the pandemic.** Masks and the outlier rule set values to missing; there are no fat-tailed or
  stochastic-volatility idiosyncratic errors, and no dummies in the factor model. A bridge equation's or MIDAS
  model's mask leaves quarters out of the sample but keeps their values as lags.
- **Release calendars from providers.** FRED's release calendar gives days, not the period each publishes:
  `ReleaseCalendar.from_fred` infers the period from the series' latest figure, which is wrong for a release whose
  delay changes, or one that publishes several periods at once; weekly and daily series are not read. The BEA's and
  BLS's own schedules and other countries' release calendars are not read; rules know US federal holidays, bank
  holidays in England and Wales and TARGET2's closing days (Scotland's and Northern Ireland's, other countries' and a
  statistical office's own closures are given as `holidays=`), and Release calendar… with Source: rules offers
  each of the three or none.
- **Vintages beyond ALFRED.** `read_vintages` reads ALFRED (FRED API key), the Philadelphia Fed's Real-Time Data
  Set for Macroeconomists (`philly://ROUTPUT`, no key), the ECB's Real-Time Database for the euro area
  (`ecb-rtd://Q.S0.S.G_GDPM_TO_C.E`, no key), the OECD's revisions database (`oecd-rev://USA.Q.B1GQ_Q`, no key),
  the Bundesbank's real-time data for Germany (`bbk-rt://Q.DE.Y.A.AG1.CA010.A.I`, no key), the ONS's revisions
  triangles (`ons-rt://ABMI`, no key) the Bank of Canada's real-time data (`boc-rt://GDP`, no key) and Statistics Canada's GDP vintages
  (`statcan-rt://GDP`, no key), several series in turn and with an on-disk cache (a day for
  every vintage, for good for past ones; listed and cleared by function, with a size limit for the session only, not a
  saved setting, and nothing in the app). The RTDSM reader was written from the Bank's documentation without
  reaching its site: the workbooks' address (`pymetrix.ext.philly.WORKBOOK`, which can be changed), their layout (a
  DATE column of `1947:Q1` or `1947:01`, a column per vintage named `ROUTPUT65Q4` or `EMPLOY98M11`, `#N/A` for
  missing), the units listed and the wording of the terms of use are as documented, not checked against the files;
  a variable not listed in `philly.VARIABLES` is taken to have quarterly data (`?data=monthly` says otherwise) and
  has no units. Its vintages are read one variable at a time: in code, in Data → Get data… (which lists the RTDSM's
  variables) and in Vintages from ALFRED… with a `philly://` address (whose field still asks for a FRED series ID);
  Load from connector… does not list its variables. The ECB's RTD is read a series at a time, by its key: Data → Get
  data… lists the RTD's series under SDMX, ECB (as `sdmx://` addresses, which read the latest vintage), not as
  `ecb-rtd://` ones, and a series' whole history comes in one answer that can take up to a minute, the requests' limit (no window of real
  time is asked for). The OECD's revisions database is read a series at a time, by its key, and is not listed in
  Data → Get data… (its dataflow is, under SDMX, OECD, read as `sdmx://` with the edition as a dimension); the OECD
  names an edition by its month alone, so each is dated its month's last day, which can be some weeks after it was
  published, and an index's base year is each edition's own, not restated to one base. Japan has no reader of its
  own: the Bank of Japan publishes no real-time database, and the Cabinet Office's archive of past GDP releases (one
  set of tables per release) is not read; Japan's vintages come from the OECD's revisions database
  (`oecd-rev://JPN.Q.B1GQ_Q`), dated by monthly edition, not by release day. The Bundesbank's BBKRT is read a series at a time too, every vintage in one answer (only
  `Dataset.read` asks for one vintage); Data → Get data… lists the dataflow under SDMX, BBK as `BBK/BBKRT`, with no
  English name (the Bundesbank gives it a German one only, so a search for "real-time" does not find it), and reading
  it as `sdmx://` gives each vintage as a series of its own, not a vintage table. The Bundesbank's documentation names
  the vintage parameters (`firstNVintages`, `lastNVintages`, `startVintage`, `endVintage`) but not how vintages appear:
  their key codes, their days (40 and 41: day unknown) and the moving windows of the early vintages were established
  from real answers. It also says an SDMX-CSV answer holds at most 200 series (each vintage is one); the Bundesbank
  sends more today (production in industry: 382), and a zipped answer is read, but a series with more vintages may one
  day need reading in parts, which the reader does not do. The BBKRT series' units are kept, their names are not (the
  answer gives none: the label is the key). Old series that stopped (GDP at constant prices, to 2005) are read with their past vintages.
  The ONS's triangles are read by the 57 names in `ons_rt.TRIANGLES` (GDP, its expenditure and income components,
  business investment, the balance of payments, monthly GDP, production and services, the labour market, earnings and
  migration); its triangles for construction new orders and outward mergers and acquisitions, and those published as
  .xls workbooks only (workforce jobs, unit labour costs, labour productivity, regional household income), are not
  read. Only the latest edition is read (an older one, some of them .xls workbooks, is not), found as the first the
  dataset's page lists; the values are as the ONS rounds them, mostly growth rates, and each vintage is dated its
  month's last day. The Bank of Canada's real-time data are its staff's, kept with each quarterly projection and
  published with a five-year lag (to 2019Q4 now): its forecasts are not read (only each projection's history is),
  the day of a projection is not given (its quarter's last day is used), and the values are as the staff kept them,
  not converted (rates as fractions, each vintage's base). Statistics Canada's vintages are its three tables of
  GDP releases only (from November 2012, monthly GDP from March 2015; earlier releases are not in them), a series a
  read; their percentage-change series begin with the 2024 releases, so growth is best computed from the levels. A triangle's layout was learnt from its latest workbook; one the ONS changes may need its
  `Triangle` (workbook, sheet) changed. There is no concurrent seasonal adjustment within a real-time loop.
- **The refresh runner.** It reads a TOML or JSON specification, not a saved project's steps; it re-estimates each
  model on every run (no fixed parameters between re-estimations), and its report is Markdown only. Scheduling is
  left to cron or a CI workflow (an example is in the guide).
- **Building large panels.** `stationarity_table` tests each series on its own (no panel unit-root tests such as
  Im-Pesaran-Shin or CIPS), up to two differences, with ADF's lags by AIC and KPSS's Bartlett lags as R's `ndiffs` sets them, trunc(3 sqrt(n) / 13) (other
  settings through `data.test` one series at a time); no seasonal unit roots; and no multiple-testing correction
  across series.
- **The bands.** The factor model's band leaves out the parameters' estimation error (it is the Kalman smoother's
  variance given the estimates); the bridge's leaves out the error in the AR coefficients that fill the missing
  months; all three are normal, unless made from past errors instead (`density.with_past_errors(backtest,
  days=...)`: the nowcast plus the split-conformal ranks of a backtest's errors at that horizon, needing 19 errors
  for 90%; Estimate → Mixed frequency → Nowcast with bands… makes them in the app; not in the refresh store; no Student-t band: see
  [design/nowcast-bands.md](design/nowcast-bands.md)). `nowcast.combine` averages points only: no density of a combination. The factor
  model's `factor_multiplicities`, per-block VAR orders and `standardize` are reached only through `backend_options`,
  and the dialog's blocks are one factor each.
- **Quantile nowcasts.** `QuantileBridge` takes the quarter's averages or months (U-MIDAS), not restricted MIDAS lag
  polynomials; its skewed t is matched to four quantiles by least squares, so when the quantiles have thinner tails
  than a normal the match is not exact (`knot_gap`; the degrees of freedom stop at 60); quantile crossing is fixed by
  sorting, not by a joint estimate; the quantiles treat the months filled by AR forecasts as known.
- **At risk.** Fitting the skewed t takes about 0.15 s for each period and horizon, so a long backtest over several
  horizons takes minutes. The hit tests of an at-risk backtest's quantiles (`quantile_hits`: Kupiec, dynamic
  quantile) take the hits beyond one step ahead as if independent (no allowance for their overlap), and the dynamic
  quantile test has no calendar version (a skipped origin joins the forecasts either side of it). On a panel the coefficients are common to every entity
  (each has its own intercept at each quantile, no slopes of its own), Canay's two-step assumes the effects shift the
  location alone, and the bootstrap resamples blocks of periods, not entities; fitting the distributions costs about a
  tenth of a second per entity and period (`workers=` spreads it over processes).
- **Targeted predictors.** Thresholding is by each indicator's quarterly average; the factor model's sample is the
  kept series' common one, and soft thresholding keeps a number given (`keep`), not one chosen by an information
  criterion. No diffusion-index helper on unbalanced panels (principal components still need a balanced one).
- **The mixed-frequency BVAR** takes two frequencies at a time (months with quarters, months with years, or quarters
  with years; not months, quarters and years together), the conjugate Minnesota prior with its sum-of-coefficients and
  single-unit-root dummies or Villani's steady-state prior (no GLP hierarchical sampling of the hyperparameters: they
  are fixed or chosen once by the marginal likelihood after the burn-in), no stochastic volatility, no news decomposition; its
  simulation smoother works on the whole monthly path at once, so long samples with many variables are slow
  (about 20 ms a draw for three variables over 25 years).
- **Weekly and daily data** enter as monthly means and a month-to-date series (`weekly_to_monthly`), not in their own
  frequency: no weekly factor model (statsmodels' model is monthly and quarterly only, and pymetrix has none of its
  own). One `high_lag` for all of a MIDAS model's indicators.
- **Filling the edge from other series** (`fill_edge_cross`) is a point fill: no uncertainty for its cells (the
  AR and VAR fills give one to the bridge's band), no bridge `fill="cross"` yet, and no helper comparing a nowcast
  under the different fills (run it with each by hand). It regresses levels on levels as given, so trending series
  should be transformed first.
- **Model breadth.** No machine-learning MIDAS (sparse-group lasso).
- **Component bridges** aggregate the components given, not the BEA's detailed series (a Fisher index of a few
  components differs from the published one at second order); inventories and net exports enter as growth rates
  with a (possibly negative) level, not as contributions modelled directly; a deflator not yet published repeats its
  last quarterly change rather than having a model of its own; the band leaves out the uncertainty of rolled-forward
  shares and treats the components' errors as jointly normal; tracking splits a component's change by release only
  for a dynamic factor model (other models' changes are new data and re-estimation).

## Forecasting and evaluation

- **Revision decomposition** (`pymetrix.revision_decomposition.decompose_revision`, #31) reruns a forecast from
  mixtures of two sets of inputs through a function the caller writes, so it is not a recorded call (a session cannot
  write a Python function as a step) and it does not read a `ForecastStore` round's inputs for itself: the caller
  passes the inputs that `ForecastStore.changes` names. It works for any model family the caller can rerun; no
  family has a ready-made `evaluate` yet. Matched draws are one seed shared by every rerun (common random numbers),
  not the draw IDs of #24, which is not built. The Shapley average is exact (2^k reruns) and limited to ten groups.
- **Anchored and guarded combinations** ([design note](design/combination-anchor-guards.md)): the anchor weight is
  on a grid (no continuous weight); the spread guard's scale is the range of past outcomes, which loosens for a
  trending level; `nowcast.combine` has neither (combine a `NowcastBacktest` through `as_backtest()`); a guarded
  pool's density is the linear pool of the members kept. Combining nowcast backtests (origins that are days), an
  outcome counts as known from the end of the period `publication_lag` periods after its target: one lag, in whole
  periods, for every variable and target, not the release calendar's days or the outcome's own vintages.
- **Forecast rounds** carry their own record (data end, judgement, notes, conditions) and a provenance: the
  forecast's own when it has one (a model `Solution`'s), otherwise the data the forecast started from (vintages, the
  rows up to the data end, a fingerprint). A VAR's or an equation's forecast is a dataset without the model's
  provenance, so a report built only from its round has the data's appendix, not the estimation's (sample, method):
  add the fitted model to the report as well (Lab 3 does). A round read back from a `ForecastStore` records only
  the store's record (where it was kept, when it was made, the data end).
- **Forecasting** (chapter by chapter in the [forecasting course pack](../examples/forecasting/README.md)) follows
  Elliott and Timmermann's chapters on evaluation, combination, model averaging, asymmetric losses, binary forecasts,
  exponential smoothing and conditional forecasts, with these limits:
  - backtests of Logit and Probit probability forecasts use the regressors' values in each target period (lag them
    for genuine forecasts; no forecasts of the regressors), and their calibration is by equal-width bins only;
  - dynamic forecasts from plain regressions that are not linear in the target's lags (`dlog(c) ~ dlog(c)[-1]`) have
    simulated standard errors, and backtests score their density as a normal with them, not from the draws;
  - Bayesian model averaging takes up to 15 candidates, with the g-prior only;
  - conditional forecasts with ranges ("between 3 and 4%") draw from the truncated distribution by Gibbs sampling
    with a fixed number of sweeps per chain (100), with no convergence diagnostics; very tight, strongly correlated
    ranges over many periods mix slowly. Ranges are hard bounds: no density conditions (a condition given as a whole
    distribution, as in Andersson, Palmqvist and Waggoner 2010). VARs, Bayesian VARs and first-order model plans only
    (model plans keep variables within ranges deterministically, with the smallest shocks, not by drawing);
  - structural scenarios (`shocks=`) from a Bayesian VAR identified by sign restrictions are not available, and a
    classical VAR's use the median-target impact matrix only (no draws across the identified set); when the shocks
    named cannot meet the conditions the forecast is refused rather than met in a least-squares sense;
  - `update_posterior=True` (Waggoner and Zha's Gibbs sampler, the posterior updated by the conditions) keeps the
    prior's hyperparameters fixed at the fitted values, and needs every shock free to move;
  - realized-volatility (HAR) and multivariate GARCH models (chapter 13) are in the finance plugin
    (`pymetrix-finance`), not the core package.
- **Reverse stress tests** (`reverse_stress`, issue #32) search locally (SLSQP from several starts) for the least
  severe shocks reaching a target: no global optimiser, no probability of the scenario (a severity ranks scenarios
  only), one scalar outcome (several targets at once are not taken), and no adapters to pymetrix's own scenario
  objects yet: an at-risk model's or a structural model's scenario is wrapped in a function by hand. A function
  argument cannot be encoded, so in a session the step is recorded as its code (which replays) rather than as a
  call. `iterate_feedback` is a damped fixed-point iteration with no acceleration (Anderson, Newton) and one damping
  for every element of the state. There is no dialog for either.
- **Tail model evaluation on a panel** (`evaluate_tail_models`, issue #33) scores one quantile's loss only (no CRPS
  or log score of the at-risk distributions), takes fixed publication lags but not real-time vintages, has no
  correction for comparing several models (its "improves" is a screen, not a test controlling the error rate; no
  model confidence set), and has no dialog. Its benchmark (docs/design/tail-model-benchmark.md) is on simulated
  panels; a run on a real cross-country panel is still to come.
  - **The baseline for joint-tail and pooling comparisons** is `evaluate_tail_models`. It scores each model against
    the historical quantile on the same matched (country, origin, horizon) cells, with a moving-block bootstrap of
    origins. Comparisons it does not support follow.
  - **Joint tails.**
    - `TailModelEvaluation.joint()` counts how often at least k countries breached their own forecast quantile at
      the same origin, against the binomial frequency independent breaches would give. It does not score a joint
      forecast, so it cannot rank models by how well they forecast joint breaches.
    - There is no joint loss, no multivariate quantile or copula model of the countries' tails, and no test that
      the excess of joint breaches differs between models. Only the joint breach counts of each model can be put
      side by side.
    - `joint_tail_frequencies` describes simulated draws of several variables: breach frequencies against
      independence, with binomial standard errors. It is not a held-out evaluation, and it does not assign a
      probability to a scenario made of marginal percentiles.
  - **Pooling.**
    - The pooled models share their slopes across countries.
    - `penalties` shrinks only the country fixed effects, towards a common intercept by an L1 penalty, on a grid the
      caller chooses. The grid is not chosen by cross-validation, and the slopes are not shrunk, so there is no
      partial pooling of slopes, no hierarchical or Bayesian pooling, and no pooling by region or group of
      countries.
    - `pooling()` lists the losses along that grid for comparison. It does not test between penalties, and it says
      nothing about pooling the joint tails.
  - **Ranking several models.** Comparing more than two models, at several levels together, or at several horizons
    jointly has no multiple-comparison control: each model is compared with the reference, one level and horizon
    at a time.
  - **Adoption.** Which model to adopt stays the caller's decision. `decision()` is a screening rule on one sample.

## Inference and model selection

- **General-to-specific selection and indicator saturation:** GETS works on linear-form least-squares equations of a
  single time series (no IV, panels, weights, fe(), C() or seasonal() terms, ARMA errors or GARCH variances, which R's
  gets models through its variance equation); the search runs once from the GUM (no second round from the terminal
  models' union, as Autometrics does: the union is reported only), with no pre-search lag reduction, no "tiny" or
  "liberal" presets and no automatic choice of the diagnostics' lags. Indicator saturation has impulse and step
  indicators only (no multiplicative (MIS), trend (TIS) or designed break-function indicators, no ultra-saturation),
  equal-sized blocks within each kind (no adaptive block sizes or cross-kind blocks), no test of the retained
  indicators' significance as a whole (the Jiao-Pretis outlier distortion test), no bias correction of the
  coefficients after selection and no standard errors of the break dates; the impulse and step candidates collinear
  with each other are dropped in order (impulses first) before the final search. Not compared with published
  results of R's gets.
- **Specification sensitivity:** `specification_grid` takes equations linear in their coefficients, least-squares
  VARs (not Bayesian, panel or other VAR types), VECMs and local projections (not smooth ones; a state-dependent one
  only with a function of the fit as the quantity, since it has two responses);
  an equation's lags are its dependent variable's, with no lags of the regressors as a dimension (vary the controls
  instead) and lags chosen by `select_lags` on the lagged dependent variable only. Intervals are normal (estimate ±
  z se) wherever the fit gives a standard error, a VAR's or VECM's response only with bootstrap draws (percentile
  bands, no standard error); a VAR's or VECM's long-run response has no interval. There is no specification-curve
  inference (Simonsohn et al.'s permutation test of the curve under the null), no weighting of specifications (by
  information criteria or posterior probabilities, as model averaging would), no other diagnostics than
  Breusch-Godfrey, the portmanteau test and a VAR's stability, and no guard against information criteria compared
  across samples or dependent variables (the notes warn). The dialog takes Cholesky orderings, not sign restrictions
  or other identification objects (code takes them), and one quantity at a time.

## Bootstrap and simulation

- **The random generator** (`set_random_generator`) chooses among NumPy's bit generators (PCG64, MT19937, Philox,
  SFC64); none reproduces MATLAB's, Dynare's or Stata's draws, even MT19937 with the same seed (seeding and the
  normal transform differ). Paths through a library's `np.random.RandomState` (`arch` bootstraps, statsmodels'
  Markov-switching starts, scikit-learn's `random_state`) stay Mersenne Twister whatever is chosen; the provenance
  of a scikit-learn learner still names the chosen generator, which covers pymetrix's own draws (the bagging
  bootstrap) only. Steps of a project made before the setting existed replay with PCG64, as they were made.
- **Bootstrap bands** (`bootstrap=Bootstrap(...)`, [design note](design/bootstrap.md)) are for least-squares and
  restricted VARs (`irf`, `girf`, `fevd`, `historical_decomposition`), VECMs (`irf` only: a VECM's variance and
  historical decompositions have no bands), local projections (`fit(..., bootstrap=)`) and single equations
  (`fit.bootstrap(...)`), panel VARs (`irf` and `historical_decomposition`: `"pairs"` only, whole entities resampled,
  and only with as many instrument lags as lags, since the bootstrap rebuilds each entity from the rows the fit kept)
  and a VAR's `conditional_forecast` (one conditioned path per re-estimated VAR; percentile intervals). MS-VARs (still
  drawn from the estimates' asymptotic distribution), proxy SVARs (their own moving-block bootstrap) and Bayesian VARs
  (bands from the posterior) do not take it; nor does a single equation's `forecast`, whose `errors="bootstrap"` is
  the residual bootstrap of the shocks in its simulation, with the coefficients drawn from their normal approximation
  (see the bootstrap design note, section 9). A local projection's bootstrap is fixed-design
  (no recursive design from a VAR, as Montiel Olea and Plagborg-Møller's), for a single time series without
  instruments (no panels, no LP-IV); an equation's is for linear OLS without weights, restrictions, absorbed `fe()` or
  clustered errors (no cluster or wild-cluster bootstrap). Studentized intervals are for those regressions only (a VAR's responses would need a
  bootstrap inside each draw), and there are no joint (sup-t) bands. In a Monte Carlo on an AR(1) (T = 150) a local
  projection's 90% percentile bands cover 0.85 (wild) and 0.86 (blocks of residuals), but blocks of the data's periods
  (pairs) only 0.80: prefer wild or block there. Kilian's correction adjusts the lag coefficients, not the intercepts, and the
  point estimate stays the least-squares one. Monte Carlo coverage of 90% percentile bands on a small VAR (T = 100) is
  about 84%, the usual shortfall of percentile intervals in short samples.

## Machine learning

- **Shrinkage and machine learning** need scikit-learn (`[ml]`); learners give no standard errors beyond one step
  ahead for dynamic forecasts that feed on themselves (LightGBM and XGBoost included: no early stopping, no
  categorical features). The settings search (`tune_learner`) is a full grid (no random or Bayesian search, no
  nested cross-validation to correct the chosen error's optimism; tuning inside the learner race, `tune=`, re-runs it
  at every origin); its block bootstrap (`cv="block_bootstrap"`) is for regression learners only, not penalised
  regressions, takes its block length as given, the cube root of n, or Politis and White's rule (`block="auto"`,
  rounded as `np::b.star` does; `block="imfnow"` also keeps it between 4 and n/4, as IMFNow does), and
  scores periods next to the training blocks, so it is optimistic with persistent errors; IMFNow's held-out blocks
  (`cv="block_holdout"`) keep training blocks off the scored periods, though not off later ones.
- **The learner race** (`learner_race`) scores pseudo-real-time backtests of one equation (no vintages: `backtest`
  with `vintages` one learner at a time), ranks at one horizon (by RMSE, or the mean CRPS or log score of the forecast
  densities with `score=`). Its near-tie rule treats the squared errors, or the scores, as independent. A penalised
  regression in a race tuned by blocks is searched on expanding windows (the provenance's `tuned by` says so).
  Tuning inside the race (`tune=`) multiplies its cost by the grid's size at every origin (`retune_every` and `workers`
  cut it); the record judges the tuned learner honestly, but the search's own chosen errors (`race.tuning`) are
  optimistic as in `tune_learner`. `workers` parallelises the searches only, not the learners' backtests.
  A forecasting model in the race (`SARIMA`, exponential smoothing, the theta method) must forecast the equation's
  left-hand side as written (derive a transformed outcome first), is never tuned, and its `predict` column holds
  in-sample one-step predictions only (none for the theta method). The dialog offers the AR(1) only.
- **Missing learners.** No Cubist, and partial least squares (`PLS`) is plain, not sparse. Cubist is GPL-3 and could
  only be a separate plugin, not scheduled; sparse PLS has no library chosen
  ([design note](design/pls-bart-cubist.md)). `PLS` gives no standard errors for its coefficients.
- **BART** (`[bart]`, experimental, not in `[all]`): its posterior intervals (`uncertainty="simulation"`) use an
  error variance estimated in sample, with nothing for breaks or misspecification, so they may be too narrow out of
  sample (check a backtest's PITs); they are opt-in, the default staying the cross-validated RMSE. Paths that feed on their own lags are simulated one path at a time (seconds per origin with
  hundreds of draws). It has no heteroskedastic or categorical-outcome variants, and its chains run on one thread.
- **Classifiers** (`RandomForestClassifier` and the rest) are time-series only, like the learners: no k-fold
  cross-validation for cross-sections or panels; no SHAP values, conformal sets, dynamic forecasts or backtests of
  a classifier yet; probabilities are not recalibrated after the fit (the support vector classifier's Platt curve
  aside); and a cross-validation window whose training periods hold one class is skipped rather than scored.
- **Conformal intervals** are for static (one-step) predictions: none for dynamic multi-step forecasts, whose errors
  compound; the calibration periods are the end of the sample (no cross-conformal, jackknife+ or CV+;
  `method="expanding"` refits once per calibration period on the periods before it, but keeps settings fixed in the
  method, such as those `tune_learner` chose on the whole sample, and its pool of scores does not grow as the span's
  outcomes arrive); split
  conformal's guarantee needs exchangeability, which time series rarely have, and adaptive conformal inference
  (`method="aci"`) guarantees coverage only on average over time, with the model fixed after the training periods
  (not refitted as outcomes arrive); a fit made with `where=` is estimated again on its span alone.
- **SHAP values** are for `FittedLearner`s (not shrinkage or least squares, whose contribution of x is
  b (x - mean x)); TreeSHAP is the path-dependent kind only (no interventional TreeSHAP with a background), and no
  interaction values or dependence plots.

## Models: solution and estimation

- **Supplied innovations** (`Model.solve(..., innovations=paths)`, issue #24) work for backward-looking models and
  first-order solutions of one time series. Known-date regimes (`regimes=`), perfect foresight
  (`solver=PerfectForesight()`) and models solved per entity (`Model(..., over=...)`, links included) refuse them,
  each with its own message; draw the shocks there instead (`draws=`, `shock_sd=`).
  Scenario selection and release stay with the client: pymetrix replays supplied innovations across models and keeps
  draw IDs, status and weights, but does not choose which scenario each model runs or publish paired results
  (examples/joint_innovations.py).
- **A calibrated QPM (or any template) in dialogs, and the QPM template** (found building the QPM demo, December
  2026):
  - Model → Analysis → Forecast from estimated model… takes an estimated model only, and Model → Solution → Solve model… refuses a
    rational-expectations solution. A wholly calibrated template therefore has no dialog that forecasts it from its
    filtered state, or with draws for a fan; in code, `template.solve().solve(filtered, span)`. The demo estimates the
    four main shock sizes so that it has an estimated model.
  - Model → Scenarios → Compare scenarios… solves Scenario objects made in code, or compares solutions already made. The demo
    makes each scenario with Forecast from estimated model… and compares the solutions.
  - The sources of a template's values (`Template.with_sources`) are not carried to the estimated model's Parameters
    view.
  - Estimating a shock size that sits on a flat ridge (the QPM's unemployment-gap shock on Canada's data) can leave
    L-BFGS-B without a success flag; the estimator then polishes with Nelder-Mead for up to ten times Max
    iterations. When only shock sizes (or measurement errors) are estimated, each evaluation now reuses the solved
    model, so that takes seconds; with structural parameters free, each evaluation solves the model again and it
    can take minutes. A difference in the data's last decimal places can tip it either way. The demo estimates
    four shock sizes and keeps the template's for the rest.
  - The QPM template has no energy or oil block: an oil-price scenario can only be a cost-push shock to headline
    inflation (`e_pi`), and headline CPI inflation, energy included, makes the estimated inflation shock large. The
    QPM demo's NAIRU anchor (`u_ss`) is Canada's 2000-2019 average unemployment rate, an assumption: the Bank of
    Canada publishes no level for the NAIRU.
  - A fan chart's probabilities are each quarter's own: the chance that inflation stays inside a range over several
    quarters needs the joint paths (a stochastic simulation's draws), which Fan chart… does not compute.
- **Heterogeneous-agent models** (`pymetrix-ha`, phases 1 and 2 of docs/design/heterogeneous-agents.md). The dialog
  (Model → Heterogeneous-agent model…) offers the three examples only: a model of the user's own blocks is code, and
  is not saved and replayed in a project. A step cannot be cancelled while the library solves, and reports no
  progress from inside it. The DAG is not drawn. Not yet built:
  - moments, simulation and variance decompositions from the MA representation (deferred from phase 2);
  - distributional responses along a nonlinear transition (they are first order), and the intertemporal MPCs;
  - estimation: the likelihood, missing data, `mcmc`, recovery checks (phase 3);
  - model text for the aggregate equations, and transitions on dated data as scenarios (phase 4).
  Responses are first order in aggregate shocks; transitions are nonlinear but perfect foresight. There is no
  aggregate risk beyond first order, no occasionally binding aggregate constraint, and no estimation of household
  parameters by MCMC. Continuous-time and life-cycle models are not covered. The representative-agent check against
  the Kalman likelihood waits for phase 3. The HANK
  notebooks' own grids take a minute (the two-asset model's Jacobians several seconds each); their checks run only
  with `PYMETRIX_HA_NOTEBOOKS=1`.
- **Stochastic simulation** draws equation errors (and optionally coefficients) for backward-looking models, and
  shocks for first-order solutions; not yet: nonlinear models with expectations (perfect foresight is one path),
  or targets with first-order draws.
- **Trending models:** steady states with growth use additive trends; variables in levels growing by a factor
  are handled by writing them in logs (`model.in_logs`). Second-order solutions of growing models are not
  available.
- **Fixes and holds in some periods** (`Scenario(partial=...)`): perfect foresight takes partial fixes but not
  partial holds, and solves them with the interpreted stacked system (slower for a large model); optimal control
  takes neither. `Solution.convergence` is the deterministic solution's: a stochastic simulation's draws report only
  how many failed. A period that does not converge still stops the solve (the error carries the table).
- **Solver options** (`convergence=`, `line_search=`, `refresh=`, `Fallback`, `ordering="blocks"`) are for the
  period-by-period solvers. Perfect foresight keeps its own residual test and line search, and the draws of a
  stochastic simulation are solved by Newton with the residual test, whatever the solver (its `tol` and `max_iter`
  only). `ordering="blocks"` is refused with links between entities and with regimes. A recursive equation is solved
  once only when it is linear in its own variable; one that is not (`log(q) = ...`) is iterated on as a block of one.
  With blocks the convergence table's residual is the largest left in the blocks iterated on, not recomputed for
  the equations solved once. The Solve dialog's Fallback is one fixed sequence (damped Gauss-Seidel, then Newton with
  a line search); other sequences are written in code.
  In wall time `ordering="blocks"` is not faster on every model: each equation solved once is a call of its own, so
  on a model of a couple of hundred compiled equations a joint Newton solve takes about as long, though it evaluates
  several times as many equations (`benchmarks/solve_options.py`: on its generated model, 0.19 s against 0.15 s at
  200 equations, 0.69 s against 1.03 s at 600, on one busy machine).
- **Solve timing** (`Solution.convergence.attrs["seconds"]`) is recorded by the period-by-period solvers only, not by
  perfect foresight or a first-order solution, nor for each draw of a stochastic simulation. It is metadata of the
  table: a `.pymxr` file keeps the table without it, and table operations that drop pandas attrs drop it.
- **Model solving** handles backward- and forward-looking models (first-order perturbation, Blanchard-Kahn), Dynare
  `.mod` import and IRIS `.model` import (`&x` and `!dtrends` parameters are held at the values read, not
  estimated). This is the youngest part of the package compared with IRIS or Dynare.
  - *Occasionally binding constraints* (OccBin): simulation, the OccBin filter and its smoother iterated on the
    smoothed path, estimation with it, forecasts and posterior forecasts that respect the constraints, targets held
    by anticipated free shocks, and shock decompositions with the regimes held at the smoothed ones, all with
    correlated shocks and known-date regimes too. Moments still use the linear solution. OccBin forecasts hold
    targets only with anticipated shocks, without draws, and with only regimes known in advance (a surprise regime
    would need the targets solved again when it starts).
  - *Regimes with known dates* (`Regime`) need a model without growth trends. A model estimated with regimes has
    moments and variance decompositions one regime at a time (each held for good at its own steady state); its
    identification check uses the moments of every period of the sample through the regimes. Dynare and IRIS model
    files have no place for regimes (pymetrix's model text has).
  - *Second-order solutions* are estimated with the particle filter (bootstrap or guided; maximum likelihood or
    posterior mode with common random numbers, then particle marginal Metropolis-Hastings). The fit's `smoothed`
    comes from the particle smoother (backward simulation in the shocks, `smooth_paths` paths), whose cost grows with
    the square of the sample's length (about `smooth_paths` x `candidates` x T^2/2 particle steps: seconds for 100
    periods, minutes for several hundred) and whose error, at the default 100 paths and 200 candidates a period, is
    about a tenth of a smoothed standard deviation (more where the smoothed distribution has several modes). Not
    built: a forward-backward marginal smoother, smoothed quantiles weighted beyond the paths drawn, an auxiliary
    particle filter, SMC squared (`fit.smc` refuses a particle-filter likelihood, as does NUTS, which needs exact
    gradients). The standard errors come from a Hessian of a noisy likelihood (approximate); the filter needs a
    measurement error for every observed series, starts from the stationary distribution (no diffuse start, no
    growth trends), and runs in one process; forecasts, moments, decompositions and identification of such a fit use
    its first-order solution. Second-order impulse responses shock one shock at a time, not orthogonalised.
  - *Third-order solutions* (`solve(order=3)`) are solved, simulated (pruned or not), and give responses and moments
    by simulation, but are not estimated: `estimate(order=3)` is refused (the particle filter follows second-order
    rules only). Not built: the closed-form variance and autocovariances of the pruned process (Andreasen et al.;
    Dynare has them), orders above three, skewed shocks (the shocks are taken to be symmetric, so `ghsss` is zero),
    growth models (write them in ratios). The solver keeps full, unfolded tensors in the states, shocks and the
    scale of uncertainty, so time and memory grow with the cube of their number or faster: a fraction of a second
    for the growth models in the tests, about 15 seconds for 22 states and 7 shocks (Dynare's k-order solver, with
    folded tensors, is much faster there), too slow for hundreds of states.
- **The diffuse log likelihood's convention** (`diffuse_terms`): `"exclude"` covers the state-space models, unobserved
  components and the Kalman likelihood of linearised models, not the OccBin filter, known-date regimes or the
  particle filter (refused). With correlated measurement errors the native engine (statsmodels absent) uses the
  approximately diffuse filter, which already leaves out its first periods: there the two conventions coincide;
  likewise with `presample` on the native engine. The SARIMA estimator is statsmodels' SARIMAX and keeps its
  likelihood (approximately diffuse, the first `d` periods left out, `"exclude"`'s convention) with no option.
- **Estimation of linearised models**: maximum likelihood, posterior mode, random-walk Metropolis-Hastings,
  sequential Monte Carlo and the No-U-Turn sampler (`mcmc(sampler="nuts")`, chains in parallel processes with
  `workers`), with Iskrev identification checks.
  - *The gradient* of the Kalman-filter likelihood is analytic (`pymetrix.models.kalman_score`: the steady state, the
    solution and the filter differentiated exactly) for the mode search, the Hessian and NUTS, but not with known-date
    regimes, the OccBin filter, a DSGE-VAR's likelihood, diffuse starts (unit roots), balanced-growth models or
    equations that cannot be compiled: there NUTS and the optimiser use central differences (2k + 1 likelihood
    evaluations a gradient, so NUTS is slow on medium and large models). The analytic gradient costs about two log
    posteriors on a small model (the New Keynesian template, 7 parameters) and three to six on Smets and Wouters
    (2007) (36 parameters). Its filter's loops over periods run in Python unless numba is installed (`pip install
    pymetrix[fast]`, which compiles them and the plain likelihood's filter, about ten seconds once on first use):
    about twice as fast on the template, a fifth faster for the gradient and twice for the log posterior on Smets and
    Wouters, where the batched products over 230 variance states, the solution's derivative and building the model
    remain. Not done: the Chandrasekhar recursions (no gain measured here). Not built: second derivatives (the
    Hessian is a difference of gradients).
  - *NUTS* has no Riemannian (position-dependent) metric, so funnels and posteriors whose scale changes across the
    support still cost divergences or deep trees; Smets and Wouters still mixes slowly in a few parameters, and its
    dense metric, estimated from the last warmup window's 200 draws, is noisy. Not built: slice sampling. Its
    measured speed against Metropolis-Hastings is in [validation](validation.md#nuts-against-metropolis-hastings).
  - Forecasts from a posterior draw measurement errors only when asked (`measurement_errors=True`, off by default so
    earlier results stay as they were), and not with OccBin.
  - *DSGE-VAR(lambda)* (`dsge_var`): stationary observables only (no unit roots, no cointegration or trends in the
    prior), a constant as the only deterministic term, no exogenous variables, complete data (missing values only at
    the ends of the sample); lambda-hat's marginal data density is the Laplace approximation at each lambda's mode (not
    a Metropolis-Hastings run per lambda, as DSSW 2007 report); the model's rotation needs as many shocks as
    observables; variance decompositions only at the posterior mean given the mode (no bands); no sequential Monte
    Carlo, no conditional forecasts, no historical decompositions for it; not compared with Dynare's `dsge_var` output
    (none is recorded in the tests). Dynare's `dsge_var` option is used by `DynareModel.dsge_var()`, not by
    `estimate()`.
- **Global sensitivity analysis** covers the prior stability mapping only (determinacy classes and Smirnov tests),
  from random draws, not Dynare's Sobol sequence (Dynare's own draws are classified as Dynare classifies them: see the
  validation page). Not done:
  Morris elementary effects, the reduced-form and RMSE mappings (`redform`, `rmse`), the posterior stability mapping,
  the correlation analysis of the parameters within each class, and Dynare's `prior_range` and `lik_only` options.
- **Model files and other syntaxes.** Dynare files: `prior_trunc` bounds the parameters only when the file gives it
  (Dynare's default, 1e-10, is not applied); a shifted `inv_gamma2_pdf` keeps the mean given, where Dynare 6.0 takes
  its scale from the mean before the shift (see the help on Dynare files); `weibull_pdf` is not read; correlations of
  measurement errors are not written back by `export_model`, and the particle filter refuses them; `@#line` is
  accepted but messages keep the model file's lines. IRIS's correlations of measurement shocks are not read.
  `inspect_model_file` (issue #30) reports what a file declares and its diagnostics; not yet: lines inside text a
  Dynare macro or an IRIS `!for` loop generated are those of the directive (or the name's first appearance); its
  diagnostics are its own rows, not yet the `code` and `details` of model errors that issue #22 plans; there is no
  dialog; and it reports what pymetrix's readers take, not every construct of IRIS's or Dynare's own
  preprocessors (an IRIS `!import`, Dynare's `model_replace`, are listed as unknown or not run). Writing models in other
  syntaxes (`export_model`): Dynare's estimation blocks and commands, comments and IRIS's loops do not carry across,
  estimated equations must have named coefficients, IRIS models cannot have deterministic exogenous variables, and
  measurement transforms are written only in pymetrix's syntax (reported series in pymetrix's and IRIS's). The model
  editor reads pymetrix's syntax, Dynare's, IRIS's and EViews's; not TROLL's.
- **EViews's syntax** is a subset, confirmed against Brillet's *Structural Econometric Modelling* (EViews) and the
  FRB/US packages, without EViews itself (the book's programs are copyright and not in the repository, so those tests
  run only with `PYMETRIX_BRILLET` set to a folder with one's own copies; CI does not run them): EViews's programming
  language (loops, `if`, `!`/`%` variables, `{%s}` substitution, subroutines), moving variances and standard
  deviations, `and`/`or`, `@elem` at a date without its frequency, `@pchy`-like functions when the frequency is not
  known, `-a^b` and `a^b^c`, estimation methods other than least squares (and ARMA terms in specifications), `@add(v)`
  where the variable is not alone on the left, and add factors or innovations on equations fitted from data are
  refused at their place. Linked equations are read only with their specification in the same text. A state-space
  object maps to `StateSpace` only without regressions in its signals (data with estimated coefficients), covariances
  of errors, or variances other than a coefficient squared or a number; FRB/US's supply-side `estimation_code.prg`
  reads only in part for those reasons. EViews's own estimates and solves are not run or compared against: the checks
  are against pymetrix's own equations and the FRB/US package's Python versions and baseline.
- **The FRB/US worked example** runs the Fed's example1.prg to example4.prg, the federal-purchases ping and
  policy-rule switches. The zero bound and thresholds (example3.prg) are solved under VAR expectations only, as the
  program does; with model-consistent expectations the `max` would be a kink in the stacked system, which is not
  tried. The thresholds' logistic switches are smooth (slope 25), so the switch leaks slightly before a threshold is
  crossed (0.003 the quarter before, in example3.prg). Stochastic simulations (stochsim.prg) and optimal control
  (ocpolicy.prg) run under VAR expectations only: `optimal_control` takes backward-looking models (its derivatives
  come from the period-by-period Jacobians, not the stacked perfect-foresight system), imposes no bounds (the
  program's zero-lower-bound penalty is left out; add a penalty variable to the loss if needed), and has no
  time-consistent (`opttc`) variant; stochastic simulation of a model with leads needs its first-order solution. It
  does not cover the Fed's MCE algorithms themselves (quasi-Newton, the `terminal` option for permanent shocks).
  Model-consistent simulations take their terminal values from LONGBASE (or a terminal rule): permanent shocks need
  terminal values chosen by the user. The FRB/US packages are not in the repository, so those checks run only where
  `PYMETRIX_FRBUS` and `PYMETRIX_FRBUS_DATA` point at them.
- **Simulation plans:** least-norm plans and soft holds are for first-order solutions only; the nonlinear solvers
  hold targets exactly, one free variable per hold.
  - First-order plans know two information timings: anticipated (known from the first period) and unanticipated
    (known in its own period). A shock known from a later date (`unanticipated={"ei": "2025Q3"}`) is refused with
    `unsupported_timing`; split the simulation at that date instead.
  - Anticipated free shocks are solved with every other shock in view, a later surprise included, so the announced
    instrument paths carry that surprise into the periods before it. Make the free shocks unanticipated too to keep
    it out.
  - `free_for` sets when each free shock is free (until the last held period of the variables that use it). The plan
    is still one joint least-norm problem: a shock listed for one variable moves the others too.
- **Models solved per entity** (`Model(..., over="country")`) solve each entity on its own, or jointly through links
  (foreign variables, world aggregates) with weights fixed over time; draws of linked entities are for
  backward-looking models, without coefficient draws or GARCH errors; not yet: time-varying weights, and checks,
  steady states and first-order solutions of the linked model as a whole (they are for one time series).

## Fiscal (plugin)

- **Debt sustainability analysis** (`pymetrix-fiscal`, phase 1 of docs/design/debt-sustainability.md): the
  deterministic DSA only. Not yet built:
  - the LIC DSF module (the 2018 guidance note: composite indicator, thresholds, PVs at 5 per cent, its stress tests
    and mechanical signals), phase 3a, next;
  - the stochastic DSA beyond supplied draws (phase 2): `DSA.simulate` (experimental, #25) runs the identity over
    draws the caller supplies (a `Paths`: a model's simulation, a VAR's, bootstrapped histories), with weighted fan
    quantiles, breach frequencies and a simple annual borrowing limit with a cash buffer. Not yet: drawing the shocks
    itself (normal or bootstrapped from the history), fiscal reaction functions, and feeding unmet financing back
    into debt (the debt path is the identity's, the needs taken as financed: how unmet financing is closed is the
    caller's decision, and `FinancingLimit`'s `buffer` is an opt-in closure). A `DebtStructure` gives maturity
    buckets by currency with repricing dates, and new debt has one maturity and one currency split, both the
    caller's (an issuance strategy by instrument is the client's, not planned here); market rates have no term
    structure (one rate per currency and year), and a stress test's market-rate shock is sized by the effective
    rate's history (the profile holds no market rates). `DSA(..., structure=)` takes it into `project`, `stress` and
    `scenario`; the dialogs do not offer it yet;
  - `DSA.simulate`'s errors and `MODEL_ERROR_CODES`: an unknown assumption or series in `mapping` is `ModelError`
    `unknown_name`, paths short of the projection years `missing_input`. No code fits the rest, which stay as they
    are: a mapping that would revalue foreign debt twice, two interest forms or one series twice
    (`SpecificationError`); paths that are not annual (`DataError`); paths that are not a `Paths`, a financing rule
    of the wrong type, an unknown metric (`SpecificationError`); a limit or threshold missing a year (`DataError`);
    and a debt structure's refusals (buckets' shares, their foreign share against the profile's, maturity or
    repricing years in the history: `DataError`; a mapped input the buckets give, a market rate without a
    structure, a missing foreign market rate, not a `DebtStructure`: `SpecificationError`);
  - the MAC SRDSF's medium-term module (fan chart, DFI, GFI, MTI), phase 3b. Its near-term logit and the fan chart's
    realism adjustment are not planned: they need data only the IMF has.
- **The 2013 MAC DSA's macro-fiscal stress tests** (its Table 3) are not a preset. Their sizes need judgement (the
  planned adjustment, the overvaluation), and their interactions run through new borrowing's rates, which phase 1
  does not model. Build them from `Shock` and `Custom`.
- **Effective interest rates are inputs.** The plugin does not derive them from the terms and maturities of new
  borrowing, and amortisation is an input too (no amortisation schedule from loan-level data). Short-term debt is
  taken as all falling due within the year, in the debt's own currency mix. Annual data only.
- **Data readers.** One documented CSV or Excel layout. There are no readers for debt-office systems' exports
  (Meridian, DMFAS), and no `DSA.to_model()` yet to write the identity into a pymetrix `Model`.
- **The dialogs** take the assumptions from a dataset's projection years or the history's averages. There is no
  editable grid of assumptions and no dialog for a forecast round (`Assumptions.from_round` is code).
- **Cyclically adjusted balances** (`cyclically_adjusted_balance`):
  - no elasticities by item are shipped. The OECD's published estimates (Price, Dang and Guillemette 2014; Price,
    Dang and Botev 2015) could not be checked against the OECD's papers when the method was built (oecd.org could not
    be reached), so `method="oecd"` needs every item's elasticity from you;
  - the Commission's semi-elasticities are those of its 2014 revision (Mourre, Astarita and Princen 2014, Table 4.1),
    as `"ec2014:XX"`. The 2019 update (European Economy Discussion Paper 114) could not be retrieved, so it is not
    included; pass the value you use;
  - the elasticities are constant over time; there is no adjustment for asset prices, commodity prices or the
    composition of demand (the "tax-rich" components), and no unemployment-gap adjustment of spending: unemployment
    spending is adjusted to the output gap, as the other items;
  - the DSA's `Assumptions` do not take a structural primary balance path: project the primary balance from it
    yourself (the headline primary balance is the structural one plus the cyclical part and one-offs);
  - the gap comes from a series, potential output or a univariate trend filter (HP, Hamilton). There is no production
    function or multivariate filter for potential output in the plugin; a QPM's filtered `y_gap` can be passed as a
    series.
- **The debt sustainability demo** (`pymetrix.demo("debt_sustainability")`) uses only the IMF's World Economic Outlook:
  - the WEO has no currency composition of government debt, so the demo treats all of it as local currency. The five
    default countries borrow mostly in their own currency; the revaluation of the rest falls in the history's
    residual, and the Debt Dynamics Tool's exchange rate shock is reported as not evaluated. For a country with much foreign-currency
    debt (`countries=[...]`), add `fx_share` and the exchange rate from another source (the IMF and World Bank's
    Public Sector Debt Statistics, the debt office) before reading its stress tests;
  - the effective interest rate is net interest (primary less overall balance) over gross debt, so it is too low
    where the government earns much on its assets (Japan above all), and the gap falls in the residual;
  - the baseline's other flows are the stock-flow adjustment the WEO's own debt projection implies, so the baseline
    is the WEO's path; the IMF staff's projected flows themselves are not published in the WEO;
  - no amortisation or short-term debt is published in the WEO, so the financing needs are partial (the primary
    deficit, interest and other flows), and every view names them so;
  - the output gap is an HP filter's over 2000-2031, so recent years' gaps and cyclically adjusted balances lean on
    the WEO's GDP projections;
  - the WEO has no one-off measures, so the demo's structural balance is its cyclically adjusted balance; the WEO's
    own structural balance (`ggsb_npgdp`, IMF staff's gaps and one-offs) is in the data to compare;
  - the history ends in 2025 for every country, whichever years the WEO marks as estimates.

## Finance (plugin)

- **Black-Litterman (finance plugin):** views are given as variances (omega) or left to He and Litterman's default;
  no Idzorek percentage confidences, no views on factors or relative views with uncertain weights. The optimal
  weights are the unconstrained mean-variance ones; for constraints give the posterior mean to `optimize_portfolio`.
- **Copulas (finance plugin):** BB1, BB6, BB7, BB8, Tawn's and the rotated copulas are for two series (in a vine, for
  each pair); a vine's pair copulas are the plugin's bivariate families (no nonparametric pair copulas), its standard
  errors are each pair's with its inputs taken as known, and its goodness-of-fit bootstrap refits the parameters but
  does not repeat the selection of structure and families. Time-varying copulas: Patton's recursion for two series,
  the DCC Gaussian and t copula for several (no time-varying vines, no asymmetric DCC copula, no DCC for the
  Archimedean families); Patton's tail recursions are often weakly identified. IFM standard errors ignore the margins'
  estimation (no Godambe sandwich; joint maximum likelihood gives the full ones, without GARCH), and the DCC copula's
  treat Qbar as known; the t copula's correlations come from Kendall's tau and have no standard errors except under
  joint estimation. The goodness-of-fit tests are the Cramer-von Mises one on the empirical copula (parametric or
  multiplier bootstrap; the multiplier not for the t copula, nor with Kendall's tau for more than two series, and
  conservative in small samples: 1.5% rejections at 5% for Gumbel with 200 observations) and, for vines, the
  Rosenblatt-transform ECP2 one (not the Kendall-process, White or Breymann tests); in more than two dimensions the
  Gaussian and t CDFs are by quasi-Monte Carlo (about 1e-5). With `garch=True` the margins' GARCH(1,1) has normal or
  t errors: skewed-t margins are fitted to its standardised residuals afterwards, not estimated with the GARCH, though
  `GARCH(dist="skewt")` itself is available for single equations.

## Text (plugin)

- **Text as data** (`pymetrix-text`, phases 1 and 2 of docs/design/text-plugin.md): corpora, tf-idf and similarity,
  dictionary tone, readability and jargon, conceptual complexity, topic models and the measures as series. Not yet
  built: temporal orientation (the share of sentences about the future and the past, phase 3), embeddings, text
  regression and the PDF reader (phase 4). The rules are for English only.
- **Topic models** are LDA only (no structural or dynamic topic models, no correlated topics), fitted with one worker
  and a fixed seed. Variational fits can stop in a local optimum that merges two topics and splits another: fit with
  two or three seeds and compare them with `fit.match(other)`. A Gibbs fit (tomotopy) repeats exactly on one machine,
  but processors that tomotopy drives with different instruction sets can give different chains; provenance names
  the set. The number of topics is the user's choice: `TopicModel.compare` reports coherence and held-out perplexity,
  and the held-out perplexity takes each held-out document's shares from its own words, so it is optimistic.
  Replaying a topic model refits it: a saved project keeps the fitted topics and shows them without refitting,
  but a step that is run again refits and replaces them; the refit is not compared with the saved topics. The
  shares of documents not in the fit (`transform`) for the Gibbs engine they come from a deterministic fixed
  point at the fitted topics, not from sampling, so they are close to, but not the same as, what tomotopy's own
  inference would give.
- **Conceptual complexity** is checked against values worked by hand and the example corpus's planted jargon, not
  against the working paper's own numbers (no replication files have been published), and is published under a
  neutral name until its authors agree to its being named after them. It needs a jargon list in which each term belongs to
  one topic; the paper's list merges published glossaries, so none is shipped beyond a small example.

## Official statistics (plugin)

- **SDMX output** (`pymetrix_official_stats.sdmx`, the `[sdmx]` extra; Compile → Write SDMX…) needs the office's
  own data structure and code lists as a structure message (it never invents one), takes one code dimension from a
  compiled table with the others fixed (`sdmx_frame`), and checks codes against their code lists, mandatory values,
  numbers, periods against the frequency and duplicate keys, but not content constraints. It writes SDMX-CSV 1.0 and
  2.0 and SDMX-ML 2.1 and 3.0 (not SDMX-JSON), to a file, with no upload to a registry. The dialog writes one table
  with the same fixed values and attributes for every observation (no observation status or per-code attributes);
  for those, build the long table in Python and call `validate` and `write_sdmx`. Core pymetrix reads SDMX and
  writes none.

## Mixed-frequency estimation (plugin)

- **pymetrix-mixedfreq is experimental and unpublished:** it is in the repository only (`pip install -e
  packages/pymetrix-mixedfreq`), not on PyPI and not in `[all]`. `MixedFrequencyRegression` takes lags 0 to 2 and
  white or AR(1) errors; whether annual data identify quarterly dynamics depends on the data, which
  `identification()` reports, and inference on an ECM's adjustment speed from annual data is not established in
  general. `MultiCountryBVAR` is a reduced form only (no identification or impulse responses), with every country at
  one frequency. The models are linear and Gaussian.

## Reports and figures

- **Reports** write Word, Excel, HTML and Markdown, but not PowerPoint or PDF. Charts are
  images. There are five built-in themes and four templates (plugins add their own); custom templates are a list of view
  titles written in code, and there is no template editor or institutional branding (logos, fonts
  shipped with the report).
- **The numbers behind the charts** (`plot_data`, [chart data](chart-data.md)) cover the principal charts listed on
  that page; another chart's numbers come from `Figure.data()` of the figure it draws, with less labelling. A chart
  saved in a `.pymxr` file is the one drawn with no options, so options are refused on a loaded result.

## App and dialogs

- **Calculation:** steps run one at a time; within a step, only some calculations use other processes (`workers=`:
  parameter sweeps and scenario lists, specification grids, bootstrap draws, nowcast backtests, Monte Carlo
  experiments, stochastic simulation and MCMC chains). Typed code that writes reports cannot be checked for
  out-of-date inputs.
- **Provenance:** a rolling fit's data fingerprint is left blank (no one window holds every row); a recursive fit's is
  its last window's. A solution's and a steady state's is worked out when first asked for, not stored. Impulse
  responses and variance decompositions without bands have none, and a collection of results (`Results`) has none of
  its own (each member has its own).
- **Saving a single result** (`save_result`, File → Save result…) keeps its views, summary and provenance, not the
  live object: a saved result cannot be forecast from or estimated again (its project can). Its call is kept only for a
  result a session step made (a dialog, or typed code recorded as calls): a result made in a plain script, or by
  typed code kept as code, has none unless one is given (`save_result(..., call=...)`). The call names the datasets
  it read; it does not carry them, so making the result again needs the same data.
- **Programs that read and write projects** use a public interface that is provisional before 1.0 (`Call`,
  `make_call`, the codec's `encode` and `decode`, `Session.attachments`): no stability policy has been decided, so
  its names and details may change before 1.0 (saved projects keep opening, through their migrations).
- **Deferred steps** (`Session.add(cmd, deferred=True)`) keep the objects they read, as at their place, until
  computed, so a replaced dataset or model stays in memory while a step that uses it is pending. Computing one puts
  its result in the workspace under its name even when a later step has made that name since. A project saved by
  0.1.0a16 or earlier whose deferred step uses a step marked dead runs that step again on opening: the result's name
  is looked for as a word in the deferred step's saved fields (its code, for typed code), so a dead step whose name
  merely appears there is run again too.
- **The commit in provenance** (`provenance.build`) is read from git when pymetrix runs from a checkout of its source;
  an installed package records its version only (wheels do not carry their commit), and plugins record their
  versions only. `dirty` covers tracked files under the package folder, not files git does not track.
- **Trust:** a project's typed code runs only once you trust it. Trust can be withdrawn in code
  (`pymetrix.trust.forget`), but the app has no list of trusted projects to review, and projects are not signed.
- **Little hands-on use.** The app is tested automatically without a screen on Windows, macOS and Linux, but has had
  little hands-on use beyond the developer's own, mostly on Windows. Dialogs on the main demo path (load data,
  estimate, test, model, forecast, report, project) are the most used; others work but have had less polish.
- **On a Mac:** dialogs' fields have no Alt (Option) access keys, as in every Mac app (Qt turns them off there by
  design): Tab moves between the fields, and Space opens or folds the Advanced settings header once Tab reaches it.
  With macOS's Keyboard navigation off (System Settings → Keyboard), Tab stops only at text boxes and lists, not at
  pop-up menus, check boxes or that header; turn it on to reach every control from the keyboard. Message boxes have no
  title on a Mac, so where the title says what failed it is the first line of the text instead. The help topics,
  written for every platform, say Ctrl for keys that are ⌘ on a Mac (the app's tooltips and Help → Keyboard shortcuts
  give the Mac's keys). NumPy and SciPy use Apple's Accelerate there, which takes no thread count: pymetrix's
  limit (`set_blas_threads`) makes it single-threaded for a limit of one, and leaves it to choose for more. That
  switch arrived in macOS 15; before it, the limit does nothing on Accelerate.
- Pivot tables are commands, not an interactive drag-and-drop grid.
- **Exercise packs** (provisional): a check compares one value (a number within a tolerance, a string, true or
  false); there are no checks of a whole table, a range, a sign alone, or "any of", and none that depend on another
  check. The Exercise panel does not tick steps as the history changes (press Check), remembers no progress
  between sessions, and has no Run button for a step's code (Copy it into the Immediate window). The app runs nothing
  in a pack, so `solution.py` is only exercised by `pymetrix-exercises check`. A plugin's pack must be a folder on
  disk (not inside a zipped install). A pack's CSV files need a `[data.<name>]` table naming their time or entity
  column. A step's code that reads a pack's file (`PACK_DIR`) runs as written only from the CLI: the Immediate window
  has no `PACK_DIR`. Models are imported by the user (Import…), never on start; EViews programs and FRB/US XML are
  not among a pack's model files. Packs are not translated, and the exercise folder's number orders exercises only within a pack.
- **How do I… task pages:** twenty-five are written (`docs/how-do-i/README.md` lists them). Results windows' Next ▸ menus and the dialogs' help pages link to them. The connector page's code is tested against
  recorded responses only, not the providers themselves; the EViews translation page cannot show its bundle route
  running (the export program is untested in EViews), and its code runs only where `pymetrix-eviews` is installed.
- **Light and dark.** The front window's accent title bar is checked automatically with the Fusion and Windows styles only; on the
  windowsvista and windows11 styles (Windows' own) it is painted the same way but has been looked at by hand less.
  Status colours and muted text are picked when a widget is made, so switching the system between light and dark
  while the app runs leaves them as they were until the window is reopened (the title bars follow at once).
  Charts under a dark palette turn neutral dark greys light, including a dark grey a user chose for a line or note;
  the saved file keeps the colour chosen. A chart already open keeps its colours when the system switches between
  light and dark until it is drawn again.

## Programs, plugins and translators

- **EViews workfiles (.wf1) and EViews databases are not read**: save the series as Excel or CSV and load those
  (the Coming from EViews help page says so). The `pymetrix-eviews` plugin reads a *bundle* that its export program
  writes from EViews, but that program has never been run in EViews (the project has no licence; every point to
  check is marked `(verify)` in it), so it is experimental and CSV or Excel stays the supported way in. Its reader
  does not read: semi-annual, multi-year, intraday, bimonthly, fortnightly and ten-day pages with a time axis
  (pandas has no such periods: they read as undated, `undated=True`); value maps as value labels (pymetrix has
  none: the map is kept in `Variable.extra["value_map"]` and the codes stay as data); groups whose members are
  expressions, and samples with conditions or several pairs of ends (kept as text in `meta.extra["eviews"]`); and a
  project made with File → Import EViews workfile… reopens only with the plugin installed (Save the data as Parquet frees the
  script, not the project). It refits only least-squares equations without options against EViews's estimates.
  Running EViews through COM is not built yet. Nor are IRIS databanks saved as .mat files; one saved as CSV loads
  once the rows of classes and units under the names are left out (`skiprows=[1, 2]`), which Load data cannot do.
- **EViews programs are translated for data work, estimation, tests, models and control flow (phases 1 to 3)** by
  `pymetrix-eviews` (`translate_program`). Left out, each line with its reason in the report: in control flow,
  subroutine parameters that are objects (`series s`, `group g`: string and scalar ones are translated),
  a `local` subroutine's data and estimation lines, names with `$` in them (`_$_x`, as the FRB/US MCE library uses),
  a group's i-th series in an expression (`g(i)`), names made from an expression in braces (`{!i+1}`), pages and
  models made or changed inside a loop, an `if` block or a subroutine, `for` over several string variables at once,
  `@log`/`@exp` of a value known only as the program runs, `@wlookup` of other object types than series, `@equaloption`
  and the other program functions not listed in the guide; a subroutine's body is translated once, at its first
  `call`, on the page selected then; after a name made as the program runs, which series a page has is no longer
  checked; a number in a made name is written as Python writes it (`2.0` for a division's result, where EViews
  writes `2`); a `while` loop in steps mode stops after `while_cap` passes; dates known only when the program runs
  are passed to `Sample` as written (quarterly and annual EViews dates read, monthly ones do not); objects the
  program uses but does not make (a model an add-in reads, a database's series) are given with `objects=` and the
  bundle (the app's dialog has no field for `objects=`: translate in code for that); the translation panel's Run as
  steps runs every step of the program, from the first, into the open session (no choosing a range of lines); graphs,
  tables, spools,
  display and settings, EViews databases (`fetch`, `store`, `dbopen`), add-ins and user commands, external
  programs. Within data work: `read` and `import` (use `Dataset.read`), `copy` between pages (`to_freq`), page
  operations (`pagestruct`, `pagedelete`...), alpha series, weekly, daily, undated and semi-annual new pages,
  samples of several pairs of dates, conditions with lags or functions other than log, exp, abs and sqrt, groups of
  expressions, `rename` and `delete` with patterns, element assignment in matrices and tables, `label(r)` remarks,
  the expression functions listed at the end of this entry, sample statistics inside
  a larger expression (give a scalar the statistic first), objects' data members inside a series expression
  (`eq.@coefs(2)` is translated as a scalar's value) and string, date and matrix functions (`@str`, `@val`,
  `@word`, `@datestr`, `@rows`...); `@datestr` without a format. Within estimation: `stepls`, `breakls` (`bai_perron`), `threshold`
  (`ThresholdAR`), `switchreg` (`MarkovSwitching`), `glm` and `nls` options; `testadd` after an estimator other than least squares, or after the page or sample
  changed; `censored`'s extreme-value (`d=x`) and logistic errors (no
  such censored family; `binary` and `ordered` with `d=x` are `CLogLog` and `OrderedCLogLog`) and its limits given as series; `count`'s other
  distributions; seasonal ARMA terms (`sar`, `sma`), ARMA ranges, `pdl` and `@expand`; weights (`w=`) and every
  other option not mapped (the line is left out naming it); VAR lags other than one range from 1, VEC cases e and
  exogenous variables; systems estimated by `ls`; `c(i)` inside a series expression; a VAR's forecast (EViews
  makes a model of it); `hettest` with its own regressors, `chow` with several dates. Within models: `merge` of an
  equation not estimated by least squares, or with ARMA terms; add factors on some equations only (`@all` is
  translated), `addinit` other than `v=n`; `solveopt`'s stochastic, static and fitted solutions (`s=`, `d=`), and
  its other options listed in a note, not mapped (`g=`, `z=`...); the Actuals scenario; `makegroup`. Translated
  with a note, to check against EViews: White is HC1; the HAC bandwidth; the ARMA estimator (exact ML here, by
  version in EViews); GARCH's presample variance; GMM's weighting iterations; quantile regression's standard
  errors; `heckit` by ML; ARDL's lag search; information criteria per observation; the default solver (Newton
  here); add factors used in every scenario; the alias series outside the solved span holding the data. A declared
  scalar starts as NA and `x.label` without an option sets the description; both are marked to verify. In the app,
  the plugin's Translate EViews program dialog and translation panel (see the entry above).
  EViews expression functions pymetrix's expressions lack (the audit of phase 1): `@date` (each observation's
  date number: use `@year`, `@quarter`, `@month`, `@day`), `@trend`, `@seas` and `@elem` in data work
  (`eviews_series` makes them for a model), `@obssmpl` inside a series' formula (it is translated as a scalar's
  value), `@strdate` (an alpha series), and the by-group statistics grouped by an expression (`@sumsby(x, g(-1))`:
  make the group series first). The translator leaves a line that uses one out, naming it. Translated with a
  difference: `@cumsum` and the by-group statistics are computed over all the page's rows (EViews: the current
  sample; the report says so under a `smpl`); `@obsnum` counts within each cross-section (EViews's counts a panel's
  rows straight through); random draws are pymetrix's own, seeded from `rndseed`, never EViews's numbers, and inside a
  loop every pass draws the same ones. In pymetrix's own formulas, the calendar functions and random draws cannot be
  lagged or differenced (`d(year())`): make them a series first.
- **R scripts are translated for phase 1 only** by `pymetrix-r` (`translate_r`; docs/design/r-translator.md), in
  code and from the command line: there is no "Translate R script" dialog or R translation panel yet (section
  8 of the note), and no validation workflow that runs R (`r-reference.yml`, R's recorded numbers, the parser
  compared token by token with R's `getParseData`): the numbers are checked against statsmodels and R's formulas
  written out. Left out, each line with its reason in the report:
  - control flow, functions, `source()`, `<<-`, `assign`/`get` and names made as the script runs (phase 3);
  - joins (`left_join`, `merge`, `bind_rows`: core has no join), `pivot_*`, `distinct`, `slice`, `count`, `n()`
    outside a grouped `mutate`, `transmute`, `across()` and select helpers
    (`starts_with`), `data.table`, purrr, R Markdown;
  - `summarise` with more than one group, of an expression, or after a filter; a filter after `group_by`; a
    group-wise statistic, lag or `cumsum` after a filter;
  - text in series' formulas (`g == "a"` works only in a filter), text functions (`paste`, `gsub`), `diff(x)` not
    padded, `%%`, random draws, `as.factor` inside a series;
  - in formulas: `.`, `poly`, `ns`, `bs`, `offset`, interactions with factors (`factor(g):x`), `cbind` responses,
    terms taken out (`- x`);
  - `glm` families other than binomial (logit, probit), poisson and gaussian, `MASS::glm.nb`; `ivreg` and feols's IV
    part; `feols` combined fixed effects (`a^b`), `feglm`, `fepois`, and `summary(m, vcov = ...)`; `plm`'s
    random-effects time and twoway effects, its `vcovHC` (Arellano's, without G/(G-1): pymetrix's Cluster adjusts);
  - sandwich's covariances of models other than `lm`, `vcovHC` types HC4 and HC5, `NeweyWest` without `lag =` and
    `prewhite = FALSE`, `vcovHAC`, `kernHAC`, `vcovPL`; `car::linearHypothesis`, `waldtest`, `dwtest`,
    `resettest`; `AIC`, `BIC`, `logLik`, `coef`, `residuals` and the other values read from results;
  - `pp.test`, `ur.pp`, `ur.ers`, `ur.za`, `ca.jo`; `forecast`'s `Arima`, `auto.arima`, `ets` and `forecast()`;
    `VAR`'s `exogen`, `season` and `type = "trend"`; `causality`, `serial.test`, `normality.test`, `arch.test`,
    `SVAR`; zoo and xts, `ts()` with frequencies other than 1, 4 and 12, and `ts()` of data not read from a file;
  - `readRDS`, `load`, `data()` (write the data as Parquet or CSV in R), SPSS and SAS files; writing data out.
  Translated with a note, to check against R: a filter is a sample (rows kept); `factor(g)` sorts levels as text;
  `round` to even; summaries without `na.rm = TRUE`; dplyr's `lag` by row order; the `feols` covariance without
  `vcov=` (by the fixest version, `fixest_vcov=`) and its small-sample K (pinned in the tests); `plm`'s random and
  first-difference models; tseries' table p-values; urca's lag search from 1; vars' bootstrap bands and its
  criteria's constants; glm probit's standard errors (expected against observed information); `.dta` value labels
  not read. A file without an identifying column needs `read_options`.
