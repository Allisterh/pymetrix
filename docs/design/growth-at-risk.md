# Growth at risk and other "at risk" models: scope

> **Status (3 December 2026).** A scoping note for the owner; nothing built. It proposes to generalise the core's
> growth at risk into an `at_risk` estimator for any variable and either tail. It adds the tail measures, panels with
> fixed effects, financial conditions indices, scenarios and density-forecast evaluation that applied work uses, and
> leaves BVAR, GARCH and Bayesian quantile benchmarks to a later phase. It recommends that all of it stays in the
> core rather than going to `pymetrix-macro`. The code facts were read from `main` 9926ee9. The IMF's two growth-at-risk working papers
> (19/36 and 18/180) and López-Salido and Loria's FEDS paper were read on imf.org and federalreserve.gov; CRAN's
> pages and two packages' help files were read on cran.r-project.org. Adrian, Boyarchenko and Giannone (2019) itself,
> the Chicago Fed's NFCI pages, FRED and the other papers could not be reached from this environment, and what rests
> on them is marked *(unconfirmed)*.

Design note, 3 December 2026 · pymetrix 0.1.0a23 at `main` 9926ee9 · extension API 1.12 · a proposal · builds on
growth at risk (`pymetrix.growth_at_risk`), quantile nowcasts (`pymetrix.nowcast_quantile`), quantile regression
(`pymetrix.estimation.quantile`) and the quantile VAR's linear programme (`pymetrix.quantile_var`), forecast
evaluation (`pymetrix.stats.density`, `pymetrix.stats.evaluation`, `pymetrix.forecasting.Backtest`), principal
components and factor models (`pymetrix.factors`, `pymetrix.nowcast.DynamicFactor`, `pymetrix.favar`), scenario
sets (`pymetrix.sweeps.ScenarioSet`), the bootstrap engine ([bootstrap.md](bootstrap.md), `pymetrix.bootstrap`), the
owner's rule on plugins ([plugin-split.md](plugin-split.md)), the concepts ([../concepts.md](../concepts.md)) and the
naming conventions ([../notes/api-conventions.md](../notes/api-conventions.md)). The forgetting-factor TVP-VAR that
a Koop–Korobilis FCI would use is decided in [network-analysis.md](network-analysis.md).

## Decisions

**Decision 1 (owner, 21 December 2026): the core.** Growth at risk and the other "at risk" models stay in the core,
not `pymetrix-macro`, for the reasons in section 10.

**Decision 2 (owner, 21 December 2026): `at_risk` replaces `growth_at_risk`.** There are no saved projects to keep
working, so the general function is the only one: `growth_at_risk`, its recorded call and the `GrowthAtRisk` result
are renamed, not kept as a preset, and no old pickles or type names need to load. Growth at risk is
`at_risk(data, "dlog(gdp)*400", ["nfci", ...], tail="lower", target="average")`, shown in the guide and the dialog.
Where section 3 says `growth_at_risk` keeps its signature or stays as a preset, this decision replaces it. Callers in
core (quantile nowcasts, the dialog, commands, docs and tests) move to `at_risk` in the same change. The module name
is settled when phase 1 is built, avoiding a module named like its function.

**Decisions 3, 4, 6, 7, 9 and 10 (owner, 21 December 2026): as recommended in section 14.** The lower tail by
default, with the dialog suggesting the upper tail or both for inflation and unemployment (3); country dummies by
default for panels, with the Koenker penalty and Canay's two-step as options (4); 999 bootstrap draws by default, the
IMF's 10,000 one setting away (6); principal-components partitions first, LDA only once checked against WP 19/36's
appendix (7); recorded test outputs only, not the NFCI series, until the Chicago Fed's terms are read (9); no approach
to the IMF about its tool (10).

**Timing (owner, 21 December 2026): phases 1 and 2 go into 0.1.0a31.** With them, questions 5 and 8 take the
recommendations in section 14: the skewed t by default with skew normal, normal and interpolated fits in phase 1,
kernel smoothing later if asked (5); the Koop–Korobilis TVP-FAVAR index left as scope (8).

**Implementation decisions (owner, 21 December 2026), taken when phases 1 and 2 were built.**

- (a) **`future=`, not `target=`.** The argument that picks the outcome's form (`"average"`, `"point"`,
  `"change"`) is `future`, because the API conventions forbid an argument or dialog field named `target`. Where this
  note says `target=`, read `future=`. Accepted.
- (b) **Entropy split at the unconditional median.** Downside and upside relative entropy compare the conditional
  fit with the unconditional one (a constant-only quantile regression) below and above the unconditional median.
  Accepted.
- (c) **No backward compatibility for the dialog.** Nobody uses it yet: the dialog step is `pymetrix:fit_at_risk`
  (schema 1), with no migrations from `pymetrix:fit_growth_at_risk` and no aliases.
- (d) **pymetrix-finance uses the core tests.** Nobody depends on its copies: its VaR backtests call
  `pymetrix.stats.kupiec` and `dynamic_quantile`, its own copies are removed, and its next release needs pymetrix
  0.1.0a31 (pending in `scripts/check_plugin_floors.py` until then).
- (e) **Skewed-t numerics.** The new quantile function (checked against R's sn to about 2e-8 of the scale) moves the
  1% and 99% quantiles of heavy-tailed fits by up to about 1.6% of the scale; the nowcast how-to's numbers do not
  change. Accepted. (Pre-release QA for 0.1.0a31: the 1.6% holds from about 2.3 degrees of freedom; at the fit's
  lower bound of 2 the 1% and 99% quantiles move by up to about 11% of the scale, the 5% by up to about 0.9%. The
  new values are the right ones, checked by quadrature; the CHANGELOG gives the full range. The owner accepted the larger shift.)
- (f) **No fixed effects until phase 3** (panels). Accepted.
- (g) **The bootstrap refits every draw**, so bands are slow on long samples; no comparison with R's `boot.rq` was
  made. Accepted.
- (h) **`Quantile(bounds=)` is set in code only**: hidden in the dialog's form. Accepted.

**Phase 3 implementation choices (21 December 2026, for the owner to confirm).**

- (i) **`penalty=`, not `fe_penalty=`.** Koenker's penalty is `at_risk(..., penalty=λ)` beside
  `fixed_effects="dummies"` or `"canay"` (refused with Canay, which has no dummies). With a penalty the design has a
  constant and every dummy, as in Koenker (2004). quantreg's `rq.fit.lasso` minimises twice the check loss, so its
  lambda is twice pymetrix's penalty (checked against recorded fits).
- (j) **Effects are each entity's intercept.** `fixed_effects(h)` gives each entity's intercept by quantile (the
  constant plus its effect, under every method); `summary()` shows the common coefficients only.
- (k) **One help topic.** Panels are a paragraph of the `at-risk` topic, not a separate `panel-growth-at-risk` topic.
- (l) **No panel backtest yet.** `AtRisk.backtest` refuses a panel model (backtest an entity's series alone); `mode=`
  is refused on panels.
- (m) **`workers=`** fits the entities' distributions in processes (identical numbers): the skewed-t fit costs
  about 0.1 s per entity and period, so an 11-country, 170-quarter, 12-horizon panel takes about 35 minutes serially.
- (n) **pqrfe (check 7) for the fixed effects, not the penalty.** pqrfe 1.3's `pqr(effect = "fixed")` minimises the
  log of the check loss with L-BFGS-B, so it reaches an approximate optimum: the test checks that the exact programme
  does no worse and is within 1e-3 of it, with common slopes within 0.05 (pqrfe is 3e-6 to 2e-4 above the optimum,
  its slopes within 0.02). Its `effect = "lasso"` minimises check loss / n + |a| with the weight fixed at 1 and no
  intercept, which is not Koenker's programme, so the penalty is checked against quantreg's `rq.fit.lasso` only.
- (o) **Panel bootstrap coverage (check 9).** A slow test bootstraps 30 simulated panels (3 entities, 120 periods,
  99 block draws) per method and counts how often the 90% bands of the common slope and the effects hold the truth at
  the 0.25, 0.5 and 0.75 quantiles, between 0.78 and 0.98. Dummies run on effects that differ in location and scale;
  100 panels gave 0.90 (slope) and 0.88 (effects). Canay's two-step runs on effects that differ in location alone,
  as it assumes; 100 panels gave 0.89 and 0.87 (with differing scales its effects cover 0.62, which is the
  assumption failing, not the bootstrap). The penalty is left out: it shrinks the effects by design, so its bands
  are not meant to cover the unpenalised truth.

**Phase 4 implementation choices (21 December 2026, for the owner to confirm).**

- (p) **PCA only; LDA refused.** `partitions(method="lda")` raises, saying why: WP 19/36's appendix, which says how
  the outcome classes are formed, was still unreachable (the IMF's pages answered 404 and its e-library is not
  reachable from the build environment), so the owner's answer to question 7 holds. (Superseded in phase 7: LDA
  ships, choice (gg).)
- (q) **The EM fill is statsmodels' algorithm.** Standardize each series over its observed periods, put missing values
  at the mean, replace them by the first component's (uncentred) fit until the filled values change by less than
  `tol` (5e-8) relative to their size, then take the first component of the filled data standardized afresh; the test
  matches statsmodels' `PCA(ncomp=1, missing="fill-em")` to 1e-10. Periods with none of a group's series are left
  out, and `observed` records how many series lie behind each period.
- (r) **Indices scaled to mean 0 and standard deviation 1**, signed by a named series (`sign={group: "series"}` or
  "-series"), else the largest loading positive as `PCA` does; `global_index` makes the loadings' sum positive.
- (s) **Panels entity by entity**, a series an entity lacks altogether left out of its groups (`dropped`), the sign then
  set by the largest loading if the naming series is the one missing.
- (t) **The recipe and exercise are a task page.** The core ships no exercise packs (they are plugins'), so the
  NFCI-style index and its adjusted form are in the help topic `financial-conditions` and the tested task page
  *Build a financial conditions index*, on two simulated datasets (`fci_panel`, `fci_monthly`), NFCI data not being
  committed (question 9).
- (u) **Contributions** are beta_j(q) x_j,t of the regression's prediction before rearrangement, with the intercept (an
  entity's fixed effect on a panel); `centred=True` measures each regressor from its mean over the periods shown.
  `AtRisk` keeps the regressors' values (`design`) for them.

**Phase 5 implementation choices (22 December 2026, for the owner to confirm).**

- (v) **One result type, `ScenarioDensity`, rather than a Dataset per scenario.** It holds the conditions, the moved
  quantiles and each horizon's distribution beside the baseline's, and its `frame` (a row per horizon: the quantiles,
  then the measures) is what `ScenarioSet` reads, so `frame`, `deviations`, `impact`, `plot` and the policy brief work
  unchanged. `ScenarioSet` gains `densities` (scenario → horizon → distribution), `plot_densities` and Densities tabs.
- (w) **The order of changes**: (`set` or x) * (1 + `scale`) + `shift`, each a number, `{horizon: value}` or a series
  (or a dataset or solution's column) read at the period; a scenario with nothing moved reuses the model's own fit, so
  the baseline is exactly the model's prediction.
- (x) **Correlated shocks**: `covariance` a matrix or frame, standard deviations by name (independent), or "sample"
  (the regressors' covariance over the periods predicted); 200 draws by default, seeded (0); each draw fitted
  warm-started from the scenario's fit; pooled as an equal-weight `Mixture`. A mixture's distribution function is
  tabulated once over 1e-6 to 1 - 1e-6 (a cubic Hermite spline, up to 4,001 points spread as the components'
  quantiles), its tails integrated from the density, because the skewed t's quantile function is reliable only to
  about the 1e-6 level for heavy tails.
- (y) **The dialog types scenarios as text** ("tight: nfci + 1; imf: nfci * 1.5; held: nfci = 0") rather than a grid,
  as `Restrictions` are typed; the code it records is `gar.scenarios({...})`.
- (z) **Panels: one entity's scenarios** (`entity=`), as the other measures are; a scenario across every entity at once
  is left until asked for.

**Phase 6 implementation choices (22 December 2026, for the owner to confirm).**

- (aa) **One entry point for benchmarks**, `AtRisk.benchmark(data, origins, kind=)`, so a benchmark always forecasts
  the model's own target, at its horizons, from its predictors, backtested as `backtest` is; the BVAR-SV's is also
  `BVARSV.backtest` for any VAR. The outlier and fat-tail BVAR variants stay out (section 9).
- (bb) **The GARCH benchmark is a direct regression per horizon**, the quantile regressions' design, with GARCH errors;
  the origin's row is h rows past the last known error, so its error is simulated through the variance recursion
  (not the one-step quantile times a standard error, which understates the tails beyond one step).
- (cc) **Forecasts from draws are an `Empirical` distribution** (renamed from section 9's `Predictive("draws")`, since
  `Draws` is the posterior-draws class): the order statistics, Acerbi-Tasche shortfall, the sample CRPS, a Silverman
  kernel density for the log score.
- (dd) **A quantile score**, `loss="quantile"`, added to the comparisons: the tick loss of the `tau` quantile is the
  proper score for a quantile forecast, so Diebold-Mariano and Giacomini-White on it test the tail itself.
- (ee) **Bayesian quantile regression as its own method**, `BayesQuantile`, rather than `Quantile(method="bayes")`:
  its fit is a `FittedBayesEquation` (posterior table, R-hat, ESS, draws), like the other Bayesian equations. It
  samples sigma (Kozumi and Kobayashi's scaled version; bayesQR's `normal.approx=FALSE`). bayesQR agrees at the 0.05 and
  0.9 quantiles, but at the median its sigma is half the asymmetric Laplace's estimate and its spread two thirds of the
  exact marginal posterior's (checked by Metropolis), so the median's reference is the exact posterior.
- (ff) **`at_risk(..., bayes=True)` keeps the posterior draws where the bootstrap's go** (at most 1,000, evenly spaced),
  so `bands`, `coefficient_bands` and `risk_bands` work unchanged; the levels' posteriors are separate and paired by
  draw. Its backtest refits each level by one chain's posterior mean. Panels are left until asked for.

**Phase 7 implementation choices (22 December 2026, for the owner to confirm).**

- (gg) **LDA's classes are the IMF tool's**, checked against its technical appendix to WP 19/36 ("GaR - Technical
  Appendix.docx" in the IMF's GaR repository) and its partition code (verified): a two-class dummy, 1 when GDP's
  growth a year ahead is below a chosen country-specific percentile; the code's default cutoff is 0.3 and its
  growth is the annualized compound rate over the horizon (`cum_gr`); the series are z-scored and the index is
  scikit-learn's one-component LDA, z-scored again. pymetrix offers `outcome=`, `horizon=4`, `cutoff=0.3` and
  `growth="compound" | "given"`. The code is CC BY-NC-SA 3.0 IGO, so it was read for the method and none is copied;
  the test's oracle is scikit-learn itself. The design note's tercile proposal (section 6, item 1) is superseded.
- (hh) **The sign is set towards the low class** (Fisher's direction, S_W^-1 (m_low - m_rest)), where scikit-learn's
  `transform` leaves it arbitrary, so "higher means more like the low-growth periods" holds between vintages; `sign=`
  still names a series instead.
- (ii) **Late series are filled by EM, as for PCA**, then discriminated. The IMF's tool instead keeps only complete
  series and chains indices over the dates later series start; the chained ("retropolated") partitions are left out.
- (jj) **Separation replaces the share of variance** for an LDA index: the share of its variance between the classes
  over the fitted periods. The summary warns that the outcome chose the weights, so in-sample fit flatters the index.
- (kk) **Checks 4 and 5 are live checks, not tests** (`checks/live/replications.py`, the live-providers workflow's
  replications group, which has `FRED_API_KEY`), since tests never touch the network; the data are read each run and
  never committed. ABG print no coefficient tables (verified: their staff report gives figures only), so check 4
  holds their stated findings (the NFCI's slope strongly negative at the 5% quantile and far from the 95%'s; the
  lower quantile far more variable than the upper; 2008Q4 among the lowest). Check 5's long-term expectations
  (Consensus Economics, and Blanchard, Cerutti and Summers before 1990) are not public, so the Cleveland Fed's 10-year
  expected inflation (FRED `EXPINF10YR`, from 1982) stands in; the expectations' weights and the GZ spread's slopes
  are held to figure 2's pattern, while the unemployment gap's and relative import prices' slopes, which this
  substitution moves, are recorded but not held (docs/validation.md).



Growth at risk, from Adrian, Boyarchenko and Giannone (2019, "ABG"), turned the question "what will growth be?"
into "how bad could it be, given today's financial conditions?". Quantile regressions of future growth on a
financial conditions index show the lower quantiles moving far more than the median. A skewed t matched to each
period's quantiles gives a whole predictive density, whose 5% quantile is growth at risk. The IMF uses it in
Article IV and FSAP work (Prasad et al. 2019) and on panels of countries (Adrian, Grinberg, Liang and Malik 2018).
The same machinery is now applied to inflation, where the upper tail matters as much as the lower (López-Salido and
Loria 2020), and to house prices, capital flows, unemployment and credit. pymetrix has ABG's estimator for one
time series and the quarterly nowcast version of it. What should the core add to cover any variable "at risk",
either tail, panels of countries, the indices the regressions condition on, scenarios, and proper evaluation of the
densities it produces? And where should it live once the macro stack becomes a plugin?

## Short answer

- **One estimator for any variable, either tail** (section 3). Add `at_risk(data, outcome, regressors,
  horizons=(1, 4), tail="lower")`, which returns an `AtRisk` result. `growth_at_risk` stays, with its recorded
  call ID and dialog, as `at_risk` with `tail="lower"` and growth's defaults; `GrowthAtRisk` becomes a subclass, so
  saved projects open unchanged. What differs between growth, inflation, house prices, capital flows, unemployment
  and credit at risk is the target (an average over h periods, a point h periods out, or a cumulative change), the
  tail (lower, upper or both), probabilities of crossing a threshold, and constrained coefficients (inflation at
  risk sums two coefficients to one). All of these are options, not new estimators.
- **Tail measures and the fitted distribution** (section 4). Growth at risk and expected shortfall exist. To add:
  "longrise", the mean above the upper quantile; ABG's downside and upside relative entropy; the probability of
  falling below or rising above a threshold; and the term structure of each measure across horizons. Matching the
  skewed t to any four or more quantiles allows the IMF tool's 10–90% set. A pinned mode follows the IMF tool. Two
  alternative fits are added: the skew normal and the quantiles interpolated with parametric tails, with a diagnostic
  of how far each fit misses the quantiles.
- **Panel growth at risk** (section 5). Panel quantile regression with country fixed effects as dummies, as Adrian,
  Grinberg, Liang and Malik (2018) estimate it ("panel quantile regressions with country fixed effects; feasible
  because T ≫ N", verified in the IMF's rendering of WP 18/180). It is solved as a sparse linear programme by
  HiGHS. Koenker's (2004) penalty on the fixed effects is an option (`fe_penalty=`), and Canay's (2011) two-step
  estimator another, for short panels. Machado and Santos Silva's (2019) MM-QR is deferred (question 4). Inference
  uses a moving-block bootstrap of time blocks shared across countries, as AGLM do (blocks of 4 quarters, verified).
- **Financial conditions indices** (section 6). A `partitions(...)` step builds one index per named group of
  series: the IMF's price of risk, leverage and external conditions. It uses principal components (with an EM fill
  for series that start late) or linear discriminant analysis, as the IMF tool offers both (verified, WP 19/36).
  An NFCI-style dynamic factor index is a recipe on the existing `DynamicFactor`, monthly only. A Koop–Korobilis
  TVP-FAVAR index is scoped only; it would build on the forgetting-factor TVP-VAR already decided for connectedness.
- **Scenarios** (section 7). `AtRisk.scenario(...)` and `AtRisk.scenarios({...})` hold the coefficients fixed and
  move the predictors: the IMF tool's `X(1 + shock)`, additive shifts, or whole paths. They return the quantiles,
  the refitted densities and the tail measures for each scenario, as a `ScenarioSet` (which stays in the core under
  the macro split) with a density view.
- **Density-forecast evaluation** (section 8). Add a recursive or rolling `AtRisk.backtest(...)`. In
  `stats.density` and `stats.evaluation`, add PIT histograms with bands, Knüppel's (2015) raw-moment test (valid
  beyond one step ahead), Rossi and Sekhposyan's (2019) correct-calibration tests, quantile-weighted and
  threshold-weighted CRPS (Gneiting and Ranjan 2011), and Engle and Manganelli's dynamic quantile test, moved from
  the finance plugin. Berkowitz, Christoffersen, CRPS, log score, pinball loss and the predictive-ability tests are
  already in the core and are reused.
- **Benchmarks, later** (section 9): predictive draws for `FittedBVARSV` (it has no forecast today), a
  location-scale GARCH benchmark through the core's `GARCH` method, and Bayesian quantile regression.
- **Where it sits** (section 10): **the core.** `growth_at_risk` is in none of the plugin-split groups. The
  nowcasting group (E), which stays in the core, imports it (`nowcast_quantile` takes `fit_skewt` and the skewed-t
  functions from it). `pymetrix-macro` is the DSGE and semi-structural modelling stack, with a different audience.
  Moving growth at risk there would make core nowcasting depend on a plugin.
- **Validation** (section 11). The quantile regressions are checked against R's quantreg 6.1 (GPL-2 | GPL-3,
  verified), and constrained fits against its `rq.fit.fnc`. ABG's US case is checked against atRisk 0.2.0 (CRAN,
  GPL-3, verified). atRisk ships US GDP and NFCI data for 1973Q1–2020Q1, and its skewed-t parameters for every
  period at h = 1 on the 5/25/75/95% quantiles. Panel fits are checked against quantreg with dummies and against
  pqrfe 1.3 (penalised fixed effects; GPL, verified). rqpd and qrpanel are not on CRAN (no archive either,
  verified). Scores are checked against R's scoringRules 1.1.3 and Python's scoringrules 0.12.0 (Apache-2.0,
  Python ≥ 3.12, verified). The IMF's and López-Salido and Loria's published figures are matched where their data
  can be had. NFCI and FRED are unreachable from here, and FRED needs a key that is not set. The excess bond premium
  and GZ spread CSV on www.federalreserve.gov is reachable (monthly, 1973 to October 2026, verified).
- **Size** (section 12): about 5,600 lines and 48–68 developer days for everything. Phases 1–2 (any variable, tail
  measures, evaluation) are about 2,200 lines and 17–24 days, and are useful alone.

## Conventions in this note

- **Verified** means checked for this note on 3 December 2026 against the source named: pymetrix's code on `main`
  9926ee9 (module and function named), a CRAN package page or its help files, PyPI's metadata, or a paper's page on
  imf.org or federalreserve.gov.
- *(unconfirmed)* marks a fact that could not be checked against its primary source, with the reason. ABG (2019)
  could not be reached (aeaweb.org and openicpsr.org are refused by this environment's proxy), nor could the Chicago
  Fed (NFCI), FRED, elibrary.imf.org (its www host is refused) or the other publishers. Each such fact must be checked
  before a test or a help topic relies on it.
- **The IMF's markdown renderings.** imf.org now serves a markdown version of each working paper
  (`…/wpiea2019036.pdf.md`, `…/wp18180.pdf.md`). These read as structured summaries, not the full text: equations
  and settings are there, tables in part. Facts taken from them are labelled "the IMF's rendering". The PDFs are the
  authority and should be read before the tests are written.
- **Inferred** marks a judgement of this note. Line counts and days are inferences from comparable modules
  (`growth_at_risk`, 265 lines; `nowcast_quantile`, 369; `quantile_var`, 228), not measurements.
- DOIs are given only where the publisher's own page showing them was read: WP 19/36 and FEDS 2020-013.
- Names follow the API conventions. `outcome` is an estimator's left-hand side and `regressors` its right-hand side.
  `level` is a risk quantile's level and `coverage` a band's. `horizons` is used because each horizon is its own
  regression. `draws`, `seed=0` and `bootstrap=` are as the conventions set them, and `span` is a sample.

## 1. Who it is for

- **Financial-stability departments** of central banks and the IMF: growth at risk conditioned on financial
  conditions and vulnerabilities, for macroprudential policy statements, Article IV and FSAP work.
- **Monetary-policy and forecasting departments**: inflation at risk (both tails), the balance of risks around a
  central projection, and fan charts that are asymmetric for a reason the user can name.
- **Housing and external-sector teams**: house prices at risk and capital flows at risk, often on panels of
  countries.
- **Teaching**: a lab that reproduces ABG's US result in an afternoon and shows why the lower quantiles move.

## 2. What pymetrix has today (read from the code, 3 December 2026)

| Piece | Where | What it gives |
| --- | --- | --- |
| Growth at risk | `growth_at_risk.growth_at_risk(data, growth, regressors, horizons=(1, 4), quantiles=(0.05, 0.25, 0.5, 0.75, 0.95), span=None)`. Recorded call `pymetrix:growth_at_risk` v2 (`predictors` renamed `regressors`, migration in place). Result `GrowthAtRisk` (frozen; `stage = "forecast"`; provenance with each horizon's sample). | ABG's estimator. Growth averaged over the next h periods, (y_(t+1) + … + y_(t+h)) / h, is regressed on the regressors at t by quantile regression at each quantile. The predicted quantiles are sorted where they cross (rearrangement). A skewed t is matched by least squares to each period's 5%, 25%, 75% and 95% quantiles. |
| The skewed t | `skewt_pdf`, `skewt_quantiles` (numerical: a 1,201-point grid, `_Z`), `skewt_shortfall` (quadrature), `fit_skewt` (location and scale solved linearly, only shape α and degrees of freedom ν searched by Nelder–Mead, ν kept between 2 and 60, warm starts from the previous period). `MATCHED = (0.05, 0.25, 0.75, 0.95)` is required. | Azzalini–Capitanio's skewed t, as ABG use it. `skewt_shortfall` is used by `nowcast_quantile` but is not in `__all__`. |
| Result verbs | `quantiles(horizon)`, `at_risk(horizon, level=0.05)` (growth at risk, expected shortfall and median by period), `density(period, horizon, grid)`, `summary()` (coefficients by horizon and quantile), `plot()` (a fan of the outer quantiles with the median and growth at risk, and the latest density), `to_frame(view)`. Views in `views.py`: Summary, the figure, "At risk, h=…", "Quantiles, h=…", Provenance. | Lower tail only. No upper tail, longrise, entropy or threshold probabilities. No term-structure view. No bands, no out-of-sample evaluation, no scenarios. Its icon is the generic one (`tests/test_completeness.py` allows it). |
| Restrictions | `growth_at_risk` refuses data that are not a time series (`data.kind != "time_series"`) and quantile sets without the four matched ones. The IMF tool's 10/25/50/75/90 set is refused. | No panels. |
| Dialog | `commands.projections.FitGrowthAtRisk` (menu Estimate → Growth at risk…; schema 2; growth, regressors, data, horizons, start and end, quantiles under Advanced; help topic `growth-at-risk`). | |
| Quantile nowcasts | `nowcast_quantile.QuantileBridge` and `FittedQuantileBridge.nowcast_quantiles` → `QuantileNowcast` (`at_risk`, `density`, `knot_gap`: the skewed t's miss at the knots, `scores(outturn)`). Scoring helpers: `skewt_cdf`, `skewt_crps` (twice the pinball loss averaged over 2,000 levels), `pinball_loss`, `score_row` (pinball per level, CRPS, log score, PIT). `nowcast_backtest`: `quantile_scores`, `density_scores`, `pit`. Dialogs `FitQuantileBridge`, `NowcastQuantiles` (`commands.nowcast_tools`). | Growth at risk for the current quarter from monthly data, with the only out-of-sample density scoring of skewed-t forecasts in pymetrix. |
| Quantile regression | `estimation.quantile.Quantile(q, vcov="robust" \| "iid", kernel, bandwidth)`, computed by statsmodels' `QuantReg` (an iteratively reweighted least-squares solver). It refuses `fe()` terms and weights. `quantile_process(eq, data, quantiles)` → `QuantileProcess` (coefficients across quantiles with bands). | One quantile per fit. No restrictions, no bootstrap, no fixed effects. |
| Exact quantile regression | `quantile_var.quantile_regression(y, X, q)`: the linear programme solved by SciPy's HiGHS, with dense identity blocks (`np.eye(n)`). | Exact, but dense, so not for panels of thousands of rows as written. |
| Quantile VAR | `QuantileVAR(variables, lags, quantile).fit(data)` → `FittedQuantileVAR` (`irf`, `fevd(generalised=)`). | One quantile at a time; no forecast. |
| Density scores | `stats.density`: `crps_normal`, `crps_sample`, `crps_mixture`, `log_score_*`, `pit_normal`, `pit_sample`, `pit_mixture`, `berkowitz(pit)` (the AR(1) likelihood-ratio test on Φ⁻¹(PIT), one-step only). | Normal, sample and mixture densities; no skewed t, no weighted scores. |
| Forecast tests | `stats.evaluation`: `christoffersen(hits, coverage)` (Kupiec coverage plus first-order independence), `giacomini_white`, `clark_west`, `spa`, `model_confidence_set`, `stepm`, `linlin_loss` (pinball), `mincer_zarnowitz`. `forecasting.Backtest`: `density_accuracy`, `pit`, `berkowitz`, `plot_pit`, `evaluation` (Berkowitz and Christoffersen). | Christoffersen does cover the 5% quantile: hits = 1 when the outturn is below it, `coverage=0.95`. No Knüppel and no Rossi–Sekhposyan test. `Backtest` scores normal or simulated densities only. |
| VaR backtests | `pymetrix_finance.risk`: `kupiec`, Engle–Manganelli dynamic quantile test, McNeil–Frey shortfall test (in the finance plugin). | The core cannot import them. |
| Principal components | `factors.PCA(series, n, standardize=True).fit(data)` → `FittedPCA` (`scores`, `loadings`, `explained`, `transform`), on the periods where every series is observed. Signs fixed by the largest loading. `favar.principal_components`. | A one-group FCI. Series that start late are dropped from the sample, not filled. |
| Dynamic factors | `nowcast.DynamicFactor(monthly, quarterly=(), factors, factor_order=2, …)` on statsmodels' `DynamicFactorMQ` (EM and the Kalman filter, any pattern of missing values, blocks, `full_sample=`). | Monthly and quarterly series only; no weekly. |
| Time-varying VARs | `tvpvar.TVPVAR` (Primiceri; Gibbs), `bvar_sv.BVARSV` (constant coefficients, stochastic volatility, Minnesota prior). `FittedBVARSV` has `volatilities`, `irf`, `fevd`, `historical_decomposition`, but **no `forecast` and no `predictive_draws`**, and no exogenous variables. The forgetting-factor TVP-VAR is decided, not built ([network-analysis.md](network-analysis.md)). | Tail-risk BVAR benchmarks need predictive draws from BVAR-SV. |
| Local projections | `projections.LocalProjection`: panels with entity fixed effects and clustered errors; bootstrap bands from `bootstrap.regression_draws` (least squares only). | The pattern a panel at-risk fit follows; the bootstrap job is for least squares. |
| Bootstrap engine | `bootstrap.Bootstrap(kind, draws, block_length, …)`, `block_indices(T, length, rng, stationary)`, `run_draws`, `provenance_with`. `regression_draws` resamples least-squares regressions only. | Block indices and the run loop are reusable for quantile regressions; the re-estimation job is new. |
| Scenarios | `sweeps.ScenarioSet` (solutions by name, baseline, `frame`, `deviations`, `impact`, `plot`, losses); `scenarios(source, …)` runs a model's `forecast` or `solve`. `models.scenario.Scenario` (set, shift, fix, hold …). Under the split, `ScenarioSet`, `scenarios` and `compare_solutions` stay in a core module; `sweep` moves ([plugin-split.md](plugin-split.md), stage 1 step 6). | `ScenarioSet._paths` reads a solution's `frame`, so any `Dataset` per scenario works. There are no density views. |
| GARCH | `estimation.timeseries.GARCH` as an equation method, with native skewed-t and GED errors (validated against arch 9.0, docs/validation.md). | The location-scale benchmark's engine. |
| Restrictions | `estimation.restrictions.linear_restrictions` (text such as `"a + b = 1"` → R b = r), used by `OLS(restrictions=)`, `IV(restrictions=)`. | Reusable for constrained quantile regression. |

Also verified: nothing in `src` or `packages` estimates a panel quantile regression, Canay's or Machado–Santos
Silva's estimators, or a Bayesian quantile regression (`git grep` for the names and for "asymmetric Laplace"). No
module mentions inflation at risk. `docs/design.md` (October) planned `Quantile(q=[…])` returning a
`FittedQuantiles` with `distribution(fit="skew_t")`; it was not built, and `growth_at_risk` took its place. This note
supersedes that line.

## 3. Any variable at risk

### 3.1 What differs between the applications

| Application | Target | Typical predictors | Horizons | Tail of interest | Source |
| --- | --- | --- | --- | --- | --- |
| Growth at risk (ABG) | annualised real GDP growth averaged over the next h quarters | NFCI, current growth | 1, 4 | lower (5%) | `growth_at_risk`'s docstring; ABG *(unconfirmed: unreachable)* |
| Growth at risk (IMF country tool) | annualised compound growth between t and t + h, or year-on-year growth h periods ahead | partitions: price of risk, macro-financial vulnerabilities (leverage), other or external factors | 1 to 12 (examples at 4 and 8) | lower; quantiles 10/25/50/75/90 | WP 19/36, the IMF's rendering (verified) |
| Term structure of growth at risk (AGLM) | annualised average growth between t and t + h, 11 advanced economies | current growth, inflation, FCI, credit-to-GDP growth, a credit-boom dummy | 1 to 12 | 5%, median, 95% | WP 18/180, the IMF's rendering (verified) |
| Inflation at risk (López-Salido and Loria) | average core CPI inflation over the next four quarters | lagged four-quarter inflation and long-term expectations (coefficients constrained to sum to one and to lie in [0, 1]), unemployment gap, relative import prices, the GZ credit spread | 4 (8 and 12 as extensions) | **both**: probability below or above a threshold; skewed t matched to 5/25/75/95 | FEDS 2020-013, sections 2.1–2.3 and footnote 13 (verified) |
| House prices at risk | real house-price growth over h | house-price valuation gap, credit growth, FCI, mortgage rates | 4 to 12 | lower | GFSR April 2019, Alter and Mahoney 2020 *(unconfirmed: not reachable)* |
| Capital flows at risk | gross or net flows in per cent of GDP | global factors (VIX, US rates), domestic fundamentals, policy | 1 to 4 | lower (sudden stops), sometimes upper (surges); panels of emerging markets | Gelos, Gornicka, Koepke, Sahay and Sgherri 2019, 2022 *(unconfirmed: not reachable)* |
| Unemployment or credit at risk | change in the unemployment rate; credit growth | FCI, spreads, lending standards | 4 to 12 | **upper** for unemployment, lower for credit | applications *(inferred)* |

So the estimator is the same; five things vary. The target can be an average over h periods, a single period h
ahead, or a cumulative change. The tail can be lower, upper or both. Results can be quantiles or probabilities of
crossing a threshold. Coefficients can be constrained. The data can be one series or a panel. None needs a new
estimator.

### 3.2 The API

```python
from pymetrix import at_risk, growth_at_risk

gar = growth_at_risk(data, "dlog(gdp)*400", ["nfci", "dlog(gdp)*400"], horizons=(1, 4))   # unchanged
iar = at_risk(data, "pch(cpi_core, 4)", ["infl_lag4", "infl_lte", "ugap", "import_rel", "gz"],
              horizons=(4,), target="average", tail="both",
              restrictions=["infl_lag4 + infl_lte = 1"], bounds={"infl_lte": (0, 1), "infl_lag4": (0, 1)})
iar.probability(4, below=1.0, above=3.0)      # by period: P(inflation < 1%), P(> 3%), from each period's density
iar.risk(4)                                    # lower and upper at-risk quantiles, shortfall, longrise, entropies
uar = at_risk(data, "d(urate, 4)", ["nfci"], horizons=(4, 8), tail="upper")
gar.term_structure(level=0.05)                 # growth at risk by horizon and period
```

- **`at_risk(data, outcome, regressors, horizons=(1, 4), quantiles=(0.05, 0.25, 0.5, 0.75, 0.95), target="average",
  tail="lower", fit="skewt", restrictions=(), bounds=None, fixed_effects=None, span=None)`** → `AtRisk`.
  - `target`: `"average"` (ABG and López-Salido–Loria: the mean of y over t + 1 … t + h), `"point"` (y at t + h:
    the year-on-year reading the IMF tool also offers), or `"change"` (y_(t+h) − y_t, for rates such as
    unemployment). For log levels, `"change"` of `log(x)*100` gives cumulative growth.
  - `tail`: which side the measures and the default figure show. Every result keeps the whole density, so `tail`
    only sets defaults and labels ("growth at risk" or "inflation at risk"). `level` is the risk level; on the upper
    side it means the 1 − level quantile.
  - `restrictions` and `bounds`: linear equalities in the text form `OLS` takes (`linear_restrictions`) and box
    constraints, imposed identically at every quantile and horizon. López-Salido and Loria's sum-to-one and [0, 1]
    constraints follow Koenker and Ng (2005) (verified as cited in FEDS 2020-013, footnote 13). This needs the
    linear-programme solver (section 3.3).
  - `fixed_effects`: panels (section 5).
- **`growth_at_risk`** keeps its signature (`growth` stays as the name of its outcome argument: it is the recorded
  call's field, and convention 5's `outcome` rename is not worth a migration here *(inferred)*). It calls `at_risk`
  with `tail="lower"` and `target="average"`. `GrowthAtRisk` becomes `class GrowthAtRisk(AtRisk)` with
  `dependent` as today. Old pickles and `pymetrix:GrowthAtRisk` type names still load; a test opens a project saved
  with 0.1.0a23.
- **Names.** `at_risk` is the literature's own generic name. The IMF's working papers already speak of "multivariate
  at-risk frameworks" (WP 19/36, the IMF's rendering), and the R package atRisk describes "the at-Risk (aR) approach"
  (verified). The result's existing method `at_risk(horizon, level)` (the table of growth at risk, shortfall and
  median) stays, for the scripts that use it. The new, fuller table is `risk(horizon, level)`, and `at_risk` becomes
  its lower-tail view. The module stays `pymetrix.growth_at_risk`, which then holds both functions. Adding a module
  `pymetrix.at_risk` would repeat the module-and-function name clash that `tests/test_growth_at_risk.py` already works
  round with `importlib`.
- **Concepts.** `AtRisk` is a result at stage "forecast", like `GrowthAtRisk`. The fitted distribution becomes a small
  value type (section 4.3), listed in `docs/concepts.md` as **Predictive distribution** (planned). The note makes the
  case for it there because it is shared by `AtRisk`, `QuantileNowcast` and `Backtest`.

### 3.3 Quantile regression engine

Today `growth_at_risk` fits each quantile through `Equation.fit(method=Quantile(q))`, that is statsmodels' IRLS
`QuantReg`. Restrictions, bounds and panels with many dummies all need the exact linear programme. Proposed:

- `Quantile(q, solver="statsmodels" | "highs", restrictions=(), bounds=None)`. `"highs"` is the
  `quantile_var.quantile_regression` programme, rewritten with `scipy.sparse` blocks (`[X, I, −I]` as sparse
  matrices). It moves into `estimation.quantile` and gains equality rows (R b = r) and variable bounds. The default
  stays `"statsmodels"` for unconstrained single fits, so today's results and tests do not move. `at_risk` uses
  `"highs"` whenever restrictions, bounds or fixed effects are given *(inferred: the cheapest way to keep every
  existing number)*.
- Standard errors under restrictions are left to the bootstrap (section 8.1). The kernel sandwich is not adjusted
  for constraints, and the summary says so.
- The quantile solution is not always unique. Comparisons with other software check the objective value first, and
  the coefficients only where the solution is unique (section 11).

## 4. Tail measures and the fitted distribution

### 4.1 Measures

With F_t the fitted predictive distribution of period t at horizon h, Q_t its quantile function and π the level
(0.05 by default):

| Measure | Definition | Status |
| --- | --- | --- |
| At-risk quantile, lower | Q_t(π) | exists (`at_risk`) |
| Expected shortfall | (1/π) ∫_0^π Q_t(τ) dτ: the mean below the lower quantile | exists (`skewt_shortfall`, by quadrature) |
| At-risk quantile, upper | Q_t(1 − π) | new |
| Expected longrise | (1/π) ∫_(1−π)^1 Q_t(τ) dτ: the mean above the upper quantile, ABG's upper-tail twin of shortfall | new; name and definition as recalled from ABG *(unconfirmed: the paper was not reachable)* |
| Downside relative entropy | −∫_(−∞)^(Q_t(0.5)) (log g(y) − log f_t(y)) f_t(y) dy, with g the unconditional density (the same fit with a constant only) | new; ABG's definition as recalled *(unconfirmed)*; computed by quadrature |
| Upside relative entropy | the same above the median | new *(unconfirmed, as above)* |
| Threshold probabilities | F_t(c) and 1 − F_t(c): López-Salido and Loria's downside and upside inflation at risk (their eq. 5 and footnote 18, verified) | new; `probability(horizon, below=, above=)` |
| Moments | mean, variance, skewness, kurtosis of the fitted distribution, as AGLM report them (verified: "time-varying mean, volatility, skewness, and kurtosis") | new; closed forms for the skewed t where ν > 4, numerical otherwise |
| Term structure | any of the above by horizon at a date, the AGLM picture of near-term gains and medium-term losses (verified in the IMF's rendering of WP 18/180) | new; `term_structure(measure="quantile", level=0.05)`, a horizons-by-period frame and its view |

Under rearrangement, a quantile at a non-estimated level comes from the fitted distribution, never from
interpolating the regressions. Measures are computed per period, for the in-sample periods and for the latest
periods past the estimation sample. They are cached in the result, because shortfall by quadrature is the slow
part (about 300 periods × 3 horizons) *(inferred)*.

### 4.2 Fitting the distribution: the skewed t and alternatives

- **Any four or more quantiles.** `fit_skewt(levels, values)` already takes any levels. Only `growth_at_risk`'s check
  pins `MATCHED`. `at_risk(…, matched=None)` will match every estimated quantile except the median by default, so
  the IMF tool's 10/25/75/90 (its quantile set, verified) and ABG's 5/25/75/95 both work. The median is left out
  because ABG leave it out *(unconfirmed for ABG; verified for López-Salido and Loria, who match 5/25/75/95)*.
  `matched=` overrides the default.
- **A pinned mode.** The IMF tool can constrain the location so that the distribution's mode equals a point
  forecast. Variance and skewness then adjust (verified, WP 19/36, technical appendix step 3). Offered as
  `mode={period_or_"latest": value}`. It is a one-parameter-fewer fit (the location follows from the mode, given
  α, ν and scale), searched over the same (α, ν). The help topic says plainly that an "optimistic" mode inflates
  downside risk, as the paper warns.
- **Alternatives** (`fit=`):
  - `"skewt"` (default): as today.
  - `"skewnormal"` (ν → ∞): three parameters. It is atRisk's `f_distrib(type_function="skew-gaussian")` (verified
    in its help), and the honest choice when only three or four quantiles are estimated.
  - `"normal"`: the symmetric benchmark, as atRisk's `"gaussian"` (verified).
  - `"interpolated"`: the estimated quantiles joined by a monotone cubic (PCHIP) quantile function, with location-scale
    tails beyond the outer quantiles. This is the construction R's distfromq 1.0.4 uses (its CRAN description,
    verified: "a monotonic cubic spline… the tails are approximated by a location-scale family"). It does not force
    one shape, so bimodal predictive distributions, which Mitchell, Poon and Zhu (2024) report from kernel-smoothed
    quantiles *(unconfirmed: not reachable)*, are not hidden.
  - Kernel smoothing of the quantiles (Gaussian kernel over the quantile function) is left out in phase 1. The
    interpolated fit covers the same need with no bandwidth to choose *(inferred)*; question 5. atRisk also offers
    Nadaraya–Watson conditional quantiles (`f_nadaraya_watson_quantile`, verified). That is a different first step
    (nonparametric quantile regression), not a smoother of the second, and is out of scope.
- **Fit diagnostics.** The **Fit** view shows each period's distance between the fitted and the estimated quantiles,
  `knot_gap` as `QuantileNowcast` has it, with the periods where the skewed t misses by more than a tenth of the
  interquartile range flagged. The flag threshold is *(inferred)*.
- **Numerics.** `skewt_quantiles` interpolates a 1,201-point grid. For upper-tail measures and entropies, tests will
  check that grid against SciPy root finding to 1e-6 at levels 0.01 and 0.99. The grid is refined if it falls short
  *(inferred)*.

### 4.3 A predictive distribution value

`Predictive` (frozen; in `pymetrix.stats.density`): `kind` ("skewt", "skewnormal", "normal", "interpolated",
"draws", "mixture"), its parameters, and `cdf`, `pdf`, `quantile`, `shortfall`, `longrise`, `crps`, `log_score`,
`pit`, `sample(n, seed=0)`. The skewed t's functions now in `growth_at_risk` and `nowcast_quantile` become its
methods, and the old names stay as functions that call them. `AtRisk.predictive(period, horizon)` returns one;
`Backtest` scores any `Predictive` (section 8). This is the one new concept the note asks for.

## 5. Panel growth at risk

### 5.1 What the IMF work does

- **WP 19/36** (Prasad, Elekdag, Jeasakul, Lafarguette, Alter, Feng and Wang 2019) is a *country* tool. It estimates
  time-series quantile regressions per country, on partitions built by PCA or LDA, for horizons 1 to 12, at the
  10/25/50/75/90% quantiles, and fits a skewed t by least squares. It offers scenarios X̃ = X(1 + shock) with the
  baseline coefficients and a mode constraint. Its tool is Excel-based and does five things: country FCIs and
  partitions, ranking variables by information content, quantile regressions, fitted densities (which can be
  centred on a point forecast), and scenarios (all verified in the IMF's rendering). The paper does not estimate a
  panel.
- **WP 18/180** (Adrian, Grinberg, Liang and Malik 2018, "The term structure of growth-at-risk") is the panel. It
  covers 11 advanced economies from 1973 to 2017, horizons 1 to 12, and quantiles 5, 50 and 95. It uses "panel
  quantile regressions with country fixed effects; feasible because T ≫ N". The bootstrap resamples blocks of the
  time dimension within each country, preserving the cross-section, with block widths of 4, 6 and 10 quarters
  (4 reported) and 10,000 draws. FCIs come from a Koop–Korobilis TVP-FAVAR on up to 17 price-based series. A
  fixed-parameter FAVAR and PCA are its robustness checks (all verified in the IMF's rendering). The published
  version, in *American Economic Journal: Macroeconomics* (2022), is *(unconfirmed: not reachable)*.
- **The IMF tool's code and licence.** The working paper describes an Excel tool. A Python version and its licence
  could not be found on imf.org: the site's search is not reachable as plain pages, and elibrary's www host is
  refused. *(Unconfirmed; it is not needed.)* pymetrix reimplements from the papers only and copies no code or
  workbook content, the rule the owner set for the DSA frameworks ([debt-sustainability.md](debt-sustainability.md),
  decision 3). Results are labelled "computed by PyMetrix following Adrian, Grinberg, Liang and Malik (2018)", never
  as the IMF's output.

### 5.2 Which panel estimator

Three candidates, for y_(i,t+h) = α_i(τ) + x_(i,t)′β(τ) + u at quantile τ:

| Estimator | Idea | Assumes | Cost | Software |
| --- | --- | --- | --- | --- |
| **Fixed effects as dummies** (Koenker 2004 with no penalty; Kato, Galvao and Montes-Rojas 2012 on its asymptotics) | one linear programme with a dummy per country, the effects free to differ by quantile | T large relative to N for the incidental-parameter bias to vanish *(the rate is unconfirmed: the papers were not reachable)* | an LP with N + k free coefficients and 2NT slacks; sparse | quantreg `rq` with `factor(country)` (verified that quantreg 6.1 has no panel function of its own) |
| **Koenker (2004) penalised** | the same, with an L1 penalty λ Σ\|α_i\| shrinking the effects towards a common one; Koenker estimates several quantiles jointly with effects common across quantiles | λ chosen by the user or a rule | the same LP with N extra slacks | quantreg `rq.fit.lasso` with a vector λ that is zero except on the dummies (its help, verified: λ "either a scalar, or a vector of length equal to the column dimension"); pqrfe 1.3 (verified: "fixed effects with penalized intercepts by LASSO"); rqpd is not on CRAN (verified) |
| **Canay (2011) two-step** | estimate α_i as the within (mean) fixed effect, subtract it, then run a pooled quantile regression | effects are pure location shifts, the same at every quantile | trivial | none on CRAN under that name (searched, verified); by hand |
| **Machado and Santos Silva (2019) MM-QR** | a location-scale model y = α_i + x′β + (δ_i + x′γ)U, estimated by moments; quantiles never cross | location-scale structure; effects shift scale as well | regressions only | Stata's `xtqreg` *(unconfirmed: not reachable)*; nothing on CRAN under the obvious names (verified) |

**Choice: fixed effects as dummies by default (`fixed_effects="dummies"`), with Koenker's penalty
(`fe_penalty=λ`) and Canay's two-step (`fixed_effects="canay"`) as options. MM-QR is deferred.** Reasons:

1. It is what the published panel growth at risk does (AGLM, verified). A user reproducing IMF work gets the same
   estimator, and the comparison with quantreg is exact (the same LP).
2. Growth-at-risk panels are the T ≫ N case: 10–40 countries, 100–180 quarters. There the dummy estimator's bias is
   small and the penalty's main job, taming many effects in short panels, is not needed *(inferred from the panel
   sizes AGLM and WP 19/36 use)*.
3. It lets the country effects differ by quantile. In a growth-at-risk panel, countries differ in tail risk as well
   as in mean growth, which Canay's location-shift assumption rules out by construction *(inferred)*.
4. MM-QR's location-scale structure is a strong restriction on exactly the distributional shape these models study.
   Its non-crossing property is already delivered by rearrangement. It can be added later as an option if users
   ask (question 4).

Canay's two-step is offered because it is cheap and standard for short panels (house-price or capital-flow panels
of many emerging markets with short histories). Its location-shift assumption is stated in the help and recorded in
provenance.

### 5.3 The panel result and inference

- `at_risk(panel_data, outcome, regressors, …, fixed_effects="dummies")` on a `Dataset` of kind "panel". It returns
  `AtRisk` with `entities`; `quantiles(h, entity=)`, `risk(h, entity=)`, `density(period, h, entity=)` and the
  views take an entity (as `PanelDecomposition` does). The common coefficients are in `summary()`, the effects in
  `fixed_effects(h)`.
- **Bands**: `bootstrap=Bootstrap("block", block_length=4, draws=999)`. The moving-block bootstrap draws the same
  time blocks for every country (AGLM's scheme, verified). It reuses `bootstrap.block_indices` and `run_draws`, with
  a new job that re-solves the quantile LPs. Bands cover the coefficients, the quantiles and the tail measures
  (`coverage=0.9`, AGLM's 90%, verified). Default draws: 999. AGLM's 10,000 is offered, not imposed (question 6).
  The time-series `at_risk` takes the same `bootstrap=`, with one country.
- **Cost.** 11 countries × 170 quarters × 5 quantiles × 12 horizons is 60 LPs of about 1,900 rows. HiGHS solves
  each in well under a second, so a fit takes seconds and 999 bootstrap draws take minutes with `workers` *(inferred:
  to be measured in phase 3)*.

## 6. Financial conditions indices

What the regressions condition on is usually an index. Four kinds are in use. All are in scope for definition, and
the first three are in scope for building.

1. **Principal components by group: the IMF's partitions.** WP 19/36 groups variables into partitions (price of
   risk, macro-financial vulnerabilities or leverage, and other or external conditions), each reduced by PCA or LDA.
   Its "Global FCI" is the first principal component of country FCIs (all verified in the IMF's rendering).
   Proposed: `partitions(data, {"price_of_risk": [...], "leverage": [...], "external": [...]}, method="pca" |
   "lda", outcome=None, standardize=True, sign={"price_of_risk": "+spread"})` → `Partitions`. It returns a
   `Dataset` of indices with each group's loadings, variance shares and provenance. It is built on `factors.PCA`,
   plus:
   - an **EM fill** for series that start late (Stock and Watson's EM for principal components *(the paper is
     unconfirmed: not reachable)*), so that a partition does not shrink to the shortest series. The help says the
     early periods rest on fewer series;
   - **signs** set by a named series (tighter conditions read as higher), not by the largest loading, so an index
     keeps its meaning between vintages;
   - **LDA**: WP 19/36 says only that LDA, unlike PCA, brings GDP growth into the reduction of the financial
     variables (verified; paraphrased). Its technical appendix and the IMF tool's code form the classes from GDP growth
     a year ahead below a country-specific percentile, 0.3 by default (verified; phase 7, choice (gg)).
2. **A dynamic factor index, NFCI-style.** The Chicago Fed's NFCI is a dynamic factor of about a hundred weekly,
   monthly and quarterly indicators of risk, credit and leverage, estimated on an unbalanced panel. The ANFCI purges
   it of current economic conditions (Brave and Butters 2011, 2012 *(unconfirmed: chicagofed.org is refused here)*).
   pymetrix's `DynamicFactor` estimates one factor from monthly and quarterly series with any missing pattern, so a
   monthly NFCI-style index is a recipe, not code: a help topic and an exercise using `DynamicFactor(monthly=…,
   factors=1)`, with the ANFCI-style purge as a regression of each indicator on current growth and inflation first.
   A weekly index needs a weekly state space that `DynamicFactorMQ` does not offer. It is out of scope;
   `nowcast_weekly` already turns weekly series into monthly ones.
3. **The IMF GFSR's partitioned growth at risk** is item 1 applied: partitions as regressors in `at_risk`, with
   their contributions to the predicted quantile (β_j(τ) X_(j,t)) shown in a **Contributions** view, the GFSR-style
   bars of which partition drives the lower tail *(inferred from the use described in WP 19/36; the GFSR chapters
   themselves were not read)*.
4. **Koop and Korobilis's (2014) TVP-FAVAR FCI** (AGLM's index, verified). Scope only: a factor with time-varying
   loadings and a TVP-VAR with the macro variables, estimated with forgetting factors and the Kalman filter. Once the
   forgetting-factor TVP-VAR decided in [network-analysis.md](network-analysis.md) exists, this is about 500 lines and
   6–8 days. It is a later phase; question 8.

## 7. Scenarios

- **The IMF tool's scenario** (verified, WP 19/36): shock the partitions, X̃_(j,t) = X_(j,t)(1 + s_j), or single
  variables, with the baseline coefficients. Recompute the conditional quantiles and refit the skewed t, constrained
  to the mode or not. Correlated shocks come from a user-supplied covariance.
- **Proposed**: `AtRisk.scenario(shift=None, scale=None, set=None, period="latest", horizons=None, mode=None)`
  returns a `ScenarioDensity` (the quantiles, the fitted distribution and the measures for each horizon).
  `AtRisk.scenarios({"baseline": {}, "tight": {"shift": {"nfci": 1.0}}, …})` returns a `ScenarioSet`. `shift`
  adds, `scale` multiplies (the IMF's 1 + s), and `set` replaces a predictor's value at the conditioning date, or
  its path for a term-structure scenario. The keys follow `Scenario`'s `set` and `shift`, so the vocabulary is one.
  `Scenario` itself is not reused: it acts on a model's exogenous paths, and here there is no model to solve.
- **Into `ScenarioSet`**: each scenario's solution is a `Dataset` with one row per horizon and columns for the
  quantiles and measures (`q0.05`, …, `shortfall`, `probability below 0`). So `frame`, `deviations`, `impact`,
  `plot` and the policy-brief template work unchanged. `ScenarioSet` stays in the core
  ([plugin-split.md](plugin-split.md)). One addition: an optional `densities` mapping (scenario → `Predictive` by
  horizon) and a **Densities** view that overlays them, the picture WP 19/36's scenario box shows (a contraction's
  probability rising "to 18 percent from 8 percent", verified).
- **Correlated shocks**: `draws=` and `covariance=`. Draw predictor shocks from N(0, Σ), map each through the
  quantile regressions, and pool. The result is a mixture of the fitted distributions, scored as one `Predictive`
  ("mixture" of skewed t's).
- **Conditioning on a path from another model** (a forecast round's FCI path, a VAR's conditional forecast): `set`
  takes a `Dataset` or `Solution` column, so a macro scenario feeds growth at risk without coupling the two objects
  *(inferred)*.

## 8. Density-forecast evaluation

### 8.1 Out of sample

`AtRisk.backtest(origins=(start, end), window=None, horizons=None)` re-estimates at each origin on data up to it
(expanding, or rolling with `window`) and records each horizon's `Predictive` and the outturn. It returns the
existing `Backtest`, with rows carrying a `Predictive` instead of a mean and standard deviation. To make that work,
`forecasting._density_row` gains a branch for `Predictive`. `Backtest.density_accuracy`, `pit`, `berkowitz`,
`plot_pit`, `losses("crps" | "log score")` and the model comparisons (`giacomini_white`, `model_confidence_set`)
then work as they do for normal and simulated densities. `nowcast_backtest`'s skewed-t scoring moves onto the same
`Predictive` methods. Vintages are taken as `backtest` takes them (`vintages=`).

### 8.2 Tests and scores to add

| Tool | What | Where | Status |
| --- | --- | --- | --- |
| PIT histogram with bands | binned PITs with a binomial (or, beyond one step, block-bootstrap) band for each bin | `Backtest.plot_pit` gains `bands=True` | exists without bands |
| Berkowitz (2001) | Φ⁻¹(PIT) AR(1) likelihood ratio | `stats.density.berkowitz` | exists; one-step only, as its docstring says |
| Knüppel (2015) | raw moments of Φ⁻¹(PIT) (or the PITs) against their values under uniformity, with a HAC covariance so it is valid for h > 1 | `stats.density.knuppel(pit, moments=(1, 2, 3, 4), horizon=h)` | new *(the moments used and the small-sample corrections are unconfirmed: the paper was not reachable)* |
| Rossi and Sekhposyan (2019) | Kolmogorov–Smirnov and Cramér–von Mises statistics on the empirical CDF of the PITs over the unit interval (or a sub-interval, such as the lower tail), with critical values that allow for serial correlation and parameter estimation (a block bootstrap of the PIT sequence) | `stats.density.rossi_sekhposyan(pit, horizon=h, statistic="ks" \| "cvm", interval=(0, 1), draws=, seed=0)` | new *(the critical-value tables and the rolling- versus recursive-window conditions are unconfirmed: the paper was not reachable)* |
| Quantile score | the pinball loss at each estimated level | `stats.evaluation.linlin_loss`, `nowcast_quantile.pinball_loss` | exists |
| Quantile-weighted CRPS (Gneiting and Ranjan 2011) | 2 ∫ QS_τ(y) w(τ) dτ with w = 1 (the CRPS), (1 − τ)² (left tail), τ² (right tail) or τ(1 − τ) (centre) | `Predictive.crps(y, weight="left" \| "right" \| "centre" \| None)` | new; `skewt_crps` is the unweighted case |
| Threshold-weighted CRPS (Gneiting and Ranjan 2011) | ∫ (F(z) − 1{y ≤ z})² u(z) dz with u an indicator of z ≤ r (or a normal CDF weight) | `Predictive.crps(y, threshold=r)` | new; scoringrules (Python) and scoringRules' "Weighted scoringRules" vignette (R) as oracles (verified that both offer it) |
| Coverage of the 5% quantile | hits = 1{y < Q(0.05)}: Kupiec and Christoffersen | `stats.evaluation.christoffersen(hits, coverage=0.95)` | exists; the help gains a one-sided example |
| Dynamic quantile test (Engle and Manganelli 2004) | hits regressed on their lags and the quantile | moved from `pymetrix_finance.risk` to `stats.evaluation.dynamic_quantile`, with `kupiec`; the plugin imports them from the core | exists in the plugin |
| Tail-focused comparisons | Giacomini–White or Diebold–Mariano on quantile scores or weighted CRPS | `giacomini_white(loss1, loss2, horizon)` | exists |

Tests valid only for one-step forecasts (Berkowitz, Christoffersen's independence part) warn when given h > 1, as
`Backtest.evaluation` already notes in its table.

## 9. Benchmarks (later)

- **BVAR with stochastic volatility.** Carriero, Clark and Marcellino find that BVARs with stochastic volatility
  rival quantile regressions for tail risk, with variants that add fat tails, outliers or financial conditions to
  the volatilities *(the paper, its year (2022 or later) and its variants are unconfirmed: not reachable)*. The core's
  `BVARSV` has the Cogley–Sargent model with a Minnesota prior and Carriero, Clark and Marcellino's 2019 sampler
  (cited in its docstring), but no forecast (verified). Needed: `FittedBVARSV.predictive_draws(data, span, draws,
  seed=0)`, simulating the log volatilities forward along their random walks and then the VAR (about 150 lines,
  2–3 days). That alone makes it a benchmark through `Backtest`. Their outlier and fat-tail variants are out of scope
  unless asked.
- **A location-scale GARCH benchmark** (in the spirit of Brownlees and Souza 2021, who backtest growth at risk
  against GARCH-type models *(unconfirmed: not reachable)*): an `Equation` with the predictors in the mean, fitted
  by the core's `GARCH` method with skewed-t errors. Its predictive distribution at h is simulated (`draws`). This is
  a recipe and a help example, plus `Predictive("draws")` scoring; little new code.
- **Bayesian quantile regression** (asymmetric Laplace likelihood, Gibbs sampler with Kozumi–Kobayashi's mixture
  *(unconfirmed: not reachable)*): `Quantile(method="bayes")`, with posterior draws feeding bands on the quantiles and
  tail measures. bayesQR 2.4 (CRAN, GPL, verified) is its oracle. About 500 lines, 5–7 days.

## 10. Where it sits: core, not `pymetrix-macro`

- **Today**: `growth_at_risk` and `commands.projections` are not in any of plugin-split's candidate groups A–K
  (`scripts/plugin_split_groups.py`'s `GROUPS`, verified). They are core modules that the nowcasting group (E) uses.
  plugin-split lists `growth_at_risk` among group E's "group uses" (verified). `nowcast_quantile` imports
  `MATCHED`, `_Z`, `_standard_cdf`, `fit_skewt`, `skewt_pdf`, `skewt_quantiles` and `skewt_shortfall` from it
  (verified).
- **`pymetrix-macro`** (decided, after 0.1.0a24) takes group B less the equation-system engine: DSGE solution,
  estimation, identification, policy, model files and `sweep` (verified). Growth at risk is none of these. It is a
  reduced-form forecasting estimator, used by financial-stability and forecasting staff rather than by modelling
  teams.
- **The owner's rule** ("new domain toolkits start as plugins") is about new domains. This note extends a core
  estimator. It reuses core quantile regression, forecast evaluation, bootstrap, factor models and scenario sets,
  and adds no dependency. Group E's assessment applies word for word: "every addition leans further on the core…
  it adds no dependency… central-bank users, the core's main audience, expect it".
- **Recommendation: the core**, all of it, including panels, FCIs and evaluation. If growth at risk moved to
  `pymetrix-macro`, the core's `nowcast_quantile` would depend on a plugin, which the split forbids, or would have to
  carry its own copy of the skewed t. The parts that are generic (the `Predictive` value, sparse quantile LPs,
  Knüppel and Rossi–Sekhposyan tests, the dynamic quantile test) are core infrastructure in any case. Two things
  would go elsewhere. Systemic-risk measures (CoVaR, SRISK) belong to `pymetrix-finance`, as
  [network-analysis.md](network-analysis.md) section 6 already places them. A future macroprudential toolkit (stress
  tests, policy calibration on growth at risk) would be a plugin of its own if it is ever scoped.
- Fence (plugin-split stage 0): the new modules import nothing from the moving `models` modules, and a test of the
  allowed importers keeps it so.

## 11. What core needs, and validation

### 11.1 Core additions

All additive, no new required dependency (SciPy's HiGHS and `scipy.sparse` are already used):

1. `growth_at_risk`: `at_risk`, `AtRisk` (with `GrowthAtRisk` as its subclass), the measures, `term_structure`,
   `probability`, `risk`, `fixed_effects`, `scenario`, `scenarios`, `backtest`; `fit=` and `mode=`.
2. `estimation.quantile`: `Quantile(solver="highs", restrictions=, bounds=)`, the sparse LP moved from `quantile_var`
   (which then imports it), panel dummies and the Koenker penalty, Canay's two-step; a quantile-regression bootstrap
   job beside `regression_draws`.
3. `stats.density`: `Predictive` with weighted CRPS, `knuppel`, `rossi_sekhposyan`. `stats.evaluation`:
   `dynamic_quantile` and `kupiec` (from the finance plugin, which then imports them).
4. `forecasting`: `Backtest` rows from a `Predictive`; `plot_pit(bands=True)`.
5. `factors` (or a small `fci` module): `partitions`, EM-filled PCA, LDA.
6. `sweeps.ScenarioSet`: optional `densities` and the Densities view.
7. `bvar_sv`: `predictive_draws` (phase 6).
8. Result types complete in the sense of `tests/test_completeness.py`: provenance, `summary()`, views, gallery
   builders (`tests/_gallery.py`), an icon for `AtRisk` (removing `GrowthAtRisk`'s allowance), command IDs in
   `tests/fixtures/command_ids.json`, help topics (`at-risk`, `panel-growth-at-risk`, `financial-conditions`,
   `density-evaluation`), lines in `docs/guide.md`, `docs/features.md`, `docs/validation.md`, and `docs/defaults.md`
   (5% level, 90% bands, 999 draws, block length 4).
9. Dialogs: the Growth at risk dialog becomes **At risk…** (variable, tail, target, horizons, quantiles, fit,
   restrictions, fixed effects, bootstrap; its ID and schema migration kept). It is joined by **Financial conditions
   partitions…** (Statistics → Factors), **At-risk scenario…** and **At-risk backtest…** (Next ▸ from an `AtRisk`
   window), and **Density calibration tests…** (Evaluate, on a `Backtest`). Views of `AtRisk`: Summary
   (coefficients by quantile and horizon, with bands), Quantile process, Fan, Densities (ridge by date), Term
   structure, Risk (measures), Contributions (partitions), Fit (knot gaps), Scenarios, Provenance, Bootstrap.

### 11.2 Validation

Each check is a test marked `@pytest.mark.reference(...)`, so it joins the validation register.

1. **Identities.** The skewed t's quantiles, shortfall, longrise and entropies against quadrature and SciPy root
   finding (1e-6). Longrise of y equals minus the shortfall of −y, with α → −α (the reflection), to 1e-8. The
   weighted CRPS against direct integration of the threshold form. A panel fit with N = 1 equals the time-series
   fit. The dummy LP equals a pooled LP on explicitly built dummies. Canay's two-step by hand. Rearranged quantiles
   never cross. Every existing growth-at-risk and quantile-nowcast test passes bit for bit with the default solver.
2. **quantreg 6.1** (R; GPL-2 | GPL-3; published 10 March 2025, verified). `rq(…, method = "br")` for each quantile
   and horizon: objective values to 1e-8, coefficients to 1e-6 where unique. Constrained fits against `rq.fit.fnc`
   (linear inequality constraints, verified in its help). Panel dummies against `rq` with `factor(country)`. The
   Koenker penalty against `rq.fit.lasso` with λ zero except on the dummies. Bootstrap draws against `boot.rq` with
   the same resampling indices passed as `U`. Its help says `U` is "NOT intended as a user specified input" (verified), so whether it is honoured when
   passed directly is *(unconfirmed)*; if not, the comparison is of bootstrap distributions, not draws. Recorded with Rscript; R 4.3.3 is installed in this environment but
   quantreg is not, and CRAN is reachable to install it.
3. **atRisk 0.2.0** (R; GPL-3; published 14 January 2025; imports quantreg and sn; verified). Its `data_US`
   (quarterly annualised GDP growth and the NFCI, 1973Q1–2020Q1, 189 rows, sources named as the Chicago Fed and
   FRED, verified in its help) and its `data_param_histo_US` (188 × 4 skewed-t parameters for one-quarter-ahead
   growth on the lagged NFCI, quantiles 5/25/75/95, verified in its help) form a recorded oracle for ABG's US case
   at h = 1 with the NFCI alone. Note that atRisk's examples use growth *h quarters ahead*, not the average over h,
   so the comparison uses `target="point"` (identical at h = 1). The parameters are compared on the quantiles they
   imply (1e-3), since two optimisers can reach different (α, ν) for nearly the same quantiles. GPL code is not
   read or copied; only its outputs are recorded.
4. **ABG's published US figures.** Built from FRED's current GDPC1 and NFCI (the NFCI is on FRED, so the Chicago
   Fed's site is not needed) and checked against the paper's stated findings, since it prints no coefficient tables
   (verified). A live check, run weekly where FRED is keyed (phase 7, choice (kk)).
5. **Inflation at risk.** López-Salido and Loria's sample (1973Q1–2019Q1, verified) and figure 2's quantile slopes.
   Their GZ credit spread is on www.federalreserve.gov (`ebp_csv.csv`: `gz_spread`, `ebp`, monthly from January 1973,
   verified). Core CPI (CPILFESL), unemployment (UNRATE), the CBO NAIRU (NROU) and import prices
   (B021RG3Q086SBEA) are FRED series (their appendix A, verified); their survey expectations are not public, so a
   stand-in shortens the sample to 1982Q1. A live check with figure 2's printed slopes (phase 7, choice (kk)).
6. **IMF examples.** WP 19/36's box 8 numbers (mode 2.1%, 5% growth at risk −0.7% four quarters ahead, the 8% to 18%
   contraction probability in its scenario, verified in the IMF's rendering) cannot be reproduced without the
   country's data, which the paper does not give *(inferred)*. They serve as a qualitative check in the help, not as
   a test. AGLM's FCI coefficients for the 5th percentile (h = 2: −0.864, h = 4: −0.739, …, h = 12: 0.236, verified
   in the IMF's rendering) need their TVP-FAVAR FCIs, which are not published *(unconfirmed)*, so they are likewise a
   qualitative check.
7. **Panel cross-checks.** pqrfe 1.3 (GPL-2 | GPL-3, published 8 December 2025, verified) for the penalised fixed
   effects. alqrfe 1.3 (adaptive lasso) needs R ≥ 4.4.0 (verified), above this environment's R. lqmm (random
   effects) is a different model and is not used.
8. **Scores and calibration.** scoringRules 1.1.3 (R; GPL-2 | GPL-3, published 18 September 2024, verified) and
   scoringrules 0.12.0 (Python, Apache-2.0, Python ≥ 3.12, verified): CRPS, threshold-weighted CRPS and quantile
   scores of the same distributions to 1e-8, run where they install (as spreg is). Knüppel's and Rossi–Sekhposyan's
   tests: size and power in a Monte Carlo (correct and miscalibrated skewed-t forecasts, h = 1 and 4), and the
   published critical values where they can be had. No CRAN package implements either (searched, verified), and the
   authors' code was not reachable *(unconfirmed)*.
9. **Recovery.** A location-scale data-generating process with known conditional quantiles (as
   `tests/test_growth_at_risk.py`'s `_data` already uses): the fitted measures converge as T grows, panel fixed
   effects with country-specific scale are recovered, and 90% block-bootstrap bands cover in a small Monte Carlo.

## 12. Phases and size

Rough figures for one developer who knows the codebase; tests about as much again.

| Phase | What | Lines | Days |
| --- | --- | --- | --- |
| 1 | `at_risk` and `AtRisk` (targets, tails, threshold probabilities, longrise, entropies, moments, term structure, `fit=` with skew normal, normal and interpolated, `mode=`, any matched quantiles); `GrowthAtRisk` as subclass with old projects loading; sparse HiGHS `Quantile(solver=, restrictions=, bounds=)`; `Predictive`; views, dialog, help; checks 1–3 and 9 (time series) | 900 | 7–10 |
| 2 | Inference and evaluation: the quantile bootstrap job and bands; `AtRisk.backtest`; `Backtest` rows from `Predictive`; PIT bands, Knüppel, Rossi–Sekhposyan, weighted CRPS; `dynamic_quantile` and `kupiec` into the core; dialogs; checks 2 (bootstrap), 8 | 1,300 | 10–14 |
| 3 | Panels: dummies, Koenker penalty, Canay; entity views; the shared-block bootstrap; checks 2 (panel), 7, 9 (panel) | 1,000 | 9–13 |
| 4 | FCIs: `partitions` (PCA with EM fill, LDA, signs), the Contributions view; the NFCI-style recipe and exercise on `DynamicFactor`; the Global FCI | 700 | 6–9 |
| 5 | Scenarios: `scenario`, `scenarios` into `ScenarioSet`, the Densities view, correlated-shock mixtures; dialog | 500 | 4–6 |
| 6 | Benchmarks: `FittedBVARSV.predictive_draws`, the GARCH recipe, Bayesian quantile regression; check against bayesQR | 1,200 | 12–16 |
| 7 | LDA partitions (once checked, question 7); checks 4 and 5 as live checks against FRED | 400 | 3–4 |
| **Total** | | **about 5,600** | **about 48–68** |

Phases 1 and 2 are useful alone: any variable at risk, with honest out-of-sample evaluation. Phase 3 needs phase 1's
LP and phase 2's bootstrap job; phases 4 and 5 need only phase 1. Checks 4 and 5 run when FRED is keyed, in any
phase. A Koop–Korobilis TVP-FAVAR FCI (section 6, item 4) would add about 500 lines and 6–8 days after the
forgetting-factor TVP-VAR. MM-QR, if wanted (question 4), about 250 lines and 3–4 days.

## 13. Risks

- **Few tail observations.** With 180 quarters a 5% quantile rests on about nine points below it, and the skewed t's
  degrees of freedom are weakly identified. Mitigation: bands by default in the dialog. The Fit view flags
  periods. The help says so (as `FitGrowthAtRisk`'s docstring already does).
- **Overlapping targets.** Averages over h periods overlap, so kernel standard errors understate uncertainty for
  h > 1. Mitigation: block-bootstrap bands with block length at least h, stated in the summary's notes.
- **Non-unique quantile solutions and solver differences.** statsmodels' IRLS and HiGHS can differ in the last
  digits or on flat stretches of the objective. Mitigation: the default solver is unchanged, comparisons are on
  objective values, and the solver used is recorded in provenance.
- **Data access.** NFCI and FRED are unreachable here, and the IMF's country data are not published. The headline
  replication (ABG) runs only where FRED is keyed. Until then atRisk's recorded outputs stand in. The NFCI's terms
  of reuse were not read *(unconfirmed)*, so no NFCI data are committed to the repository until they are (question 9).
- **Literature drift.** The IMF tool, AGLM's published version and the newer evaluations (Brownlees and Souza;
  Carriero, Clark and Marcellino) could not be read. Each phase starts by reading the PDFs for its section, and the
  help cites only what was checked.
- **Scope creep into macroprudential policy.** Stress-test calibration and policy rules on growth at risk are not
  in this note; a request for them is a new note and probably a plugin.
- **Backward compatibility.** `GrowthAtRisk`'s fields, its `at_risk` method and the recorded call stay. A test opens
  a 0.1.0a23 project and replays its step.

## 14. Open questions for the owner

1. **Core or plugin?** *Decided (owner, 21 December 2026): the core.* *Recommendation:* the core, for the reasons in section 10. Nowcasting (group E) imports it, it
   adds no dependency, and `pymetrix-macro` is the DSGE stack.
2. **Name of the general function.** *Decided (owner, 21 December 2026): `at_risk` replaces `growth_at_risk`; see Decisions.* `at_risk(...)` beside `growth_at_risk(...)`, or a more descriptive
   `quantile_projections(...)`? *Recommendation:* `at_risk`, the literature's and atRisk's name. Keep
   `growth_at_risk` as its preset, keep the module name, and add `risk()` on the result for the full table.
3. **Upper tail by default for some variables?** *Decided (owner, 21 December 2026): as recommended.* *Recommendation:* no automatic choice. `tail="lower"` by default,
   with the dialog suggesting "upper" or "both" for inflation and unemployment. A wrong guess would mislabel a
   result.
4. **Panel estimator.** *Decided (owner, 21 December 2026): as recommended.* *Recommendation:* dummies by default, the Koenker penalty and Canay's two-step as options,
   MM-QR deferred until a user asks (section 5.2).
5. **Distribution fits.** *Decided (owner, 21 December 2026): as recommended.* *Recommendation:* skewed t (default), skew normal, normal and interpolated in phase 1.
   Kernel smoothing of quantiles later if users ask.
6. **Bootstrap default draws.** *Decided (owner, 21 December 2026): as recommended.* *Recommendation:* 999 (the engine's usual), with AGLM's 10,000 one setting away.
   Record both in `docs/defaults.md`.
7. **LDA partitions.** *Decided (owner, 21 December 2026): as recommended.* Ship LDA only after its outcome classes are checked against the full WP 19/36 appendix, or ship
   it now with a documented tercile rule? *Recommendation:* ship PCA in phase 4 and LDA once checked. *Done in
   phase 7:* checked against the IMF tool's technical appendix and code, which use a 0.3 cutoff, not a tercile.
8. **The Koop–Korobilis TVP-FAVAR FCI.** *Decided (owner, 21 December 2026): as recommended.* Build after the forgetting-factor TVP-VAR, or leave as scope?
   *Recommendation:* leave as scope until a user asks. PCA partitions cover the IMF's country tool, and AGLM found
   PCA results qualitatively similar (verified in the IMF's rendering of WP 18/180).
9. **Test data.** *Decided (owner, 21 December 2026): as recommended.* Commit the US GDP and NFCI series (about 190 numbers) as a fixture, or keep only recorded outputs and
   build inputs where FRED is keyed? *Recommendation:* recorded outputs only, until the Chicago Fed's terms are read.
   The GZ spread and EBP from federalreserve.gov can be committed once its terms are read too.
10. **Approaching the IMF.** *Decided (owner, 21 December 2026): as recommended.* Ask the authors of the GaR tool for its Python version and licence? *Recommendation:* no,
    consistent with the DSA decision not to approach the institutions for now. The papers suffice.

## References

- Adrian, T., N. Boyarchenko and D. Giannone (2019), "Vulnerable growth", *American Economic Review* 109(4),
  1263–1289 (as cited in pymetrix's help topic `growth-at-risk` and atRisk's description). *(Not read: unreachable.)*
- Adrian, T., F. Grinberg, N. Liang and S. Malik (2018), "The term structure of growth-at-risk", IMF Working Paper
  18/180, 2 August 2018 (page and the IMF's rendering read on imf.org). Published in *American Economic Journal:
  Macroeconomics* (2022) *(unconfirmed)*.
- Alter, A. and E. M. Mahoney (2020), "Household debt and house prices-at-risk: a tale of two countries", IMF Working
  Paper *(unconfirmed: number and text not reached)*.
- Azzalini, A. and A. Capitanio (2003), "Distributions generated by perturbation of symmetry with emphasis on a
  multivariate skew t-distribution", *JRSS B* 65(2), 367–389 (as cited in pymetrix's help).
- Berkowitz, J. (2001), "Testing density forecasts, with applications to risk management", *Journal of Business and
  Economic Statistics* 19(4) (as cited in `stats.density`). *(Not read.)*
- Brave, S. and R. A. Butters (2011), "Monitoring financial stability: a financial conditions index approach",
  *Economic Perspectives* (Federal Reserve Bank of Chicago) 35(1) *(unconfirmed: chicagofed.org refused)*.
- Brownlees, C. and A. B. M. Souza (2021), "Backtesting global Growth-at-Risk", *Journal of Monetary Economics* 118
  *(unconfirmed: not reachable)*.
- Canay, I. A. (2011), "A simple approach to quantile regression for panel data", *Econometrics Journal* 14(3).
  *(Not read.)*
- Carriero, A., T. E. Clark and M. Marcellino (2019), "Large Bayesian vector autoregressions with stochastic
  volatility and non-conjugate priors", *Journal of Econometrics* 212(1) (as cited in pymetrix's help).
- Carriero, A., T. E. Clark and M. Marcellino, "Capturing macroeconomic tail risks with Bayesian vector
  autoregressions" *(unconfirmed: title, year and journal not reachable)*.
- Chernozhukov, V., I. Fernández-Val and A. Galichon (2010), "Quantile and probability curves without crossing",
  *Econometrica* 78(3) (as cited in pymetrix's help).
- Christoffersen, P. F. (1998), "Evaluating interval forecasts", *International Economic Review* 39(4) (as cited in
  `stats.evaluation`). *(Not read.)*
- Engle, R. F. and S. Manganelli (2004), "CAViaR: conditional autoregressive value at risk by regression quantiles",
  *Journal of Business and Economic Statistics* 22(4) (as cited in `pymetrix_finance.risk`). *(Not read.)*
- Gelos, G., L. Gornicka, R. Koepke, R. Sahay and S. Sgherri (2019, 2022), "Capital flows at risk: taming the ebbs
  and flows", IMF Working Paper 19/279; *Journal of International Economics* (2022) *(unconfirmed: not reachable)*.
- Gneiting, T. and R. Ranjan (2011), "Comparing density forecasts using threshold- and quantile-weighted scoring
  rules", *Journal of Business and Economic Statistics* 29(3) (cited in `nowcast_quantile.skewt_crps`). *(Not read.)*
- IMF (2017, 2019), *Global Financial Stability Report*, October 2017 chapter 3 and April 2019 chapter 2 (growth at
  risk; house prices at risk) *(unconfirmed: not read)*.
- Kato, K., A. F. Galvao and G. V. Montes-Rojas (2012), "Asymptotics for panel quantile regression models with
  individual effects", *Journal of Econometrics* 170(1). *(Not read.)*
- Knüppel, M. (2015), "Evaluating the calibration of multi-step-ahead density forecasts using raw moments", *Journal
  of Business and Economic Statistics* 33(2). *(Not read.)*
- Koenker, R. (2004), "Quantile regression for longitudinal data", *Journal of Multivariate Analysis* 91(1).
  *(Not read.)*
- Koenker, R. and P. Ng (2005), "Inequality constrained quantile regression", *Sankhyā* 67(2) (as cited in FEDS
  2020-013, footnote 13).
- Koop, G. and D. Korobilis (2014), "A new index of financial conditions", *European Economic Review* 71 (as cited in
  WP 18/180).
- López-Salido, D. and F. Loria (2020), "Inflation at risk", Finance and Economics Discussion Series 2020-013, Board
  of Governors of the Federal Reserve System, doi:10.17016/FEDS.2020.013 (page and full paper read on
  www.federalreserve.gov). A later journal version *(unconfirmed)*.
- Machado, J. A. F. and J. M. C. Santos Silva (2019), "Quantiles via moments", *Journal of Econometrics* 213(1).
  *(Not read.)*
- Mitchell, J., A. Poon and D. Zhu (2024), "Constructing density forecasts from quantile regressions: multimodality
  in macrofinancial dynamics", *Journal of Applied Econometrics* *(unconfirmed: not reachable)*.
- Prasad, A., S. Elekdag, P. Jeasakul, R. Lafarguette, A. Alter, A. X. Feng and C. Wang (2019), "Growth at risk:
  concept and application in IMF country surveillance", IMF Working Paper 19/36, 21 February 2019,
  doi:10.5089/9781484397015.001 (page and the IMF's rendering read on imf.org). Its technical appendix, Lafarguette
  (2019), was not reached.
- Rossi, B. and T. Sekhposyan (2019), "Alternative tests for correct specification of conditional predictive
  densities", *Journal of Econometrics* 208(2). *(Not read.)*
- Stock, J. H. and M. W. Watson (2002), "Macroeconomic forecasting using diffusion indexes", *Journal of Business and
  Economic Statistics* 20(2) (the EM fill for principal components). *(Not read.)*

Packages (CRAN and PyPI pages read 3 December 2026): quantreg 6.1 (GPL-2 | GPL-3) and its help files (`rq.fit.fnc`,
`rq.fit.lasso`, `boot.rq`, `rearrange`, `dynrq`); atRisk 0.2.0 (GPL-3) and its help files (`f_compile_quantile`,
`f_distrib`, `f_ES`, `f_VaR`, `f_histo_RM`, `f_nadaraya_watson_quantile`, `data_US`, `data_euro`,
`data_param_histo_US`); sn 2.1.3 (GPL-2 | GPL-3); scoringRules 1.1.3 (GPL-2 | GPL-3); pqrfe 1.3 and alqrfe 1.3
(GPL-2 | GPL-3); distfromq 1.0.4 (GPL ≥ 3); esreg 0.6.3 (GPL-3); BVAR 1.0.5 (GPL-3); stochvol 3.2.9; bayesQR 2.4;
scoringrules 0.12.0 (Python, Apache-2.0); quantile-forest 1.5.0 (Python, Apache-2.0). rqpd and qrpanel are not on
CRAN and have no CRAN archive (verified). No PyPI project is named growth-at-risk, growthatrisk or atrisk
(verified). Data: the excess bond premium and GZ spread CSV on www.federalreserve.gov (read). Not reachable from
this environment: aeaweb.org, openicpsr.org, chicagofed.org, FRED (fred.stlouisfed.org, api.stlouisfed.org) and
www.elibrary.imf.org.
