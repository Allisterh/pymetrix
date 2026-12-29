# Replication gallery

Well-known published results reproduced end to end with pymetrix: the paper's data, the method as the paper runs it,
and a table of the published value, pymetrix's value and the difference. Each has a notebook in
[examples/replications](../examples/replications/README.md) and a test, `tests/test_replication_<name>.py`, that
asserts the same numbers within a stated tolerance on every change, offline. The tests are also rows of the
[validation register](reference/validation-register.md).

Two kinds of reference are used, and each row says which. Most entries compare against tables published in a paper,
book or manual. Nine compare against the printed output of the reference software for the method, where that output
is the accepted benchmark or the only complete printed record (Dynare for Smets and Wouters; Bai and Perron's own
GAUSS program; the GARCH benchmark as rugarch and fGarch record it; quantreg, mlogit and NLOGIT as their authors
print them; Stata's xtpoisson and xtnbreg as their manuals print them): those check that pymetrix computes what the
established program computes, not that it matches a paper.

**Run weekly against fetched data.** Twelve entries cannot keep their data in the repository (a licence that does
not allow it, none stated, or too large), so their tests skip in the everyday test runs: Smets and Wouters, Haldane
and McMahon (the sketch), Hansen, McMahon and Prat, Arellano and Bond, Blundell and Bond, the GARCH benchmark, Train
and Croissant, Greene's two on Mroz's data (probit and logit; Heckman's selection model), Greene's count models, and
Stata's xtpoisson and xtnbreg examples. The `replication-data` workflow (`.github/workflows/replication-data.yml`,
Mondays and on demand) fetches their data with `examples/replications/fetch_data.py`, as the notebooks do, and runs
their tests against it. A source that is down leaves its entry's tests skipped, with the reason in the run's
summary; a file pinned by SHA-256 that comes back different fails the run.
`python examples/replications/fetch_data.py --list` gives each entry's sources and pins, and a local run of the
script fetches them all.

A result that does not match is recorded as a documented difference, with its cause, rather than tuned away. An entry
labelled **Sketch** is not a replication: the paper does not publish what a replication would need (its tools, text,
variable definitions or samples), so the entry redoes the analysis under stated assumptions and shows how close that
comes.

| Entry | Compared against | Checked | How close |
| --- | --- | --- | --- |
| [Hamilton (1989): Markov-switching US GNP](../examples/replications/hamilton_1989.ipynb) | Published table | every change | Table I within 0.0012; Hansen's (1992) re-estimate to every printed digit ([details](#hamilton-1989)) |
| [Durbin and Koopman (2012): the Nile local level model](../examples/replications/durbin_koopman_nile.ipynb) | Published table | every change | Both variances within rounding, on a flat likelihood ([details](#durbin-koopman-nile)) |
| [Gürkaynak, Sack and Wright (2007): the Treasury yield curve](../examples/replications/gsw_2007.ipynb) | Published data | every change | Yields and forwards within rounding on all ten days ([details](#gsw-2007)) |
| [Federal Reserve Board (2018): Taylor-type rules](../examples/replications/fed_policy_rules_2018.ipynb) | Published table | every change | Within rounding in 140 of 141 quarters; one documented difference ([details](#fed-policy-rules-2018)) |
| [Card (1995): college proximity as an instrument](../examples/replications/card_1995.ipynb) | Published table | every change | Wooldridge's to the three printed decimals; R's to seven ([details](#card-1995)) |
| [Zellner (1962): seemingly unrelated regressions](../examples/replications/zellner_1962.ipynb) | Published table | every change | All 24 coefficients and standard errors to the printed four decimals ([details](#zellner-1962)) |
| [Johansen and Juselius (1990): Danish money demand](../examples/replications/johansen_juselius_1990.ipynb) | Published table | every change | Every printed number but two λ-max statistics, which differ by a unit in the last decimal (documented) ([details](#johansen-juselius-1990)) |
| [IMF QNA Manual (2017): benchmarking Examples 6.2 and 6.3](../examples/replications/imf_qna_benchmarking.ipynb) | Published table | every change | Every quarter within rounding; an erratum found in the manual ([details](#imf-qna-benchmarking)) |
| [Smets and Wouters (2007): a medium-scale DSGE model](../examples/replications/smets_wouters_2007.ipynb) | Software output (Dynare) | weekly, data fetched | The log posterior to Dynare's printed decimals ([details](#smets-wouters-2007)) |
| [Bai and Perron (2003): breaks in the US real interest rate](../examples/replications/bai_perron_2003.ipynb) | Software output (the authors' GAUSS) | every change | Every break date; sums of squares to eight decimals ([details](#bai-perron-2003)) |
| [The GARCH benchmark: Bollerslev and Ghysels's DEM/GBP returns](../examples/replications/bollerslev_ghysels_1996.ipynb) | Software output (rugarch, fGarch) | weekly, data fetched | Estimates to five or more significant digits ([details](#bollerslev-ghysels-1996)) |
| [Arellano and Bond (1991): UK employment, Table 4](../examples/replications/arellano_bond_1991.ipynb) | Published table | weekly, data fetched | 40 values as printed; the two-step m2 differs (documented) ([details](#arellano-bond-1991)) |
| [Blundell and Bond (1998): system GMM, Table 4](../examples/replications/blundell_bond_1998.ipynb) | Published table (DPD manual); xtabond2's output | weekly, data fetched | To the printed digits; the published system column cannot be reproduced (documented) ([details](#blundell-bond-1998)) |
| [Quantile regression on Engel's food expenditure](../examples/replications/koenker_engel.ipynb) | Software output (quantreg) | every change | Every number compared to the printed digits; its confidence intervals not compared ([details](#koenker-engel)) |
| [Train and Croissant: logit and mixed logit exercises](../examples/replications/train_croissant_logit.ipynb) | Software output (mlogit) | weekly, data fetched | Logits to the seventh decimal; the mixed logit within simulation error ([details](#train-croissant-logit)) |
| [Greene: probit and logit on Mroz (1987)](../examples/replications/greene_mroz.ipynb) | Software output (NLOGIT) | weekly, data fetched | To half a unit in the last printed digit; the partial effects' standard errors to a unit ([details](#greene-mroz)) |
| [Greene: Heckman's selection model on Mroz (1987)](../examples/replications/greene_heckman.ipynb) | Software output (NLOGIT) | weekly, data fetched | Two steps to every printed digit; maximum likelihood to a unit ([details](#greene-heckman)) |
| [Greene (2008): count models for doctor visits](../examples/replications/greene_count.ipynb) | Published table; NLOGIT output | weekly, data fetched | Table 2 to a unit (two misprints noted); NLOGIT's output to half a unit; Vuong's -1.63; a Murphy-Topel two-step ([details](#greene-count)) |
| [Stata's xtpoisson: panel Poisson models of ship accidents](../examples/replications/xtpoisson_ships.ipynb) | Software output (Stata) | weekly, data fetched | Both models' log likelihoods, rate ratios, standard errors and Wald tests to the printed digits ([details](#xtpoisson-ships)) |
| [Stata's xtnbreg: panel negative binomial models of airline incidents](../examples/replications/xtnbreg_airacc.ipynb) | Software output (Stata) | weekly, data fetched | Both models' log likelihoods and Wald tests to the printed digits, rate ratios and standard errors to 5e-6; one documented difference: Stata stops short of the maximum in the fixed-effects constant ([details](#xtnbreg-airacc)) |
| [**Sketch:** Haldane and McMahon (2018): central bank communication](../examples/replications/haldane_mcmahon_2018.ipynb) | Sketch (no published inputs) | weekly, data fetched | Grades within a quarter of a grade; Table 1's signs as published ([details](#haldane-mcmahon-2018)) |
| [Hansen, McMahon and Prat (2018): transparency at the FOMC](../examples/replications/hansen_mcmahon_prat_2018.ipynb) | Published table, in part | weekly, data fetched | Partial: the sample as published; six of eight transparency coefficients with the published sign ([details](#hansen-mcmahon-prat-2018)) |

## The entries

Each entry's method in pymetrix, its data and the full account of how close it comes.

### Hamilton (1989), Markov-switching model of US GNP {#hamilton-1989}

**Method in pymetrix.** `MarkovSwitching(ar=4)`, the mean switching.

**Data.** Hamilton's GNP series (statsmodels' copy; BEA, public domain), in the repository.

**How close.** Table I within 0.0012 (a unit or so in the last printed decimal); Hansen's (1992) re-estimate, log likelihood included, to every printed digit.

[The notebook, with its results](../examples/replications/hamilton_1989.ipynb).

### Durbin and Koopman (2012), the Nile local level model {#durbin-koopman-nile}

**Method in pymetrix.** `UnobservedComponents(trend="local level")`.

**Data.** The Nile flow (`Dataset.example("nile")`, public domain).

**How close.** Both variances within a unit and 0.2 of the printed values (15099, 1469.1): the likelihood is flat there, under 1e-9 apart.

[The notebook, with its results](../examples/replications/durbin_koopman_nile.ipynb).

### Gürkaynak, Sack and Wright (2007), the Fed's Treasury yield curve {#gsw-2007}

**Method in pymetrix.** finance plugin's `yield_curve(model="svensson")`.

**Data.** Ten days of the Board's published curve (public domain), in the repository.

**How close.** Zero-coupon yields, forwards and par yields within 0.00005 (rounding) on all ten days; parameters back from the yields within 0.001 where the two decays differ.

[The notebook, with its results](../examples/replications/gsw_2007.ipynb).

### Federal Reserve Board (2018), Taylor-type policy rules {#fed-policy-rules-2018}

**Method in pymetrix.** `policy_rules`, with a custom first-difference rule.

**Data.** ALFRED's vintage of 24 January 2018 (BEA, CBO; public domain), in the repository.

**How close.** First-difference rule within 0.01 (rounding) in all 70 quarters; balanced approach within 0.01 in 70 of 71, **documented difference** of 0.022 in 2017Q3 (the Board's gap for that quarter is older than the vintage). r* (Blue Chip, proprietary) is backed out of the Taylor column.

[The notebook, with its results](../examples/replications/fed_policy_rules_2018.ipynb).

### Card (1995), college proximity as an instrument {#card-1995}

**Method in pymetrix.** `IV(endog=["educ"], instruments=["nearc4"])`, `OLS()`.

**Data.** Card's NLS men (`Dataset.example("card")`, NCSA licence).

**How close.** Wooldridge's Example 15.4 to the printed three decimals; R's output to seven.

[The notebook, with its results](../examples/replications/card_1995.ipynb).

### Zellner (1962), seemingly unrelated regressions {#zellner-1962}

**Method in pymetrix.** `System(...).fit(method=SUR())`, `OLS()`.

**Data.** Grunfeld's data, General Electric and Westinghouse (`Dataset.example("grunfeld")`, public domain).

**How close.** All 24 coefficients and standard errors in Theil's (1971) tables to the printed four decimals.

[The notebook, with its results](../examples/replications/zellner_1962.ipynb).

### Johansen and Juselius (1990), Danish money demand {#johansen-juselius-1990}

**Method in pymetrix.** `VECM(deterministic="ci", seasons=4)`, `johansen(..., seasons=4, restricted_constant=True)`.

**Data.** The Danish data (statsmodels' copy, public domain), in the repository.

**How close.** Against the article (Tables 2 and 3, p. 183): the eigenvalues to the four printed decimals, the cointegrating vector and its constant to two, the adjustment weights to three, all four trace statistics and two maximal-eigenvalue statistics to two. **Documented difference:** for the other two maximal-eigenvalue statistics, pymetrix gives the values implied by the eigenvalues printed in Table 2, which differ from those printed in Table 3 by a unit in the last decimal.

[The notebook, with its results](../examples/replications/johansen_juselius_1990.ipynb).

### IMF Quarterly National Accounts Manual (2017), Examples 6.2 and 6.3 {#imf-qna-benchmarking}

**Method in pymetrix.** `TemporalDisaggregation(method="denton")`, `method="cholette-dagum"`.

**Data.** The examples' printed inputs.

**How close.** Every benchmarked quarter within 0.05 (rounding); found an erratum in the manual (0.8 printed for the AR parameter, 0.84 used).

[The notebook, with its results](../examples/replications/imf_qna_benchmarking.ipynb).

### Smets and Wouters (2007), a medium-scale DSGE model {#smets-wouters-2007}

**Method in pymetrix.** `read_mod`, the model's `log_posterior`.

**Data.** Pfeifer's Dynare replication files (GPL), **fetched by the notebook**, not kept here; the test is skipped without them.

**How close.** Against Dynare 6.0 (the reference implementation), not the paper's tables: the log posterior to Dynare's printed decimals and to 1e-9.

[The notebook, with its results](../examples/replications/smets_wouters_2007.ipynb).

### Bai and Perron (2003), multiple breaks in the US real interest rate {#bai-perron-2003}

**Method in pymetrix.** `bai_perron(fit, max_breaks=5, trim=0.15)`.

**Data.** Bai and Perron's `real.dat` (Garcia and Perron's series; Journal of Applied Econometrics data archive, CC BY 4.0), in the repository.

**How close.** Against the authors' own GAUSS program (its output as Zeileis and Kleiber, 2005, filed it), not the printed Table 1: the sums of squared residuals for 0 to 5 breaks and the program's BIC to its eight printed decimals, every break date for every number of breaks, two breaks chosen (1972Q3, 1980Q3), the regime means to six decimals. R's strucchange agrees.

[The notebook, with its results](../examples/replications/bai_perron_2003.ipynb).

### The GARCH benchmark: Bollerslev and Ghysels's (1996) DEM/GBP returns (Fiorentini, Calzolari and Panattoni, 1996) {#bollerslev-ghysels-1996}

**Method in pymetrix.** `Equation("r ~ 1", variance=GARCH(1, 1, start="sample"))`.

**Data.** The 1,974 daily returns as R's fGarch ships them (GPL), **fetched by the notebook** from CRAN, not kept here; the test is skipped without them.

**How close.** Every estimate to 5 or more significant digits, the standard errors to 4.5 or more (a numerical Hessian against the benchmark's analytic one), the log likelihood to fGarch's three decimals. The benchmark's numbers are transcribed from rugarch's and fGarch's reproductions, not the article. pymetrix's default start (a backcast, as arch) gets one or two digits: `start="sample"` was added for this.

[The notebook, with its results](../examples/replications/bollerslev_ghysels_1996.ipynb).

### Arellano and Bond (1991), UK employment equations, Table 4 (a1) and (a2) {#arellano-bond-1991}

**Method in pymetrix.** `ArellanoBond(two_step=False)`, `ArellanoBond()`.

**Data.** Their panel of 140 companies as Stata Press publishes it (`abdata.dta`, no stated licence to redistribute), **fetched by the notebook**, not kept here; the test is skipped without it.

**How close.** Every coefficient, the one-step robust standard errors, m2, the conventional two-step standard errors (`windmeijer=False`; the default applies Windmeijer's 2005 correction, which postdates the paper) and the two-step Sargan statistic with its degrees of freedom as printed (two of the 40 values round up where the paper's are a unit lower in the third decimal). **Documented difference:** the two-step m2 (-0.416 against the printed -0.434).

[The notebook, with its results](../examples/replications/arellano_bond_1991.ipynb).

### Blundell and Bond (1998), employment equations, Table 4 (as the DPD for Ox manual reprints it) and against xtabond2 (Roodman 2009) {#blundell-bond-1998}

**Method in pymetrix.** `ArellanoBond(gmm="n, w, k", two_step=False)`, with `system=True, time_instruments="levels"`; `weight="xtabond2"` for xtabond2.

**Data.** Arellano and Bond's panel, **fetched by the notebook** as for their entry; the test is skipped without it.

**How close.** Against Table 1 of the DPD for Ox manual (Doornik, Arellano and Bond 2012): column 3, which it says is Blundell and Bond's published difference GMM column exactly, and column 4, DPD's corrected system GMM, to the printed decimals (coefficients, robust standard errors, m1, m2, the two-step Sargan; one standard error 8e-6 past the rounding point). **Documented difference:** the published system column itself cannot be reproduced (the manual: an identity first-step weight and differenced dummies as instruments in the transformed equations). Against xtabond2's full output in Roodman (2009): all 13 coefficients to the seven digits printed, the standard errors to 1e-5 relative after xtabond2's small-sample factor, the instruments, Hansen and AR tests. The article itself was not reached.

[The notebook, with its results](../examples/replications/blundell_bond_1998.ipynb).

### Koenker's quantreg vignette, quantile regression on Engel's (1857) food-expenditure data (as Koenker and Bassett 1982 used them) {#koenker-engel}

**Method in pymetrix.** `Quantile(q, solver="highs")`; `Quantile(0.5, vcov="nid")` for the Hendricks-Koenker standard errors.

**Data.** Engel's 235 households (statsmodels' copy, public domain), in the repository.

**How close.** Against quantreg's output as its author prints it (program output, not a paper's table): the median regression to the seven decimals printed and its nid standard errors to the five, and the vignette's Table 1, intercepts and slopes at five quantiles, to the three printed. Its rank-inversion confidence intervals are not compared (pymetrix does not compute them).

[The notebook, with its results](../examples/replications/koenker_engel.ipynb).

### Train and Croissant's exercises (mlogit's vignettes, following Train 2009): heating-system logits and a mixed logit of electricity-supplier choices {#train-croissant-logit}

**Method in pymetrix.** `choice_logit(...)`, with `alternative_constants=True` and `case_variables`; `mixed_logit(..., random=..., panel="id", draws=100)`.

**Data.** Train's heating data and Huber and Train's experiments, **fetched by the notebook** from R's mlogit (GPL) and read by a small reader of R's .rda format; the test is skipped without them.

**How close.** Against mlogit's output as the exercises print it (program output). Heating: coefficients and standard errors to a unit in the seventh decimal printed (one constant 3e-8 off), two likelihood-ratio tests to the three printed. **Mixed logit, within simulation error only:** mlogit's Halton draws are not documented, so each estimate is set against pymetrix's on ten scrambled Halton sequences of 100 draws; all lie within 1.5 of their standard deviations. With 100 draws the simulation error is large (one standard deviation ranges from 0.15 to 1.47).

[The notebook, with its results](../examples/replications/train_croissant_logit.ipynb).

### Mroz (1987), married women's labour force participation: Greene's probit and logit (his Econometrics I slides) {#greene-mroz}

**Method in pymetrix.** `Equation(..., family=Probit())` and `family=Logit()` with `ML()`; `marginal_effects(at="mean")`.

**Data.** Greene's Table F5.1, **fetched by the notebook** (no licence to redistribute it is stated); the test is skipped without it.

**How close.** Against Greene's NLOGIT output as his slides print it (program output): log likelihoods, coefficients, standard errors and partial effects at the means, both models, to half a unit in the last printed digit; the partial effects' standard errors to a unit (one is 2.6e-6 relative from the printed value).

[The notebook, with its results](../examples/replications/greene_mroz.ipynb).

### Heckman (1979) on Mroz (1987), married women's hours of work: Greene's selection model (his Econometrics I slides) {#greene-heckman}

**Method in pymetrix.** `Heckman(selection)` (two steps); `Heckman(selection, estimator="ml", cov="opg")`.

**Data.** Greene's Table F5.1, **fetched by the notebook** (no licence to redistribute it is stated); the test is skipped without it.

**How close.** Against Greene's NLOGIT output as his slides print it (program output, transcribed from the slides' images): the probit, the two-step coefficients with Heckman's corrected standard errors, sigma and rho, and least squares without lambda, to half a unit in the last printed digit; maximum likelihood (BHHH standard errors) to a unit, two for sigma's standard error, and its log likelihood to 5e-5 (NLOGIT's is 1.9e-5 above pymetrix's maximum). The robust second-step errors also printed are not compared.

[The notebook, with its results](../examples/replications/greene_heckman.ipynb).

### Greene (2008), negative binomial forms, Table 2 (Poisson, NB1, NB2 and NBP for men), and Greene's count models for doctor visits in Riphahn, Wambach and Million's (2003) German health care data (his course slides); with a Poisson for the number of children on Mroz's data {#greene-count}

**Method in pymetrix.** `Equation(..., family=Poisson())` and `family=NegativeBinomial(form="nb1"/"nb2"/"nbp")` with `ML()` and `ML(cov="opg")`; `marginal_effects()`; `wald`; `vuong()`; `murphy_topel()`.

**Data.** The JAE data archive's file (scientific use only) and Greene's Table F5.1, **fetched by the notebook**; the test is skipped without them.

**How close.** Against the paper's Table 2 (published table): coefficients and t ratios to a unit in the last printed digit, and its Vuong statistic for NB2 against NB1 (-1.63, `vuong()`) to half a unit, but two t ratios taken as misprints (the Poisson constant's, printed 28.85, pymetrix 26.85; NBP's WORKING, printed -0.20, pymetrix -0.027), and NBP's PUBLIC t ratio to two units (1.50 against 1.489); against Greene's NLOGIT output (program output): Poisson, NB2 and NBP on all person-years (BHHH standard errors for the negative binomials), average partial effects of the continuous regressors, a likelihood ratio and a Wald test, Poissons by sex, the Mroz children Poisson (all eight decimals), and the two-step logit that takes its fitted count as a regressor, with Murphy and Topel's corrected standard errors (`murphy_topel()`, every printed digit), to half a unit; log likelihoods on the health data 5e-5 (1e-5 to 2e-5 below the printed ones). The zero-inflated Poisson is not compared: NLOGIT's printed log likelihood is above the maximum of the standard ZIP likelihood.

[The notebook, with its results](../examples/replications/greene_count.ipynb).

### Stata's xtpoisson manual, Example 1: random- and fixed-effects Poisson models of McCullagh and Nelder's (1989) ship accidents {#xtpoisson-ships}

**Method in pymetrix.** `Equation(..., family=PanelPoisson(effects="random", exposure="service"))` and `effects="fixed"`, with `ML()`; `wald`.

**Data.** Stata Press's `ships.dta` (no stated licence to redistribute), **fetched by the notebook**; the test is skipped without it.

**How close.** Against Stata's printed output (program output; Stata Longitudinal-Data/Panel-Data Reference Manual, Release 19): for the gamma random-effects and the conditional fixed-effects Poisson, the log likelihoods, the incidence-rate ratios, alpha and ln(alpha), the Wald tests and every standard error to half a unit in the last printed digit. The likelihood ratio test of alpha = 0 is not compared: it needs a pooled Poisson with an exposure, which `Poisson()` does not take.

[The notebook, with its results](../examples/replications/xtpoisson_ships.ipynb).

### Stata's xtnbreg manual, Example 1: Hausman, Hall and Griliches's (1984) random- and fixed-effects negative binomials on airline incidents {#xtnbreg-airacc}

**Method in pymetrix.** `Equation(..., family=PanelNegativeBinomial(effects="random", exposure="pmiles"))` and `effects="fixed"`, with `ML()`; `wald`.

**Data.** Stata Press's `airacc.dta`, fictional data (no stated licence to redistribute), **fetched by the notebook**; the test is skipped without it.

**How close.** Against Stata's printed output (program output; Stata Longitudinal-Data/Panel-Data Reference Manual, Release 19): the log likelihoods and the Wald tests to half a unit in the last printed digit; the incidence-rate ratios, their standard errors, and the random effects' r, s and their logs to that or 5e-6 relative, since the likelihood is flat in the constant and the dispersion and Stata stops a little short of its maximum. One documented difference: the fixed-effects constant, where Stata's printed estimate has a score of 1.6e-5 and one Newton step from it reaches pymetrix's (rate ratio .0329030 against .0329025; its standard error moves by 4e-5). pymetrix's standard errors agree with an exact Hessian to 1e-8. The likelihood ratio test against the pooled negative binomial is not compared: it needs an exposure in `NegativeBinomial()`, which it does not take.

[The notebook, with its results](../examples/replications/xtnbreg_airacc.ipynb).

### Sketch: Haldane and McMahon (2018), central bank communication and the public {#haldane-mcmahon-2018}

**Method in pymetrix.** `pymetrix_text.complexity` (Flesch-Kincaid), `Equation(...).fit(method=OLS(cov="white"))`.

**Data.** The Bank of England's November 2017 Monetary Policy Summary and Inflation Report visual summary, and its Inflation Attitudes Survey (individual responses), **fetched by the notebook**, not kept here; the test is skipped without them.

**How close.** **Sketch, not a replication**: the paper does not publish its readability tool or text, knowledge index or samples, so these are pymetrix's results under stated assumptions. Each readability grade within a quarter of a grade of the published one, but under different counters (the paper names neither tool nor text). Table 1, columns (1)-(4), under stated assumptions (the paper does not give its knowledge index or samples): every sign as published, the knowledge coefficients for two- and five-year expectations within 0.003, the rest and the samples differ. Table 2's experiment used private data.

[The notebook, with its results](../examples/replications/haldane_mcmahon_2018.ipynb).

### Hansen, McMahon and Prat (2018), transparency and deliberation within the FOMC {#hansen-mcmahon-prat-2018}

**Method in pymetrix.** `FixedEffects(cov="hac", hac_lags=8)` (Driscoll-Kraay errors).

**Data.** The FOMC's 1989-1997 meeting transcripts (federalreserve.gov), FRED's EPU and recession series, and Federal Reserve History's biographies for the PhD control; the transcripts and series **fetched by the notebook**; the counts rebuilt from them (no text) are in the repository.

**How close.** **Partial, documented differences.** The paper's counts were never released, so they are rebuilt from the transcripts; the PhD control is counted from Federal Reserve History's biographies. The sample is the paper's (19 members, 919 member-meetings against 920) and FOMC1 has 2.35 times FOMC2's words, as published. Tables V(a) and VI(a): six of eight D(Trans) coefficients with the published sign, words and numbers significant at 1% in both rounds; the word effects about twice the paper's, the falls in FOMC2 statements and questions smaller and not significant; all eight PhD coefficients with the published sign.

[The notebook, with its results](../examples/replications/hansen_mcmahon_prat_2018.ipynb).

**Published numbers.** Each replication's are in `examples/replications/data/published/`, with the table and page
they come from. Some were transcribed from published reproductions of a table rather than from the printed page
(the files say which); those are marked to be checked against the original.

**Considered and left out.** Adrian, Boyarchenko and Giannone (2019), growth at risk: the paper reports its quantile
regressions and fitted distributions only in figures, so there are no printed numbers to compare (pymetrix's
`at_risk` is checked against R's quantreg, sn and atRisk instead; see [validation](validation.md)). Blanchard and
Quah (1989) and Kilian (2009): their results are figures too, and depend on data vintages that are no longer
published. Mankiw, Romer and Weil (1992): the data are redistributed only in GPL packages.

**Adding one.** Write the notebook's cells in `examples/replications/make_notebooks.py` and run it; put the data
extract beside a `make_*.py` script that says where it came from and under what licence, the published numbers in
`data/published/<name>.json`, and the test in `tests/test_replication_<name>.py` with a `reference` marker. Then add a row to the table above (a line on how close it comes) and a section under
*The entries* with the full account: the site gives the notebook a page of its own, with its results, in the
order of the table.
