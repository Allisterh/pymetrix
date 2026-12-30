# Debt sustainability analysis: the `pymetrix-fiscal` plugin

> **Status (3 December 2026).** Phase 1 (the deterministic DSA) is built in `packages/pymetrix-fiscal` (0.1.0a1, not yet
> on PyPI); phases 2 and 3 are proposals. The owner has decided that new domain
> toolkits start as plugins, so the toolkit is a first-party plugin, `pymetrix-fiscal` (`packages/pymetrix-fiscal`),
> which also holds cyclically adjusted balances (`cyclically_adjusted_balance`, its second workflow; the help topic
> *Cyclically adjusted and structural balances*) and will later hold other fiscal analysis and financial programming. The
> framework facts were checked against the primary documents on 3 December 2026 (section 1); open: the questions in
> section 13.

**Decisions (owner, 3 December 2026).**

1. **Order:** DSA phase 1 is built first, before the multivariate filter ([multivariate-filter.md](multivariate-filter.md)).
2. **Within the DSA:** the LIC DSF module comes before the MAC SRDSF module (section 11, phase 3a before 3b).
3. **Frameworks from published guidance only.** The IMF's and World Bank's frameworks are reimplemented only from
   their published guidance notes and papers, copying no template content (no worksheets, formulas from cells,
   macros or embedded data). Every framework result is labelled as PyMetrix's implementation of the framework
   ("computed by PyMetrix following the 2018 LIC DSF Guidance Note"), never as the institution's output.
4. Consensus forecasts (a filter input) are user-supplied only; this concerns the filter note.
5. **After phase 1:** the LIC DSF module (3a), then the stochastic DSA (phase 2) (question 1).
6. **The 2018 LIC DSF:** phase 3a is built on the 2018 guidance note now; the 2027 framework is added later as a
   second, versioned preset (question 2).
7. **No approach to the institutions yet:** the IMF's and World Bank's DSA teams are not to be approached for now
   (question 3).
8. **The 2013 MAC DSA stress tests are not in phase 1:** their sizes need the analyst's judgement and their
   interactions run through the rate on new borrowing, which phase 1 does not model; they stay listed as planned
   (`StressTests.PLANNED`) for a later phase.

Design note, 3 December 2026 · a scoping note: what a debt sustainability toolkit must reproduce, what pymetrix
already has for it, and a staged plan · builds on the bootstrap engine ([bootstrap.md](bootstrap.md),
`pymetrix.bootstrap`), stochastic simulation of models (`pymetrix.models.stochastic`), scenarios
(`pymetrix.models.scenario`, `pymetrix.sweeps.ScenarioSet`), forecast rounds (`pymetrix.forecasting`), the
extension API ([plugins.md](plugins.md), `pymetrix.plugins.API` 1.12), the object model
([../concepts.md](../concepts.md)) and the API conventions ([../notes/api-conventions.md](../notes/api-conventions.md)).
The output gap that feeds it is the subject of [multivariate-filter.md](multivariate-filter.md).

## The question

Finance ministries, central banks and debt offices, especially in lower-income countries, produce debt
sustainability analyses (DSAs) every year: for the budget, for the medium-term debt strategy, and with the IMF and
the World Bank in programme and Article IV work. The arithmetic is simple; the work around it is not. Assumptions
change round by round, stress tests must be the standard ones, and the IMF's and World Bank's frameworks attach
signals and ratings to the numbers. Most of it is done in Excel templates whose cells are hard to audit, whose
assumptions are hard to record, and whose stochastic parts are hard to reproduce. The owner asked: "scope debt
sustainability — maybe with Monte Carlo capacity". What should pymetrix offer, what must it reproduce, and how much
of it is already there?

## Short answer

- **A plugin, `pymetrix-fiscal`**, by the owner's decision (new domain toolkits start as plugins). It has no
  dependency beyond core's stack. It follows `pymetrix-finance` and `pymetrix-ha`: its own `pyproject.toml`, a
  `PluginInfo`, entry points for plugins, commands and views, `pymetrix.extension` and the stable modules as its only
  imports from core, help topics, dialogs registered by the plugin and tests in the plugin. It is the home for
  fiscal work generally: cyclically adjusted balances are there now, and financial programming comes later, in the
  same package.
- **Phase 1, deterministic DSA:** a `DebtProfile` (the debt stock and its composition), a `DSA` specification
  (the profile, the assumptions and the horizon), the debt-dynamics identity with local- and foreign-currency debt,
  projections, the decomposition of debt changes (interest, growth, inflation, exchange rate, primary balance,
  stock-flow adjustment and residual), gross financing needs, the debt-stabilising primary balance, and the standard
  stress tests. Every number is a named field of a result with provenance.
- **Phase 2, stochastic DSA:** fan charts from joint shocks to the debt drivers, drawn by joint normal draws from
  historical moments (Celasun, Debrun and Ostry 2006; Berti 2013), a block bootstrap of historical shocks (the
  method the IMF's 2021 review adopted for the SRDSF fan chart), VAR or Bayesian VAR draws, or a model's own
  stochastic simulation; with an optional fiscal reaction function (Bohn 1998; Ghosh et al. 2013). The draws come
  from core's `run_draws`, so seeds, workers, failure accounting and the `BootstrapReport` are the bootstrap's.
- **Phase 3, framework modules, LIC DSF first (decision 2):** (3a) the IMF–World Bank Low-Income Countries Debt
  Sustainability Framework as its 2018 guidance note sets it out — the composite indicator and debt-carrying
  capacity, the five debt-burden indicators against their thresholds, the standardised and tailored stress tests,
  the mechanical risk signals and the market-financing benchmarks; (3b) the IMF's Sovereign Risk and Debt
  Sustainability Framework for Market Access Countries (MAC SRDSF) medium-term module — the debt fan chart index
  (fan chart width, probability of debt non-stabilisation, terminal debt adjusted for institutions), the GFN
  financeability index and the medium-term index, with the published weights and thresholds. Each from the
  published guidance (decision 3). The LIC DSF was revised in September 2026, with a new guidance note and template
  due for the second half of 2027; the 2018 version is built first and the 2027 one added as a second, versioned
  preset when its guidance note is published (section 1).
- **Validation:** textbook identities by hand (Escolano 2010; the SRDSF guidance note's Box 3); the published method
  of the IMF's Debt Dynamics Tool (Acosta-Ormaechea and Martinez 2021); the guidance notes' own worked numbers (the
  LIC DSF composite indicator example); published country DSAs for decompositions, stress tests and signals; and the
  R package debtkit (MIT) as an independent implementation.
- **Size:** about 44–63 developer days for phases 1 to 3 (section 11), phase 1 alone about 15–20.

## Conventions in this note

- Framework facts carry a citation to the primary document, with page and paragraph or table, read on 3 December
  2026: the 2018 LIC DSF guidance note ("LIC GN"), the 2022 SRDSF staff guidance note ("SRDSF GN"), the 2021 MAC DSA
  review ("2021 review"), the 2013 MAC DSA guidance note ("2013 GN"), the Debt Dynamics Tool manual
  (Acosta-Ormaechea and Martinez 2021, "DDT") and Celasun, Debrun and Ostry (2006). Page numbers are the documents'
  printed ones. Short formulas and thresholds are quoted with citation; nothing is taken from the Excel templates.
- *(unconfirmed)* marks what still could not be read or does not agree between sources; each says why.
- **Gap** marks something this plan does not provide; each becomes a `docs/known-gaps.md` item when built.

## 1. What practitioners compute

### The debt-dynamics identity

The SRDSF GN states the identity with one implicit (effective) interest rate i on total debt and the foreign-currency
part revalued by the exchange rate (Box 3, pp. 29–30). With d the debt-to-GDP ratio, d^f its foreign-currency part,
ε the nominal depreciation (e(t)/e(t−1) − 1, local currency per unit of foreign), g real growth, π^d the GDP
deflator's inflation, ρ = (1 + g)(1 + π^d) one plus nominal growth, pb the primary balance and sfa the stock-flow
adjustment:

```text
d(t) = (1 + ε(t)) d^f(t-1)/ρ(t) + d^d(t-1)/ρ(t) + i(t) d(t-1)/ρ(t) - pb(t) + sfa(t)
Δd(t) = ε(t) d^f(t-1)/ρ(t) + (i(t) - [ρ(t) - 1]) d(t-1)/ρ(t) - pb(t) + sfa(t)
```

and, in real terms with the real exchange rate z (1 + z = (e(t)/e(t−1))(1 + π^f)/(1 + π^d), π^f foreign inflation)
and the real effective rate r ((1 + r) = (1 + i)/(1 + π^d)), the form the SRDSF uses:

```text
Δd(t) = z d^f(t-1) / ((1+g)(1+π^f))  +  (r - g)/(1 + g) · d(t-1)  +  (π^d - π^f)/((1+π^f) ρ) · d^f(t-1)  -  pb  +  sfa
          real exchange rate              interest–growth differential     relative inflation
```

The debt-stabilising primary balance (Δd = 0, z = 0, sfa = 0) is pb* = d(t−1)/(1 + g) · ((π^d − π^f)/(1 + π^d) · α^f
+ r − g), α^f the foreign-currency share (SRDSF GN, Box 3, p. 30). The 2013 GN's template wrote the automatic
debt dynamics as [r − π(1+g) − g + αε(1+r)] / (1 + g + π + gπ) times last year's debt ratio, with r the nominal
effective rate, π the deflator's inflation, α the foreign-currency share and ε the depreciation, splitting it into the
real interest rate (r − π(1+g)), real growth (−g) and exchange-rate terms (2013 GN, Figure 2, notes 4/ and 5/, p. 16).
Both are exact rearrangements of the same identity; the plugin computes the identity once and reports both
decompositions (`style="srdsf"` and `"mac2013"`), with Escolano's (2010) variants as options only where a framework
needs them. The SRDSF's primary balance excludes interest revenue as well as interest expenditure, unlike GFSM 2014's
(SRDSF GN, footnote 35, p. 29); the profile records which definition the data use.

**Gross financing needs** (GFN) are the year's borrowing requirement: the primary deficit, interest, and
amortisation of medium- and long-term debt and of short-term debt at its original maturity, plus other flows the
user lists. They need an amortisation schedule, not only the stock. **Present values** of external debt (the LIC
DSF's debt-burden indicators) need loan-level or creditor-level terms and a discount rate: 5 per cent, unified in
2013 for the Debt Limits Policy and the LIC DSF (IMF press release 13/408) and kept at 5 per cent by the September
2026 review (IMF press release 26/296). The LIC GN refers to IMF and World Bank (2013) for PV and grant elements
(footnote 19, p. 20).

### Baselines, stress tests and alternative scenarios

A baseline is the authorities' or staff's macro-fiscal projection. Alternative scenarios are named changes to it.
Each framework defines its own stress tests:

- **2013 MAC DSA** (2013 GN, Table 3, p. 22): primary balance (at least 50 per cent of the planned cumulative
  adjustment, or the baseline less half the 10-year standard deviation, whichever is larger; 25 basis points on the
  interest rate per 1 per cent of GDP of deficit); real GDP growth (1 standard deviation lower for 2 years; inflation
  0.25 points lower per point of growth); interest rate (the larger of 200 basis points and the gap between the
  10-year maximum real rate and the projected average); exchange rate (the larger of the estimated overvaluation and
  the largest 10-year movement; pass-through 0.25 for emerging markets, 0.03 for advanced economies); a combined
  macro-fiscal shock and a contingent-liability shock (its Figure 4).
- **LIC DSF 2018** (LIC GN, section VI, pp. 35–40): six standardised tests on both the external and the public DSA
  (Table 8, p. 36): B1 real growth, B2 primary balance, B3 exports, B4 other flows (current transfers and FDI) — each
  set for the second and third projection years to the lower of the historical average and the baseline, less one
  standard deviation (10-year history) — B5 a one-time 30 per cent nominal depreciation in the second year (or the
  size that closes an estimated overvaluation, if larger), B6 all of B1–B5 at half size; with stated interactions
  (for example inflation falling with an elasticity of 0.6 to real growth, 25 basis points on domestic borrowing per
  1 per cent of GDP of primary balance, pass-through 0.3). A historical scenario (A1) replaces growth, the primary
  balance, the deflator, the non-interest current account and net FDI by their 10-year averages as a realism check
  (para. 67). A contingent-liability test for all countries (paras. 68–70, Table 9, pp. 37–38): a one-off rise in the
  debt ratio in the second year, of at least 5 per cent of GDP for the financial sector, by default 2 per cent for
  state-owned enterprises' debt outside the debt coverage, 35 per cent of the PPP capital stock where it exceeds 3 per
  cent of GDP, and 0 per cent for other parts of general government, each tailored by the user. Tailored tests when
  triggered (Table 10, pp. 39–40): natural disasters (10 points of GDP on the debt ratio, with growth and exports
  1.5 and 3.5 points lower), commodity prices (a price gap closing over six years, for exporters with commodities at
  least 50 per cent of exports) and market financing (400 basis points for three years on new commercial external
  borrowing, shorter maturities and a 15 per cent depreciation).
- **SRDSF** (SRDSF GN, section VI.C, para. 84, p. 63): no standard shocks of the 2013 kind (the fan chart replaces
  them) but five triggered scenarios — banking-sector instability, commodity prices, contingent liabilities from
  narrow debt coverage, correction of a misaligned exchange rate, natural disasters — with their triggers and
  calibrations in Tables 5–7 (pp. 65–69).
- **Debt Dynamics Tool** (DDT, section VI, pp. 19–20): a historical scenario (10-year averages), a constant primary
  balance scenario, single-variable shocks of a chosen multiple of the historical standard deviation between chosen
  years, and a customised scenario.

`StressTests` presets reproduce these definitions as published, each named after its source and version.

### The MAC SRDSF (2021 review, 2022 guidance note)

Approved by the IMF's Executive Board in 2021; the staff guidance note is Policy Paper 2022/039 (August 2022); the
IMF's page says a public template accompanies it and was last updated on 27 October 2023. It assesses risk at three
horizons:

- **Near term:** a logit model of the probability of sovereign stress within one to two years, with explanatory
  variables in four groups — structural (institutional quality, stress history), cyclical (current account, credit
  gap, three-year change in the real effective exchange rate), debt burden and buffers, and global (change in the
  VIX) (SRDSF GN, para. 47, Table 1, pp. 38–39). Signal thresholds: low below 6.3 per cent, high above 19.5 per cent
  (Annex IV, Table AIV.1, p. 133). The 2021 review prints the final specification in Annex V (Table AV.2), as an
  image in the PDF; its coefficients could not be extracted as text *(unconfirmed whether they are published in
  usable form)*. By the Board's January 2021 decision no element of the near-term assessment is published in country
  documents (SRDSF GN, p. 105), so published DSAs cannot validate it. **Gap** in the plan.
- **Medium term:** the **Debt Fanchart Module** and the **GFN Financeability Module**, combined into a Medium-Term
  Index (MTI):
  - *The fan chart* (paras. 58–63, pp. 45–49): history from 2000 of the debt ratio, the real effective interest rate,
    real growth, the primary deficit, the real exchange rate, domestic and US inflation, and the foreign-currency
    share; the drivers of a randomly chosen year together with the following year's (a two-year block) are drawn
    three times to make a path from t to t+5 (footnote 51), 10,000 paths by default; a preliminary fan from the
    history alone is a realism check; the final fan adds the de-meaned historical draws to the user's baseline
    (para. 61). If the baseline falls below the historical fan's 20th percentile in two or more years, a realism
    adjustment shifts the fan up to the percentile of the baseline's deviation in a histogram of comparator
    countries' deviations, which the IMF computes centrally from WEO vintages (para. 62, footnotes 52–54). Initial
    debt is also uncertain: the standard deviation of debt revisions between WEO vintages, from the SRDSF's central
    database, enters (footnote 50). Stock-flow adjustments are left out unless exceptionally activated (footnote 49).
  - *Three metrics* (para. 63): **fan chart width**, the 95th less the 5th percentile of terminal (t+5) debt;
    **probability of debt non-stabilisation**, the share of paths whose final-year primary balance falls short of a
    path-specific debt-stabilising balance (the Box 3 formula at the baseline drivers of the final year plus the
    path's average shock); **terminal debt adjusted for institutions**, the median terminal debt times an
    institutional-quality index (the average of the Worldwide Governance Indicators' regulatory quality and
    government effectiveness, sign inverted, less the sample minimum, divided by the sample range; footnotes 42 and
    56, pp. 38 and 50).
  - *The Debt Fanchart Index* (Annex IV.B, pp. 133–134): each metric divided by its normalisation factor (the
    historical standard deviation across market-access countries) and weighted by its predictive power (AUC):
    width 0.38 and 0.32, non-stabilisation 0.22 and 0.33, terminal debt × institutions 0.16 and 0.36 (factor and
    weight, Table AIV.2). Signal: low below 1.13, high above 2.08 (Table AIV.3).
  - *The GFN Financeability Index* (para. 76, pp. 57–58; Annex IV, p. 134): the sum, without normalisation and with
    close to equal weights, of the average baseline GFN-to-GDP ratio, initial bank claims on the general government
    and their change in a standardised stress scenario (both as a share of bank assets). Signal: low below 7.6, high
    above 17.9 (Table AIV.4). The exact weights are not printed beyond "close to equal" *(unconfirmed)*.
  - *The MTI* (Table AIV.5, p. 135): the simple average of DFI/4.5 and GFI/52; low below 0.257, high above 0.395.
  - The units the metrics enter the DFI in (a width of 0.38 suggests ratios rather than percentage points) and the
    institutions index's sample minimum and range are not stated as numbers in the guidance note: **to be fixed by
    reproducing the DFI that published country reports print**, not from the template *(unconfirmed)*.
- **Long term:** extended projections and modules (demographics, climate change, natural resources), read with
  judgement (section VII).

The output is a risk of sovereign stress (low, moderate, high) and a sustainability assessment, the latter staff
judgement. The thresholds are calibrated to a 10 per cent missed-crisis rate (low to moderate) and a 10 per cent
false-alarm rate (moderate to high) (Annex IV, para. 2).

### The LIC DSF (2017 review, 2018 guidance note; revised 2026)

Joint IMF and World Bank; the guidance note is dated 26 December 2017 and the framework came into effect in July
2018. In the 2018 version (LIC GN):

- **Debt-carrying capacity** (paras. 56–62, pp. 30–32): a composite indicator
  CI = 0.385·CPIA + 2.719·g + 2.022·(remittances/GDP) + 4.052·(reserves/imports) − 3.990·(reserves/imports)²
  + 13.520·g_world, the coefficients the averages of the probit models' for the four external indicators; each
  variable a 10-year average of five years of history and five of projection (the latest CPIA held constant);
  growth, remittances, reserves and world growth in the units of the guidance note's Table 4 (where 4.81 per cent
  growth contributes 0.13, so as fractions). Weak below 2.69, medium from 2.69 to 3.05, strong above 3.05 (Table 5;
  the 25th and 75th percentiles of LICs' CI in 2005–14). A classification changes only after two consecutive
  signals (para. 62).
- **Thresholds and benchmark** (Tables 6 and 7, pp. 33–34), weak / medium / strong: PV of PPG external debt to GDP
  30 / 40 / 55 and to exports 140 / 180 / 240; PPG external debt service to exports 10 / 15 / 21 and to revenue
  14 / 18 / 23; PV of total public debt to GDP 35 / 55 / 70.
- **Mechanical risk signals** (section VII, paras. 75–76, pp. 42–43): for external debt, low if no indicator breaches
  under the baseline or the most extreme stress test (the one giving the highest debt on or before the tenth year,
  footnote 42), moderate if a breach occurs only under stress, high if under the baseline; the overall signal adds
  the total-debt benchmark. Single one-year breaches may be discounted (para. 79). For market-access LICs, a market
  financing signal compares the three-year baseline public GFN with 14 per cent of GDP and the EMBI spread with 570
  basis points (Table 11, para. 78).
- **Granularity of a moderate rating** (section X, p. 52): space to absorb shocks judged against the distribution of
  shocks that preceded downgrades, with cut-offs at 20 and 40 per cent of the threshold for the stock indicators and
  12 and 35 per cent for the debt-service indicators.
- **Data**: the CI from the WEO (April and October) and the World Bank's CPIA (para. 61).

**The 2026 review.** The World Bank's DSF page says the review launched in 2024 was approved by the Executive Boards
in September 2026 and is expected to become operational in mid-2027; the IMF's press release 26/296 says the second
half of 2027, after a new guidance note and template are published. The staff's consultation slides (World Bank,
2026) propose three external debt-burden indicators (PV of external debt to GDP; external debt service to revenue
and to exports), new overall indicators (debt to GDP, gross financing needs to GDP, interest to revenue), a refined
composite indicator and a new mechanical signal for unsustainability. Its thresholds and coefficients are not yet
published. So phase 3a implements the 2018 guidance note, versioned, and adds the 2027 framework as a second preset
once its guidance note is public.

### What is public, and what may be reused

| Part | Public and documented | Reproducible by pymetrix |
| --- | --- | --- |
| The identity, decompositions, GFN, debt-stabilising balance | SRDSF GN Box 3; 2013 GN; DDT; Escolano (2010) | exactly |
| Stress tests | 2013 GN Table 3; LIC GN Tables 8–10; SRDSF GN Tables 5–7; DDT section VI | exactly, as transcribed presets |
| LIC DSF composite indicator, thresholds, signals, market-financing benchmarks, granularity | LIC GN | exactly, given the CPIA and the other inputs |
| SRDSF fan chart method | SRDSF GN paras. 58–63; 2021 review | the method yes; the numbers only with the same history, blocks and draws; the realism adjustment needs the IMF's comparator histograms (**gap**) |
| SRDSF DFI, GFI and MTI weights, normalisations and thresholds | SRDSF GN Annex IV | yes, once the metrics' units are pinned down against published reports |
| SRDSF near-term logit | variables and thresholds only | **gap** |
| Baseline assumptions, judgement, final ratings | — | assumptions are inputs; ratings are never produced |

**Terms of reuse.** The IMF's copyright terms allow personal, non-commercial downloading "without any right to
resell, redistribute, compile, or create derivative works", fair use for teaching and research of up to 1,000 words
or a quarter of a work with citation, and require permission for systematic copying; the IMF's name and marks need
permission and nothing may imply endorsement (IMF, "Copyright and Usage"). The World Bank's terms allow
non-commercial use of its materials but no derivative works or commercial use without consent (World Bank, "Terms
and Conditions"). No separate licence for the SRDSF template, the LIC DSF template (hosted on imf.org, linked from
the World Bank's DSF page) or the DDT was found. So, as decided: no template content is copied or redistributed;
short formulas, coefficients and thresholds are quoted from the published guidance with citation; and the results
say they are PyMetrix's implementation, with no IMF or World Bank marks.

## 2. Monte Carlo approaches

1. **Historical moments, joint normal** (the 2013 MAC DSA fan chart, which the DDT follows; the EC's approach in
   Berti 2013): shocks drawn from a normal with the historical means and contemporaneous covariance of the drivers,
   added to the baseline, the identity run on each draw. The DDT shocks four variables — growth, the local-currency
   interest rate, a primary balance augmented by the identity's residual and an augmented real foreign-currency
   interest rate — ignores autocorrelation, draws 1,000 paths over 12 years, and can cap favourable shocks to make
   the fan asymmetric (DDT, section VI.E, p. 20). Symmetric fans otherwise; simple; small samples make the covariance
   noisy.
2. **Bootstrap of historical drivers**: blocks of consecutive years of the drivers drawn with replacement, keeping
   their joint and short-run dependence and their asymmetry; the SRDSF method (two-year blocks, three per path,
   10,000 paths, de-meaned and added to the baseline: SRDSF GN, paras. 59–61 and footnote 51).
3. **VAR draws**: Celasun, Debrun and Ostry (2006, pp. 11–12 of the working paper) estimate, for each country, an
   unrestricted quarterly VAR in the US real interest rate, the domestic real interest rate, real growth and the
   real effective exchange rate; draw its errors as normal with the residual covariance (by a Cholesky factor, the
   order not mattering for the simulation); let the VAR propagate them; annualise; and add a panel fiscal reaction
   function pb = α + ρ d(t−1) + γ gap + Xβ + η + ε with its own normal fiscal shock — 1,000 or 10,000 paths. Parameter
   uncertainty can enter through a bootstrap of the VAR or a Bayesian VAR's posterior. *(The ECB's framework,
   Bouabdallah et al. 2017, was not read for this note.)*
4. **Fiscal reaction functions**: the primary balance responds to lagged debt and the output gap, pb(t) = c + ρ d(t−1)
   + γ gap(t) + u(t) (Bohn 1998: ρ > 0 is sufficient for solvency), with "fiscal fatigue" as a cubic in debt (Ghosh,
   Kim, Mendoza, Ostry and Qureshi 2013). Used inside any of 1 to 3, so that the primary balance is endogenous in each
   draw.
5. **A macro model's own stochastic simulation**: a semi-structural or backward-looking model solved with drawn
   shocks (`Model.solve(draws=...)`), the debt identity one of its equations.

The plugin offers 1 to 5 behind one argument, `shocks=`, with a reaction function as an option (section 4).

## 3. What pymetrix has today (read from the code, 3 December 2026)

| Piece | Where | What it gives the DSA |
| --- | --- | --- |
| The bootstrap engine | `pymetrix.bootstrap`: `Bootstrap` (kinds `residual`, `wild`, `block`, `parametric`, `pairs`; `draws`, `block_length`, `block_type` moving or stationary, `seed`, `workers`), `run_draws`, `block_indices`, `resample_errors`, `BootstrapReport` | block draws of historical shocks; the draws made first in one stream, so results do not depend on `workers`; failure accounting; a report for provenance |
| Stochastic simulation of models | `Model.solve(data, span, draws=, seed=0, errors="normal" \| "bootstrap" \| DataFrame, shock_sd=, coefficients=, workers=)` (`pymetrix.models.stochastic`) | joint normal draws with the residuals' covariance, or historical residuals resampled a whole period at a time (FRB/US's `stochsim` method), `error_scale`; `Solution.quantiles`, `bands`, `fan` |
| Fan charts | `pymetrix.figures.Fan` (bands at several coverages, `from_frame`, `normal`), `forecasting.fan_figure`, `Solution.fan` | the fan chart view as is |
| Scenarios | `Scenario` (`set`, `shift`, `fix`, `adjust`, `hold`/`free`), `ScenarioSet` (`pymetrix.sweeps`: deviations from a baseline, `impact`, the `policy_brief` report template) | alternative scenarios and stress tests as named scenarios |
| Forecast rounds | `ForecastRound` (paths, judgement with reasons, conditions, notes), `ForecastStore` (rounds over time, `revisions`, `compare`, `accuracy`) | a DSA round's assumptions kept, compared with the last round's, and scored later |
| VARs | `FittedVAR` (`conditional_forecast(..., bootstrap=)` gives summaries only); `FittedBVAR.predictive_draws(data, span, draws, seed)` (joint paths) | VAR-based shocks: a Bayesian VAR's paths are available now; a least-squares VAR's simulated paths are not (a **gap** for phase 2) |
| Heat maps | `surveillance_heatmap`, `figures.Heatmap` | the stress-test heat map's drawing |
| Reports and provenance | `Report`, `Report.from_template`, `Provenance`, the validation register (`@pytest.mark.reference`, `docs/reference/validation-register.md`) | the DSA's report and its appendix; the checks of section 9 registered |
| Data | `sdmx://IMF/...` through `https://api.imf.org/external/sdmx/2.1` and `worldbank://` (`pymetrix.ext.connectors`); `pymetrix-timeseriesdesk` for national databases; vintages (`read_vintages`) | WEO and GFS series if the IMF's SDMX service carries them as dataflows *(unconfirmed: the dataflow list was not queried for this note)*; the World Bank's International Debt Statistics through its API *(unconfirmed)* |

What is missing in core for the stochastic phase: `Model.solve(errors=...)` resamples single periods, not blocks; and
`run_draws` is not in `pymetrix.extension` (plugins import core only through it and the stable modules,
`extension.STABLE`). Section 8 lists the core changes.

## 4. The design

### Objects (`pymetrix_fiscal`)

Specifications, settings, data and results are separate (concepts.md, principle 2):

- **`DebtProfile`** (data): the debt stock and its composition by year — total, local- and foreign-currency shares
  (by currency where needed), effective interest rates or interest paid, amortisation by year, short-term debt,
  the exchange rate (end of period and average), nominal and real GDP, revenue, exports. Built from a `Dataset` by
  naming its series (`DebtProfile.from_data(data, debt="ggxwdg", gdp="ngdp", ...)`), so the recorded call keeps the
  mapping and the data's provenance. Optional loan-level terms for present values (phase 3).
- **`Assumptions`** (specification): projected paths for g, π, i_d, i_f (or the terms of new borrowing, from which
  effective rates follow), ε, pb, sfa and the financing mix; each with its source and a note, as a `ForecastRound`
  records judgement. `Assumptions.from_round(round)` takes them from a forecast round.
- **`DSA`** (specification): a profile, assumptions, a horizon (`span`) and the conventions (`exchange="end"` or
  `"average"`; `timing`). Frozen, so a step replays it.
- **`StressTests`** (settings): which tests, their sizes in standard deviations or in units, durations, and the
  historical window for the standard deviations; presets named by source and version — `StressTests.mac2013()`,
  `StressTests.ddt2021()` (phase 1), `StressTests.lic_dsf_2018()` (phase 3a), `StressTests.srdsf_2022()` (the
  triggered scenarios, phase 3b) — and the user's own.

Results, each with `provenance`, `summary()` and views:

- **`DebtPath`**: the projected (and historical) debt ratio and its drivers, the decomposition of each year's
  change (fields `contributions`, a DataFrame by year and component that sums to the change), GFN and its parts,
  the debt-stabilising primary balance, and the history's residual.
- **`StressTestResult`**: a `ScenarioSet` of `DebtPath`s (baseline first), a table of each indicator by test and
  year, and the largest deviation per indicator.
- **`StochasticDSA`**: draws of debt (and GFN) by draw and year, the baseline, percentiles at given coverages, the
  fan chart width, the probability of debt not stabilising, the probability debt exceeds a level, the
  `BootstrapReport` (or the sampler's report) and the seed.
- **`FrameworkAssessment`** (phase 3): the framework's indicators, thresholds, breaches and mechanical signals, with
  the guidance note's version named; never a final rating. Its title, summary, every view and its provenance say
  "PyMetrix's implementation of [framework, guidance note and date]; not an IMF or World Bank product" (decision 3),
  and no IMF or World Bank name or mark is used as a label of the output.

### Verbs

```python
from pymetrix import Dataset, Bootstrap
from pymetrix_fiscal import DebtProfile, Assumptions, DSA, StressTests

profile = DebtProfile.from_data(data, debt="debt", gdp="ngdp", real_gdp="rgdp", fx_share="fx_share",
                                interest="interest", exchange_rate="lcu_per_usd", primary_balance="pb")
dsa = DSA(profile, Assumptions.from_round(store.load("2026-10")), span=("2026", "2031"))
path = dsa.project()                              # DebtPath: debt, contributions, GFN, debt-stabilising balance
history = dsa.decompose(("2010", "2025"))         # the identity applied to the data, with the residual
tests = dsa.stress(StressTests.mac2013())         # StressTestResult
fan = dsa.simulate(draws=10000, seed=0, workers=4, coverage=(0.5, 0.9),
                   shocks="bootstrap", bootstrap=Bootstrap("block", block_length=2),
                   window=("2000", "2025"), reaction=None)     # StochasticDSA
fan.width(); fan.p_not_stabilising(horizon=5); fan.plot()
```

Argument names follow the conventions: `draws`, `seed` (0 by default), `workers`, `coverage` for bands, `span` for
the horizon, `bootstrap=` taking a `Bootstrap` or its kind. `shocks=` chooses the method: `"normal"` (historical
moments), `"bootstrap"` (historical deviations, blocks by `bootstrap=`), a fitted VAR or Bayesian VAR, or a
`Solution` with draws (a model's own simulation); `reaction=` a fitted equation or a `FiscalRule` (coefficients on
lagged debt, the gap and optionally a cubic in debt) for an endogenous primary balance.

**One evaluator, two forms.** The identity is evaluated by one vectorised function over draws and years (10,000
draws of ten years are a small array), used by `project`, `stress` and `simulate`. `DSA.to_model()` writes the same
identity as model equations (`Equation`s and identities in a `Model`), so a user can put debt inside a macro model,
solve it with `Scenario`s and simulate it with `Model.solve(draws=...)`; a test checks that both give the same
paths to 1e-12.

### Views and dialogs

Views (`register_view` through `pymetrix.extension`): **Debt path** (history and projection, with the debt-stabilising
balance against the primary balance), **Decomposition** (stacked bars of the contributions with the change as a line),
**Gross financing needs**, **Stress tests** (a chart of the paths and a table), **Heat map** (indicators by test,
coloured against thresholds the user gives or a framework's), **Fan chart** (`figures.Fan`), **Assumptions**,
**Summary**, **Provenance** and, for stochastic results, **Bootstrap**.

Dialogs, registered by the plugin in a **Fiscal** menu (a `MenuLayout`) and a workspace: *Debt profile…* (series
mapping, with a check that the identity holds on history within a tolerance, listing the years where it does not),
*Debt sustainability…* (assumptions as an editable grid, prefilled from a forecast round or historical averages),
*Stress tests…*, *Stochastic DSA…* (method, draws, seed, block length, window, coverage, workers) and, in phase 3,
*LIC DSF assessment…* (3a) and *MAC SRDSF indicators…* (3b). Each writes a recorded call.

### Where it sits

`packages/pymetrix-fiscal`, distribution `pymetrix-fiscal`, import `pymetrix_fiscal`, offered as `pymetrix[fiscal]`.
The rationale in short: the owner's rule for new domain toolkits; a distinct audience (fiscal and debt analysts)
that will also want cyclically adjusted balances and financial programming; framework parameters (thresholds,
weights) that change on the IMF's and World Bank's timetable, not pymetrix's, so the plugin can release on its own;
and no extra dependencies, so `[all]` can include it. Its imports from core are `pymetrix.extension` and the stable
modules (`pymetrix`, `pymetrix.data`, `pymetrix.figures`, `pymetrix.output`, `pymetrix.metadata`, `pymetrix.errors`,
`pymetrix.commands`, `pymetrix.estimation`); `tests` checks that as `new_plugin`'s do.

## 5. How it uses the stochastic machinery

- **Historical shocks.** From the profile's history: deviations of each driver from its mean (or from a smoother
  trend), a frame of years by driver. `shocks="normal"` draws from their covariance; `shocks="bootstrap"` draws
  blocks of years with `block_indices` (moving or stationary blocks), through `run_draws` so the draws are made in one
  stream from `seed` before any evaluation and the `BootstrapReport` records the kind, block length, draws and seed.
- **Correlated drivers by construction.** Drawing whole years keeps the contemporaneous correlation of growth,
  interest rates, the exchange rate and the primary balance; blocks keep their short-run dependence.
- **VAR shocks.** A `FittedBVAR`'s `predictive_draws` gives joint paths now. A least-squares VAR needs a public method
  returning simulated paths (with `bootstrap=` for parameter uncertainty): a small core addition (section 8).
- **Model shocks.** A `Solution` with `simulation` (from `Model.solve(draws=...)`) supplies paths of the drivers; the
  identity is applied to each draw.
- **Draws that fail** (a negative GDP level, a reaction function that explodes) are counted and reported, as the
  bootstrap's failed fits are.

## 6. Data inputs

- **History:** WEO (debt, primary balance, GDP, deflator), GFS (interest, composition), IFS (exchange rates)
  through `sdmx://IMF/...` if the IMF's SDMX 2.1 service carries those dataflows *(unconfirmed; the connector's
  endpoint is `api.imf.org/external/sdmx/2.1`)*; the World Bank's International Debt Statistics through
  `worldbank://` *(unconfirmed)*; national data by file or `tsdesk://`. IMF statistical data may be reused with
  attribution under the IMF's special terms for data (IMF, "Copyright and Usage"), which the provenance's source
  line gives.
- **Composition and amortisation:** from the debt office's recording system exports (the Commonwealth Secretariat's
  Meridian, UNCTAD's DMFAS) as CSV or Excel; a documented column layout and an example file (phase 1), readers for
  their export formats later if users ask.
- **Assumptions:** a `ForecastRound` or the user's grid.
- **Framework inputs** (phase 3): the CPIA and the composite indicator's other inputs (LIC GN, para. 61: WEO and the
  World Bank's CPIA); for the SRDSF, the Worldwide Governance Indicators, bank claims on government and bank assets;
  all supplied by the user with sources.
- An example dataset for a fictional country ships with the plugin (`ExampleDataset`), so help pages and the lab run
  without network access.

## 7. In the app

A Fiscal workspace: data, Debt profile…, Debt sustainability…, Stress tests…, Stochastic DSA…; each result window
with the views above; Next steps from a `DebtPath` to stress tests, simulation and a report; a `dsa_brief` report
template (debt path, decomposition, stress-test table, fan chart, assumptions and provenance appendix).

## 8. Core changes needed

All additive:

1. **`pymetrix.extension` exports `run_draws`, `block_indices` and `resample_errors`** (API 1.13), so the plugin uses
   the bootstrap engine without importing `pymetrix.bootstrap` directly. `Bootstrap` and `BootstrapReport` are already
   in `pymetrix`'s namespace.
2. **A public path-draws method on `FittedVAR`** (as `FittedBVAR.predictive_draws`), with `bootstrap=` for
   parameter uncertainty; useful beyond the DSA.
3. **Block resampling in `Model.solve(errors=...)`** (an optional `block_length`), so a model-based stochastic DSA
   can draw blocks as the SRDSF does. Phase 2; optional if phase 2 uses the plugin's own evaluator only.

## 9. Validation

Each check is a test with `@pytest.mark.reference(...)` in the plugin's tests, so it appears in the validation
register.

1. **Formulas by hand.** The identity, the decomposition (contributions summing to the change, to 1e-12), the
   debt-stabilising balance and GFN on small examples worked by hand, and the special cases (zero foreign-currency
   debt; zero growth and inflation; a pure depreciation) against Escolano's (2010) formulas.
2. **The Debt Dynamics Tool's published method** (DDT, sections III–VI): the manual's equations for debt with local-
   and foreign-currency debt, its scenarios (section VI.A–D) and its fan chart (VI.E: joint normal, contemporaneous
   covariance, 1,000 paths, 12 years). The check is against the manual's equations and any worked numbers it prints,
   not against the workbook, whose content is not used (decision 3); stochastic percentiles within Monte Carlo
   error. *(Where the DDT workbook is downloaded from is not stated in the manual; not needed for this check.)*
3. **The guidance notes' own worked numbers.** The LIC GN's Table 4 (p. 31): the composite indicator from its printed
   10-year averages, 2.82 (current) and 2.85 (previous), to the printed digits; the threshold and signal rules on
   constructed cases that sit just either side of each threshold and benchmark. The SRDSF GN's example output tables
   (the summary table with the DFI, GFI and MTI components) as printed.
4. **Published country DSAs.** A joint LIC DSA (2018 framework) and an SRDSF country report (for example IMF Country
   Report 26/25, which prints the fan chart width, the probability of non-stabilisation and terminal debt): baseline
   paths and decomposition tables from the report's printed assumptions, to the printed decimals; stress-test paths
   where the report prints their inputs; the LIC DSF signals exactly, given the report's PV ratios; the DFI, GFI and
   MTI exactly from the report's printed metrics (this also pins down the units of section 1); the fan-chart metrics
   themselves only approximately, as the history and draws are not printed, with the tolerance stated.
5. **An independent implementation.** debtkit (R, MIT licence, on CRAN; decomposition, debt-stabilising balance,
   stress tests, Monte Carlo fan charts and heat maps, *verified* from its CRAN listing): the same inputs through both,
   deterministic outputs to 1e-10, fan-chart percentiles from the same normal draws. Others found:
   `eu-debt-sustainability-analysis` (Python; a replication of the European Commission's DSA by Darvas, Welslau and
   Zettelmeyer's Bruegel work, deterministic and stochastic classes; its licence was not confirmed) and a Python port
   of the IMF's teaching "Tiny DSA" workbook (`py-tiny-dsa`; licence not checked). No open-source code from the IMF,
   the World Bank or the ESM was found.
6. **Recovery.** Stochastic DSA on shocks from a known distribution: the simulated percentiles converge to the
   analytic ones (a one-currency identity with normal shocks and no reaction function has a computable distribution
   one year ahead).

## 10. A how-to page and a teaching lab

- **How-to (`assess-debt-sustainability.md`, in the plugin's help topics):** load the example country; map the
  profile; check the identity on history; project from a forecast round; read the decomposition; run the standard
  stress tests; simulate a fan chart; make the brief. Both "In the app" and "In code" sections, as the existing
  how-to pages.
- **Lab (an exercise pack in the plugin):** (1) compute one year's debt change by hand and check it against
  `decompose`; (2) find the debt-stabilising balance and explain why r − g matters; (3) a 30 per cent depreciation
  with 60 per cent foreign-currency debt; (4) estimate a Bohn reaction function and test ρ > 0; (5) compare fans from
  normal and bootstrapped shocks and explain the asymmetry; (6) read the result against the LIC DSF thresholds and
  discuss what the mechanical signal leaves to judgement.

## 11. Phases and size

Rough figures for one developer who knows the codebase; tests about as much again.

| Phase | What | Lines | Days |
| --- | --- | --- | --- |
| 1 | The plugin's skeleton; `DebtProfile`, `Assumptions`, `DSA`; the identity and both decompositions; GFN; debt-stabilising balance; stress tests (generic, the 2013 MAC set and the DDT's); views, dialogs, help, example data; checks 1, 2 (deterministic) and 5 | 1,800 | 15–20 |
| 2 | `simulate`: normal, bootstrap (blocks), BVAR/VAR, model draws; reaction functions; `StochasticDSA` and its metrics; the core additions of section 8; checks 2 (stochastic) and 6 | 1,200 | 12–18 |
| 3a | LIC DSF 2018: composite indicator and classification (with the two-signal rule), PVs from loan terms at the 5 per cent discount rate, the five indicators, thresholds and benchmark, the standardised, contingent-liability and tailored stress tests, the mechanical signals, the market-financing signal, granularity; checks 3 and 4 for the LIC DSF | 900 | 9–13 |
| 3b | MAC SRDSF medium term: the SRDSF fan chart (two-year blocks, centring, initial-debt uncertainty), its three metrics, DFI, GFI (its standardised bank stress scenario as inputs), MTI and signals; the triggered stress scenarios; checks 3 and 4 for the SRDSF | 800 | 8–12 |
| later | The 2027 LIC DSF preset, once its guidance note is published | | 5–10 |
| **Total** | | **about 4,700** | **about 44–63**, plus the 2027 preset |

Decided: phase 1 first, before the multivariate filter (decision 1), and 3a before 3b (decision 2). Whether phase 2
or 3a comes next is open (question 1). Phase 1 alone is useful: a recorded, auditable deterministic DSA with its decompositions and stress tests.

## 12. Left out, and risks

- **Left out:** the final risk ratings and sustainability assessments (judgement); the SRDSF near-term logit (its
  coefficients were not found in usable published form, and country documents do not publish its results); the
  SRDSF fan chart's realism adjustment (it needs the IMF's centrally computed comparator histograms) and the central
  debt-revision standard deviations unless the user supplies them; debt management strategy (cost–risk analysis of borrowing
  strategies, the MTDS tool's domain); sub-national debt; contingent-liability models beyond a stated shock; the
  long-term modules (demographics, climate). Each a **gap** when the plugin is built.
- **Risks:** framework revisions make phase 3 a moving target — the LIC DSF's 2026 review changes the indicators and
  thresholds from the second half of 2027: presets are versioned by guidance note and the 2018 one stays available
  for back-dated work; mistaking a reimplementation for the official tool: every framework result is labelled as
  PyMetrix's implementation (decision 3); data definitions (debt coverage, gross or net) that
  differ between sources: the profile records coverage and the identity check flags mismatches.

## 13. Open questions for the owner

*Decided (3 December 2026):* the order (DSA phase 1 before the multivariate filter), the LIC DSF before the MAC
SRDSF, and reimplementation from published guidance only with every result labelled as PyMetrix's implementation
(the Decisions block at the top), and questions 1 to 3 below (decisions 5 to 7). Still open: questions 4 and 5.

1. **After phase 1: the stochastic DSA (phase 2) or the LIC DSF module (3a)?** *Recommendation:* 3a. Its rules are
   fully published and mechanical, it serves the primary audience, and it needs no core change; phase 2 needs the
   core additions of section 8. **Decided:** 3a next, then phase 2.
2. **The 2027 LIC DSF.** Build 3a on the 2018 guidance note now, knowing it is replaced in the second half of 2027, or
   wait for the new guidance note? *Recommendation:* build on 2018 (it is what countries use until then, and back-dated
   analyses will keep needing it) and add 2027 as a second preset. **Decided:** build on 2018.
3. **Asking the institutions.** *Recommendation:* tell the IMF's and World Bank's DSA teams informally about the
   reimplementation and the labelling, and offer them the validation tables to review; not a condition for building.
   **Decided:** not yet.
4. **Loan-level data and present values.** Phase 3a's PVs need creditor or loan terms. Accept a documented CSV layout
   only, or readers for Meridian and DMFAS exports? *Recommendation:* the layout only, until a user asks.
5. **Annual only?** *Recommendation:* yes; quarterly fiscal data are rarely complete enough in the target countries.

## References

- Acosta-Ormaechea, S. and L. Martinez (2021), "A Guide and Tool for Projecting Public Debt and Fiscal Adjustment
  Paths with Local- and Foreign-Currency Debt", IMF Technical Notes and Manuals 2021/005.
  <https://www.imf.org/en/Publications/TNM/Issues/2021/05/28/A-Guide-and-Tool-for-Projecting-Public-Debt-and-Fiscal-Adjustment-Paths-with-Local-and-460153>
- Berti, K. (2013), "Stochastic public debt projections using the historical variance-covariance matrix approach
  for EU countries", European Economy Economic Papers 480. <https://ideas.repec.org/p/euf/ecopap/0480.html>
- Bohn, H. (1998), "The behavior of U.S. public debt and deficits", *Quarterly Journal of Economics* 113(3),
  949–963.
- Bouabdallah, O., C. Checherita-Westphal, T. Warmedinger, R. de Stefani, F. Drudi, R. Setzer and A. Westphal
  (2017), "Debt sustainability analysis for euro area sovereigns: a methodological framework", ECB Occasional Paper
  185 (the search found it as an Occasional Paper, not a Working Paper; the English file's address not confirmed).
- Celasun, O., X. Debrun and J. D. Ostry (2006), "Primary surplus behavior and risks to fiscal sustainability in
  emerging market countries: a 'fan-chart' approach", *IMF Staff Papers* 53(3); IMF Working Paper 06/67.
  <https://www.imf.org/en/publications/wp/issues/2016/12/31/primary-surplus-behavior-and-risks-to-fiscal-sustainability-in-emerging-market-countries-a-18930>
- Coverdale, C. (2026), debtkit: Debt Sustainability Analysis and Fiscal Risk Assessment, R package (MIT).
  <https://cran.r-project.org/web/packages/debtkit/index.html>
- Escolano, J. (2010), "A Practical Guide to Public Debt Dynamics, Fiscal Sustainability, and Cyclical Adjustment of
  Budgetary Aggregates", IMF Technical Notes and Manuals 2010/002.
  <https://www.imf.org/en/publications/tnm/issues/2016/12/31/a-practical-guide-to-public-debt-dynamics-fiscal-sustainability-and-cyclical-adjustment-of-23498>
- European Stability Mechanism (2023), "The stochastic debt fanchart in the IMF's Sovereign Risk and Debt
  Sustainability Framework", conference slides, 30 November 2023.
  <https://www.esm.europa.eu/system/files/document/2024-01/ESM-20231130%20%28IMF%2C%20Stochastic%20DSAs%29%20v2.pdf>
- Ghosh, A. R., J. I. Kim, E. G. Mendoza, J. D. Ostry and M. S. Qureshi (2013), "Fiscal fatigue, fiscal space and debt
  sustainability in advanced economies", *Economic Journal* 123, F4–F30. <https://ideas.repec.org/a/ecj/econjl/vy2013ipf4-f30.html>
- Gill, I. and B. Pinto (2024), "Making the Market Access Countries' Debt Sustainability Framework Relevant for
  Emerging Markets", World Bank Policy Research Working Paper 10831. <https://ideas.repec.org/p/wbk/wbrwps/10831.html>
- IMF (2013), "Staff Guidance Note for Public Debt Sustainability Analysis in Market-Access Countries".
  <https://www.imf.org/external/np/pp/eng/2013/050913.pdf>
- IMF (2021), "Review of the Debt Sustainability Framework for Market Access Countries", Policy Paper 2021/003.
  <https://www.imf.org/-/media/files/publications/pp/2021/english/ppea2021003.pdf> (read: Annex V on the logit
  model; the fan chart's block bootstrap)
- IMF (2022), "Staff Guidance Note on the Sovereign Risk and Debt Sustainability Framework for Market Access
  Countries", Policy Paper 2022/039.
  <https://www.imf.org/en/publications/policy-papers/issues/2022/08/08/staff-guidance-note-on-the-sovereign-risk-and-debt-sustainability-framework-for-market-521884>
- IMF, "Sovereign Risk and Debt Sustainability Analysis for Market Access Countries" (the framework's page, with the
  public template). <https://www.imf.org/en/publications/dsa/sovereign-risk-and-debt-sustainability-analysis-for-market-access-countries>
- IMF (2026), Republic of Poland: Article IV consultation, Country Report 26/25 (an SRDSF application with fanchart
  metrics). <https://www.imf.org/-/media/files/publications/cr/2026/english/1polea2026001-source-pdf.pdf>
- IMF and World Bank (2018), "Guidance Note on the Bank-Fund Debt Sustainability Framework for Low Income Countries"
  (dated 26 December 2017; published February 2018).
  <https://www.imf.org/-/media/files/publications/pp/2017/pp122617guidance-note-on-lic-dsf.pdf>
  Also at <https://documents1.worldbank.org/curated/en/513741518471205237/pdf/LIC-DSF-SGN-2017-Clean-Feb0718-02082018.pdf>
  (the copy read for this note).
- IMF (2013), "IMF Executive Board Approves Unification of Discount Rates Used in External Debt Analysis for
  Low-Income Countries", press release 13/408. <https://www.imf.org/external/np/sec/pr/2013/pr13408.htm> (seen in
  search results, not read)
- IMF (2026), "IMF Executive Board Reviews the Joint IMF-World Bank Debt Sustainability Framework for Low Income
  Countries", press release 26/296, 21 September 2026.
  <https://www.imf.org/en/news/articles/2026/09/21/pr26296-lics-imf-executive-board-reviews-the-joint-world-bank-debt-sustainability-framework>
- IMF, "IMF Copyright and Usage". <https://www.imf.org/en/about/copyright-and-terms>
- World Bank, "Debt Sustainability Framework" (Debt & Fiscal Risks Toolkit; the 2026 review's approval and timing;
  links to the LIC DSF templates by country). <https://www.worldbank.org/en/programs/debt-toolkit/dsf>
- World Bank (2026), "Review of Bank-Fund Debt Sustainability Framework for Low Income Countries: Public Consultation
  on Staff Reform Proposals" (slides).
  <https://documents1.worldbank.org/curated/en/099060126174517373/txt/BOSIB-316265d8-3180-427c-b4be-f45370f22658.txt>
- World Bank, "Terms and Conditions". <https://www.worldbank.org/en/about/legal/terms-and-conditions>
- IMF and World Bank (2026), "2026 Review of the LIC DSF", background note for public consultation (not read).
  <https://www.imf.org/-/media/files/about/partners/cso/2026-lic-dsf-review-background-note-for-public-consultation.pdf>
- Welslau, L. et al., eu-debt-sustainability-analysis (Python replication of the European Commission's DSA, with the
  Bruegel work of Darvas, Welslau and Zettelmeyer 2024). <https://github.com/lennardwelslau/eu-debt-sustainability-analysis>

Read in full or in the parts cited, 3 December 2026: the 2018 LIC DSF guidance note, the 2022 SRDSF guidance note,
the 2021 MAC DSA review (Annex V and the fan chart section), the 2013 MAC DSA guidance note, the DDT manual, Celasun,
Debrun and Ostry (2006, working paper), the IMF's and World Bank's terms, the IMF's SRDSF page, the World Bank's DSF
page and the 2026 consultation slides. Still unconfirmed: the SRDSF logit's coefficients in usable form; the GFI's
exact weights ("close to equal"); the units in which the DFI's metrics enter and the institutions index's sample
minimum and range; the 2027 LIC DSF's thresholds and coefficients (not yet published); the EU DSA replication's and
py-tiny-dsa's licences; the ECB framework (not read); the IMF and World Bank SDMX coverage of WEO, GFS and IDS. DOIs
are left out until `scripts/check_references.py` confirms them.
