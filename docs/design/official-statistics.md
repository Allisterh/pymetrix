# Official statistics production: the `pymetrix-official-stats` plugin

> **Status (3 December 2026; updated 6 December 2026).** A scoping note for the owner to approve or change. Phase 0,
> the core exposures (extension API 1.14), was built on 5 December 2026; phases 1a, 1b and 2 are built (below). It depends on
> the core series operations being added on `feature/index-ops` (rebasing, splicing, chain-linking, the Laspeyres,
> Paasche, Fisher and Törnqvist formulas, contributions to growth, deflating), which were not on `origin` when this
> note was written; section 3 says what the plugin needs from that work. The facts in sections 1 and 2 were re-checked
> the same day against the primary documents where they could be reached (the CPI and QNA manuals, CRAN, the
> τ-ARGUS and JDemetra+ repositories), and in a second pass against the HICP Methodological Manual 2024, the ESS
> seasonal-adjustment guidelines 2024 and the Eurostat SUT manual 2008 (ec.europa.eu), and the UN SUT handbook and
> the price-statistics working group's report to the UN Statistical Commission (unstats.un.org); what still could
> not be is listed at the end of section 2.1.
>
> **Phase 1a built (5 December 2026), on branch `feat/officialstats-cpi`:** `packages/pymetrix-official-stats`
> (0.1.0a1, on PyPI from 21 December 2026), the CPI compilation engine as a Python API: `Classification`, `WeightSet` (with
> price-updating), `ElementaryAggregate`, `PriceIndexSpec` with the `cpi-manual-2020` and `hicp-2024` rule sets, and
> `price_index` returning a `PriceIndex` (indices, weights used, imputation counts, contributions, linking,
> provenance). It uses core's `rebase`, `splice` and `price_update_weights`, and the existing `Provenance.from_inputs`
> rather than the confidentiality marker, recording counts and aggregate codes only. Checked against the CPI Manual
> 2020's Tables 8.1–8.5B, 8.9, 8.10, 8.11, 9.1, 9.2, 9.4, 9.5 and 9.11 (transcribed in the package's
> `tests/fixtures`). **Phase 1b (6 December 2026):** the Compile menu's Classification, Weights, Price index and Link
> price indices dialogs, the index tree, contributions and elementary-aggregate views, the Official statistics
> workspace and the CPI release report template; then replacements and quality adjustment (branch
> `feat/cpi-quality-adjustment`): a `replaces` column in the quotes, a `QualityAdjustment` per elementary aggregate
> (overlap, bridged overlap, class mean, comparable and link-to-show-no-change; option cost, quantity and hedonic, from a
> fitted equation or fitted with core's `Equation` on log price), counts of replacements and explicit adjustments by
> aggregate, the HICP's two-month limit reported as replacements due, link-to-show-no-change refused under
> `cpi-manual-2020`, and Compile → Quality adjustment…. Checked against Tables 8.6–8.8 (pp. 187–188), 6.5A–6.5C
> (pp. 131–133), 6.6 and 6.6A (p. 135), 6.7 (p. 137), the option-cost examples (paragraphs 6.123 and 6.127) and the
> hedonic examples (Tables 6.8–6.10A, paragraph 6.149), to the decimals printed, except three printed rows that use
> rounded intermediate figures or another method (the fixtures say which); Tables 6.1, 6.10B and 6.10C are symbolic.
> A hedonic adjustment fitted on a small synthetic dataset is checked against numpy's least squares (section 3.8,
> item 7, as a test; the exercise itself is not built). Not yet built: seasonal-item methods, the CPI lab, and the
> recorded-output checks against piar and IndexNumR.
>
> **Phase 2 built (6 December 2026), on branch `feat/qna-phase2`:** quarterly national accounts. A `QNARound` (each
> aggregate's indicator, annual benchmark, deflator, benchmarking method, indicator kind, seasonal-adjustment method,
> totals and sign; the chain-linking, reference year, deflator basis and direct or indirect adjustment of totals) and
> `compile_qna` (recorded `officialstats:compile_qna`; the note's `run_round`), which composes core's
> `TemporalDisaggregation`, `chain_link`, `contributions_to_growth` and `Dataset.seasonal_adjust` and returns a
> `QNAResult` (the note's `CompilationRound`): current prices, chain-linked volumes, implicit deflators, contributions,
> the chain discrepancy, the benchmarks, totals adjusted directly and indirectly with a residual-seasonality F test,
> and flash rounds whose missing last indicator quarters are extrapolated. `qna_revisions` builds the revisions
> triangle of successive rounds as a core `VintageTable`, with the Manual's revisions indicators. Compile → QNA
> round…, QNA compilation… and QNA revisions…, views, a help topic and a QNA release template. Checked through the
> workflow, to the decimals printed, against the QNA Manual's Example 6.2 (p. 95; the sixteen quarters, the BI ratios
> and the extrapolated year), Examples 8.6 and 8.7 (pp. 187-190, from Example 8.2's inputs: chain indices, chain
> volumes and discrepancies, quarterly and annual) and Examples 12.1 and 12.2 (pp. 260-261: the triangle and MR, MAR,
> STDR and RR); the fixtures are in the plugin's `tests/fixtures`. Seasonal adjustment goes through `Dataset.
> seasonal_adjust` (a stable module) on pymetrix 0.1.0a25 and through the 1.14 names (`seasonal_method`) where they
> exist. Not yet built: contributions for the one-quarter overlap, Fisher volumes (Example 8.8), flash estimates
> from the nowcasting tools, and reconciling components that add into two totals with controls at once. (Cholette-Dagum
> benchmarking, reconciliation and the checks against R's tempdisagg: built, see below and `docs/validation.md`.)
>
> Reconciliation (19 December 2026): `QNARound(reconcile="two-step" | "denton")` and `compile_qna(..., controls=)`,
> independent quarterly current-price estimates of totals, a column named after each. Two-step (Examples 6.7 and
> 6.8): each aggregate benchmarked by its own method, then core's `reconcile(method="relative")`, min sum ((R - B) /
> B)^2, the Manual's equation 22, added to core for this. Denton (Example 6.6): the indicators benchmarked and
> reconciled in one step by `reconcile(method="denton")`; its aggregates must use Denton benchmarking, and since the
> criterion weighs components by their indicators' levels (checked: scaling the indicators to the benchmarks first
> no longer reproduces Example 6.9's ratios), an indicator whose annual values are more than twice or less than half
> its own is reported in the provenance. Reconciliation runs at current prices after benchmarking and before
> deflation. Both reproduce Examples 6.6 and 6.8 through `compile_qna` (within a printed digit: the printed inputs are
> rounded). A component in two reconciled totals is refused.
>
> Cholette-Dagum (7 December 2026): core now has `TemporalDisaggregation(method="cholette-dagum")` (proportional or
> additive, AR(1) error, multiplicative, additive or no bias), checked against Example 6.3 (p. 101) to the decimals
> printed (`tests/test_qna_manual_examples.py`). It is not in pymetrix 0.1.0a25, the plugin's floor, so the plugin
> leaves it out of `BENCHMARKING`; it becomes available to the QNA workflow (`QNAAggregate(method="cholette-dagum")`)
> once the plugin's floor reaches the pymetrix release with it. **Done (19 December 2026):** the floor is 0.1.0a30
> (Cholette-Dagum shipped in 0.1.0a26), `BENCHMARKING` has `cholette-dagum`, and `compile_qna` reproduces Example 6.3
> to the decimals printed (`packages/pymetrix-official-stats/tests/test_officialstats_qna_manual.py`).

Design note, 3 December 2026 · pymetrix 0.1.0a23 at `main` e5d38d7 · extension API 1.12 · a proposal · builds on
the owner's decision that new domain toolkits start as plugins ([plugin-split.md](plugin-split.md)), the extension
API ([plugins.md](plugins.md)), provenance ([provenance.md](provenance.md)), the concepts
([../concepts.md](../concepts.md)) and the naming conventions ([../notes/api-conventions.md](../notes/api-conventions.md))

## Decisions

The owner decided, on 3 December 2026:

1. **Shape:** one plugin, `pymetrix-official-stats` (question 1), to be revisited after phase 2.
2. **Order:** CPI first, then the quarterly national accounts (question 2).
3. **Rule sets:** ship named rule sets, "CPI Manual 2020" and "HICP 2024", which refuse the choices a standard excludes
   and record in the specification which standard is claimed (question 3).
4. **Survey weighting:** in this plugin, limited to weights (question 4).
5. **Partners:** do not approach statistical agencies or other partners yet (question 7).

6. **Dependencies:** pysdmx as an optional extra; svy not until its licence and stability are clear (question 5).
7. **Core exposures:** expose the three `pymetrix.io` names the plugin needs rather than adding the module to
   `STABLE`, and build the confidentiality marker in core's provenance (question 6).
8. **Timing:** build the plugin after the 0.1.0a24 release, on the core index operations.
9. **Input-output linkages:** phase 3 adds, as an optional step after balancing, the Leontief inverse and backward
   and forward linkages (decided with [network-analysis.md](network-analysis.md), question 6).

Question 8 is closed: the chapter 8 numbers are not a discrepancy (section 2.1).

## The question

pymetrix is aimed at central banks, ministries and statistics offices, especially in lower-income countries. The
first two mostly *use* official statistics; statistics offices *make* them. Their production work is a recurring,
audited process: a CPI every month, quarterly national accounts every quarter, supply and use tables every year or
five, survey weights for each round. Much of it is still done in spreadsheets or in proprietary software, where a
compiler leaves and the method leaves with them. What would a plugin need to do so that an office can compile these
statistics in pymetrix, with every step recorded and replayable and every published figure traceable to its inputs?
And which parts should it build, which should it wrap, and which should it leave to tools that already do them well?

## Short answer

- **One plugin, `pymetrix-official-stats`, for production work in statistics offices**, built on the core: the
  series operations now being added (index formulas, chain-linking, contributions), temporal disaggregation and
  benchmarking, reconciliation, seasonal adjustment (core and `pymetrix-seasonal`), vintages and release calendars,
  reports and provenance. The name is open (section 3.1).
- **Prices first.** Phase 1 is CPI compilation: elementary aggregates (Jevons, Dutot, Carli and their weighted
  forms), a weight hierarchy with weight and price reference periods, price-updating, re-weighting and linking,
  imputation of missing prices, and contributions to inflation. It is validated on the numerical examples of the
  ILO/IMF *CPI Manual: Concepts and Methods* (2020), chapter 8. It is the most common recurring task in the offices
  pymetrix is aimed at, the method is codified, and no Python tool does it as a compilation workflow (section 2.3).
  The Manual's chapter 8 and 9 tables (elementary indices, missing prices, aggregation, price-updating, linking,
  decomposition of index changes) are the phase's test set.
- **Then quarterly national accounts** (phase 2): a compilation workflow that strings together what core already
  has (benchmarking, reconciliation, seasonal adjustment, vintages) with chain-linking by annual overlap, direct and
  indirect seasonal adjustment of aggregates, flash estimates and revision triangles. Most of the numerics exist;
  the work is the workflow, the views and the validation against the IMF *QNA Manual* (2017).
- **Then supply and use balancing and survey weighting** (phase 3): RAS and GRAS, least-squares balancing (core's
  reconciliation already solves the quadratic problem), design weights, calibration and raking.
- **Later and optional:** statistical disclosure control of published tables, and SDMX output. Core reads SDMX but
  writes none (section 1.6).
- **Build the compilation logic; wrap or check against mature tools.** The index-number logic is small and must
  carry pymetrix's provenance cell by cell, so it is native. The R packages that do it (IndexNumR, PriceIndices,
  piar, tempdisagg, survey) are GPL and R-only and serve as recorded test oracles, not dependencies. piar's design
  is the closest to the one proposed; it moved from MIT to GPL (≥ 3) in 0.11.0 (October 2026), so it is an oracle,
  not a source of code (section 2.4).
- **Confidential microdata stay out of provenance.** Results record which prices, weights and formulas were used,
  and which cells were imputed, by count and identifier of the elementary aggregate, never by the price values or
  the outlet (section 3.6).

## Conventions in this note

- **Verified** means checked for this note, on the date above, against the primary source named: the document
  itself (with page and table), CRAN's package page, PyPI's metadata, or the licence file in the project's
  repository. "As quoted" means a search result quoting the source, where the source itself could not be reached.
- *(unconfirmed)* marks a fact that could not be checked against its primary source, with the reason. Eurostat's
  site and unstats.un.org were unreachable when this note was first written and were reached in the second pass;
  EUR-Lex was still refused by this environment's network proxy, so the HICP implementing regulation is cited as
  the HICP Manual quotes it. Each unconfirmed fact must be checked before a test or a help topic relies on it.
- **Inferred** marks a judgement of this note, not a fact.
- No DOI is typed from memory (CONTRIBUTING.md); the one given (GRAS) was returned by RePEc's page.
- CPI Manual references are to the 2020 edition's printed page numbers, which are the same in the IMF copy (PDF of
  10 December 2020) and the ILO copy (PDF of 19 November 2020); the index values in chapter 8's tables are identical
  in the two.

## 1. Who it is for, and the workflows

The users are compilers in national statistics offices, in central banks that compile statistics (many do the
national accounts or a CPI), and the trainers and technical-assistance advisers who work with them. The teaching use
is the second audience: a CPI lab (section 3.8).

What follows says, for each workflow, what pymetrix has today and what is missing.

### 1.1 CPI and PPI compilation

A CPI is a two-stage index. Prices of individual products in outlets are combined, without weights or with weights
only where the office has them, into an **elementary aggregate** index (rice in the capital, say). Elementary indices
are then combined, with expenditure weights, up a classification (COICOP 2018 for the CPI) into **higher-level
indices** and the all-items index.

- **Elementary aggregates.** Carli (the arithmetic mean of price relatives), Dutot (the ratio of arithmetic mean
  prices) and Jevons (the geometric mean of price relatives, equal to the ratio of geometric mean prices). Their
  properties decide which to use (*CPI Manual 2020*, chapter 8; *Theory* 2025):
  - Carli fails the time-reversal test and has an upward bias; **chained Carli is discouraged**.
  - Dutot fails the commensurability (units of measurement) test, so it suits only homogeneous products.
  - Jevons satisfies both and is transitive, so direct and chained Jevons agree, and it is the formula "increasingly
    used".
  - The 2020 Manual's illustration (Tables 8.1 to 8.3, p. 178, seven varieties over a base month and January to
    July; paragraphs 8.20 to 8.25, p. 179): between April and May the same prices are switched between varieties
    ("price bouncing"); the Carli rises while Dutot and Jevons do not. In June every price is 10 per cent above the
    base and the chained Carli shows 117.4; in July every price is back at the base and the chained Carli shows
    106.7 (Table 8.3). The 29 per cent figure often quoted is the *2004* Manual's example (four products; Table 9.1,
    p. 156, and paragraph 1.266, p. 31, of *Theory and Practice*), not the 2020 one.
  - Where weights exist within an aggregate, the weighted forms are the Laspeyres and the geometric Laspeyres; Table
    8.9 (p. 189) is a weighted elementary index.
  - The HICP excludes Carli by property, not by name (verified, *HICP Methodological Manual* 2024, section 8.3).
    Article 12 of Commission Implementing Regulation (EU) 2020/1148, as the Manual quotes it (p. 262), requires an
    elementary formula that is transitive, or one that satisfies time reversal and compares current prices directly
    with the base period; the Manual reads this as allowing Jevons and Dutot, and multilateral formulas that are
    transitive and time-reversible (p. 262; Regulation 1749/96, which it repealed, allowed only Jevons or Dutot, p.
    261). The direct Carli fails time reversal and the chained Carli fails transitivity (p. 264), and "the chained
    Carli should be avoided because it can produce potentially substantial upward bias" (p. 265). The regulation's
    own text *(unconfirmed: EUR-Lex was refused by this environment's network proxy)*. The 2020 CPI Manual's
    appendix on the HICP (Appendix 1, pp. 343–345) says only that elementary indices may be unweighted or weighted,
    that the HICP is a Laspeyres-type index chain-linked annually through December, and that its index reference
    period is 2015; it states no rule on Carli. (The price-statistics working group's report to the UN Statistical
    Commission of December 2024, E/CN.3/2025/15, paragraph 6, p. 3, says the HICP is re-referenced to 2025 from
    January 2026.)
- **Weights and reference periods.** Three periods matter and are routinely confused: the **weight reference
  period** *b* (the year of the household budget survey), the **price reference period** 0 (where the index is
  linked, often December or January), and the **index reference period** (where it equals 100). A Lowe index uses
  quantities of *b* valued at prices of 0, which means **price-updating** the expenditure shares of *b* by the price
  change from *b* to 0; a Young index uses the shares of *b* as they are. Both are in practice; the office must say
  which, and the result must record it. The Manual's chapter 9, "Updating CPI weights and linking new to previous
  CPI series", works this through: Table 9.2 (p. 204) price-updates weights from the weight reference period, and
  Tables 9.3 and 9.4 (pp. 206–207) compile the updated CPI with the same and with a new price reference period.
- **Re-weighting and linking.** New weights each year or every few years; the new series is linked to the old at a
  link month (one-month overlap; or December-to-December annual chain-linking). The link month, and the index
  reference period, are recorded so the series can be rebuilt. Chapter 9's Tables 9.1 (a chain index, p. 199),
  9.5 to 9.8 (linking by a single-period overlap, to a previous annual average, to an old index reference period, and
  by an annual overlap, pp. 209–213), 9.9 (partial weight updates at the COICOP class level, p. 214), 9.10 (chained
  linking factors, p. 216) and 9.11 (decomposition of index changes, p. 218) are the linking and contributions
  examples; chapter 8's Tables 8.10 and 8.11 (p. 197) aggregate elementary indices, the second across locations.
- **Missing prices and imputation.** Temporarily missing prices (seasonal items out of season, a stock-out) are
  imputed, usually by the change in the other prices of the same aggregate (*class-mean* imputation) or of a
  higher one. Carrying the last price forward "is not recommended, except in the case of fixed or regulated prices"
  because it "biases the resulting index toward zero change" (paragraph 8.56, p. 183; in the same words, paragraph
  6.61, p. 129, "should be avoided and is acceptable only in the case of fixed or regulated prices"; and p. 16).
  Tables 8.4A to 8.5B (pp. 184–185) show the elementary indices with a missing price excluded and imputed; Tables
  6.3 and 6.4 (pp. 127–128) show imputation. Permanently
  missing products are replaced; the replacement's price is linked in by one of the quality-adjustment methods.
  Chapter 6 of the 2020 Manual is "Temporarily and Permanently Missing Prices and Quality Change" (verified).
  The HICP adds a time limit: under Article 9 of Regulation 2020/1148, as the HICP Manual gives it (section 5.6.1,
  p. 142), an estimated price may be used for no longer than two months, after which a replacement is selected;
  this does not apply to seasonal products or others expected to return.
- **Quality adjustment.** Implicit methods (overlap, bridged overlap, class-mean imputation, link-to-show-no-change)
  and explicit ones (option costs, quantity adjustment, **hedonic** regression). Hedonic adjustment is an ordinary
  regression of log price on characteristics: pymetrix fits it today (`fit`), and the plugin applies its
  coefficients to the replaced product. Chapter 6 has the worked cases: overlap (Tables 6.1, 6.5B, 6.6, pp.
  123–135), link-to-show-no-change (Table 6.6A, p. 135), quantity adjustment (Table 6.7, p. 137) and hedonic
  regression and imputation (Tables 6.8 to 6.10B, pp. 141–144); chapter 8's Tables 8.6 to 8.8 (pp. 187–188) replace
  varieties with and without overlapping prices.
- **Seasonal items.** Products in the basket for only part of the year: fixed weights with imputation out of season,
  or variable weights within a fixed group weight. The Manual and the HICP manual each give methods; the plugin
  should support the two common ones, not all. The 2020 Manual's chapter 11 works an example with imputed prices
  for out-of-season items (Tables 11.1 and 11.2, p. 238). The HICP allows exactly these two for strongly seasonal
  products, the seasonal imputation method and the seasonal weights method (HICP Manual, section 7.1.4.1, p. 204),
  and rules out carrying the last price forward for them (p. 199); weakly seasonal products are not subject to the
  seasonal rules (p. 198).
- **PPI.** The same two-stage structure, with output weights by industry (ISIC) and product (CPC); the PPI Manual is
  older (2004). No update of it, or of the export and import price index (XMPI) manual, is reported under way. The
  Intersecretariat Working Group on Price Statistics' latest report to the UN Statistical Commission (E/CN.3/2025/15,
  19 December 2024, for the 56th session) lists only the CPI Manual's translations and the CPI *Theory* volume
  under "Update of the Consumer Price Index (CPI) Manual" (paragraphs 3–4, p. 2), and its annex says the research
  agenda "will be expanded to include PPI and XMPI once these manuals are updated" (p. 8); the Commission's decision
  56/114 (E/CN.3/2025/37, p. 16) endorsed the group's work programme and terms of reference without naming a PPI
  update (verified). The 57th session (March 2026) had no price-statistics item; the group's next report is on the
  provisional agenda of the 58th, 23–26 February 2027 (E/CN.3/2026/35, chapter I, pp. 5–6), so whether it
  announces a PPI update is *(unconfirmed: that report has not been issued)*. The design covers it by keeping the
  classification and weights general; PPI-specific practice (transfer prices, contract prices) is out of scope.

**What exists in pymetrix:** none of the elementary or aggregation logic; `Variable.base_period`, `Measure.INDEX`
and `Prices.CHAINED` (`metadata.py`) as metadata; `Status.ESTIMATED` and `Status.PROVISIONAL` in `Dataset.flags`,
which can mark imputed cells; large-Parquet reading for the price microdata (section 3.5). Rebasing, chain-linking
and the higher-level formulas come with `feature/index-ops`.

### 1.2 Quarterly national accounts

| Step | QNA Manual 2017 | In pymetrix now |
| --- | --- | --- |
| Benchmarking quarterly indicators to annual totals | ch. 6, "Benchmarking and Reconciliation" (verified); Example 6.2, the proportional Denton method, p. 96 | `TemporalDisaggregation`: Chow-Lin (ML and min-RSS), Fernández, Litterman, Denton-Cholette proportional and additive, in first or seasonal differences; Cholette-Dagum with AR(1) error (Example 6.3, p. 101; after 0.1.0a25); exact or soft constraints; any aggregation matrix (calendar and fiscal years); extrapolation past the last year (`src/pymetrix/disaggregation.py`); Data → Temporal disaggregation... |
| Reconciling components with a total | ch. 6 | `reconcile`: multivariate Denton (Di Fonzo and Marini 2011; Example 6.6), least-squares balancing (Stone, Champernowne and Meade 1942), relative least squares (equation 22; Examples 6.7 and 6.8), weighted; fixed components; contradictions reported (`reconciliation.py`); Data → Reconcile components... |
| Seasonal adjustment | ch. 7, "Seasonal Adjustment" (verified); direct against indirect adjustment discussed, with no worked example | classical and STL in core (`seasonal.py`); X-13ARIMA-SEATS and TRAMO-SEATS (JDemetra+) in `pymetrix-seasonal`; calendar regressors (trading days, Easter, leap year). **No direct-against-indirect adjustment of aggregates**, and no check of residual seasonality in an indirectly adjusted total |
| Price and volume measures, chain-linking | ch. 8, "Price and Volume Measures" (verified): Examples 8.2 to 8.4 (Laspeyres-type and Fisher volume measures), 8.6 (annual overlap, pp. 187–188), 8.7 (one-quarter overlap), 8.8 (chain-linking and benchmarking quarterly Fisher indices), 8.9 (contributions to percent change) | coming with `feature/index-ops` |
| Early (flash) estimates | ch. 10, "Early Estimates of Quarterly GDP" (verified) | the nowcasting tools (bridge equations, dynamic factor models, MIDAS, `nowcast_*`), built for central-bank use; not organised as a flash-estimate production step |
| Revisions | ch. 12, "Revisions" (verified): Box 12.1, a compilation and revision schedule; Example 12.1, a real-time database or revisions triangle (paragraph 12.33) | `VintageTable` (from ALFRED or from the office's own datasets, `VintageTable.from_datasets`), `triangle()`, `first_release()`, `revisions()`; `revision_analysis` (Mankiw-Shapiro news and noise, Aruoba); `ReleaseCalendar` |

The gap is not the numerics but the **workflow**: a compilation round that takes this quarter's indicators, the
annual benchmarks and last quarter's published vintage, runs the agreed steps in order, and produces this quarter's
release, its revisions against the last, and the revision triangle, with each step recorded. pymetrix's sessions and
replay already make that possible in principle; the plugin gives it a shape (section 3.3).

### 1.3 Supply and use tables

- **Balancing** a supply table and a use table so that, for every product, supply equals use, and, for every
  industry, output equals input. Methods: **RAS** (biproportional scaling, Stone 1961), **GRAS** for tables with
  negative entries (Junius and Oosterhaven 2003; Temurshoev, Miller and Bouwmeester 2013, which relaxes a condition of
  the original, verified), and **least-squares balancing** with reliability weights (Stone, Champernowne and Meade
  1942), which core's `reconcile(method="least-squares")` already solves for a single total. The UN *Handbook on
  Supply and Use Tables and Input-Output Tables* (2018) balances in chapter 11 (with RAS, GRAS, TRAS, KRAS and the
  Stone method described, not worked, in Box 11.3, p. 345) and projects tables in chapter 18, whose section D works
  GRAS, SUT-RAS and SUT-Euro on Austria's 2005 and 2006 tables (verified; section 2.1). The Eurostat manual of 2008
  works a plain RAS example (Box 14.2, pp. 452–454; verified).
- **Deriving symmetric input-output tables** (product or industry technology assumptions) is a later step and out of
  scope here; pymrio (LGPL-3.0, verified on PyPI) already analyses input-output tables in Python. Phase 3 does add,
  as an optional step, the Leontief inverse and backward and forward linkages of an input-output coefficient matrix
  (the user's, or one from the balanced tables), returned as a `Network` (decision 9).

**What exists:** `reconcile`'s quadratic solver (a particular solution of the constraints and the minimum over their
null space); `pymetrix.matrix`. No RAS, no two-dimensional constraints.

### 1.4 Survey weighting

Design weights (inverse inclusion probabilities), non-response adjustment, and **calibration** to known totals:
linear (GREG), raking ratio (iterative proportional fitting on margins), and bounded (logit) calibration, after
Deville and Särndal (1992). Household budget surveys feed the CPI's weights, and labour-force surveys are among the
most common products of an office, so this belongs in the plugin, not in a survey package of its own *(inferred;
question 4)*. Variance estimation for complex designs (linearisation, replicate weights) is a larger task and is
left out at first.

**What exists:** nothing specific. `pymetrix.data` holds cross-sections and panels, and weighted estimation exists
for some estimators.

### 1.5 Imputation

Imputation recurs in every workflow: missing prices (1.1), missing indicator quarters (extrapolation, which
`TemporalDisaggregation` already does), item non-response in surveys (hot-deck, ratio, regression). The plugin
gives one vocabulary for it (section 3.2) and records every imputed cell's method in `Dataset.flags` and in the
result.

### 1.6 Disclosure control and SDMX output (later, optional)

- **Statistical disclosure control** of published tables: primary suppression (threshold, dominance rules such as
  *(n, k)* and p%), secondary suppression, and controlled rounding. τ-ARGUS (EUPL-1.2, verified from the licence
  file of its repository, sdcTools/tauargus; the repository ships Windows binaries and optional bindings to
  commercial solvers) and the R packages sdcTable (0.34.1, GPL-2 or GPL-3) and sdcMicro (5.8.2, GPL-2; both verified
  on CRAN) do this.
  The plugin should mark which cells would fail a rule and leave suppression patterns to those tools at first.
  Note that `pymetrix.disclosure` is a different thing: what a project may tell an AI assistant.
- **SDMX.** Core *reads* SDMX: `sdmx://` addresses through `pymetrix.ext.connectors` (SDMX-CSV and SDMX-ML
  structure-specific data from ECB, Eurostat, OECD, IMF, BIS, or the office's own service via
  `register_sdmx_provider`), and structure messages (`pymetrix.ext.sdmx_structure`, SDMX 2.1, with codes narrowed by
  content constraints) for the Series browser. It **writes none**: the writers are `.parquet`, `.csv` and `.xlsx`
  (`pymetrix.io`). An SDMX-CSV writer is small and native (it is a CSV with fixed columns); SDMX-ML could use pysdmx
  (BIS, Apache-2.0, verified on PyPI) or sdmx1 (Apache-2.0, verified), both compatible with BSD-3. The data
  structure definitions and code lists are the office's, so the writer maps series and their metadata to a given
  structure; it does not invent one.

## 2. Reference standards and existing tools

### 2.1 Standards to validate against

| Standard | Verified | Worked examples usable as tests |
| --- | --- | --- |
| ILO/IMF/OECD/Eurostat/UNECE/World Bank, *Consumer Price Index Manual: Concepts and Methods* (2020) | the document (IMF and ILO copies, 509 pages, read in full); chapters 1 "Introduction, Overview, and Basic Steps", 2 "Uses, Concepts, Scope, and Classifications", 3 "Expenditure Weights and Their Sources", 4 "Sampling", 5 "Price Collection and Validation", 6 "Temporarily and Permanently Missing Prices and Quality Change", 7 "Maintaining the Sample", 8 "Calculating Consumer Price Indices in Practice", 9 "Updating CPI Weights and Linking New to Previous CPI Series", 10 "Scanner Data", 11 "Selected Special Cases" | ch. 8: Tables 8.1–8.3 (Jevons, Dutot, Carli, direct and chained, complete prices, p. 178), 8.4A–8.5B (missing and imputed prices, pp. 184–185), 8.6–8.8 (replacements, pp. 187–188), 8.9 (weighted elementary index, p. 189), 8.10–8.11 (aggregation, p. 197). ch. 9: Tables 9.1–9.11 (chain index, price-updating, linking, partial weight updates, decomposition of index changes, pp. 199–218). ch. 6: imputation and quality adjustment, Tables 6.1–6.13 (pp. 123–153). ch. 10: chain drift (Table 10.1, p. 228) and splicing (Table 10.2, p. 231). ch. 11: seasonal items (Tables 11.1–11.2, p. 238). **No discrepancy between copies:** see below |
| *Consumer Price Index Manual: Theory* (2025) | released 30 June 2025; ISBN 9781513559605; the companion to the 2020 volume (verified, IMF bookstore and IMF page) | the axiomatic tests as property tests (time reversal, transitivity, commensurability, proportionality) on random prices, which need no published numbers |
| *Consumer Price Index Manual: Theory and Practice* (2004) | its chapter 9, "Calculating consumer price indices in practice", has Table 9.1, "Calculation of price indices for an elementary aggregate" (Carli, Dutot and Jevons, chained and direct; verified) | a second, older source of the same calculations (four products, January to July, p. 156; price bounce and the chained Carli's 29 per cent, p. 157 and paragraph 1.266, p. 31; read from the ILO's 2004 chapter files); useful because many offices still cite it |
| IMF, *Quarterly National Accounts Manual* (2017) | chapters 6, 7, 8, 10 and 12 read (titles in section 1.2) | ch. 6: Example 6.1 (pro rata and the step problem), **6.2 (proportional Denton, p. 96)**, 6.3 (proportional Cholette–Dagum with AR error, p. 101; reproduced by core's `method="cholette-dagum"` to the decimals printed, a test since 7 December 2026: its column heading says Ø = 0.8, the box and the numbers 0.84), 6.4 (positive and negative values), 6.5 (a small reconciliation problem), 6.6 (multivariate proportional Denton), 6.7–6.9 (two-step reconciliation). Core's `TemporalDisaggregation("y ~ x", method="denton")` reproduces Example 6.2's sixteen benchmarked quarters, 2010 to 2013 with 2013 extrapolated, to the one decimal printed (checked for this note; not yet a test). ch. 8: Example 8.6 (annual overlap, pp. 187–188; two products, 2010–2013, chain volume 1,524.7 and 1,560.2 in 2012 and 2013); its worked text has a typo, "80.36" for q1 2012's 380.4 at previous year's prices. The chapter exists in two PDFs (October 2017, `chapter8.pdf`, and October 2018, `chapterv8.pdf`) with the same tables; tests cite the 2018 one. ch. 12: Example 12.1, a revisions triangle |
| Eurostat, *HICP Methodological Manual*, 2024 edition (KS-GQ-24-003) | the document (516 pages; PDF of 26 September 2024); "completed in January 2024 and corrected in September 2024", with the 2018 edition listed as the previous one (Eurostat's catalogue page). Chapters 5 "Price collection", 7 "The treatment of special cases" and 8 "Index calculation" read for the rules below | rules rather than examples (verified): elementary formulas, section 8.3 (Article 12 of Regulation 2020/1148 as quoted, p. 262: transitive, or time-reversible and direct; Carli fails both, pp. 264–265; chained Carli "should be avoided", p. 265); missing prices, section 5.6.1 (an estimated price for at most two months, then a replacement, Article 9, p. 142); seasonal products, section 7.1 (seasonal imputation or seasonal weights only, p. 204; no carry-forward, p. 199). Tests check that a spec marked "HICP" refuses what the rules exclude. The regulation's own text *(unconfirmed: EUR-Lex refused by this environment's network proxy)* |
| Eurostat, *ESS Guidelines on Seasonal Adjustment*, 2024 edition (KS-GQ-24-012), and the 2015 edition (KS-GQ-15-001) | both editions exist; the 2024 edition (48 pages) read: section 5.4, "Direct and indirect approaches" (p. 23), whose best alternative (A) asks producers to choose direct or indirect adjustment on stated criteria and to monitor residual seasonality and calendar effects, "especially in the indirectly adjusted series"; 5.5 (p. 24) the same for geographical aggregates; 5.6 (pp. 24–25) annually chain-linked series; chapter 6, "Revision Policies" (pp. 26–29), with 6.2 preferring partial concurrent adjustment and a full review of the parameters at least once a year (p. 27) (verified). The 2015 edition was not re-read | direct against indirect adjustment, residual seasonality checks of indirectly adjusted aggregates, revision policy for seasonal factors. Guidance, not numbers: the tests are the checks it asks for |
| UN, *Handbook on Supply and Use Tables and Input-Output Tables with Extensions and Applications* (2018), Studies in Methods F/74/Rev.1 | the document ("edited white cover version", New York 2018; unstats.un.org PDF, 735 pages). Balancing is chapter 11, "Balancing the supply and use tables" (pp. 319–349), not 12 or 19: chapter 12 transforms SUTs into IOTs and chapter 19 is on extensions. Box 11.3 (p. 345) describes RAS, GRAS, TRAS, KRAS and the Stone method without numbers; Annex A to chapter 11 (pp. 350 ff.) is a numerical example of balancing by judgement, Tables A11.1–A11.5 unbalanced and their balanced counterparts, with no RAS. Chapter 18, "Projecting supply, use and input-output tables" (pp. 549–581): RAS and GRAS set out in section C (paragraphs 18.23–18.38) and worked in section D, "Numerical examples" (pp. 567–580) (verified) | ch. 18, section D: Box 18.2 (Austria's SUTs and industry-by-industry IOTs for 2005 and 2006, with one negative entry, p. 568); GRAS projecting the 2005 IOT to 2006's margins (paragraphs 18.80–18.83, results in Box 18.3, p. 570); SUT-RAS (paragraphs 18.84–18.88, Box 18.5, p. 574); SUT-Euro (Box 18.7, pp. 578–579). There is no plain RAS example; for that, the Eurostat manual below |
| Eurostat, *Manual of Supply, Use and Input-Output Tables* (2008, KS-RA-07-013) | the document (2008 edition, 592 pages, from Eurostat's catalogue page); chapter 14, "Updating and projecting input-output tables", section 14.3.1 "RAS procedure" (p. 451) (verified) | Box 14.2, "RAS procedure" (pp. 452–454): a three-industry input-output table for years 0 and 1, row and column multipliers over two iterations; Box 14.3 (p. 456) evaluates the result (MAD 0.0028, MAPE 1.5994). A plain RAS test |
| UN, *System of National Accounts 2008* and *2025 SNA* | the 2025 SNA was adopted by the UN Statistical Commission on 5 March 2025 (56th session), with BPM7; implementation encouraged by 2029–2030 (verified, IMF and UNSD) | definitions, not examples. The plugin's classifications and labels follow 2025 SNA where it differs, keeping 2008 SNA available while offices move |

**The reported discrepancy in chapter 8 is not real.** The first version of this note, from search results, said
that the IMF eLibrary's copy of chapter 8 gave a March Dutot of 104.8 and the IMF-hosted chapter PDF 108.1. Reading
the IMF copy of the whole Manual (PDF dated 10 December 2020) and the ILO copy (PDF dated 19 November 2020), every
index row of chapter 8's tables is identical in the two, and the three figures come from different tables of the same
text: 104.6 is the March Dutot in Table 8.1 (complete prices, p. 178); 104.8 is the March Dutot when variety 6's price
is missing, excluded or imputed (Tables 8.4A and 8.5A, pp. 184–185, and paragraph 8.60, p. 183, with the Jevons
106.4); and 108.1 is the March *chained Carli* in Table 8.3 (p. 178). The search results conflated them. The separate
chapter files and the IMF eLibrary pages could not be opened (the chapter file's address now gives "not found", and
the eLibrary refused the connection), so they were not compared; the full copies are what tests should cite.
Table 8.1's title prints as "Table 8.14" in the text layer because a footnote marker follows the number.

**Still not checked against the primary source:** the text of Implementing Regulation (EU) 2020/1148 itself
(EUR-Lex was refused by this environment's network proxy; its Articles 9 and 12 are cited as the HICP Manual quotes
them); and whether the price-statistics working group's next report, due for the Statistical Commission's 58th
session in February 2027, announces a PPI Manual update (not yet issued). The HICP Manual's rules, the UN SUT
handbook's chapters and examples, the Eurostat 2008 manual's RAS example, the working group's 2025 report and the ESS
guidelines' section 5.4 are now checked against the documents themselves.

### 2.2 Validation in practice

Each phase follows CONTRIBUTING.md's rule of an independent check for every number:

1. **Published examples first:** transcribe each worked example into `tests/fixtures/` with the document, edition,
   copy (URL), page and table, and check to the digits printed.
2. **Recorded output of other packages:** R's IndexNumR, PriceIndices and piar for indices; R's tempdisagg (GPL-3,
   1.2.0, verified on CRAN) for benchmarking, closing the gap `docs/validation.md` already lists (the
   disaggregation checks are against formulas written in the tests); R's `survey` (GPL-2 or GPL-3, 4.5, verified on
   CRAN) for calibration and raking. Run in a CI workflow from pinned R packages and committed, as the TRAMO-SEATS
   reference workflow does, so ordinary CI needs no R.
3. **Properties:** the axiomatic tests, aggregation consistency (a higher-level index computed directly equals the
   one built up from its parts), and constraints met after balancing.

### 2.3 Existing open-source tools

| Tool | Covers | Licence | Use in this plugin |
| --- | --- | --- | --- |
| IndexNumR (R, 0.6.0, 10 November 2023) | bilateral indices; multilateral GEKS (Fisher, Törnqvist, Walsh, Jevons or TPD), Geary-Khamis, weighted time product dummy; splicing; dissimilarity measures for linking | GPL-2 (verified on CRAN) | recorded test oracle |
| PriceIndices (R, 0.3.2, 27 November 2026) | scanner-data preparation (matching, filtering, classification); bilateral and multilateral indices | GPL-3 (verified on CRAN) | recorded test oracle; its scanner-data methods are a later phase |
| piar (R, 0.11.0, 12 October 2026) | the two-stage CPI structure: `elementary_index()` then `aggregate()` along an aggregation structure; methods from the CPI and PPI manuals | **GPL (≥ 3) since 0.11.0**; MIT up to 0.10.1 (verified: CRAN's page, both releases' DESCRIPTION files, and 0.11.0's NEWS: "License has changed from MIT to GPL (>= 3)") | the closest design match and the main oracle for phase 1; no code taken from it |
| PriceIndexCalc (Python, 0.7) | bilateral and multilateral price indices | MIT (verified on PyPI) | last release 0.7, 7 October 2023 (PyPI); a candidate oracle, not a dependency |
| JDemetra+ 3 (Java; R via the rjd3 packages) | seasonal adjustment (X-13, TRAMO-SEATS), benchmarking, temporal disaggregation; recommended by Eurostat for official statistics since February 2015 | EUPL-1.2 (verified: the licence files of jdplus-main and jdplus-benchmarking, which holds benchmarking and temporal disaggregation); the R interfaces rjd3bench 3.2.0 and rjd3toolkit 3.9.1 are "EUPL version 1.1 \| EUPL version 1.2" on CRAN | already used by `pymetrix-seasonal` (through JPype). Its benchmarking is a second reference for phase 2. EUPL is compatible with being called; its code is not copied into a BSD-3 package |
| tempdisagg (R, 1.2.0, 5 November 2025) | Chow-Lin, Santos Silva-Cardoso, Fernández, Litterman, Denton, Denton-Cholette | GPL-3 (verified on CRAN) | recorded oracle for core's disaggregation |
| tempdisagg (Python, 0.6.6) | the same methods in Python | MIT (verified on PyPI) | a further oracle; core already has the methods |
| survey (R, 4.5) | complex designs; post-stratification, calibration, raking; variance estimation | GPL-2 or GPL-3 (verified on CRAN) | recorded oracle for phase 3 |
| samplics (Python, 0.6.1) | sample selection, weighting (including calibration), estimation | MIT up to 0.4.22; 0.5 and 0.6 declare no licence and are marked "Development Status :: 7 - Inactive", naming svy as successor (verified on PyPI) | not a dependency |
| svy (Python, 0.37.0) | samplics' successor: design, sampling, weighting, analysis | MIT (verified on PyPI); depends on `svy-rs` (native, no licence declared on PyPI) and polars | watch; a dependency only once its native part's licence is clear and it is stable *(question 5)* |
| weightipy (Python, 0.4.2), ipfn (Python, 1.4.4), balance (Python, 0.24.0) | raking (iterative proportional fitting); balance also other weighting methods | MIT (verified on PyPI) | raking is about 100 lines natively; these are oracles |
| sdcMicro 5.8.2, sdcTable 0.34.1 (R); τ-ARGUS | disclosure control of microdata and tables | GPL-2; GPL-2 or GPL-3 (verified on CRAN); τ-ARGUS EUPL-1.2 (verified, repository licence file) | later: called or used as references, not wrapped |
| pysdmx (BIS), sdmx1 | reading and writing SDMX messages | Apache-2.0 (verified on PyPI) | optional dependency for SDMX-ML output |
| pymrio | input-output analysis | LGPL-3.0 (verified on PyPI) | out of scope; named so users know where to go |

**Inferred:** no open-source tool does CPI *production* (an office's monthly round from microdata, with weights,
imputation, replacements, linking, and an audit trail) as a recorded workflow; the R packages compute indices from
prepared data. That is the gap the plugin fills.

### 2.4 Build or wrap

- **Index numbers: build.** The formulas are a few lines each; what matters is the aggregation structure, the
  reference periods, imputation and provenance cell by cell, which no library gives in a form pymetrix can record.
  The GPL R packages cannot be dependencies of a BSD-3 plugin in any case. piar's two-stage structure is the model
  to follow and its output the oracle to match; since it is now GPL, the plugin is written from the manuals, not
  from piar's code.
- **Seasonal adjustment and benchmarking: use what pymetrix has**, adding direct-against-indirect comparison.
- **RAS and GRAS: build** (short iterative algorithms); least squares through core's `reconcile` machinery,
  extended to two-dimensional constraints.
- **Calibration and raking: build** (Deville-Särndal's distance functions are a Newton iteration), checked against
  R's `survey`; reconsider svy if it matures.
- **SDMX-ML output: wrap** pysdmx or sdmx1 as an optional extra; SDMX-CSV natively.
- **Disclosure control: wrap later**, or call τ-ARGUS or sdcTable, rather than reimplement suppression.

## 3. Proposed design

### 3.1 The package and its name

A package under `packages/` like `pymetrix-finance`: BSD-3, `dependencies = ["pymetrix>=..."]`, entry points for
plugins, commands, views, workspaces, menus, report templates and datasets; a workspace "Official statistics" and a
menu "Compile". Name options:

- `pymetrix-official-stats` (the working name): says who it is for; long.
- `pymetrix-official`: shorter; ambiguous ("official pymetrix plugin").
- `pymetrix-nso`: short; the abbreviation is not universal (NSI in Europe, INS, BPS, and central banks compile too).
- `pymetrix-compile`: names the activity; clashes with `Model.compile` in pymetrix's vocabulary.
- Two plugins, `pymetrix-prices` (CPI, PPI) and `pymetrix-accounts` (QNA, SUTs): matches how offices are organised
  and lets a price statistician install only prices. *Recommendation:* one plugin until phase 2 is built, then
  decide (question 1).

### 3.2 Objects

Following the concepts' principle that specification, settings, data and results are separate:

| Object | Kind | What it holds |
| --- | --- | --- |
| `Classification` | specification | a tree of codes with labels (COICOP 2018, a national variant, ISIC, CPC); levels; validity dates. Read from a table. Core's `CodeList` holds groups, not a tree with levels, so this is the plugin's own until core needs it |
| `WeightSet` | data | expenditure (or output) weights by code at one level, the **weight reference period**, the source (survey and year), and whether and to which **price reference period** they were price-updated |
| `ElementaryAggregate` | specification | a code, its formula (`jevons`, `dutot`, `carli`, `geometric_laspeyres`, `laspeyres`), direct or chained month to month, the strata (regions, outlet types) and their weights if any, the imputation rule, the seasonal-item rule |
| `PriceIndexSpec` | specification | a classification, the elementary aggregates at its lowest level, the higher-level formula (Lowe or Young; with index-ops, Laspeyres, Paasche, Fisher, Törnqvist where quantities exist), the weight set, the link month and linking method, the index reference period, the rounding and publication level, and a named rule set (`"cpi-manual-2020"`, `"hicp-2024"`) that refuses choices the rules exclude |
| `PriceObservations` | data | price microdata: period, product, outlet, stratum, price, quantity or size, flags (temporarily missing, replacement, sale, quality change), characteristics for hedonics. A `Dataset` with an entity axis (product × outlet) and a time axis, read from Parquet |
| `QualityAdjustment` | settings | overlap, bridged overlap, class-mean, comparable, link-to-show-no-change, option cost, quantity, hedonic (a fitted equation, or fitted on log price) (built) |
| `PriceIndex` | result | elementary and higher-level indices by period; the weights actually used (after price-updating); every imputed or quality-adjusted cell and its method; contributions to the all-items change; provenance |
| `CompilationRound` | result | a QNA or CPI round: inputs and their vintages, each step's result, the release produced, revisions against the last release |
| `BalancedTable` | result | a balanced supply and use table (or matrix), the method, iterations, the adjustments cell by cell, constraints' residuals |
| `CalibratedWeights` | result | weights, the distance function, bounds, iterations, the margins met, the ratio of calibrated to design weights |

Each result has the common verbs the API conventions note lists (`summary`, `to_frame`, `plot`, `provenance`,
`_repr_html_`) and its own views.

### 3.3 Verbs and calls

The concepts' verbs already include *compile* (`Model.compile()` returning a `ModelSystem`) and *aggregate*
(frequency conversion). One name per concept, so the plugin does not reuse them for index compilation:

```python
from pymetrix_official_stats import PriceIndexSpec, WeightSet, price_index, balance, calibrate

spec = PriceIndexSpec.from_tables("coicop.csv", aggregates="aggregates.csv", rules="cpi-manual-2020",
                                  link_month=12, reference_period="2024")
weights = WeightSet.read("hbs2023_weights.csv", weight_period="2023").price_updated(prices, to="2024-12")
cpi = price_index(spec, prices, weights)           # recorded: officialstats:price_index
cpi.table(level=2)                                   # indices by division
cpi.contributions("2026-11", over=12)                # contributions to 12-month inflation, by division
cpi.imputed()                                        # the cells imputed, by aggregate and method (counts, not prices)
cpi.link(new_cpi, at="2025-12")                      # a re-weighted series linked on
```

QNA (phase 2) composes core verbs rather than adding new estimators: a `QNARound` spec lists, for each aggregate,
its indicator, its benchmarking method (a `TemporalDisaggregation`), its deflator, the seasonal adjustment method and
whether the total is adjusted directly or as the sum of its adjusted parts, and the reconciliation; `run_round(spec,
indicators, annual, previous=vintages)` returns a `CompilationRound`. Every step inside is a recorded call, so the
round replays from the project, and `Session.script()` shows it as Python.

Arguments follow the conventions note: `data` for a Dataset, `span=(start, end)`, `coverage` for intervals, `draws`
and `seed` where anything is simulated, `weights` for weights.

### 3.4 Dialogs and views

- **Dialogs:** Compile → Price index..., Weights (read, price-update)..., Link series..., Quality adjustment...,
  QNA round..., Direct or indirect seasonal adjustment..., Balance a table (RAS, GRAS, least squares)...,
  Calibrate weights...
- **Views:**
  - *Index tree*: the classification as an expandable table, with index, weight, monthly and 12-month change and
    contribution at each node, imputed share marked.
  - *Contributions to inflation*: stacked bars by division (core's contributions chart in `Dataset.plot`, with
    `total=`).
  - *Elementary aggregate detail*: the number of quotes, matched, imputed, replaced and quality-adjusted, and the
    formula; never the quotes themselves unless the user asks for the microdata view.
  - *Revision triangle*: from `VintageTable.triangle()`, as a heat map (core's `heatmap_figure`) and a table of mean
    and mean absolute revisions by release, from `revision_analysis`.
  - *Direct against indirect*: both adjusted totals, their difference, and residual seasonality tests on each.
  - *Balancing*: the adjustments as a heat map, cells moved most, constraints' residuals.
- **Report templates:** a CPI release (headline, divisions, contributions, methodology note from the spec, imputed
  share) and a QNA release (growth, contributions, revisions), each with the provenance appendix reports already
  have.

### 3.5 What the plugin needs from core

From `feature/index-ops` (the plugin must not duplicate them; if one is missing when phase 1 starts, it is added in
core):

1. Laspeyres, Paasche, Fisher and Törnqvist on a set of series with weights or quantities, and the Lowe and Young
   forms given a weight period and a price reference period.
2. Chain-linking: one-period overlap, annual overlap and over-the-year (QNA Manual ch. 8), for monthly and quarterly
   data; the link period recorded in the result.
3. Contributions to growth that add up for chain-linked indices (to the period-on-period and the 12-month change).
4. Rebasing (index reference period) and splicing, with `Variable.base_period` updated.
5. Deflating, with `Prices` metadata updated.

Through `pymetrix.extension`, under public names (API 1.14, additive; built 5 December 2026, see
[plugins.md](plugins.md), "1.14"):

6. `pymetrix.io` is not a stable module. The plugin needs `read_selected` (columns, `where=` pushed down to
   pyarrow, `span=`), `scan` and `fingerprint` from `pymetrix.io.selection`: expose them, or add `pymetrix.io` to
   `STABLE`.
7. `conversion_matrix` (`disaggregation.py`), which `reconciliation.py` imports and the QNA round needs; and the
   reconciliation solver's internals for two-dimensional constraints (supply and use), as a public function
   (`solve_balancing(criterion, constraints)`), rather than the plugin reaching into private names.
8. Seasonal adjustment as a call (`seasonal.apply` and `seasonal_components`, and the registry of methods), so a
   direct-against-indirect comparison runs the same methods `Dataset.seasonal_adjust` does, `pymetrix-seasonal`'s
   included.
9. `VintageTable.from_datasets` and `revision_analysis` are exported by `pymetrix` already; nothing to add, but the
   revision triangle as a registered view would help every user, not only the plugin.
10. **A confidentiality marker** (section 3.6): a dataset-level flag that core's provenance helpers
    (`Provenance.from_data`, `_capture.effective_sample`) honour.
11. An SDMX-CSV writer is a `register_writer` call the plugin can make itself; nothing needed.

### 3.6 Data inputs and confidentiality

- **Scale.** A national CPI may hold tens of thousands of quotes a month, and scanner or web-scraped data far more
  *(inferred; an office's actual volumes should set the test sizes)*. Core's large-Parquet reading
  (`io/selection.py`, `io/pushdown.py`) reads only the columns and row groups needed (`Dataset.read(path,
  columns=..., where="period >= '2025-01'")`), checks a referenced file by its footer's fingerprint, and keeps a
  project small by referring to the file. Elementary indices are computed one aggregate (or one period) at a time
  from that, so memory scales with an aggregate, not the whole file. Partitioning the Parquet by period is the
  advised layout.
- **Confidentiality.** Price quotes identify outlets; survey microdata identify households; enterprise data are
  protected by law in most countries. Provenance today records, among other things, `dropped_rows` (up to 50 row
  labels with a reason), `rows` (runs of periods), warnings' text, and a `data_fingerprint`. For microdata:
  - row labels that are outlet or household identifiers must not appear: a dataset marked confidential makes
    provenance record counts by reason, not rows (core change 10);
  - results record **which** aggregates, weights and formulas were used, and **how many** cells were imputed or
    adjusted and by which method, never the price values, the outlets, or the replaced products' identities;
  - the fingerprint is of the whole input file, so it identifies the data without revealing a value; it is kept;
  - messages and warnings raised while compiling are written by the plugin to name aggregates and counts only;
  - an assistant sees what `pymetrix.disclosure` allows, which already excludes values; the plugin's results
    describe themselves to it by the same allow-list.
  - Published aggregates are not confidential, but small cells may be (section 1.6).

### 3.7 How it fits the concepts and conventions

- New objects are specifications (`PriceIndexSpec`, `ElementaryAggregate`, `Classification`), data (`WeightSet`,
  `PriceObservations`), settings (`QualityAdjustment`) and results (`PriceIndex`, `CompilationRound`,
  `BalancedTable`, `CalibratedWeights`), each separate, as the concepts' principle 2 asks. `docs/concepts.md` gains
  a row for each, marked planned, when phase 1 is approved.
- The verbs are calls (`price_index`, `run_round`, `balance`, `calibrate`), with methods on results; no new meaning
  for `compile`, `aggregate` or `fit`.
- Results are values with provenance; nothing important only in a table's notes.
- Imputed cells use `Dataset.flags` (`Status.ESTIMATED`), so any later step that reads the series sees them.

### 3.8 Teaching: a CPI lab

An exercise pack (`pymetrix.exercises`, as `pymetrix-timeseriesdesk` does) in the plugin:

1. The four-product example from the Manual: Carli, Dutot, Jevons, direct and chained; the price bounce.
2. Why a Dutot of heterogeneous products depends on units.
3. Weights: Lowe against Young; price-updating by hand, then by `WeightSet.price_updated`.
4. A missing price: carry-forward against class-mean imputation, and its bias.
5. Re-weighting and linking at December.
6. Contributions to inflation, and why they add up.
7. A hedonic quality adjustment from a small synthetic data set.

The data are **synthetic**, generated with a seed and shipped as an example dataset; no office's microdata. Each
exercise's `checks.toml` checks the numbers. The lab is useful well beyond statistics offices: central-bank
economists who read a CPI release rarely see how it is made *(inferred)*.

## 4. Phases and size

Rough figures for one developer who knows the codebase; tests add about as much again. They assume
`feature/index-ops` has landed.

| Phase | What | Lines | Days |
| --- | --- | --- | --- |
| 0 | Core exposures (section 3.5, items 6 to 10), API 1.14; the confidentiality marker in provenance (built) | 300 | 4–6 |
| 1 | CPI: classifications, weight sets and price-updating, elementary aggregates (five formulas, direct and chained), strata, imputation (class-mean, higher-level), replacements with overlap and link-to-show-no-change, Lowe and Young aggregation, linking, contributions; the index tree and contributions views; the Price index dialog; the CPI release template; validation on the CPI Manual's chapter 8 examples, the 2004 Manual's Table 9.1, the axiomatic properties, and piar's and IndexNumR's recorded output | 3,000 | 30–45 |
| 1b | Quality adjustment (hedonic, option cost), seasonal items (two methods), the HICP rule set; the CPI lab | 1,200 | 12–18 |
| 2 | QNA: the round spec and `run_round`, direct against indirect seasonal adjustment with residual seasonality checks, flash estimates as a round step on the nowcasting tools, revision triangles and the revision policy's report; validation on the QNA Manual's chapter 6 and 8 examples and tempdisagg's recorded output | 2,000 | 20–30 |
| 3 | SUT balancing (RAS, GRAS, least squares with reliability weights, two-dimensional constraints) on the UN Handbook's example; optionally, the Leontief inverse and linkages (5–8 days more); survey weighting (design weights, non-response classes, linear, raking and logit calibration) against R's `survey` | 2,500 | 25–35 |
| Later | SDMX-CSV writer and SDMX-ML through pysdmx; disclosure checks on published tables (primary rules), suppression through τ-ARGUS or sdcTable; PPI specifics; scanner-data multilateral methods (GEKS and others) | 1,500+ | 15–25 |
| **Total to phase 3** | | **about 9,000** | **about 90–135** |

The figures are inferences from the R translator's and the heterogeneous-agent plugin's estimates, not
measurements.

## 5. Possible partners

Suggestions of whom to approach to co-develop, test or validate, not claims of interest from any of them:

- **A national statistics office** (or two, one small and one mid-sized), to supply the real round's shape, test on
  their confidential data inside their own walls, and say what the release needs. A small island office would test
  the "small team, few tools" case the project aims at; pymetrix's own examples already use Pacific data (Samoa,
  Tonga, Fiji in the World Bank connector's example).
- **The IMF Statistics Department and its regional capacity-development centres** (for example PFTAC in the
  Pacific, the AFRITACs, CARTAC), which give technical assistance on CPIs and national accounts and run the online
  CPI course (CPIx, aligned with the 2020 Manual: verified on the IMF's training pages). A lab that follows the
  Manual could serve their courses.
- **Regional training centres**: UNSIAP (UN Statistical Institute for Asia and the Pacific, which runs 2025 SNA
  webinars: verified), AFRISTAT, and statistical training schools in member countries.
- **PARIS21**, which supports national statistical systems in low- and lower-middle-income countries (NSDS) and runs
  the PARIS21 Academy (verified); a route to offices that lack tools.
- **The Inter-Secretariat Working Group on Price Statistics** (the CPI Manual's publishers), to resolve
  discrepancies in the Manual's examples and to review the lab.
- **Eurostat's seasonal-adjustment and JDemetra+ community** (the Eurostat-ECB expert group, the National Bank of
  Belgium), for phase 2's direct-against-indirect work.
- **The authors of piar and IndexNumR**, to agree a shared test set of index calculations across R and Python.

## 6. Out of scope

- Data collection (CAPI, web scraping, scanner-data ingestion beyond reading files).
- Annual national accounts compilation beyond benchmarks, SUTs and chain-linking; symmetric input-output tables;
  satellite accounts.
- Variance estimation for complex survey designs (at first).
- Producing classifications or SDMX data structure definitions; they are inputs.
- Dissemination platforms (.Stat Suite, a website).

## 7. Risks

- **Offices' practices vary more than the manuals.** Mitigation: rule sets name the standard followed; a spec can
  depart from it, and the result records where.
- **The manuals' examples are not all consistent between copies** (section 2.1). Mitigation: fixtures name copy,
  page and table.
- **Confidential data in a project or a report.** Mitigation: the confidentiality marker, counts not identities,
  and a test that a result made from confidential data has no row labels or values from it in its provenance or
  views.
- **Scope creep across four domains.** Mitigation: phases; each ends with a usable, validated workflow.
- **Index-ops lands with a different interface.** Mitigation: phase 1 waits for it; section 3.5 is the contract.

## 8. Open questions for the owner

1. **Name and shape.** One plugin, `pymetrix-official-stats`, or two, `pymetrix-prices` and `pymetrix-accounts`?
   *Recommendation:* one, revisited after phase 2. **Decided:** one.
2. **Order.** CPI first, or QNA first because more of it already exists in core? *Recommendation:* CPI first; it is
   the largest gap and the clearest teaching story, and QNA mostly needs index-ops. **Decided:** CPI first.
3. **Rule sets.** Ship "CPI Manual 2020" and "HICP 2024" rule sets that refuse excluded choices, or only document
   them? *Recommendation:* ship them, off by default, so the spec records the standard claimed. **Decided:** ship them.
4. **Survey weighting here or in its own plugin?** *Recommendation:* here, limited to weights; a survey-analysis
   plugin (variance estimation, domains) only on demand. **Decided:** here.
5. **Dependencies.** Allow optional dependencies on pysdmx (Apache-2.0) and later svy (MIT, with a native part whose
   licence is undeclared)? *Recommendation:* pysdmx yes, as an extra; svy not until its licence and stability are
   clear. **Decided:** as recommended.
6. **Core exposures** (section 3.5): add `pymetrix.io` to `STABLE`, or expose three names? And the confidentiality
   marker in core's provenance, which every confidential user would benefit from? *Recommendation:* expose the
   names; build the marker in core. **Decided:** as recommended.
7. **Partners.** Whether, and whom, to approach before phase 1 (section 5); a real office's round shape would change
   phase 2 more than phase 1. **Decided:** not yet.
8. **The discrepancy in the CPI Manual's chapter 8** (section 2.1): report it once verified? **Closed:** there is no
   discrepancy; the three numbers come from different tables.

## References

Standards and manuals:

- ILO, IMF, OECD, Eurostat, UNECE and World Bank (2020). *Consumer Price Index Manual: Concepts and Methods*.
  Washington, DC: IMF. https://www.imf.org/en/Data/Statistics/cpi-manual ; the copies read:
  https://www.imf.org/-/media/files/data/cpi/cpi-manual-concepts-and-methods.pdf (PDF of 10 December 2020) and
  https://www.ilo.org/wcmsp5/groups/public/---dgreports/---stat/documents/publication/wcms_761444.pdf (PDF of
  19 November 2020)
- Inter-Secretariat Working Group on Price Statistics (2025). *Consumer Price Index Manual: Theory, 2025*. IMF.
  ISBN 9781513559605. https://www.imf.org/en/Publications/Manuals-Guides/Issues/2025/06/27/Consumer-Price-Index-Manual-Theory-2025-568133
- ILO, IMF, OECD, Eurostat, UNECE and World Bank (2004). *Consumer Price Index Manual: Theory and Practice*.
  Chapters 1 and 9 as read: https://webapps.ilo.org/CPI/doc/ch1.pdf and
  https://webapps.ilo.org/CPI/doc/corrections/chapter9.pdf
- IMF (2017). *Quarterly National Accounts Manual*, 2017 edition. https://www.imf.org/external/pubs/ft/qna ;
  chapters as read: https://www.imf.org/external/pubs/ft/qna/pdf/2017/chapterv6.pdf ,
  https://www.imf.org/external/pubs/ft/qna/pdf/2017/chapterv7.pdf ,
  https://www.imf.org/external/pubs/ft/qna/pdf/2017/chapterv8.pdf (October 2018; the October 2017 file is
  https://www.imf.org/external/pubs/ft/qna/pdf/2017/chapter8.pdf),
  https://www.imf.org/external/pubs/ft/qna/pdf/2017/chapterv10.pdf ,
  https://www.imf.org/external/pubs/ft/qna/pdf/2017/chapterv12.pdf
- Eurostat (2024). *Harmonised Index of Consumer Prices (HICP) Methodological Manual*, 2024 edition, KS-GQ-24-003.
  https://ec.europa.eu/eurostat/web/products-manuals-and-guidelines/w/ks-gq-24-003
- Eurostat (2024). *ESS Guidelines on Seasonal Adjustment*, 2024 edition, KS-GQ-24-012.
  https://ec.europa.eu/eurostat/web/products-manuals-and-guidelines/w/ks-gq-24-012 ; 2015 edition, KS-GQ-15-001:
  https://ec.europa.eu/eurostat/web/products-manuals-and-guidelines/-/KS-GQ-15-001
- United Nations (2018). *Handbook on Supply and Use Tables and Input-Output Tables with Extensions and
  Applications*, Studies in Methods F/74/Rev.1. https://digitallibrary.un.org/record/3899713 ; as read:
  https://unstats.un.org/unsd/nationalaccount/docs/SUT_IOT_HB_Final_Cover.pdf
- Eurostat (2008). *Eurostat Manual of Supply, Use and Input-Output Tables*, KS-RA-07-013.
  https://ec.europa.eu/eurostat/web/products-manuals-and-guidelines/-/KS-RA-07-013
- Intersecretariat Working Group on Price Statistics (2024). Report to the Statistical Commission, 56th session,
  E/CN.3/2025/15, 19 December 2024.
  https://unstats.un.org/UNSDWebsite/statcom/session_56/documents/2025-15-PriceStats-EE.pdf ; the Commission's
  decision 56/114 in its report, E/CN.3/2025/37:
  https://unstats.un.org/UNSDWebsite/statcom/session_56/documents/2025-37-FinalReport-EE.pdf ; the 58th session's
  provisional agenda in the report on the 57th, E/CN.3/2026/35:
  https://unstats.un.org/UNSDWebsite/statcom/session_57/documents/2026-35-FinalReport-EE.pdf
- United Nations et al. (2025). *System of National Accounts 2025*. https://unstats.un.org/unsd/nationalaccount/sna2025.asp
- Eurostat (2015). JDemetra+ officially recommended as software for the seasonal adjustment of official statistics.
  https://ec.europa.eu/eurostat/web/european-statistical-system/-/jdemetra-officially-recommended-as-software-for-the-seasonal-adjustment-of-official-statistics

Methods (help topics will cite them). Di Fonzo and Marini, and Stone, Champernowne and Meade, are as core's help
cites them; Lenzen, Wood and Gallego's, Temurshoev, Miller and Bouwmeester's and Junius and Oosterhaven's details are
from RePEc (IDEAS); Deville and Särndal's are from a publisher's reference list returned by a search. Their DOIs,
except the one RePEc gave, are left to `scripts/check_references.py --metadata`, as Crossref could not be reached:

- Deville, J.-C. and Särndal, C.-E. (1992). Calibration estimators in survey sampling. Journal of the American
  Statistical Association 87(418), 376-382.
- Di Fonzo, T. and Marini, M. (2011). Simultaneous and two-step reconciliation of systems of time series:
  methodological and practical issues. Journal of the Royal Statistical Society C 60(2), 143-164.
- Junius, T. and Oosterhaven, J. (2003). The solution of updating or regionalizing a matrix with both positive and
  negative entries. Economic Systems Research 15(1), 87-96.
- Lenzen, M., Wood, R. and Gallego, B. (2007). Some comments on the GRAS method. Economic Systems Research 19(4),
  461-465.
- Stone, R., Champernowne, D. G. and Meade, J. E. (1942). The precision of national income estimates. Review of
  Economic Studies 9(2), 111-125.
- Temurshoev, U., Miller, R. E. and Bouwmeester, M. C. (2013). A note on the GRAS method. Economic Systems Research
  25(3), 361-367. doi:10.1080/09535314.2012.746645

Software (versions and licences as checked on 3 December 2026, on CRAN's package pages, PyPI's metadata or the
project's licence file):

- IndexNumR 0.6.0, GPL-2. https://cran.r-project.org/web/packages/IndexNumR/index.html
- PriceIndices 0.3.2, GPL-3. https://cran.r-project.org/web/packages/PriceIndices/index.html
- piar 0.11.0, GPL (≥ 3); 0.10.1 and earlier MIT. https://cran.r-project.org/web/packages/piar/index.html
- tempdisagg (R) 1.2.0, GPL-3. https://cran.r-project.org/web/packages/tempdisagg/index.html
- survey (R) 4.5, GPL-2 | GPL-3. https://cran.r-project.org/web/packages/survey/index.html
- sdcMicro 5.8.2, GPL-2. https://cran.r-project.org/web/packages/sdcMicro/index.html
- sdcTable 0.34.1, GPL-2 | GPL-3. https://cran.r-project.org/web/packages/sdcTable/index.html
- rjd3bench 3.2.0 and rjd3toolkit 3.9.1, EUPL-1.1 | EUPL-1.2. https://cran.r-project.org/web/packages/rjd3bench/index.html
- JDemetra+: jdplus-main and jdplus-benchmarking, EUPL-1.2 (each repository's LICENSE).
  https://github.com/jdemetra/jdplus-main , https://github.com/jdemetra/jdplus-benchmarking
- τ-ARGUS, EUPL-1.2 (the repository's LICENSE). https://github.com/sdcTools/tauargus
- From PyPI's metadata (https://pypi.org/project/NAME/): samplics 0.6.1 (no licence declared; 0.4.22 MIT; inactive),
  svy 0.37.0 (MIT), svy-rs 0.21.0 (none declared), tempdisagg 0.6.6 (MIT), PriceIndexCalc 0.7 (MIT), weightipy 0.4.2
  (MIT), ipfn 1.4.4 (MIT), balance 0.24.0 (MIT), pysdmx 1.23.0 (Apache-2.0), sdmx1 2.28.0 (Apache-2.0), pymrio 0.7.0
  (LGPL-3.0).

Partners:

- IMF, Consumer Price Index (CPIx) online course. https://www.imf.org/en/capacity-development/training/icdtc/courses/cpix
- PARIS21, tools and data. https://www.paris21.org/tools-and-data
- UNSIAP, webinar series on the 2025 SNA. https://www.unsiap.or.jp/event/2025-06-03_SNA.html
