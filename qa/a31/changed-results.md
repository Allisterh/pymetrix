# 0.1.0a31 pre-release QA: results that change

Each change listed in CHANGELOG.md's *Unreleased* (Added, Changed, Fixed, Removed and the two "Results that change"
paragraphs) was run on a small example twice: with pymetrix 0.1.0a30 and pymetrix-eviews 0.1.0a5 from PyPI in a
separate virtual environment ("before"), and with this checkout ("after", main at 32c477c). The docs (CHANGELOG, user
guide, help topics, how-to pages, defaults page) were read against the numbers, and the tests that would catch a
regression were found or added.

| Change | Before (0.1.0a30) | After (this checkout) | Docs OK? | Test | Action |
| --- | --- | --- | --- | --- | --- |
| `chow-lin-minrss` rho (tempdisagg fixture, `y ~ x1`, sums) | rho 0.000002, coef (7.0405, 2.2848), 1st quarter 238.8898 | rho 0.755771 (tempdisagg 0.7558), coef (8.0264, 2.2767), 238.8014 | yes (CHANGELOG, guide, help, design) | `test_disaggregation_tempdisagg.py` (matched cases; Quilis variant documented as different) | none |
| `litterman-minrss` rho (same data) | rho 0.000001, coef (26.7186, 2.1014) | rho 0.833268, coef (47.0365, 1.9049) | yes | same file (litterman-minrss against tempdisagg) | none |
| min-RSS with `soft=` | accepted | refused unless `rho` fixed | yes | `test_disaggregation_tempdisagg.py` (soft refused / fixed rho accepted) | none |
| `reconcile(method="relative")` (a, b, total; 2020Q1 gap 1) | `SpecificationError`: not a method | a takes 1/26 of the gap (10.0385), b 25/26 (50.9615): a²/(a²+b²) | CHANGELOG, guide yes; help topic and how-to did not mention it; dialog choice had no label | `test_reconcile_weighted.py` (KKT solution, zeros refused), `test_qna_manual_examples.py` | help topic and how-to (zeros) updated; dialog label "relative least squares (by about the same percentage)" added and tested |
| Denton with fewer than three years | two years: `SpecificationError` "fewer than three" | benchmarks (2 years, 1st quarter 238.7859) | CHANGELOG yes; guide and help silent | `test_reconcile_weighted.py` (one year) | guide and help say one total is enough. **Bug fixed:** with an aggregation matrix Denton still demanded three rows; now one, as the CHANGELOG says; regression test added (fails without the fix) |
| `params.interval()` follows the summary (MIDAS, `gdp ~ ip`, 3 unrestricted lags, 36 residual df) | 95% row 0: [0.82528, 1.02506] (normal) | [0.82181, 1.02853] (t, 36 df) | CHANGELOG, guide yes; defaults help page said t for least squares only | `test_interval_critical_values.py` (statsmodels OLS, QuantReg, Logit; MIDAS by hand) | defaults page (help topic and docs/defaults.md) now gives the rule; robust regression also checked (t, 38 df, 2.0244) |
| OLS intervals (unchanged claim) | x: [1.60962, 2.22488] | same | yes | same | none |
| Quantile-process band (`y ~ x`, 300 rows, q = 0.5, alpha 0.1) | half-width / se 1.6449 (normal) | 1.6500 (t, 298 df) | yes (matches the CHANGELOG's example) | `test_quantile.py::test_the_process_band_is_each_fits_interval` | none |
| `a*b` FormulaWarning | `y ~ x*z` warned; `y ~ x + z + x*z` silent; nothing in provenance | both warn; each kept in `fit.provenance.warnings` | yes (guide section *Products and sums in a formula*) | `test_formula_differences.py` | none |
| EViews `series q = x/(x > 3)` | `q="x/(x > 3)"` (inf/NaN) | `q="iif((x > 3) == 0, na, x/(x > 3))"` | yes | `test_program_values.py` (division by zero) | none |
| EViews `!i` after `for !i = 1 to 3` | 3 | 4 | yes | `test_program_values.py` (control variable after the loop, exitloop) | none |
| EViews `for !x = 0.5 to 2` (sum of !x) | loop left out: s = 0 | 0.5, 1.5: s = 2.0, !x = 2.5 | CHANGELOG said non-whole run-time bounds were "cut to whole numbers"; 0.1.0a5 refused them (`eviews_loops.whole` raises) | `test_program_values.py` (not whole, known when translating and when running) | CHANGELOG wording corrected |
| EViews `for !x = !a to 4`, `!a = @val("1.5")` | loop left out: s = 0 | 1.5, 2.5, 3.5: s = 7.5 | yes | same | none |
| Diebold-Mariano on nowcast backtests (test fixture, 32 quarters) | DM at -150 days 2.1115 (p 0.0429), at -90 2.1149 (p 0.0426); `as_backtest().compare(.., -150)` "the horizon must be 1 or more" | 2.1349 (p 0.0408) and 1.9649 (p 0.0584), h = 2; days -30, 0, 20 unchanged; compare gives 2.1349 | CHANGELOG, guide yes; the help topic said only "a quarter apart" | `test_nowcast_dm_overlap.py` (by hand, scores and compare) | help topic: a forecast from the quarter before is 2 ahead, h − 1 lags |
| Breusch-Godfrey without a constant (unchanged claim) | 22.923 | 22.923 | yes | `test_breusch_godfrey_conventions.py` | none |
| `at_risk` replaces `growth_at_risk` (sample_macro, `gy ~ gy, gc`, h 4, last period) | quantiles identical; ES -1.564975, median 3.161001, skewed t (4.169135, 1.939493, -0.849944, 7.848027) | quantiles identical; ES -1.565260, median 3.161009, (4.169207, 1.939527, -0.850026, 7.845251); column `at risk` (was `growth at risk`) | yes (defaults: same quantiles, same skewed t matched to 5/25/75/95) | `test_at_risk.py` | none |
| Skewed-t tail quantiles | e.g. 1% quantile, alpha -10, nu 2: -9.8142 | -9.9238 (quadrature: CDF 0.0100000) | **No.** CHANGELOG and design note said "up to about 1.6% of the scale". Over alpha in [-50, 50]: at nu = 2 (the fit's lower bound) 1%/99% move by up to 0.110 of the scale, nu 2.2 0.040, 2.3 0.025, 2.5 0.008, 3 and up ≤ 0.001; 5% quantile up to 0.009 | `test_at_risk.py` (sn at 188 + 5 fits; nu 6 by quadrature) did not cover nu near 2 | CHANGELOG corrected with the full range; design note annotated (owner's acceptance kept); regression test at nu = 2 and 2.2 by quadrature added. The new values are correct, so this is the intended fix, only larger than described |
| Nowcast how-to's at-risk numbers | growth at risk 4.588783, ES 4.153656, median 5.975887 | 4.588783, 4.153608, 5.975879 (same to 2 dp: 4.59, 4.15, 5.98) | yes | `test_how_do_i.py` (pins the how-to's numbers) | none |
| `fred://GDPC1` without a key | `ConnectionError: HTTP 403 Forbidden (…fredgraph.csv…)` | `FredDownloadRefused`: FRED refused the anonymous download…, get a free key… | yes | `test_fred_api_route.py` (recorded answers: web service = download, metadata, vintages, refusal, key never kept) | none. Note: on 21 December FRED's refusal was intermittent from this container (one anonymous read succeeded with both versions minutes before both were refused), so "refuses … to programs" is the usual case, not every request |
| With a FRED key | download | web service | yes | `test_fred_api_route.py` (recorded) | not run live: no key here |

## Fixes made

- `TemporalDisaggregation(method="denton" | "denton-additive")` with `aggregation=`: one row is enough, as with a
  conversion (`src/pymetrix/disaggregation.py`); test `test_denton_with_an_aggregation_matrix_needs_one_row_too`.
- Reconcile dialog: a label for the `relative` choice (`src/pymetrix/wording.py`), tested.
- CHANGELOG: the EViews loops' "before" (refused, not cut), the skewed-t shift's size, Denton with an aggregation
  matrix.
- Help: temporal disaggregation (Denton needs one total; relative least squares), nowcast backtests (h − 1 lags),
  defaults (the interval rule; docs/defaults.md regenerated). Guide: Denton's single period. How-to (reconcile):
  relative least squares needs components without zeros.
- Test: skewed-t 1%, 5% and 99% quantiles at nu = 2 and 2.2 by quadrature.

## For the owner

- The skewed-t correction moves heavy-tailed fits' 1% and 99% quantiles by up to about 11% of the scale (nu = 2),
  not the 1.6% in the design note's decision (e). The new numbers are right; the CHANGELOG now says so. Accepted by
  the owner, and recorded in the design note.
- `AtRisk.at_risk()` names its quantile column `at risk` where `GrowthAtRisk.at_risk()` said `growth at risk`; the
  nowcast quantiles' `at_risk()` still says `growth at risk`. Kept by the owner; now named in the CHANGELOG's
  Removed (breaking) entry.
