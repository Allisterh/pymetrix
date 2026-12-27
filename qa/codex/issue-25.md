# Issue #25: simulate debt sustainability and financing shortfalls across joint macro paths

Branch `feat/issue-25-debt-structure`: the debt structure (scope 2 and its use in `DSA.project`, `stress` and
`scenario`), stacked on scope 1 (`feat/issue-25-dsa-simulate` at dce3af2). That branch builds on
`feat/issue-24-innovations` at 0899d20 (PR #44: `Paths.draw_ids`, `status`, `weights`, weighted quantiles,
`aggregate_paths`' failed-draw counts).

The structure is split out pending the owner's decision. Issue #25 was rewritten after the #46 review ("extend
fiscal calculations only where existing deterministic functions fall short"; clients supply debt mappings, borrowing
policy and reporting thresholds), and that wording no longer names repricing or buckets. MacroWorkbench's
analytical boundary gives reusable debt dynamics to pymetrix-fiscal but keeps borrowing policy, tenor allocation and
operational schedules in the client. So `new_maturity` and `new_foreign_share` are caller inputs here, and an
issuance strategy by instrument is not proposed. Review this branch after scope 1; it merges on top of it.

The sections below cover both scopes; the debt structure is in the sections "Debt structure".

## What was built

- `DSA.simulate(paths, *, mapping, financing=None)` in `pymetrix_fiscal/dsa.py` (experimental, `@maturity`), its work
  in the new `pymetrix_fiscal/simulation.py`. `paths` is a core `pymetrix.Paths` of annual series covering the
  projection years; `mapping={assumption: series}` names the layout column each series stands for (growth, inflation,
  interest or interest_domestic/interest_foreign, primary_balance, other_flows, depreciation or exchange_rate (with
  exchange_rate_avg), fx_share, short_term_share, amortisation, foreign_inflation). `kind="values"` replaces the
  assumption, `kind="innovations"` is added to it. Weights come from `paths.weights` (no `weights=` argument: the
  agreed decision that weights live on `Paths`).
- One engine. `layout.drivers` was split so that `layout.drivers_from_arrays` builds the engine's `Drivers` from arrays
  with a leading draws axis; `layout.drivers` now calls it (the 101 earlier fiscal tests pass unchanged). All draws go
  through `engine.project` and `engine.financing_needs` at once: no second identity.
- `DebtSimulation` (experimental): `debt`, `gfn`, `financing_needs` (parts), `financing_gap` (unmet) as draws by years;
  `draw_ids`, numerical `status` (`ok`/`failed`), `failure_reasons`, `weights`; `outcomes`, the separate draw-by-year
  fiscal table (`gfn`, `limit`, `borrowing`, `buffer_used`, `unmet`, `buffer`, `financing`: `met`, `limit_binding`,
  `unmet`, or `not_evaluated` for a failed draw); `baseline` (from `DSA.project` itself) and `baseline_outcomes`;
  `quantiles`, `fan`, `mean`, `frame`, `paths()` (a core `Paths` with IDs, status, weights; units "% of GDP"),
  `to_frame`, `financing_counts`, `summary`, `breaches`, `failed`, `failed_count`, `valid_weight`.
- `Breaches` (experimental): `annual` (threshold, weighted frequency, conditional excess by year), `any_year`,
  `first_breach` (share by first year and "never", sums to one), `conditional_excess` (mean of each breaching draw's
  largest excess), `first_breach_ids`, `draws`, `failed`, `valid_weight`, `weighted`, `table()`. Thresholds are one
  number or `{year: value}` (national thresholds are the caller's; none is built in); `above=False` for floors.
- `FinancingLimit(limit, buffer=0.0)` (experimental): an annual gross-borrowing limit, per cent of GDP (scalar or by
  year), and an opening cash buffer (per cent of the last history year's GDP, carried as a ratio, divided by one plus
  nominal growth each year). A number for `financing=` is a limit with no buffer.
- The double-revaluation guard (`simulation.check_mapping`): refuses exchange_rate with depreciation; the effective rate
  with the split rates, or a path for one interest form against assumptions in the other; a series used for two
  assumptions; and `interest_foreign` whose `Paths.units` say it is in local currency ("local currency",
  "includes depreciation", ...) together with an exchange-rate path.

## Acceptance criteria

| Criterion | Test (`packages/pymetrix-fiscal/tests/test_fiscal_simulate.py`) | Result |
| --- | --- | --- |
| Zero volatility reproduces `DSA.project` period by period | `test_zero_volatility_reproduces_project` (example country, FX as depreciation and as levels, 5 identical draws): debt, GFN and quantiles; `test_zero_innovations_reproduce_project` (zero innovations; a one-point primary-balance innovation equals `DSA.scenario`) | 1e-12, passes |
| Known debt roll-forward | `test_known_debt_roll_forward`: 52.5/1.0506 - 1, then x 1.05/1.0506 - 1; 50 x 1.04 + 2 = 54, then 54 x 1.04; GFN 2 + 0.04 x 50 | 1e-12 |
| Depreciation shock, foreign debt revalued exactly once | `test_depreciation_revalues_foreign_debt_once`: 30% depreciation, 60% FX share: 59 (as depreciation and as level 100 to 130); split rates j = 0.6 x 0.02 x 1.3 + 0.4 x 0.04; `test_a_mapping_that_revalues_twice_is_refused` | 1e-12 |
| Three equal paths, one breaching twice, two never: any-year 1/3 | `test_breaches_three_equal_paths`: any-year 1/3; annual 1/3, 1/3, 0; first breach 2026 1/3, never 2/3; conditional excess 5; thresholds by year; floor | 1e-15 |
| Same with unequal weights | `test_breaches_unequal_weights`: (0.5, 0.3, 0.2) gives 0.5; (0.2, 0.5, 0.3) gives 0.2 | 1e-15 |
| Binding limit and unmet financing distinct from numerical failure; failed count and denominator | `test_binding_limit_and_unmet_financing_are_not_failures`: limit 10, buffer 3; needs 15 give 3 from buffer, 2 unmet; 12, 11, 11 give limit_binding, limit_binding, unmet 1; a draw failed upstream and one with NaN input are the only failures (2 of 4, valid weight 0.5), `not_evaluated`, excluded; `test_limits_by_year_and_buffer_carried_over_growth` (4/1.1) | 1e-12 |
| Rollover against hand computation | `test_rollover_at_original_maturity`: 0.2 x 50 x (1 + 0.5 x 0.1) = 10.5; GFN 10.5 + 2.5 + 4 = 17 (16.5 without depreciation) | 1e-12 |
| Interest repricing dates | `test_repricing_date_by_hand`: 3% bond repricing in 2027 to 6%: interest 1.5, 3.09, 3.2754; debt 51.5, 54.59, 57.8654; needs 1.5, 4.59, 7.8654 | 1e-12 |
| Maturity buckets and rollover (scope 2) | `test_maturity_buckets_by_hand`: 40% due 2026 at 2%, 60% to 2040 at 4%, new debt 5% for 2 years: debt 51.6, 53.88, 56.274; needs 21.6, 2.28, 23.994 | 1e-12 |
| Currency buckets, FX once (scope 2) | `test_currency_buckets_revalue_once`: 60.58, foreign stock 39, share 39/60.58 | 1e-12 |
| Structure at constant rates = `DSA.project` | `test_structure_at_constant_rates_reproduces_project` (8 years, three buckets with maturities, floating and a reset) | 1e-12 |
| Stocks add up with intra-year FX effects | `test_stocks_add_up_with_intra_year_exchange_rate_effects` (fixed point for the foreign share) | 1e-10 |
| Drawn market rates, innovations, failed draws | `test_market_rates_drawn_and_floating_debt`: 52 and 54; 52, 54.08, 56.2432 | 1e-12 |
| Fan quantiles weighted vs hand | `test_fan_quantiles_weighted_by_hand`: 40/50/60/70 with weights 0.1-0.4: median 60, Q1 52.5; equal weights 55, 47.5; failed draw excluded, weights rescaled | 1e-12 |
| Tail stability across increasing draw counts (report) | `test_tail_stability_across_draw_counts` (growth ~ baseline + N(0, 2), seed 25), below | reported |
| draw_ids preserved simulate → aggregate_paths (#28) → save/load | `test_draw_ids_survive_aggregation_and_save_and_load`: IDs, status, weights through `paths()`, `aggregate_paths(..., "Y", ...)`, `to_frame`/`from_frame`, pickle | exact |

Tail stability report (example country, last year 2031):

| draws | 95th percentile of debt | any-year share above 60 |
| ---: | ---: | ---: |
| 250 | 60.85 | 0.464 |
| 1,000 | 61.44 | 0.481 |
| 4,000 | 61.27 | 0.485 |
| 16,000 | 61.28 | 0.496 |

## Debt structure (scope 2)

`DSA.simulate(..., structure=DebtStructure(buckets, market_rates={"local": r, "foreign": r}, new_maturity=1,
new_foreign_share=None))`, in the new `pymetrix_fiscal/structure.py`. Each `DebtBucket(name, share, currency, rate,
matures=None, reprices=None | "annual" | [years], spread=0)` is a share of the debt at the end of the history. Year
by year, for every draw:

1. A bucket that reprices in year t pays t's market rate (plus its spread) from t on.
2. Interest is each stock times its rate; foreign interest is valued at the average exchange rate, which gives j.
3. Stocks are carried to the end of the year: foreign ones are revalued once by (1 + eps), and all are divided by rho.
4. Maturing buckets are repaid, and that repayment is the year's amortisation.
5. `engine.project` gives the year's debt. Any debt the remaining stocks do not cover is new debt at the year's market
   rate, fixed for `new_maturity` years. `new_foreign_share` of it is in foreign currency.

alpha(t) is the foreign stocks over debt; when a ≠ 1 it is found by fixed-point iteration. So:

- the stocks add up to the debt;
- `mapping` may draw `market_rate_local` and `market_rate_foreign`;
- `mapping` refuses `interest*`, `fx_share`, `short_term_share` and `amortisation`;
- `DebtSimulation.structure` holds `effective_interest`, `fx_share`, `amortisation`, `interest`, `new_debt`,
  `new_local`, `new_foreign` and `stocks`, each by bucket.

Speed: 10,000 draws × 6 years in about 0.1 s.

## Debt structure in `DSA.project` and `stress` (follow-on)

`DSA(profile, assumptions, structure=DebtStructure(...))` (keyword-only field). With a structure:

- `_normalise` sets aside the assumptions' `interest*`, `fx_share`, `short_term_share` and `amortisation`, with a
  note, and adds `market_rate_local`/`market_rate_foreign`.
- `_path` runs `structure.project_frame`, which is `layout.drivers` plus the buckets (`engine.project` one year at a
  time).
- `structure.project` now also gives `i_nv` (the rate without valuation effects), so both decompositions add up with
  zero residual.
- `DebtPath.structure` (keyword-only) holds the buckets' frame by year.
- `stress` moves the market rates for interest shocks, using the effective rate's history for the sd and mean (in
  `stress.MARKET_HISTORY`). Its `Custom` scenarios may set market rates. A test that sets what the buckets give is
  refused.
- `scenario` keeps the structure, `simulate` uses the DSA's structure by default, and the provenance spec records it.

Tests (`test_fiscal_structure.py`, 10):

| Test | What it checks | Tolerance |
| --- | --- | --- |
| Repricing through `project` | debt 51.5, 54.59, 57.8654 | 1e-12 |
| Constant rates | equal to the plain projection (8 years) | 1e-12 |
| Foreign bucket against split-rate `DSA.project` | debt and both decompositions (FX term 9.18, real interest 1.4) | 1e-12 |
| One-point market-rate shock | new debt only: 53.105 against 53.09; floating debt 53.5 | 1e-12 |
| Shock in standard deviations | uses the effective rate's sd; the historical scenario uses its mean | 1e-12 |
| DDT tests on the example country | zero residual, stocks add up to the debt | 1e-10 |
| `Custom` and `scenario` | refusals; structure kept | exact |
| `simulate` default | uses the DSA's structure | exact |
| Constructor | refusals | exact |

Without a structure nothing changes; the earlier tests pass unchanged.

## Decisions and limitations

- The debt path is the identity's, the needs taken as financed in full; the financing gap is reported, not fed back
  (no arrears or forced adjustment). The buffer is drawn only for needs above the limit and does not reduce gross debt.
- `limit_binding` means needs above the limit, covered by the buffer; `unmet` means the buffer did not cover them.
- The FX-in-interest guard relies on `Paths.units` text; the issue's "interest that already embeds FX" cannot be told
  from numbers alone. A typed declaration (a units vocabulary, or a keyword) would be firmer: needs agreement.
- Error codes: none of `MODEL_ERROR_CODES` (PR #36) yet; existing `SpecificationError`/`DataError` are raised. Codes to
  adopt when #36 lands: invalid mapping (unknown assumption / series), double FX revaluation, paths not covering the
  projection, non-annual paths, invalid financing rule.
- `pymetrix_fiscal` imports only `pymetrix.Paths` (top level) and `pymetrix.extension.maturity`; weighted quantiles go
  through `Paths.quantiles`, so the plugin needs a core with #24 (the next release after 0.1.0a31). The plugin's
  `pymetrix>=0.1.0a31` floor is not raised here (import works on 0.1.0a31; only `simulate` needs #24): raise it at
  release.
- No app dialog or chart yet; `fan()` gives the numbers.

- Structure: new debt has one maturity and one currency split, market rates have no term structure, a surplus larger
  than maturing debt is a negative new vintage (a buyback at the market rate), and `decompose` (history) does not
  use a structure. Interest in year t is on debt outstanding at the end of t-1. A reset in t
  applies to t's interest; new debt issued in t pays from t + 1.

## Follow-ups

A yield curve by maturity, a
structure in `DSA.project`/`stress`, reaction functions, drawing shocks internally, and a fan-chart figure and
dialog.

## Commands

```bash
pip install -e . -e packages/pymetrix-fiscal
python -m pytest -p no:xdist -q packages/pymetrix-fiscal/tests
python -m pytest -p no:xdist -q tests/test_untiered_names.py tests/test_keyword_arguments.py \
  tests/test_public_surface_inventory.py tests/test_public_surface_pin.py tests/test_changelog.py \
  tests/test_path_aggregation.py tests/test_paths_from_draws.py tests/test_validation_register.py
ruff check .
```
