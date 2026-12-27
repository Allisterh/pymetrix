# Issue #25: simulate debt sustainability and financing shortfalls across joint macro paths

Branch `feat/issue-25-dsa-simulate`, from `feat/issue-24-innovations` at 0899d20 (PR #44: `Paths.draw_ids`, `status`,
`weights`, weighted quantiles, `aggregate_paths`' failed-draw counts). Scope 1 of the brief, done. Scope 2 (interest
repricing dates, maturity and currency buckets, also in `DSA.project` and `stress`) is built on its own branch,
`feat/issue-25-debt-structure`, stacked on this one and awaiting the owner's decision after the #46 review.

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
| Interest repricing dates | On `feat/issue-25-debt-structure` (scope 2), not in this branch | split |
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

## Follow-ups

The debt structure is on `feat/issue-25-debt-structure`: maturity and currency buckets with repricing dates, at drawn
market rates, in `simulate`, `project` and `stress`. Not proposed: an issuance strategy by instrument (the client's,
per MacroWorkbench's analytical boundary). Still open: reaction functions, drawing shocks internally (normal or
bootstrapped), a fan-chart figure and dialog.

## Commands

```bash
pip install -e . -e packages/pymetrix-fiscal
python -m pytest -p no:xdist -q packages/pymetrix-fiscal/tests
python -m pytest -p no:xdist -q tests/test_untiered_names.py tests/test_keyword_arguments.py \
  tests/test_public_surface_inventory.py tests/test_public_surface_pin.py tests/test_changelog.py \
  tests/test_path_aggregation.py tests/test_paths_from_draws.py tests/test_validation_register.py
ruff check .
```
