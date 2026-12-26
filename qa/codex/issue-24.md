# Issue #24: supplied innovations with stable draw IDs

Branch `feat/issue-24-innovations`, from `main` (it builds on #20's labelled `Paths.from_draws`).

## What changed

- **`Model.solve(data, span, scenario=plan, innovations=paths)`.** `paths` is a `Paths` of kind `"innovations"`.
  The simulation adds its shocks draw by draw and period by period, so nothing is drawn.
  - Backward-looking models take them as add factors on the named equations, with any number of `workers`.
    The innovations are made into one array in the parent process and split between workers, as drawn errors already were.
  - First-order solutions (`solver=FirstOrder()`) take them as unanticipated shocks. Shocks the paths leave out are zero.
  - The draw count comes from the paths. Code: `src/pymetrix/models/innovations.py`, wired into `Model.solve`,
    `stochastic.backward` and `stochastic.first_order`.
- **`solution.simulation.to_paths()`.** This gives the realised innovations (`kind="innovations"`), ready to replay.
  `to_paths("variables")` gives the simulated variables, centred on the deterministic solution.
  `Simulations` now stores:
  - `draw_ids`: the innovations' own IDs, or `s<seed>.<n>` for drawn ones, so draws from different seeds never pair by accident
  - per-draw `status` (`ok` or `failed`)
  - `units`: from the data's variables, or the units the innovations were given in
  - the realised innovations (`errors` and `error_names`). First-order solutions now keep their shocks too.
  - `centre`
- **`Paths`** gains these fields:
  - `draw_ids`, `status`, `kind` (`"values"` or `"innovations"`) and `units`
  - `select(draws=, names=, span=, status=)`
  - `to_frame()` and `from_frame()` (long form, for CSV, with kind, units and frequency kept in `attrs`)
  - `difference(other)`: paired by ID, in any order. A draw that failed on either side is failed in the result.
  - `failed`
  - `mean`, `quantiles`, `check` and `summary` leave out failed draws. `to_dataset` accepts a draw ID.
  - `from_draws` keeps the frames' row labels as IDs and takes `kind`, `units`, `draw_ids` and `status`.
- **`reconcile_paths`** keeps IDs, status, kind and units. It reconciles only the draws that did not fail and leaves failed ones as they are.
- **Additive shocks are kept apart from imposed values.**
  - `kind="values"` paths are refused as innovations. The error message points to a Scenario.
  - An innovation on an equation the scenario takes out of the model in some period (`fix`) is refused, with the
    equation and period named, so it is never silently lost.
  - An equation kept with its variable held (`hold` with a `free` instrument) still takes its innovation, and the instrument absorbs it.
- **Conflicting random-generation options are refused**, naming each one:
  - `draws` (unless it equals the paths' count)
  - `seed` (unless it is the default 0 or None)
  - `errors` other than `"normal"`
  - `shock_sd`, `shock_corr`, `coefficients` and `error_scale`
- **Not supported yet** (each refused with a message): known-date regimes, `PerfectForesight`, and models solved per entity (`over`).
- **Pickles.** `Paths` and `Simulations` pickled before this change load with default IDs and status, through `__setstate__`.

## Acceptance tests (`tests/test_supplied_innovations.py`)

- **Zero innovations and one-unit responses**
  - Zero innovations reproduce the deterministic solution.
  - A one-unit add factor in `y = 0.6 y[-1] + x`, `z = 0.5 z[-1] + 0.4 y` matches the analytical responses of y and z to 1e-10.
  - A one-unit shock to `y = 0.9 y[-1] + e` under `FirstOrder()` gives 0.9^h.
- **Replay with one and two workers**
  - A drawn simulation, replayed through `to_paths()` with `workers=None` and `workers=2`, gives the same draws (1e-8) and the same IDs.
  - The realised innovations come back bit-identical, so their cross-series correlation is unchanged.
  - The test checks that the two-worker run really used 2 processes.
  - First-order draws replay exactly as well.
- **Paired scenarios**
  - A zero intervention gives exactly zero paired effects.
  - In a linear model, every draw's paired effect equals the deterministic effect.
  - Different draw IDs are refused.
  - Innovations reordered by ID give the same results.
- **IDs through selection, reconciliation and export, and failed draws**
  - A draw pushed into `log` of a negative number fails. It keeps its ID and place, and its values are NaN.
  - The draws after it equal those draws solved alone, so the pairing does not shift.
  - The failure carries through replay and `difference`.
  - `select`, `reconcile_paths` (an identity holds in every draw that did not fail) and a CSV round trip through `to_frame` and `from_frame` keep IDs and status.
- **Refusals**: each conflicting option, paths of values, an unknown name, a missing period, missing values, and an equation the scenario fixes.

## Checks run locally

All with `-p no:xdist` and `QT_QPA_PLATFORM=offscreen`, and with the first-party plugins installed in editable mode:

- `tests/test_supplied_innovations.py`, `test_paths_from_draws.py`, `test_reconcile_paths.py`, `test_stochastic_simulation.py`
- `test_disaggregation_uncertainty.py`, `test_model_over_entities.py`, `test_solve_partial_convergence.py`, `test_arma_garch_models.py`
- `test_api_conventions.py`, `test_completeness.py`, `test_target_renames.py`
- `test_api_reference.py`, `test_capabilities.py`, `test_validation_register.py`
- pymetrix-macro's `test_regimes.py`, `test_model_links.py`, `test_dynare_corr.py`, `test_occbin_forecast.py` and `test_measurement_reported.py`

All passed. Four `test_capabilities` checks skipped because arch, linearmodels, sklearn, lightgbm, xgboost and sequence_jacobian are not installed here; CI covers them. `ruff check src tests packages scripts` is clean.

## Generated docs

`docs/reference` was regenerated with `make_api_reference.py`, `make_capabilities.py` and `make_validation_register.py`.

- The new `solve`, `Paths`, `Simulations` and `first_order` signatures appear there.
- The regeneration also picked up reference rows that were already stale on main: the at-risk benchmark and scenarios dialogs, `LoadData`'s `fiscal_label`, and `Table.separators`.
- The capabilities files are unchanged. `pymetrix.models.innovations` is listed in `make_capabilities.py`'s model group.
- There is no new dialog field or help topic, so `wording.py` and `HELP_GROUPS` are unchanged.
- `ModelError` and `solution.convergence` are not touched, to avoid conflicts with #22.

## #33 tail benchmark and #32 feedback paths: where to move to draw IDs (not changed here)

Neither is on main yet. When they land, they should use these IDs instead of plain draw labels or row positions:

- **#33, the joint-tail benchmark.**
  - Build the joint scenarios as one `Paths` per model, from `Simulations.to_paths()` or from `Paths.from_draws` with labelled frames.
  - Feed the same innovations to the benchmark and to the simpler baselines with `innovations=`.
  - Compare draws with `Paths.difference` or `select(draws=ids)` rather than by row number.
  - Tail counts should exclude `failed` draws by ID (`select(status="ok")`), not drop rows, so the hit sequences stay aligned across models.
  - Panel pooling should key draws by `(entity, draw_id)`.
- **#32, the bounded-feedback paths.**
  - Each feedback round should replay the previous round's `to_paths()` innovations with `innovations=`, rather than reseeding.
  - It should store the round's paths with their `draw_ids` and `status`, so a draw that fails in one round keeps its ID.
  - Feasibility counts should then be per ID.
  - The reverse-stress search should report the IDs of the scenarios it finds.

## Open questions

1. **The `seed` check.** `seed` is refused only when it differs from its default 0. An explicit `seed=0` together with innovations cannot be told apart from the default, so it is accepted and ignored. A sentinel default would catch it but changes the signature's default text.
2. **Paths with extra periods.** Innovations covering more periods than the span are accepted, and only the span's periods are used. The periods used are not recorded, though the paths' own range is (`info["innovations"]["periods"]`). Should extra periods be refused instead?
3. **Regimes, perfect foresight and models solved per entity** are refused for now. Supporting regimes would mean passing the per-period rules to `first_order`, which is small, but `LinearSolution.solve` belongs to pymetrix-macro.
