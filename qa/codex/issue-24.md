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

## Round 2 (27 Dec): merged main 46de7d7, the agreed cross-package decisions

The branch is merged with main (merged, not rebased). The conflicts were in `paths.py`, `reconciliation.py`,
`stochastic.py`, `CHANGELOG.md` and the generated reference. Main's `draw_labels`, `labels`, `aggregate_paths` and
`Paths.aggregate` are kept.

1. **Draw identity.**
   - `draw_ids` is the one canonical field. It is always text and always filled.
   - `draw_labels` stays where main had it: the 13th positional field and a keyword. It reads the same IDs. When
     given, it sets the IDs, and giving both with different values is refused.
   - `labels` and `frame()` columns are the IDs. Labels given as numbers become text, so `7` becomes `"7"`.
   - `from_draws` turns frame row labels into IDs.
2. **Weights.** `Paths.weights` is a keyword-only core field, and None means equal weights.
   - It is checked: one weight per draw, finite, non-negative, and summing to one within `1e-8 * max(1, draws)`.
   - It is kept through `select`, `reconcile_paths`, `aggregate_paths`/`Paths.aggregate`, `difference`,
     `to_frame`/`from_frame` (a `weight` column), pickling, `Model.solve(innovations=)`, `Simulations.weights` and
     `to_paths()`.
   - `select` scales the kept weights back to one and notes the total they had.
   - These honour the weights: `Paths.mean`, `quantiles` and `summary`; `Solution.quantiles`, `mean`, `sd` and
     `bands` (and so `fan`); and `PathAggregation.quantiles` and `mean`.
   - The weighted quantile is a new private helper, `pymetrix._weighted`, which interpolates the weighted empirical
     distribution. With equal weights it gives exactly NumPy's linear (type 7) quantile, and the mean and sd match
     NumPy's too, so unweighted results do not change.
   - `Paths.valid_weight` gives the weight of the draws that did not fail. The summary notes and the aggregation's
     coverage table report it.
   - `difference` takes the weights from either side. If both sides have weights that differ, it refuses.
   - `reconcile_paths` with `covariance="sample"` or `"shrink"` weights the covariance it estimates from the draws
     (round 4). The sample one is sum_k w_k e_k e_k' about the point, over the draws that did not fail with their
     weights scaled to one. The shrunk one comes from `shrinkage_covariance(..., weights=)`: Schafer and Strimmer's
     lambda, with the correlations' sampling variance taken as the weighted (reliability-corrected) variance of the
     products z_ki z_kj times sum w_k^2. Equal weights reproduce the unweighted covariance and lambda (1e-10).
     The FoReco reference tests are unchanged.
   - `shrinkage_covariance(..., centred=True, weights=)` works too (round 5).
     - The errors are taken about their weighted mean.
     - S is the reliability-weighted covariance, sum w (x - m)(x - m)' / (1 - sum w^2), which equals `np.cov` with
       `aweights`.
     - Var(r_ij) = sum w^2 [sum w u^2 - (sum w u)^2] / (1 - sum w^2)^3, and the correlations are
       r = sum w u / (1 - sum w^2). This is the unweighted n / (n - 1)^3 formula with n = 1 / sum w^2.
     - Equal weights give the unweighted centred covariance and lambda (rel 1e-10).
     - Tested against `np.cov(aweights=)` and against lambda written out by hand. A shift of every observation leaves
       the result unchanged.
     - `reconcile_paths` still uses errors about the point (`centred=False`).
3. **Status** means only ok or failed, a numerical or solve failure. Fiscal outcomes are left to #25's table.
4. **Error codes.** This branch raises no new `ModelError`: its refusals are `SpecificationError` or `NotFoundError`.
   Nothing needs to switch when #36's `MODEL_ERROR_CODES` lands. The one existing `ModelError` in this path ("no draw
   of the stochastic simulation could be solved", in `stochastic.backward`) should take #36's code for an unsolved
   simulation.

Also in this round:

- **Failed draws in aggregation.** `aggregate_paths` leaves failed draws out of the quantiles and means. Its coverage
  table has new columns: `draws failed`, `draws used` (the denominator) and `weight used`. `draws missing` now counts
  only the draws that did not fail but have a missing value. A failure is not a missing value, so the period's status
  stays `complete`. The provenance records `draws failed` and `weighted`.
- **Held target with supplied innovations.** A backward-looking model with `Scenario(hold={"y": 1.5}, free=["x"])`
  and supplied innovations meets y = 1.5 in every draw and period (1e-9), keeps the IDs, and x absorbs y's innovation
  exactly.
- **Beta rules.**
  - New options are keyword-only: `Model.solve(*, innovations=)`, `Paths(..., *, draw_ids, status, kind, units,
    weights)`, `Paths.select(draws, *, names, span, status)`, `Simulations(..., *, draw_ids, status, units, centre,
    weights)` and `stochastic_first_order(..., *, innovations=)`.
  - There are no new top-level names, so no new tiers are needed. `Paths` and `PathAggregation` keep theirs.
  - `public_surface.py --pin` was rerun. `public_surface_changes.json` gains `Model.solve`, `Paths.from_draws`,
    `extension.Simulations` and `extension.stochastic_first_order` under Unreleased, and the CHANGELOG mentions each.
  - The reference was regenerated with every first-party plugin installed in editable mode.
- **Save/load.** Results are saved through their views. `Paths`' views (summary, mean) carry no IDs, and main's
  coming saved draws view (PR #40) is the place for them, so I have not added one. `to_frame()` already gives what
  that view needs: `draw`, `status`, `series`, `period`, `value` and `weight`. Pickles keep everything, and older
  pickles load with default IDs (labels become IDs) and no weights.

Round 2 checks. All targeted tests pass with `-p no:xdist` and `QT_QPA_PLATFORM=offscreen`, with every first-party plugin and scikit-learn installed:

- `test_supplied_innovations` (36 tests), `test_paths_from_draws`, `test_reconcile_paths`, `test_path_aggregation`, `test_tail_evaluation`
- `test_plot_data`, `test_saved_results`, `test_stochastic_simulation`, `test_disaggregation_uncertainty`
- `test_untiered_names`, `test_keyword_arguments`, `test_public_surface_pin`, `test_public_surface_inventory`, `test_changelog`
- `test_api_reference`, `test_capabilities` (4 skipped: optional libraries not installed here), `test_validation_register`, `test_target_renames`

`ruff check src tests packages scripts` is clean.

## #33 tail benchmark and #32 feedback paths, now on main: where to move to draw IDs (not changed here)

- **#33, `joint_tail_frequencies` (done in round 3, at the owner's request).** It now keeps the draw IDs (a `Paths`'
  `draw_ids`, or a DataFrame's row labels, which must be unique), leaves a `Paths`' failed draws out and names them
  (`failed`, `valid_weight`), and weights the draws (the `Paths`' weights, or `weights=` for a DataFrame). The
  frequencies are weighted means, the thresholds `levels` sets are weighted quantiles, and the standard errors use the
  effective number 1 / sum(w^2). `to_frame("hits")` gives each draw's breaches by ID. Equal weights reproduce the
  unweighted numbers to 1e-12. Tested in `tests/test_tail_evaluation.py`. `evaluate_tail_models`' bootstrap draws
  resample origins, so they need no IDs. When the benchmark compares models on simulated draws, feed each model the
  same `innovations=` and pair the draws by ID.
- **#32, `iterate_feedback` and `reverse_stress`** (`reverse_stress.py`) work on one vector or scenario at a time
  and hold no draws yet. When they are run over simulated draws, each draw should keep its `draw_id` through the
  rounds: replay a round's `to_paths()` with `innovations=` rather than reseeding, keep a non-converged draw as
  `failed` with its ID, and report the scenarios found by ID.

## Decisions (from the parent session, applied in the second commit)

1. **`seed=0` with innovations** is still accepted. The docstrings of `Model.solve` and `pymetrix.models.innovations` now say that a default seed is ignored, because nothing is drawn. The default is unchanged. Tested.
2. **Innovations longer than the span** are accepted, and only the span's periods are used. The provenance records `info["innovations"]["periods used"]`, alongside the paths' own range in `"periods"`. Tested.
3. **Regimes, PerfectForesight and `over`** each now get their own refusal message. A line about them is added to docs/known-gaps.md, under Models: solution and estimation. Tested.

## Joint replay across models (follow-up branch feat/issue-24-joint-replay)

This is the owner's revised wording of #24: "Prove joint replay by supplying innovations with explicit period, shock and draw labels to two models. Reorder labels and retain failed draw IDs. A shared seed is insufficient. The client owns scenario selection and release."

- `examples/joint_innovations.py`: one `Paths` of innovations to `y` and `g`, 40 draws with IDs `k001`, `k004`, ..., weights, and periods running past the span.
  - It goes to a macro block (`y`, `g`, `q = log(5 + y)`) and a fiscal block (`y`, `g`, `d`).
  - The fiscal block gets it rebuilt from wide frames with the draws shuffled, the periods reversed and the shocks swapped.
  - Draw `k013` breaks the macro block.
- `tests/test_joint_innovations.py`:
  - `test_one_labelled_set_of_innovations_pairs_two_models_by_label`: every draw in both models matches a recursion worked out by hand from the raw shock array (largest error 2.8e-14; tolerance 1e-9). The reordered and own-order fiscal results differ by exactly 0 (tolerance 1e-12). Weights and units travel with their draws and shocks.
  - `test_a_draw_failed_in_one_model_keeps_its_id_and_no_pairing_moves`:
    - `k013` is failed (NaN) in the macro block only, and the other draws match the hand reference.
    - Handed on as the macro block's realised innovations, via `to_frame` with its rows shuffled and then `from_frame`, `k013` stays failed in the fiscal block, also when its values are blank.
  - `test_cross_model_statistics_equal_the_hand_aligned_reference`:
    - The weighted correlation of macro and fiscal `y` at 2011Q4 is 0.9186, and the joint tail frequency 0.2029. Both equal the hand-aligned reference exactly (difference 0; tolerance 1e-12).
    - Paired by position instead of label, the correlation falls to -0.056.
  - `test_a_shared_seed_does_not_pair_draws_across_models`:
    - Two fitted models with `draws=200, seed=5` get the same IDs but unrelated `y` innovations: correlation 0.016 and largest difference 1.06 (asserted below 0.2 and above 0.1).
    - Supplied, the shocks are identical.
  - `test_no_draw_solved_carries_the_registry_code`: `ModelError.code == "draws_failed"`, with details.
- Core changes:
  - `MODEL_ERROR_CODES["draws_failed"]` is new, because no existing code fitted a whole simulation failing.
  - `innovations.failed_before` keeps draws that arrive marked failed as failed (backward-looking and first-order).
  - `supplied` accepts missing values in those draws.
- Docs: the `pymetrix.models.innovations` docstring gains "Across models" and "What the client owns", and docs/known-gaps.md gains the client-owned parts.
- `Paths.paired(other, period, *, names=None, other_names=None)` replaces the example's own helper (as asked).
  - It returns a row per draw ID, a column per series, then `weight` and `status`.
  - `status` is failed when the draw failed on either side, and then the values are missing.
  - The two paths may have different series and spans. The draw IDs must be the same set, and the weights must agree.
  - `test_paired_lines_up_two_paths_by_draw_id` covers reordered draws, a different span, a failed draw, the default names, and each refusal: shared column names, a missing period, an unknown series, differing IDs and differing weights.
- `Paths.difference` takes different spans too (as asked), and covers the periods both paths have.
  - The result follows this paths' order and adds a note when either side has more periods.
  - The series may come in another order.
  - It refuses paths that share no period and, as before, different series or draw IDs.
  - `test_paired_comparison_over_different_spans_covers_the_periods_both_have`: equal to cutting the longer paths by hand (exact). Swapping the sides negates the result (1e-12). There is no note when the spans are equal.
