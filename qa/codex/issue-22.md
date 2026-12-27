# Issue #22: model plans and structured solver failures

Branch `feat/issue-22-model-plans`, from `main` at 530c89d. The scope is core `src/pymetrix` and
`packages/pymetrix-macro`.

## What changed

### `model.plan(data, span, scenario=..., solver=...)`

New module: `src/pymetrix/models/model_plan.py`. It returns a `ModelPlan` and does not solve anything.

- **Input handling.** It applies the scenario through the same `_prepare` the solve uses: set and shift
  paths, fix and hold, partial holds, and free instruments.
- **No side effects.** The data, the model and the scenario are left unchanged. The test compares the data
  frame before and after the call.
- **`plan.periods`** has one row per period with these columns:
  - `solver`, `equations`, `unknowns`
  - `held`, `instruments`, `fixed`
  - `replaced`: the equations taken out that period
  - `resumes`: the equations that determine their own variable again from that period
  - `missing`: the number of missing inputs
  - `issues`: the codes of the issues that start in that period
- **`plan.changes`** has one row per spell of a held or fixed variable: `variable`, `kind` (hold or fix),
  `replaces` (the equation), `instrument`, `first`, `last` and `resumes`. `resumes` is empty when the spell
  lasts to the end of the span.
- **`plan.issues`** holds `ModelError` objects with a code and details. Each one is something the solve can
  detect before it starts:
  - a missing input, by variable and period;
  - a structurally infeasible hold, where the instrument enters none of the equations solved in that period
    (found by a bipartite matching of equations to unknowns);
  - Gauss-Seidel given holds;
  - leads with a period-by-period solver;
  - `terminal="data"` without data beyond the span;
  - partial holds under perfect foresight.
- **`plan.determinacy`** is set only for `FirstOrder()`. It is
  `{"status": unique|explosive|indeterminate|singular, "stable": n, "predetermined": m}`.
- **Result plumbing.** `ModelPlan` follows the usual result contract: `summary()`/`table()`, a view
  (Plan, Periods, Issues, Determinacy, Provenance), provenance, a gallery builder, the model icon and stage,
  and `pymetrix.models.ModelPlan`.

A hold whose instrument enters the equations but cannot reach the target cannot be found without solving.
The solve reports it as `infeasible_hold` with `reason: "no_solution"`, the period, the variable and the
instrument, and keeps the solver's own code in `solver_code`.

### `ModelError.code` and `ModelError.details`

- **Constructor.** The signature is `ModelError(*args, code=None, details=None)`. Without a code,
  `code == "model_error"` and `details == {}`.
- **Pickling.** The code and details survive pickling, through the default `Exception.__reduce__` of the
  instance dict. Existing subclasses such as `MacroError` and `BlockError` still pickle.
- **Code registry.** `pymetrix.errors.MODEL_ERROR_CODES` lists each code with the keys of its `details`.
  Codes are never renamed or reused, and keys are only ever added.
- **Codes now raised:**
  - Inputs and names: `missing_input`, `unknown_name`, `hold_pairing`.
  - Holds: `infeasible_hold`, `solver_cannot_hold`.
  - Leads: `leads_need_forward_solver`, `terminal_data_missing`, `partial_hold_with_leads`.
  - Solver failures: `no_convergence`, `singular_jacobian`, `non_finite_residual`, `line_search_failed`,
    `fallback_exhausted` (with `attempts`, each attempt's solver and code).
  - Determinacy: `determinacy_explosive`, `determinacy_indeterminate`, `determinacy_singular`, each with
    `stable` and `predetermined`.
  - Steady state: `no_steady_state`.
- **Details of a period-by-period failure.** `details` carries `period`, `iterations`, `residual`,
  `equation`, `solver` and `fallback`. Perfect-foresight failures carry the same keys and use the worst
  period.
- **Refused before solving.** These are now raised with no `convergence` attribute, because no period was
  solved:
  - leads with a period-by-period solver;
  - `terminal="data"` without the data it needs;
  - partial holds under perfect foresight;
  - Gauss-Seidel given holds (the solve used to fail part-way);
  - structurally infeasible holds.

### `Solution.convergence` standard columns

- **Columns.** Every solver now produces `iterations, residual, equation, converged, status, solver,
  fallback`, in that order. `equation` is the worst equation. Solver options add `test` and `jacobians`
  after these, and block ordering adds `blocks` and `recursive`. `solver` used to appear only among the
  option columns. Values in the columns that existed before are unchanged.
- **Status values.**
  - `converged` requires `converged` to be true and a finite residual.
  - `solved` marks a first-order solution: it passed the Blanchard-Kahn check and has no iterations
    (`iterations` 0, no residual, `solver` `FirstOrder()`). First-order solutions now have a convergence
    table; before, they had none.
  - `failed` means the solver reported a failure.
  - `unknown` covers everything else.
- **Fallback.** `fallback` is true when a `Fallback` needed a solver after its first one, or when every
  solver failed. Block ordering aggregates it across blocks.
- **Older or partial tables.** `standard_convergence(table)` fills in the standard columns for a table saved
  before this change, or for a plugin's table that reports less. Anything the table does not say becomes
  `unknown`, NA or empty, never success.
- **Overall status.** `Solution.status` and `PanelSolution.status` are `converged`, `solved`, `failed` or
  `unknown`. A solution without a table (one saved before tables were recorded) is `unknown`.

## Acceptance tests (`tests/test_model_plans.py`, 17 tests)

1. **Partial hold for two periods.** The plan's `changes` row is `c / hold / cons / z / 2021Q1 / 2021Q2 /
   resumes 2021Q3`. The realised solve holds `c` where the plan says, moves `z` in those periods, returns `z`
   to the data's value from 2021Q3, and the `cons` equation holds exactly again from that period. The fix
   variant drops the equation for one period.
2. **Missing input by variable and period.** Both the plan and the solve report `g` in 2021Q3. A held
   variable without a value is reported as `c` in 2021Q2 with `role: held`. A structural infeasible target
   is reported by plan and solve as `c` in 2021Q2, `reason: structural`, before solving. A target outside
   the instrument's reach (`s = exp(u)` held at -1) is reported as `infeasible_hold`, `no_solution`, in
   2021Q2. A model with leads given Newton, and `terminal="data"` without data, are both refused before
   solving.
3. **Fallback and failure.** `Fallback(GaussSeidel(max_iter=2), Newton())` sets `fallback=True` and
   `solver="Newton()"` in every row. `Newton(max_iter=1)` raises `no_convergence` with the period,
   iterations, residual, worst equation and solver. An exhausted Fallback raises `fallback_exhausted` with
   the codes of its attempts. Missing diagnostics read as `unknown`: no table, a NaN residual, or no
   `converged` column.
4. **Determinacy.** Unique, explosive and indeterminate linear models give `(1,1)`, `(0,1)` and `(2,1)`
   stable/predetermined counts, in `plan.determinacy` and in `ModelError.details`. Replacing the exception's
   `args` with different wording, then pickling, leaves the code and the counts unchanged.
   The unique model's first-order solve has `status == "solved"` in every period, with 0 iterations
   (`test_determinacy_codes_and_counts[...unique]`), while a solution with no table is `unknown`
   (`test_missing_diagnostics_never_read_as_success`).

## Checks run locally

All runs used `-p no:xdist` and `QT_QPA_PLATFORM=offscreen`.

- **New and edited tests:**
  - `tests/test_model_plans.py`
  - `test_solver_options.py`, `test_solve_seconds.py`, `test_solve_partial_convergence.py` and
    `test_solving_large_models.py`. Their column lists are updated, and the today-versus-now comparisons
    drop the `solver` column, which names each solver.
- **Contract and completeness:** `test_completeness`, `test_result_views`, `test_views`,
  `test_result_windows`, `test_capabilities`, `test_api_reference`, `test_help`, `test_target_renames`,
  `test_public_interface`, `test_contract`, `test_results_contract`, `test_validation_register`,
  `test_convention_verbs`.
- **Models and plans:** `test_models`, `test_model_system`, `test_model_layer`,
  `test_model_over_entities`, `test_plans`, `test_plans_least_norm`, `test_conditional_ranges`,
  `test_frbus_example`, `test_growth_levels`, `test_saved_call`, `test_stochastic_simulation`.
- **pymetrix-macro:** `test_blanchard_kahn_summary`, `test_regimes`, `test_regime_gaps`,
  `test_solver_reduction`, `test_forward`, `test_growth`, `test_model_reparam`, `test_model_source`,
  `test_qpm`, `test_stability_mapping`, `test_measurement`.
- **Lint:** `ruff check src tests packages scripts` is clean.
- **Full suites:** left to CI.

## Generated files

`docs/reference` was regenerated with `make_api_reference.py`, `make_capabilities.py` and
`make_validation_register.py`, with every first-party plugin installed. Besides `Model.plan` and the new
`ModelError` signature, the regeneration also picked up drift that was already on `main`:

- the `LoadData` `fiscal_label` field;
- `Table(separators=...)`;
- the FixedEffects summary.

## Not done, or open

- **`ModelPlan` stays in `pymetrix.models`**, next to `Model`, by decision; it is not exported from
  top-level `pymetrix` and is not counted in `make_capabilities`.
- **No help topic was added.** `model-solution` gains a paragraph instead, and there is no dialog. A
  "Plan solve" dialog would need wording labels and `HELP_GROUPS` only if a new topic were added.
- **Codes not yet adopted elsewhere.** OccBin, optimal control, the heterogeneous-agent `BlockError` and
  `MacroError` still raise with `code == "model_error"`. Codes can be added there without breaking anything.

## Where #28, #30, #32 and #33 should adopt these codes later

These landed on `main` (through integrate/a32-4) while this PR was open and are merged into this branch unchanged; adopting the codes in them is still a later pass.

- **#28, path aggregation** (`paths.aggregate` / `reconcile_paths`): an incomplete flow year (`partial="raise"`),
  a fiscal boundary inside a quarter, and fixed components that exceed a hard total should raise with codes
  and details. The details should give the series, the period, and the named constraint or bound.
  `missing_input` fits missing closing debt as it stands. Reconciliation failures need new codes added to
  `MODEL_ERROR_CODES`, or to a parallel `DataError` registry, because these are data errors rather than
  model errors.
- **#30, model-file inspection** (`inspect_model_file`): unrecognised directives, unresolved symbols and
  alias collisions should be reported as code plus details, including the source location (file and line,
  as `MacroError.line` already has). The issue's "diagnostics integrate with #22" means reusing
  `ModelError.code` and `details`, and setting `MacroError.code`.
- **#32, reverse stress** (`reverse_stress`, `iterate_feedback`): the issue's "unreachable versus numerical
  failure" split maps directly onto `infeasible_hold` (`reason: structural`/`no_solution`) versus
  `no_convergence`/`singular_jacobian`. A diverging `iterate_feedback` should end with a status column that
  follows the `converged`/`failed`/`unknown` rule.
- **#33, tail evaluation** (`evaluate_tail_models`): exclusions by country and origin should carry codes,
  for example `missing_input` with the variable and period for asynchronous releases. Any solve that fails
  inside it should surface its `ModelError.code`, not its message.

## Merged with main after a32-5 (road to beta)

`main` (a32-5) conflicted only in CHANGELOG.md. The resolution keeps #22's Added entry and moves its convergence-column
note under the new `### Changed` heading. The beta rules then applied to the new names:

- `Model.plan(data, span, *, scenario=None, solver=None)`: options keyword-only (a new method, so nothing breaks);
  the tests and gallery pass them by keyword, and the tests run clean under `-W error`.
- `tests/fixtures/public_surface.txt` re-pinned with `scripts/public_surface.py --pin`: additions only
  (`Model.plan`, `Solution.status`, `pymetrix.models.ModelPlan` and its members), so no entry in
  `public_surface_changes.json`; the extension API pin is unchanged.
- `docs/reference` regenerated on the merged tree.


## Follow-up after the merge of #36: solve receipts (owner's revised P0 scope)

PR #36 merged into `main` (aa2524a) before this pass; these commits are on `feat/issue-22-model-plans` after it and
need their own pull request. An audit of check, missing inputs, plan and convergence evidence across core and
pymetrix-macro found the gaps below; each is closed without changing an existing column, value or signature.

| Owner's criterion | State before | What changed |
| --- | --- | --- |
| Requested vs actual solver | only `solver` (actual); `plan.solver` and `provenance.method` give the whole solver as asked | `Solution.convergence` gains `requested` after the standard columns: the solver asked for first (`Fallback`'s first, recursively); `solver` stays the actual one. `pymetrix.models.model.REASON_COLUMNS = ("requested", "reason")`; `pymetrix.models.solvers.primary(solver)` |
| Fallback and reason code | a later solver's success dropped the earlier attempts, leaving `fallback=True` only | `reason` column: the first failed attempt's code on a fallback, the error's code on a failed period (`infeasible_hold`, `missing_input`, `fallback_exhausted`...), `""` when the solver asked for solved it, NA in a table saved before (`standard_convergence`). Earlier attempts (`solver`, `code`, `iterations`) in `convergence.attrs["attempts"]`, by period; nested Fallbacks are flattened; block ordering gathers them across blocks; `fallback_exhausted`'s `details["attempts"]` gain `iterations` (keys only added) |
| Versions | `provenance.package_version` (core) only | a first-order solve (`FirstOrder()`, computed by pymetrix-macro through the model layer) records the plugin in the existing `Provenance.backend` field: `{"name": "pymetrix-macro", "version": ..., "wraps": "FirstOrder()"}`. The core's own solvers leave `backend` None. `pymetrix.models._layer.provider()` |
| Convergence, residual, worst equation, iterations, period/span | done in #36 | unchanged; tested again through the example |
| Target/instrument swaps; effective dated equations | `plan.periods` (`held`, `instruments`, `replaced`, `resumes`) and `plan.changes` | verified, and a new test compares every plan period with the realised solve for a two-period partial hold resuming on the third: replaced equation closed by the moving instrument, data instrument and the original equation from 2021Q3 |
| Missing inputs, singular and linear determinacy counts | `determinacy_singular` and `partial_hold_with_leads` untested | tests: `k = 2*k[-1] + e`, `y = 2*y[+1]` gives `determinacy_singular` with `{"stable": 1, "predetermined": 1}` in the plan and the solve; partial holds under perfect foresight give `partial_hold_with_leads`, `{"holds": ["c"]}`, before solving. Codes and counts only, no prose |
| Unknown diagnostics preserved | `status` unknown, `fallback` NA | also `reason` NA (not `""`) when a table does not record it; a failed period with no code reads `model_error`, never empty |
| Success, fallback, infeasible, failed solves tested by code | partly | `examples/model_solve_receipt.py` and its test |
| Cross-version safety | pymetrix-macro's `ModelError(..., code=, details=)` is a `TypeError` on a core without codes | `pymetrix_macro._errors.model_error`: passes the keywords when accepted, else sets `code`/`details` on the plain error. Macro's floor is unchanged (`pymetrix>=0.1.0a31`) |

### The example

`examples/model_solve_receipt.py` (public names only; synthetic data) runs four solves and returns an ordered list of
receipt steps `{step, requested, actual, versions, status, reason, span, period, details}`:

1. `converged`, `Newton()` / `Newton()`, reason `""`;
2. `converged`, `GaussSeidel(max_iter=2)` / `Newton()`, reason `no_convergence`, `details["attempts"]` by period;
3. `failed`, `infeasible_hold` in 2021Q2 (`s = exp(u)` held at -1), `details["reason"] == "no_solution"`;
4. `failed`, `Newton(max_iter=1)`, `no_convergence` in 2021Q1.

`versions` is `{"pymetrix": ...}` plus the plugin named in `Provenance.backend` when one solved;
`installed_versions()` reads every available plugin's from `pymetrix.capabilities()`.

### Road-to-beta rules

`Model.plan`'s `scenario` and `solver` were already keyword-only. No pinned public name changed
(`scripts/public_surface.py --pin` gives no diff), so no `public_surface_changes.json` entry; the new names live in
`pymetrix.models.model`, `pymetrix.models.solvers` and private modules, outside the pinned surface. CHANGELOG:
Changed (the two columns, attempts, backend) and Plugins (macro's helper). `docs/reference` regenerated with every
plugin installed editable: no change. The `model-solution` help topic names the two columns.

### Checks

`QT_QPA_PLATFORM=offscreen python -m pytest -p no:xdist -q tests/test_model_plans.py tests/test_solver_options.py
tests/test_solve_partial_convergence.py tests/test_solve_seconds.py tests/test_solving_large_models.py
packages/pymetrix-macro/tests/test_blanchard_kahn_summary.py packages/pymetrix-macro/tests/test_forward.py
packages/pymetrix-macro/tests/test_error_codes_compat.py tests/test_untiered_names.py tests/test_keyword_arguments.py
tests/test_public_surface_pin.py tests/test_public_surface_inventory.py tests/test_changelog.py
tests/test_api_reference.py tests/test_help.py`; `ruff check src tests packages scripts`.

### Left to clients

- **Closure selection**: which variables to hold and which instruments to free, and in which periods, is the
  client's; the library plans it (`model.plan`) and reports what was done.
- **Approval**: whether a fallback, an `unknown` status or a `reason` is acceptable for a receipt is the host's
  policy; the library gives codes and fields, never a verdict.
- **Receipt format**: the example's dict is a template; hosts map it to their own ordered steps.
- Perfect foresight never falls back: its `requested` equals `solver` and `reason` is the stacked failure's code.
- Only `FirstOrder()` names a plugin in `backend`; a third-party period-by-period solver registered by a plugin is not
  yet traced to its plugin (its `solver` column names it).
- On a core older than these codes, the plugin's `code`/`details` are plain attributes: they are not pickled with the
  error there.
