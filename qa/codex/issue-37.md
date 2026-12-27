# Issue #37: multi-target conditional QPM paths

Branch `feat/issue-37-conditional-paths`, from `feat/issue-22-model-plans` at 3325503, with that branch merged
again at d022cc8 (which carries main's road-to-beta work, 46de7d7). That branch carries
`ModelError.code`/`details` and `MODEL_ERROR_CODES` (#22). The scope is core `src/pymetrix/models/plans.py`,
`scenario.py` and `errors.py`, and `packages/pymetrix-macro` (`LinearSolution.solve`).

No new solver: the closest public interface, `LinearSolution.solve(data, span, Scenario(...))`, already solved
free, one-target and two-target paths exactly. This work extends it with:

- coded failures;
- rank diagnostics;
- an explicit starting state;
- per-target permitted shocks;
- an explicit refusal of unsupported information timing.

## What changed

- **`start=` (keyword-only, experimental)** on `LinearSolution.solve` and the core `solve_plan`:
  - `None`, the default, works as before: the data's state, or the steady state without data.
  - `"data"` requires the data's state. Without data, or with a state missing, it raises `missing_input`: role
    `initial_state`, `variables`, `periods`, `inputs` (`y[2024Q4]`) and `start`. It never falls back to the steady
    state.
  - `"steady_state"` starts from the steady state.
  - A mapping gives levels: a number for the period before the span, or `{period: value}` for longer lags. A value
    dated in or after the first period raises `misdated_input`.
  - `provenance.resolved["start"]` records `{"requested", "origin", "period", "state": {variable: {period: level}}}`.
- **Rank diagnostics** are recorded in `provenance.resolved["conditioning"]` whenever a plan holds anything:
  - `method` (exact pairing or least norm), `holds`, `free`;
  - `n_conditions` (exact held values), `n_unknowns` (free shock values), `rank`;
  - `condition_number` (of the rank-r part, in `free_sd` units);
  - `redundant`, `inconsistent` and `unreachable` (lists of `{variable, period}`);
  - `residual`: the largest miss of an exact hold, in the variable's units;
  - for least norm also `soft`, `ranges`, `free_for` and `free_until`.

  They are recorded in provenance rather than in `Solution.convergence` because of #22's design. There, the
  convergence table has one row per period with fixed standard columns, and its status reads `solved` for a
  first-order solution. Rank is a property of the whole stacked plan, not of a period. `provenance.resolved` is where
  CONTRIBUTING puts "what was used", and it already survives `save_result`/`load_result`. No new attribute is added to
  `Solution`.
- **Redundant holds, consistently:**
  - A least-norm plan meets held values that are redundant but consistent, and lists them in `redundant`.
  - An exact pairing refuses them, because its paired shocks are then not determined: `infeasible_hold`,
    `reason="underidentified"`, naming the redundant values and their instrument. It refused them before too, without
    a code.
- **Coded failures**, all `ModelError`:
  - `unknown_name`: a name in `set=`, `hold=`, `free=`, `free_for=` or `start=` that the solution does not have.
  - `hold_pairing`: counts that do not match; with `free_for`, also `unmapped` and `unused`.
  - `infeasible_hold`, with `reason`:
    - `underidentified`: no free shock a held variable may use moves it, or an exact pairing with redundant holds;
    - `inconsistent`: held values that contradict each other;
    - `before_surprise`: only a surprise may move the held value, before it occurs, while news of a later shock would
      move it.

    Its details carry `variable`, `period`, `periods`, `conditions`, `holds`, `free`, `shocks`, `rank`,
    `n_conditions`, `n_unknowns`, and `instrument` for an exact pairing.
  - New codes in core's registry: `misdated_input` and `unsupported_timing`. Keys were added to `missing_input`,
    `infeasible_hold` and `hold_pairing`; none were renamed.
- **`Scenario(free_for={held: [free shocks]})`** (experimental; least norm): each free shock is free up to the last
  held period of the variables that list it. A variable none of whose own shocks moves it is refused. Identical
  groups reproduce the plan without `free_for` bit for bit
  (`test_free_for_with_every_shock_is_the_plan_without_it`).
- **Timing:**
  - Anticipated and unanticipated shocks already worked.
  - `unanticipated=` given as a mapping (`{"ei": "2025Q3"}`, known from a date) is refused with
    `unsupported_timing`. Before, the mapping was silently read as a list of names.
  - Documented limitation: anticipated free shocks are solved with every other shock in view, so a later surprise
    reaches earlier periods through the announced instrument path; this was observed as about 1e-3 in the example.
    With unanticipated free shocks it does not (tested).
- The plan's provenance keeps the model's and the data's **labels**.
- **Example:** `examples/conditional_paths.py`, including the replay step below and a statement of what the caller
  owns.
- **Replay (the owner's revision of #37).** `LinearSolution` is the interface tested first: hold, then take out the
  implied shocks, then release and replay.
  - The solution's shock columns are the implied shocks in levels, with the given ones beside them.
  - `frozen = path.solved().keep(*sol.shocks)` is a dated `Dataset` that keeps the model's labels: the plan now
    fills empty variable and shock labels from the model's.
  - `frozen.write("shocks.parquet")` saves it and `Dataset.read` reads it back. `Paths` is for simulation draws, so a
    `Dataset` is the natural core object.
  - With the holds released, `Scenario(set={s: frozen[s] for s in frozen.names}, unanticipated=<same>)` replays the
    conditioned path.
  - Nothing new was added to the API: the replay reuses `solved()`, `keep`, `write`/`read` and `Scenario(set=)`.
- **What the caller owns**, stated in the plans module's docstring and the example, not chosen by pymetrix:
  - the policy rule and the other equations;
  - the calibration;
  - the judgement: what is held, on which paths, by which shocks, at what cost (`free_sd`) and with what timing;
  - which frozen baseline is adopted.
- **Beta rules (#22 branch at d022cc8):**
  - no new public names: `Scenario` is already tier beta, and `free_for`/`start` are marked experimental in the
    docstrings and CHANGELOG;
  - `start` is keyword-only;
  - `python scripts/public_surface.py --pin` reports `Scenario`, `models.Scenario` and `extension.solve_plan`, now under
    "Unreleased" in `tests/fixtures/public_surface_changes.json` and named in the CHANGELOG;
  - the reference docs were regenerated with every plugin installed editable.

## Acceptance tests (`tests/test_plans_conditional_paths.py`, 15 tests)

The synthetic model has six variables (`y`, `pi`, `pim`, `res`, `i`, `i4 = 4 i`) and five shocks, with steady state
pi 3, i 5, res 10. It starts from a dated 2024Q4 state off that steady state. The independent check writes the
equations by hand in levels, stacks them over 300 quarters and solves with numpy.

| Check | Result |
| --- | --- |
| Free rule against the stacked solve | 8.9e-15 |
| Imported inflation alone | 7.1e-15 (implied `epim` 4.4e-16) |
| Reserve glide alone | 5.3e-15 |
| Both | 5.3e-15 (implied shocks 8.3e-15) |
| Residuals of the held values | < 1e-8 (observed ≤ 1.3e-15) |
| Zero innovations, and holding on the free path's own values | path unchanged, shocks 0 (1e-12) |
| Affine constant: steady state from no data; x - ss = P (x(-1) - ss); twice the distance gives twice the deviation | 1e-12 |
| Surprise against P^(t-k) Q e by hand, and nothing before it moves | 1e-12 / exact |
| News against the stacked solve | 1e-10 |
| Release at expiry: other innovations kept exactly, freed shocks back to their given values after the last hold | exact |
| `free_for` disjoint groups: `epim` free to 2025Q4, `eres` to 2026Q2 | as stated |
| Scaled least norm against `w * pinv(A * w) @ g` from stacked responses | 1e-10 |
| Condition number against `np.linalg.cond` | rtol 1e-8 |
| Redundant (`i` and `i4 = 4 i`): least norm passes with `redundant` = i4 rows, rank 2 of 4; exact pairing `underidentified` | as stated |
| Inconsistent (`i4` ≠ 4 i in 2025Q2), in both modes | `inconsistent`, condition `i4` in 2025Q2 |
| Underidentified (`pim` held by `ei`) | `underidentified` |
| `before_surprise` (a = 0.5 a[-1] + 0.4 d[+1], d = eb): met by news, refused as a surprise, both modes | as stated |
| Missing or misdated states, incomplete or stray `free_for`, unknown names, timing | codes and details |
| Bitwise reproducibility, and `save_result`/`load_result` | shock order, variable order, implied-shock order, `start` record, conditioning and labels kept |
| The example's implied `epim` = -0.4, -0.1, -0.12, -0.11 by hand | 1e-12 |
| Crossed exact pairings (pim↔eres, res↔epim) give the straight solution | 1e-10 |
| Replay of frozen implied shocks, holds released, same timing; two targets with `free_for`, `free_sd` and a 2025Q3 surprise, from the dated 2024Q4 state | ≤ 1e-10 (observed 0.0) |
| The same replay from the shocks saved to parquet and read back | identical (observed 0.0) |
| One shock (`eres`) dropped: the gap equals `eres`'s response alone | 1e-10 (observed 3.6e-15; the gap is 2.24, on `res`) |
| The surprise replayed as news (another timing) | nonzero before it (observed 0.75) |
| The example's replay | ≤ 1e-10 (observed 0.0) |

## Replay

```bash
pip install -e ".[dev]" -e packages/pymetrix-macro
QT_QPA_PLATFORM=offscreen python -m pytest -p no:xdist -q tests/test_plans_conditional_paths.py   # 15 passed
QT_QPA_PLATFORM=offscreen python -m pytest -p no:xdist -q tests/test_plans.py tests/test_plans_least_norm.py \
    tests/test_conditional_ranges.py tests/test_model_plans.py                                    # all pass
python examples/conditional_paths.py
ruff check src tests packages scripts
```

Run locally on Python 3.13 with `-p no:xdist`, these all passed:

- the plan tests above;
- the API reference, capabilities and validation-register tests;
- the conventions and defaults guards;
- `test_saved_results`, the extension tests and `test_models`;
- the stochastic simulation, at-risk and reverse-stress tests;
- the solver options and partial convergence tests;
- the macro plugin's `test_regimes`, `test_qpm`, `test_occbin*`, `test_mvf*`, `test_growth`, `test_model_estimation`,
  `test_maxmin` and `test_regime_gaps`.

## Compatibility

- The new core (with #22's codes, `misdated_input` and `unsupported_timing`) works with an older pymetrix-macro.
- The new pymetrix-macro passes `start=` to the core only when it is given, so it works with an older core unless
  `start=` is used.
- Defaults are unchanged.
- Every plan result now carries `provenance.resolved` (`start`, and `conditioning` when it holds anything); before, it was `None`.
