# Macroeconomic frameworks in PyMetrix

**Design proposal · For review · Companion to [client-integration.md](client-integration.md)**

> **Status (21 December 2026).** Drafted by Codex for the owner (v2, replacing an earlier draft of this note) and
> accepted by the owner with the sequencing below. The four-sector
> reference files are in `examples/four-sector-framework`. The work starts after a31, once the disaggregation PRs
> #16–#18 have landed (owner, 21 December 2026): C1, M1 and M2 need their `Constraints`, bounds and smoothing.

## Decision requested

Give economists a way to specify which variable adjusts when accounts disagree, what limits apply and what to report when the permitted adjustment is insufficient. Put this economic choice in a reusable **closure specification** in `pymetrix-macro`. Add dated linear constraints and actionable diagnostics to PyMetrix core. Keep country conventions, approval and publication with the client.

The first milestone is a Python program that reproduces the four-sector baseline and export shock, flags two unfunded years under a bank ceiling, then resolves them only when the caller explicitly permits nonbank substitution. This milestone can ship independently of joint simulation, a graphical client or a new optimiser.

**Status.** All new signatures and error codes below are proposals. The [pinned prototype](https://github.com/GeoffHeenan/pymetrix/tree/591cf5751512af09534e501826f57725a3c6c1d5) uses development work outside the planned a31 release. Its version string alone cannot identify the required features. The accompanying files demonstrate numerical feasibility with existing functions and manual orchestration. They do not implement the proposed public interfaces.

**P1 · Economist editing and import.** The [two-way exchange specification](model-exchange.md) is part of the first pilot. Exporting models and estimations made
without the client is a first-class pymetrix capability, X04, X06, X07, X09 and X11 are shared requirements with
pymetrix's part tested on its own, and each new model or estimation family must support exchange (owner, 21 December
2026; see that note's *Decisions*). Economists can revise a selected model or estimation in PyMetrix, return it as a revision or fork, and import independently created objects. The client pins the chosen revision and fit for each round. Tests X01–X11 cover this workflow.

## What already exists

Several pieces this note builds on are in place; the proposals extend them rather than add parallel machinery.

| Need | Exists | Where |
|---|---|---|
| Equation syntax, lags, recursive solution from opening stocks | `ModelSource`, `Model.solve` | main (pymetrix-macro, core) |
| Weighted reconciliation with fixed series | `reconcile(..., method="weighted", fixed=...)` | main |
| `Constraints` (same-period identities, `from_matrix`), bounds, smoothness, constraint gaps | | disaggregation PRs #16–#18, after a31 |
| Joint draws with labels (`Paths`, issue #20 fixed) | | PR #17 |
| Result views | the `to_frame(view=...)` convention | main, most results |
| Recorded, replayable calls with schema versions and migrations | `@api`, `Session.script()`, call migrations | main |
| A saved project's manifest, steps, embedded or referenced data, and the build that made it | the project format | main |
| Refusing to run a project's typed code until it is trusted | the project trust check | main |
| Stock, flow, prices, units, scale, observation status | `Variable` metadata | main; timing, coverage and valuation are not yet fields (client-integration R10), which M08 needs |
| Errors as a class hierarchy | `pymetrix.errors` | main; the stable `code` and `details` are proposed with #22 |

## 1. The economic decision

In the export stress, 2026 government spending and transfers exceed revenue by 28.8484 billion. Foreign borrowing provides 13.1059 and domestic nonbank borrowing 9.1741. Banks would have to supply the remaining 6.5684. A ceiling of 3 leaves 3.5684 unfunded.

| Annual net flows, local currency billions | 2026 | 2027 | 2028 | 2029 | 2030 |
|---|---:|---:|---:|---:|---:|
| Bank borrowing required under stress | 6.568377 | 4.314144 | 1.930160 | −0.008507 | −2.041271 |
| Funding gap if bank flows are capped at 3 | 3.568377 | 1.314144 | 0 | 0 | 0 |
| Bank flow after permitted substitution | 3 | 3 | 1.930160 | −0.008507 | −2.041271 |
| Cumulative reduction in claims and money | 3.568377 | 4.882521 | 4.882521 | 4.882521 | 4.882521 |

The ceiling is on **annual net bank financing**, so repayments remain legal. The two shortfalls are independent annual financing needs. A reporting run diagnoses both using the unconstrained stress path. It cannot roll a fictitious financed stock forward from an unresolved year. In the alternative run, domestic nonbanks purchase exactly the missing amount. Debt, reserves and GDP are unchanged under this example's assumptions. The lower stock of bank claims reduces money even after the ceiling stops binding. If interest rates or credit react to substitution, those effects require separate behavioural equations.

This distinction matters for policy analysis. A least-squares solution that quietly changes taxes or spending to satisfy the ceiling would answer a different question.

## 2. Reference specification

Use [the original script](../../examples/four-sector-framework/reference/forecast.py), [history](../../examples/four-sector-framework/reference/history.csv), [starting forecasts](../../examples/four-sector-framework/reference/baseline_inputs.csv) and [stress inputs](../../examples/four-sector-framework/reference/stress_inputs.csv) as the reference. History spans 2006–2025. The five forecast periods are calendar years 2026–2030. Currency amounts are billions of local currency, stocks are end-year and flows are annual. GDP components use current prices. Investment is private. The single price deflator is 100 in 2025.

| Block | Rule |
|---|---|
| Forecast selection | For GDP, consumption, investment, exports, imports and private credit, compare Theta with trailing eight-year compound growth. Use expanding samples through each year 2018–2022. Pool the 15 one-to-three-year level errors per series and minimise RMSE. Refit on history through 2025. |
| External inputs | Government purchases, transfers including interest, foreign and nonbank borrowing, net income and current transfers from abroad, and other net external inflows grow at 4%. Deflator growth is 2%. |
| Stress transmission | Multiply baseline exports by shortfall fractions 0.10, 0.07, 0.04, 0.02 and 0 to obtain positive losses. Per unit lost, reduce exports by 1, imports by 0.35, consumption by 0.10, investment by 0.05 and GDP by 0.80. Apply once before locking exports. These are illustrative assumptions. |
| Real reconciliation | Hold the scenario's government purchases and exports. Make GDP, consumption, investment and imports nonnegative. Use adjustment variances 144, 49, 81 and 36 respectively. Apply the existing smoothness penalty of 0.25 to consumption levels only. |
| Fiscal | Positive deficit means borrowing. All deficits increase debt. Foreign funding is net borrowing. No valuation changes, deposit changes or other stock-flow adjustments. |
| External | Positive net inflows increase reserves. Other inflows exclude foreign government borrowing. Reserve cover uses current-year imports. |
| Monetary | Reserves equal system net foreign assets. Bank financing increases net claims on government. Other net items are zero. Private credit follows its own forecast. |

The nine check equations are written once in section 4. Ratios are calculated after solution. Real growth is 100 times the change in GDP divided by its deflator relative to the previous year's deflated GDP. Debt share is 100 × debt / GDP. Cover is 12 × reserves / imports. Use the 2025 observation for the first growth comparison. Return a missing value and reason for an undefined ratio.

## 3. PyMetrix core proposal

### C1 · P1 · Dated linear constraints

Extend the existing parser and matrix representation. Keep `Constraints.from_matrix` as the lower-level route. The existing same-period call should return identical rows and results. The following example introduces keyword arguments and methods.

```python
from pymetrix import Constraints, reconcile

# priors is a Dataset for 2026–27. opening ends in 2025.
# The two deficit priors are 8 and 8. Opening debt is 100.
rows = Constraints.from_identities(
    priors, ["debt = debt[-1] + deficit"],
    opening=opening, labels=["roll"],
)
rows = rows.fix("debt", period="2027", value=110, label="terminal")
fit = reconcile(
    priors, constraints=rows, method="weighted",
    weights={"deficit": 1.0}, derived=["debt"],
)
```

- Interpret a lag by calendar period. Resolve pre-horizon values from an immutable, frequency-matched opening dataset. Move each known term to the right-hand side. Within the horizon use the corresponding dated column. Never substitute the previous available observation for a missing year.
- For this example the three rows are debt₁ − deficit₁ = 100, debt₂ − debt₁ − deficit₂ = 0 and debt₂ = 110. Reduce derived variables algebraically where possible and recover them in the result. A derived column has **no independent forecast penalty**. Its placeholder must never affect the answer. A fixed column is held exactly. Reject overlapping roles.
- The weighted objective is the sum of squared deviations divided by positive variances on adjustable cells, plus squared standardised soft-row residuals and any requested existing smoothing penalty. Hard rows and bounds hold exactly within solver tolerance. Larger variances permit larger adjustments. Reject an unidentified free direction. Avoid introducing arbitrary tiny variances to manufacture uniqueness.
- Limit the first version to constant coefficients, same-frequency linear rows, integer lags and dated locks. Reject leads, unknown symbols and products of unknowns with the row label. Nonlinear recursive equations may use the existing model solver separately. Defer joint nonlinear optimisation.
- Expose additions through the versioned stable surface used by plugins. If a stable row builder can express the same contract with less API expansion, keep the semantics and use that builder.

### C2 · P1 · Result views and failure details

Expose labelled tables through the existing result-view convention. Reuse existing gaps, binding bounds and solver diagnostics where available. Use separate cell and equation views so one movement is never counted once per constraint.

| Proposed call | Required columns |
|---|---|
| `fit.to_frame(view="adjustments")` | series, period, input, final, delta, role, variance, unit |
| `fit.to_frame(view="constraints")` | row_id, period, kind, lhs, rhs, residual, sd, standardised_residual, binding, multiplier |
| `fit.to_frame(view="diagnostics")` | block, status, solver, iterations, max_hard_residual, tolerance, code |

Use final minus input for movements and left minus right for residuals. Mark unavailable multipliers and missing diagnostics explicitly. Derived cells have no prior adjustment unless the caller supplied a comparison series. A binding multiplier measures local sensitivity. It does not establish causal attribution.

Use existing exception classes with stable `code` and JSON-compatible `details` consistent with client issue #22. Examples include `missing_opening`, `nonlinear_row`, `inconsistent_locks`, `underdetermined` and `solver_failed`. Include row IDs, periods, affected series, units and available conflicting values. Keep client messages independent of wording. Never promise a minimal conflicting subset unless actually computed.

## 4. pymetrix-macro proposal

### M1 · P1 · Framework definition and execution

Introduce `MacroFramework` and `Closure` in the plugin. Reuse the equation syntax of `ModelSource`, the core linear parser and `Model.solve`. The plugin records how an identity is used. Each equation has one execution owner. A post-solve check can independently verify any equation.

```python
from pymetrix_macro import MacroFramework, Closure

mf = MacroFramework(frequency="Y-DEC", metadata=metadata)
mf.balance(
    name="expenditure",
    identity="gdp = cons + inv + gov + exports - imports",
    fixed=["gov", "exports"],
    variances={"gdp": 144, "cons": 49, "inv": 81, "imports": 36},
    lower={"gdp": 0, "cons": 0, "inv": 0, "imports": 0},
    smoothness={"cons": 0.25},
)
mf.equations({
    "taxes":     "revenue = 0.19*gdp",
    "budget":    "deficit = gov + transfers - revenue",
    "financing": "bank = deficit - foreign - nonbank",
    "debt_roll": "debt = debt[-1] + deficit",
    "external":  "current = exports - imports + income",
    "bop":       "reserves = reserves[-1] + current + foreign + capital",
    "domestic":  "claims = claims[-1] + bank",
    "monetary":  "money = reserves + claims + credit",
})
rule = Closure(row="financing", residual="bank")
plan = mf.plan(history=history, periods=baseline.index, closure=rule)
base = plan.solve(inputs=baseline, scenario="baseline")
shock = plan.solve(inputs=stress, scenario="stress")
```

Here `history` is the observed Dataset. `baseline` and `stress` are preliminary frames indexed by unique annual periods, as in the two inputs CSVs. Read the first CSV column as a PeriodIndex. The metadata mapping identifies unit, scale, stock or flow, price basis, coverage, timing and source. The framework checks dimensions after converting explicitly declared units. The difference of two closing stocks may equal a flow over the matching interval. Reject incompatible scales, coverage or price bases without an explicit bridge.

Planning validates names, dates, opening stocks, inputs, duplicate producers and dependencies before solving. It returns immutable block order, adjustable variables, locks, required capabilities and diagnostics. A cycle needs an explicitly chosen simultaneous solver or a planning error. A constraint on a downstream stock may change upstream flows only when the caller explicitly brings those equations and adjustable flows into a joint block. Keep the recursive baseline as the default.

### M2 · P1 · Alternative financing closures

```python
limited = Closure(row="financing", residual="bank",
                  upper=3.0, on_gap="report")
alternative = Closure(row="financing", residual="bank",
                      upper=3.0, on_gap="report",
                      substitutes=[("nonbank", "increase")])
unfunded = plan.with_closure(limited).solve(inputs=stress, scenario="cap")
funded = plan.with_closure(alternative).solve(inputs=stress, scenario="switch")
gaps = unfunded.to_frame(view="gaps")
```

A substitute must be a declared financing source. Listing it authorises movement from its preliminary path in the stated direction, subject to its own limits. Explicit hard locks always win. Reject a hard-locked substitute at planning time. An omitted substitute list allows no movement elsewhere. Changing a closure returns a new validated plan.

1. Compute the unconstrained requirement and keep it for comparison. Apply the dated upper or lower bound to the residual. Use the financing equation's signs to calculate the remaining need.
2. Apply substitutes in declared order, respecting capacity. Recompute dependent flows and stocks from the first changed period. Report any remainder with its sign and unit. Positive gap means a shortage.
3. For `on_gap="report"`, return status `unresolved`, a diagnostic comparison and gap rows. Block access to a complete funded path from the first unresolved period onward. Keep independent later requirements clearly labelled conditional on unchanged inputs. For `on_gap="raise"`, raise a structured `financing_gap` error. Solver failure is a different outcome.
4. For a solved path, expose `to_frame(view="levels")`, `"indicators"`, `"checks"`, `"gaps"` and `"changes"`. Gaps carry scenario, period, row, residual series, required, permitted, substituted, remaining and unit. Changes distinguish statistical forecast, scenario edit, judgement, reconciliation and closure. Record earlier and revised values at each stage.

The first version restricts substitution to additive funding sources with known signs and no same-period feedback. Reject circular substitutions. A fiscal adjustment that changes GDP and revenue needs a newly specified model run.

### M3 · P1 · Forecast recipes and expert judgement

Add this convenience layer after the fixed-input tests pass. A caller with its own country database or forecasting system can start directly at M1. Reuse core evaluation and storage APIs. The recipe records the choice of outcome vintage and eligible rounds.

```python
recipe = ForecastRecipe(
    series=["gdp", "cons", "inv", "exports", "imports", "credit"],
    candidates=[ThetaSpec(), CompoundGrowth(years=8)],
    origins=range(2018, 2023), horizons=[1, 2, 3],
    metric="pooled_level_rmse", ties="first",
)
start = recipe.fit(history, cutoff="2025").project(periods, assumptions=external)
view = Judgement(series="inv", period="2027", target=300.0,
                 sd=8.0, unit="LCU bn", source="investment desk")
revised = plan.solve(inputs=start, scenario="desk", judgements=[view])
```

Proposed helper types are plugin exports. A positive standard deviation defines a soft observation in the variable's own units. Require a separate explicit lock for an exact target. No automatic conversion from words such as “high confidence”. Reject a judgement on a locked cell unless the caller replaces the lock in a new scenario. Preserve the baseline. Show the target, realised value, deviation, standard deviation and source. Selection must exclude stress rounds by default in this recipe and record forecast origins, availability dates, scoring data and fitted parameters.

### M4 · P2 · Joint simulation

Proposed call — `plan.simulate(inputs=baseline, innovations=shocks, closure=rule, seed=31, on_failure="retain")`. The shock table has unique keys (draw_id, period, shock), a value and unit. An explicit transmission model maps innovations to preliminary series. Record its version. Realised shocks, imposed paths and endogenous responses have distinct roles. A shared draw ID alone provides no economic dependence.

Return scenario, draw ID, weight, status and diagnostics alongside each result. Preserve failed draws and their probability mass. For paired comparisons use the same shocks. Require an explicit choice before conditioning a statistic on successful solves. Supply verified consistent paths to the fiscal plugin for stochastic debt analysis and to downstream stress clients for bank and FX scenarios. Stress severity, bank exposures and approval stay outside the core solver.

## 5. Acceptance contract

Use unrounded CSV values and absolute tolerance 1e−7 in stated units with zero relative tolerance for this fixture. Compare labels before numbers. Use exact comparisons for statuses, identifiers and selected methods. Production tolerances are configurable and recorded. Early tests isolate the solver from forecast selection by using the frozen input tables.

### Core tests

| ID | Setup and action | Required result |
|---|---|---|
| C01 | Reconcile both expenditure blocks with the documented variances, locks, bounds and smoothness. | Match every cell of both adjustment CSVs. Government purchases and exports stay fixed. All ten expenditure gaps vanish. Existing same-period calls retain their behaviour. |
| C02 | Run the terminal-debt example in C1 with opening debt 100, deficit priors 8 and 8, terminal debt 110. Change debt placeholders and reorder input columns. | Deficits 5 and 5, debt 105 then 110 in every run. Match the independent sum-of-deficits matrix test in the prototype. |
| C03 | Omit 2025 debt but supply 2024. Separately request a product of two adjustable series. | Fail before solve with missing period 2025, series debt and row roll, or nonlinear_row with offending row. No silent carry-forward or linearisation. |
| C04 | Lock both deficits to 8 and terminal debt to 110 with opening 100. | inconsistent_locks cites affected periods and locks. Implied final debt exceeds target by 6. No result presented as solved. |
| C05 | One prior of 100 with variance 4 and one soft observation of 110 with SD 2. Repeat with an upper limit of 103. | First optimum 105, soft residual −5 and standardised residual −2.5. Second optimum 103 with a binding upper limit. The prior stays 100. |
| C06 | Add two free derived variables linked only by their sum. Supply no independent penalty. | Return underdetermined. Report the free block. Never pick a solution using incidental column order. |
| C07 | Reverse both axes of a second draw frame equal to ten times the first. Repeat with duplicate and missing keys. | Labelled inputs align to [1,2,10,20] in draw a or a documented explicit refusal. Reject duplicate and missing labels. Preserve draw IDs through selection, reconciliation and export. |

### Plugin and integration tests

| ID | Setup and action | Required result |
|---|---|---|
| M01 | Feed baseline and stress preliminary frames to M1. | Match every output column in both forecast CSVs. Check nine identities × five periods × two scenarios independently. Verify the first stock transitions from 2025. |
| M02 | Add one unit to solved 2028 debt only and rerun the checks. | Debt-roll residuals [0,0,1,−1,0]. A missing diagnostic cannot pass. |
| M03 | Apply the 3 billion bank cap to both scenarios without substitutes. | Baseline unchanged. Stress unresolved with gaps 3.5683773111 and 1.3141440416. No later shortages in the unchanged-input comparison. No complete financed stress result. |
| M04 | Permit nonbank substitution under stress. | Match [substitution_forecast.csv](../../examples/four-sector-framework/reference/substitution_forecast.csv). All accounts balance. Claims and money fall by 4.8825213527 in 2030. Debt, GDP, reserves and private credit match stress. Repayments are preserved. |
| M05 | Limit extra nonbank financing to 1 per year. Repeat with a hard lock on the substitute. | Remaining gaps 2.5683773111 and 0.3141440416. Hard lock plus substitution fails planning. No expenditure changes. |
| M06 | Refit the forecast recipe. Change a 2024 outcome and inspect the fit at the 2018 origin. Add a stress round to storage. | All six original selections are trend and match selection.csv. The 2018 fit is unchanged. Baseline-only scores ignore the stress round. Reject missing scoring cells or report explicit exclusion and counts. |
| M07 | Apply an investment judgement to a copy of the baseline. Replay the original and revised plans. | Both reproduce their own levels and changes. The original input and result remain unchanged. Adjustment stages sum to final minus initial. Contradictory exact locks fail. |
| M08 | Pass claims in millions against flows in billions without a conversion, or a quarterly opening stock against annual metadata. | Explain the incompatible fields before solving. With explicit valid conversion and matching timing, reproduce the original levels. |
| M09 | Feed zero shocks, then a known export loss, then a deliberately infeasible draw with weight 0.1. | Zero gives baseline. The specified loss gives stress. All successful draws pass nine identities each year. Retain the failed ID and 0.1 failed mass. No unconditional quantiles silently calculated on survivors. |
| M10 | Remove one required plugin capability and inspect the saved plan. | Name the missing capability without executing model code, accessing network data or changing the project. Loading completed tables remains possible when their schema is supported. |

### Verification supplied with this note

The [independent checker](../../examples/four-sector-framework/verify.py) uses Python 3.10+ and the standard library. Run from `examples/four-sector-framework` (`tests/test_four_sector_reference.py` runs it on the reference files).

```bash
python verify.py
python verify.py /path/to/candidate-csvs
```

The second command expects baseline_forecast.csv and stress_forecast.csv with the original year axis and named columns. Include substitution_forecast.csv to verify M04. If it is absent, the checker identifies the substitution calculation as reference arithmetic only. Keep reference files separate from candidate outputs.

To reproduce the original implementation, use a Python 3.12 environment with both packages and dependencies from the pinned tree, plus pytest. Repository access is required for that source. The original run used NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and statsmodels 0.15.0.

```bash
mkdir candidate
cp reference/forecast.py substitution.py candidate/
cp reference/reference_tests.py candidate/test_forecast.py
python candidate/forecast.py
python candidate/substitution.py
python -m pytest -q candidate/test_forecast.py
python verify.py candidate
```

**Observed evidence.** The development snapshot reproduced the two original forecast CSVs byte for byte. The largest absolute identity residual was 2.28 × 10⁻¹³ or less. Four prototype tests passed. One expected failure reproduced the old positional alignment defect. The client note reports an alignment fix on a later branch. Recheck C07 on the integration target and remove the expected-failure marker before relying on it for release validation. The third scenario was generated by explicitly increasing nonbank borrowing and rerunning the existing model. The independent checker verified it against the stock-flow arithmetic. The proposed closure interface, diagnostics and stochastic tests remain implementation work.

## 6. Delivery sequence and ownership

| Order | Deliverable | Dependency and exit condition |
|---|---|---|
| 1 | Plugin M1 and M2, using existing recursive solution and frozen inputs | Target a revision with the required reconciliation features. Pass M01–M05 and M08. No dependency on stochastic paths. |
| 1 in parallel | Core C1 and C2 | Coordinate shared error fields with #22 and result views with #23. Pass C01–C06. Add the terminal-stock case to the plugin after C02 passes. |
| 2 | Plugin M3 and replay | Integrate round selection #26 and capability inspection #21. Pass M06, M07 and M10. Validate unrounded chart and Excel inputs against the same result tables. |
| 3 | Plugin M4 with core joint paths | Verify #20 and #24, then pass C07 and M09. Hand paths to pymetrix-fiscal #25. Add fiscal-year aggregation through #28 only when required. |

Store the plan schema, source and data revisions, vintage, transformations, locks, changes, solver settings, package capabilities, seed and realised shocks with the result. A client chooses the official round, any permitted substitute, policy threshold and spreadsheet layout. A plugin owns reusable economic semantics. Core owns numerical operations and labelled results. The same plan must be usable from a script without a running client.

**Recommended first review decision.** Accept explicit reporting as the default when financing is insufficient. Permit automatic substitution only through a named, bounded choice recorded in a new plan. This gives the first pilot a clear test of economic behaviour before adding broader forecasting automation.
