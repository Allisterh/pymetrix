# Macroeconomic frameworks: building, closing and checking them

> **Status (21 December 2026).** Draft for the owner's review. Companion to `client-integration.md`: that note is
> what a client application needs to consume pymetrix; this one is what pymetrix and pymetrix-macro need to build a
> macroeconomic framework. Drawn from the owner's four-sector example (a synthetic small open economy, original code
> and data, December 2026). Nothing here is built yet beyond what is marked *exists*.

## What the example did

A five-year annual projection with four sectors: real (expenditure GDP), fiscal (revenue, deficit, financing,
debt), external (current account, reserves) and monetary (bank claims on government, broad money). Synthetic history
2006–2025; billions of local currency; flows by calendar year, stocks at year-end; one deflator.

1. **Preliminary forecasts.** Six series were forecast by whichever of Theta and an eight-year trend won a small
   rolling backtest (five origins, horizons one to three); the rest grew at fixed rates.
2. **A stress scenario.** Export receipts fell by 10, 7, 4, 2 and 0 per cent, with pass-through to imports,
   consumption, investment and GDP set by judgement before balancing.
3. **The real sector was balanced.** `reconcile` made GDP equal its expenditure components, with government purchases
   and exports fixed, judgement variances for the rest, non-negativity, and a smoothness penalty on consumption.
4. **The other sectors were solved recursively.** An eight-equation `ModelSource` model rolled debt, reserves and bank
   claims forward from observed opening stocks with `Model.solve`.
5. **Nine accounting checks per year were written by hand** and held to 2e-13.

Its main finding: banks finance 0.69 billion of the 2026 deficit in the baseline and 6.57 billion under stress. The
model lets bank financing absorb whatever is left, without limit. If banks can lend only 3 billion, the stress case has
a 3.57 billion financing gap, and an institutional system should report that gap before anyone decides whether to cut
spending, borrow elsewhere or relax the limit.

## What already exists, and where

| Used by the example | Where it is |
|---|---|
| `ModelSource`, `Model.solve` (equations, lags, recursive solution from opening stocks) | *exists* on main (pymetrix-macro and core) |
| `reconcile(..., method="weighted", fixed=...)` | *exists* on main |
| `Constraints`, reconcile's `bounds=` and `smoothness=`, `Constraints.from_matrix` | on the disaggregation PRs #16–#18, **not on main** and not in a31 |
| `Paths` (joint draws) | PR #17; its label-alignment bug (#20) is fixed there |
| `Theta`, backtests, `ForecastStore` | *exists* on main |

The example ran on the research branch (591cf57), which includes those PRs. So everything below depends on the
disaggregation PRs reaching main first, which the owner has kept out of a31. Sequencing them is the first decision
for this stream.

## What it had to do by hand

Each is a gap the example worked around. Names of new APIs are proposals.

### F1. Intertemporal constraints (core, P1)

`Constraints.from_identities` refuses a lag: `debt = debt[-1] + deficit` gives "an identity links values of the same
period". The example's test had to eliminate the stocks by hand (summing deficits into a terminal-debt row) and pass
the result to `Constraints.from_matrix`.

*Proposal:* identities may use lags of the series being reconciled, with the opening values supplied
(`opening={"debt": 100}` or the observed history before the span), compiled to linear rows over the span. A missing
opening value is refused by name. Targets on stocks (a terminal debt) are labelled rows.

*Acceptance:* opening debt 100, preferred deficits 8 and 8 with equal variance, terminal debt 110 and no penalty on
debt itself give deficits 5 and 5 and debt 105 and 110, matching the example's matrix test.

### F2. One framework plan instead of two stages (pymetrix-macro, P1)

The example reconciled the expenditure block, then solved the other sectors recursively, by hand, in two calls.
Nothing says which equations are balanced jointly, which are solved in sequence, and what is held fixed.

*Proposal:* a framework plan (`AccountsPlan`, say) compiled from a `ModelSource`: the linear equations eligible for
reconciliation become constraint rows (same-period and, with F1, intertemporal); the rest are solved recursively in
order. Each variable declares its sector, units, sign, stock or flow (R10 in `client-integration.md`), and whether it
may adjust. The plan is inspectable before it runs (client-integration R5, issue #22's `model.plan`).

*Acceptance:* reproduces both scenarios' CSVs from the example to rounding.

### F3. Explicit closure and financing gaps (pymetrix-macro, P1)

The example closes the budget by letting bank financing take whatever is left. A real framework has limits.

*Proposal:* a variable may be declared as closing an identity within limits (bank financing up to 3); what the limit
leaves uncovered goes to a named gap variable, never to an unapproved residual. The solution reports each gap by
period, with the identity it closes and the variables involved (client-integration R11). The client decides what
may adjust; pymetrix reports what did.

*Acceptance:* with a bank limit of 3 and all other financing fixed, the 2026 stress case reports a gap of 3.57 in the
budget's financing identity, names bank claims and the budget as affected, and leaves the inputs unchanged.

### F4. Machine-readable conflicts and adjustment attribution (core, P1)

The example's tests show contradictory locks raise a `SpecificationError` with a message. A framework needs to know
which row, period and locked series conflict, and, for a solution that succeeds, how much each variable was moved and
why.

*Proposal:* reconciliation and model solutions return a closure report (client-integration R3, R11): fixed series,
adjusted series and their adjustments in their own units and in standard deviations, binding bounds and limits,
remaining discrepancies, and any expert assumption the solution changed. Contradictory locks return period, row,
locked series and residual. The original forecast is kept beside the solution.

*Acceptance:* the example's contradictory-lock test returns those four items; a soft target returns its achieved
deviation in units and standard deviations.

### F5. Forecast rules and expert judgement (pymetrix-macro, P1)

The example chose models by a backtest, grew other series at fixed rates, and applied stress pass-through by
judgement, all in plain Python. None of it is recorded as a rule with a reason.

*Proposal:* a forecast recipe built from core pieces (backtests, `ForecastStore`, assumptions, judgement overrides):
each fixed path carries a reason and a source; each value is marked by stage (initial forecast, policy edit,
reconciliation adjustment, solved value); replacing one assumption marks what depends on it as stale (the session already
tracks which steps use which results). Model selection replays from a cutoff with no future data.

*Acceptance:* replay the example's model selection from its cutoff; change the export path and see exactly the
dependent outputs marked stale; read each 2026 value's stage and source.

### F6. Stock-flow consistency checks generated, not hand-written (pymetrix-macro, P1)

The example's nine checks per year were written out by hand, and a test confirms a one-unit debt error is caught.

*Proposal:* every identity in the plan is a check, run on any result (history, baseline, a stress case, each draw),
reporting residuals by identity and period. With stock and flow metadata (R10), also check that each stock moves by
its flows, that a stock is not summed over a year, and that current and constant prices are not added.

*Acceptance:* the generated checks equal the example's nine; the deliberate one-unit debt error shows as +1 then −1 in
the debt identity, as the example's test expects.

### F7. Stochastic framework simulation (pymetrix-macro, P2)

*Proposal:* the same plan and closure rules applied to each draw of joint paths (issue #24), with failed draws
flagged by ID, the checks run per successful draw, and the failed share reported before any tail statistic.

*Acceptance:* zero shocks reproduce the baseline; a failed draw keeps its ID; all identities hold in every successful
draw.

## Principles

- **One engine.** Reuse the existing solver, bounds, smoothing, soft constraints and pymetrix-macro's equation parser.
  The example confirms a second forecasting engine is unnecessary.
- **Nothing silent.** No unapproved residual, no unlimited closing variable unless declared, no conflict reported only
  as text.
- **The client keeps policy.** Country mappings, which adjustments are permitted, forecast approval, spreadsheet
  layouts and permissions for AI tools stay in the client application.
- **The four-sector example is the reference.** With the owner's agreement, its code and synthetic data join the
  repository as a reference example and a test, so each step above is checked against it.

## Order

| Step | What | Depends on |
|---|---|---|
| 0 | land the disaggregation PRs #16–#18 (after a31), with #20 fixed | owner's decision on their timing |
| 1 | the four-sector example in the repository as a reference test (current behaviour, two stages) | 0 |
| 2 | F1 intertemporal constraints; F4 conflict and adjustment reports | 0 |
| 3 | F2 framework plan; F6 generated checks | 2 |
| 4 | F3 closure limits and financing gaps; F5 forecast rules and judgement | 3 |
| 5 | F7 stochastic simulation | 4, issue #24 |

This is the "macroeconomic frameworks" column of the phased plan in `client-integration.md`.

## Questions for the owner

1. **The disaggregation PRs.** Land #16–#18 soon after a31, so this stream can start? They carry `Constraints`,
   bounds and smoothing, and `Paths`.
2. **The example in the repository.** May its code and synthetic data join the repository as a reference example
   and test (without the spreadsheet builder, which needs an outside tool)?
3. **Gap variables.** Should a financing gap be an ordinary series in the result (so charts and checks see it) or a
   separate report beside the solution? Recommended: a series flagged as a gap, so no chart or check can leave it out.
