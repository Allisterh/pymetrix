---
summary: make a baseline forecast round, adjust it with judgement and a reason, add a scenario, keep the rounds in a store, compare them and write the report.
audience: forecasters in an institution
order: 5
---

# Run a forecast round: baseline, judgement, scenarios, report

Turn a model's forecast into a forecast round: a record of the paths, when they were made, the last period of data
used, notes, and every judgemental change with its reason. Add a scenario as a round of its own, keep both in a
forecast store so later rounds can be compared with them and judged against what happened, and write the round's
report.

## Before you start

- A model that forecasts. This page uses the VAR of [Estimate a VAR, then impulse responses and a
  forecast](estimate-a-var.md), with one lag: output growth `dly` and investment growth `dli`, per cent a quarter,
  from the example `sample_macro` (data to 2024Q4).
- The round's name, the same in every place it is kept: here "2025Q1 baseline".
- The judgement to add, with its reason, and the scenario: here a strike that takes 0.3 points off output growth in
  2025Q1 and 0.1 in 2025Q2, and a scenario in which investment falls 2 per cent a quarter through 2025.
- A folder for the store. Every round goes in it, and stays as saved.

## In the app

1. File → Examples → Load example data…, with Example dataset: sample_macro and Save as: data. Data → Calculate series…, with
   Data: data, New series name: dly and Formula: `100*dlog(y)`; again with New series name: dli and Formula:
   `100*dlog(i)`.
2. Estimate → VARs and local projections → VAR…, with Series: dly, dli, Lags: 1 and Save as: var. Forecast →
   Forecast…, with Estimated model: var, Forecast start: 2025Q1, Forecast end: 2026Q4 and Save as: fc.
3. Forecast → Make round…, with Forecast or solution: fc, Round name: 2025Q1 baseline, Notes: VAR(1) in output and
   investment growth, and Save as: baseline. Data used for this forecast starts on the data fc was made from, and the
   preview's Last observed row is the round's cutoff. The round's window shows Paths, Graph (a fan chart) and
   Judgement.
4. The scenario: Forecast → Conditional forecast…, with Estimated VAR: var, Forecast start: 2025Q1, Forecast end:
   2026Q4, Conditions: dli[2025Q1:2025Q4]=-2 and Save as: weak. Then Forecast → Make round…, with Forecast or
   solution: weak, Round name: 2025Q1 weak investment and Save as: scenario. Compare it with the baseline like for
   like, before any judgement: both are the VAR's paths from the same data, so the difference is the scenario's
   effect alone. Output growth in 2025Q1 is 0.63 in the baseline's Paths and -0.79 in the scenario's: weak
   investment takes 1.42 points off.
5. The judgement: Forecast → Adjust round…, with Round: baseline, Variable: dly, Changes by period: 2025Q1=-0.3,
   2025Q2=-0.1, Reason: a strike in January, and Adjust by: Add to the path. The Judgement view lists each change
   with the value before and after. The strike is a fact about the quarter, not about investment, so it belongs in
   the scenario too: Forecast → Adjust round… again, with Round: scenario and the same changes and reason. The
   scenario is now built on the published baseline, and its 2025Q1 is -1.09.
6. Forecast → Save round…, with Round: baseline and Store folder: forecasts; again with Round: scenario.
7. Forecast → Compare rounds…, with Round store: forecasts, Earlier round: 2025Q1 baseline, Later round: 2025Q1 weak
   investment and Save as: revisions: both paths of each variable, and the difference, period by period. The round
   lists offer the rounds saved in the store, each with when it was made and its last observed period; on a saved
   round, Next → Compare with a saved round… opens the dialog with its store and the round filled in. dly's revision
   in 2025Q1 is -1.42, the scenario's effect of step 4: the judgement is in both rounds.
8. File → Export → Report…, with Results: baseline, scenario, Write to: round.html, Report title: Forecast round 2025Q1
   and Views: forecast_round (fan charts, paths, judgement). Word (`.docx`) and Excel (`.xlsx`) work the same way.

## In code

```python
from pymetrix import VAR, Dataset, ForecastRound, ForecastStore, Report

data = Dataset.example("sample_macro").derive(dly="100*dlog(y)", dli="100*dlog(i)")
var = VAR(["dly", "dli"], lags=1).fit(data)
fc = var.forecast(data, ("2025Q1", "2026Q4"))
baseline = ForecastRound.from_forecast("2025Q1 baseline", fc, data=data, notes="VAR(1) in output and investment growth")
weak = var.conditional_forecast(data, ("2025Q1", "2026Q4"),
                                {"dli": {"2025Q1": -2.0, "2025Q2": -2.0, "2025Q3": -2.0, "2025Q4": -2.0}})
scenario = ForecastRound.from_forecast("2025Q1 weak investment", weak, data=data)
scenario.to_frame()["dly"].iloc[0]                    # -0.79: output growth, given investment's fall
effect = scenario.to_frame()["dly"] - baseline.to_frame()["dly"]   # like for like: -1.42 in 2025Q1
```

The judgement, applied to the published baseline and to the scenario built on it:

```python
strike = {"2025Q1": -0.3, "2025Q2": -0.1}
baseline = baseline.adjust("dly", strike, "a strike in January")
baseline.to_frame()["dly"].iloc[0]                    # 0.33: the model's 0.63, less 0.3
baseline.judgement()                                  # each change: before, after, reason
scenario = scenario.adjust("dly", strike, "a strike in January")
scenario.to_frame()["dly"].iloc[0]                    # -1.09: the scenario's -0.79, less 0.3
```

The store and the report:

```python
store = ForecastStore("forecasts")
store.save(baseline)
store.save(scenario)
revisions = store.compare("2025Q1 baseline", "2025Q1 weak investment")   # dly revision -1.42 in 2025Q1
changed = store.changes("2025Q1 baseline", "2025Q1 weak investment")     # what else differs: conditions, notes...
report = Report.from_template("forecast_round", {"baseline": baseline, "scenario": scenario},
                              title="Forecast round 2025Q1")
report.save("round.html")
```

## Check the result

- The baseline's last period of data: 2024Q4 (`baseline.data_end`). A round made from data that ends earlier than
  you think is the commonest mistake in a round.
- The scenario's conditions hold: `dli` is -2 in every quarter of 2025; from 2026 the VAR's dynamics take over
  (1.72 in 2026Q1). Output growth is -0.79 in 2025Q1: the VAR's most likely path of the other shocks given the conditions
  (Waggoner and Zha), so it does not depend on the ordering of the variables.
- The like-for-like comparison: in 2025Q1 the scenario's -0.79 less the baseline's 0.63, -1.42, before any judgement.
- The Judgement view: two rows, dly in 2025Q1 from 0.63 to 0.33 and in 2025Q2 from 0.92 to 0.82, each with the
  reason. The paths before judgement are kept (`baseline.base`), so the judgement's effect can be measured later.
  The scenario's view has the same two changes, from -0.79 to -1.09 in 2025Q1.
- The fan chart: judgement recentres the fan chart on the adjusted path. Its width still comes from the model's
  forecast standard errors: in 2025Q1 both edges of the 90% band move down by 0.3, and the band is as wide as before.
- The store folder has a Parquet file of each round's paths and a JSON record of its notes, data end and judgement:
  `2025Q1_baseline.parquet` and `.json`, and the same for the scenario.
- The revisions table: dly's revision in 2025Q1 is -1.42, the scenario's -1.09 less the baseline's 0.33, the same
  as before the judgement.

## Pitfalls

- **Compare a scenario with the baseline it was made from.** A scenario made from the model does not carry the
  baseline's judgement. Compared with the adjusted baseline as it is, the weak-investment round shows -1.12 in
  2025Q1 (-0.79 less 0.33): the scenario's -1.42 and the strike's +0.3 together. Compare the model's paths first, then
  apply the judgement to both rounds, as here, or compare with the baseline before judgement (`baseline.base`).
- **A saved round is not changed.** Saving a different round under a name the store has is refused unless Overwrite
  is ticked, which loses the earlier record. Give a new round a new name.
- **Adjust by: Set the path replaces values.** Add to the path (the default) adds the changes; Set replaces the
  path in those periods, whatever the model said.
- **The intervals are the model's.** Judgement recentres the fan chart on the adjusted path. Its width still comes
  from the model's forecast standard errors, so the judgement adds no uncertainty of its own; a scenario's intervals
  are conditional on the conditions holding exactly.
- **A simulated or bounded forecast keeps its own bands.** A round from a forecast with ranges, a Bayesian VAR or a
  bootstrap keeps the forecast's quantiles (`rate_lo90`, `rate_hi90`), and its fan draws them at that coverage: a
  rate held between 2.10 and 2.25 has a 90% band inside the range. Ask for another coverage and that band is a normal
  approximation, named in the chart's footnote and cut at the range. Rounds saved before pymetrix 0.1.0a26 have
  normal bands, and say so.
- **Judgement on a conditioned value overrides the condition.** Adjusting a value the forecast was conditioned on
  (a rate fixed at 2.2, adjusted by +0.5) issues 2.7 but does not recondition the model: the Conditions view says its
  conditions are the model forecast's before judgement and marks the cell overridden, with the zero standard error
  it kept from the condition. To condition on 2.7, rerun the conditional forecast.
- **Rounds are compared by name in the store.** Compare rounds… reads the store folder, not the session: save both
  rounds first. Its round lists are the store's; a name can still be typed for a store not reachable from here.
- **A forecast starts on its model's data.** Next → Forecast… on a fit, and Forecast → Forecast… once a model is
  chosen, fill Data in with the dataset the model was estimated on, said beside Estimated model ("Estimated on:
  data"). Choosing another dataset is allowed, and said under Data and in the forecast's window ("Forecast uses
  revised; model estimated on data"). When nothing records where the model was estimated and several datasets have
  its series, Data starts empty and OK waits for a choice.

## See also

- [The forecast workflow](pymetrix:topic/forecast-workflow), in the help.
- [Check a forecast's record (backtest)](check-a-forecasts-record.md): how the model forecast in the past.
- [Make a report](make-a-report.md): the report outline, built as you go.
- [The user guide's Forecast rounds and backtests](../../../docs/guide.md#forecast-rounds-and-backtests) and
  [Conditional forecasts](../../../docs/guide.md#conditional-forecasts): the store's accuracy table, fan charts and
  structural scenarios.
