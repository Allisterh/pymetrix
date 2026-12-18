---
title: Lab 3, guided. A quarterly forecast round
summary: Where are US growth and inflation heading? The 2026Q3 round on FRED data, from the data to the report: a VAR baseline, judgement, revisions since the last round, its scores and the track record
course: Case studies (pymetrix-guide)
level: introductory
stages: [Data, Model, Baseline, Judgement, Revisions, Evaluate, Report]
links: [forecast-workflow, var, bayesian-var, reports, commands/MakeRound]
---

# Lab 3, guided. A quarterly forecast round

## Overview: the forecast workflow

A forecast round is the work a forecasting team does each quarter to produce a forecast, publish it, and later
account for it. Most rounds pass through the same stages, and this case study takes them in order:

1. **Data.** Bring in the latest data and put them in the form the model needs (here, logs). Note the last
   period the data reach: the forecast starts after it. With real data, note also what was revised since the last
   round, and keep the data as they were (the vintage).
2. **Model.** Choose the model, estimate it, and check it: is it stable, and is there dynamics left in its
   residuals?
3. **Baseline.** Forecast with the model alone, with no conditions or adjustments: the unconditional forecast, a
   central path with bands that widen with the horizon.
4. **Judgement.** Add what the model cannot know: an event after the data, a policy already announced, or
   information from other sources. This is done by adjusting the path, or by conditioning the forecast on an
   assumed path for one variable. Forecasters do it because a model sees only its data; the reason is recorded, so
   the published forecast can always be separated from the model's.
5. **Revisions** and scenarios. Set the forecast against alternatives: the last round (what changed, and why?) or
   another assumption (what if?).
6. **Evaluate.** Ask how good the model has been: forecast the past as if in real time (a backtest) and compare it
   with an alternative model on the same forecasts.
7. **Report.** Publish the forecast: fan charts, tables, the judgement and its reasons, and where each number came
   from.

## How the app keeps the record

The forecast is only part of a round. The rest is the record: what was done, with which data, and why.

- **Each step** you run is in the session's history. **File → Export → Script** gives the steps as Python, and a
  saved project runs them again when it is opened.
- **A forecast round** (**Forecast → Make round**) holds the forecast paths and their uncertainty, when the round
  was made, the last period of data it used, its source and notes. Each adjustment is kept with the value before
  it and the reason (**Forecast → Adjust round**).
- **Two rounds** in the session can be set side by side (**Forecast → Revisions to a round**), and a round judged
  against what happened (**Forecast → Score round**). **A forecast store** (**Forecast → Save round**) is a folder
  that keeps every round unchanged, so later rounds can be compared with it (**Forecast → Compare rounds**).
- **A backtest** (**Forecast → Evaluate → Backtest**) gives a model's track record, and **Forecast → Evaluate → Compare backtests** tests
  whether one model's forecasts are better than another's by more than chance.
- **A report** (**File → Export → Report**) puts the round, its judgement and the track record in one document, with
  an appendix of the data, sample and method behind the numbers.

## This scenario

**The question.** Where are US growth and inflation heading over the next two years, and what does judgement add?

**The data.** `us_macro` is FRED's quarterly US data as published by 11 December 2026 (ALFRED's vintage), from
1960Q1 to 2026Q3: real GDP `gdpc1`, the PCE price index `pcepi` and the federal funds rate `fedfunds`, among others.
You make GDP growth `gy` and PCE inflation `pi` (the quarter's change, annualised, % a year) and the policy rate `r`.
The data are revised history: the figures as published by that day, not as they were first published.

**The round.** The data end in 2026Q3, so this is the 2026Q3 round: the forecast starts in 2026Q4 and runs eight
quarters, to 2028Q3. It is conditional on the model and the judgement: not a forecast by any institution.

**The model.** A VAR with two lags in `gy`, `pi` and `r`, estimated on 1985Q1-2019Q4: after the Volcker
disinflation, before the pandemic, whose quarters (growth of -33% and +30% annualised) would dominate a model this
size. Each variable depends on the last two quarters of all three, so the model needs no view of what drives what,
and its forecasts of the three hang together. (A larger VAR in the logs of GDP, consumption and investment with
inflation and the rate forecasts the rate below zero by 2028: small is better here.)

**The judgement.** An illustration, not a real event: suppose a harsh winter in January and February 2027 takes 1
point off annualised growth in 2027Q1, half of it made up in 2027Q2, of the order estimated for the winter of 2014
(Bloesch and Gourio 2015). Data to 2026Q3 cannot show it. Only growth's path changes: inflation and the rate keep the
model's.

**The comparisons.** The 2026Q3 round against the round four quarters earlier, rebuilt from the data to 2025Q3: what
was revised, and why? How did that round do against the four quarters since? Then the VAR against a Bayesian VAR (a
Minnesota prior) in a backtest of 2010-2019, four quarters ahead: which forecasts growth better, and is the
difference more than chance?

**By the end** you should be able to explain what the baseline's bands include, what the judgement changed and how
it is recorded, what drove the revisions since the last round, how far to trust the VAR's forecasts, and where each
number in the report came from.

## Using the guide

Start from an empty project (**File → New session**). Each step opens its dialog filled in (**Open…**): look at
the settings, change them if you like, and press OK. **Show me** runs the step as written. A step ticks itself
when its result is there; **Undo** takes the tick back and **Redo** gives it again. Everything you run is an
ordinary step: the History, **File → Export → Script** and the saved project keep it.

Each step says why it is done and what to look for in its result. The strip above the step shows where it is in
the workflow. The `forecast_round` demo project (**File → Examples → Open demo project…**) is the 2026Q3 round as step 10
leaves it, with the revisions and the previous round's scores made without a store (**Forecast → Revisions to a
round**, **Forecast → Score round**), the logs `ly`, `lc` and `li`, and a chart titled with the question, if you want
to look ahead.

---

First, the data: load the example dataset `us_macro` (**File → Examples → Load example data**).

```pymetrix-step
title: Load the US data
stage: Data
command: LoadExample
settings: {dataset: us_macro, name: data}
check: object data is Dataset
why: Every forecast starts from the data as they are now; their last period sets where the forecast begins.
look: Nine series, quarterly from 1960Q1 to 2026Q3, each with its FRED code and vintage in Variables: 2026Q3 is the last period of data, so the forecast will start in 2026Q4.
```

The VAR is in growth rates. Add GDP growth, `gy = 400*dlog(gdpc1)`, with **Data → Calculate series**.

```pymetrix-step
title: GDP growth
stage: Data
command: GenerateSeries
settings: {series: gy, formula: "400*dlog(gdpc1)"}
check: series gy in data
why: 400 times the change in the log is the quarter's growth at an annual rate, in per cent: the way US GDP growth is reported.
look: gy is in data. Look at 2020: -33% and +30%, the pandemic's quarters, which is why the model is estimated before them.
```

The same for inflation...

```pymetrix-step
title: PCE inflation
stage: Data
command: GenerateSeries
settings: {series: pi, formula: "400*dlog(pcepi)"}
check: series pi in data
why: The PCE price index is the one the Federal Reserve's 2% goal refers to.
look: pi is in data: 4.1% and 4.9% in 2026Q1 and Q2, then 2.1% in 2026Q3.
```

... and the policy rate.

```pymetrix-step
title: The policy rate
stage: Data
command: GenerateSeries
settings: {series: r, formula: fedfunds}
check: series r in data
why: The third of the model's variables: the federal funds rate, the quarter's average.
look: r is in data: 3.67% in 2026Q3, after the cuts since 2024.
```

Estimate a VAR in `gy`, `pi` and `r` with 2 lags on 1985Q1-2019Q4 (**Estimate → VARs and local projections → VAR**;
the **Start** and **End** fields).

```pymetrix-step
title: Estimate the VAR
stage: Model
command: FitVAR
settings: {variables: "gy, pi, r", lags: "2", start: 1985Q1, end: 2019Q4, name: var}
check: object var is FittedVAR
why: This is the model behind the baseline, so check it before forecasting with it.
look: The Summary (140 quarters, 1985Q1 to 2019Q4); the Roots tab (all inside the unit circle, the largest 0.95, so the VAR is stable); and the Residual correlogram (1 of 108 correlations outside the 95 per cent band, so little dynamics is left).
```

Forecast two years past the data, 2026Q4 to 2028Q3 (**Forecast → Forecast**).

```pymetrix-step
title: Forecast 2026Q4-2028Q3
stage: Baseline
command: Forecast
settings: {fit: var, start: 2026Q4, end: 2028Q3, name: fc}
check: object fc is Dataset
why: The baseline: the model's own forecast, before any judgement, with its uncertainty. The model was estimated to 2019Q4, but its forecast starts from the latest data: the lags are the quarters before 2026Q4.
look: For each variable the path (gy), its standard error (gy_se) and a 95 per cent interval: growth 2.5% in 2026Q4, give or take 4 points. A least-squares VAR's intervals allow for the shocks only, not for uncertainty about its coefficients, so they are too narrow.
```

Make the forecast the "2026Q3 round" (**Forecast → Make round**). A round records when it was made, the last
period of data it used, and its source.

```pymetrix-step
title: Make the 2026Q3 round
stage: Baseline
command: MakeRound
settings: {forecast: fc, round_name: "2026Q3 round", name: forecast_round}
check: object forecast_round is ForecastRound
why: A round turns a forecast into a record that can be adjusted, stored, compared with later rounds and published.
look: The Paths table ("data to 2026Q3") and the Graph tab: a fan chart of each variable after its recent history, with 30, 60 and 90 per cent bands.
```

Suppose a harsh winter in early 2027. Lower `gy` by 1.0 in 2027Q1 and raise it by 0.5 in 2027Q2 with
**Forecast → Adjust round**, giving the reason and its source.

```pymetrix-step
title: Add the judgement
stage: Judgement
command: AdjustRound
settings: {round: forecast_round, variable: gy, changes: "2027Q1=-1.0, 2027Q2=0.5", reason: "Illustrative, not a real event: a harsh winter in January-February 2027. Source: an assumption, of the order estimated for the winter of 2014 (Bloesch and Gourio 2015)"}
check: step AdjustRound ran on forecast_round
why: The model has only the data to 2026Q3 and cannot know about the winter; the judgement adds it, and its reason and source become part of the round's record. Writing "illustrative" in the reason keeps a reader from taking an assumption for news.
look: The round's Judgement tab: for each period, the value before and after, the change and the reason. In the Graph tab, growth dips to 2.0% in 2027Q1 and rises to 3.25% in 2027Q2, moving the fan with it, by much less than the fan's width; inflation and the rate are unchanged.
```

What has changed since the last round? The round four quarters earlier used the data to 2025Q3. Rebuild it: the same
VAR (its sample ends in 2019Q4, so its coefficients are the same) forecasting from 2025Q4...

```pymetrix-step
title: The previous forecast
stage: Revisions
command: Forecast
settings: {fit: var, start: 2025Q4, end: 2027Q3, name: fc_previous}
check: object fc_previous is Dataset
why: To compare with the last round, rebuild it as it was: the same model on the data it had, which end in 2025Q3.
look: The forecast starts in 2025Q4; its values for 2025Q4 to 2026Q3 are forecasts of quarters the 2026Q3 round already has as data. These are today's figures for 2025, not those published then: a rebuilt round, not the one that could have been made in 2025.
```

... and its round.

```pymetrix-step
title: Make the previous round
stage: Revisions
command: MakeRound
settings: {forecast: fc_previous, round_name: "2025Q3 round", name: previous_round}
check: object previous_round is ForecastRound
why: As a round it can be compared with the 2026Q3 round and scored against what happened since.
look: The Paths table says "data to 2025Q3"; the 2026Q3 round's says 2026Q3.
```

A forecast store is a folder that keeps every round. Save the previous round in it (**Forecast → Save round**; the
folder `forecasts` is next to your project)...

```pymetrix-step
title: Save the previous round
stage: Revisions
command: SaveRound
settings: {round: previous_round, folder: forecasts, overwrite: true}
check: step SaveRound ran on previous_round
why: The store keeps each round as it was, so comparisons and later evaluation use the forecast that was made, not a rebuilt one.
look: A folder forecasts next to the project, with the round's paths and its record: when it was made, the data it used, its notes and judgement.
```

... and the 2026Q3 round.

```pymetrix-step
title: Save the 2026Q3 round
stage: Revisions
command: SaveRound
settings: {round: forecast_round, folder: forecasts, overwrite: true}
check: step SaveRound ran on forecast_round
why: Both rounds must be in the store to be compared; the 2026Q3 round goes in with its judgement.
look: Overwrite is ticked so that the guide can be run again; in a real store a different round under an existing name is refused, as overwriting loses the earlier record.
```

Compare the two rounds (**Forecast → Compare rounds**). Growth and the rate are lower than in the previous round in
2026Q4. Is that the new data, the judgement, or both?

```pymetrix-step
title: Compare the rounds
stage: Revisions
command: CompareRounds
settings: {old: "2025Q3 round", new: "2026Q3 round", folder: forecasts, name: revisions}
check: object revisions exists
why: Every revision needs an explanation: new data, judgement, or a changed model.
look: For each quarter both rounds have, both paths and the revision (2026Q3 less 2025Q3): growth -0.3 in 2026Q4, -0.7 in 2027Q1 and +0.5 in 2027Q2; the rate 0.2 to 0.4 lower. The notes say what changed: the data, the forecast's periods and the judgement, with its reason. The judgement moved only 2027Q1 and Q2: compare those quarters' revisions with the rest.
```

How did the previous round do against the four quarters that came in since? **Forecast → Score round** (in
pymetrix releases after 0.1.0a27) sets each of its forecasts against the outturn: growth's RMSE is 1.73 points (3.26%
forecast for 2025Q4, 0.21% outturn), inflation was under-predicted by 1.1 points on average (4.1% and 4.9% in 2026Q1
and Q2), and the funds rate over-predicted by about half a point. Four quarters are a record, not a test: for a
track record, backtest the model.

How good has the VAR been over many quarters? A backtest re-estimates the model at every forecast origin from 2010 to
2018 and forecasts four quarters ahead (**Forecast → Evaluate → Backtest**), so every forecast is of a quarter before 2020.

```pymetrix-step
title: Backtest the VAR
stage: Evaluate
command: RunBacktest
settings: {fit: var, start: 2010Q1, end: 2018Q4, horizon: 4, name: bt_var}
check: object bt_var is Backtest
why: A forecast is worth as much as the model's track record; the backtest forecasts each quarter from the data before it, as if in real time.
look: The Accuracy tab: RMSE, MAE and mean error by variable and horizon (growth's RMSE about 1.7 points at every horizon: the VAR adds little beyond the mean). The data are today's: real-time data, as published at each origin, would flatter the model less.
```

Would a Bayesian VAR have done better? Estimate one: tick **Bayesian** in the VAR dialog (a Minnesota prior,
tightness 0.2, own mean 0 as the series are growth rates and a rate). Fewer posterior draws than the default keep the
backtest quick.

```pymetrix-step
title: Estimate a Bayesian VAR
stage: Evaluate
command: FitVAR
settings: {variables: "gy, pi, r", lags: "2", start: 1985Q1, end: 2019Q4, bayesian: true, tightness: 0.2, own_mean: 0.0, draws: 500, name: bvar}
check: object bvar is FittedBVAR
why: The alternative: the Minnesota prior pulls each equation towards white noise around its mean, which often forecasts better than an unrestricted VAR with many coefficients.
look: Compare its coefficients with the VAR's: the prior pulls them towards zero, the second lags and the other variables' most.
```

Backtest it in the same way.

```pymetrix-step
title: Backtest the Bayesian VAR
stage: Evaluate
command: RunBacktest
settings: {fit: bvar, start: 2010Q1, end: 2018Q4, horizon: 4, name: bt_bvar}
check: object bt_bvar is Backtest
why: The same origins and horizon as the VAR's backtest, so the two models forecast the same quarters.
look: Its Accuracy tab next to the VAR's: which has the smaller RMSE for gy four quarters ahead?
```

Which forecasts growth better four quarters ahead, and is the difference more than chance? The Diebold-Mariano
test (**Forecast → Evaluate → Compare backtests**) asks.

```pymetrix-step
title: Compare the backtests
stage: Evaluate
command: CompareBacktests
settings: {first: bt_var, second: bt_bvar, variable: gy, horizon: 4, name: dm}
check: object dm exists
why: A smaller RMSE over 36 origins may be luck; the test asks whether the difference in squared errors is more than chance, allowing for overlapping four-quarter forecasts.
look: The statistic and its p-value: a positive statistic favours the second backtest (the Bayesian VAR). With 36 origins the test has limited power (p about 0.15), and failing to reject does not show that the two are equally good.
```

Export the round, the revisions and the VAR's track record with the `forecast_round` template in the
`policy` theme (**File → Export → Report**; Markdown, HTML, Word or Excel).

```pymetrix-step
title: Export the report
stage: Report
command: ExportReport
settings: {objects: "forecast_round, revisions, bt_var", path: lab3_report.html, title: "US outlook: the 2026Q3 round", template: forecast_round, theme: policy}
check: step ExportReport ran on forecast_round
why: The round is published with its judgement, the revisions and the model's track record, so a reader can see what is the model's and what is judgement.
look: Open lab3_report.html: the fan chart, the paths, the judgement with its reason and source, the revisions, the track record, and the appendix of where the numbers come from (method, sample, data vintages, pymetrix version). Could a colleague reproduce them?
```

You have made a forecast round from start to finish: the data as growth rates, a VAR checked before use, a baseline
with its uncertainty, judgement recorded with its reason and source, the revisions since the last round explained,
that round scored against what happened, the model's track record against an alternative, and a report that says
where each number came from.

**File → Export → Script** gives every step you ran as Python: compare it with the notebook. Save the project, close
it and open it again: the steps run again and the round is unchanged.

**Where to go next**

- The lab notebook (`examples/course/03_forecast_round.ipynb`) does the same in code, keeps the rounds in a forecast
  store (**Forecast → Save round**, **Forecast → Compare rounds**), and goes further: a policy scenario (the funds
  rate held at 3%) stored as a round, so it reads as a revision to the baseline.
- The `gdp_nowcast` demo project: a nowcast of US GDP growth from monthly data as published each day.
- The forecasting course pack (`examples/forecasting`): F2 on comparing forecasts (Diebold-Mariano and, for nested
  models, Clark-West), F3 on combining them, F4 on density forecasts (are the fan's bands right?) and F6 on breaks.
- Related dialogs: **Forecast → Conditional forecast** (judgement as an assumed path for one variable, with the
  others following), **Forecast → Evaluate → Combine forecasts** and **Forecast → Evaluate → Compare many forecasts**.
- The help page "The forecast workflow", and the `forecast_round` demo project (**File → Examples → Open demo project…**).
