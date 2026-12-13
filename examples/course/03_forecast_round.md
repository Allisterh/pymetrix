---
title: Lab 3. A quarterly forecast round
course: Example course (pymetrix)
links: [forecast-workflow, var, bayesian-var, reports, commands/MakeRound]
---

# Lab 3. A quarterly forecast round

Where are US growth and inflation heading over the next two years, and what does judgement add? A forecasting
team's quarter on US data, in the app or in the [lab notebook](03_forecast_round.ipynb). With the
`pymetrix-guide` plugin, **View → Guide** takes you through it step by step ("Lab 3, guided"). The
`forecast_round` demo project (**File → Open demo project…**) is the round as step 5 leaves it.

1. **Load** the US data (`us_macro`: FRED's series as published by 11 December 2026, quarterly to 2026Q3) and add,
   with **Data → Calculate series (fixed values)**, GDP growth `gy = 400*dlog(gdpc1)`, PCE inflation
   `pi = 400*dlog(pcepi)` and the policy rate `r = fedfunds` (both growth rates annualised, in % a year).
2. **Forecast**: estimate a VAR in `gy, pi, r` with 2 lags on 1985Q1-2019Q4 (**Estimate → VARs and local
   projections → VAR**; the **Start** and **End** fields), forecast 2026Q4-2028Q3 (**Forecast → Forecast**), and make
   it the "2026Q3 round" (**Forecast → Make round**). Why stop the estimation before 2020?
3. **Judgement**: suppose (an illustration, not a real event) a harsh winter in early 2027 takes 1 point off
   annualised growth in 2027Q1, half made up in 2027Q2. Adjust `gy` by -1.0 in 2027Q1 and +0.5 in 2027Q2 with
   **Forecast → Adjust round**, giving the reason and its source. Look at the round's Judgement tab.
4. **Revisions**: make the previous round, from the data to 2025Q3 (forecast 2025Q4-2027Q3 with the same VAR), and
   compare the two (**Forecast → Revisions to a round**, or save both with **Forecast → Save round** and use
   **Forecast → Compare rounds**). What drove the revisions: the data or the judgement?
5. **Track record**: score the previous round against the four quarters that came in since (**Forecast → Score
   round**). Then backtest the VAR from 2010Q1 to 2019Q4, four quarters ahead (**Forecast → Backtest**), and a
   Bayesian VAR (tick **Bayesian** in the VAR dialog, own mean 0 for these stationary series). Which forecasts growth
   better, and is the difference significant?
6. **Report**: **File → Export → Report** with the round, the revisions, the scores and the backtest, as Word, Excel,
   HTML or Markdown; choose the `forecast_round` template and the `policy` theme for the standard layout. Read the
   appendix: where did each number come from?
7. **Save** the project, close it, open it again and check the round is unchanged. **File → Export → Script**
   gives every step as Python.
8. **Nowcast**: the `gdp_nowcast` demo project (**File → Open demo project…**) nowcasts US GDP growth from monthly
   indicators on the data as published each day. Compare its approach with the VAR's: which uses more information
   about the quarter in progress?

The data are revised history (the vintage of 11 December 2026): the previous round is rebuilt from them, not the
round that could have been made in December 2025, and it is scored against revised figures, not first releases. The
forecasts are conditional on the model and the judgement: not a forecast by any institution.
