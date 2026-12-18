---
summary: estimate potential output and its growth with the multivariate filter on annual data, give them to the quarterly projection model's filter as soft tunes, read what moved the output gap, forecast from the filtered state and keep the forecast as a round in a store.
audience: central bank and IMF forecasters (FPAS), IRIS/QPM users
order: 24
plugin: pymetrix-macro
---

# Take a multivariate filter's potential output into a QPM forecast round

A forecasting round starts from a view of potential output. Estimate it with the multivariate filter of Blagrave et
al. (2015) on annual data, carry its potential growth into the quarterly projection model's Kalman filter as
judgement with its uncertainty, see which data moved the latest output gap, forecast, and keep the result as a round.

## Before you start

- The DSGE plugin, `pymetrix-macro`: `pip install "pymetrix[macro]"`.
- Quarterly data for the QPM, named as it observes them: here the example dataset `sample_open_economy`, 2000Q1 to
  2024Q4, simulated from the QPM itself (see [Build a QPM forecast](build-a-qpm-forecast.md) for the series).
- Annual data for the multivariate filter: real GDP as 100 times its log (`obs_l_gdp`) and CPI inflation in percent
  (`obs_pi`); here the quarterly data averaged to years. With your own annual data, use those names (and the
  unemployment rate as `obs_u`, which adds Okun's law; this page leaves it out because the example has none).
- The filter's steady-state growth (`g_ss`, percent a year) for your country; here 3, the example's.
- Which years of potential growth to carry into the QPM (here 2022 to 2024) and how firmly: a soft tune with the
  filter's own standard error lets the quarterly data disagree.

## In the app

1. File → Examples → Load example data…, with Example dataset: sample_open_economy and Save as: data.
2. Data → Transform → Convert frequency…, with Data: data, New frequency: Annual, Combine periods by: Average and Save as:
   annual.
3. Data → Calculate series…, with Data: annual, New series name: obs_pi and Formula:
   `obs_l_cpi - obs_l_cpi[-1]`. Annual inflation is the change in the year's average of 100*log CPI.
4. Model → Template model…, with Template: Multivariate filter (potential output, annual), Parameters:
   `unemployment=0, g_ss=3` and Save as: mvf.
5. Model → Estimation → Estimate model…, with Model: mvf, Data: annual and Save as: mvf_fit. The template's priors
   make it the posterior mode (Blagrave et al.'s regularised maximum likelihood).
6. Model → Template model…, with Template: Quarterly projection model (open economy) and Save as: qpm.
7. Model → Analysis → State-space form…, with Model: qpm and Save as: system.
8. Model → Solution → Rational expectations…, with Equations: qpm and Save as: sol.
9. Model → Analysis → Kalman filter…, with State-space model: mvf_fit, Data: annual, Standard errors ticked and Save
   as: potential. The estimated filter's smoothed variables by year: potential growth (`g_bar`) and its standard error
   (`g_bar_se`) are the tunes of the next step.
10. Model → Analysis → Kalman filter…, with State-space model: system, Data: data, Tunes:
    `g_bar[2022Q4]=2.84, g_bar[2023Q4]=3.03, g_bar[2024Q4]=3.25`, Tune standard deviations:
    `g_bar[2022Q4]=0.30, g_bar[2023Q4]=0.33, g_bar[2024Q4]=0.38`, Tune sources: `g_bar=potential` and Save as:
    filtered. Each year's potential growth from potential, to two decimals, in that year's fourth quarter, with its
    standard error: soft tunes. Tune sources records where they came from, so the round can say so.
11. Model → Analysis → Data contributions…, with Model: system, Data: data, the same Tunes, Tune standard
    deviations and Tune sources, and Save as: moved.
12. In View → Immediate, forecast from the filtered state: `fc = sol.solve(filtered, ("2025Q1", "2027Q4")).solved()`.
13. Forecast → Make round…, with Forecast or solution: fc, Round name: 2025Q1 QPM, MVF potential, Data used for
    this forecast: filtered, Variables: y_gap, pi4, rs, g_bar and Save as: qpm_round.
14. Forecast → Save round…, with Round: qpm_round and Store folder: rounds.

## In code

```python
from pymetrix import Dataset, ForecastRound, ForecastStore, templates

data = Dataset.example("sample_open_economy")                     # quarterly, 2000Q1-2024Q4
annual = data.to_freq("Y", how="mean").derive(obs_pi="obs_l_cpi - obs_l_cpi[-1]")
mvf = templates.mvf(unemployment=False, g_ss=3)                   # Blagrave et al. (2015): GDP and inflation
mvf_fit = mvf.estimate(annual)                                    # the posterior mode
qpm = templates.qpm()                                             # Berg, Karam and Laxton (2006)
system = qpm.system()
sol = qpm.solve()
potential = mvf_fit.filter(se=True)                               # g_bar and g_bar_se by year
years = ("2022", "2023", "2024")                                  # each year's fourth quarter, to two decimals as typed
tunes = {"g_bar": {f"{y}Q4": round(potential["g_bar"][y], 2) for y in years}}
tune_sd = {"g_bar": {f"{y}Q4": round(potential["g_bar_se"][y], 2) for y in years}}   # soft tunes
source = {"g_bar": ("potential", potential)}                      # where the tunes came from, recorded with them
filtered = system.filter(data, tunes=tunes, tune_sd=tune_sd, tune_source=source)      # the QPM's gaps and trends
moved = system.contributions(data, tunes=tunes, tune_sd=tune_sd, tune_source=source)  # what moved each variable
fc = sol.solve(filtered, ("2025Q1", "2027Q4")).solved()           # the forecast, from the filtered state
qpm_round = ForecastRound.from_forecast("2025Q1 QPM, MVF potential", fc, variables=["y_gap", "pi4", "rs", "g_bar"],
                                        data=filtered)
ForecastStore("rounds").save(qpm_round)
```

What moved the latest output gap:

```python
moved.contributions["y_gap"].loc["2024Q4"].round(2)   # obs_l_gdp 2.39, obs_l_cpi -0.54, obs_l_s 0.16, g_bar (tune) -0.02
```

## Check the result

- The filter's estimates (`mvf_fit.summary()`): theta 0.12, phi 0.53, lambda_ 0.24 and beta 0.19, each near its prior;
  potential growth (`potential["g_bar"]`) of 2.84 percent in 2022, 3.03 in 2023 and 3.25 in 2024, with standard
  errors (`g_bar_se`) of 0.30, 0.33 and 0.38, and an annual output gap of 0.62 in 2024.
- The tunes: the QPM's own filter put potential growth at 3.15 at the end of 2024; with the filter's view it is 3.14,
  and the output gap in 2024Q4 is 1.95 (1.90 without the tunes). The two filters agree here, as they should on data
  simulated with steady growth of 3; on real data the difference is the judgement the round records.
- What moved the gap (`moved`): of the 1.95 in 2024Q4, GDP contributes 2.39, the CPI -0.54, the exchange rate 0.16,
  the other series and the tunes little; the parts add up to the gap exactly.
- The forecast: the gap closes during 2025 (0.14 in 2025Q4) and turns negative; year-on-year inflation is 2.02 by
  2027Q4 and the policy rate 4.03.
- The round: its last period of data is 2024Q4 (`qpm_round.data_end`), and the store lists it
  (`ForecastStore("rounds").names()`). It keeps the data's cutoff and release dates and each tune with its source
  (`ForecastStore("rounds").changes(...)` between two rounds lists them): with data as of a day (a historical vintage
  or `as_of`), a later round that differs only by a consensus release says the tune's source changed and when its
  data were released, while the quarterly data's release dates stay the same.

## Pitfalls

- **Annual and quarterly units.** The filter's potential growth and the QPM's `g_bar` are both in percent a year, so
  they can be compared as they are; its annual output gap is an average over the year, so compare it with the QPM's
  gap averaged over the four quarters, not with the fourth quarter's.
- **Exact tunes.** A tune without a standard deviation (Tune standard deviations empty, or `tune_sd` left out) is an
  exact observation: the QPM's filter must then put potential
  growth exactly there, whatever its own data say. Give the filter's standard error (or your own) unless you mean it.
  Exact tunes the data cannot all meet (two on a variable the data pin down once one is set) are refused with an error.
- **Tuning a quarter the data cover.** A tune is judgement about one period: here the fourth quarter of each year,
  the period an annual estimate is closest to. Tuning all four quarters would count the same annual estimate four
  times.
- **The filter's priors matter on short samples.** With 25 years the estimates stay near their priors (Blagrave et
  al.'s Table B1); compare with the template at its own values (`mvf.system().filter(annual, se=True)`) before
  relying on the estimate.
- **Contributions are not causes.** They split the filter's reading of the data, not the economy: a large GDP
  contribution means a revision to GDP would move the gap, not that GDP caused it.

## See also

- [Potential output with a multivariate filter](pymetrix:topic/multivariate-filter),
  [The quarterly projection model](pymetrix:topic/qpm) and
  [Real-time output gaps and their revisions](pymetrix:topic/real-time-gaps), in the help.
- [Build a QPM forecast for a small open economy](build-a-qpm-forecast.md): the QPM's scenarios.
- [Run a forecast round](run-a-forecast-round.md): judgement on the paths, comparing rounds, the report.
