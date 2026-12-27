---
summary: rebuild the data as they were known on a day, estimate a dynamic factor model with global, real and survey blocks, read the GDP nowcast with its band, see how the next figures moved it, and follow the news flow through the quarter.
audience: forecasters in an institution
order: 16
---

# Nowcast GDP

Estimate this quarter's GDP growth before the official figure, from monthly indicators that come out sooner: the
data as they stood on a day, a dynamic factor model with a block structure, the nowcast with an interval around it,
the news, how each new monthly figure moved the nowcast when the data were updated, and the news flow, the nowcast
followed week by week through the quarter with each week's change split by indicator.

## Before you start

- Quarterly GDP and monthly indicators, each with its publication lag in days. This page uses the examples
  `sample_macro` (GDP, published 30 days after the quarter) and `sample_monthly`: industrial production (45 days),
  retail sales (15), employment (5) and a survey, the PMI (1 day).
- Stationary series: annualised growth rates for GDP and the hard indicators, the survey as it is. The model is
  statsmodels' `DynamicFactorMQ`, which needs stationary inputs.
- The day of the nowcast: 15 February 2025. GDP for 2024Q4 is out (30 January), so the quarter to nowcast is 2025Q1;
  retail sales, employment and the PMI are out for January, industrial production only for December.
- Which data as of that day. **Mask unpublished observations** (`as_of`, Data as known on a day…, used here) takes
  the data as they are now and removes each value not yet released on the day, by a release calendar or the
  publication lags: later revisions of the figures that were out stay in. **Use historical vintage** when the values
  as published then matter (`read_vintages`, File → Load from connector… with a Vintage, `vintages=` in the
  backtest, or your own archive: `read_vintage_file`, Data → Real-time data → Import vintages (real-time archive)…). The day, the release dates used and which of the two it is are recorded with the data and shown with
  every result made from them, in its window and in reports.
- The blocks: which series load on which factors. Here a global factor on every series, a real factor on the hard
  data and GDP, and a soft factor on the survey alone, after the New York Fed's model.

## In the app

1. File → Examples → Load example data…, with Example dataset: sample_macro and Save as: data; again with Example dataset:
   sample_monthly and Save as: monthly.
2. Data → Calculate series…, with Data: data, New series name: gy and Formula: `400*dlog(y)` (GDP growth, annualised).
   Again with Data: monthly for the indicators' growth: New series name: gr, Formula: `1200*dlog(retail)`; New series
   name: gip, Formula: `1200*dlog(ip)`; New series name: gemp, Formula: `1200*dlog(emp)`.
3. Data → Real-time data → Data as known on a day…, with On the day: 2025-02-15, Data: monthly and Save as: feb.
   Each value published after that day (its month's end plus its publication lag, or the day a Release calendar
   gives) is removed: unpublished observations masked, not a historical vintage. The dataset's Overview says so.
   Data → Real-time data → Ragged edge… shows where each series ends and when that value came out, labelled an
   estimate where no calendar gives the day.
4. Estimate → Mixed frequency → Dynamic factor model (nowcasting)…, with Monthly series: gr, gip, gemp, pmi, Monthly
   data: feb, Quarterly series: gy, Quarterly data: data, Factor blocks: Global: gr, gip, gemp, pmi, gy; Real: gr,
   gip, gemp, gy; Soft: pmi and Save as: dfm. Each block is a factor that loads on the series listed after it.
5. In the model's window: Summary (the loadings, blank where a series is not in a block), Factors, and Nowcast: GDP
   growth for 2025Q1, its standard error and a 90% interval.
6. Data → Real-time data → Data as known on a day…, with On the day: 2025-04-15, Data: monthly and Save as: apr:
   two more months of figures.
7. In View → Immediate, type `april = dfm.update(data, apr)` and press Enter: the same model, its parameters
   unchanged, on the April data. Then type `news = april.news(dfm, "gy")`: the news window lists each new figure,
   what the model expected, and its impact on the nowcast; By series adds them up.
8. Estimate → Mixed frequency → Track a nowcast…, with Nowcasting model: dfm, Series to nowcast: gy, Quarter: 2025Q1,
   Quarterly data: data, Monthly data: monthly, Days before the quarter's end: 90 and Save as: flow: the nowcast each
   week from 6 January until GDP for 2025Q1 is out. In its window, News flow draws the nowcast as steps over bars of
   each week's change by indicator, Waterfall steps from the first nowcast to the last with each indicator's total,
   and Contributions table gives the numbers, with the indicator that moved the nowcast most each week.
9. Data → Real-time data → Import vintages (real-time archive)…, with Vintage file: gdp_vintages.csv (the simulated archive under Use
   your own vintage archive, below), Preview as of: 2024-08-15, Save the as-of data as: aug and Save as: archive.
   The four columns are filled in from the file's headers, and the preview lists any problem by its
   row and shows GDP as published by that day, a historical vintage: 2024Q1 at its second estimate, 2024Q3 missing.

## In code

```python
from pymetrix import Dataset, DynamicFactor

data = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
monthly = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
feb = monthly.as_of("2025-02-15")                 # the data as known on 15 February
feb.ragged_edge(when="2025-02-15")                     # ip ends in December, the others in January

blocks = {"gr": ["Global", "Real"], "gip": ["Global", "Real"], "gemp": ["Global", "Real"],
          "pmi": ["Global", "Soft"], "gy": ["Global", "Real"]}
dfm = DynamicFactor(monthly=["gr", "gip", "gemp", "pmi"], quarterly=["gy"], factors=blocks).fit(data, feb)
band = dfm.nowcast_density("gy")                  # 2025Q1: 8.48, standard error 2.82
band.to_frame()                                   # 90% interval 3.84 to 13.13
```

```python
apr = monthly.as_of("2025-04-15")                 # two more months of figures
april = dfm.update(data, apr)                     # the same parameters, the new data
news = april.news(dfm, "gy")                      # 8.48 before, about 4.7 after
news.by_series                                    # gr -1.77, gip -1.36, pmi -0.73, gemp +0.05
april.nowcast_density("gy")                       # standard error 2.41, interval 0.70 to 8.65
```

A bridge equation's news is figure by figure too: its parameters held fixed, each new figure is added in the order it
was published, and its impact is the change in the nowcast it makes (so it can depend on the figures added before it).
`shapley=True` adds an order-free split, each release's impact averaged over every order the releases could have come
in; here it is the same as the ordered one, since nothing was revised and the series do not interact. Tracking does
the same day by day with `shapley=True` (Track a nowcast…: Order of releases, order-free (Shapley), under Advanced),
and the refresh store with `shapley = true` in its specification.

```python
from pymetrix import Bridge

bridge = Bridge("gy ~ gr + pmi").fit(data, feb)
bnews = bridge.news(data, apr, data, feb)         # 6.53 before, 1.09 after
bnews.details                                     # February's PMI first (1 March): -2.66
bnews.by_series                                   # gr -2.59, pmi -2.85
free = bridge.news(data, apr, data, feb, shapley=True)
free.shapley_table()                              # 4 releases, all 6 orders: the same -2.66 for February's PMI
```

The news flow: the nowcast each week through the quarter, its changes split by indicator.

```python
from pymetrix import nowcast_tracking

flow = nowcast_tracking(dfm, data, monthly, "gy", "2025Q1", days=(-90, 30))   # every 7 days from 6 January
flow.plot_news_flow()                             # the nowcast as steps over each week's news by indicator
flow.contributions_table()                        # by week; 3 March: the February PMI takes 1.86 off
flow.plot_waterfall()                             # 5.50 to 4.66: gip -1.00, gr +1.00, pmi -0.82, gemp +0.04, gy -0.06
flow.plot_news_flow(by="kind")                    # news, revisions and re-estimation apart (all news here)
```

Real-time data: the pandemic months masked, and the release dates behind `as_of`.

```python
from pymetrix import ReleaseCalendar

masked = DynamicFactor(monthly=["gr", "gip", "gemp", "pmi"], quarterly=["gy"], factors=blocks,
                       mask={"2020-03": "2021-06"}).fit(data, feb)   # those months set to missing for estimation
masked.nowcast_density("gy")                      # 2025Q1: 8.55, standard error 2.84
len(masked.masked)                                # 70 values: 16 months of each indicator, 6 quarters of GDP

cal = ReleaseCalendar.from_lags(Dataset.example("sample_monthly"))   # or ReleaseCalendar.from_table("releases.csv")
cal.release_date("ip", "2025-01")                 # 17 March 2025: January's industrial production
raw = Dataset.example("sample_monthly").as_of("2025-02-15", calendar=cal)   # the same data as the fixed lags give
```

Growth at risk now: quantile regressions on the monthly indicators, and the skewed t through their quantiles.

```python
from pymetrix import QuantileBridge, nowcast_backtest

qb = QuantileBridge("gy ~ gr + gip + pmi").fit(data, feb)   # quantile regressions at 5%, 25%, 50%, 75% and 95%
now = qb.nowcast_quantiles(data, feb)             # 2025Q1: 5% quantile 4.59, median 5.80, 95% quantile 8.02
risk = now.at_risk()                              # growth at risk 4.59, expected shortfall 4.15
bt = nowcast_backtest(QuantileBridge("gy ~ gr + gip + pmi"), data, monthly, "gy", ("2021Q3", "2024Q4"),
                      days=(-30, 0), step=30, reestimate="once")
bt.quantile_scores()                              # mean pinball loss 0.68 a month before the quarter ends, 0.45 at its end
bt.density_scores()                               # CRPS 1.48 and 1.02
```

Bottom up, as the Atlanta Fed's GDPNow does: each expenditure component nowcast by its own bridge equation, then
added up with the previous quarter's nominal shares. The sample economy's GDP is consumption, investment and
government spending (y = c + i + g), so its components make a small illustrative set, not a real GDPNow.

```python
from pymetrix import Bridge, ComponentBridge, nowcast_tracking

comp = data.derive(gc="400*dlog(c)", gi="400*dlog(i)", gg="400*dlog(g)")   # GDP and its components
parts = {"gc": Bridge("gc ~ gr + gemp"), "gi": Bridge("gi ~ gip + pmi"), "gg": Bridge("gg ~ gemp")}
cb = ComponentBridge(parts, levels={"gc": "c", "gi": "i", "gg": "g"}, name="gy").fit(comp, feb)
known = comp.as_of("2025-02-15", lags={"gc": 60, "gi": 60, "gg": 60})   # the components come out with their levels
bottom = cb.nowcast_components(known, feb)        # 2024Q4: 7.54; 2025Q1: 7.06, standard error 2.44
bottom.contributions                              # 2025Q1: consumption 5.40, investment 0.38, government 1.29
bottom.plot()                                     # the contributions as stacked bars, GDP as a line
cbt = nowcast_backtest(ComponentBridge(parts, levels={"gc": "c", "gi": "i", "gg": "g"}, name="gy"), comp, monthly, "gy",
                       ("2021Q3", "2024Q4"), days=(-30, 0), step=30, reestimate="once")
cbt.component_scores()                            # RMSE 1.94 at the quarter's end: consumption 2.03, government 8.18
track = nowcast_tracking(cb, comp, monthly, "gy", "2024Q4", step=30)
track.by_group()                                  # consumption +1.89, investment +0.12, government +0.75
```

### Use your own vintage archive

ALFRED is not the only archive of vintages: central banks, ministries and statistics offices keep their own, each
figure as it was published on each release date. Data → Real-time data → Import vintages (real-time archive)… reads one from a CSV or
Excel file, with no API key: choose the file, check the four columns it found (series, period, release date,
value), read the problems and warnings it names by row, and give a day under Preview as of to see the data as they
stood then; Save the as-of data as keeps that dataset. The file below is simulated (GDP of the sample economy, each
release publishing a quarter and revising earlier ones), a row per series, quarter, release date and value:

```text gdp_vintages.csv
code,quarter,vintage,value
gdp,2023Q3,2023-10-30,548.0
gdp,2023Q3,2024-01-30,548.6
gdp,2023Q4,2024-01-30,546.0
gdp,2023Q4,2024-04-30,546.8
gdp,2024Q1,2024-04-30,549.9
gdp,2024Q1,2024-07-30,550.7
gdp,2024Q2,2024-07-30,559.6
gdp,2024Q1,2024-10-30,551.1
gdp,2024Q2,2024-10-30,560.5
gdp,2024Q3,2024-10-30,572.4
gdp,2023Q3,2025-01-30,549.2
gdp,2023Q4,2025-01-30,547.1
gdp,2024Q2,2025-01-30,561.0
gdp,2024Q3,2025-01-30,573.8
gdp,2024Q4,2025-01-30,584.3
```

```python
from pymetrix import read_vintage_file

archive = read_vintage_file("gdp_vintages.csv")   # code, quarter, vintage and value, found from the headers
archive.report()                                  # 15 values, 6 release dates, no warnings; the file's SHA-256
aug = archive.as_of("2024-08-15")                 # GDP as published by 15 August 2024: a historical vintage
aug.frame["gdp"]                                  # 2024Q1 550.7 (549.9 first, 551.1 later); 2024Q3 not out: missing
aug.meta.vintage["policy"]                        # "as_of": its Overview says "as published on 2024-08-15 (historical vintage ...)"
archive["gdp"].first_release()                    # each quarter's first estimate: a VintageTable, as ALFRED's
augm = aug.as_of("2024-08-15")                    # masking on top: "unpublished observations masked in the vintage ..."
```

The archive is a vintage table per series, so it goes wherever vintages are taken: `nowcast_backtest(...,
vintages=archive)` (the backtest dialog's Vintages), `revision_analysis(archive["gdp"])`,
`ReleaseCalendar.from_vintages(archive)`, and `backtest(..., vintages=archive.at_origins(("2015Q1", "2019Q4"),
days=45))`, the data as they stood 45 days after each origin quarter.

The Philadelphia Fed's Real-Time Data Set for Macroeconomists reads as it is downloaded: `read_vintage_file("routputQvQd.xlsx")`
recognises its headings (ROUTPUT65Q4, CPI98M11: a mnemonic, a two-digit year, the quarter or month), and
`sheet="all"` reads a workbook of several variables. The headings carry no day, so a quarterly vintage is dated the
15th of the quarter's middle month and a monthly one the 15th of its month (`vintage_day=`, `vintage_month=` to
change it); check that convention against your own use before reading a nowcast as of a day near it.

## Check the result

- The nowcast for 2025Q1 on 15 February is 8.48 (annualised growth), with a standard error of 2.82 and a 90%
  interval from 3.84 to 13.13. The standard error is statsmodels' own variance of the smoothed prediction
  (`DynamicFactorMQ`'s `get_prediction(...).var_pred_mean`), and the interval is its `conf_int(alpha=0.1)`.
- The blocks: in the loadings, pmi has no Real loading and the hard data no Soft one. Fitted with statsmodels'
  `DynamicFactorMQ` directly, with `factors=blocks` and the data from February 2000 (the first month every
  indicator has data), by EM and then its own `fit(method="lbfgs")` from EM's estimates, the parameters are the same.
- The news adds up: the nowcast falls by 3.81, from 8.48 to about 4.7, the sum of the impacts (gr -1.77, gip -1.36, pmi -0.73, gemp +0.05) and
  of revised data (none here). Weaker retail sales and industrial production in February and March account for most
  of it.
- The band narrows as the quarter's data come in: a standard error of 2.41 in April against 2.82 in February.
- The news flow adds up: from 5.50 on 6 January to 4.66 on 28 April (-0.84), industrial production -1.00, retail
  sales +1.00, the PMI -0.82, employment +0.04 and GDP's own figure for 2024Q4 -0.06, the bars of each week adding up
  to that week's step. Over the whole quarter the hard data all but cancel, so the net fall is mostly the PMI's. The largest move is the February PMI, in the data by 3 March: 4.45 points below what the model
  expected, with a weight of 0.42, it took 1.86 off. The nowcast of 17 February, 8.44, is not the 8.48 above: the
  tracking estimates the parameters once, on the data of its first day.
- With the pandemic months masked (March 2020 to June 2021, 70 values set to missing), the nowcast is 8.55 with a
  standard error of 2.84: the same parameters as `DynamicFactorMQ` fitted (EM, then L-BFGS) on the data with those values set to NaN.
  A calendar built from the fixed lags gives exactly the data `as_of` gives without one.
- Growth at risk on 15 February: the quantile regressions put 2025Q1's 5% quantile at 4.59, its median at 5.80 and
  its 95% quantile at 8.02; each quantile's coefficients are statsmodels' `QuantReg` on the quarterly averages of the
  indicators, and the months not yet out are forecast first by AR(2) models, as in a bridge equation. The skewed t
  (location 5.24, scale 1.14, shape 1.46, 5.93 degrees of freedom) passes through the 5%, 25%, 75% and 95% quantiles,
  so growth at risk is the 5% quantile, 4.59, and the expected shortfall below it 4.15. Its median, 5.98, is the
  skewed t's, not the regression's.
- Over the 14 quarters from 2021Q3, a month before each quarter ends and at its end, the mean pinball loss falls from
  0.68 to 0.45 and the CRPS from 1.48 to 1.02, as the quarter's figures come in; 7% of the outturns fell below the 5%
  quantile at the quarter's end.

- Bottom up, on 15 February: consumption's bridge equation nowcasts 2025Q1 at 7.01, investment's at 3.54 and
  government's at 10.38; with the shares of 2024Q4 (0.77, 0.11 and 0.12, its levels rolled forward from 2024Q3 by
  the 2024Q4 nowcasts, since the components for 2024Q4 are not out until March) GDP grows 7.06, the shares times the
  components' growth. Each component's nowcast is its bridge equation's alone. The standard error, 2.44 (90%
  interval 3.06 to 11.07), combines the components' own with the correlation of their equations' residuals
  (-0.29 between consumption and investment). 2024Q4's 7.54 compares with GDP's published 7.24. Chained (Fisher)
  aggregation (`aggregation="chained"`) gives 7.06 too: without deflators it differs from the shares only by the log
  growth rates' second-order term, 0.003 points.
- Over the same 14 quarters the component bridge's RMSE falls from 2.85 a month before each quarter ends to 1.94 at
  its end (0.53 of the AR(1)'s); tracking 2024Q4 from July, its nowcast rises from 3.40 to 6.17 by 31 December, of
  which consumption +1.89, investment +0.12 and government +0.75, the parts adding up to each day's change.

- Your own archive: as of 15 August 2024, 2024Q1 is 550.7, its second estimate (549.9 came out on 30 April, 551.1
  on 30 October), 2024Q2 559.6, its first, and 2024Q3 is missing: not yet released. Each period's value is its
  latest release on or before the day, whether a release lists every period or only those it revised.

## Pitfalls

- **The band leaves out the parameters' uncertainty.** It is the uncertainty of the factors given the data and the
  estimated model; the estimation error of the loadings and the VAR is not in it. Out of sample the nowcast errs by
  more: check the band's coverage over past quarters before quoting it. The band is normal, too, and nowcast errors
  are fat-tailed: `density.with_past_errors(backtest, days=-30)` makes it from the model's own backtest errors at that
  horizon instead (split conformal's ranks for each tail; 19 errors or more for a 90% band), and its summary says so.
- **One nowcast is not a record.** How good the model is shows only over many quarters, made each time with the data
  known on the day: `nowcast_backtest` (Estimate → Mixed frequency → Nowcast backtest by release day…) scores the
  model by days from the quarter's end against a benchmark, and `nowcast_tracking` (Track a nowcast…) follows one
  quarter's nowcast with the news of each release.
- **Not every change is news.** With the parameters re-estimated during the quarter (Re-estimate: once a quarter or
  each day) or earlier figures revised, part of a week's change is re-estimation or revisions, drawn apart
  (`plot_news_flow(by="kind")`, News flow by kind); estimate once to read every change as the news of a figure.
- **Values are removed, not revised.** `as_of` drops what was not yet published (mask unpublished observations); it
  does not restore earlier vintages (use historical vintage). With a FRED API key, `read_vintages("GDPC1")` reads every ALFRED vintage of GDP, `revision_analysis`
  shows how its figures were revised (news or noise), and `nowcast_backtest(..., vintages={"y": gdp})` uses on each
  day the vintage published by then: a real-time evaluation, usually with larger errors.
- **A vintage file is checked, not trusted.** Two values for the same series, period and release date, a date or
  value that cannot be read, stop the import, each named with its row; a release dated before its period ends is
  only a warning (a flash estimate, or a mistyped date): read `archive.warnings` (the dialog's preview lists them).
  Projects keep a copy of the file, so a revised file does not change a saved project's vintages.
- **Fixed lags misdate releases.** Offices publish on set weekdays and move around holidays: give the actual dates
  as a `ReleaseCalendar` (`calendar=` in `as_of`, the backtest and tracking), which also groups series published
  together so news adds up by release. Rules (`ReleaseCalendar.from_rules`, Release calendar… (Source: rules)) skip US
  federal holidays by default, or bank holidays in England and Wales (`holidays="UK"`) or the euro area's TARGET2
  closing days (`holidays="TARGET"`: Skip holidays in the dialog).
- **A series made from others is out when the last of them is.** `as_of` dates a derived series (`gip =
  1200*dlog(ip)`, or `b = a + 1` built on another derived `a`) by the latest release day of its sources, and masks
  each before the series built on it are computed, so a delayed intermediate never shows through. A `derive` series'
  own lag or calendar date counts only where it is later. The exception is a series released separately before its
  components (a GDP total out before its breakdown): keep it as data or a `with_series` series and give it its own
  lag or calendar dates; it is then shown from its own, earlier day.
- **The pandemic months dominate the estimates.** Mask them (`mask=`, or Masked periods under Advanced settings in
  the dialog) or set outliers to missing (`outliers=10`, ten interquartile ranges from the median).
- **The sample starts when every monthly series has data.** A series with a short history cuts everyone's. Tick Keep
  each series' full history (under Advanced settings) to start with the earliest series instead, the months before
  the others start treated as missing.
- **Growth rates, not levels.** The quarterly series enters as the average of the monthly factors' growth (Mariano
  and Murasawa), so give growth rates of the same kind on both sides, annualised alike.
- **Components must add up to the aggregate.** A component bridge weights the components by their nominal shares,
  so they must exhaust GDP (give imports with a negative level), and each component's series must be published on
  its own schedule: give the growth rates the publication lag of their levels (`lags=` in `as_of`), as the backtest
  and tracking do by themselves.
- **A 5% quantile rests on few quarters.** With a hundred quarters, about five lie below it: its coefficients are
  imprecise and its coverage in a backtest of 14 quarters says little. Read growth at risk with the density's spread,
  and score it by the pinball loss and the CRPS over as many quarters as there are.

## See also

- [Nowcasting and the ragged edge](pymetrix:topic/nowcasting), in the help, and [Quantile nowcasts, targeted predictors,
  weekly data and the mixed-frequency BVAR](pymetrix:topic/nowcasting-models), and [Component bridges: GDP nowcast
  from its components](pymetrix:topic/component-bridges).
- [Check a forecast's record (backtest)](check-a-forecasts-record.md): density scores and tests of forecasts.
- [The user guide's Nowcasting tools](../../../docs/guide.md#nowcasting-tools): bridge equations, MIDAS and combining
  nowcasts, each with its band.
