# Monthly drivers and production refreshes

How to bring quarterly figures to months for a monthly model without breaking the rules at the quarter's ends,
how to run a refresh that holds what was approved, and what each institution decides for itself. Every example runs
on the simulated example economy (`sample_macro`, `sample_monthly`).

## Interpolating monthly drivers

A monthly price model often needs a quarterly driver, GDP growth or an output gap, at monthly frequency, and the
driver's last quarter is usually incomplete. Four rules keep the months consistent with the quarters:

1. **An incomplete quarter stays missing when months become quarters.** `Dataset.to_freq("Q")` gives a quarter only
   when all its months are there: with January and February of 2025Q1 published, 2025Q1 is NaN, not the average of
   two months. A nowcast fills the quarter; the aggregation never does.

   ```python
   from pymetrix import Dataset

   m = Dataset.example("sample_monthly").as_of("2025-03-20")   # pmi through February 2025
   m.to_freq("Q", how="mean").frame["pmi"].tail(2)             # 2024Q4 a value, 2025Q1 NaN
   ```

2. **Months made from quarters keep the quarters' totals.** `TemporalDisaggregation` (Chow-Lin, Fernández,
   Litterman, Denton, Cholette-Dagum) makes monthly values whose aggregate is each published quarter exactly; say how
   the quarter aggregates its months with `conversion`: `"average"` for a rate or an index (the quarter is the mean of
   its months), `"sum"` for a flow, `"last"` for a stock measured at the quarter's end.

   ```python
   from pymetrix import TemporalDisaggregation

   q = Dataset.example("sample_macro").derive(gy="400*dlog(y)")              # through 2024Q4
   m = Dataset.example("sample_monthly").derive(gip="1200*dlog(ip)")          # through 2025-03
   fit = TemporalDisaggregation("gy ~ gip", method="chow-lin", conversion="average").fit(q, m)
   fit.series            # monthly gy: each published quarter's mean of its months is the quarter (to 1e-14)
   fit.status.tail(4)    # 2024-12 "benchmarked"; 2025-01 to 2025-03 "extrapolated"
   ```

3. **Months of the open quarter are extrapolations, and are marked.** `fit.status` is `"benchmarked"` for a month in a
   published quarter and `"extrapolated"` after the last one: they come from the indicator and the residual's
   dynamics, not from a quarterly figure. Keep the mark with the series (a report should show them as forecasts), and
   do not feed extrapolated months back as if they were data: when the quarter is published, disaggregate again.

4. **Paths aggregated back to quarters say what an open quarter is.** A monthly forecast's draws (`Paths`) become
   quarters with `paths.aggregate("Q", "average", partial=...)`: `"raise"` (the default) refuses a quarter the paths
   do not wholly cover, `"drop"` leaves it out, `"keep"` keeps it as missing. Its coverage table says, for each
   quarter, how many months are actual and how many forecast (`actual=` the last actual month).

The example `examples/nowcasting/information_sets.py` takes GDP growth's nowcast at three days within 2025Q1 (the
last day of each month, so the first information set has December's figures and the third most of the quarter) and
forecasts twelve months of a monthly inflation rate from each: the driver is the day's nowcast, never an average
of the months published so far.

## A refresh that holds what was approved

```python
from pymetrix import Bridge, Dataset, DynamicFactor
from pymetrix.nowcast_refresh import nowcast_refresh

spec = {"variable": "gy",
        "quarterly": {"example": "sample_macro", "derive": {"gy": "400*dlog(y)"}},
        "monthly": {"example": "sample_monthly", "derive": {"gr": "1200*dlog(retail)", "gip": "1200*dlog(ip)",
                                                            "gemp": "1200*dlog(emp)"}},
        "models": [{"name": "dfm", "type": "DynamicFactor", "monthly": ["gr", "gip", "gemp", "pmi"], "quarterly": ["gy"],
                    "max_iter": 30},
                   {"name": "bridge", "type": "Bridge", "formula": "gy ~ gr + pmi"}]}
q = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
m = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
lo, hi = q.as_of("2025-02-15"), m.as_of("2025-02-15")
fits = {"dfm": DynamicFactor(monthly=["gr", "gip", "gemp", "pmi"], quarterly=["gy"], max_iter=30).fit(lo, hi),
        "bridge": Bridge("gy ~ gr + pmi").fit(lo, hi)}
for day in ("2025-02-15", "2025-03-20"):
    out = nowcast_refresh(spec, "nowcasts.csv", day=day, fitted=fits, update_policy="frozen",
                          weights={"dfm": 0.6, "bridge": 0.4}, freeze_fills=True)
out.rows      # dfm, bridge and combined: change = news + revisions + parameters + residual on each row
out.fills     # the months filled in on 2025-03-20 (gr and pmi for March, by the bridge's held AR(2)); none is news
```

- **Parameters** are held as the fit estimated them; `parameter fingerprint` is the same at every refresh. A bridge
  equation's fill models (the autoregressions, or the VAR, that forecast its missing months) are re-estimated on each
  day's data unless `freeze_fills=True`; then they too are held, as estimated on the data the fit was given, and join
  the fingerprint. Re-estimating them stays the default so that frozen refreshes give the nowcasts they gave; it is
  an auxiliary refit, said in the row's `fills` ("coefficients re-estimated on <day>'s data") and in `summary()`, and
  its effect is in `parameters`, not the news.
- **Approved weights** are used as given: they must name each model once, be non-negative and sum to one, or the
  refresh is refused (`NowcastRefreshError` with `code == "weights"`). The combined row's parts are the weighted sums
  of the models'; a change of weights between refreshes shows in its `parameters`.
- **Transformations** are recorded with each fit (`fit.transformations`: each series' recipe, transformation code or
  "as read") and on each row (`transformation fingerprint`). A frozen fit made on series transformed otherwise than
  the specification's is refused (`code == "transformations"`).
- **Fill reasons** are on each row (`fills`) and, month by month, in `out.fills` and `<store>_fills.csv`. Filled
  months are forecasts: they are never counted as news.

## What stays the institution's to decide

pymetrix computes; these choices are the institution's, and are given to it rather than built in:

- **The official rounds**: which stored rounds are the forecasts of record (`ForecastStore.scores(rounds=...)`), and
  which are scenarios or stress paths beside them.
- **The release to score against**: the first release, a fixed maturity or the latest (`outcomes=` in
  `ForecastStore.scores`, `errors` and `backtest`), and the vintages that define them.
- **Calendars and publication lags**: when each series is published (`release_lags`, a `ReleaseCalendar`), including
  holidays and the institution's own data.
- **Information-set days**: the days in the quarter at which nowcasts are made and compared (the first, second and
  third month here).
- **Re-estimation cadence**: when models are refitted (`update_policy`), and whether a bridge equation's fill models
  are held between refits (`freeze_fills`).
- **Approved weights**: the combination weights a committee approves (`weights`), and when they change.
- **Transformation codes**: how each series is transformed before the models see it (`derive`, `tcodes`).
- **Judgement**: adjustments to model paths, with their reasons (`ForecastRound.adjust`), and how they are scored
  (`path="model"` or the issued path).
