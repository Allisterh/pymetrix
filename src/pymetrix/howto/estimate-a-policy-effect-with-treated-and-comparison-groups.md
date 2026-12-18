---
summary: estimate what a policy did from a panel of units that adopted it and units that did not, by difference-in-differences, an event study and the staggered estimators; choose the comparison group, check parallel trends, cluster by unit and check the sample in the report.
audience: policy analysts and applied economists
order: 23
---

# Estimate a policy effect with treated and comparison groups

Measure what a policy did by comparing the units that adopted it (states, regions, firms) with units that did not,
before and after. The change in the treated units, less the change in the comparison units over the same years, is
the effect, if the two groups would otherwise have moved in parallel. The page sets up the panel, estimates the
effect by difference-in-differences, an event study and the staggered estimators, and checks the comparison group,
the trends before adoption, the standard errors and the rows each estimate used.

## Before you start

- A panel: one row per unit and period, with a column naming the unit (the entity) and one naming the period (the
  time). This page uses the example `policy_panel`: 50 states (`state`), 2000 to 2019 (`year`), with a policy in
  force in 25 of them from 2010 and a true effect of 2.0 on the outcome `y`. With your own file, File → Load data…
  reads it, with Entity column and Time column naming the two columns.
- The treatment indicator: 1 where and when the policy is in force, 0 elsewhere (`d` here). It is the adoption date
  written out row by row: a unit's cohort is the first period its indicator is 1, and a unit whose indicator is
  never 1 is never treated. A unit that stops the policy is not what these estimators expect.
- The comparison group: the never-treated units, or, with adoption at different dates, also those not treated yet.
  Decide it before looking at the estimates.
- Enough units: the standard errors are clustered by unit, which needs a reasonable number of them (here 50, half of
  them treated).

## In the app

1. File → Examples → Load example data…, with Example dataset: policy_panel and Save as: data. The data are indexed by state,
   the entity, and year, the time; the treatment `d` is 1 in the 25 adopting states from 2010.
2. Estimate → Treatment effects → Difference-in-differences…, with Outcome: y, Treatment: d and Save as: dd. The
   Summary gives the effect, 2.12 with a standard error of 0.17, clustered by state, from 1000 observations. The
   Graph plots the mean outcome of the treated and of the never-treated states by year: look for parallel paths
   before 2010. Unadjusted group means gives the four means the estimate is the difference in differences of.
3. Estimate → Treatment effects → Event study…, with Outcome: y, Treatment: d and Save as: event: the effect in each
   year from five before adoption to five after, against the year before (2009). The leads, before adoption, are
   -0.23, -0.12, -0.24 and -0.84, none significant at 5%; the effects after adoption run from 1.75 to 2.02.
4. Estimate → Treatment effects → Staggered DiD…, with Outcome: y, Treatment: d, Method: Callaway and Sant'Anna,
   Comparison group: Never treated and Save as: cs. The By cohort view lists the cohorts found from the treatment,
   by first treated year: here one, 2010. The overall effect is 1.86 (standard error 0.34, from a bootstrap over
   states), measured from 2009 alone rather than from the average of the ten years before.
5. Estimate → Treatment effects → Staggered DiD… again, with Outcome: y, Treatment: d, Method: Sun and Abraham and
   Save as: sa. The Comparison group field is hidden: Sun and Abraham's estimator compares with the never-treated
   states, or, if there are none, the last cohort to adopt, and its summary says which. It gives 1.86 too.
6. Data → Sample → Set active sample…, with Data: data and End: 2014. Then Estimate → Treatment effects →
   Difference-in-differences… again, with Outcome: y, Treatment: d and Save as: dd_2014: 2.15 (standard error
   0.19) from 750 observations, 2000 to 2014.
7. File → Export → Report…, with Results: dd, cs, dd_2014, Write to: did.html and Report title: Policy effect. Its
   appendix, Where the numbers come from, gives each result's method, sample and observations: 2000 to 2019 and
   1000 for dd, 2000 to 2014 and 750 for dd_2014.

## In code

```python
from pymetrix import Dataset, Equation, did, event_study, staggered_did

data = Dataset.example("policy_panel")      # indexed by state (the entity) and year (the time)
adopted = data.frame.groupby("state")["d"].sum()   # years treated: 10 in 25 states, 0 in the other 25
dd = did(data, "y", "d")
dd.summary()             # 2.12 (std err 0.17, clustered by state), 1000 observations
plain = Equation("y ~ d + fe(state) + fe(year)").fit(data)   # the same 2.12, std err 0.14 if errors were independent
event = event_study(data, "y", "d")
event.summary()          # leads -0.23, -0.12, -0.24, -0.84; effects 1.75 to 2.02 after adoption
cs = staggered_did(data, "y", "d", method="callaway_santanna", control="never")
cs.cohorts               # one cohort, 2010
cs.overall()             # 1.86 (se 0.34), from 2009
sa = staggered_did(data, "y", "d", method="sun_abraham")
sa.control               # "never": the never-treated states
```

The rows each estimate uses, and the report:

```python
from pymetrix import Report

data = data.with_sample(end="2014")
dd_2014 = did(data, "y", "d")
dd_2014.summary()        # 2.15 (std err 0.19), 750 observations
dd_2014.provenance.sample            # ('2000', '2014')
report = Report("Policy effect")
report.heading("dd", 2).add(dd)
report.heading("cs", 2).add(cs)
report.heading("dd_2014", 2).add(dd_2014)
report.save("did.html")
```

With adoption at different dates: the same states, 12 of them adopting in 2008 and 13 in 2012, with an effect of 1 at
adoption that grows by 0.5 a year. The panel is built from columns, as a file would give it:

```python
import numpy as np
from pymetrix import bacon_decomposition

rows = Dataset.example("policy_panel").frame.reset_index()   # columns state, year, ...
rows["year"] = rows["year"].dt.year
untreated = rows["y"] - 2.0 * rows["d"]     # the example's y less its policy's 2.0
rows["adopt"] = np.select([rows["state"] <= 12, rows["state"] <= 25], [2008, 2012], 0)   # 0: never adopts
since = rows["year"] - rows["adopt"]
rows["d"] = ((rows["adopt"] > 0) & (since >= 0)).astype(int)
rows["y"] = untreated + rows["d"] * (1.0 + 0.5 * since)
panel = Dataset.from_frame(rows, entity="state", time="year", freq="Y")
twfe = did(panel, "y", "d")                 # 2.81, against a true average effect of 3.33
staggered = staggered_did(panel, "y", "d")  # never-treated comparison: 3.16 (se 0.34)
staggered.cohorts                           # 2008: 3.59, 2012: 2.55 (true 3.75 and 2.75)
notyet = staggered_did(panel, "y", "d", control="notyet")   # also the 2012 cohort before it adopts: 3.14
sun = staggered_did(panel, "y", "d", method="sun_abraham")  # never-treated comparison: 3.16
bacon = bacon_decomposition(panel, "y", "d")  # treated against never treated: weight 0.86, 3.22; later against earlier: -0.52
```

## Check the result

- The panel's axes: `data.frame.index.names` is `['state', 'year']`. A panel loaded without its Entity column is a
  pile of rows with repeated dates, and no estimator here accepts it.
- The groups: 25 states treated for 10 years each and 25 never treated. A unit with gaps in its indicator (on, off,
  on) is a sign of a coding error or of a policy these estimators do not cover.
- The estimates agree, and are near the truth of 2.0: 2.12 by difference-in-differences, 1.86 by Callaway and
  Sant'Anna and by Sun and Abraham. They differ by their base: difference-in-differences measures from the average
  of the ten years before adoption, the other two from 2009 alone. The leads, measured from 2009, average -0.26 over
  the ten years (with 2009's zero), and 1.86 + 0.26 is 2.12.
- Parallel trends: the leads are small and none is significant at 5%, though -0.84 two years before is close
  (p-value 0.052). They are consistent with parallel trends; they do not prove them.
- The standard errors: 0.17 clustered by state against 0.14 assuming every row's error independent. Clustering
  allows each state's errors to be correlated over the years, which in real panels they usually are.
- The sample: dd_2014's summary says 750 observations, and the report's appendix 2000 to 2014. An estimate whose
  sample is not the one intended is found here, not in the coefficient.
- With adoption at different dates, two-way fixed effects gives 2.81 against a true 3.33: the Bacon decomposition
  shows why, a weight of 0.07 on later adopters compared with states already treated (estimate -0.52). The staggered
  estimators, which never use treated units as controls, give 3.16 (never treated) and 3.14 (not yet treated); the
  cohorts' 3.59 and 2.55 are near their true 3.75 and 2.75.

## Pitfalls

- **Each estimator supports its own comparison groups.** Difference-in-differences has no choice: its two-way fixed
  effects compare with every unit not treated in that period, so with staggered adoption already-treated units
  become controls. The event study's comparison is the never-treated units, but with adoption at different dates its
  coefficients can mix comparisons too. Callaway and Sant'Anna's estimator takes the never treated or the not yet
  treated (Comparison group). Sun and
  Abraham's uses the never treated, or, with none, the last cohort to adopt (its periods from adoption dropped): it
  refuses not yet treated, and the result's `control` and its provenance record the group used.
- **Parallel trends is an assumption, not a result.** Leads near zero are consistent with it, but they have little
  power against a slow divergence, and a policy adopted in response to the outcome (a programme for regions in
  decline) breaks it whatever the leads show. Look at the Graph, and at the reasons for adoption.
- **Cluster by unit, with enough units.** With few units, or few treated ones (a handful rather than dozens),
  clustered standard errors are too small. The bootstrap of Callaway and Sant'Anna's estimator resamples whole units, so it
  clusters too, with the same need.
- **Controls the policy itself changes are bad controls.** A control that responds to the policy takes part of its
  effect away. Use controls fixed before adoption, or Callaway and Sant'Anna's Covariates, each unit's value in the
  first period.
- **Check the rows used, not only the dates set.** The estimators use the active sample (Data → Sample → Set active sample…); units already treated in its first period have no period before adoption, and Staggered DiD leaves them
  out (its summary counts them). The report's appendix gives each result's sample and observations.

## See also

- [Treatment effects and policy evaluation](pymetrix:topic/treatment-effects) and [Staggered
  difference-in-differences](pymetrix:topic/staggered-did), in the help.
- [Estimate the effect of a policy change like a VAT increase](estimate-the-effect-of-a-policy-change.md): one
  series, no comparison group, with an intervention model.
- [Make a report](make-a-report.md): the report outline, built as you go.
- [The user guide's Staggered difference-in-differences](../../../docs/guide.md#staggered-difference-in-differences)
  and [Treatment effects](../../../docs/guide.md#treatment-effects).
