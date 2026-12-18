---
title: Real-time revisions of HP and the multivariate filter
level: intermediate
minutes: 25
data: [econ]
---

# Real-time revisions of HP and the multivariate filter

The case for a multivariate filter is that its end-of-sample gap is revised less as data arrive, because inflation
and unemployment at the end of the sample say something about the gap that output alone does not. Orphanides and van
Norden (2002) found that on real US data multivariate methods were no more reliable, so it is a question to test, not
assume. Compare the two on the fictional country's data, ends 2000 to 2024, in quasi-real time.

## Step 1: HP in real time

Choose Data → Statistics → Real-time output gaps…, with Data: econ, Series: obs_l_gdp, Method: HP, First end period:
2000, Last end period: 2024 and Save as: hp_rt.

```python
hp_rt = real_time(HP(), econ, ("2000", "2024"), variable="obs_l_gdp")
```

## Step 2: The multivariate filter in real time

Choose Model → Template model…, with Template: Multivariate filter (potential output, annual), Parameters:
`g_ss=2, u_ss=6` and Save as: mvf; then Data → Statistics → Real-time output gaps…, with Data: econ, Model instead
of a filter: mvf, First end period: 2000, Last end period: 2024 and Save as: mvf_rt.

```python
mvf = templates.mvf(g_ss=2, u_ss=6)
mvf_rt = real_time(mvf, econ, ("2000", "2024"))
```

> Hint: the template runs at its own values at every end (parameters held); tick Re-estimate at each end to estimate
> it again on each end's data.

## Step 3: Side by side

In View → Immediate, type the statistics of both and the table that compares them.

```python
stats = {"HP": hp_rt.statistics(), "MVF": mvf_rt.statistics()}
compared = hp_rt.compare(mvf_rt)
```

## What next

The root mean square revision is 0.62 for HP and 0.36 for the filter, and the correlation of real-time and final
gaps 0.67 and 0.88. These data were simulated from the filter's own model, so it is the right model here: on a real
country's data it need not be. Try `reestimate=True`, and with vintages (`vintages=`, Data → Real-time data → Import vintages) the
data's own revisions join the filter's.
