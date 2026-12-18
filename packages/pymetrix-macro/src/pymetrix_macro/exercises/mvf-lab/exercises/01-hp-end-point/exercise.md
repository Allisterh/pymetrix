---
title: HP's end-point problem
level: intermediate
minutes: 20
data: [sample_macro]
---

# HP's end-point problem

The Hodrick-Prescott filter is two-sided: its trend in a quarter depends on the quarters after it. At the end of the
sample there are none, and that is the estimate policy uses. Run HP on the data as they would have stood at the end
of each quarter from 2010Q1 to 2024Q4 (quasi-real time: the latest data cut at each end) and see how far each
end-of-sample gap is from the gap the full sample gives for the same quarter.

## Step 1: Output in logs

Choose Data → Calculate series…, with Data: sample_macro, New series name: ly and Formula:
`100*log(y)`.

```python
sample_macro = sample_macro.derive(ly="100*log(y)")
```

> Hint: 100 times the log makes the gap a percentage of potential output.

## Step 2: The gap at each end

Choose Data → Statistics → Real-time output gaps…, with Data: sample_macro, Series: ly, Method: HP, First end period:
2010Q1, Last end period: 2024Q4 and Save as: hp_rt. Look at the Graph: the real-time gaps against the final ones.

```python
hp_rt = real_time(HP(), sample_macro, ("2010Q1", "2024Q4"), variable="ly")
```

> Hint: with no vintages the study is quasi-real time: data revisions are left out, so what you see is the filter's
> own end-point problem.

## Step 3: The revision statistics

In View → Immediate, type `hp_stats = hp_rt.statistics()`. The root mean square revision, set against the standard
deviation of the final gaps, is the noise-to-signal ratio of Orphanides and van Norden (2002).

```python
hp_stats = hp_rt.statistics()
```

> Hint: "opposite signs" is the share of quarters in which the real-time gap and the final gap disagree on whether
> output was above or below potential.

## What next

In 2015Q1 HP put output 1.05 percent below potential at the time; with the data to 2024 it says 1.51. The revision's
root mean square is 0.63, and in one quarter in five the sign was wrong. Why is the revision at the last end, 2024Q4,
zero? Why would a one-sided HP filter (Filter settings: one_sided) not solve the problem?
