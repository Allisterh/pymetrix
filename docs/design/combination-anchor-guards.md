# Anchored and guarded forecast combinations

> **Status (19 December 2026).** Sections 2 and 3 are built (`combine_forecasts(anchor=..., guard_loss=...,
> guard_spread=...)` and the matching fields of Forecast → Combine forecasts…). Section 6 lists what is proposed and
> not scheduled. The idea comes from IMFNow, the IMF's nowcasting framework in R (Abdel-Latif, Centorrino and Dovi
> 2026); the evaluation of IMFNow is in `research/imfnow-evaluation.md` at the repository's root. No IMFNow code was used: IMFNow is
> GPL-3, and this was written from the method's description.

## 1. The problem

`combine_forecasts` pools backtests with equal, inverse-MSE or regression weights estimated in real time. Two
things go wrong when the members are many flexible models and the sample is short, the usual case when nowcasting
a small economy with machine-learning models:

- **Estimated weights are noisy, and a benchmark is hard to beat.** With 20 to 40 outcomes, inverse-MSE weights move
  a lot from origin to origin, and an equal-weight pool of flexible models can still lose to a plain autoregression
  for long stretches. The forecaster wants the pool to fall back on the benchmark when the benchmark has done as well,
  and to move away from it only as the record shows the pool is better.
- **One wild member drags the pool.** A model that diverges (an overfitted tree on a regime it has not seen, a
  neural network that did not converge, a data error in one member's input) moves an equal-weight average by 1/m of
  its error. Inverse-MSE weights shrink it only after its errors are known, and only partly.

IMFNow answers both: an AR-anchored ensemble, and guards that drop models from the ensemble. Both carry over to any
set of backtests, not only to nowcasts, so they belong in the general combination, not in a nowcasting model.

## 2. Built: the anchored combination

`combine_forecasts(backtests, method, anchor="ar", anchor_history=8, anchor_step=0.1)`.

- **What it computes.** The anchor is one of the backtests combined. The others are combined by `method` into c, as
  before. The forecast is w a + (1 - w) c, where a is the anchor's forecast.
- **How w is chosen.** At each origin, w is the value on the grid 0, `anchor_step`, ..., 1 with the smallest mean
  squared error of w a + (1 - w) c over the earlier forecasts whose outcomes were known by that origin. Each of those
  earlier c's is the combination made with its own origin's weights, so the record w is chosen on is the one a
  forecaster would have had. Ties go to the smaller w. w is 0 until `anchor_history` outcomes are known.
- **What is reported.** `weights` holds each member's overall weight (w for the anchor, (1 - w) times its weight in
  c for the others), so the existing weights table and the pooled density work unchanged. New columns:
  `anchor weight` and `anchor history`. The provenance records the anchor and its settings, and the label says
  "anchored on".

Choices, and why:

- **Real time, not pseudo-out-of-sample.** IMFNow picks w from errors of models whose settings were tuned on the
  whole sample. Here w uses only outcomes known at the origin, like the rest of `combine_forecasts`, so a backtest of
  the anchored combination is an honest record.
- **A grid, not a continuous w.** On a grid the least-squares w is easy to state, test by brute force and read
  ("0.7 on the AR"). Its error relative to the continuous optimum is at most a step. The continuous optimum is a
  constrained one-parameter regression and could be added as `anchor_step=None` (section 6).
- **Ties to the smaller w.** When the record cannot tell the anchor from the pool (identical forecasts, or none
  known), the pool's own weights stand. This is IMFNow's rule.
- **The anchor among the members.** Naming one of the backtests, rather than taking a separate argument, keeps one
  list of members for the outturn check, the merge on common forecasts and the dialog. With two members, c is the
  other member alone, and the result is a real-time shrinkage of one forecast towards another.
- **`anchor_history=8`.** This is IMFNow's minimum. It is twice `min_history`'s default (4) because choosing w by
  squared error needs more outcomes than choosing weights that start equal.

## 3. Built: the guards

`combine_forecasts(..., guard_loss=k, guard_spread=k)`, both None (off) by default.

- **Loss guard.** At each origin, once `min_history` outcomes are known, a member whose mean squared error over
  those outcomes is more than k times the median of the members' is left out of c. k is at least 1, so the member
  with the smallest error, whose error is never above the median, is never left out.
- **Spread guard.** At each forecast, once `min_history` outcomes (and at least two) are known, a member more than
  k times the range of those outcomes from the median of the members' forecasts is left out.
- **When they act.** Each guard acts only among three or more members still kept, and only when it would leave out
  fewer than half of them. With two members there is no median to be far from, and a majority that is "off" is more
  likely a shift in the data than a wild model. The loss guard runs first, then the spread guard runs on the members
  it kept.
- **After a guard.** The weights are estimated again among the members kept (`method` and `min_history` as before),
  and the anchor, if any, is never guarded. `weights` says in `guarded` which guard left each member out ("loss",
  "spread", or "" for kept).

Choices, and why:

- **The median as the reference.** One wild member cannot move it, which is the point of a guard. A mean would be
  dragged by the member being judged.
- **The range of past outcomes as the spread's scale.** This is IMFNow's choice (the target's range in the training
  sample). It needs no model and is in the forecast's units. Its cost is that it suits stationary targets, such as
  growth rates and gaps: for a trending level the range grows with the sample and the guard loosens. The docstring
  says so. A scale from the members' own past dispersion would not have this problem (section 6).
- **Waiting for `min_history`.** An early test showed the spread guard leaving out an ordinary model at the first
  origins, when the range of two outcomes was tiny. The loss guard needs the same history for its MSEs to mean
  anything.
- **k = 3 in IMFNow; no default here.** The guards are off unless asked for, so existing combinations do not change.
  The documentation names IMFNow's 3 as a starting point.

IMFNow has a third guard: a minimum share of models present at each date, needed there because its members can be
missing at some dates. `combine_forecasts` merges members on their common forecasts only, so every member is present
at every forecast it combines, and that guard has nothing to do.

## 4. Compatibility

- **Defaults.** No defaults changed. Without `anchor` and the guards, results, weights tables and provenance are as
  before: the new columns and provenance keys appear only when the options are used.
- **Dialog.** Forecast → Combine forecasts… gains `anchor`, `anchor_history`, `guard_loss` and `guard_spread`. Their
  defaults are "" (none), 8, 0 and 0, where 0 means no guard. The command's schema version is unchanged (1): a step
  saved before has none of these fields and reads them at their defaults, which compute what it computed before. The
  generated call passes the new arguments only when they are set, so old scripts and History replay unchanged.
- **Frozen defaults.** `tests/fixtures/defaults.json` lists the four new fields.

## 5. Validation

`tests/test_forecast_evaluation.py`:

- `test_anchored_combination_by_hand` (in the validation register as a hand calculation) recomputes w at every origin
  for both horizons by brute force over the grid, from the members' and the unanchored pool's own backtests, and
  checks the weights and forecasts to 1e-9.
- Other tests check the no-shrinkage start, the tie rule, a guard leaving out a member that is always far off (the
  pool's RMSE falls) and a single wild forecast, the minority and three-member rules by hand, that the anchor is never
  guarded, the refusal of bad settings, and that the dialog's script replays to the same forecasts.

## 6. Not built (proposals, not scheduled)

- **A continuous anchor weight** (`anchor_step=None`): least squares of y - c on a - c, clipped to [0, 1].
- **A spread scale from the members.** For example k times the median absolute deviation of the members' past
  forecasts from their median, which would not loosen with a trend.
- **The same options for `nowcast.combine`**, which averages points with given weights and has no record to choose
  w or guard from. A `NowcastBacktest` can already be combined through `as_backtest()`.
- **A guarded pool's density** stays the linear pool of the members kept. There is no band for the effect of a guard
  on the pool's uncertainty.
- **The anchor in the Compare many forecasts dialog.** The anchored combination is a backtest, so it can be passed to
  the model confidence set like any other, but there is no shortcut that adds it.
