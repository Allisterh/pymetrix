# Nowcast bands that do not assume normal errors

> **Status (12 December 2026).** Section 2, bands from past errors, is built (`NowcastDensity.with_past_errors`,
> `NowcastBacktest.errors`), and so is section 5's dialog (Estimate → Mixed frequency → Nowcast with bands…).
> Sections 3 and 4 (a Student-t band, and bands from the refresh store's own record) are proposals, not scheduled.

## 1. The problem

Every nowcast density in pymetrix is normal: a bridge equation's and a MIDAS model's from the equation's forecast
variance plus the months filled by AR forecasts, a factor model's from the Kalman smoother. Nowcast errors are not
normal. Over 2008-09 and 2020 a quarter's error was many standard errors, and the errors of the quarters around
them are fat-tailed and often skewed (more large misses on the downside). A normal band is then too narrow in the
tails exactly where a band matters, and symmetric where the record is not. The same model's past errors, made as far
from their quarter's end as today's nowcast (a backtest by release day), say how wrong it has been.

## 2. Built: bands from past errors

`density.with_past_errors(errors, days=None)` returns the same nowcast with `bands="past errors"`. `errors` is a
`NowcastBacktest` (its errors at `days` from the quarter's end: `NowcastBacktest.errors(days)`, the nearest horizon
it has), a list or Series of errors (actual less nowcast), or `{period: errors}`.

The band is the nowcast plus the k_lo-th smallest error to the nowcast plus the k_hi-th smallest, with
k_hi = ceil((n + 1)(1 + c) / 2) and k_lo = n + 1 - k_hi for coverage c. Why these ranks and not interpolated
quantiles:

- They are split conformal's ranks (Vovk et al. 2005; Lei et al. 2018; `pymetrix.conformal` uses the same rule for a
  symmetric band) applied to each tail: if the n past errors and the next are exchangeable, each tail holds at most
  (1 - c)/2, so the band covers at least c, whatever the errors' distribution. Interpolated quantiles (numpy's
  default) have no such guarantee and undercover with 20 to 40 errors, the length of a typical backtest at one
  horizon.
- They need no estimate of a tail parameter. With 20 to 40 errors a Student t's degrees of freedom are barely
  identified (section 3).
- They are asymmetric when the record is, and carry the errors' mean (a bias) into the band, which is what a user
  reading "how wrong has this model been" expects. The point nowcast is not moved.
- They are easy to check by hand, and the tests do.

Costs, said in the documentation: the band needs at least 2/(1 - c) - 1 errors (19 for 90%, 9 for 80%) and is
refused with fewer; it is never wider than the largest error seen; time series errors are not exchangeable (breaks,
calmer and wilder periods), so the guarantee is a guide. The model's `se` is kept; the scores (`crps`, `pit`,
`log_score`) use the errors' empirical distribution around the nowcast (`log_score` through a Gaussian kernel
density, as `log_score_sample`). The summary's first note, the figure's title, the repr and the provenance (`bands`)
say which method made the band and from which errors. The default stays normal: changing it would change every
existing script's bands and needs a backtest the user may not have.

## 3. Proposed: a Student-t band

Fit a t to standardised errors (error / the nowcast's own `se` at the time), with the degrees of freedom by maximum
likelihood, and scale today's `se` by it. This keeps the model's own, time-varying spread, which section 2 does not
(one set of errors for every day at a horizon). It needs:

- each backtest nowcast's standard error, which `nowcast_backtest` does not keep today (it would call
  `nowcast_density` on each day: a bridge's delta method costs one equation forecast per missing month);
- a guard on the degrees of freedom: with 30 errors the likelihood is flat above 10 or so, so the estimate should be
  bounded (say 2.5 to 60) and its interval reported, or replaced by a profile choice over a small grid;
- the PIT and CRPS of a scaled t (already in `pymetrix.stats.density` for the skewed t that `QuantileBridge` uses).

Not built in this batch because of the first point (a change to the backtest's stored columns and its cost) and
because section 2 already answers the question most users ask.

## 4. Proposed: bands from the refresh store's own record

The refresh store holds each day's nowcast of each quarter; once a quarter is published its errors at each horizon
(day less the quarter's end) can be read from the store itself, so a refresh could make its bands from its own past
errors (`bands = "past errors"` in the specification, the horizon the nearest refresh day). Open points: the store's
days are irregular, so horizons must be binned (say by 15 days); the store needs `bands` and `band method` columns so
old and new rows are not mixed silently; until 19 quarters are published (about five years of refreshes) the band
must fall back to normal and say so.

## 5. Built: a dialog

**Estimate → Mixed frequency → Nowcast with bands…** (`NowcastBands`: model, data as known on the day, Band, a
backtest, days from the quarter's end, coverage) records `model.nowcast_density(...)` followed by
`.with_past_errors(backtest, days=...)` as one call, the first nested in the second (a dialog's call may chain on
another), or the density alone for a normal band. A nowcast backtest's window offers it under Next, and the GDP
nowcast demo uses it (an 80% band from 13 quarters' errors).
