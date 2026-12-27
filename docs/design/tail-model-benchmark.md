# Tail forecasts on a panel: pooling against simpler baselines

> **Status (26 December 2026).** Issue #33's benchmark, run on simulated panels; a run on real data waits for the
> financial-conditions panel (`fci_panel`, on the at-risk branch). The tool is `evaluate_tail_models`
> (`pymetrix.tail_evaluation`); the script is `benchmarks/tail_models.py`. **Decision: no new estimator is promoted.**
> The historical quantile stays the reference every tail model is scored against; the panel `at_risk` keeps its
> defaults (a dummy per country, no penalty).

## The question

A client application that reports growth at risk for many countries can fit each country alone, pool them (common
slopes, a fixed effect per country, as `at_risk` does on a panel), shrink the fixed effects towards each other
(Koenker's L1 penalty, the pooling strength), or skip regressions and read the quantile off history. Issue #33 asks
whether pooling or a new estimator earns its place against the simpler choices, scored the way a forecaster would
meet them: from past-only rolling origins, with countries that start late or publish late, and with the sampling
uncertainty of a short evaluation reported. It also asks that a set of adverse marginal percentiles not be read as the
probability of a joint scenario.

## What was built

- `evaluate_tail_models(data, outcome, regressors, origins=, horizons=, level=, penalties=, release_lags=)`: the
  historical quantile (each country's past targets), the pooled historical quantile, a quantile regression per
  country and the pooled regression (one per penalty), each re-estimated at every origin on the targets known by
  then, a country that publishes `lag` periods late conditioning on its data of `lag` periods before. Losses
  (the quantile loss), coverage (hit rates, Kupiec's test) and the decision use only the cells where every model
  forecast and the outcome is known; every other cell is counted by country and reason. Bands come from a
  moving-block bootstrap of the origins, keeping all countries of an origin together.
- `ev.joint()`: how often at least k countries breached together, against independence; and
  `joint_tail_frequencies(draws, thresholds)` for simulated draws of several variables: the marginal and joint breach
  frequencies, beside the product of the marginals.
- Tests: independent and correlated normal draws with identical margins give the same marginal frequencies and
  different joint ones (against SciPy's bivariate normal distribution function); each model's forecast rebuilt by hand
  at one origin; forecasts unchanged when every value after the origin is replaced (no leak), late releases and late
  starters recorded (`tests/test_tail_evaluation.py`).

## The benchmark

`python benchmarks/tail_models.py` (about 40 seconds): three simulated panels of 8 countries and 120 quarters, growth's
5% quantile moving with a financial-conditions index through the shocks' scale; 60 origins; horizons 1 and 4 (the
average of the next h quarters). The "difference" is the model's mean quantile loss less the historical quantile's
(negative is better), with its 90% band from 999 block bootstraps; a model "improves" only when its whole band is below
zero.

| Panel | h | Country | Pooled | Pooled, penalty 1 | Pooled, penalty 10 | Pooled historical |
|---|---|---|---|---|---|---|
| Common slope and scale (480 cells) | 1 | -0.023 improves | -0.029 improves | -0.028 improves | -0.020 improves | -0.004 keep |
| | 4 | 0.000 keep | -0.006 keep | -0.007 keep | 0.001 keep | 0.002 keep |
| Scales differ (480 cells) | 1 | -0.040 improves | -0.038 improves | -0.040 improves | -0.041 improves | -0.002 keep |
| | 4 | -0.014 improves | -0.017 improves | -0.016 improves | -0.007 keep | 0.006 keep |
| Half the countries start late, two publish late (302 and 290 cells) | 1 | -0.029 improves | -0.039 improves | -0.040 improves | -0.039 improves | -0.014 improves |
| | 4 | -0.005 keep | -0.018 improves | -0.026 improves | -0.032 improves | -0.021 keep |

The late-starting panel excluded 172 cells for too little history, 188 for no outcome and 8 for a regressor missing
at the origin; the others none. Hit rates (the share of cells below the forecast quantile, 5% if calibrated) were within about two binomial standard
errors of 5% in the first two panels (the historical quantile at h = 4 on the first, 7.1%, at the edge). On the
late-starting panel most models breached too often at four quarters (8 to 10%; the historical quantile 10.3%, and 8.3%
at one quarter) and the most-penalised pooled model too rarely (2.4%, too cautious).

## What it shows

1. **Conditioning helps, as it should here:** the data were made so the tail moves with the index, and at one
   quarter every regression beats the historical quantile in every panel. That only checks the tool finds a gain
   that is there.
2. **Pooling the slopes is not a reliable gain over country-by-country fits** when each country has a long history:
   the two are within each other's bands in the first two panels. It helps when half the countries have only 40
   quarters (the third panel), most at four quarters, where the country fits do not beat history at all.
3. **Pooling strength matters in both directions.** The countries' intercepts differ in every panel; a strong
   penalty (10), which pulls them together, gives back part of the gain on the long panels (the first at both
   horizons, the second at four quarters, where it no longer beats history), and does best, while becoming too
   cautious, when half the data are short. Penalty 1 is never far from no penalty.
4. **Pooling history without a model rarely helps**, and on a short sample its band crosses zero at four quarters.
5. **Sixty origins are few.** At four quarters most bands are about as wide as the differences; the bootstrap keeps
   countries together, so the bands include their common shocks.

## Decision

- **No new estimator.** Nothing here is an estimator pymetrix lacks: the pooled model is `at_risk`'s panel
  regression, the country model is `at_risk` on one country, and the gains that survive are those of conditioning,
  not of a new method. `evaluate_tail_models` is the evaluation tool the issue asked for, kept as experimental.
- **Retain the simpler methods as references.** Every tail model is scored against the historical quantile; the
  pooled regression's default stays no penalty, and the penalty a user's choice, to be justified by an evaluation
  like this one on their own data.
- **Pooling is for short samples.** Its advantage over country-by-country fits survived only where half the panel was
  short; the documentation says so rather than recommending it in general.
- **Joint scenarios come from joint draws.** A set of marginal at-risk quantiles is not a joint scenario's
  probability: with the same margins, correlated draws breach together ten times as often as independent ones in the
  test. Use `joint_tail_frequencies` on joint draws, and `ev.joint()` to check clustering in forecasts.

## Not done (owner's decision or later work)

- **Real data.** The same run on the at-risk branch's 20-country financial-conditions panel, once it merges, before
  any recommendation is made to a client; and with real-time vintages (`vintages=` in the issue's proposal: not
  built; `release_lags` covers fixed publication delays only, not revisions).
- **More models.** The at-risk distributions' scores (CRPS, log score) rather than one quantile's loss; the GARCH and
  BVAR-SV benchmarks of the at-risk branch on each country; Canay's fixed effects.
- **Multiple comparisons.** Five models against the reference at two horizons on one sample: the "improves" rule is a screen, not a test
  controlling the error rate across models (a model confidence set would be the next step).
