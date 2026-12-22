# Density-forecast evaluation: decisions

> **Status (21 December 2026).** Built for 0.1.0a31 on `feat/density-eval`: the general density-forecast evaluation of
> phase 2 in [growth-at-risk.md](growth-at-risk.md) (section 8). It adds PIT histograms with bands, tests of the PITs'
> uniformity, Knüppel's raw-moments test, Rossi and Sekhposyan's correct-calibration tests and Gneiting and Ranjan's
> weighted CRPS, in `pymetrix.stats.calibration` and on `Backtest`. What is built and how it is checked is in the help
> topic *Evaluating density forecasts* (`density-evaluation`), the guide and [../validation.md](../validation.md).
> This note records the owner's decisions where the published papers could not be read from the build environment.

## Decisions

**Decision 1 (owner, 21 December 2026): Rossi and Sekhposyan's asymptotic critical values.** One step ahead, over the
whole unit interval, `rossi_sekhposyan` uses the critical values of the limiting Brownian-bridge distributions:
Kolmogorov–Smirnov 1.22385, 1.35810 and 1.62762 at 10%, 5% and 1% (SciPy's `kstwobign`), and Cramér–von Mises
0.34730, 0.46136 and 0.74346 (the Cramér–von Mises limit). Beyond one step, or over part of the interval, they come
from a block multiplier bootstrap. **The published table (Rossi and Sekhposyan 2019, Table 1) is unchecked:** the
paper could not be reached when this was built. A value recalled from it without the paper (about 1.61, 1.34 and 1.22
for KS and 0.74, 0.46 and 0.35 for CvM) is within about 0.02 of these, but they should be checked against the
paper when it can be read.

**Decision 2 (owner, 21 December 2026): Knüppel's test on the standardised uniform.** `knuppel` takes the raw moments of
z = sqrt(12) (u - 1/2) by default (`transform="uniform"`; null moments 0, 1, 0 and 9/5), with the long-run covariance
computed about the null moments (Bartlett, no lags one step ahead and 2h beyond). The inverse-normal transform is
kept as `transform="normal"`, but in the Monte Carlo it rejects far too often in short samples. That the paper uses
the standardised uniform is unchecked against the paper.

**Decision 3 (owner, 21 December 2026): SciPy's private Cramér–von Mises limit.** The p-values of the Cramér–von Mises
statistic use SciPy's private `_cdf_cvm_inf` (the limiting distribution), falling back to `_cdf_cvm` at a very large
sample size if that name goes. Both are private, so a SciPy upgrade should be checked against
`tests/test_density_calibration.py`, which compares the p-values with SciPy's `cramervonmises`.

## References

Gneiting, T. and Ranjan, R. (2011). Comparing density forecasts using threshold- and quantile-weighted scoring rules.
Journal of Business and Economic Statistics 29(3), 411-422.

Knüppel, M. (2015). Evaluating the calibration of multi-step-ahead density forecasts using raw moments. Journal of
Business and Economic Statistics 33(2), 270-281.

Rossi, B. and Sekhposyan, T. (2019). Alternative tests for correct specification of conditional predictive densities.
Journal of Econometrics 208(2), 638-657.
