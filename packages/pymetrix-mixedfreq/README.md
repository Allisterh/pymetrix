# pymetrix-mixedfreq (experimental)

Mixed-frequency econometrics for pymetrix: a quarterly (or monthly) behavioural process estimated from the annual
data it adds up to, instead of from a series interpolated first.

- **`MixedFrequencyRegression`**: y[t] = rho y[t-1] + x[t]'b + u[t] with quarterly regressors, annual values of y,
  AR(1) or white errors, distributed lags, fixed parameters, and noisy quarterly indicators of y (with ragged edges).
- **`MixedFrequencyECM`**: d y[t] = c + lambda (y[t-1] - beta'x[t-1]) + gamma'w[t] + u[t], with the long-run
  coefficients estimated or fixed.
- **Identification diagnostics**: profile likelihoods and a verdict per parameter (`identification()`), and a
  parametric bootstrap (`bootstrap()`).
- **Temporal aggregation of ARMA and VAR processes** (`aggregate_arma`, `aggregate_var`): the low-frequency process
  that a high-frequency one implies, for sums, averages and end-of-period values.
- **`AnnualTargetDFM`**: quarterly components of a total (GDP) that has only ever been measured annually, from the
  common factors of high-frequency indicators; the components add up to their annual values and to the total in every
  quarter (`example_economy()` simulates such an economy).
- **`MultiCountryBVAR`**: a VAR per country with an exchangeable prior (Jarocinski 2010) that pools the countries'
  slopes towards a common mean by an estimated tightness, with a prior-sensitivity report (`example_countries()`).
- **Example data** (`example_data()`): simulated annual consumption with quarterly income, remittances and an indicator.
- **A Monte Carlo experiment** (`recovery_experiment`): five ways to estimate a quarterly equation from annual data,
  with bias, RMSE and interval coverage, and their Monte Carlo standard errors.

The models are linear Gaussian state-space models. They run on pymetrix's time-varying engine, with a cumulator for
the annual sums: an annual value is the sum of its quarters, never the fourth quarter's value.

**Experimental.** Whether annual data identify quarterly dynamics depends on the data. Inference on an ECM's
adjustment speed from annual observations is not established in general. The results say so.

## Install

From a clone of the pymetrix repository:

```bash
pip install -e packages/pymetrix-mixedfreq
```

It needs the pymetrix release with extension API 1.22.

## Licence

BSD-3-Clause, as pymetrix.
