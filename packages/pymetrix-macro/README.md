# pymetrix-macro

The DSGE layer of pymetrix's modelling, as a plugin: rational-expectations models built on pymetrix's
equation-system engine.

- **Solution:** first order (Blanchard-Kahn checked), second and third order, OccBin and the OccBin filter,
  known-date regimes (foreseen or surprise), growth models, multi-country links.
- **Estimation:** Kalman-filter likelihood with analytic scores, the particle filter, Metropolis-Hastings, sequential
  Monte Carlo and NUTS; DSGE-VAR; identification (Iskrev); calibration to targets; moments; stability mapping.
- **Policy:** optimal policy (commitment, discretion), optimal simple rules, optimal control; parameter sweeps.
- **Model files:** Dynare (`.mod`, with its macro language) and IRIS (`.model`) files, pymetrix's own model text
  (`ModelSource`), and writers to Dynare, LaTeX and algebra.
- **Templates:** `new_keynesian`, `rbc`, `gap_model`, `qpm` (with the multivariate filter's labour block,
  `unemployment=True`) and `mvf` (the multivariate filter for potential output); `qpm`, `qpm_unemployment` and
  `mvf_annual` also in IRIS's syntax (`templates.model_file`).
- **A lab:** the exercise pack *Potential output: HP, the multivariate filter and real-time revisions* (Help →
  Exercises…), five exercises on a fictional country's simulated data.

It was part of pymetrix until 0.1.0a25. pymetrix itself keeps the engine: semi-structural models, their solution,
scenarios and stochastic simulation, which single-equation forecasts and systems are built on.

## Install

```bash
pip install "pymetrix[macro]"
```

It needs pymetrix 0.1.0a29 or later (as 0.1.0a4 did; 0.1.0a3 needed 0.1.0a28, 0.1.0a2 0.1.0a27, 0.1.0a1 0.1.0a26). `pymetrix[all]` installs it too.

`pymetrix-macro[fast]` adds numba, which compiles the Kalman filter's loops (as pymetrix's own `[fast]`).

## Old code and projects

Code written for pymetrix 0.1.0a25 and earlier works unchanged with the plugin installed: `from pymetrix import
read_mod, templates`, `from pymetrix.models.dynare import read_mod` and `from pymetrix.commands import LoadTemplate`
find the plugin's names, and projects keep their steps' IDs (`pymetrix:read_mod`, `pymetrix:load_template`). Without
the plugin, those names say how to install it, and a project step that needs it is kept, not run, and names it.

## In Python

```python
from pymetrix import Dataset
from pymetrix_macro import templates

nk = templates.new_keynesian()
nk.solve().irf(20).plot()                      # impulse responses
fit = nk.estimate(data, estimate=["rho", "sd_ei"])
posterior = fit.mcmc(draws=2000, chains=2)
```

## In the app

The Model menu's DSGE dialogs: Template model…, Import → Dynare file… and IRIS file…, Solution → Rational
expectations…, Second order… and OccBin…, Estimation (Calibrate, Estimate model, Metropolis-Hastings, Sequential
Monte Carlo, DSGE-VAR), Analysis (impulse responses, identification, stability mapping, state-space form, Kalman
filter, data contributions), Policy and Scenarios (sweeps).

## Licence

BSD-3-Clause, as pymetrix.
