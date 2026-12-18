# pymetrix-ha

Heterogeneous-agent macro models for pymetrix: households that differ in income and wealth, as in Krusell and Smith
(1998) and the HANK models of Kaplan, Moll and Violante (2018). It wraps sequence-jacobian, the sequence-space
Jacobian method of Auclert, Bardóczy, Rognlie and Straub (2021), and returns pymetrix results with provenance:

- the steady state, with its distribution of wealth (Gini coefficient, wealth shares, Lorenz curve) and policies;
- block and general-equilibrium Jacobians;
- impulse responses as pymetrix `IRF` objects;
- decompositions of a response by channel (the direct and indirect effects of a monetary shock) and by group of
  households (wealth deciles, income states);
- nonlinear perfect-foresight transitions as a `Solution`.

It is a plugin because it brings numba, a large dependency that supports new Python versions late. It is not in
`pymetrix[all]`.

## Install

```bash
python -m pip install "pymetrix[ha]"                  # from PyPI
python -m pip install -e packages/pymetrix-ha         # in a clone of the pymetrix repository
```

It installs sequence-jacobian 1.0, numba, NumPy and SciPy. sequence-jacobian's release declares no dependencies of its
own, so the plugin declares them. numba compiles the household routines the first time they run in a session (a few
seconds).

## In the app

**Model → Heterogeneous-agent model…** picks an example (Krusell-Smith, or the one-asset or two-asset HANK model of
sequence-jacobian's notebooks), changes its calibration (`nA = 100, B = 5`, say), and computes the steady state, the
impulse responses, a decomposition by channel or by group of households, or a nonlinear transition. Each is a recorded
step, so the History and the script hold it. The results open with their views: the distribution and the policies,
the responses, the parts of a decomposition as stacked bars, the transition beside the linear one.

## In Python

```python
from pymetrix_ha.examples import hank_one_asset

hank = hank_one_asset(nA=200)                     # the model of sequence-jacobian's HANK notebook (500 points there)
ss = hank.steady_state()                          # ss.table(), ss.distribution_summary(), ss.plot(), ss.checks()
lin = hank.linearize(ss)                          # the general-equilibrium Jacobians G
lin.irf(20).plot()                                # a pymetrix IRF
d = lin.decompose("C", "rstar")                   # consumption by channel: r (direct), w, Div, Tax (indirect)
d.summary(); d.plot()
g = lin.distribution_response(shock="rstar")      # consumption by wealth decile
g.relative_plot()                                 # each decile's response, % of its own steady state
path = hank.solve(steady=ss)                      # the nonlinear transition (a Solution); path.linear beside it
```

The examples are `krusell_smith()`, `hank_one_asset()` and `hank_two_asset()`; keyword arguments change their
calibration. The standard blocks they are built from are documented with their parameters:

- `pymetrix_ha.households`: `one_asset()` (saving against income risk), `one_asset_labor()` (the one-asset HANK
  household, with hours), `two_asset()` (liquid and illiquid assets); `households.parameters("two_asset")` says
  what each parameter is.
- `pymetrix_ha.standard`: firms (`firm`, `sticky_price_firm`), Phillips curves (`nkpc`, `nkpc_steady`), Taylor
  rules (`taylor_rule`, `taylor_rule_nominal`), fiscal rules (`fiscal`, `fiscal_labor_tax`) and market clearing;
  `standard.parameters("taylor_rule")`.

Your own model takes sequence-jacobian's blocks:

```python
from pymetrix_ha import AR1, HAModel, households, standard

model = HAModel([households.one_asset(), standard.firm, standard.market_clearing_capital],
                calibration={"eis": 1, "delta": 0.025, "alpha": 0.11, "rho_e": 0.966, "sd_e": 0.5, "L": 1.0,
                             "nE": 7, "nA": 500, "amin": 0, "amax": 200},
                steady_state={"unknowns": {"beta": 0.98, "Z": 0.85, "K": 3.0}, "targets": {"r": 0.01, "Y": 1.0, "asset_mkt": 0.0}},
                equilibrium={"unknowns": ["K"], "targets": ["asset_mkt"]}, shocks={"Z": AR1(rho=0.8, sd=0.01)})
```

`steady_blocks=` solves the calibration on other blocks than the model's, as the HANK notebooks do (the Phillips curve
replaced by `w = Z / mu`).

sequence-jacobian reads a block's outputs from the text of its last `return` line:

- Return names, on one line. A returned expression is refused when the model is made, with the block named.
- Blocks defined in text run by `exec` have no source to read. Put them in a .py file, or run the text with
  `pymetrix_ha.blocks_from_source(text)`.

Every tolerance is passed to the library from `HAOptions`, whose defaults are sequence-jacobian 1.0.0's own. The
library's printing is kept in provenance.

## How it is checked

- **The notebooks' numbers.** With the notebooks' grids (`grids.agrid`):
  - Krusell-Smith: the household Jacobian `J['C']['r']` to 8 digits, the firm's Jacobian and their product, and the
    error at each Newton iteration of two transitions;
  - one-asset HANK: the untargeted goods market's residual and every Newton error of the 1% and 10% monetary shocks,
    as printed;
  - two-asset HANK: liquid wealth (1.04), the goods market's residual and every Newton error of two monetary shocks.
  The HANK checks take a minute and run with `PYMETRIX_HA_NOTEBOOKS=1`.
- **The library called directly.** Steady states, G, impulse responses and transitions equal sequence-jacobian's own
  calls (the two-asset model also the example it ships), to 1e-10 or better.
- **Decompositions** add up to the general-equilibrium response, to 1e-10; each channel is the library's household
  Jacobian times the input's path from G.
- **The distribution's summaries** (mean, median, Gini, top shares, mass at the borrowing limit) equal direct
  computations from the distribution.
- **Hand checks:** capital, wage and TFP from the calibration; the distribution's mass and sums; Walras' law; the
  stationary distribution as the eigenvector of Young's transition matrix; G by the notebook's chain rule.
- **The representative-agent limit.** sequence-jacobian's RBC model gives pymetrix's own first-order responses (QZ),
  to 1e-8, and its nonlinear transition equals pymetrix's perfect foresight, to 1e-10.

Without sequence-jacobian or numba, the tests are skipped.

License: BSD-3-Clause. sequence-jacobian is MIT; the examples and standard blocks adapt its notebooks
(THIRD-PARTY-NOTICES.md).
