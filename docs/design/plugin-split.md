# Splitting the core into plugins

> **Status (3 December 2026).** A proposal, refreshed. Built since October: the seasonal-adjustment split
> (`packages/pymetrix-seasonal`); with the EViews, R, heterogeneous-agent and other plugins there are nine packages
> in `packages/`. Decided: new domain toolkits start as plugins (`pymetrix-fiscal`, a text-as-data
> plugin), and the macro-modelling stack becomes `pymetrix-macro` after 0.1.0a24 (staged plan below). Left: one eager
> `scipy.stats` import that undid most of the lazy-import gain, and the macro split. Macro split, 6 December: stage 0
> (the fence, `tests/test_macro_fence.py`) and stage 1 (items 1 to 6) are done; stages 2 and 3 are done on a branch
> (`packages/pymetrix-macro`, extension API 1.16; see the staged plan), leaving stage 4, the first release.

Design note, 29 October 2026, refreshed 3 December 2026 · pymetrix 0.1.0a23 at `main` e5d38d7 (first version:
0.1.0a8 at 3266e7e) · a proposal. Measurements are reproducible with `scripts/dependency_map.py` and
`scripts/plugin_split_groups.py` (see "Method").

## Decisions

*Recorded 3 December 2026, from the owner.*

- **New domain toolkits start as first-party plugins**, not in the core:
  - `pymetrix-fiscal`: debt sustainability analysis, deterministic and stochastic, cyclically adjusted balances and,
    later, financial programming. Being scoped in `docs/design/debt-sustainability.md` (branch `design/dsa-mvf`).
    What it needs from the core is under "What `pymetrix-fiscal` needs from the core".
  - a text-as-data plugin (a possible collaboration).
- **The macro-modelling stack (group B) becomes `pymetrix-macro` after the 0.1.0a24 release.** The multivariate filter
  (potential output; `docs/design/multivariate-filter.md`, same branch) and a QPM template join it. The staged plan is
  under "`pymetrix-macro`: a staged plan".
- **The core keeps what most users need and what is entangled with core internals.** Applied to group B, this keeps
  the equation-system engine (semi-structural models, their solution, scenarios and stochastic simulation) in the
  core, because single-equation forecasts, systems and the EViews plugin are built on it; see group B.

## The question

The core package has roughly doubled since October: from 231 modules and about 73,000 lines to 381 modules and
about 148,000. Would moving advanced components into plugins (like `pymetrix-finance` and `pymetrix-labbook`) make
pymetrix faster or easier to maintain, and what would it cost users who install it?

## Short answer

Unchanged in substance from October; the numbers have moved.

- **Speed:** splitting still gains little. Code that is installed but not imported costs nothing, and the heavy
  libraries outside the base stack (statsmodels, matplotlib, scikit-learn, arch, linearmodels, Qt, Java, numba) still
  load only when first used. `import pymetrix` now imports 225 of pymetrix's own modules, whose own code takes 0.5 to
  0.7 s; the whole macro stack is about 0.1 s of that. One eager `scipy.stats` import, added on 29 November, costs
  0.4 to 0.55 s on its own: restoring the lazy import is worth four times a macro split.
- **Maintenance:** splitting helps where a component has its own audience, release pace or heavy dependencies. The
  macro stack now has the first two (it is over a fifth of the core's growth, 105 test files touch it, and the
  multivariate filter and QPM work will add to it), so it moves, after preparation. Size alone is still not a
  reason.
- **Installation:** the cost is known from nine plugins: one more wheel, version pins, and help wired through the
  plugin. A missing plugin gives an install message, not an error. One gap: `[all]` installs libraries but no
  plugin, so "one command" needs the plugins added to it.

Recommendation, in order (details under "Recommendation"):
1. Restore the lazy `scipy.stats` import and guard it with a test.
2. Build `pymetrix-fiscal` and the text-as-data plugin as plugins from the start; add what they need to
   `pymetrix.extension` (API 1.13).
3. Prepare the macro split in the core now (no user-visible change); move it to `pymetrix-macro` after 0.1.0a24.
4. Keep the rest in the core, including nowcasting, which has grown sevenfold.

## What the core is now

| Measure | October 2026 | December 2026 |
|---|---|---|
| Modules | 231 | 381 |
| Lines | 72,804 | 148,328 |
| Source size (`.py` files) | 5.0 MB | 8.0 MB |
| Test files (`tests/test_*.py`) | not measured | 410 (74,833 lines) |
| `import pymetrix`, warm cache (`-X importtime` total) | 1.2 to 1.3 s | 1.50 to 1.90 s |
| `import pymetrix`, cold cache (`-X importtime` total) | 3.2 to 3.4 s | 2.04 to 2.38 s |
| Modules loaded by `import pymetrix` | 1,427 | 1,405, of which 225 are pymetrix's own |

The October and December timings are from different machines (see "Method"); compare within a column. The fall in
the cold time is the machine, not the code: on the same machine the code is slower than it should be (below).

Third-party libraries by number of pymetrix modules that import them (eager = at module import, lazy = inside a
function):

| Library | Modules (Oct → Dec) | Eager (Dec) | Note |
|---|---|---|---|
| numpy | 127 → 206 | 194 | base |
| pandas | 119 → 187 | 163 | base |
| scipy | 77 → 85 | 56 | base; 68 modules now take `scipy.stats` and `scipy.signal` through `pymetrix._lazy` |
| pyarrow | → 4 | 3 | now a base dependency (Parquet, `pymetrix.io`); pandas imports it anyway |
| statsmodels | 5 → 6, and 9 more by name | 0 | through `pymetrix.adapters` (`require("statsmodels.tsa...")`) |
| matplotlib | 6 → 11 | 0 | only when a figure is made |
| PySide6 | 9 → 33 | 10 | the app only (`pymetrix.ui`); eager only inside `ui` |
| numba | → 1 | 1 | `models._kalman_kernels`, itself imported only when the compiled Kalman filter is used (`[fast]`) |
| arch, linearmodels, scikit-learn, LightGBM, XGBoost, shap | by name, through `pymetrix.adapters` | 0 | optional extras |
| openpyxl, python-docx, ipywidgets, qtconsole, jedi, pyflakes, IPython | 1 or 2 each | 0 | optional features |
| JPype (JDemetra+) | 2 → 0 | | moved to `pymetrix-seasonal` |

### Where the import time goes

Measured with the core-only environment (no optional extras), Python 3.13.18, NumPy 2.5.5, pandas 3.1.1,
SciPy 1.18.1, on Linux, four cold runs (page cache dropped before each) and four warm runs of
`python -X importtime -c "import pymetrix"`. Cumulative times, cold:

| Import | Time, cold | Time, warm | Pulled in by |
|---|---|---|---|
| `pymetrix.estimation` | 0.96 s | 0.72 s | `pymetrix` |
| … `scipy.stats._stats_py` (most of `scipy.stats`) | 0.35 to 0.43 s | 0.35 s | `estimation.methods`: `from scipy import stats as sps`, eager |
| pandas | 0.40 to 0.50 s | 0.27 to 0.34 s | `data.dataset` (needed) |
| `scipy.special` (with `scipy.linalg`) | 0.24 s | 0.12 s | `estimation.families` (`expit`, `ndtr`; needed for any estimate) |
| `scipy.optimize` | 0.09 to 0.13 s | 0.07 to 0.09 s | `scipy.stats`, and `estimation.methods` (`least_squares`) |
| pyarrow | 0.05 to 0.06 s | 0.04 s | pandas, through its compatibility layer |
| pymetrix's own modules (self time, 225 modules) | 0.54 to 0.72 s | 0.45 to 0.61 s | of which group B 0.11 s, E 0.05 s, J 0.03 s, C 0.02 s, the rest under 0.02 s each |

**Was the lazy `scipy.stats` step done?** Yes, then undone. `pymetrix._lazy` exists and 68 modules use it, but
`estimation.methods` gained `from scipy import stats as sps` on 29 November (c6da14a, the Wald and F tests of a
restricted fit: two calls, `sps.chi2.sf` and `sps.f.sf`). Since `estimation` is imported by `pymetrix`, this loads
`scipy.stats` again. Replacing that line with `from .._lazy import stats as sps`, in a scratch copy:

| | Cold (3 interleaved pairs) | Warm (4 pairs) |
|---|---|---|
| as on `main` | 2.05 to 2.30 s | 1.39 to 1.58 s |
| with the lazy import | 1.60 to 1.73 s | 1.01 to 1.19 s |

so 0.4 to 0.55 s, more than the whole macro stack's import (0.11 s cold) would save by moving. Nothing guards it:
no test checks that `import pymetrix` leaves `scipy.stats` unloaded.

**What dominates now:** pandas (0.4 to 0.5 s cold), pymetrix's own 225 modules (0.5 to 0.7 s, grown from "well under
0.5 s" with the module count) and, until it is fixed, `scipy.stats`. The own-module time grows because
`pymetrix/__init__.py` imports every feature module to re-export its names (443 names in `__all__`); a lazy
`__getattr__` for the re-exports, as `_FINANCE` and `_SEASONAL` already do for the plugins, would cut most of it,
with or without a split. It needs care: importing a module registers its `@api` calls and views, which projects
and the app rely on.

## Dependency map of the candidates

For each candidate group:
- **Into the group:** core modules that import it, eager or lazy; each one has to change if the group moves. Also
  the names `pymetrix/__init__.py` re-exports from it (each needs a lazy stub) and modules that name its recorded
  calls as strings (a dialog's `make_call("pymetrix:...")`), which imports do not show.
- **Group uses:** how many core modules the group imports; each becomes a public interface the core must keep.
- **Tests:** files under `tests/` that import the group, directly or through a name `pymetrix` re-exports (some test
  other things too).

Sizes, October against December:

| Group | October 2026 | December 2026, same modules | December 2026, group as drawn below |
|---|---|---|---|
| A. Seasonal adjustment | 3 modules, 947 lines | moved: 728 lines in the plugin | 3 modules, 482 lines left in the core |
| B. Macro modelling | 26 modules, 7,822 lines | 48 modules, 23,295 lines | 54 modules, 24,572 lines |
| C. Advanced VARs | 10 modules, 2,480 lines | 10 modules, 3,004 lines | 15 modules, 4,872 lines |
| D. Causal inference | 5 modules, 1,761 lines | 5 modules, 1,874 lines | the same |
| E. Mixed frequency and nowcasting | 6 modules, 1,274 lines | 6 modules, 2,646 lines | 22 modules, 8,861 lines |
| F. The desktop app | 17 modules, 6,841 lines | | 42 modules, 16,437 lines |
| G. Surveillance (new) | | | 3 modules, 1,588 lines |
| H. GETS and indicator saturation (new) | | | 3 modules, 1,593 lines |
| I. Specification sensitivity (new) | | | 2 modules, 1,386 lines |
| J. Microeconometrics (new) | | | 18 modules, 8,103 lines |
| K. Machine-learning back ends (new) | | | 5 modules, 1,195 lines |

### A. Seasonal adjustment with external engines: done

| Modules | Lines | Extra dependencies |
|---|---|---|
| in the core: `seasonal`, `jdemetra` (a forwarding stub), `commands.seasonal` | 482 | statsmodels (lazy, STL), dateutil (lazy) |
| in `packages/pymetrix-seasonal` | 728 | JPype and Java (JDemetra+), the X-13 binary |

- **Into the group:** `pymetrix` (two names, eager), `commands` (eager), `data.dataset` and `data.derived` (lazy).
- **Group uses:** 12 core modules, as in October.
- **State:** as built in November (see "Recommendation", item 2 of October's list, kept below). The open item then,
  the rjd3tramoseats job on every PR, is closed: `jdemetra-reference.yml` runs on a pull request only when it touches
  `packages/pymetrix-seasonal/`, the core modules the plugin builds on or the workflow, plus weekly and on demand
  (docs/releasing.md).

### B. Macro modelling (DSGE and semi-structural)

| Modules | Lines | Extra dependencies |
|---|---|---|
| `models.*` (43 modules, was 21), `sweeps`, 9 dialog modules (`commands.occbin`, `perturbation`, `policy`, `sweeps`, `model_irf`, `model_source`, `model_tools`, `sensitivity`, `contributions`), `ui.model_editor_qt` | 24,572 | none required. numba optional (`[fast]`, the compiled Kalman filter); matplotlib lazy; PySide6 only in the model editor |

What is in it now, beyond October's list:
- **Solution and simulation:** first-order rational expectations (`linear`), perfect foresight (`perfect_foresight`),
  second and third order (`perturbation`, `third_order`), OccBin and the OccBin filter (`occbin`, `occbin_filter`),
  foreseen and surprise regime changes (`regimes`), stochastic simulation (`stochastic`), conditional plans
  (`plans`), growth models (`growth`), multi-country links (`links`: foreign variables and world aggregates, as in a
  GVAR).
- **Estimation:** Kalman-filter likelihood and scores (`estimation`, `kalman_score`, compiled kernels in
  `_kalman_compiled`/`_kalman_kernels`), particle filter (`particle`), Metropolis-Hastings and sequential Monte Carlo
  (`bayes`), NUTS (`bayes_nuts`, on the core's `nuts`), DSGE-VAR (`dsge_var`), identification (`bayes`:
  `Identification`), stability mapping (`sensitivity`), calibration (`calibrate`), moments (`moments`).
- **Policy:** optimal policy and simple rules (`policy`), optimal control (`control`), sweeps and scenario sets
  (`sweeps`).
- **Model files:** Dynare with its macro language (`dynare`, `dynare_macros`), IRIS (`iris`), EViews and FRB/US XML
  (`eviews`, 2,151 lines), the model-file text format and its checks (`source`), writers to Dynare, LaTeX and
  algebra (`writers`), templates (`templates`).
- **The heterogeneous-agent link:** `pymetrix-ha` (now a plugin) imports `models.solvers.ModelError` and
  `models.solution.Solution`, and gives its impulse responses as `var.IRF`; it does not use the rest of the stack.

**Into the group** (18 core modules; 6 with an eager import):
- eager:
  - `pymetrix`: 57 names from 19 of the group's modules;
  - `commands`: the 9 dialog modules;
  - `commands.builtin`: `models` (for `Model`);
  - `toolkit`: `models.solvers` (`ModelError`, `PeriodSystem`);
  - `views` and `ui.render`: `models` (for `Solution`).
- lazy:
  - `views`: 22 imports from the group (each model result's views);
  - `commands.builtin`: `models.bayes`, `dynare`, `regimes`, `solvers`, `templates`;
  - `estimation.fitted`, `estimation.timeseries`, `estimation.forecast_paths`: `Model`, to forecast an equation
    dynamically by solving it as a one-equation model (`Model([fit]).solve(...)`, with draws for its bands);
  - `systems`: `Model` (`FittedSystem.model()`);
  - `estimation.bayes_equation`: `models.bayes` and `models.bayes_nuts` (the shared samplers);
  - `bvar`: `models.bayes.monte_carlo_errors`;
  - `statespace`: `models` (the compiled Kalman filter) and `models.decompose`;
  - `var`, `var_decompositions`, `historical_extra`: `models.decompose`;
  - `exercises`: `models.source`, `dynare`, `iris`; `ui.qt`: `ui.model_editor_qt`.
- by name, not import: `extension` serves 15 names from `models.eviews` and `models.source` to plugins (the EViews
  expression parser, `Diagnostic`, `line_and_column`); `codec.FIELD_ALIASES` names `models.model:ModelEquation` and
  `models.system:SystemEquation`; `commands.builtin` names two of the group's recorded calls.
- first-party plugins: `pymetrix-eviews` (`Model`, `ModelSource`, `models.eviews.FUNCTIONS`), `pymetrix-ha`
  (`models.solvers`, `models.solution`).
- **Group uses:** 50 core modules (was 34), including `expr` and its compiler, `estimation`, `var`, `bvar`,
  `statespace`, `systems`, `forecasting`, `figures`, `data.sample`, `nuts` and the registries.
- **Tests:** 105 files, 22,650 lines.

**The two preparatory steps October named have not been done:**
- `models.solvers` is still imported eagerly by `toolkit`, and the MCMC sampler and its diagnostics are still in
  `models.bayes`, imported (lazily) by `estimation.bayes_equation` and `bvar`. `nuts` is already core. (Done since:
  they are in `pymetrix.mcmc`; `models.solvers` stays with the engine. See the staged plan.)
- The Model-menu dialogs are still in `commands.builtin`: 15 of them, 1,243 lines (Solve, Forecast from estimated
  model, Calibrate, Check, Import Dynare, Import IRIS, Rational expectations, Template, State-space form, Kalman
  filter, Estimate model, Estimate DSGE-VAR, Metropolis-Hastings, Sequential Monte Carlo, Identification). New model
  dialogs since October did go into their own modules (the nine above), so the pattern is followed for new work.

**Found in this review: the semi-structural `Model` is core functionality.** An equation's dynamic forecast with
non-linear functions of its dependent variable, or with simulated bands, is solved as a one-equation `Model`;
`FittedSystem.model()` builds one; the EViews plugin translates programs into `Model` and `ModelSource`; FRB/US and
EViews models read into it. So the whole of `models.*` cannot leave the core without the core's equation forecasts
depending on a plugin. The seam is inside `models`:

| Stays in the core: the equation-system engine | Moves to `pymetrix-macro` |
|---|---|
| `model`, `system`, `solvers`, `solution`, `scenario`, `ordering`, `fast`, `stochastic`, `perfect_foresight`, `plans`, `decompose`, `safe_eval`, `covariance`, `eviews`, `_kalman_compiled`, `_kalman_kernels`: 16 modules, 7,346 lines | `linear`, `perturbation`, `third_order`, `occbin`, `occbin_filter`, `regimes`, `estimation`, `kalman_score`, `particle`, `bayes`, `bayes_nuts`, `dsge_var`, `measurement`, `moments`, `calibrate`, `growth`, `links`, `policy`, `control`, `sensitivity`, `dynare`, `dynare_macros`, `iris`, `source`, `writers`, `templates`: 26 modules, 14,906 lines; with `sweep`, the 7 DSGE dialog modules, the 12 DSGE dialogs in `commands.builtin` (803 lines) and the model editor, about 17,000 lines |

No kept module imports the moving part eagerly (the kept set is closed under eager imports). The engine reaches the
DSGE side through 14 lazy imports, in `model` (6: `linearize`, `steady_state`, `calibrate`, `estimate`, `dsge_var`,
`identification`, `in_logs` and multi-entity links), `stochastic` (3), `perfect_foresight`, `plans`, `decompose` (1
each, all for `regimes=`) and `eviews` (2: `source`'s diagnostics and the `Template` class). Those become a hook the
plugin fills, or move into the core (below). The compiled Kalman kernels stay with `statespace`, which uses them.

- **Assessment:** split, after preparation. It is now the largest and fastest-growing part of the core (a sixth of
  its lines; its tests, 1,652 in 105 files, take 5.5 minutes on four workers), it has its own audience (Dynare and
  IRIS users, modelling teams) and the decided additions (the multivariate filter, a QPM template) belong to it. The
  entanglement is real but mostly lazy and concentrated in four places: `pymetrix/__init__`, `views`,
  `commands.builtin` and the engine's DSGE methods.

### C. Advanced VARs

| Modules | Lines | Extra dependencies |
|---|---|---|
| October's ten (`bvar_sv`, `tvpvar`, `ms_var`, `favar`, `quantile_var`, `varma`, `panelvar`, `identification_extra`, `proxy`, `vecm_restrictions`) and `ms_var_bands`, `ms_var_em`, `bvar_hierarchical`, `zerosign`, `commands.var_extra` | 4,872 | none |

- **Into the group** (9 modules, 3 eager): `pymetrix` (16 names), `commands` (eager); `var` (eager for
  `identification_extra`, lazy for `panelvar`, `proxy`, `zerosign`); lazy in `views` (9), `commands.builtin` (5),
  `bvar` (`bvar_hierarchical`, for `GLP`), `girf`, `historical_extra`, `vecm`.
- **Group uses:** 25 core modules (was 10), now including `bootstrap`, `girf` and `var_decompositions`.
- **Tests:** 20 files, 3,233 lines.
- **Assessment:** keep, as in October. `var` and `bvar` import into it, it imports `var`'s internals, and it adds
  no dependency.

### D. Causal inference

| Modules | Lines | Extra dependencies |
|---|---|---|
| `treatment`, `staggered`, `synthdid`, `spatial`, `commands.treatment` | 1,874 | none |

- **Into the group:** `pymetrix` (20 names), `commands` (eager), `views` (lazy).
- **Group uses:** 17 core modules (was 13). **Tests:** 6 files.
- **Assessment:** keep. Unchanged in shape; still the cleanest boundary with no reason to move.

### E. Mixed frequency and nowcasting

| Modules | Lines | Extra dependencies |
|---|---|---|
| `midas`, `nowcast`, `nowcast_backtest`, `nowcast_tracking`, `nowcast_masks`, `nowcast_refresh`, `nowcast_quantile`, `nowcast_targeted`, `nowcast_weekly`, `nowcast_components`, `release_calendar`, `vintages`, `mfbvar`, `tcodes`, `disaggregation`, `reconciliation` and 6 dialog modules | 8,861 (was 1,274) | statsmodels (lazy, `DynamicFactorMQ`), scikit-learn (lazy, by name: `nowcast_targeted`'s lasso) |

- **Into the group** (6 modules, 2 eager): `pymetrix` (40 names), `commands` (eager); lazy in `views` (13),
  `data.dataset` (`nowcast`), `heatmap` and `commands.surveillance` (`release_calendar`, `nowcast`).
- **Group uses:** 37 core modules (was 21): `bvar` (for `mfbvar`), `connectors` and `ext.connectors` (for
  `vintages`), `estimation.quantile`, `growth_at_risk`, `forecasting`, `stats.density`, `stats.evaluation` and the
  recording internals (`_api`, `_capture`, `_serial`, `calls`, `codec`).
- **Tests:** 29 files, 7,842 lines; 547 tests, 1.9 minutes on four workers. The `pymetrix-nowcast` console script
  (`nowcast_refresh`) is a core entry point.
- **Assessment:** keep. It has grown sevenfold, but every addition leans further on the core (forecast evaluation,
  connectors, vintages, BVARs, quantile regression), it adds no dependency the core does not already use, and
  central-bank users, the core's main audience, expect it. If it gains a dependency of its own (a scheduler, a
  database for vintages), revisit.

### F. The desktop app (for comparison)

| Modules | Lines | Extra dependencies |
|---|---|---|
| `ui.*` (42 modules, was 17) | 16,437 | PySide6, shiboken6, qtconsole, jedi, pyflakes, IPython, ipywidgets, traitlets |

Nothing in the core imports `pymetrix.ui`; the launcher is `pymetrix_app` (194 lines). Qt is an optional extra. The
app is separated in practice, and it serves every plugin's dialogs and panels; moving it changes nothing for users.
**Keep.**

### G. Surveillance: heatmaps and clusters (new)

| Modules | Lines | Extra dependencies |
|---|---|---|
| `heatmap`, `clusters`, `commands.surveillance` | 1,588 | matplotlib (lazy) |

- **Into the group:** `pymetrix` (7 names), `commands`, `views` (lazy).
- **Group uses:** 16 core modules, including `nowcast`, `release_calendar`, `factors` and `filters`.
- **Assessment:** keep. Small, no dependencies, and built on the nowcasting group.

### H. GETS and indicator saturation (new)

| Modules | Lines | Extra dependencies |
|---|---|---|
| `gets`, `interventions`, `commands.model_selection` | 1,593 | statsmodels (lazy, by name: `SARIMAX` for transfer functions) |

- **Into the group:** `pymetrix` (8 names), `commands`, `views` and `arima` (lazy).
- **Group uses:** 25 core modules, including `estimation.direct`, `estimation.methods`, `expr.rows` and
  `stats.equation_tests`: the estimator's internals.
- **Assessment:** keep. It is the core's equation estimator used many times over.

### I. Specification sensitivity (new)

| Modules | Lines | Extra dependencies |
|---|---|---|
| `sensitivity`, `commands.specification` | 1,386 | none |

- **Into the group:** `pymetrix` (7 names), `commands`, `views` (lazy).
- **Group uses:** 19 core modules: `var`, `vecm`, `projections`, `estimation.lag_search`, `stats.equation_tests`,
  `threads`, `_processes`.
- **Assessment:** keep. It re-runs the core's own estimators; the bootstrap engine it shares (`bootstrap`, 751 lines)
  is the band engine of VARs and VECMs and is core by any reading.

### J. Microeconometrics (new): discrete choice, survival, DML, forests

| Modules | Lines | Extra dependencies |
|---|---|---|
| `clogit`, `clogit_effects`, `nested_logit`, `mixed_logit`, `iia`, `choice_margins`, `_choice`, `survival`, `parametric_survival`, `dml`, `causal_forest`, `shiftshare`, `interactive_fe`, `ml_conformal`, `ml_explain`, `_micro`, `commands.micro`, `commands.learners` | 8,103 | scikit-learn, shap, statsmodels (all lazy, by name through `pymetrix.adapters`) |

- **Into the group** (4 modules, 2 eager): `pymetrix` (36 names), `commands`; lazy in `views` (12) and
  `ext.sklearn`.
- **Group uses:** 19 core modules, mainly `estimation.design`, `estimation.params`, `estimation.numdiff`, `expr`,
  `ext.sklearn` and `adapters`.
- **Tests:** 19 files, 4,370 lines.
- **Assessment:** keep for now. Of the new groups it is the only one with an audience of its own (applied micro)
  and a clean boundary (two eager importers), so it is the next candidate after B. But its dependencies are the
  `[ml]` extra's, already optional and loaded by name, so a split would not lighten an install. Revisit if it takes
  on heavy dependencies (pyfixest, doubleml, PyTorch) or a separate maintainer.

### K. Machine-learning back ends (new, for comparison)

| Modules | Lines | Extra dependencies |
|---|---|---|
| `ext.sklearn`, `ext.boosting`, `adapters.sklearn`, `adapters.lgbm`, `adapters.xgb` | 1,195 | scikit-learn, LightGBM, XGBoost (lazy, by name) |

The learners (`Lasso`, `RandomForest`, `LightGBM`, ...) are estimation methods of `Equation`, registered like
`OLS`; the heavy libraries are already optional. **Keep.**

## What a split costs, and how to contain it

| Risk | How to contain it |
|---|---|
| Users don't know which plugin to install | Every moved feature keeps a stub in the core that raises the install message, as `X13` and `TramoSeats` do (`pymetrix.__getattr__`, `pymetrix.jdemetra`). One extra per plugin (`[finance]`, `[seasonal]`, ... and `[macro]`). **Not yet as October proposed:** `[all]` lists libraries only, no plugin. Add the first-party plugins without heavy dependencies to it (finance, lab book, guide, seasonal, EViews, macro, fiscal; not `[ha]`, which brings numba, nor `[r]`), so one command still installs everything. |
| Saved projects and scripts name moved classes | Built for seasonal and working: a step whose plugin is missing is kept as written (`commands.missing`, `PluginUnavailable`). Classes that `pymetrix` exports are saved as `pymetrix:Name`; `codec.type_name` finds them through `pymetrix.__dict__`, so it must also look in the lazy-name table, or new saves change their type names. Other moved classes get a `codec.TYPE_ALIASES` entry (`pymetrix.models.linear:LinearSolution` → `pymetrix_macro.linear:LinearSolution`). Moved call and dialog IDs keep their `pymetrix:` names, and a table in the core maps them to `pymetrix-macro` for the install message. A test round-trips a project saved before the move. |
| Version skew between core and plugin | Each plugin pins the core in its `pyproject.toml` and names its extension API in `PluginInfo.api`; Help → Plugins marks an unsupported API as unavailable and names the fix. (`PluginInfo.requires` lists the plugin's libraries, not the core.) Release the macro plugin in step with the core until the extension API stops changing. |
| The core's internals become a public interface | Plugins import only from `pymetrix.extension` and `extension.STABLE`. **Not yet enforced for first-party plugins:** `pymetrix-ha` imports `_capture`, `threads`, `var`, `models.solvers` and `models.solution`; `pymetrix-eviews` imports `models` and `models.eviews`; `pymetrix-assistant` imports `disclosure`, `wording`, `schema` and `views`; three plugins import `io.registry`. A test over `packages/*/src` that fails on anything else, with an explicit allow-list for today's exceptions, stops the list growing. |
| `import pymetrix` re-exports would break | Keep the names in the core's `__all__` as lazy stubs (`__getattr__`), as `_FINANCE` and `_SEASONAL` do: 57 names for B. |
| Releases get more wheels | Ten packages are released today, one workflow run each (`release.yml`, a package chosen per run). A new plugin adds one option there, and a pending trusted publisher on PyPI (environment `pypi`) and TestPyPI (environment `testpypi`) before its first run (docs/releasing.md). |
| Help, how-to pages and docs | A moved feature's help topics are registered by the plugin (`add_help_topic`); the docs site imports the help topics, so `scripts/build_docs_site.py` and the `docs` workflow must install the plugin, or its topics drop off the site. The how-to pages on Dynare, IRIS and EViews models stay in the core with an install line. |
| Tests that span the boundary | Plugin tests run in the full job with every plugin installed, and in the plugin's own job; the no-extras and installed-wheel jobs check the core without them. The equation forecasts that use `Model` stay in the core, with the engine. |

## Packages by audience, extras by dependency

*Added 2 November 2026, after discussion with the project lead.*

![The core and its add-ins, built and planned: audience, functionality and added dependencies](pymetrix-structure.png)

*Drawn by `scripts/make_structure_figure.py` in November 2026; it predates the EViews, R and heterogeneous-agent
plugins and the December decisions, which the table below has.*

Split by audience and dependency, not by how advanced a feature is. Separate "basic" and "advanced" packages for one
field would leave users unsure which they need, make every feature a judgement call, and tie the two packages
together, since advanced code calls the basic code. Instead, one package per audience, with optional extras for
heavy dependencies:

| Package | Contents | Extras | State (December 2026) |
|---|---|---|---|
| core | data and connectors, estimation, VARs, forecasting and nowcasting, the equation-system engine (semi-structural models, their solution, scenarios and stochastic simulation), reports, the app | none beyond today's | |
| `pymetrix-labbook` | the research lab book | `[audit]`: mcp | built |
| `pymetrix-seasonal` | X-13, JDemetra+/TRAMO-SEATS (group A) | `[jdemetra]`: JPype, Java | built |
| `pymetrix-finance` | as now | `[interactive]`: plotly; `[full]`: the libraries below | built |
| `pymetrix-ha` | heterogeneous-agent models by sequence-jacobian | none (sequence-jacobian and numba are its dependencies) | built; on PyPI (0.1.0a1, 21 December 2026) |
| `pymetrix-eviews`, `pymetrix-r`, `pymetrix-timeseriesdesk`, `pymetrix-guide`, `pymetrix-assistant` | EViews workfiles and programs; R scripts translated; TimeSeriesDesk databases; guided case studies; an outside assistant in the app | | built |
| `pymetrix-macro` | DSGE and rational-expectations solution, OccBin, regimes, model estimation (Kalman, particle, MH, SMC, NUTS), DSGE-VAR, identification, optimal policy and control, sweeps, Dynare and IRIS files (group B, less the engine); then the multivariate filter and a QPM template | `[jax]`; `[full]`: the libraries below | decided: after 0.1.0a24 |
| `pymetrix-fiscal` | debt sustainability analysis (deterministic and stochastic), cyclically adjusted balances, later financial programming | none | decided: a plugin from the start |
| text-as-data (name open) | text as data for economists | its own (tokenisers, language models), as extras | decided: a plugin from the start |

Two rules for the extras:

- **JAX is a back end, not a feature.** `solver="jax"` (or `"auto"`) makes the same solve, estimation or sampler
  faster; everything works without it, and every JAX path is tested against the NumPy one to tight tolerances.
  The plugin enables 64-bit floats (`jax_enable_x64`), since 32-bit is too coarse for econometrics. CPU on every
  platform; GPU mainly on Linux.
- **One figure system.** Figures stay recorded, replayable and drawn by matplotlib in the app and reports. An
  interactive library is another way to draw the same figure (`fig.to_plotly()`, for notebooks and HTML reports),
  not a second figure system. Interactive charts in the app would need QtWebEngine, which is large: not for now.

### JAX: set-up and hardware

- **CPU, any platform:** `pip install jax`; native wheels for Linux, Windows and Apple Silicon. This is the default.
- **NVIDIA GPU:** `pip install "jax[cuda12]"`, on Linux (on Windows, through WSL2).
- **Apple Silicon GPU:** not usable for this. Apple's `jax-metal` plugin is experimental and lags JAX releases, and
  the Apple GPU has no 64-bit floats; MLX, Apple's own framework, has the same limit. On a Mac, JAX runs on the CPU.
  (Check `jax-metal`'s current state before relying on this: it changes quickly.)
- **In pymetrix:** `pip install "pymetrix-macro[jax]"`; the plugin turns on 64-bit floats.

Most of the benefit needs no GPU:

- **Exact derivatives (autodiff):** they make HMC/NUTS sampling possible and give exact Hessians for standard
  errors, in place of finite differences. On any CPU; the main gain.
- **Compilation (JIT):** loop-heavy code (Kalman filters, model solves, likelihoods) often runs many times faster
  than plain NumPy, on a CPU.
- **Many at once (`vmap`):** many chains, sweeps or simulations in one compiled call; helps on a multi-core CPU.

A GPU adds most to massively parallel work: particle filters with many particles, thousands of chains, very large
models. For typical central-bank models on a laptop, CPU JAX captures most of the benefit, Apple Silicon included;
the heaviest jobs can go to a cloud Linux machine with a GPU.

### Capabilities that extra dependencies would add

The core already has the FRED, SDMX and World Bank connectors and a JAX switch (`pymetrix.backend`). The gaps:

| Area | Library | What it adds | Where |
|---|---|---|---|
| Macro modelling | JAX with NumPyro or BlackJAX | HMC/NUTS estimation of DSGE models and BVARs; exact derivatives for standard errors; fast particle filters for nonlinear models | `pymetrix-macro[jax]` |
| | sequence-jacobian | heterogeneous-agent (HANK) models by the sequence-space Jacobian | built as `pymetrix-ha` |
| | JAX | global solution methods (time iteration, projection, neural-network policy functions) beyond OccBin | `pymetrix-macro[jax]` |
| Bayesian econometrics | NumPyro, PyMC or Stan | user-written models (hierarchical panels, custom priors), returned as pymetrix results | `pymetrix-macro[full]` or its own plugin |
| Forecasting | statsforecast | fast automatic ARIMA, ETS and Theta benchmarks across many series | core extra |
| | LightGBM or XGBoost | machine-learning nowcasting beside MIDAS and dynamic factors | core extra (`[ml]`) |
| Applied micro, causal | pyfixest | high-dimensional fixed effects, multiway clustering | core extra (`[panel]`) |
| | doubleml | double machine learning | core extra (`[ml]`) |
| Finance | QuantLib | yield-curve bootstrapping and pricing | `pymetrix-finance[full]` |
| | cvxpy or Riskfolio-Lib | constrained portfolio optimisation, CVaR | `pymetrix-finance[full]` |
| | pyvinecopulib | fast vine copulas | `pymetrix-finance[full]` |
| | plotly | interactive figures (`to_plotly`) | `pymetrix-finance[interactive]` |
| Data | DBnomics | one connector to about 80 central-bank and statistics-office sources | connectors |
| | DuckDB or Polars | large datasets | core extra |
| Validation | Octave via oct2py | run Dynare `.mod` files directly for cross-checks | tests and `pymetrix-macro[full]` |

First picks: JAX with NUTS for macro estimation, DBnomics, statsforecast benchmarks, and portfolio optimisation for
finance.

### Heterogeneous-agent (HANK) models

*Built since (November 2026):* `pymetrix-ha` (`packages/pymetrix-ha`, 2,702 lines) wraps sequence-jacobian as proposed
here (see docs/design/heterogeneous-agents.md). It became a plugin of its own rather than `pymetrix-macro[full]`, and it
uses only the core's equation-system engine (`models.solvers`, `models.solution`), which stays in the core under the
macro plan below, so it will not depend on `pymetrix-macro`. The rest of this section is as written in November.

When this was written, PyMetrix had none. What exists elsewhere:

- **sequence-jacobian** (Python; Auclert, Bardóczy, Rognlie and Straub): the sequence-space Jacobian method, now the
  standard for HANK. Steady state with household heterogeneity, impulse responses, likelihood estimation.
- **Econ-ARK / HARK** (Python): household-problem toolkits; strong on micro consumption models, less a
  general-equilibrium workflow.
- **Dynare:** recent versions have begun adding heterogeneous-agent support, newer than its core methods; check its
  state before relying on it.

How PyMetrix would add it (as built, in `pymetrix-ha`):

- **Wrap sequence-jacobian**, not a new solver (the "mature library first" rule).
- **The same results:** a HANK model gives impulse responses, decompositions and paths in the objects the DSGE
  models use, so the app's windows, reports, provenance, replay and lab book work unchanged.
- **Model files:** blocks written in Python, as sequence-jacobian does; a text format can wait.
- **Validation:** reproduce sequence-jacobian's published one- and two-asset HANK examples to their tolerances.
- **Estimation:** its Jacobians with PyMetrix's MCMC; JAX would speed it up.

Effort: medium. The solver exists; the work is the wrapping, the results, the dialogs and the validation.

**Its place in a forecasting workflow is beside the forecast, not in it.** HANK models are policy-analysis tools:
they are not used for, or better at, the baseline forecast (semi-structural, DSGE and BVAR models do that), and they
need micro data and are slow and fragile to estimate. They fit as:

- **scenarios** where who receives income or holds debt changes the aggregate effect: fiscal transfers, rate rises
  through mortgage cash flows, energy-price shocks;
- **distribution:** who gains or loses under the forecast;
- **a check** on the main model's response to a scenario.

Central banks that use them (the Fed, the ECB, the Bank of England) tend to keep them as satellite models. So, for
PyMetrix: a policy-scenario module whose responses are laid over a forecast round's baseline as an alternative
scenario. Lower priority than closing the gaps with Dynare (sequential Monte Carlo and particle-filter estimation,
global sensitivity analysis) and the forecasting extras; its audience is mainly research
departments, not forecasting desks.

### Policy analysis in PyMetrix

Mostly from parts that exist (all in the app's Model and Forecast menus, all recorded as replayable Python):

1. **The model:** a semi-structural model (estimated equations and identities, `Model`), a DSGE model (PyMetrix
   syntax, or read from Dynare or IRIS), or a large model such as FRB/US (`read_eviews_xml`; the FRB/US tutorial
   does policy rules, the zero lower bound and optimal control).
2. **The baseline:** the forecast round's paths, with judgement.
3. **Scenarios on it:** shocks and add-factors (`set`, `shift`, `fix`, `adjust`); targets such as a given
   policy-rate path, met by freeing an instrument (`target`/`free`); foreseen or surprise changes of policy rule,
   temporary or for good (`Regime`); the zero lower bound and other constraints (OccBin, perfect foresight).
4. **Policy:** optimal policy under commitment or discretion, the best simple rule for a loss function, and sweeps
   over rule coefficients.
5. **Uncertainty:** stochastic simulation, so each scenario has fan charts, not just a path.
6. **Explaining:** decompositions by shock, contributions, and each scenario less the baseline.
7. **Reporting:** scenario-against-baseline charts and tables, with provenance; the lab book if it is to be audited.

What is missing for a smooth policy workflow:

- **A scenario set as one object:** several named scenarios against one baseline, compared side by side and
  reported together. *Built:* `ScenarioSet` with a `baseline`, `deviations`, `impact` and `plot(deviations=True)`;
  its window's Impact table and Less the baseline graph; the `policy_brief` report template; a loss to rank the
  scenarios by (`with_loss`, `losses`, the Loss tab).
- **A "policy brief" report template:** baseline, scenarios, differences and a loss table.
- **Satellite models** (HANK, sectoral, distributional) fed by the core scenario's paths.

### Mature finance libraries

Python has fewer mature finance libraries than R, and several well-known ones (pyfolio, empyrical, zipline) were
abandoned when Quantopian closed. Mature and maintained:

| Library | What | Used now? |
|---|---|---|
| arch | GARCH family, volatility forecasts, bootstraps, unit roots | yes, in core and finance |
| linearmodels.asset_pricing | linear factor models, Fama-MacBeth, GMM asset pricing, with proper standard errors | no: finance does this natively |
| QuantLib | curves, bonds, options and derivatives pricing; the industry reference for 20 years | no |
| cvxpy | convex optimisation: constrained portfolios, CVaR | no |
| pyvinecopulib | vine copulas (wraps the C++ vinecopulib) | no: copulas are native |
| exchange_calendars | trading calendars and holidays | no |

Two to do, under the "wrap a mature library first" rule (CONTRIBUTING.md):

- **Wrap `linearmodels.asset_pricing`** for factor models; the native code becomes a cross-check.
- **Check the native copulas against pyvinecopulib** in tests, even if it is not used at run time.

Less settled: Riskfolio-Lib and PyPortfolioOpt (good, but each depends largely on one maintainer) and FinancePy
(young).

## Recommendation

In order. October's list, and what became of it, follows the table.

1. **Now, without splitting anything: restore the lazy `scipy.stats` import.**
   - In `estimation.methods`, `from scipy import stats as sps` becomes `from .._lazy import stats as sps` (two uses).
     Measured: 0.4 to 0.55 s off a cold `import pymetrix` (2.05 to 2.30 s → 1.60 to 1.73 s).
   - Add a test that runs `import pymetrix` in a fresh interpreter and fails if `scipy.stats`, statsmodels,
     matplotlib or PySide6 is in `sys.modules`, so the next eager import is caught in review, not by a user.
   - Later, and only with care for call and view registration: lazy re-exports in `pymetrix/__init__.py` (443 names)
     would take most of the 0.5 to 0.7 s pymetrix's own modules cost.
2. **New domain toolkits as first-party plugins from the start** (decided): `pymetrix-fiscal` and the text-as-data
   plugin. What they need from the core goes into `pymetrix.extension` as API 1.13 (see "What `pymetrix-fiscal` needs
   from the core"), additively, before the plugins' first release. A plugin that starts outside has no move to make
   later, and its framework parameters (the IMF's and the World Bank's thresholds, say) can change on their
   own timetable.
3. **Prepare the macro split in the core now, move it after 0.1.0a24** (decided): stages 0 and 1 below change
   nothing users see and can land during 0.1.0a24's development; stages 2 to 4 follow the release.
4. **Enforce the plugin boundary for first-party plugins.** A test over `packages/*/src` with an allow-list for
   today's exceptions (`pymetrix-ha`, `-eviews`, `-assistant`, `-timeseriesdesk`, `-r`, `-labbook`), shrunk as each gets an
   extension export. Without it, `pymetrix-macro` will lean on internals the same way.
5. **Keep in the core:** advanced VARs (C), causal inference (D), mixed frequency and nowcasting (E), surveillance
   (G), GETS (H), specification sensitivity (I), microeconometrics (J), the learners (K) and the app (F). None adds a
   dependency the core does not already treat as optional; all but J are woven into the estimators, VARs or
   forecasting. J is the next candidate if it takes on heavy dependencies or a maintainer of its own.

**What the splits cost, and how it is contained:**
- **Another wheel per plugin:** one more option in `release.yml`, one pending trusted publisher each on PyPI
  (environment `pypi`) and TestPyPI (environment `testpypi`) before the first upload, as docs/releasing.md requires;
  one more run per release. Contained by releasing the first-party plugins in step with the core while the
  extension API changes, and on their own afterwards.
- **Version pinning:** each plugin pins the core in its `pyproject.toml` (`pymetrix>=...`, with an upper bound while
  they release in step) and names the extension API it was written for (`PluginInfo.api`; the core loads majors in
  `SUPPORTED_APIS` and Help → Plugins shows the rest as unavailable, with the fix). The core's `[macro]` and
  `[fiscal]` extras name the plugins. Contained by in-step releases and by raising the extension API additively.
- **Docs and help wiring:** moved help topics are registered by the plugin, so the docs site build installs the
  first-party plugins (the `docs` workflow), and design notes remain off the site (`EXCLUDED` in
  `scripts/build_docs_site.py`). How-to pages that use a plugin say how to install it.
- **Old projects and scripts:** lazy names, forwarding modules, `TYPE_ALIASES` and `PluginUnavailable`, as built for
  seasonal; a test opens a project saved before the move.

| Group | Recommendation | Reason | Effort |
|---|---|---|---|
| A. Seasonal (external engines) | done (November 2026) | Java and a native binary out of the core; CI job limited to its changes | none left |
| B. Macro modelling | split later: prepare now, move after 0.1.0a24, as `pymetrix-macro` | own audience and pace; 17,000 lines move; the engine stays | 14 to 19 working days, staged |
| C. Advanced VARs | keep | `var` and `bvar` import it; no dependencies | none |
| D. Causal inference | keep | core audience; no dependencies | none |
| E. Mixed frequency and nowcasting | keep | uses 37 core modules; central-bank audience; only the core's optional libraries | none |
| F. Desktop app | keep | already separate in practice; serves every plugin | none |
| G. Surveillance | keep | small; built on nowcasting | none |
| H. GETS, indicator saturation | keep | the core estimator's internals | none |
| I. Specification sensitivity | keep | re-runs core estimators | none |
| J. Microeconometrics | keep; next candidate | own audience, clean boundary, but no install weight to save | 4 to 6 days if ever wanted |
| K. Learner back ends | keep | estimation methods; libraries already optional | none |
| `pymetrix-fiscal` | plugin from the start | decided; own audience and timetable | extension 1.13: 1 to 2 days in the core |
| Text as data | plugin from the start | decided; heavy dependencies of its own | to be scoped |

**October's list, and what became of it:**
1. *Make `scipy.stats` lazy; run the tests in parallel in CI.* Both done (`pymetrix._lazy`, 68 modules; pytest-xdist
   with `--dist loadfile` in every job). The lazy import was undone by one module on 29 November (item 1 above).
2. *Seasonal adjustment with external engines → `pymetrix-seasonal`.* Built, 6 November 2026:
   `packages/pymetrix-seasonal` holds `X13` (with `run_x13`, `x13_notes`, `x13_program`), `TramoSeats` and
   `jdemetra`, and registers both methods in the `seasonal` group, so the core's Seasonal adjustment dialog,
   `Dataset.seasonal_adjust` and saved derived series find them as before.
   - **The core's hook:** a method class with `needs_periods = True` is given the series' periods and a `notes`
     dict, and its `inputs()` as `regressors`. The core no longer names X-13 or TRAMO-SEATS in its dispatch.
   - **Old code still works:** `from pymetrix import X13` and `from pymetrix.seasonal import X13` find the plugin's
     class, and `pymetrix.jdemetra` forwards to the plugin's module. Without the plugin, each says how to install it.
   - **Old projects:** a project that used X-13 or TRAMO-SEATS opens without the plugin. The step is kept, not run,
     and the plugin is named (`PluginUnavailable`).
   - **Packaging and CI:** the plugin is first-party (trusted without the new-plugin prompt). JPype left the core's
     `[all]`, and `[jdemetra]` means the plugin's. The tests moved, and the rjd3tramoseats workflow runs the plugin's,
     on pull requests only when they touch it (closed since November).
3. *Macro modelling, once its interfaces settle, after two preparatory steps.* Neither step done; now decided, with
   the plan below.
4. *Keep C, D and E in the core.* Still the recommendation, with E re-assessed at seven times the size.

## `pymetrix-macro`: a staged plan

The plugin takes group B less the equation-system engine (see group B): 26 `models` modules (14,906 lines), `sweep`
and `SweepResult`, the seven DSGE dialog modules, the twelve DSGE dialogs now in `commands.builtin` (803 lines) and the
model editor; about 17,000 lines and most of the 105 test files. Distribution `pymetrix-macro`, import
`pymetrix_macro`, offered as `pymetrix[macro]`.

**Stage 0: fence it (0.5 day, before 0.1.0a24).**
- A test that lists the core modules allowed to import the moving modules (today's 18, less those stage 1 removes)
  and fails on a new one, so the entanglement stops growing while the plan waits.
- **Done** (6 December): `tests/test_macro_fence.py`. It counts importers of the moving part only (the engine stays),
  eager, lazy or by name in a string: 16 core modules on 6 December, 13 after items 1 and 6 (`pymetrix`, `models`,
  `commands`, `commands.builtin`, `views`, `exercises`, `ui.qt`, `models.model`, `stochastic`, `perfect_foresight`,
  `plans`, `decompose`, and the new `models.template_base`, whose `Template` methods solve and estimate through the
  stack). An allowed module that stops importing the stack must leave the list, and every `models` module must be
  classified as moving or engine.

**Stage 1: preparatory refactors in the core (6 to 8 days; no user-visible change; can land before 0.1.0a24).**
Each its own pull request, tests unchanged. *Status (6 December 2026): all six items done.*
1. **The shared samplers into core proper** (1 to 2 days). From `models/bayes.py`: the diagnostics (`ess`, `mcse`,
   `mcse_batch`, `mcse_quantile`, `ess_quantile`, `rhat`, `hpd`, `monte_carlo_errors`) and the adaptive random-walk
   Metropolis-Hastings chain (`_chain`, `_adapted`, `_proposal_factor`) into a core `pymetrix.mcmc`, beside the
   existing `pymetrix.nuts`; the generic bounded-parameter transform in `models/bayes_nuts.py` likewise. Changes
   `bvar.py`, `estimation/bayes_equation.py` and `models/bayes.py` (which then imports from the core).
   **Done** (6 December): `pymetrix.mcmc` holds them, with `METRICS` and `start_metric` (NUTS's starting metric for
   parameters mapped off their bounds; the transform itself, `nuts.Transform`, was already core). `models.bayes` and
   `models.bayes_nuts` import and still export them.
2. **`models.solvers` stays core, and `toolkit` keeps importing it** (no work: under this plan `solvers`,
   `solution` and the rest of the engine stay). October's step "move `models.solvers` into the core" becomes
   "keep the engine in the core"; `pymetrix-ha` needs nothing from the plugin. **Confirmed** (6 December): the fence
   classifies `solvers`, `solution` and the rest of the engine as core.
3. **Model-menu dialogs out of `commands.builtin`** (1 day). The twelve DSGE dialogs (Calibrate, Import Dynare,
   Import IRIS, Rational expectations, Template, State-space form, Kalman filter, Estimate model, Estimate DSGE-VAR,
   Metropolis-Hastings, Sequential Monte Carlo, Identification) into `commands/model_dsge.py`; Solve, Forecast from
   estimated model, Check and Define equation stay (they serve the engine). `commands.model_tools` splits the same
   way: Export model and Optimal control go, Shock decomposition, FRB/US and EViews imports and Add factors stay.
   Keeps command IDs and migrations. *Done:* the fourteen dialogs and their migrations are in `commands/model_dsge.py`;
   `commands.builtin` and `commands.model_tools` forward the old names (a module `__getattr__`). The moved dialogs
   still use `builtin`'s private parsing helpers (`_calibration`, `_model_fields`, `_names`, `_priors`, `_bounds`,
   `_regime_problems`...), which stay with the engine's dialogs; stage 2 has to expose them or copy them into the
   plugin.
4. **A hook for the engine's DSGE methods** (2 to 3 days). `Model.linearize`, `steady_state`, `calibrate`,
   `estimate`, `dsge_var`, `identification`, `in_logs` and multi-entity links, and the `regimes=` paths in
   `stochastic`, `perfect_foresight`, `plans` and `decompose` (14 lazy imports), go through one registry
   (`register("model_layer", ...)`, read by a small `models/_layer.py`) that the plugin fills. Until the move the core
   registers its own modules there, so behaviour is unchanged; afterwards an empty registry raises
   `PluginUnavailable("pymetrix-macro: ...")`. *Done:* a `model_layer` group in `plugins.GROUPS`; an entry is a
   `ModelLayer(package)` naming the package that holds the layer's modules (`linear`, `regimes`, `estimation`,
   `calibrate`, `dsge_var`, `dynare`, `links`, `occbin_filter`), imported when first asked for;
   `models._layer.layer("regimes", "as_regimes", ...)` takes the latest available registration. The core registers
   `ModelLayer("pymetrix.models")` (not counted among its extensions in `plugin_table` or Help → Plugins); the plugin
   will register `ModelLayer("pymetrix_macro")`. Twenty-one imports in `model`, `stochastic`, `perfect_foresight`,
   `plans` and `decompose` go through it; `tests/test_model_layer.py` empties the registry. `eviews`'s two (item 6)
   are left to that item.
5. **Views registered by the group** (0.5 day). The 22 lazy imports in `views._attach_all` for model results move into
   one `register_model_views()` in the group, called the way plugins call `register_view`. *Done:* the views of the 22
   DSGE result types (in `views._register_late` and `_register_model_dialogs`) are in
   `models._views.register_model_views()`, which `pymetrix.views` calls once at import; the engine's own
   (`ModelSystem`, `ModelCheck`, `ParameterSet`, `Decomposition`, `EViewsXmlModel`, `StateSpaceSystem`) and
   `ScenarioSet` (item 6 keeps it in the core) stay. The set of registered views is unchanged.
6. **What the extension serves stays in the core** (1 day). `Diagnostic`, `SourceCheck`, `Symbol` and `_place`
   (`line_and_column`) out of `models/source.py`, and the `Template` base class out of `models/templates.py`, into
   core modules, so `models.eviews` and `pymetrix.extension` no longer reach into moving modules. `ScenarioSet`,
   `scenarios` and `compare_solutions` stay in a core module (split from `sweeps.py`; `pymetrix-fiscal` needs them);
   `sweep` and `SweepResult` move. **Done** (6 December): `pymetrix.models.source_check` (`Diagnostic`, `Symbol`,
   `SourceCheck`, `line_and_column`, still `_place` in `models.source`), `pymetrix.models.template_base` (`Template`,
   with `_within`) and `pymetrix.scenario_sets` (`ScenarioSet`, `scenarios`, `compare_solutions` and the job runner
   `_run_all` that `sweep` uses). `scenarios()` tells an estimated model by a class attribute
   (`FittedModel._scenarios_forecast`) rather than importing `models.estimation`. The old modules re-export the names;
   call IDs and `pymetrix:` type names are unchanged; `codec.TYPE_ALIASES` maps the old type names of `Diagnostic`,
   `Symbol`, `SourceCheck` and `Template`, which are not exported by `pymetrix` and so are saved under their module.
   `Template` keeps its methods, so `models.template_base` still imports `measurement` (eagerly: its methods'
   annotations, which the call catalogue reads), `perturbation`, `third_order` and `regimes` (lazily): item 4's hook or
   stage 2 settles those.

**Stage 2: the package (5 to 7 days, after 0.1.0a24).**
- `packages/pymetrix-macro` on the pattern of `pymetrix-seasonal` and `pymetrix-ha`: `pyproject.toml`, `_version.py`,
  `LICENSE`, entry points `pymetrix.plugins`, `pymetrix.commands` and `pymetrix.views` pointing at `register`, which
  fills the stage-1 registry, registers the dialogs, views and help topics (`add_help_topic`), and the Model menu's
  layout. `git mv` the modules and their tests.
- **Imports from the core:** `pymetrix.extension` (`api`, `make_call`, `Ref`, `command`, `Command`, `Widget`,
  `register`, `register_view`, `figure_views`, `frame_table`, `report_progress`, `check_cancelled`, `add_help_topic`,
  `numerical_hessian`, `point_estimate`, `random_number_generator`, `migration`, `call_migration`) and the stable
  modules (`pymetrix`, `data`, `errors`, `output`, `figures`, `estimation`, `statespace`, `metadata`, `commands`).
  **To add to the extension (API 1.13 or 1.14):** the engine (`Model`, `ModelSystem`, `Solution`, `Scenario`,
  `ModelError` and the solver settings: or make `pymetrix.models` a stable module), `pymetrix.mcmc` and `nuts`,
  the expression compiler and differentiator the solvers use (`expr.compile`, `expr.diff`, `expr.evaluate`,
  `expr.parser`, `expr.nodes`: today's group B imports them directly), `capture` and `fingerprint` (`_capture`,
  provenance), `blas_threads` (`threads`), the process pool (`_processes`), `data.sample`, `var`
  (`IRF`, `FittedVAR` for DSGE-VAR) and `bvar`. That list is the price of the split; it is long because the stack
  is a modelling language on the core's expression engine.
- **Old code and projects keep working:**
  - `from pymetrix import read_mod` and the other moved names: a `_MACRO` table in `pymetrix.__getattr__`, as
    `_FINANCE`, naming `pip install "pymetrix[macro]"` when the plugin is missing; the same in
    `pymetrix.models.__getattr__` for `from pymetrix.models import LinearSolution`.
  - `from pymetrix.models.dynare import read_mod`: forwarding modules for the moved module paths, as
    `pymetrix.jdemetra` forwards; deprecated for a few releases, then removed.
  - Saved projects: `codec.type_name` consults `_MACRO` so classes keep their `pymetrix:Name` type names;
    `TYPE_ALIASES` for the other moved classes (49 public classes in the moving modules); recorded calls
    (18 in the moving modules) and dialog IDs keep their `pymetrix:` names, with a table mapping them to
    `pymetrix-macro` so `commands.missing` keeps the step and names the plugin (`PluginUnavailable`). A test opens a
    project saved with 0.1.0a24 that solves, estimates and sweeps a DSGE model, with and without the plugin.

*Status of stage 2 (6 December 2026): done.*
- `packages/pymetrix-macro` (0.1.0a1) holds the 26 `models` modules, `_views` and `_real_time`, `sweeps`, the nine
  DSGE dialog modules (`pymetrix_macro.commands`) and the model file `data/mvf_annual.model`, moved with `git mv`;
  59 test files moved with them (`packages/pymetrix-macro/tests`), reading the Dynare and IRIS reference files from
  the core's `tests/fixtures` (the dynare-reference workflow still writes there). Its `register` (entry points
  `pymetrix.plugins`, `model_layer`, `commands`, `views`, `real_time`) fills the `model_layer` registry with
  `ModelLayer("pymetrix_macro")`, imports the dialogs and modules, registers the views (`register_model_views`), a
  help topic (`pymetrix-macro`) and the real-time study's methods. The core no longer registers a layer of its own.
- **The plugin imports only `pymetrix.extension` and the stable modules** (tests/test_plugin_imports.py). Extension
  API 1.16 adds about 110 names: the engine's parts beyond what `pymetrix` exports (`Template`, `SourceCheck`,
  `Symbol`, covariances, decompositions, plans, stochastic simulation, the compiled model functions and Kalman
  loops), recording and provenance (`method_call`, `Fields`, `fingerprint`, `input_provenance`, ...), the dialogs'
  text helpers stage 1 left in `commands.builtin` and `commands.model_tools` (`dialog_values`,
  `dialog_model_fields`, `dialog_priors`, `dialog_bounds`, `dialog_names`, `dialog_span`, `dialog_missing`,
  `dialog_model`, `MODEL_PARTS`...), `register_real_time` and `RealTimeRun`, `ModelLayer`, `check_eviews`, and the
  views', figures' and samplers' parts it shares; `pymetrix.expr`, `pymetrix.mcmc` and `pymetrix.nuts` become stable
  modules. Recorded calls and dialogs give their IDs explicitly (`@api("pymetrix:read_mod")`), so they keep the
  core's.
- **Old code and projects:** `pymetrix._macro` holds the table of what moved: the names `pymetrix`,
  `pymetrix.models` and `pymetrix.commands` forward (`__getattr__`; in `__all__` where the plugin is installed, so
  type names stay `pymetrix:Name`), the old module paths (each now a three-line forwarding module), and the
  plugin's recorded calls and dialog IDs, which `commands.project` names as pymetrix-macro's when a project needs
  one that is missing. `codec.TYPE_ALIASES` maps the other moved classes' old type names. The project
  tests/fixtures/projects/macro_a25.pymx, saved at 725475d before the move, opens with the plugin and gives the same
  results, and without it opens with its steps kept (tests/test_macro_old_project.py).
- **The fence** (tests/test_macro_fence.py) now keeps the core from depending on the plugin: no core module imports
  `pymetrix_macro` or an old path, except the table `pymetrix._macro`; the old paths must only forward.
- **Not as planned:** the model editor (`ui.model_editor_qt`) stays in the core, reaching `ModelSource` through the
  model layer, since moving it would have put a dozen of the app's private widgets and theme helpers in the
  extension; the Model menu's layout stays in `commands.menus` (it names the plugin's dialogs, which take their
  places once registered); the help topics on DSGE models stay in the core's help (the plugin adds one topic of its
  own), so the docs site needs no change; the plugin's floor is `pymetrix>=0.1.0a25` with a `PENDING` entry for
  0.1.0a26, as tests/test_packaging.py wants every floor at this checkout's version.

**Stage 3: CI and release (1 to 2 days).**
- `pyproject.toml`: `macro = ["pymetrix-macro"]`, added to `[all]`; `testpaths` gains `packages/pymetrix-macro/tests`.
- `tests.yml`: `-e packages/pymetrix-macro` in the full and oldest-versions jobs; the installed-wheel and no-extras
  jobs check the core without it (the engine's tests stay there). `dynare-reference.yml` installs the plugin and runs
  its tests.
- `release.yml`: `pymetrix-macro` in the package options. Before its first run, pending trusted publishers on PyPI
  (environment `pypi`) and TestPyPI (environment `testpypi`), with owner GeoffHeenan, repository pymetrix and
  workflow `release.yml` (docs/releasing.md, "A plugin's first release"); the release workflow then installs it from
  TestPyPI and loads its entry points before the reviewer approves PyPI.
- Docs: the `docs` workflow installs the plugin so its help topics stay on the site; docs/features.md and the
  how-to pages on Dynare and IRIS models name the extra; `scripts/make_api_reference.py` covers the plugin;
  `scripts/make_structure_figure.py` redrawn.

*Status of stage 3 (6 December 2026): done but the release.* `macro = ["pymetrix-macro"]` and the plugin's tests in
`testpaths`; not yet in `[all]`, which takes a plugin only once it is on PyPI (docs/releasing.md, `NOT_IN_ALL`), so
`pip install "pymetrix[all]"` lacks the DSGE layer until the first release. `tests.yml` installs the plugin in the full
and oldest-versions jobs (and `scripts/oldest_env.py`); the installed-wheel and no-extras jobs check the core without
it, where the core's tests that need it skip: a test file imports the plugin's names in a guarded block
(tests/_macro.py gives stand-ins), tests/conftest.py reports a test that fails only for want of the plugin as skipped,
and the cross-checks of the whole product (menus, completeness, dialog texts) are marked `macro`. Two how-to pages
(IRIS and Dynare models, the QPM forecast) name the plugin (`plugin: pymetrix-macro`). `dynare-reference.yml` ends with a job that runs the plugin's test of the
case against the reference just made; `release.yml` offers `pymetrix-macro`; the `docs` and `references` workflows
install it. `scripts/check_plugin_floors.py` has it in `PENDING` until 0.1.0a26.

**Stage 4: first release (1 day).** The core (0.1.0a25) with the stubs and `pymetrix-macro` 0.1.0a1, pinned to it
(`dependencies = ["pymetrix>=0.1.0a25,<0.1.0a26"]`, `PluginInfo(api="1.13")` or later), released together and
in step after that. The multivariate filter and the QPM template then land in the plugin.

Total: 14 to 19 working days, of which stage 1 (6 to 8) can be done now. The risk is in stage 1's hook and stage 2's
extension list, not in the moving of files.

## What `pymetrix-fiscal` needs from the core

From docs/design/debt-sustainability.md (sections 3, 5 and 8, branch `design/dsa-mvf`), checked against `main`.
"Reachable" means through `pymetrix.extension` or a stable module (`extension.STABLE`).

| Need | In the core | Reachable now? | To expose |
|---|---|---|---|
| Forecast rounds | `ForecastRound`, `ForecastStore` (`pymetrix.forecasting`) | yes, through `pymetrix` | none |
| Fan charts | `figures.Fan`; `Solution.fan`; `forecasting.fan_figure` | `Fan` yes (`pymetrix.figures`); `fan_figure` no: not in `pymetrix`, and `pymetrix.forecasting` is not stable | export `fan_figure` from `pymetrix` or the extension |
| Scenarios | `Scenario` (engine), `ScenarioSet`, `scenarios`, `compare_solutions` (`sweeps`), the `policy_brief` report template | yes, through `pymetrix` | keep `ScenarioSet` in the core when `sweep` moves (stage 1.6), or the fiscal plugin would depend on the macro plugin |
| Bootstrap | `Bootstrap`, `BootstrapReport` | yes, through `pymetrix` | none |
| Draw engine | `bootstrap.run_draws`, `block_indices`, `resample_errors` | no | add to the extension (API 1.13), as the DSA note asks |
| Stochastic simulation of a model | `Model.solve(draws=, errors=, ...)`, `Solution.quantiles`, `bands` | yes, through `pymetrix`; stays core under the macro plan | `block_length` for `errors="bootstrap"` (DSA phase 2, additive) |
| VARs | `VAR`, `FittedVAR`, `FittedBVAR.predictive_draws` | yes, through `pymetrix` | a path-draws method on `FittedVAR` with `bootstrap=` (additive; `FittedBVAR` has one) |
| Connectors | `Dataset.read("sdmx://IMF/...")`, `worldbank://`, `fred://`, `register_sdmx_provider`, `read_vintages` | yes, through `pymetrix` and `Dataset` | `register_reader` (`pymetrix.io.registry`) if the plugin reads debt-office exports as a format; three plugins import it directly today |
| Output gap for cyclically adjusted balances | `HP`, `Hamilton`, the other filters; any series | yes, through `pymetrix` | none (the multivariate filter, in `pymetrix-macro`, is optional: the plugin takes any gap series) |
| Results' provenance | `_capture.capture`, `fingerprint` | no (`pymetrix-ha` imports `_capture` directly) | add `capture` and `fingerprint` to the extension |
| Parallel draws | `workers=` through `run_draws`; `threads.blas_threads` | `run_draws` once exposed; `blas_threads` no | add `blas_threads` to the extension |
| Dialogs, views, menus, help, progress, report templates, recorded calls | `command`, `register_view`, `MenuLayout`, `Workspace`, `add_help_topic`, `report_progress`, `ReportTemplate`, `api`, `make_call` | yes | none |

So the core changes for `pymetrix-fiscal` are all additive: extension API 1.13 with `run_draws`, `block_indices`,
`resample_errors`, `capture`, `fingerprint`, `blas_threads` and `fan_figure` (1 to 2 days with tests); a
`FittedVAR` path-draws method; later, block resampling in `Model.solve`. And one constraint on the macro plan:
`ScenarioSet` stays in the core.

The text-as-data plugin is not scoped yet. What to check when it is: text columns in a `Dataset`, sparse
document-term matrices as inputs to the core's estimators (or the plugin keeps them and hands indices to the core as
series), and its dependencies (tokenisers, language models) as the plugin's own extras. Scoped since, as a proposal, in
[text-plugin.md](text-plugin.md) (8 December 2026): text stays out of `Dataset`, sparse matrices stay in the
plugin, and heavy libraries are extras; its section 9 lists what it needs from the core.

## Method

Measured on `main` at e5d38d7 (3 December 2026) with Python 3.13.18, NumPy 2.5.5, pandas 3.1.1 and SciPy 1.18.1 on
Linux (four cores); October's figures were measured at 3266e7e with Python 3.13, NumPy 2.5 and pandas 2.x on another
machine. The dependency map comes from parsing every module's imports (`ast`), with:
- an import inside a function counted as lazy;
- an import at module level counted as eager;
- imports under `TYPE_CHECKING` ignored;
- packages named to `pymetrix.adapters` (`require("sklearn.tree")`, `Adapter("lightgbm")`) counted as lazy
  dependencies (new in December; they are loaded by name, so the parse alone does not see them).

```bash
python scripts/dependency_map.py deps.json        # every module's lines and imports, as JSON
python scripts/plugin_split_groups.py             # the core's size, its libraries and groups A to K, as Markdown
python scripts/plugin_split_groups.py --json groups.json
```

`scripts/plugin_split_groups.py` holds the groups' module lists (`GROUPS`) and scores them from the same parse; the
split of group B into engine and plugin, the dialog line counts in `commands.builtin` and the recorded-call counts were
worked out from its output and the code, as described in the text. Test times are from
`pytest -n 4 --dist loadfile` over each group's test files, with every extra installed.

Import times: `python -X importtime -c "import pymetrix"` in an environment with the core's required dependencies
only, run from the checkout (`PYTHONPATH=src`). Cold runs drop the page cache first (`sync; echo 3 >
/proc/sys/vm/drop_caches`, as root); warm runs follow each other. Four cold and four warm runs; the lazy-import
experiment interleaves runs of `main` and a scratch copy with the one line changed. Times vary by about ±15% between
runs; the per-group figures are the sum of the self times of the group's modules that `import pymetrix` loads.
