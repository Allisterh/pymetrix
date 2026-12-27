# Compatibility: which versions a capability needs

A client application, a course or a shared project often runs on an installed set it did not choose: an older
pymetrix, a plugin left at its first release, or a plugin missing. This page says, for the capabilities a client is
most likely to rely on, the oldest pymetrix and plugin that have them, and what happens on an installation that does
not. Check the installed set at run time with `pymetrix.capabilities()`, and a saved project with
`pymetrix.inspect_project(path)`, before relying on any of it ([client integration](design/client-integration.md),
rules R1 and R5).

"Next release" means the release after 0.1.0a31: on `main` now, not yet on PyPI. Each row was checked against
the [changelog](../CHANGELOG.md) and the code of the tags `v0.1.0a30` and `v0.1.0a31`.

## The table

| Capability | pymetrix | Plugin | On an older installation |
|---|---|---|---|
| `Paths.from_draws` matching labelled DataFrames by their draw labels and periods (rows or columns in another order are lined up, a mix of frames and arrays refused) | 0.1.0a31 | none | 0.1.0a30: there is no `Paths` (`ImportError` from `from pymetrix import Paths`; `AttributeError` on `pymetrix.Paths`). |
| `pymetrix.capabilities()` and `pymetrix.inspect_project(path, execute=False)` | 0.1.0a31 | none (each plugin is reported at whatever version it is) | 0.1.0a30: `AttributeError: module 'pymetrix' has no attribute 'capabilities'`. |
| `inspect_project` writing the `at_risk(...)` call that refits an 0.1.0a30 growth-at-risk step (`steps[i]["refit"]`: the call, its arguments and what changed since 0.1.0a30); later steps that use a result no step here can make are `blocked`, with `needs` and `blocked_by` | next release | none | 0.1.0a31: the step is reported `removed` with a general remediation and no `refit` key (`KeyError` on `step["refit"]`), and the steps that use its result are reported `ok`, although opening the project does not run them. |
| Draw labels kept through `reconcile_paths` and `aggregate_paths` (`Paths.labels`, `Paths.draw_labels`, the columns of `frame()`); `aggregate_paths` / `Paths.aggregate` with its coverage table | next release | none | 0.1.0a31: `reconcile_paths` lines the labelled frames up but does not keep the labels (`AttributeError` on `paths.labels`); `aggregate_paths` does not exist (`ImportError`, or `AttributeError` on `pymetrix.aggregate_paths`). |
| Saved simulated paths keeping their draws: `save_result` of a `Paths` or `PathAggregation` writes every draw, unrounded, in a **Draws** view with its ID, status and weight, and `Paths.from_saved(load_result(path))` gives the same paths back by draw ID (a saved `PathAggregation` gives its aggregated draws); both declare a `"fan"` chart for `plot_data` | next release | none | 0.1.0a31: the file keeps only the summary, chart and mean, so the draws and their labels are lost; `AttributeError` on `Paths.from_saved`. A file saved by 0.1.0a31 or earlier still opens in the next release, but `Paths.from_saved` refuses it with `NotFoundError` (it holds no paths): the draws were never written, so simulate them again and save them. |
| Error codes from reconciliation: `err.code` `"contradictory_constraints"` (with `details["rows"]`, `["groups"]`, `["fixed"]`) and `"infeasible_bounds"` | next release | none | 0.1.0a31: the same `SpecificationError`, with no `code` or `details` (`AttributeError`; read it as `getattr(err, "code", None)`). |
| `Model.plan(...)` (a `ModelPlan`: holds, instruments and issues found before solving) and `ModelError.code` / `details` (`pymetrix.errors.MODEL_ERROR_CODES`); `Solution.status` | next release | pymetrix-macro after 0.1.0a4, for the codes of a DSGE model's first-order solution (`determinacy_explosive`, `determinacy_indeterminate`, `determinacy_singular`, `no_steady_state`) | Older pymetrix: `AttributeError` on `model.plan` and on `err.code`. Newer pymetrix with pymetrix-macro 0.1.0a4: the DSGE layer's errors carry only `code == "model_error"` and empty `details`. pymetrix-macro with #22 on an older pymetrix: raising a coded `ModelError` fails with `TypeError` (unexpected keyword `code`), so that plugin must require the pymetrix that has it. |
| `ForecastStore.scores` and `accuracy` choosing rounds and outcomes (`rounds=`, `outcomes="first"`, `"latest"` or a maturity `k`, `path="model"`) and `ForecastStore.errors` | 0.1.0a31 | none | 0.1.0a30: `TypeError: scores() got an unexpected keyword argument 'rounds'`; `AttributeError` on `store.errors`. |
| `backtest(..., vintages=, outcomes=)`: a backtest scored against a chosen release | next release | none | 0.1.0a31: `TypeError` (unexpected keyword argument `outcomes`). |
| Fitted models updated with their parameters held (`FittedBridge.update`, `FittedMIDAS.update`, `FittedDynamicFactor.update(..., as_of=, refit=)`, `parameter_fingerprint`, `update_policies`) and `nowcast_refresh(..., fitted=, update_policy="frozen")` | next release | none | 0.1.0a31: `TypeError` for `update_policy=` or `fitted=` given to `nowcast_refresh`, `AttributeError` on `FittedBridge.update` and `parameter_fingerprint`, `TypeError` for `as_of=` given to `FittedDynamicFactor.update`. **`update_policy = "frozen"` written in a specification file is ignored by 0.1.0a31, which re-estimates every model**: check for the store's `policy` column (with `parameters`, `residual` and `parameter fingerprint`), which 0.1.0a31's stores do not have. |
| `plot_data(kind)`: the numbers behind each chart ([chart data](chart-data.md)) | 0.1.0a31 | pymetrix-fiscal 0.1.0a4 for a debt path's `"path"`, `"decomposition"` and `"financing"` | 0.1.0a30: `AttributeError` on `result.plot_data`. pymetrix-fiscal 0.1.0a3: `debt_path.plot_data` does not exist (`AttributeError`), and `plot_data(path, "decomposition")` is refused with `NotFoundError`. A kind added later (`"calibration"` of a `TailCalibration`, next release): `NotFoundError` naming the kinds the result has. |
| Heat-map diagnostics: `SurveillanceHeatmap.diagnostics(max_age=)` (each cell's reading, period, age, how it was filled, effective sample, status) and `coverage(max_age=)` | next release | none | 0.1.0a31: `AttributeError` on `heatmap.diagnostics`; the heat map's values are the same. |
| Tail calibration: `AtRisk.calibration(horizon, level=, tail=, backtest=)`, `pymetrix.quantile_risk.tail_calibration(backtest, ...)` (a `TailCalibration`), and `AtRisk.backtest` rows with `crossed`, `knot gap` and `interquartile range` | next release | none | 0.1.0a31: `AttributeError` on `risk.calibration`, `ImportError` for `from pymetrix.quantile_risk import tail_calibration`; the backtest's rows lack the three columns (`KeyError`), its scores are the same. |
| Options passed by keyword: a public function takes its leading arguments (the data and the specification) by position and the rest by keyword | next release warns; 0.2 enforces | the first-party plugins' recorded calls likewise (next release of each) | 0.1.0a31 and earlier accept options by position without a warning. The next release still accepts them, with a `DeprecationWarning` at the caller's line ("pass horizon by keyword: ... from pymetrix 0.2 the rest are keyword-only"); 0.2 will raise `TypeError`. Code that passes options by keyword runs unchanged on all of them. |
| Maturity tiers on functions and recorded calls (`pymetrix.extension.maturity`, `@maturity("beta")`) and on results (`Provenance.maturity`) | next release (extension API 1.24) | a plugin that tiers its functions needs the next pymetrix (`api="1.24"`) | 0.1.0a31 (extension API 1.22): `ImportError` for `from pymetrix.extension import maturity`; `AttributeError` on `provenance.maturity`. A plugin declaring `api="1.24"` is reported by `capabilities()` with the status `unsupported extension API`. |
| The extension API's names split into supported and provisional (`pymetrix.extension.SUPPORTED`, `PROVISIONAL`) | next release (extension API 1.24) | none; the first-party plugins declare `pymetrix>=0.1.0a31,<0.2` | 0.1.0a31: `ImportError`/`AttributeError` for both names. A plugin using a provisional name may break in a minor version of pymetrix. |
| A capability from an optional plugin (pymetrix-mixedfreq's mixed-frequency regressions, say) | any | the plugin | Not installed: `capabilities()["plugins"]` does not list it; `inspect_project` gives its steps the status `missing plugin` with the plugin named; `load_project` keeps those steps unrun (with the steps that need what they made) and runs the rest; importing it raises `ModuleNotFoundError`. Disabled: the status `disabled plugin`, and calling what it provides raises `PluginUnavailable`. |

## Versions of the plugins

A plugin's version is how a client tells which build it has, so a plugin whose code changed since its last release
gets a new version before it is released again. `python scripts/check_plugin_versions.py` lists the plugins whose source
changed since their last release tag under the same version, and those whose requirements alone changed (a release of
pymetrix raises every plugin's floor; see [releasing](releasing.md)). Until a plugin is released again, the copy in
this repository and the one on PyPI can report the same version with different code: pymetrix-macro 0.1.0a4 on PyPI
needs pymetrix 0.1.0a30, while the repository's 0.1.0a4 needs `pymetrix>=0.1.0a31,<0.2` and can inspect IRIS and Dynare
files.

## An 0.1.0a30 project holding growth at risk

`growth_at_risk` and its dialog's step were removed in 0.1.0a31 with no migration. A project saved by 0.1.0a30 with
either still opens: the step is kept, marked as removed and not run, and the file is not changed.
`inspect_project(path)` writes the call that refits it from the step's own fields, without running anything:

```python
report = pymetrix.inspect_project("forecast.pymx")
step = next(s for s in report["steps"] if s["status"] == "removed")
step["refit"]["code"]      # 'gar = at_risk(data, "dly", ["dly", "dli"], horizons=[1, 4])'
step["refit"]["changes"]   # what changed since 0.1.0a30: what, was, now, effect
```

What changed between `growth_at_risk` (0.1.0a30) and `at_risk`:

| What | 0.1.0a30 | Now | Effect on a refit |
|---|---|---|---|
| The outcome's argument | `growth=` | `outcome=` | none when given by position, as in the call written |
| The quantiles the skewed t is matched to | always 0.05, 0.25, 0.75 and 0.95 | `matched=`, by default every quantile estimated but the median | the same four with the default quantiles; with others, the call written adds `matched=[0.05, 0.25, 0.75, 0.95]` |
| The future outcome | its average over the next h periods | `future="average"` (default), `"point"` or `"change"` | none: the default is 0.1.0a30's |
| The tail `at_risk()` reports | the lower | `tail="lower"` (default), `"upper"` or `"both"` | none |
| The distribution fitted | the skewed t | `fit="skewt"` (default), `"skewnormal"`, `"normal"` or `"interpolated"` | none |
| The skewed t's quantiles, distribution function and expected shortfall | a coarser grid | to about 1e-8 of the scale | heavy-tailed fits move: the 1% and 99% quantiles by up to about 11% of the scale at 2 degrees of freedom, the 5% quantile by under 1% |
| Each period's fit | started from the previous period's, which could stick at the edge of its range | started off the edges | periods that stuck get new parameters, tail measures and term structures |
| The quantile column of `at_risk()` | `"growth at risk"` | `"at risk"` | code reading the column by name must use the new name |
