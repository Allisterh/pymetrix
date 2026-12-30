# The road to a 0.1 beta: an audit of the public surface

Research note, 24 December 2026, on 0.1.0a31 (main at 636e663). It measures what pymetrix exposes today, how mature
each part says it is, where the surface leaks, and how much changed between the last alphas. The proposal that
follows from it, with the decisions for the owner, is [docs/design/beta-plan.md](../docs/design/beta-plan.md).
Nothing here changes behaviour or an API.

**How it was measured.** The counts come from `scripts/public_surface.py` (`python scripts/public_surface.py`, or
`--json` for every row), run in a development environment with every first-party plugin installed editable and
linearmodels, arch and scikit-learn present (the plugins' optional libraries, such as sequence-jacobian, were not).
It imports pymetrix for the top level, the dialogs, the settings registries, the extension API and the renames, and
reads the source for modules, plugins' and examples' imports and the changelog. Its test is
`tests/test_public_surface_inventory.py`. The changelog table was read by hand: the script's crude counts only work
from a31, when entries started to say "results change".

## Summary

- **The surface is large and mostly unlabelled.** `pymetrix` exports 504 names (304 classes, 196 functions, three
  modules and `__version__`), plus 88 names it hands on from the macro, seasonal and finance plugins. Of the 304
  classes, 51 carry a maturity tier; none of the 196 functions can carry one. There are 388 public modules outside the
  app, 154 of them without `__all__`.
- **Maturity is recorded on settings and dialogs, not on what users call.** The tiers sit on the registered settings
  classes (95 of 118 tiered) and on dialogs (100 of 214 core dialogs tiered). `VAR`, `Equation`, `SARIMA`, `Dataset`,
  `TVPVAR` and 116 other non-result classes at the top level have no tier, so `help()` and the API pages say nothing
  about them; docs/features.md's column (28 stable, 170 beta, 40 experimental rows) is the only record for them.
- **Plugins already keep to the declared surface,** which a test enforces: every first-party plugin imports only
  `pymetrix.extension` and the 16 stable modules. But the extension API is wide (207 names, 178 of them used by a
  first-party plugin, 133 by pymetrix-macro alone), and 89 of its names are public aliases of private objects.
- **Users and the examples reach past it.** The docs and examples import from 18 public modules that are not in
  `STABLE` and carry no promise, among them `pymetrix.stats`, `pymetrix.models`, `pymetrix.calls`, `pymetrix.codec`
  and `pymetrix.estimation.priors`. The plugin-writing example uses `pymetrix.plugins` and `pymetrix.forms` where
  `pymetrix.extension` has the same objects. No doc or example imports a private name.
- **Signatures would lock in their argument order.** 102 of the 196 top-level functions take more than four
  arguments by position, and only 20 have any keyword-only argument; 212 of the 290 exported dataclasses take more
  than four fields by position. A beta that promises signatures would freeze every one of those orders.
- **Deprecated names: 74 callables still take a renamed argument** (the a23 conventions: `alpha`, `level`, `reps`,
  `x`, `y`, ...), announced in a30 for removal in 0.1.0b1.
- **Public behaviour still changes every alpha.** a30 removed 44 names and changed nine results; a31 removed two
  names and a recorded call, and marked ten entries "results change". Saved projects kept opening through both.

## 1. The public surface, measured

### The top level

| What | Count | Note |
| --- | --: | --- |
| Names in `pymetrix.__all__` (core) | 504 | 475 in a30; a31 added 32 and removed `growth_at_risk` and `GrowthAtRisk` |
| classes | 304 | 132 of them result classes (`Fitted*`, or a type with registered views) |
| functions | 196 | 71 take `data` first; the rest take a fit, a model, a path, values... |
| modules | 3 | `nowcast`, `priors` (`pymetrix.estimation.priors`), `toolkit` |
| Lazy names from plugins | 88 | pymetrix-macro 37 (in `__all__` when installed), pymetrix-finance 49, pymetrix-seasonal 2 |
| Lazy names shadowed by a core name | 1 | `FactorModel`: `pymetrix.FactorModel` is the core's factor model, so pymetrix-finance's `FactorModel` listed in `_FINANCE` is unreachable that way |

`from pymetrix import *` gives a different set with pymetrix-macro installed than without it (`__all__` grows by 37).

### Modules

| What | Count |
| --- | --: |
| Public modules outside the app (no part of the dotted name starting with `_`) | 388 |
| with a literal `__all__` | 234 |
| without one (every public name defined counts as exported) | 154 |
| App modules (`pymetrix.ui`, `pymetrix.app`, `__main__`) | 51 |
| Private modules (`pymetrix._api`, `pymetrix.models._kalman_compiled`, ...) | 23 |
| Stable modules for plugins (`pymetrix.extension.STABLE`) | 16 |

The 16 stable modules are `pymetrix`, `extension`, `errors`, `data`, `output`, `figures`, `estimation`,
`statespace`, `metadata`, `commands`, `translation`, `disclosure`, `expr`, `mcmc`, `nuts` and `ext.connectors`.
"Stable" there means "a plugin may import from it", not the maturity tier: `pymetrix` itself is in the list, with
its experimental classes.

The guide's "Reading and writing projects from programs" also documents `pymetrix.calls`, `pymetrix.codec`,
`pymetrix.saved` and `pymetrix.build` as public and provisional before 1.0 (tests/test_public_interface.py), and the
client-integration note (docs/design/client-integration.md, R1) tells a client application to keep to the stable
modules. So there are three overlapping statements of what is public: `__all__`, `STABLE`, and the guide's list.

### Dialogs (command identifiers)

| Provider | Identifiers |
| --- | --: |
| pymetrix (core) | 214, 28 of them recorded but out of the menus (retired dialogs kept for old projects, and typed code) |
| pymetrix-finance | 28 |
| pymetrix-macro | 26 (all `pymetrix:`-prefixed, from when the DSGE layer was in the core) |
| pymetrix-text | 16 |
| pymetrix-official-stats | 8 |
| pymetrix-fiscal | 5 |
| pymetrix-eviews | 2 |
| pymetrix-ha | 1 |
| **Total** | **300** |

Schema versions: 261 at 1, 34 at 2, 4 at 3, one at 4 (Calculate series). Every identifier matches
`prefix:snake_name`, and the defaults of the core's and pymetrix-macro's are frozen in tests/fixtures/defaults.json
(301 entries, with the registered settings classes).

### Settings classes

The registered settings classes, the objects a fit or test is configured with and that projects save:

| Group | Count | Untiered |
| --- | --: | --- |
| methods (`OLS`, `IV`, `GARCH`, the learners...) | 43 | 0 |
| tests | 40 | 0 |
| filters | 6 | 0 |
| variances | 6 | 0 |
| seasonal | 4 | 4 (`STL`, `Classical`, `X13`, `TramoSeats`) |
| systems | 5 | 5 (`SystemOLS`, `TwoSLS`, `SUR`, `ThreeSLS`, `FIML`) |
| models | 10 | 10 (`VAR`, `VECM`, `SARIMA`, `Theta`, `STLForecast`, `ExponentialSmoothing`, `UnobservedComponents`, `BMA`, `ThresholdAR`, `LocalProjection`) |
| solvers | 4 | 4 (`Newton`, `GaussSeidel`, `PerfectForesight`, `FirstOrder`) |
| **Total** | **118** | **23** |

### The extension API

- Version 1.22 (`pymetrix.plugins.API`); major versions supported: `("1",)`. a30 shipped 1.18; a31 added 1.19 to 1.22,
  all additive.
- `pymetrix.extension.__all__`: 207 names (8 defined there, 199 loaded lazily from inside pymetrix).
- 89 of the 199 are aliases of private objects: a private attribute (`eviews_statements` is
  `pymetrix.models.eviews._statements`; `figure_views` is `pymetrix.views._figure`) or a private module
  (`capture` from `pymetrix._capture`, `open_archive` from `pymetrix._archive`, the trading calendar from
  `pymetrix._calendar`). The alias is the promise, but nothing at the definition tells someone changing it that a
  plugin depends on it.
- The first-party plugins use 178 of the 207 names; pymetrix-macro alone uses 133, among them 23 `dialog_*`,
  `plan_*`, `stochastic_*` and `mcmc_*` helpers that are the DSGE layer's former internals. 29 names are used by no
  first-party plugin (the translation framework's main names, which pymetrix-eviews and pymetrix-r take from
  `pymetrix.translation` instead; the Parquet, balancing and seasonal helpers added in 1.14 for official statistics).
- Plugins declare the minor version they need (`PluginInfo.api`, where it is declared: 1.5 for pymetrix-guide up to 1.22 for
  pymetrix-mixedfreq), but every plugin's `pyproject.toml` floors pymetrix at `>=0.1.0a31` and none has a ceiling.

### The project file format

- `FORMAT_VERSION = 2` (steps by stable identifier and schema version; 1 was by class name, to October 2026). A
  file with a newer format is refused with a message.
- 45 dialog migrations and 57 recorded-call migrations keep older steps opening; 39 dialogs are past schema 1.
- A step whose dialog or call was removed (a31's `growth_at_risk`) is kept in the History, marked removed and not
  run, and written back unchanged on save.
- The manifest records the build (pymetrix's and the first-party plugins' versions and source).

### Errors

`pymetrix.errors` has one hierarchy of 12 errors and one warning under `PyMetrixError`, each also the built-in kind
(`DataError` is a `ValueError`). The top level exports five of them (`PyMetrixError`, `DataError`, `NotFoundError`,
`SpecificationError`, `PlannedError`) plus `ModelError` and `VintageFileError`. `PlannedError` is no longer raised
anywhere (a30 turned the last four "planned for build stage" refusals into `SpecificationError`), yet
`pymetrix/__init__.py`'s docstring still says planned features "exist in their modules as placeholders that raise
`NotImplementedError`", naming GMM, quantile regression, factor models, Monte Carlo and sign restrictions, all of
which are exported and work. The client note's R3 (a stable `code` and `details` on errors) is not built.

## 2. By maturity tier

The tier is a class attribute (`maturity: ClassVar[str]`, one of stable, beta, experimental), shown on the class's
help page; docs/features.md's column may not claim more than the classes it names
(tests/test_features_maturity.py).

| What | Stable | Beta | Experimental | None |
| --- | --: | --: | --: | --: |
| Top-level classes (304) | 20 | 30 | 1 (`BART`) | 253 |
| of which result classes (132) | 0 | 0 | 0 | 132 |
| of which other classes (172) | 20 | 30 | 1 | 121 |
| Top-level functions (196) | can't carry a tier | | | 195 |
| Registered settings classes (118) | 47 | 45 | 3 (`arellano_bond`, `blundell_bond`, `bart`) | 23 |
| Core dialogs (214) | 7 | 87 | 6 | 114 |
| Plugins' dialogs (86) | 0 | 3 (pymetrix-macro) | 32 (text 16, official-stats 8, fiscal 5, macro 2, ha 1) | 51 (finance 28, macro 21, eviews 2) |
| docs/features.md rows (238) | 28 | 170 | 40 | (rows only) |

The seven stable dialogs are Equation, VAR, VECM, Johansen, Forecast, Impulse responses and Variance decomposition.
The 20 stable top-level classes are all settings classes (`OLS`, `IV`, `ML`, `Quantile`, `GARCH`, `EGARCH`, `TARCH`,
`HP`, `BaxterKing`, `ChristianoFitzgerald`, `Hamilton`, `MovingAverage`, `CochraneOrcutt`, `PraisWinsten`, and
linearmodels' `IVGMM`, `LIML`, `RandomEffects`, `Between`, `FirstDifference`, `FamaMacBeth`).

**What this means for a beta:** the tier is where a user looks least. Someone who calls `pm.TVPVAR(...)` (an
experimental row in features.md: "TVP-VARs with stochastic volatility") or `pm.favar(...)` sees no tier anywhere
in Python; only the features page says so. The tiers of the dialogs and settings follow validation evidence well;
the gap is coverage of what users import.

Experimental, by features.md's areas: models' solution and estimation (10 rows, mostly in pymetrix-macro), programs
and translators (7: EViews programs and workfiles, R scripts, mixed frequency), fiscal (5), app (4: the Windows
setup, exercise packs, guided case studies, the MCP server), time series (4: transfer functions, BVAR-SV/FAVAR/MS-VAR,
TVP-VAR, joint disaggregation), inference (3: gets/isat, specification curves, simulation estimators), micro (3:
dynamic panel GMM, interactive fixed effects, causal forests), bootstrap (2) and one each in single equations (GMM
with own moments) and machine learning (BART). Nowcasting, data and finance have no experimental rows.

## 3. Gaps

### 3.1 Public names without a tier

- 253 of 304 top-level classes, including all 132 result classes. A result's maturity is its estimator's, so result
  classes need no tier of their own if the rule is written down; that leaves 121 specification and utility classes.
  Many of those are estimators or models whose features.md row has a tier (`VAR`, `VECM`, `SARIMA`, `Logit`,
  `Probit`, `Tobit`, `MIDAS`, `Bridge`, `DynamicFactor`, `TVPVAR`, `BVARSV`, `MSVAR`, `QuantileVAR`, `TemporalDisaggregation`,
  `JointDisaggregation`, `MarkovSwitching`, `LocalProjection`, `Bootstrap`, `MonteCarlo`, ...); the rest are data
  and infrastructure (`Dataset`, `TimeAxis`, `Variable`, `Provenance`, `Figure`, `Table`, `Report`, `Theme`, errors),
  for which a tier means "this interface is stable", a different question from "these numbers are validated".
- All 196 top-level functions: `at_risk`, `double_ml`, `causal_forest`, `favar`, `gets`, `isat`, `learner_race`,
  `reconcile`... A function has no `maturity` attribute, and its help page shows none.
- 23 registered settings classes (the table in section 1) and 114 core dialogs.
- Modules: no module states a status; the only module-level statement is `STABLE`.

### 3.2 Private modules and names that users or plugins reach into

- **First-party plugins: none directly.** tests/test_plugin_imports.py reads every plugin's source and allows only
  `pymetrix.extension` and `STABLE`, with no private names; its allow-list has been empty since extension API 1.13.
  One plugin reaches the top level by name at run time (`getattr(pymetrix, key)` in pymetrix-official-stats' QNA
  round), which is within `STABLE` but unchecked.
- **Indirectly, through 89 aliases** (section 1): pymetrix-macro's 133 extension names make the DSGE layer's former
  internals part of the extension API. That is the 1.16 decision, not a leak, but it is the largest single block of
  the API and the least designed for outside use (`dialog_values`, `dialog_regime_problems`, `plan_state_of`,
  `stochastic_garch`, `RICCATI_TOL`, `MCMC_TARGET`).
- **Examples and docs, outside `STABLE`** (no private names; these are public modules with no promise):

  | Module | Where it is taught | What |
  | --- | --- | --- |
  | `pymetrix.plugins` | examples/custom_wrapper.py, docs | `PluginInfo`, `plugin_context`, `register` (the same objects as in `pymetrix.extension`) |
  | `pymetrix.forms` | examples (custom estimator, solver, wrapper), docs | `Widget` (the same object as `pymetrix.extension.Widget`) |
  | `pymetrix.adapters` | examples/custom_wrapper.py | `backend`, `require` (`require` is also in `pymetrix.extension`) |
  | `pymetrix.calls`, `pymetrix.codec` | the guide (projects from programs) | `Call`, `make_call`, `Ref`, `decode` |
  | `pymetrix.stats` | docs, forecasting notebooks | `binary_scores`, `pesaran_timmermann`, `roc_curve`, `stepm`, loss functions |
  | `pymetrix.models` | modelling quickstart, guide | `Model`, `Newton`, `GaussSeidel`, `PerfectForesight`, `stability_mapping` |
  | `pymetrix.estimation.priors` | guide, course notebook | `Normal`, `Beta`, `Gamma`, `InvGamma`, `InvGamma1` |
  | `pymetrix.nowcast` | guide | `combine`, `fill_edge`, `realign`, `cross_edge_fills` |
  | `pymetrix.sensitivity` | guide | `forecast_at`, `irf`, `long_run` |
  | `pymetrix.testing` | course notebooks, teaching docs | `check_course`, `check_case_study` |
  | `pymetrix.exercises` | exercise-pack docs | `load_pack`, `check`, `data_commands` |
  | others, once each | docs | `pymetrix.io.scan`, `pymetrix.data.each.preview_each`, `pymetrix.disaggregation.ChowLin`, `pymetrix.estimation.criteria`, `pymetrix.ext.sklearn.ElasticNet`, `pymetrix.report.ReportTemplate`, `pymetrix.models.templates` |

  A new plugin's generated tests (`pymetrix.plugin_template`) also import `pymetrix.commands.registry` and
  `pymetrix.views`, outside `STABLE`.

### 3.3 Inconsistent signatures after the a30 conventions work

The conventions test (tests/test_api_conventions.py) holds the vocabulary: every group of the rename table landed
but V1 (`variable` -> `series`, 19 callables) and P1 (`start` -> `start_params`, 5), which the owner did not approve,
and 15 deliberate exceptions are listed with reasons. What the vocabulary test does not cover:

- **Positional order.** 102 of 196 top-level functions take more than four arguments by position
  (`surveillance_heatmap` 28, `early_warning` 26, `learner_race` 24, `at_risk` 17); 20 have any keyword-only
  argument. 212 of 290 exported dataclasses (settings and specifications) take more than four fields by position,
  and 9 are keyword-only throughout. Inserting an argument anywhere but the end, which the alphas do often, is
  breaking for a caller who passes by position.
- **Two forms of one thing.** `ols(...)` beside `Equation(...).fit(OLS())`; `dataset = as_dataset`. Most other
  function and class pairs (`did` and `DiD`, `backtest` and `Backtest`) are a function and the result it returns,
  which is consistent.
- **The first argument.** 71 functions take `data` first; others take `fit`, `model`, `equation`, `obj`, `values`,
  `scores` or `source`, each consistent within its family.
- **Verbs on results** (the conventions note, section 2): a30 and a31 added `summary`, `provenance` and `params`
  widely; `params` is still a stub raising `NotSupportedError` on some result types (25 when the note counted, fewer
  since), and `predict` on 54 by design.
- **`V1` and `P1`**, if the owner wants them before the beta: these are the last renames that would be cheap now and
  breaking later.

### 3.4 Deprecated names still present

74 public callables (module functions, classes' `__init__` and methods) still accept a renamed argument through
`renamed_arguments`, with a `DeprecationWarning`: `alpha` (32), `level` (14), `reps` (10), `x` and `y` (8 each),
`horizons` (5), `replications` (4), `covariates` (3), `h` (1). They are the a23 renames, which a30 announced "will be
removed in 0.1.0b1"; saved projects keep opening through their call and dialog migrations either way. The
deprecated aliases of the error classes (`pymetrix.models.solvers.ModelError` and four others, the same classes
re-exported from their old modules since a30) have no warning and no announced removal.

### 3.5 What a beta would lock in that looks wrong

1. **A flat namespace of 504 names** whose size grows each alpha (475 to 504 in one release), with three modules in
   it and `__all__` depending on whether pymetrix-macro is installed. Every one becomes a promise.
2. **Positional order everywhere** (3.3): the cheapest fix is now, before anyone depends on it.
3. **Two meanings of "stable".** The maturity tier ("its numbers are checked against an independent
   implementation") and `STABLE` ("a plugin may import from it") use one word for different promises, and `STABLE`
   includes `pymetrix`, whose classes run from stable to experimental.
4. **The extension API carries internals.** 89 aliases of private objects, with nothing at the definition to say a
   plugin depends on it; 23 of them are dialog, plan, simulation and sampler helpers that only pymetrix-macro could use.
5. **`FactorModel` collides** between the core and pymetrix-finance; whichever the beta keeps at the top level is
   then fixed.
6. **`PlannedError` and a stale module docstring** promise placeholders that no longer exist.
7. **Plugin version ranges with no ceiling.** Every plugin needs `pymetrix>=0.1.0a31` and nothing caps it, so a
   breaking 0.2 would install under every plugin published before it.
8. **Python 3.11 to 3.13 only.** Python 3.14 (October 2025) is not in the classifiers or CI, and 3.15 is due or out;
   a beta that names its Python window should start from a current one.
9. **Telemetry and app helpers in the library's namespace** (`report_problem`, `count_usage`, `usage_summary`,
   `clear_usage`, `register_sdmx_provider`): defensible, but they are part of what `from pymetrix import *` gives.

## 4. What the plugins rely on beyond `pymetrix.extension`

Every first-party plugin imports only from `pymetrix.extension` and `STABLE`. Beyond `pymetrix.extension`:

| Plugin | Extension names | Other stable modules (names) |
| --- | --: | --- |
| pymetrix-macro | 133 | `pymetrix` (20), `expr` (11), `mcmc` (10), `metadata` (7), `figures` (6), `errors` (4), `statespace` (4), `estimation` (2), `nuts` (2), `output` (2), `commands` (1), `data` (1) |
| pymetrix-finance | 31 | `figures` (8), `estimation` (3), `metadata` (3), `statespace` (3), `pymetrix` (2), `errors` (2), `ext.connectors` (2), `commands`, `data`, `output` (1 each) |
| pymetrix-eviews | 25 | `translation` (50), `pymetrix` (5), `errors` (4), `commands` (3), `metadata` (2), `data`, `output` (1 each) |
| pymetrix-text | 22 | `figures` (5), `errors` (3), `metadata` (2), `pymetrix`, `commands`, `output` (1 each) |
| pymetrix-fiscal | 18 | `figures` (7), `pymetrix` (4), `errors` (2), `commands`, `metadata`, `output` (1 each) |
| pymetrix-official-stats | 18 | `pymetrix` (11), `errors` (4), `commands`, `metadata`, `output` (1 each) |
| pymetrix-mixedfreq | 18 | `pymetrix` (5), `errors` (3), `commands`, `estimation`, `expr` (1 each) |
| pymetrix-ha | 14 | `figures` (6), `pymetrix` (4), `commands`, `data`, `errors`, `metadata`, `output` (1 each) |
| pymetrix-assistant | 10 | `disclosure` (4), `pymetrix` (2), `commands` (2), `output` (1) |
| pymetrix-labbook | 8 | `commands` (3), `errors` (3), `pymetrix` (2) |
| pymetrix-timeseriesdesk | 8 | `metadata` (4), `data`, `errors` (1 each) |
| pymetrix-r | 5 | `translation` (26), `errors` (2), `pymetrix` (1) |
| pymetrix-guide | 4 | `pymetrix` (3), `commands`, `errors` (1 each) |
| pymetrix-seasonal | 3 | `errors` (2), `ext.connectors` (2), `commands` (1) |

So the plugins' real dependency is wider than `pymetrix.extension`: `pymetrix.figures` (the figure classes),
`pymetrix.translation` (pymetrix-eviews and pymetrix-r, 76 names between them), `pymetrix.metadata`
(`Provenance`, `Variable`), the top level (`Dataset`, estimators) and `pymetrix.commands` (`Session`, `Command`).
A beta's promise to plugins has to cover those modules' public names too, which is what `STABLE` already says, but
not yet with a version or a test of each name. tests/test_extension_plugin_surface.py and
tests/test_plugin_imports.py hold the import rule; nothing pins the set of names.

## 5. How much changed between recent alphas

| | 0.1.0a30 (18 Dec) | 0.1.0a31 (22 Dec) |
| --- | --- | --- |
| Names removed, no alias | 44: the 19 keywords and 23 attributes deprecated before the first public release, `Equation.require_target()`, and `pymetrix.backend` (with the `jax` extra) | 3: `growth_at_risk`, `GrowthAtRisk` (and its recorded call and dialog), and pymetrix-finance's own `kupiec` and `dynamic_quantile` |
| Renamed or moved, old name kept | error classes moved to `pymetrix.errors` (old imports still work); one dialog renamed (Nonlinear impulse responses) | `Growth at risk…` became `At risk…` (new identifier; old steps kept, not migrated) |
| Dialogs retired from the menus (kept registered, steps still run) | 8 (two Calculate series variants, three Release calendar sources, Binary forecast scores, Conditional logit marginal effects, VECM lag selection), and File → Browse series… removed | 0 |
| Results that change | 9, in the release's summary (a year as a span's end; `C()` level order; `y ~ -1 + x`; Breusch-Godfrey without a constant; least-squares `params.interval()`; the band dialogs' defaults; Calculate series' Keep up to date; spatial robust LM tests; pymetrix-r's `lm(y ~ -1 + x)`) | 10 entries marked "results change" (skewed-t fits in `at_risk`, besides its more accurate quantiles; combined nowcasts; Diebold-Mariano on nowcast backtests; min-RSS disaggregation; disaggregation's conversion default; MIDAS intervals; refused disaggregation terms; chain-linked `reconcile`; two in translated EViews programs) |
| Newly refused inputs | bad arguments (e.g. `forecast(2)` on SARIMA), and limits raised as `SpecificationError` | chain-linked volumes in `reconcile`; `seasonal()`, `C()`, `fe()` in disaggregation formulas; soft constraints with min-RSS methods |
| Defaults changed | Calculate series' Keep up to date (schema 4, with a migration); the band dialogs follow each model | `TemporalDisaggregation(conversion=None)` (from the series' measure; was sum) |
| Top-level `__all__` | 475 | 505 (+32, -2) |
| Extension API | 1.18 | 1.22 (four additive minors) |
| Project format | 2 | 2 |
| Saved projects | all open (migrations) | all open; removed steps kept and marked |

Earlier releases follow the same pattern: a26 moved the DSGE layer into a plugin, a23 renamed arguments across the
API (the 74 still warning), and each of a22 to a26 has a "Changed results" section. The project file format and the
migrations held through all of it; the Python API did not, by design while it was an alpha.

**What that rate means for the beta.** At about two releases a week, with every release removing or changing
something public, a beta that promises "no breaking change without a deprecation cycle" needs either a slower
cadence or a narrower promise. The proposal recommends the narrower promise, tied to the tiers.
