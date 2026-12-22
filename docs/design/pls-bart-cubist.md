# Partial least squares, BART and Cubist: where each can live

> **Status (20 December 2026).** Decided; PLS and BART built, Cubist not. This settles the licence questions left open by
> recommendation 7 of the IMFNow evaluation (`research/imfnow-evaluation.md` at the repository's root). IMFNow, the
> IMF's nowcasting framework in R (Abdel-Latif, Centorrino and Dovi 2026), has sparse PLS, BART and Cubist rules in
> its default suite of learners; pymetrix has none of the three. IMFNow is GPL-3, so nothing here may be taken from
> its code: each learner wraps a Python library and is written from that library's documentation and the papers.

## 1. The rule this applies

The core is BSD-3-Clause ("Licence: BSD-3-Clause", `docs/design.md`): every dependency of the core, required or
optional, must be under a licence that a BSD-3 package can depend on and be distributed beside, and wrappers for GPL
libraries live in separate packages, which choose their own licence and declare it in `PluginInfo`.

## 2. What was checked

Each library's licence from its PyPI metadata and the licence files in its source distribution (read 20 December
2026; the versions are the latest then).

| Learner | Library | Version | Licence | Bundled code | Requires |
|---|---|---|---|---|---|
| PLS | scikit-learn (`PLSRegression`) | 1.10.0 | BSD-3-Clause | none of note | already the `[ml]` extra |
| BART | stochtree | 0.4.5 (29 June 2026) | MIT | C++ from XGBoost and treelite (Apache-2.0), LightGBM (MIT), fast_float, nlohmann/json (MIT), Eigen headers (MPL-2.0), all listed in its `CPP_DEPS_LICENSE.md` | NumPy, pandas, SciPy, scikit-learn, matplotlib; wheels for Linux, macOS and Windows |
| BART | pymc-bart | 0.13.1 (16 August 2026) | Apache-2.0 | none | PyMC 6, ArviZ, numba, bartrs |
| BART | bartpy | 0.0.2 (2019) | none stated | none | unmaintained |
| BART | xbart | 0.1.8 (2020) | Apache-2.0 | none | unmaintained |
| Cubist | cubist | 1.2.2 (31 May 2026) | **GPL-3.0** | RuleQuest Research's Cubist 2.07 GPL Edition, C, "version 3 of the License, or (at your option) any later version" | NumPy, pandas, scikit-learn |

## 3. Decisions

1. **PLS goes in the core (built 20 December 2026)**, in `pymetrix.ext.sklearn`: `PLS(components=2, folds=5,
   scale=True)` wrapping `sklearn.cross_decomposition.PLSRegression` as a learner (a `FittedLearner`, like the
   forests and nearest neighbours), with the usual expanding-window cross-validation, whose RMSE is its forecast
   standard error, and a `components` grid for `tune_learner`. `fit.params` (and the tidy `fit.coefficients()`) give its
   coefficients on the original regressors, without standard errors. It is plain PLS: IMFNow's is *sparse* PLS (a lasso penalty on the
   weights), which scikit-learn does not offer; sparse PLS stays a known gap until a suitably licensed library or
   our own code is chosen.
2. **BART goes in the core as an optional extra, on stochtree**: a `[bart]` extra (`stochtree>=0.4.5`), the
   learner in a new `pymetrix.ext.bart` loaded only when the library is installed, as LightGBM and XGBoost are.
   stochtree is MIT, its bundled C++ is permissive or weak copyleft on unmodified headers (Eigen's MPL-2.0 binds
   only changes to Eigen's own files), it ships wheels, and it is maintained. pymc-bart is also compatible, but it
   brings PyMC and numba, far heavier than the learner warrants; bartpy and xbart are unmaintained. BART is a
   posterior: its draws give the forecast density directly, so the learner should expose them (`predictive_draws`),
   which backtests already read for density scores. Pin a minimum version and test against it, since stochtree is
   still 0.x and its interface may change. Not in `[all]` until it has been through a release.
   *Built as decided*: `posterior_draws` gives the draws of static predictions, and a BART fit's
   `predictive_draws(data, span)` gives simulated paths, which backtests score as densities, and
   `forecast(uncertainty="simulation")` takes its interval from them (opt-in: the default interval is the
   cross-validated RMSE's, like every other learner's, since the posterior's in-sample error variance may make it
   too narrow out of sample).
3. **Cubist cannot go in the core.** The `cubist` package is GPL-3 because it compiles RuleQuest's GPL edition of
   Cubist. A wrapper would be a separate package, `pymetrix-cubist`, licensed GPL-3.0-or-later, declaring so in
   `PluginInfo`, never named in the core's extras (not even `[all]`), and installed by users who accept the GPL.
   The core must not import it; it registers through the plugin entry point like any third-party method. This is
   **not scheduled**: Cubist is one learner among sixteen in IMFNow, the race already has rule-free tree ensembles,
   and a GPL package adds a licence a user of pymetrix must think about. Build it only if someone asks for Cubist by
   name.

## 4. What changes for a user

- `pip install "pymetrix[ml]"`: PLS, beside the learners already there.
- `pip install "pymetrix[bart]"`: BART, with posterior draws (`posterior_draws`) and densities scored in backtests.
- Cubist: not offered. If it is built later, `pip install pymetrix-cubist`, whose GPL-3 licence Help → Plugins shows.

## 5. Numbers will differ from IMFNow's

IMFNow's learners are R packages. The Python libraries above are separate implementations, with their own defaults,
priors (BART) and random streams, so a pymetrix race and an IMFNow run on the same data will not give the same
numbers even with matching settings. Cross-checks against IMFNow (the Brazil exercise of the evaluation) should
compare rankings and broad accuracy, not digits.
