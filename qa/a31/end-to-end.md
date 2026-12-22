# 0.1.0a31 end-to-end QA: the new paths, three ways

Each new 0.1.0a31 path was run three ways, which must give the same numbers, labels, units, sample and provenance
(numbers to 1e-9, relative; everything else exactly):

- **app**: each step through its generated dialog (`pymetrix.ui.qt.command_dialog`, offscreen Qt), filled in from the
  step, its code checked against the session's, and accepted with OK; or, where the app uses another widget (Get data,
  File → Open), that widget.
- **script**: the session's Python script (`Session.script()`) run in a fresh namespace.
- **project**: the project saved and reopened with `load_project`, every step computed again.

The shared helper is `tests/_three_ways.py`. The gates are marked `release_gate`:

- `tests/test_release_gates_a31_data.py` (paths 1, 2, 6)
- `tests/test_release_gates_a31_risk.py` (paths 4, 5)
- `tests/test_release_gates_a31_qna_old.py` (paths 3, 7)

No test uses the network. FRED and DBnomics answer from recorded responses in `tests/fixtures/connectors`, and the FRED
key is the obvious dummy of `tests/test_fred_api_route.py`.

| path | app | script | project | issues | action |
|---|---|---|---|---|---|
| 1. FRED with a key (web service) | pass: four Load from connector dialogs (latest, ALFRED vintage, UNRATE, start/end with a rename); Get data with the key typed in | pass: same values, periods, labels, units, source, vintage, metadata | pass: the data as read; FRED not asked again, even with the key gone and FRED refusing | the key is in none of: script, History, metadata, provenance, saved project bytes (archive members too), cache, DEBUG log, dialog code/preview, error box, failed-step record. Design question Q1 (seasonal adjustment label) | gate tests added |
| 1. FRED without a key | pass: the error box shows `FredDownloadRefused`'s message with the key instructions (latest and vintage), no traceback; Get data the same | pass: raises `FredDownloadRefused` with the same message | pass: a project read with a key reopens without one | none | gate tests added |
| 2. SDMX output (pymetrix-official-stats[sdmx]) | **API only**: no dialog writes SDMX. The app way is the plugin's dialogs (classification, weights, Compile price index) followed by a Code window step calling `read_structure`, `sdmx_frame`, `validate`, `write_sdmx` | pass: identical frame, validation issues, SDMX-CSV and SDMX-ML text; the CSV reads back through pysdmx | pass (trusted reopen) | Q2: no dialog | gate test added |
| 3a. QNA two-step: Denton per component, then Reconcile `relative` | pass: Load data ×2, Temporal disaggregation ×3, Reconcile | pass | pass; reproduces the IMF QNA Manual's Examples 6.7 and 6.8 within a printed digit | none | gate test added |
| 3b. Denton (proportional, additive) with fewer than three years | pass (one year); Chow-Lin with one year refused in an error box, no traceback | pass | pass; checked by hand | **bug**: Denton with an aggregation matrix was still refused below three values; the regression methods' refusal did not say Denton needs one | fixed (`disaggregation.py`), test added |
| 4. At risk: FitAtRisk with skewed t, skew normal (with an end), normal (upper tail, `point`, 9 bootstrap draws), interpolated (both tails, a restriction and bounds) | pass | pass: same quantiles, risk measures, fitted parameters, coefficients, bands, summaries, provenance | pass, no warnings | **bugs**: the interpolated fit's `risk()` (the Risk view) took 515 s for 80 periods; fitting the skewed t printed "overflow encountered in exp". Q4 (skewed-t speed) | both fixed (`stats/predictive.py`, `quantile_risk.py`; 515 s → 6 s, same values), tests added |
| 4. BacktestAtRisk, expanding and rolling (window 40) | pass | pass | pass | none | gate test added |
| 4. Kupiec and dynamic quantile | **API only** (`pymetrix.stats.kupiec`, `dynamic_quantile`): no dialog or view tests an at-risk backtest's hits | applied to each path's backtest hits: agree; Kupiec checked by hand | agree | Q3: no app path | tested from the API on all three paths |
| 5. Density calibration tests dialog on an equation backtest (whole interval, upper tail with a seed, weighted CRPS with a threshold) | pass | pass | pass | cosmetic: `interval=[0.0, 1.0]` written even at the default | none |
| 5. … on the at-risk backtest (lower tail; weighted CRPS, rolling) | pass | pass | pass | none | gate test added |
| 5. … on a quantile bridge's nowcast backtest | pass | pass | pass when computed again; **bug** when restored from the project's saved results | **bug**: the restored step's code was `nbt.density_calibration(...)`, which fails (a nowcast backtest has no such method) | fixed (`Session.restore` records the session's code, `nbt.as_backtest()...`), test added |
| 5. PIT histogram bands, weighted CRPS columns | pass: bands equal the binomial 90% interval | pass | pass | none | gate test added |
| 6. DBnomics search within a dataset (Get data) | pass: IMF → IMF/CPI chosen (Source points at it), search asks only that dataset's series; the series found is described, added and read; its Load from connector dialog gives the same data | pass | pass: DBnomics not asked again | none | gate test added |
| 7a. a30 project with the Growth at risk dialog step (`pymetrix:fit_growth_at_risk`, with a30's pickled result) | pass after fix: note *Steps no longer in pymetrix*, no error box; step in History marked not run | the step is a comment giving the reason | opens trusted or not; the other steps run; **file bytes unchanged**; saving writes the step back unchanged | **bug**: said the step "comes from pymetrix, which is not installed: pip install pymetrix", and the app showed *Plugins needed … pymetrix 0.1.0a30* | fixed (`commands/missing.py`, `project.py`, `session.py`, `script_export.py`, `ui/qt.py`, `ui/plugins_qt.py`), tests added |
| 7b. a30 project with a recorded `growth_at_risk` call and typed code using its result | pass after fix | pass after fix: each step unrun gives its own reason | as 7a; the code that uses the result is kept unrun and says why | same bug; also every kept-unrun step's script comment said "its typed code is not trusted", whatever the reason | fixed, tests added |

The a30 fixtures (`tests/fixtures/projects/gar_dialog_a30.pymx`, `gar_call_a30.pymx`) are real saves by pymetrix
0.1.0a30 from PyPI, in a separate virtual environment, made by `tests/fixtures/projects/make_gar_a30.py`. The call
project's step was recorded with `make_call` and `Session.run`, because a30's Code window records typed code as
`RunCode`, not as a call.

## Fixes

- **Removed steps on opening.** `commands/missing.py` has a table of steps and calls pymetrix has removed
  (`REMOVED`). A step in it is kept as a `MissingStep(removed=True)` naming its replacement, and listed in
  `Session.removed_steps` (not `missing_plugins`). File → Open shows *Steps no longer in pymetrix*.
- **Script comments for unrun steps.** `_not_run` uses the record's own reason.
- **Denton with an aggregation matrix** needs one low-frequency value.
- **Interpolated predictive distributions.** The spline is built once per distribution, and the entropy integral is
  split at the quantiles. The skewed t's degrees of freedom use `expit`.
- **`Session.restore`** records `_dialog_code(cmd, session)`, as a run step does.

The CHANGELOG has these under Fixed. Its "Results that change (at risk)" sentence that old Growth at risk steps "open
with *Growth* as *Outcome*" contradicted Removed and the design note's decision (c) (no migration), and the code follows
(c). That sentence is removed. Removed now says how such a project opens.

## Questions for the owner

1. **FRED's seasonal adjustment label.** With a key, FRED's metadata says e.g. "Seasonally Adjusted Annual Rate", but
   the series keeps `adjustment="nsa"`, as on the anonymous CSV route (a test asserts both routes agree). Should the
   key route set `"sa"` from the metadata, so the two routes differ?
2. **SDMX output has no dialog.** In the app it is reachable only from the Code window. Is that intended for a31?
3. **No app path for Kupiec and the dynamic quantile test on an at-risk backtest.** Only the finance plugin's VaR
   backtests use them, yet At-risk backtest's help talks of the tail's hits. Should the at-risk backtest window get a
   Hit tests section, or should they stay API only?
4. **Skewed-t fitting speed.** About 0.15 s per period per horizon (Nelder–Mead over the finer quantile grid that a31
   brought for accuracy). That is about 2 minutes for 200 quarters × 4 horizons, and a bootstrap refits every draw.
   Accept it, or speed it up (warm starts across periods, a coarse grid inside the optimiser)?
5. **Opening an a30 growth-at-risk project.** It opens with the step marked (like a missing plugin), not read-only,
   and saving keeps the removed step verbatim. Confirm, or prefer a read-only open or dropping the step on save.
   `Session.removed_steps` is a new attribute beside `missing_plugins`.
6. Minor: a failed connector read (FRED refused) stays in History as a failed step, with the key removed from its
   text. Calibration scripts always write `interval=[0.0, 1.0]`.

Not fixed (existing pattern, not a31's): a step that fails, and dead or pruned steps on opening, still show
`Command.to_code()` without the session. For a forecast-evaluation step on a nowcast backtest that would read
`nbt.density_calibration(...)`, but those lines are only shown, never run.
