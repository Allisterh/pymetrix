# Keeping main green and making a release

This page is for maintainers and for anyone (or any AI-assisted session) that pushes to `main`. It was written after
an integration in November 2026 that put eight branches on `main` at once and broke CI three times in a row; each
rule below answers one of the things that went wrong.

## Main is always green

- **Nothing reaches `main` before CI has passed on a branch.** Push the branch (or the WIP branch) and start the
  `tests` workflow on it (Actions → tests → Run workflow, scope `linux`), and wait for every job. `main` then moves by
  fast-forward to that green commit. The push to `main` runs the everyday set again, which also checks `main` itself.
- **Windows on the release commit.** The `release` scope adds Windows and every Python; it runs on the release
  commit (step 4 of the checklist), and on a branch whenever a change needs Windows (fonts, layout, paths, Qt).

## Which jobs run when

The repository is public, so its standard GitHub-hosted runners are free.

| Event | Jobs |
|---|---|
| push to `main`; pull request; Run workflow with scope `linux` (the default) | full on Linux (Python 3.11, 3.13 and 3.14) and macOS (3.13), oldest supported versions, installed wheel on Linux, no extras (3.13); tests marked `slow` skipped |
| Run workflow with scope `release`; weekly (Mondays, 06:00 UTC, on `main`) | full on Linux (3.11, 3.12, 3.13, 3.14), macOS (3.13) and Windows (3.11), with the `slow` tests; installed wheel on Linux, Windows and macOS, no extras (3.11, 3.13, 3.14), oldest supported versions, without them |
| Run workflow with scope `slow`; nightly (03:00 UTC, on `main`) | the `slow` tests only, on Linux (3.13) with every extra |

The weekly `release` run shows a Windows or macOS problem between releases; when it fails, fix it before the next
release rather than at the release commit. A scheduled run that fails emails whoever last changed the schedule in
`tests.yml` (GitHub's rule), so check the Actions page on Mondays as well.

**Slow tests.** A test that still takes more than about 20 seconds after trimming (smaller samples, fewer draws, a
fitted object shared by a module- or session-scoped fixture) is marked `@pytest.mark.slow`. Everyday runs, local and
CI, skip it; `pytest --run-slow` or `PYMETRIX_SLOW=1 pytest` runs it, and `pytest -m slow --run-slow` runs only those.
Run the slow tests of the files you change before pushing; the nightly run catches the rest within a day. Trim before
marking: a marked test is checked once a day rather than on every push.

Branches merged into `main` are deleted by `branch-cleanup.yml`, on Mondays and by hand (Actions → branch cleanup → Run
workflow; tick "dry run" to see the list first): only a branch with no commit that `main` lacks, no open pull request
and no commit in the last two days, never `main`, a protected branch or a tag.

**Live provider checks.** `live-providers.yml` runs weekly (Wednesdays, 04:17 UTC) and by hand (Actions → live
providers → Run workflow): one job per provider group (FRED and ALFRED, the World Bank, each SDMX provider, DBnomics,
Statistics Canada and the Bank of Canada, the Philadelphia Fed, Rates and markets: the U.S. Treasury and Fiscal Data,
the New York Fed, the Board's GSW curves, the OFR, Japan's Ministry of Finance and the Bank of Japan, Emerging markets:
the Banco Central do Brasil, the BCRP and the HKMA) makes one or two small requests through pymetrix's
public API and asserts the shape, frequency, a plausible range of values and the metadata, and for the catalogues a
search that finds a known dataflow or series and a structure with its dimensions (`checks/live/providers.py`); the
summary job's table lists every check as ok, failed or skipped. FRED's search, its metadata and ALFRED's vintages
need the repository secret `FRED_API_KEY` and are skipped without it, as are FRED's reads by ID and by vintage (through
FRED's web service). The anonymous downloads (`fredgraph.csv`, `alfredgraph.csv`) are checked on their own: FRED's
refusal (HTTP 403, since December 2026) is shown as skipped with its message, not as a failure. The checks are outside pytest's `testpaths`, so
the normal suite never touches the network; `tests/test_live_checks.py` tests their logic offline and fails when a
connector or SDMX provider is added without a check. When a check fails, read its message in the table and the
responses' first KB in the group's `live-responses-` artifact, then run that group again by hand: a provider down for
a day passes the next time, and needs nothing. A failure that repeats is a change at the provider (an address, a
format, a code list, a unit): reproduce it with `python checks/live/run.py run GROUP` on a machine that can reach the
provider, record the new response as a fixture, fix the connector with a test against it, and say so under the next
release's Fixed. Change a check's expectation only when the provider's data legitimately changed (a rebasing, a
renamed dataflow), never to make a broken read pass.

The R comparison for TRAMO-SEATS (`jdemetra-reference.yml`, against rjd3tramoseats) runs weekly and on demand, and on
a pull request only when it touches `packages/pymetrix-seasonal/`, the core modules the plugin builds on
(`seasonal.py`, `jdemetra.py`, `extension.py`) or the workflow itself. Start it on the release commit along with the
`release` scope when the release changes anything it covers.
- **Small batches.** Merge one or two related changes at a time, so that when CI fails it is clear which change
  caused it.
- **One writer at a time.** When several people or sessions are working, only one pushes to `main` at a time; the
  others work through pull requests. If `main` moved while you worked, merge it in and test again before pushing.
- **No fix without evidence.** Reproduce a CI failure, or have a log or stack dump that names its cause, before
  pushing a fix. A plausible explanation that has not been checked is not a fix; say so if a fix is unproven.

## Testing what CI tests

CI's jobs differ from a developer's machine in ways that have each broken `main`:

| CI job | What is different | How to check locally |
|---|---|---|
| full, Windows | the offscreen Qt platform has no fonts: every character is drawn as a box as wide as the font size | run layout and font tests with the box-font emulation used in the November 2026 fixes (commit ee96dd9 describes it) |
| full, Python 3.11 | the newest PySide6 on the oldest Python | keep a 3.11 environment with current dependencies |
| oldest supported versions | every dependency at its lowest pin (`.github/oldest-supported.txt`) | `python scripts/oldest_env.py` builds `.venv-oldest` with Python 3.11 from those pins, installed as the CI job installs them (`--venv` elsewhere, `--recreate` to start again); then `.venv-oldest/bin/python -m pytest -n 2 <files>`. Do not install an old pin into a current environment: statsmodels 0.14.0-0.14.4 do not work with the newest SciPy |
| full, macOS | Accelerate's BLAS: a result computed with `workers=` (other processes) equals the serial one only to rounding | compare parallel with serial results with `assert_close_to_rounding` (`tests/_helpers.py`), never exact equality |
| installed wheel | the core wheel only: no first-party plugins are registered | run the tests with plugin loading switched off |
| no extras | no optional dependencies | an environment with `pip install .` only |

Tests must not depend on the fonts, screen size, installed plugins or the order tests run in: take expected sizes
from the widgets' own content and font metrics, count only what is installed, and start window tests from a clean
saved layout (the `first_run` fixture in `tests/conftest.py`).

**Parallel equals serial only to rounding on macOS.** `workers=` sends replications, chains or bootstrap draws to
other processes. They use the same random numbers as a serial run, but each process does its own floating-point
arithmetic, and on macOS a refit or likelihood in another process can differ from the same one in the main process in
the last bits. A test that compares a parallel run with a serial one uses `assert_close_to_rounding` from
`tests/_helpers.py` (relative 1e-9), not `np.array_equal` or `assert_array_equal`; exact equality passes on Linux and
fails on macOS CI.

A test worker that crashes writes every thread's stack to a file that CI prints when a job fails; read it before
guessing at a cause. Where a crash report appears in a failed job:

- **Crash reports** (every job): each crashed worker's last tests and every thread's Python stack (faulthandler, one
  `pymetrix-faults-*` file per worker), Java's `hs_err_pid*.log` if the fault was in Java, and on Linux the kernel's
  line naming the faulting library or an out-of-memory kill.
- **Native stacks (Windows)** (the full and installed-wheel jobs on Windows): Windows Error Reporting writes a minidump
  of a `python.exe` that dies of a native fault, and this step prints the faulting thread's C/C++ stack with `cdb`,
  then the top of every thread's stack.
- **Artifacts** of the run (`crash-dumps-full-…`, `crash-dumps-wheel-…`): the dumps themselves, kept five days; open
  one in WinDbg (`File → Open dump file`, then `.ecxr` and `k`) with the same PySide6 version to look further.

## Release gates

The biggest risk in a release is not a crash but a plausible number from the wrong dates, vintage, sample or
settings. End-to-end tests guard against it, in `tests/test_release_gates.py` (gates 1 and 2) and
`tests/test_release_gates_journeys.py` (gates 3 to 9, the journeys users take most often), all with the marker
`release_gate`. Each runs a whole workflow three ways and requires them to agree:

- **through the desktop's commands**, as the dialogs run them through the session (and the key dialog itself,
  offscreen, where PySide6 is installed; that test is skipped without it);
- **as the script the session writes**: `Session.script()` in a fresh namespace, and File > Export > Script with its
  inputs run in a fresh Python process;
- **as a saved project reopened** with `load_project`: as saved, with its input file deleted (the project's copy is
  used) and with it changed (the copy is used, and "Using the saved copy" is said).

They must agree on the values (to a relative 1e-9), the periods, the units and scale, the effective sample (the
observations, first and last period and rows dropped, with the data fingerprint), the vintage and outturn conventions,
and the cautions (results out of date, "Using the saved copy"); the reports each path writes must be the same text.
A few values are also computed by hand on tiny synthetic data, so a gate is not only self-consistent, and gates 3 to 9
record the values they check (to a relative 1e-6), so a change in the results is seen even when every path agrees.

| Gate | Workflow | Checked by hand |
|---|---|---|
| 1. Workbook to report | An Excel workbook (two sheets, one series with units and scale, a blank cell) → Load data → an active sample → an equation `y ~ y[-1]` → a dynamic forecast → Make round → fan chart → the data edited after fitting → Export report as Markdown and Excel | least squares and the forecast path; 30 observations with the blank's 2 rows dropped; the round starts the quarter after the data's end; each report carries the out-of-date cautions; the reports' tables are the results' values; the Excel report's text cells are text and nothing is a formula |
| 2. Vintages to outturn | A vintage file (long layout, a monthly indicator and a quarterly target, five releases) → Import vintages as of a day between releases → bridge equation → nowcast → real-time nowcast backtests scored against the first release and the latest data → report | the data as known on the day (nothing published after it), the bridge equation and its nowcast; the backtest's nowcast on the day is the same; the errors against the first and the revised figure; each backtest records and reports its outturn, and comparing the two is refused |
| 3. CSV to report | A CSV file → growth rates (Calculate series) and a derived series → an equation with HAC standard errors on a span → Breusch-Godfrey and Jarque-Bera tests → a dynamic forecast → Export report as Markdown | the growth rates, the coefficients and HAC standard errors and both tests by statsmodels; the report's tables; a static forecast past the data's end says why it fails |
| 4. VAR | Lag order (Akaike, Schwarz, Hannan-Quinn, FPE) → a VAR with the lag length chosen by Akaike's → impulse responses with bootstrap bands → variance decomposition | the coefficients, Cholesky responses and variance shares by statsmodels; the bands hold the estimate |
| 5. Every demo | Each bundled demo built on its bundled data, its script run both ways, the project reopened by its author and by another user (every step computed again, the slow ones by Compute); the four slowest marked `slow` | every result's numbers agree in every path |
| 6. Forecast evaluation | Two models backtested → Diebold-Mariano → an equal-weight combination → a forecast round and a fan chart from the combination's errors | the test (with Harvey, Leybourne and Newbold's correction), the combination's errors, the fan's uncertainty as the RMSE by horizon |
| 7. Nowcast and news | The GDP nowcast demo's bundled snapshots and vintages → release calendar → data as known on a day → a bridge equation (the pandemic masked) and its nowcast → the nowcast tracked release by release | what was out on the day; each day's change is its news and revisions; the releases' contributions add up |
| 8. Samples | One equation on a sub-sample set five ways: Set sample, Start and End, Generate series within a named sample and within Start and End, Rows where; then year-only ends on quarterly data | every way gives the same rows and estimates, by hand; year-only ends are recorded as read today (2001 to 2002 is 2001Q1 to 2002Q1) |
| 9. Untrusted project | A project with matrix steps and typed code opened by another user who does not trust it, then saved and opened trusting it | the matrices and other dialog steps run; the typed code (which would write a file) and the steps needing it are marked not run, saying why; trusted, everything runs as its author's |

Without the slow demos (which CI runs nightly) they take about two minutes together and run in every CI run, like any
other test. Before a release (step 2 of the checklist), run them on their own as well, slow ones included, so a
failure is seen as a release blocker rather than one test among thousands:

```bash
python -m pytest -m release_gate --run-slow
```

A gate that fails is not loosened to pass: find which path disagrees (each assertion names the path and the first
value that differs) and fix the cause. When a workflow changes on purpose (a new default, a renamed caution), change
the gate in the same commit and say why in the CHANGELOG.

## Release checklist

1. **Freeze.** About a day before tagging, stop merging features; only fixes go to `main`.
2. **Green.** CI (scope `linux`) on the commit to be released is green on every job, and the release gates pass
   (`python -m pytest -m release_gate --run-slow`; see Release gates above).
3. **Version and notes.** Bump `src/pymetrix/_version.py` (the single source; `pyproject.toml` reads it), move the
   CHANGELOG's "Unreleased" entries under a heading for the new version with the date (and, in
   `tests/fixtures/public_surface_changes.json`, the "Unreleased" list under the version, and in
   `tests/fixtures/deprecations.json` each `"since": "Unreleased"` as the version; the newest section keeps the
   fixed layout, which `tests/test_changelog.py` checks), and regenerate the API
   reference (`python scripts/make_api_reference.py`) and the defaults snapshot (`python tests/test_defaults_guard.py`); raise
   every plugin's floor to the new version (`pymetrix>=<version>` in `packages/*/pyproject.toml`; see Releasing a
   plugin) and remove the plugins it covers from `PENDING` in `scripts/check_plugin_floors.py`.
   Set the new version and date in `CITATION.cff` and the version in the README's suggested citation (Citing
   pymetrix); `tests/test_packaging.py` checks that they match.
   Update the version the pages name as current, so the site deployed with the release says it: the README's status
   and install lines (and its "New in" list), `docs/install.md` (the wheel's file name and the tag), the top of
   `docs/known-gaps.md` and `docs/features.md`'s Status heading, and the plugin versions where they changed.
   `docs/teaching-forecasting.md` names the version its numbers come from and has students install it (`==<version>`,
   the tag's ZIP and clone): move it to the new version when its numbers changed (check them with
   `tests/test_demo_forecast_comparison.py` and `tests/test_forecasting_course.py`).
4. **Green again, with Windows.** Push that commit and run the `tests` workflow on it with scope `release`; wait for
   every job, Windows included. This is the release's one full run. Fast-forward `main` to it.
5. **By hand on Windows** (about ten minutes; see "Checks by hand on Windows" below), on that commit's wheel from the
   run's artifacts or the release branch. CI cannot judge these; stop and fix anything that fails before tagging.
6. **Tag** that exact commit from a fresh clone, naming the full hash:

   ```bash
   git clone https://github.com/GeoffHeenan/pymetrix.git pymetrix-tag
   cd pymetrix-tag
   git tag -a v0.1.0aN <full-commit-hash> -m "pymetrix 0.1.0aN"
   git push origin v0.1.0aN
   ```

   Type or paste the lines one at a time (Windows PowerShell 5 has no `&&`); some terminals add stray characters around
   a pasted block.
7. **Publish** the GitHub release from the tag, with the CHANGELOG section as its notes.
8. **To PyPI** (when the package is to be installable with `pip`): Actions → release → Run workflow, on the tag, with
   package `pymetrix`. It publishes to TestPyPI, installs from there and runs a demo, then waits for a reviewer before
   PyPI. Once the files are on PyPI, its last job attaches the same sdist and wheel to the GitHub release of step 6,
   which `docs/install.md` offers as a download. If that release does not exist yet, the job fails: publish it, then
   re-run the failed job (Actions → the run → Re-run failed jobs).
   For pymetrix, the same run builds the setup for Windows (`pymetrix-setup-<version>.exe`, from
   `installer/windows/pymetrix.iss` by `windows-installer.yml`), installs it on a Windows runner, starts the app,
   upgrades over the previous setup if one is named, uninstalls it, and attaches it to the release; the download
   buttons on the home page and `docs/install.md` find it there. It is not signed: SmartScreen warns, as
   `docs/install.md` says.
9. **Unfreeze.** Open a new "Unreleased" section in the CHANGELOG, and add the release's project: in a virtual
   environment of its own, `pip install pymetrix==<version>` and
   `python tests/fixtures/projects/make_release.py tests/fixtures/projects`, then commit the
   `release_<version>.pymx` and `.json` it writes. `tests/test_release_projects.py` opens every release's project
   and compares its numbers, so a later change that breaks one fails CI (from the first beta on, one per beta and
   per 0.1.x release; docs/design/beta-plan.md, section 7).

## The first beta

The last alpha before 0.1.0b1 is a **feature freeze in the core** (docs/design/beta-plan.md, item 14): from the commit
that opens it, `main` takes fixes, the beta plan's items and documentation, and no new public name, dialog or
recorded call in `src/pymetrix` (the public surface's pin shows any: `tests/test_public_surface_pin.py`). Plugins may still
add features; they are released apart. The freeze ends when 0.1.0b1 is tagged.

0.1.0b1 is the release checklist above with these steps in step 3 (beta plan, item 15):

1. **Remove the names due.** `python scripts/deprecations.py 0.1.0b1` lists them (the names renamed in 0.1.0a23,
   `pymetrix.simulation.Bootstrap` and `DoubleMLSensitivity.level`) and each place that keeps one: take away its
   `renamed_arguments` entry, its `deprecated_alias` or the code that warns, and keep every `renamed_call` and dialog
   `@migration`, so projects and recorded calls with the old names still open and replay. Take the names off
   `tests/fixtures/deprecations.json` (`tests/test_deprecations.py` fails until both are done), and run
   `python scripts/public_surface.py --pin`.
2. **The CHANGELOG's "Removed (breaking)" list.** `python scripts/deprecations.py 0.1.0b1 --changelog` prints it, run
   before step 1 takes the names off the list; the names the pin reports as removed are these.
3. **Say "beta".** The stability page (`docs/stability.md`) and the README describe 0.1 as a beta: what it promises
   and to which tiers (docs/design/beta-plan.md, section 3); the release notes and the CHANGELOG's heading say beta,
   not alpha; the `Development Status` classifier in `pyproject.toml` moves to `4 - Beta`.
4. **The plugins' floors** rise to `pymetrix>=0.1.0b1,<0.2`, and its project goes in `tests/fixtures/projects`
   after the release (step 9).

## Checks by hand on Windows

Before tagging (step 5 above), on a Windows laptop, in a new virtual environment with the release's wheel and
`[all]` installed, with the display at 150% scaling. Each is a minute or so; note anything odd, even if it works.

1. **Install and start.** `python -m pip install "<wheel>[all]"`, then `pymetrix-gui`. The app opens within about
   ten seconds, the Start window shows, and Help → About names the new version.
2. **Shortcut.** `pymetrix-gui --shortcut`; the Start menu entry opens the app with no console window left open.
3. **A demo end to end.** File → Examples → Open demo project… → the consumption demo. Every step runs, its windows show, and
   nothing is cut off at 150%: dialogs fit, buttons are visible, no sideways scroll bars.
4. **Your own file.** Load a small CSV or Excel file of your own (File → Load data…), make a growth rate (Data →
   Calculate series…), fit an equation (Estimate → Equation…), and forecast it. Read the numbers: they should look
   right to you.
5. **Save, close, reopen.** Save the project, quit, start the app again from the shortcut and reopen it from File →
   Open recent. Everything is there, with the same numbers.
6. **A project from someone else.** Copy the saved project to another folder, open it, and check the trust prompt:
   typed code is not run until you trust it.
7. **Get data.** Data → Get data…, search FRED or the World Bank, read one series. (With no network, the message says
   so plainly.)
8. **Export.** File → Export → Report… to Word and to HTML; open both.
9. **The update check.** Help → Check for updates… says it is up to date (or names the newer version); Edit →
   Preferences turns the check off.
10. **Close cleanly.** Quit with unsaved changes: the app asks to save. Then check Task Manager: no `python` process is
   left running.

Anything that fails goes into an issue (or Help → Report a problem…) before the tag, and the release waits for its fix.

## Releasing a plugin

Each plugin in `packages/` (pymetrix-assistant, -eviews, -finance, -fiscal, -guide, -ha, -labbook, -macro, -official-stats, -timeseriesdesk, -r, -seasonal, -text) is its own package on
PyPI, released when it changes, by the same `release` workflow:

1. Set its version in `packages/<plugin>/src/<module>/_version.py`. **Floors follow the latest release.** While
   pymetrix is an alpha, every plugin needs the latest pymetrix release (`pymetrix>=<this checkout's version>,<0.2`,
   the ceiling the next minor version, which may break):
   the release commit raises every plugin's floor along with `src/pymetrix/_version.py`
   (`tests/test_packaging.py` checks they agree), so a plugin is released after the pymetrix it was tested with is on
   PyPI. The plugin-floors job (scope `release`, `scripts/check_plugin_floors.py`) installs each plugin's wheel with
   that release from PyPI and runs its tests outside the checkout, with the other first-party plugins its `[test]`
   extra names (pymetrix-ha's names pymetrix-macro), built from the checkout. Its `PENDING` names a plugin that already needs the
   next pymetrix, which waits for that release (none now: the four that needed 0.1.0a31, pymetrix-eviews,
   -finance, -mixedfreq and -official-stats, left it with that release). pymetrix-macro is released with the pymetrix it needs, the two in step while the extension
   API changes.
2. Commit, wait for CI, and tag the commit `<plugin>-v<version>` (`pymetrix-seasonal-v0.1.0`, say), as in step 5.
3. Actions → release → Run workflow, on that tag, with the plugin chosen as the package. It checks that the tag and
   the version agree, builds the plugin, publishes it to TestPyPI, installs it from there with pymetrix from PyPI and
   loads each of its entry points, then waits for a reviewer before PyPI. If the tag has a GitHub release, the same
   files are attached to it; a plugin's tag usually has none, and then they are on PyPI only.

Each package needs its own trusted publisher, once, on PyPI and on TestPyPI (Your account → Publishing → Add a
pending publisher: the package's name, owner GeoffHeenan, repository pymetrix, workflow `release.yml`, environment
`pypi` or `testpypi`). Always give the environment: every package's publishers come from the same repository and
workflow, and PyPI prefers a publisher that names the job's environment over one that names none, so a package whose
publisher has no environment gets another package's token and its upload is refused ("OIDC scoped token is not valid
for project", as 0.1.0a22's first upload was).

**The plugins in `[all]`.** `pip install "pymetrix[all]"` installs the first-party plugins that are on PyPI:
pymetrix-finance, -labbook, -guide, -assistant, -seasonal (without `[jdemetra]`, which needs Java), -eviews, -fiscal and
-macro (the DSGE layer, in the core until 0.1.0a25), -r and -text (both from 0.1.0a31), -official-stats (from 0.1.0a32), each with a floor at its published version. An unpublished package there would make `pip install "pymetrix[all]"` fail for
everyone, so a plugin joins `[all]` only after its first release. Not in `[all]` yet (tests/test_packaging.py,
`NOT_IN_ALL`, lists the same):
- **pymetrix-mixedfreq** (experimental, 0.1.0a1): not published; it needs the pymetrix release with extension API 1.22;
- **pymetrix-timeseriesdesk**: not published, since TimeSeriesDesk, which it reads, is private (0.1.0a1 in the repository);
- **pymetrix-ha**: on PyPI (0.1.0a1, published 21 December 2026), and kept out of `[all]`, as it
  brings numba (which supports new Python versions late), unless that is decided otherwise.

To add one: `"pymetrix-<name>>=<its first version>"` in `[all]` in `pyproject.toml`, off `NOT_IN_ALL`, and into the
installed-wheel job's list of plugin wheels in `.github/workflows/tests.yml`, which builds the `[all]` plugins from
this checkout so that the job tests them rather than their releases on PyPI (pymetrix-mixedfreq is built and installed
there too, before it is in `[all]`, for the installed-set journey in `tests/test_release_gates_compat.py`).

**Plugin versions.** `python scripts/check_plugin_versions.py` compares each plugin with its last release tag (the
tags must be fetched: `git fetch --tags`) and lists those whose source changed since, still under the released version
(to bump before they are released), and those whose requirements alone changed (a floor raised by a pymetrix release).
`tests/test_plugin_version_bumps.py` runs it in report mode, and is skipped in a clone without the tags.

**Checking a floor by hand.** `python scripts/check_plugin_floors.py <plugin>` does what the job does. Run from the
checkout, pytest puts `src` on the path (`pythonpath` in `pyproject.toml`), so a plugin's tests there use this
checkout's pymetrix whatever the floor says.

**A plugin's first release.** A package that has never been published has no publisher yet, so add *pending*
publishers before its first run: on PyPI and on TestPyPI, Your account → Publishing → Add a pending publisher, with
the package's name, owner GeoffHeenan, repository pymetrix, workflow `release.yml`, and environment `pypi` on PyPI and
`testpypi` on TestPyPI. Without them both uploads are refused. **pymetrix-ha**, **pymetrix-official-stats**, **pymetrix-r** and
**pymetrix-text** (0.1.0a1 each) have never been published and need this first (as pymetrix-timeseriesdesk would, if it is
published). Their tags are `pymetrix-ha-v0.1.0a1`, `pymetrix-official-stats-v0.1.0a1`, `pymetrix-r-v0.1.0a1` and
`pymetrix-text-v0.1.0a1`. Before tagging pymetrix-fiscal, check that the plugin-floors job passed for it, that `python -m build packages/pymetrix-fiscal` gives an sdist and a wheel with `LICENSE` and the example data
(`datasets/dsa_example.parquet` and `.csv`), and add it to `[all]` once it is published; the same for
pymetrix-official-stats, whose example data are `datasets/cpi_quotes_example.parquet` and the two `.csv` files, and for
pymetrix-text, whose example data are `datasets/fictional_mpc.jsonl`, `hawkish_dovish.csv`, `jargon.csv` and
`fictional_mpc_macro.parquet`. Before tagging pymetrix-ha,
also check that:
- the plugin-floors job passed for it (see step 1);
- `python -m build packages/pymetrix-ha` gives an sdist and a wheel with `LICENSE` and `THIRD-PARTY-NOTICES.md`, and
  `twine check` passes on both (the README is plain Markdown, with no relative links PyPI cannot follow);
- the TestPyPI install brings sequence-jacobian 1.0.0 and numba (it declares them itself, as sequence-jacobian's
  release declares none), and loads its entry points.

## The documentation site

https://docs.pymetrix.org is built from `docs/` (its home page is `docs/index.md`), the task pages in
`src/pymetrix/howto/`, the root's README (as the Overview page), CHANGELOG, GOVERNANCE, CONTRIBUTING and SECURITY, and
the in-app help topics: `scripts/build_docs_site.py` assembles them into `build/docs-src/` (rewriting links: to the
site's pages, or to GitHub for code, notebooks and internal notes) and MkDocs with the Material theme builds the site
(`mkdocs.yml`; colours and the home page's layout in `docs/assets/extra.css`). The help topics published are pymetrix's own: a
plugin's topics (`pymetrix.extension.add_help_topic`) are left out whatever plugins are installed or imported, so the
site does not depend on them; a new core topic goes in a group of `HELP_GROUPS` in the script.

The API pages (Reference → API by area, `api/` on the site) are generated too, from the code, each time the site is
assembled: `scripts/make_api_pages.py` writes a page per row of Analytical tools (the groups of
`scripts/make_capabilities.py`, so a new name lands where the matrix counts it), one for the names that are not
analytical tools, one for the extension API, and one per package in `packages/` (its `__all__`, read from its source,
with its install line). Each name is a `::: identifier` block that mkdocstrings fills in when MkDocs builds the site:
griffe reads the source of `src/` and `packages/*/src` statically, nothing imported, so the identifiers are where each
object is defined (`pymetrix.var.FittedVAR`), which also sidesteps pymetrix's lazy exports. Docstrings are prose and
rendered as written (`docstring_style: null` in `mkdocs.yml`); write them as Markdown that reads well (a blank line
before a list or a code block, code in backticks, no `A, B = 1, 2` for public constants, which griffe does not see).
The API reference's rows link to the entries. `tests/test_api_pages.py` fails when a public name has no docstring
(`UNDOCUMENTED` lists today's, and only shrinks) or is on no page, or when griffe cannot find an identifier; the
`docs` workflow runs it. The API pages roughly triple the build's time (about 20 s for `mkdocs build`) and add about
12 MB to the site.

"API by object" (Reference → API by object, `classes/` on the site) is generated from the same pages:
`scripts/make_class_pages.py` writes a page per class on them, with the area page it is on, its public parents and
children, and what returns and accepts it, read by griffe from the type annotations (string annotations, `from
__future__ import annotations` and `TYPE_CHECKING` imports included), so a function without a return annotation is
missing from the lists (`python scripts/make_class_pages.py` prints how many); a page per family (`FAMILIES`, by the
rules of `family_of`) with Mermaid class diagrams; and an index. The class pages are left out of the navigation
(`not_in_nav` in `mkdocs.yml`) and of the search index, as the area pages have the same text. They roughly double
`mkdocs build`'s time again (about 45 s) and add about 85 MB to the site, mostly the navigation repeated on each page.
`tests/test_class_pages.py` checks them.

The pictures are made, not kept: `scripts/make_docs_images.py` renders the app's dialogs and result windows off-screen
from each How do I page's steps in the app, and the gallery's charts from pymetrix's figures, into
`build/docs-images/` (about a minute); `docs/images.toml` says which, with each one's alternative text and caption,
and where the assembler places it. To add a picture, add an entry there; a page's steps are the `STEPS` of
`tests/test_how_do_i.py`. A picture that cannot be made is left out (CI's log warns), so the site still builds. To
preview it locally:

```bash
python -m pip install -e ".[qt]" -e packages/pymetrix-eviews -r docs/requirements.txt
python scripts/build_docs_site.py --images --serve   # or --build: build/site/, as CI builds it; without --images,
                                                     # the pictures already in build/docs-images/, if any
```

The `docs` workflow renders the pictures and builds the site with `mkdocs build --strict` on every push to `main` and
every pull request (about four minutes in all, most of it installing PySide6), so a broken link fails there. It **deploys the site on each published GitHub release** (step 6 of the checklist), from the
release's tag, to the Cloudflare Pages project `pymetrix-docs`; Actions → docs → Run workflow deploys from any branch
or tag by hand. Until the two secrets below exist, the deploy is skipped with a notice and the workflow stays green.

First-time setup, once, by the owner:

1. **Create the Pages project.** Cloudflare dashboard → Workers & Pages → Create → Pages → *Use Direct Upload*;
   name it `pymetrix-docs`, with production branch `main` (the workflow deploys as branch `main`, so its deploys are
   production deploys). Cloudflare asks for a first upload: any small folder will do (the workflow replaces it), or
   create the project without one where the dashboard offers that.
2. **Create an API token.** My Profile → API Tokens → Create Token → Custom token, with the one permission
   *Account → Cloudflare Pages → Edit*, for the account that holds the project. Copy it once; Cloudflare does not
   show it again.
3. **Add the two repository secrets.** GitHub → the repository → Settings → Secrets and variables → Actions → New
   repository secret: `CLOUDFLARE_API_TOKEN` (the token) and `CLOUDFLARE_ACCOUNT_ID` (the account ID, shown on the
   Workers & Pages overview and in the dashboard's URL). Neither goes in the repository.
4. **Deploy once.** Actions → docs → Run workflow on `main`; the deploy job prints the deployment's URL
   (`https://pymetrix-docs.pages.dev` for production).
5. **Add the custom domain.** In the Pages project → Custom domains → Set up a custom domain → `docs.pymetrix.org`.
   The pymetrix.org zone is on Cloudflare, so Cloudflare creates the DNS record (a CNAME to
   `pymetrix-docs.pages.dev`) and the certificate itself; it is live within minutes.
6. **The landing page (optional).** The same deploy job also publishes `site/pymetrix.org` (the landing page,
   https://pymetrix.org) to the Pages project that serves pymetrix.org, once it knows that project's name: GitHub →
   Settings → Secrets and variables → Actions → **Variables** → New repository variable `LANDING_PAGES_PROJECT`, the
   project's name as Workers & Pages lists it (a variable, not a secret: the name is not sensitive). The token above
   already covers it, as its permission is for all of the account's Pages projects. The project's production branch
   should be `main`, as for `pymetrix-docs`; if it is another, set it to `main` (Settings → Builds & deployments) or
   the deploy lands as a preview. Until the variable exists the landing page is skipped with a notice.
