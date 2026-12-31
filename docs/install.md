# Installing pymetrix

pymetrix needs Python 3.11 or later (3.13 is the main test platform) on Windows, macOS or Linux. It
is on PyPI as a pre-release (0.1.0a31: `pip install --pre pymetrix`, or `"pymetrix[all]"`), and the same builds are
attached to releases of the GitHub repository. The plugins pymetrix-eviews, pymetrix-seasonal, pymetrix-finance,
pymetrix-guide, pymetrix-labbook, pymetrix-assistant, pymetrix-fiscal, pymetrix-macro, pymetrix-r and pymetrix-text are on PyPI too (0.1.0a7 for
pymetrix-finance, 0.1.0a6 for pymetrix-eviews, 0.1.0a4 for pymetrix-macro, pymetrix-guide and pymetrix-fiscal, 0.1.0a3 for
pymetrix-labbook, pymetrix-assistant and pymetrix-seasonal: `pip install --pre pymetrix-finance`,
say; 0.1.0a1 for pymetrix-r and pymetrix-text, in `[all]` from 0.1.0a31), and so are pymetrix-official-stats (0.1.0a2, in `[all]` from 0.1.0a32) and
pymetrix-ha (0.1.0a1, not in `[all]`).
Install into a virtual environment of its own, so nothing else on your machine changes.
On Windows without Python, [the setup](#on-windows-without-python-the-setup) brings its own and installs the
desktop app in one step.
On a Mac there is no setup to download yet: [install it from Terminal](#on-a-mac), which takes a few
commands.

## On Windows, without Python: the setup

[:fontawesome-brands-windows: Download PyMetrix for Windows](https://github.com/GeoffHeenan/pymetrix/releases){ .md-button .md-button--primary data-pmx-setup="windows" }

The button downloads `pymetrix-setup-<version>.exe` from the newest release on GitHub (or opens the releases page, where
it is listed under each release's files). The setup installs the desktop app and pymetrix, with `[all]`, for your
Windows account only: it needs no administrator rights and leaves any Python you already have alone.

- It puts a private Python 3.13 and an environment holding pymetrix and the add-ins you choose in `%LOCALAPPDATA%\Programs\pymetrix`, adds
  **PyMetrix** to the Start menu (and to the desktop, if you tick the box), and adds an entry to **Settings → Apps →
  Installed apps** to uninstall it. Nothing is added to PATH, and no other program sees that Python.
- The setup itself is small (about 2 MB): it downloads Python (from github.com) and pymetrix and its libraries (from
  pypi.org) as it installs, so it needs the internet and takes a few minutes. Installed, it takes about 1.5 GB.
  If a download fails, the setup says why and changes nothing; run it again once you are online (behind a proxy, set
  `HTTPS_PROXY` first).
- It needs 64-bit Windows 10 (version 1809 or later) or Windows 11.
- **Add-ins:** a page lists the plugins published on PyPI (finance, DSGE models, seasonal adjustment and the others),
  each with what it does and its size, all ticked to start with. As you tick and untick them it shows the libraries
  they bring in and the estimated download and disk space (estimates, measured when the setup was built). PyMetrix,
  the desktop app and the libraries of `[all]` that are not plugins are always installed. Run the setup again to see
  what is installed and to add or remove plugins.

**Windows SmartScreen will warn you.** The setup is not yet signed with a code-signing certificate (pymetrix is an
alpha), so when you open it Windows says *"Windows protected your PC"*. Click **More info**, check that the app is
`pymetrix-setup-<version>.exe` (the publisher shows as *Unknown publisher*), then click **Run anyway**. Your browser
may first say the file *"isn't commonly downloaded"*: keep it (in Edge: **…** → **Keep** → **Show more** → **Keep
anyway**). To check the file, compare `Get-FileHash pymetrix-setup-<version>.exe` (in PowerShell) with the SHA-256
the release page shows for it.

**Updating.** The app offers new versions itself (**Help → Check for updates…**), and installs them into the setup's
own environment. Running a newer setup over the installed one does the same, in the same folder.

**Uninstalling.** **Settings → Apps → Installed apps → PyMetrix → Uninstall** removes the folder (with anything
added to its environment since) and the shortcuts. Your projects and data, saved elsewhere, are not touched.

**Scripts and plugins** can use the setup's Python too: `%LOCALAPPDATA%\Programs\pymetrix\env\Scripts\python.exe`
runs a script, and `...\python.exe -m pip install --pre pymetrix-text` adds a plugin to it. For notebooks, an IDE
or another platform, install pymetrix into your own Python as the rest of this page describes.

## On a Mac

The download button on the home page is the Windows setup; there is no Mac app to download yet. On a Mac, install
pymetrix with Python, from Terminal:

1. **Python 3.11 or later.** The `python3` that comes with macOS (or with Apple's command line tools) is too old.
   Install Python 3.13 with the macOS installer from [python.org](https://www.python.org/downloads/macos/), or with
   Homebrew (`brew install python@3.13`).
2. **Open Terminal** (**Applications → Utilities → Terminal**) and paste these lines one at a time:

    ```bash
    python3 -m venv ~/pymetrix-env
    source ~/pymetrix-env/bin/activate
    python -m pip install --pre "pymetrix[all]"
    ```

    The last line downloads about 1.3 GB, so it takes a few minutes. If `python3 -m venv` says the version is too
    old, or pip says pymetrix needs Python 3.11, the Terminal is still finding the old Python: run
    `python3.13 -m venv ~/pymetrix-env` instead.
3. **Open the desktop app** on a demo project:

    ```bash
    pymetrix-gui --demo nk_estimation
    ```

4. **Next time**, open Terminal and run `source ~/pymetrix-env/bin/activate`, then `pymetrix-gui`; or run
   `pymetrix-gui --shortcut` once (with the environment active) to put a PyMetrix icon on the desktop that starts it
   without Terminal.

If `pymetrix-gui` is "command not found", the environment is not active: run the `source` line first. The rest of
this page has the details (other ways to install, notebooks, plugins, updating).

## System requirements

| | Minimum | Comfortable |
|---|---|---|
| Python | 3.11, 64-bit | 3.13 |
| Disk | 0.5 GB for the core; 1.5 GB with `[all]` (the desktop app is half of it) | |
| Memory | 4 GB | 8 GB, for parallel chains alongside the app |
| Processor | any 64-bit | 4 or more cores, for multi-chain sampling and estimation from several starts |

Measured with 0.1.0a5 (peak memory):
- Scripts and notebooks: about 150 MB to import pymetrix, and 160 to 180 MB for the demo projects, estimation and
  Metropolis-Hastings on the New Keynesian model included.
- The desktop app: about 370 MB with a project and a few result windows open.
- Each chain or estimation start run in parallel: about 180 MB, even for Smets and Wouters (2007). Linear algebra runs
  on one core per process during estimation, so chains and starts run about as many at once as there are cores.
- Posterior draws: 8 bytes per number, so chains x draws x parameters x 8 bytes. That is about 50 MB for 4 chains of
  40,000 draws of 36 parameters. A very long run (4 x 400,000) needs about 2 GB in all.

## 1. A virtual environment

Windows (PowerShell):

```powershell
py -3.13 -m venv pymetrix-env
pymetrix-env\Scripts\Activate.ps1
```

macOS and Linux:

```bash
python3 -m venv pymetrix-env
source pymetrix-env/bin/activate
```

## 2. pymetrix

**From PyPI** (a pre-release, so `--pre`):

```bash
python -m pip install --pre "pymetrix[all]"
```

**For a class, install the version your instructor names**, so everyone runs the same one (without a version, pip
installs the newest pre-release, which may be newer than the course was written for). For example:

```bash
python -m pip install "pymetrix[all]==0.1.0a31"
python -c "import pymetrix; print(pymetrix.__version__)"
```

The second line is the first check: it should print the version your instructor named.

**Or from the release's wheel.** Download `pymetrix-0.1.0a31-py3-none-any.whl` from the release page,
then, in the folder where it is:

```bash
python -m pip install "pymetrix-0.1.0a31-py3-none-any.whl[all]"
```

**Or straight from the repository** (git must be installed):

```bash
python -m pip install "pymetrix[all] @ git+https://github.com/GeoffHeenan/pymetrix@v0.1.0a31"
```

`[all]` adds the desktop app (PySide6), linearmodels, arch, scikit-learn, Jupyter forms and the report
writers, and the first-party plugins published on PyPI:

- finance (`pymetrix-finance`)
- EViews workfiles and programs (`pymetrix-eviews`)
- X-13 and TRAMO-SEATS (`pymetrix-seasonal`, without the Java part: see below)
- the research lab book (`pymetrix-labbook`)
- guided case studies (`pymetrix-guide`)
- the AI assistant panel (`pymetrix-assistant`, which sends nothing until you choose to)
- debt sustainability analysis (`pymetrix-fiscal`)
- DSGE models (`pymetrix-macro`)

That is about 1.3 GB on disk, mostly the app (PySide6; see the requirements above).
The R and heterogeneous-agent plugins are not in it (below). The core alone (`.whl` without `[all]`) needs NumPy, pandas, SciPy, statsmodels,
matplotlib, pyarrow and threadpoolctl; add `[qt]` for the app, `[jupyter]` for the notebook widgets (forms in notebooks; not Jupyter itself, see below), and `[mcp]` for the server that lets an AI assistant
use pymetrix (`pymetrix-mcp`; see the user guide).

**Notebooks.** `[all]` (and `[jupyter]`) add pymetrix's notebook widgets and what a kernel needs, but not a notebook
program to open them in. Install one in the same environment, start it from there, and open the lesson notebook:

```bash
python -m pip install jupyterlab
python -m jupyterlab
```

If JupyterLab asks for a kernel, or offers several, choose this environment's Python (the one pymetrix was installed
into): with another, `import pymetrix` fails or finds a different version. To check, run
`import pymetrix; print(pymetrix.__version__)` in the notebook's first cell.

**X-13ARIMA-SEATS and TRAMO-SEATS** are in the seasonal plugin, `pymetrix-seasonal`, a package of its own (STL and
classical decomposition are in the core). From the repository: `python -m pip install -e "packages/pymetrix-seasonal[jdemetra]"`
(or `"pymetrix-seasonal[jdemetra] @ git+https://github.com/GeoffHeenan/pymetrix#subdirectory=packages/pymetrix-seasonal"`).
`[all]` installs the plugin without `[jdemetra]`; add `"pymetrix[jdemetra]"` for TRAMO-SEATS.
X-13 needs the Census Bureau's `x13as` program on the PATH or in `X13PATH`. TRAMO-SEATS runs Eurostat's JDemetra+ in
Java: install Java 21 or later (for example Eclipse Temurin), JPype (the plugin's `[jdemetra]` extra), and JDemetra+'s
libraries, once: `python -c "import pymetrix_seasonal.jdemetra as j; j.install()"` downloads them (about 7 MB, from Maven Central) to `~/.pymetrix/jdemetra`. Offline, copy the jars there or to a folder
named by `JDPLUS_PATH`.

**The finance plugin** (value at risk, multivariate GARCH, copulas, portfolios, options, yield curves, credit) is a
package of its own, `pymetrix-finance`, in `[all]`: `python -m pip install --pre pymetrix-finance` (or `"pymetrix[finance]"`), or,
in a clone, `python -m pip install -e packages/pymetrix-finance`.

**EViews workfiles and programs** come in through the EViews plugin, `pymetrix-eviews`, a package of its own (in `[all]`):
`python -m pip install --pre pymetrix-eviews` (0.1.0a6, which needs pymetrix 0.1.0a31), or, in a clone,
`python -m pip install -e packages/pymetrix-eviews`.
Its export program, run in EViews, writes a bundle that File → Import EViews workfile… reads. The program is experimental (it
has not been run in EViews); saving the workfile from EViews as CSV or Excel needs no plugin and is the supported way.

**DSGE models** (rational-expectations solution, OccBin, known-date regimes, model estimation, DSGE-VAR, optimal
policy, sweeps, Dynare and IRIS model files, the templates) are in the plugin `pymetrix-macro`, a package of its own
(0.1.0a4, which needs pymetrix 0.1.0a30); they were part of pymetrix until 0.1.0a25. `pip install "pymetrix[macro]"`
installs it, and so does `"pymetrix[all]"`; in a clone, `python -m pip install -e packages/pymetrix-macro`.
The core keeps semi-structural models (Model → Solution → Solve model…, scenarios, stochastic simulation). Scripts and projects
written before the move work unchanged with the plugin installed; without it, a DSGE name or step says how to install
it.

**R scripts** are translated by the plugin `pymetrix-r`, a package of its own on PyPI: `python -m pip install
"pymetrix[r]"` installs it (it is in `[all]` from 0.1.0a31). In a clone: `python -m pip install -e packages/pymetrix-r`. It
needs nothing but pymetrix: no R, no native code.

**Debt sustainability analysis** is in the plugin `pymetrix-fiscal`, a package of its own on PyPI:
`python -m pip install "pymetrix[fiscal]"` installs it, and so does `"pymetrix[all]"`. In a clone:
`python -m pip install -e packages/pymetrix-fiscal`.
It needs nothing but pymetrix.

**Heterogeneous-agent models** (Krusell-Smith so far, by sequence-jacobian) are in the plugin `pymetrix-ha`, a
package of its own on PyPI: `python -m pip install "pymetrix[ha]"` installs it. In a clone: `python -m pip install
-e packages/pymetrix-ha`. It is not in `[all]`: it brings numba, which has wheels for Python 3.11 to 3.14 on
Linux, macOS and Windows but supports new Python versions late, and sequence-jacobian 1.0.0, whose release declares
no dependencies (the plugin declares NumPy, SciPy and numba for it).

**[TimeSeriesDesk](https://pymetrix.org/timeseriesdesk/) databases** are read by the plugin `pymetrix-timeseriesdesk`, from the repository only. In a clone:
`python -m pip install -e packages/pymetrix-timeseriesdesk`, then TimeSeriesDesk itself, which is not on PyPI
([its README](../packages/pymetrix-timeseriesdesk/README.md) says how, and how to move from `pymetrix-psets`, its
former name).

The README's [plugins table](../README.md#plugins) lists every plugin with what it adds and how it installs.

**Or nothing to install:** open the repository in GitHub Codespaces (see the README), which runs the
desktop app in your browser.

## 3. Check it works

```bash
python -c "import pymetrix; print(pymetrix.__version__); print(pymetrix.demo('nk_estimation')['posterior'].summary())"
pymetrix-gui --demo nk_estimation
```

The first prints the version and a posterior from a small New Keynesian model estimated on US data, from a FRED
snapshot installed with pymetrix, so nothing downloads (about a minute the first time). The
second opens the desktop app on the same demo, built one dialog at a time: **History** lists the
steps and **Script** shows them as Python. **File → Examples → Open demo project…** lists the others.

## Updating

From a new release's wheel or tag, run the same `pip install` with the new version in it. In a clone, `[all]` takes
the plugins from PyPI; to use the clone's own plugins, name them in the same command
(`python -m pip install -e ".[all]" -e packages/pymetrix-finance -e packages/pymetrix-eviews ...`), and pip installs
those instead. In a clone installed with
`python -m pip install -e ".[all]"`, `git pull` brings the new code at once, but pip's record of the package (the
version `pip show pymetrix` reports, the dependencies, the `pymetrix-gui` and `pymetrix-mcp` commands) is the one made
at install time: run the same `pip install -e` again after a pull that changes the version or the dependencies.
`pymetrix.__version__` always reads the source (`src/pymetrix/_version.py`, the one place the version is written).

The desktop app checks pypi.org for a newer version once a day when it opens (nothing about you is sent) and, when
there is one, offers to install it and start again: **Install and restart** runs the `pip install --upgrade` for the
Python the app runs on, with your plugins; in a clone, **Pull the latest code** runs `git pull --ff-only` instead.
**Help → Check for updates…** asks at once. See [Checking for a newer version](guide.md#checking-for-a-newer-version).

## Where to start

- The [README](../README.md#quick-start) quick start and [course labs](../README.md#try-the-demos), for data,
  estimation and forecasting.
- [Start here: building and estimating models](modelling-quickstart.md), for Dynare and IRIS users.
- [How do I…](how-do-i/README.md): one task at a time, in the app and in code.
- [Validation](validation.md): what the numbers are checked against.
- [Known gaps](known-gaps.md): what is missing or rough. Please say when something blocks you.

## Problems

- **A desktop shortcut:** `pymetrix-gui --shortcut` (with the environment active, once) puts a pymetrix shortcut
  on the desktop and in the Start menu (Windows), the applications menu (Linux) or the desktop (macOS). It starts
  that environment's Python, so it works later without activating anything. If you installed from a clone of the
  repository (`pip install -e .`), `pymetrix-gui --shortcut --latest` makes a shortcut that pulls the latest commits
  of the checked-out branch each time it starts, so the icon always runs the most recent build. A pull that cannot be
  made (offline, or local changes in the way) is reported on the opening screen and the app starts as it is; new
  dependencies still need `pip install -e .` again.
- **The update check:** to stop the app asking pypi.org for a newer version on opening, untick **Check for a newer
  version on opening** in **Edit → Preferences…**, or set `PYMETRIX_NO_UPDATE_CHECK=1` (for a classroom or a
  locked-down computer). Offline or behind a proxy, the check says nothing; **Help → Check for updates…** says why it
  could not reach PyPI. If **Install and restart** did not complete, the app starts as it was and its bar shows pip's
  error with **Copy command**; in a conda environment, or where your account cannot write to the environment, the app
  runs nothing and shows the command to run yourself.
- **`pymetrix-gui` is not found:** the virtual environment is not active; activate it (step 1), or run
  `python -m pymetrix.ui.qt`.
- **"plugin finance could not load: could not be imported: its code can't be found…":** the plugin's metadata is
  installed but its code is not where it was installed from. Most often it was installed from a clone with
  `pip install -e packages/pymetrix-finance` and that folder was then moved, deleted or checked out at a branch
  without it. **Help → Plugins** (choose the plugin) says which package, whether it is an editable install and from
  which folder, and gives the command for the Python the app runs (**Copy command** copies it): reinstall it from your
  clone (`python -m pip install -e <clone>/packages/pymetrix-finance`) or remove it (`python -m pip uninstall
  pymetrix-finance`). "Needs *module*, which isn't installed" instead means the plugin is there but a library it uses
  is not: `python -m pip install` that library.
- **The app does not start on Linux:** PySide6 needs the system's OpenGL and XCB libraries
  (`sudo apt install libegl1 libxkbcommon-x11-0 libxcb-cursor0` on Ubuntu).
- **Estimation or sampling is slow on a laptop:** pymetrix runs them with one linear-algebra thread,
  which is usually fastest for models of this size; `python benchmarks/model_speed.py` (in the
  repository) times each step on your machine.
