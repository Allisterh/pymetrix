# PyMetrix

**Applied macroeconometrics in Python, from data to forecast report.** Estimate equations and
systems, test them, solve models, run scenarios, manage forecast rounds and export reports, from
Python scripts, Jupyter notebooks or a desktop app with guided forms. Every action becomes
Python you can read and rerun.

pymetrix is for economists in policy institutions, teaching and research who want Python's
openness without assembling their work from notebooks, spreadsheets, GUI packages and one-off
scripts. It covers much of what EViews and MATLAB/IRIS are used for, and it is open source
(BSD-3-Clause).

> **Status: development build (0.1.0a30, on PyPI as a pre-release).** One developer so far; public and open source (BSD-3-Clause).
> Reviews, bug reports, validation cases and course material are welcome now; broad code contributions wait until the
> contribution terms are settled ([CONTRIBUTING.md](CONTRIBUTING.md)). The core
> works and is tested on Windows and Linux; see [known gaps](docs/known-gaps.md) for what is missing or rough, and
> the [changelog](CHANGELOG.md).

**New in 0.1.0a30**, a release of checks and consolidation:

- matrix expressions are evaluated from an allowlist of operations (a security fix: upgrade before opening projects
  from others)
- results checked against statsmodels, scikit-learn, R and other references, and the journeys users take most often
  run end to end three ways before each release
- sixteen consolidation decisions: one dialog per job and shorter menus, a year as a span's end means its last period,
  numeric levels of `C()` in numeric order, formulas that R or Stata read differently say so, wrong arguments refused,
  errors in one module, and the names deprecated before the first public release removed
- the desktop app says when a newer version is out and can install it
- the documentation site's API by object: a page per public class, with what returns and accepts it
- in CI: lint, coverage, tests kept off the network, and weekly checks of the data connectors against the live
  providers
- pymetrix-eviews 0.1.0a5, pymetrix-macro 0.1.0a4, pymetrix-finance 0.1.0a6, pymetrix-seasonal 0.1.0a3,
  pymetrix-guide 0.1.0a4, pymetrix-assistant 0.1.0a3 (its part of a report's statement of AI use) and pymetrix-fiscal
  0.1.0a3; the first releases of pymetrix-ha, pymetrix-official-stats, pymetrix-r and pymetrix-text

The [changelog](CHANGELOG.md) has every detail.

## Why pymetrix

Six principles shape pymetrix; [design principles](docs/principles.md) explains each, for users and for programmers.

1. **One workflow, from data to report.** Load data, estimate, solve models, forecast and write the report in one
   place, with no hand-offs between tools.
2. **Every click is code.** Work in menus, notebooks, scripts or with an AI assistant; every step is recorded as
   Python you can read and rerun.
3. **Every number can be traced.** Results record the data, sample, method and version that produced them, so anyone
   with the project can check them and produce them again.
4. **One consistent grammar.** Learn it once and it works the same everywhere: the same verbs, the same names and the
   same kind of result, from a single equation to a full model.
5. **Checked against independent references.** Methods are tested against other libraries, other packages' output and
   published results on every change.
6. **Open and standalone.** Free and open source under BSD-3, tied to no institution, and built to work alongside the
   tools economists already use.

Plugins add DSGE models (rational expectations, Dynare and IRIS files), EViews and R translation, financial
econometrics, debt sustainability analysis, heterogeneous-agent models and more: see [Plugins](#plugins).

## Install

On PyPI as a pre-release, for Python 3.11 or later:

```bash
pip install --pre "pymetrix[all]"
```

[Installing pymetrix](docs/install.md) covers PyPI, the wheel attached to each release, installing from this
repository, Codespaces and what to do when something goes wrong. From a clone:

```bash
pip install -e ".[all]"
```

`[all]` adds linearmodels, arch, scikit-learn, the desktop app (PySide6), Jupyter forms and report writers, and the
plugins published on PyPI (finance, EViews, seasonal adjustment, lab book, guide, assistant, fiscal and DSGE models: see
[plugins](#plugins)); the core needs NumPy,
pandas, SciPy, statsmodels, matplotlib and pyarrow. In a clone, `[all]` takes the plugins from PyPI: add
`-e packages/pymetrix-finance` (and so on) to the same command to work on the clone's own.

**Try it in your browser, with nothing to install:** open this repository in GitHub Codespaces
([open a codespace](https://codespaces.new/GeoffHeenan/pymetrix), or **Code → Codespaces → Create codespace**). The codespace installs pymetrix and opens the desktop app
with the Lab 3 demo on a desktop in your browser: in the **Ports** tab, open **PyMetrix desktop**
(port 6080), then connect with the password `vscode`. Notebooks run there too. It uses your
GitHub account's free monthly Codespaces allowance; see [.devcontainer/README.md](.devcontainer/README.md).

## Quick start

```python
from pymetrix import OLS, Dataset, Equation, Model, Scenario

data = Dataset.example("sample_macro")            # a simulated quarterly economy, installed with pymetrix
cons = Equation("c ~ y + c[-1]").fit(data, method=OLS(cov="hac"))
print(cons.summary())
print(cons.test("breusch_godfrey", lags=4))

model = Model([cons, Equation("i ~ y[-1]").fit(data), Equation("y = c + i + g")])
base = model.solve(data, ("2020Q1", "2024Q4"))
more_g = model.solve(data, ("2020Q1", "2024Q4"), scenario=Scenario(shift={"g": 5.0}))
print(((more_g["y"] - base["y"]) / 5).loc["2020Q1":"2020Q4"])   # the spending multiplier, building up
```

The desktop app is `pymetrix-gui`: start with **Load example data** (or your own file), then the
**Estimate**, **Test**, **Model** and **Forecast** menus. **File → Export → Script** shows what you did
as Python. `pymetrix-gui project.pymx` opens a project, and `pymetrix-gui --demo forecast_round`
a demo (also **File → Examples → Open demo project…**); `--maximized` fills the screen.

## Try the demos

Demos and labs, most of them on real data (FRED, the IMF, Statistics Canada) in snapshots installed with pymetrix:

- **Teaching:** [Lecture 1](examples/course/01_consumption.md), a consumption function linked
  into the help (OLS against IV: simultaneity bias, and the true parameters recovered), and the
  [Lab 2 exercise](examples/course/02_lab.ipynb): estimate, test, model and a fiscal scenario. The instructor's solution is in
  [examples/solutions](examples/solutions/02_lab_solution.ipynb).
- **Python:** [Lab 4](examples/course/04_engine.ipynb), pymetrix as a library:
  - estimators side by side, and a cross-check against statsmodels;
  - a new estimator added as a plugin;
  - dialog steps as plain Python;
  - a New Keynesian model estimated from data by maximum likelihood, and what is weakly identified.
- **Modelling:** [building and estimating models](docs/modelling-quickstart.md) for Dynare and
  IRIS users, and two demo projects in the app (`pymetrix-gui --demo nk_estimation`,
  `--demo policy_and_nonlinear`): how strongly has the Fed responded to inflation? A New Keynesian
  model estimated on US data (Bayesian estimation, identification); how long a 2008-09 demand
  shock keeps the policy rate at the zero lower bound (beside FRED's data), optimal policy and second order.
- **Finance:** a demo project on the pymetrix-finance plugin (`pymetrix-gui --demo treasury_curve`): how
  unusual was the US Treasury curve's inversion of 2022-25? The 10-year less 3-month spread since 1982 beside the
  NBER's recessions, Nelson-Siegel factors of every month's curve, and a dynamic Nelson-Siegel forecast.
- **Policy:** [Lab 3](examples/course/03_forecast_round.ipynb), a quarterly forecast round for the US
  (FRED data to 2026Q3):
  - VAR forecast of growth, inflation and the policy rate, judgement with its reason and source, and the
    revisions since the last round;
  - the last round scored against the outturns, and a backtest against a Bayesian VAR;
  - a policy scenario (the funds rate held at 3%);
  - a report with provenance, also from the `forecast_round` template in the policy theme;
  - the project reopened.
- **Forecasting course:** [six labs](examples/forecasting/README.md) following the topics of Elliott and
  Timmermann's *Economic Forecasting*:
  - loss functions, forecast comparison, combination, densities, many predictors, and breaks;
  - each on simulated data with known answers, and checked against an independent calculation;
  - with a chapter-by-chapter coverage map.

The teaching and policy demos also run from the desktop app's menus. Every notebook runs in the
test suite, so the demos are tested on every change, and none of them uses AI.

## Plugins

Some of pymetrix comes as separate packages, kept in this repository under `packages/`. Once installed, a plugin's
methods appear in the app's menus, the help and scripts like pymetrix's own; **Help → Plugins** lists them. All are
experimental.

| Plugin | What it adds | Install |
| --- | --- | --- |
| [pymetrix-finance](packages/pymetrix-finance/README.md) | Financial econometrics: value at risk, multivariate GARCH, copulas, portfolios, options, yield curves, credit risk | PyPI 0.1.0a6, in `[all]` |
| [pymetrix-eviews](packages/pymetrix-eviews/README.md) | EViews workfiles (through a bundle) and EViews programs translated into pymetrix scripts | PyPI 0.1.0a5, in `[all]` |
| [pymetrix-seasonal](packages/pymetrix-seasonal/README.md) | X-13ARIMA-SEATS and TRAMO-SEATS (needs `x13as`, or Java for TRAMO-SEATS) | PyPI 0.1.0a3, in `[all]`; `[jdemetra]` for TRAMO-SEATS |
| [pymetrix-guide](packages/pymetrix-guide/README.md) | Guided case studies and How do I walkthroughs in the app's Guide panel | PyPI 0.1.0a4, in `[all]` |
| [pymetrix-labbook](packages/pymetrix-labbook/README.md) | A research lab book: an append-only record of the work, kept in the project | PyPI 0.1.0a3, in `[all]` |
| [pymetrix-assistant](packages/pymetrix-assistant/README.md) | An AI assistant panel in the app, or the open session served to your own assistant | PyPI 0.1.0a3, in `[all]` |
| [pymetrix-macro](packages/pymetrix-macro/README.md) | DSGE models: rational-expectations solution, OccBin, regimes, estimation (Kalman, particle, MH, SMC, NUTS), DSGE-VAR, optimal policy, sweeps, Dynare and IRIS files (in the core until 0.1.0a25) | PyPI 0.1.0a4, in `[all]` |
| [pymetrix-r](packages/pymetrix-r/README.md) | R scripts translated into pymetrix scripts, without R | PyPI 0.1.0a1, `[r]`; in `[all]` from 0.1.0a31 |
| [pymetrix-fiscal](packages/pymetrix-fiscal/README.md) | Debt sustainability analysis and cyclically adjusted balances | PyPI 0.1.0a3, in `[all]` |
| [pymetrix-ha](packages/pymetrix-ha/README.md) | Heterogeneous-agent models (Krusell-Smith, HANK) by sequence-jacobian | PyPI 0.1.0a1, `[ha]`; not in `[all]` (numba) |
| [pymetrix-text](packages/pymetrix-text/README.md) | Text as data for policy communication: corpora, tf-idf and similarity, dictionary tone, readability and jargon, topic models and conceptual complexity, as dated series | PyPI 0.1.0a1, `[text]`; in `[all]` from 0.1.0a31 |
| [pymetrix-official-stats](packages/pymetrix-official-stats/README.md) | Official statistics production: a consumer price index and quarterly national accounts, with every step recorded | PyPI 0.1.0a1, `[official-stats]`; not yet in `[all]` |
| [pymetrix-psets](packages/pymetrix-psets/README.md) | Series read from a PSETS database, with their vintages | from a clone, with PSETS |

From a clone, `pip install -e packages/pymetrix-<name>` installs one. Each plugin's README says more, and the
[API pages](https://docs.pymetrix.org/api/) have a page for each. `pymetrix-new-plugin` starts a plugin of your own
([the user guide on plugins](docs/guide.md#plugins-extension-api-v1)).

## Documentation

The documentation site, [docs.pymetrix.org](https://docs.pymetrix.org), publishes these pages with the in-app help
topics and the API pages. A way through it:

- **Get started:** [installing pymetrix](docs/install.md), the quick start above, then
  [building and estimating models](docs/modelling-quickstart.md) (for Dynare and IRIS users: equations to an
  estimated, forecasting model in one runnable script) or the course labs under [Try the demos](#try-the-demos).
- **Do a task:** [How do I…](docs/how-do-i/README.md): task pages, each one task start to finish, in the app and in
  code (also Help → How do I… in the app).
- **Learn an area:** the [user guide](docs/guide.md) (every area by topic, with short examples),
  [concepts](docs/concepts.md) (the objects and verbs pymetrix is built from), the
  [FRB/US tutorial](docs/tutorials/frbus.md), [exercise packs](docs/exercise-packs.md) and
  [case studies](docs/case-studies.md) (for lecturers: a lab the app's Guide panel takes trainees through).
- **Look something up:** [features](docs/features.md) (what works, how mature it is, and what is planned), the
  [analytical tools](docs/reference/capabilities.md) by area, the [API reference](docs/reference/reference.md),
  [defaults](docs/defaults.md), [validation](docs/validation.md) (what the numbers are checked against) and
  [known gaps](docs/known-gaps.md) (what is missing or rough). In the app, **Help** (F1) has a page for every dialog,
  method and test, and links to the wrapped libraries' documentation.
- **Extend or contribute:** [contributing](CONTRIBUTING.md), [adding features](docs/adding-features.md) (a method,
  test or command that works in scripts, forms, notebooks, projects and reports alike),
  [wrapping another library](docs/wrappers.md), the [design document](docs/design.md) (architecture, decisions and
  the build log) and [an MCP server](docs/notes/mcp-server.md) (pymetrix for AI assistants, `pip install
  pymetrix[mcp]`, every step recorded and replayable).

## The project

pymetrix is founder-led and open to review before its 0.1 release:

- [Pitch](docs/pitch.md): where pymetrix is going, on one page, for reviewers and collaborators;
- [Status](docs/design/objectives-status.md): what exists today against the design objectives, and the gaps;
- [How to help](docs/how-to-help.md): replications, testing, teaching and plugins that need an owner;
- [Roadmap](docs/roadmap.md): the stages from the first demos to 0.1 and after;
- [Governance](GOVERNANCE.md): roles, decisions, intellectual property and AI-assisted work;
- [Contributing](CONTRIBUTING.md): what a change needs, and the DCO sign-off;
- [Security](SECURITY.md): project trust, plugins, and reporting problems.

Background notes:
- [Positioning](docs/notes/positioning.md): where pymetrix sits among open-source workbenches;
- [AI-assisted development](docs/notes/ai-assisted-development.md): the reasoning behind the AI rules;
- [AI in the UI](docs/notes/ai-assistance-in-the-ui.md): the planned design for an assistant.

## Citing pymetrix

If you use pymetrix in published work, please cite the version you used. [CITATION.cff](CITATION.cff) has the
details, and GitHub's **Cite this repository** button gives them as APA or BibTeX:

> Heenan, G. (2026). *pymetrix: applied macroeconometrics in Python, from data to forecast report* (Version 0.1.0a30)
> [Computer software]. https://github.com/GeoffHeenan/pymetrix

A project records the pymetrix version behind each result (its provenance), so the version to cite is in the work
itself.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

```bash
pip install -e ".[dev,jupyter]"
pytest
```

## Licence

BSD-3-Clause (see `LICENSE`). The name PyMetrix™ and the PyMetrix logo are trademarks, not covered by the licence: see
[`TRADEMARKS.md`](TRADEMARKS.md) for how they may be used. Bundled datasets and test fixtures from elsewhere, and what pymetrix downloads
when asked, are listed with their sources and licences in [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md).
