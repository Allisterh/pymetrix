# From the alphas to a 0.1 beta: a proposal

> **Status (24 December 2026): decided.** The owner accepted the recommendations of decisions 1 to 17 and 19 on 24
> December 2026. On 18, the DCO with contributions under BSD-3-Clause (inbound = outbound) stays, as GOVERNANCE.md
> records; whether the sign-off is checked automatically, and when broad code contributions open, are still open
> owner items. GOVERNANCE.md's "Decided" section records the beta policy (item 8). The decisions are numbered at the
> end. Phase 1 of the plan (section 10) is under way on `research/road-to-beta`. The measurements behind it are in
> [research/road-to-beta.md](../../research/road-to-beta.md) (the audit), made with `scripts/public_surface.py`.

## What the beta is for

The beta is the first release whose public API people can build on: a course, a forecasting team's scripts, a client
application's integration layer (see [client-integration.md](client-integration.md)), a third-party plugin. It is not
a statement that every feature is finished. It makes three things explicit:

1. **what is public**, so that anything else can keep changing;
2. **what each tier of the public part promises**, so experimental work can carry on beside a stable core;
3. **how change happens**: deprecation, results that change, saved projects, the extension API, and Python and
   dependency versions.

pymetrix already keeps some of these promises ([Stability and versions](../stability.md)): saved projects keep
opening, renamed names warn for at least a release, command identifiers are stable, defaults do not change silently.
What is missing is a definition of the public surface, tiers on what users actually call, and promises that are
specific about versions.

The audit's main findings shape the proposal:

- the top level has 504 names, and of those only 51 classes carry a tier; no function can carry one;
- every alpha removes or changes something public (a30: 44 names removed and 9 results changed; a31: 3 removed and 10
  entries that change results);
- 102 of 196 top-level functions and 212 of 290 exported dataclasses take more than four arguments by position, so a
  promise about signatures would freeze their argument order;
- the extension API is 207 names, 89 of them aliases of private objects, mostly for pymetrix-macro;
- the docs and examples teach 18 public modules that are outside `STABLE` and carry no promise.

Each section below gives the options, a recommendation and the reason.

## 1. Beta entry criteria

A checklist for tagging 0.1.0b1. Each item is small enough to check by a test or by reading one page.

**Definition and promises**

- [x] The owner has answered the decisions at the end of this note, and GOVERNANCE.md's "Decided" section records
  them (24 December 2026).
- [ ] [Stability and versions](../stability.md) states the beta's promises: what is public, each tier's promise, the
  deprecation policy, the project file promise, the extension API promise, and the Python and dependency window.
- [x] One definition of "public" (section 2), with its list of public modules in the code, read by the docs build,
  the API pages and the tests.

**Tiers**

- [x] Every public name has a tier, or belongs to a category whose tier is stated once. Result classes take their
  estimator's tier, and errors and data types are interface-stable. A test fails on an untiered public name.
- [x] Functions can carry a tier, it is shown on their help and API pages, and features.md agrees with it
  (tests/test_features_maturity.py extended to functions).
- [x] Experimental features are marked in the API, the dialogs, the help, reports' provenance and the docs (section 4).

**Surface**

- [x] A test pins the public surface: the names and signatures of every public module, grown from
  `scripts/public_surface.py`. A change fails it until the snapshot is updated in the same commit as a CHANGELOG entry.
- [x] A test pins the extension API's names and their signatures, per minor version.
- [ ] The renames deprecated in 0.1.0a23 (74 callables) are removed, as a30 announced. Their migrations stay, so
  saved projects keep opening.
- [x] Arguments beyond each callable's leading positional ones are keyword-only in the promise, and a warning says so
  when they are passed by position (section 3).
- [x] The lock-in items of the audit are resolved:
  - the `FactorModel` name collision;
  - `PlannedError` and the stale module docstring;
  - V1 and P1, either landed or dropped for good;
  - the plugins' version ceilings.
- [x] The docs and examples import only from public modules. The plugin example uses `pymetrix.extension`.

**Process**

- [x] The CHANGELOG has a fixed layout for every release: Added, Changed, Deprecated, Removed (breaking), Results that
  change, Fixed. Every entry that changes results is marked.
- [x] CI runs Python 3.14, as well as the versions in the support window.
- [ ] The release gates pass (`pytest -m release_gate --run-slow`).
- [ ] The first collaborators' must-fix findings are fixed (GOVERNANCE.md, Decided 5).
- [x] The contribution terms are settled as the owner decides (section 8), and CONTRIBUTING.md and GOVERNANCE.md
  say the same. Open: whether the sign-off is checked automatically, and when broad code contributions open.

*Checked on `research/road-to-beta`, 26 December 2026 (phase 5). What is left for 0.1.0b1: the stability page and the
a23 renames' removal, which are the release commit's (item 15); the release gates (`pytest -m release_gate
--run-slow`), which run with the release once CI resumes; and the first collaborators' must-fix findings, which are
outside the repository. Two ticks have caveats: experimental entries are marked in their dialogs' titles, help,
provenance and docs but not yet in the menus (section 4 suggests it, the item does not ask for it); and the first-party
plugins' functions warn past their lead only with a pymetrix that has the extension API 1.24, since their floor,
0.1.0a31, has 1.22.*

## 2. What "public" means

**Options.**

- (a) Every name not starting with `_` in every module.
- (b) Each module's `__all__`.
- (c) A declared list of public modules, and in each one its `__all__`. Everything else is internal, underscore or
  not.

**Recommendation: (c).** Option (a) would make 388 modules public and freeze names nobody chose, such as helpers in
`pymetrix.commands.*` and the app's modules. Option (b) still leaves 154 modules without `__all__`. A declared list is
what plugins already have (`STABLE`), and the API pages can be built from it.

The list would be `STABLE` plus the modules that users are taught:

- `stats`, `models`, `calls`, `codec`, `saved`, `build`, `estimation.priors`, `nowcast`, `sensitivity`, `report`,
  `testing` and `exercises`;
- each with an `__all__`.

`STABLE` keeps its role, the modules a plugin may import from, and is renamed in the docs to "the public modules for
plugins". That stops the word "stable" from meaning both a maturity tier and an import rule. The code constant can keep
its name.

## 3. What the beta promises, and to which tiers

### Version numbers

**Options for the beta's numbering.**

- (a) `0.1.0b1, b2, ...`, then `0.1.0`.
- (b) Call the beta `0.2.0`.
- (c) Go straight to `0.1.0`, calling it a beta in the docs.

**Recommendation: (a).** It matches what GOVERNANCE.md and the a30 changelog already say ("will be removed in
0.1.0b1"). PEP 440 orders the betas after the alphas, so `pip install --pre` and existing pins behave as expected.

**After 0.1.0.** pymetrix follows the convention for 0.x versions that NumPy, pandas and statsmodels used before 1.0:

- `0.1.x` patch releases fix bugs and add nothing that breaks;
- `0.2`, `0.3`, ... may break, but only through the deprecation policy (section 5);
- `1.0` is when the stable tier is also frozen across minor releases.

### What each tier promises during the beta and the 0.1 series

The tier is one label per feature, as now. The proposal adds what it promises about the interface, beside what it
already says about the numbers.

| | Stable | Beta | Experimental |
| --- | --- | --- | --- |
| Numbers | checked against an independent implementation; a change is a bug fix, marked "results change" | validated in tests; may change as validation improves, marked "results change" | may change, marked |
| Names and arguments | no removal or rename within 0.1; additions only (a new optional argument at the end, with today's behaviour as its default) | a rename or removal only with a deprecation (section 5) | may change or go without a deprecation, with a CHANGELOG entry under Removed or Changed |
| Defaults | do not change within 0.1, except to fix a bug | change only with a deprecation warning one release before | may change, with an entry |
| Recorded calls and dialog steps | replay forever (migrations) | replay forever | replay forever, or are kept and marked removed, as a31's `growth_at_risk` |
| Promotion | — | to stable when it meets stable's test | to beta when its gaps close |

**What may not change in any tier:**

- a saved project opening, or failing with a message that names what is missing;
- a recorded call or dialog step replaying, or being kept and marked as removed;
- a result changing without a "results change" entry;
- a default changing without a test noticing (the defaults guard).

**Bug fixes that change results are always allowed, in every tier.** They need the "results change" marker, never a
deprecation. A wrong number is not a promise.

**Positional arguments.** For every public callable, the promise covers keyword use, and positional use of its
leading arguments only:

- the data and the specification (`at_risk(data, outcome, regressors)`);
- for settings classes, the fields their docs show positionally, usually none or one.

**Recommendation:** in the alphas before the beta, add a decorator that counts positional arguments past that point
and warns (`DeprecationWarning`: "pass `coverage` by keyword"), plus `kw_only` dataclass fields for new settings. Then
make the arguments keyword-only in 0.2. This keeps every call working now and frees the alphas' habit of inserting
arguments.

The alternative is to make them keyword-only before the beta. That is cleaner, but it breaks scripts during the
alphas with little warning. The alternative of leaving the order in the promise freezes 102 functions' argument order.

### How a tier is carried

**Options.**

- (a) Keep the tier on classes only, and say in the docs that a function has its result's tier.
- (b) Add the tier to functions and recorded calls (`@api("pymetrix:at_risk", maturity="beta")`, or a
  `@maturity("beta")` decorator setting `__maturity__`), and state category rules for the rest.

**Recommendation: (b).** 196 of the top-level names are functions, among them most of the recent work (`at_risk`,
`learner_race`, `double_ml`, `causal_forest`, `isat`). The `@api` decorator already wraps most of them.

Category rules, stated once on the stability page:

- **result classes** take their estimator's tier;
- **data, output, metadata, error and session types** (`Dataset`, `Table`, `Figure`, `Provenance`, `Session`,
  `PyMetrixError`...) are stable as interfaces;
- **settings classes, estimators and functions** carry their own tier.

A test fails on any public name that is neither tiered nor in a category.

## 4. Marking experimental features

**In the API. Options.**

- (a) A namespace (`pymetrix.experimental.TVPVAR`).
- (b) The `maturity` attribute alone.
- (c) The attribute, plus an `ExperimentalWarning` on first use.

**Recommendation: (b), plus the tier written into each result's provenance.**

- (a) would change import paths when a feature is promoted, which is the churn the beta is meant to stop.
- (c) is noisy in courses and notebooks. A warning that is always filtered is no better than none.

Provenance is where the tier matters: a report's appendix and a saved result can then say "made with experimental
code (TVP-VAR)". That reaches the reader of the work, not only its author.

**In the dialogs.** Each tiered dialog shows its tier in its title bar or header ("TVP-VAR… — experimental"), as its
help page already does. Experimental entries get a mark in the menus. Untiered dialogs get their command's or
estimator's tier.

**In the docs.**

- features.md's column stays the overview;
- the API pages and the class and function pages show a badge;
- the How do I pages say when they use an experimental feature.

**Moving experimental features into plugins.** Options:

- (a) Move them now, so that the core is all beta or stable.
- (b) Move a feature only when it brings a dependency or a release cadence of its own (as BART's `[bart]` extra, or
  pymetrix-mixedfreq, already do).
- (c) Never move them.

**Recommendation: (b).** Moving a core feature to a plugin changes its import path, its install command and saved
projects' plugin requirement. The DSGE layer's move (a26) shows the cost: 26 dialog identifiers still carry the
`pymetrix:` prefix, and 133 extension names exist for it.

The experimental plugins are pymetrix-mixedfreq, -text, -official-stats, -fiscal and -ha. They stay at `0.1.0aN`, outside
the beta's promise, and say so in their README.

## 5. Deprecation policy

**How long. Options.**

- (a) One release, as now.
- (b) A time: at least three months.
- (c) Until the next minor version: deprecated in 0.1.x, removed no earlier than 0.2.0.
- (d) Two minor versions.

**Recommendation: (c) for the beta tier, with at least two beta releases in between before 0.1.0, and nothing in the
stable tier removed before 0.2.**

- (a) is too short once people build on the API: at two releases a week, a name could go within days.
- (d) is NumPy's rule, and suits a project past 1.0.
- (c) is predictable ("your 0.1 code runs on every 0.1.x"), and it matches the semver meaning above.

**Warnings.**

- `DeprecationWarning` from the first release, naming the replacement (`renamed_arguments` already does this).
- `FutureWarning` in the last minor version before removal, because notebooks and scripts hide `DeprecationWarning`
  outside `__main__`. pandas does this.
- Each deprecation has a CHANGELOG entry under a new **Deprecated** section, which names the version it goes in.
- A test lists every deprecated name with its removal version, and fails when a release reaches it with the name
  still there. `__renamed__` already records most of them.

**Saved projects.** Migrations are never removed:

- a project, a saved result or a recorded call from any public release (0.1.0a20 on) opens and replays in every later
  release;
- a step whose call or dialog was removed is kept in the History, marked, and written back unchanged on save (a31's
  behaviour, which becomes the rule);
- removing a name from Python never removes its migration.

## 6. The extension API's promise to plugins

**Today.** API 1.22. Minor versions are additive, the major version is 1, and `SUPPORTED_APIS = ("1",)`. A plugin
declares the minor version it needs. The 207 names include 89 aliases of private objects and pymetrix-macro's 133.
Plugins' `pyproject.toml` floor pymetrix at `>=0.1.0a31` with no ceiling.

**Options.**

- (a) Freeze 1.x as it is and promise it all.
- (b) Cut 2.0 at the beta: a curated set, with 1.x supported beside it for the 0.1 series.
- (c) Keep major 1, and mark the names that only first-party plugins should use as **provisional**, in
  `pymetrix.extension.provisional` or flagged in a table. The rest are **supported**.

**Recommendation: (c).**

- (a) promises pymetrix-macro's dialog and plan helpers to every outside plugin.
- (b) is a breaking change for every plugin, two weeks before a beta.
- (c) keeps every plugin working, and tells outside authors which names they can rely on.

The promise to plugins:

- **Supported names:** additive changes only within a major version. Nothing is removed, renamed, or changed
  incompatibly in signature or meaning. Each minor version is listed in `pymetrix.plugins` with what it added.
- **Provisional names:** may change in a minor version of pymetrix, with a CHANGELOG entry. Only first-party plugins,
  released together with the core, should use them.
- **A new major version** keeps the previous major in `SUPPORTED_APIS` for at least one minor version of pymetrix
  (0.x), and plugins written for it keep loading.
- **The stable modules** (`STABLE`) give the same promise for their `__all__` as the supported names do.
- **Private aliases** are kept stable at the alias. A comment at each private definition names its public alias, and
  the pin test catches a change.
- **Plugins' requirements:** first-party plugins declare `pymetrix>=<the release with their API minor>,<0.2`, so a
  breaking 0.2 cannot install under them. Third parties are advised to do the same.
- **A test pins the names and signatures**, per minor version.

## 7. The project file format's compatibility promise

**Today.** Format 2, 45 dialog and 57 call migrations, steps by stable identifier and schema version. A newer format is
refused, and the build is recorded.

**Recommendation** (there are few real alternatives):

- **Backward compatible, always.** Every `.pymx` file saved by a public release opens in every later release. Its
  steps replay through migrations, or are kept and marked when removed. Its results are the same unless the CHANGELOG
  says that results change.
- **Not forward compatible.** A file saved by a newer release may be refused by an older one, with a message naming
  the release needed. It is never misread. Saving in an older format is not offered.
- **The format version rises only with a reader for every earlier version.** A format change is a CHANGELOG entry
  under Changed.
- **Saved results** (`save_result`) and **house styles** follow the same rule.
- **Inspection never executes** (client-integration R5): `inspect_project` reports what a file needs without running
  it, across versions.
- **Tested.** tests/fixtures/command_ids.json already pins every built-in identifier and schema version, and
  tests/fixtures/projects holds projects saved by earlier alphas (format 1, a16, a25, a30). The rule adds one project
  per beta and per 0.1.x release, opened in CI with its numbers compared.

## 8. Contribution terms

**Decided (owner, 24 December 2026):** the DCO with contributions under BSD-3-Clause (inbound = outbound) stays, as
GOVERNANCE.md records, and CONTRIBUTING.md says so. Two questions stay open owner items: whether the sign-off is
checked automatically, and when broad code contributions open. The options and trade-offs, as they were put to the
owner, follow.

**Where it stands.**

- GOVERNANCE.md's "Decided" item 4 already says the DCO sign-off is enough, with no contributor agreement for
  everyone, and an employer's agreement handled for that contributor only.
- Its "Contributions, Licence And Credit" section says contributions come in under BSD-3-Clause (inbound equals
  outbound) and contributors keep their copyright.
- CONTRIBUTING.md still says broad code contributions wait "until the contribution terms are settled". So what is
  open is whether those terms are final for the beta, and how they are enforced, rather than a choice from nothing.

**The options.**

| Option | What it is | For | Against |
| --- | --- | --- | --- |
| Inbound = outbound, no sign-off | Contributions are under the project's licence because they are offered to it (GitHub's terms of service say so for repositories on GitHub) | No friction | No per-commit record that the contributor had the right; weak where employer ownership is a risk, which GOVERNANCE.md says it is for institutional staff |
| **DCO + inbound = outbound** (decided) | Each commit is signed off (`git commit -s`), certifying the right to submit it under the licence | Light, widely used (the Linux kernel, many scientific Python projects), a record per commit, contributors keep their copyright | Does not give the project power to relicense; does not, by itself, deal with an employer's ownership (hence the per-contributor agreement); needs a check that commits are signed off |
| Individual CLA (a licence grant) | Each contributor signs once, granting the project a broad licence (often with a patent grant) | Clear rights, a patent grant (BSD-3 has none), relicensing possible | Friction that puts off casual and institutional contributors; needs a signing tool and records; a legal text to maintain |
| CLA with copyright assignment | Contributors assign copyright to the project or an entity | One owner of everything; simplest relicensing | Needs a legal entity, which pymetrix does not have; most off-putting; at odds with "contributors keep the copyright" |
| DCO + a corporate agreement where an employer requires one | As decided: the default is the DCO; an institution that wants a written agreement gets one | Fits institutional staff without burdening everyone | Agreements to draft and track case by case |

**Questions for the owner.**

- Are the decided terms final for the beta?
- Is the sign-off checked automatically (a DCO check on pull requests), or by maintainers?
- Do broad code contributions open at the beta, or at 0.1.0?
- Should the "inbound = outbound" clause name BSD-3-Clause's lack of a patent grant? Some institutions ask about it.

## 9. Python and dependency support

**Today.** Python 3.11 to 3.13 (CI and classifiers). Floors: NumPy 1.26, pandas 2.2, SciPy 1.11, statsmodels 0.14,
matplotlib 3.9, pyarrow 17, PySide6 6.6. CI runs an oldest-supported job with every floor pinned. Python 3.14
(October 2025) is not tested, and 3.15 is due in October 2026.

**Options.**

- (a) SPEC 0, the Scientific Python ecosystem's rule: support each Python for three years after its release, and each
  core dependency for two.
- (b) SPEC 0 with a lag for institutions: Python for four years, dependencies for two and a half.
- (c) Set floors by need, as now.

**Recommendation: (b), stated as a rule on the stability page, applied at minor versions only.**

- Institutional users (the project's audience) upgrade Python late, and the Windows setup bundles its own.
- Floors rise only in a minor release (0.2, 0.3), never in a patch.
- A new Python is supported within three months of its release, or as soon as NumPy, SciPy, pandas and PySide6 have
  wheels for it.

For the beta:

- add Python 3.14, and 3.15 when its wheels are there;
- keep 3.11 through the 0.1 series;
- drop 3.11 at 0.2, which (b) allows from late 2026;
- keep the floors for 0.1, and raise NumPy to 2.x at 0.2 if (b) allows it then.

Optional dependencies (`[all]` and the extras) follow the same rule. A plugin may require newer versions than the core.

## 10. A phased plan

Each item below is sized for one helper batch: a branch, its tests and a CHANGELOG entry. The numbering of the alphas
assumes the current pace of about one release every three or four days. The items within a phase are independent.

**Phase 0: decisions (no release).**

The owner answers the decision list. This note and GOVERNANCE.md record the answers, and the stability page is
rewritten from them (docs only).

**Phase 1: tiers and definitions (0.1.0a32).**

1. Tiers on functions and recorded calls (`@api(..., maturity=)` or `@maturity`). Help pages and API pages show them.
   features.md's test covers functions.
2. The category rules, and a test that fails on an untiered public name. Tier the untiered names it finds: about 120
   classes, 196 functions, 23 settings classes and 114 dialogs, mostly by copying features.md's tier.
3. The public modules declared in code (section 2), `__all__` added to each, and the API pages built from the list.
4. The tier in provenance and in reports' appendix. Dialogs show their tier.

*Done on `research/road-to-beta` (24 December 2026), with phase 2's item 6 (`FactorModel`, `PlannedError`), which
changes no results. Where it differs from the text above: a dialog's title bar names its tier only when it is
experimental ("Factor-augmented VAR — experimental"), since every dialog's help already shows its tier; experimental
entries are not yet marked in the menus; a report's appendix has its maturity column only when a result was made with
experimental code; and the plugins' dialogs and functions are left for each plugin to tier.*

**Phase 2: fixing what the beta would lock in (0.1.0a33).**

5. Positional arguments: a decorator that warns past each callable's leading arguments, applied to the public
   functions. `kw_only` becomes the rule for new settings fields. This is mechanical but wide, so it may take two
   batches (core and plugins).
6. `FactorModel`: pick one name at the top level and rename or alias the other with a deprecation. `PlannedError`:
   deprecate it, and fix the module docstring.
7. V1 and P1: land them with the existing rename mechanism, or remove them from the conventions note's open list.
8. The docs and examples moved to public modules. The plugin example uses `pymetrix.extension`, and the plugin
   template's generated tests use public modules.

*Item 5, first batch, on `research/road-to-beta` (24 December 2026): pymetrix's public functions warn past their
leading arguments (`pymetrix._positional`): `@api` checks its recorded functions, `@positional` the others and sets a
longer lead where a specification argument has a default. pymetrix's own callers, its docs and its help examples pass
the rest by keyword, and tests/test_keyword_arguments.py keeps them so. Second batch, methods: `@api` checks
pymetrix's recorded methods too (what the method works on, its data and span; `@positional(n)` on eight); the docs
and help examples are scanned for them, and a run of 158 test files with the warning as an error found the callers.
Settings classes: `@positional()` above `@dataclass` on 291 (required fields, or `code_positional`, or `n`), checked
for every tiered settings class; new fields `kw_only` (docs/adding-features.md). Plugins: their recorded calls are
checked by `@api`; `positional` is in the extension API (1.24). Left: `@positional()` on the first-party plugins'
84 unrecorded public functions and their settings classes, once their floor is the release with 1.24 (0.1.0a31 has
1.22; using it before would make every plugin need the next pymetrix).*

**Phase 3: pinning the surface (0.1.0a34).**

9. A pin test for the public surface: names and signatures of every public module, snapshotted from
   `scripts/public_surface.py`. Updating the snapshot needs a CHANGELOG entry (checked by the test).
10. The extension API split into supported and provisional names, and a pin test per minor version. Each private
    definition behind a public alias gets a comment naming the alias. The plugins' floors and ceilings are set
    (`pymetrix>=...,<0.2`).
11. The deprecation test: each deprecated name with its removal version. The CHANGELOG gets its fixed layout with a
    Deprecated section, and a test checks the layout of the newest release.
12. A project fixture per release, opened and compared in CI.

*Item 9, on `research/road-to-beta`: `tests/test_public_surface_pin.py` and `tests/fixtures/public_surface.txt` (every
public name and public method with its parameters, the same on Python 3.11 to 3.14, plugins installed or not);
`scripts/public_surface.py --pin` rewrites it and lists what it removes or changes, which the CHANGELOG must name.
Item 10: `pymetrix.extension.SUPPORTED` (142) and `PROVISIONAL` (69: aliases of a private attribute that at most one
first-party plugin uses, and pymetrix-macro's helpers from private modules); `tests/test_extension_api.py` pins each
minor version from 1.24 (`tests/fixtures/extension_api.json`), checks the 91 private definitions name their alias, and
the plugins' `pymetrix>=0.1.0a31,<0.2`. Item 11: `tests/fixtures/deprecations.json` (84 names: the 81 of 0.1.0a23,
going in 0.1.0b1, and three going in 0.2), `tests/test_deprecations.py` and `tests/test_changelog.py` (the newest
section's layout, and a removal version in each Deprecated entry). Not done: switching a deprecation to `FutureWarning`
in the last minor before its removal, which first applies to 0.1.x releases once 0.2 is near, and the plugins'
deprecations (experimental, outside the list). Item 12: `tests/fixtures/projects/release_0.1.0a31.pymx`, saved by
0.1.0a31 from PyPI with `tests/fixtures/projects/make_release.py`, and `tests/test_release_projects.py`, which opens,
replays and compares every release's project in the ordinary test run; docs/releasing.md step 9 adds one per release.*

*Phase 4, on `research/road-to-beta` (26 December 2026). Item 13: the 3.14 classifier, and 3.14 in CI's everyday
and release sets (gensim, a test reference of pymetrix-text, has no 3.14 wheel, so that plugin's test extra is left
out there; every other library and plugin installs, and a sample of 40 test files passes on 3.14). Items 14 and 15
are written as steps (docs/releasing.md, "The first beta"), with `scripts/deprecations.py` listing what 0.1.0b1
removes and where, and printing its CHANGELOG entry; the removal itself, the stability page, the README and the move
from "alpha" to "beta" are the release commit's, so they wait for the owner's go-ahead.*

*Phase 5, on `research/road-to-beta` (26 December 2026), the entry criteria checked and the items left from phase 2.
Item 7: P1 landed (`start` -> `start_params` on `OLS`, `IV`, `ML`, `GMM`, `MomentGMM`, `StateSpace.fit` and
`System.fit`, deprecated until 0.2, with saved settings, recorded calls and dialog steps migrated); V1 dropped. Item 8:
the docs, examples and the plugin template's generated tests import only public modules (`NOT_YET` is empty;
`pymetrix.io` joins the modules users are taught). Item 5's plugin batch and the plugins' tiers: each first-party
plugin states its package's tier (`__maturity__`, read by `pymetrix._maturity.plugin_tier`), its dialogs and settings
classes their own, pymetrix-macro's experimental functions theirs, and the plugins' 35 unrecorded public functions and
four settings classes take `@positional` through a `_beta.py` that falls back on 0.1.0a31, so the floors stay.*

**Phase 4: the support window and the beta (0.1.0a35, then 0.1.0b1).**

13. Python 3.14 in CI and the classifiers.
14. A feature freeze in the core for the last alpha. Only fixes and the items above go in.
15. 0.1.0b1:
    - remove the a23 renames, keeping their migrations;
    - give the CHANGELOG a "Removed (breaking)" list;
    - update the stability page and the README;
    - move the release notes' language from "alpha" to "beta".

**Realistically:**

- **Alphas before the beta:** four (a32 to a35), so about two to three weeks at the current pace. The phases are mostly
  mechanical, and the evidence they need is already in the code.
- **What could slow it:**
  - the positional-argument work across about 300 callables;
  - the extension API split, which touches every first-party plugin's imports;
  - waiting for the first collaborators' findings (GOVERNANCE.md, Decided 5), which may be the real gate.
- **If phase 2 grows,** a fifth alpha is better than letting phase 2's items slip past the beta, since they are the
  ones a beta locks in.

Between 0.1.0b1 and 0.1.0, the betas carry fixes, tier promotions and additions only, under the beta promise, until
the owner calls the API settled.

## Decisions for the owner

Decided by the owner on 24 December 2026, as marked on each.

1. **Beta numbering:** `0.1.0b1, b2, ...` then `0.1.0`; afterwards 0.x minors may break through deprecations, and
   0.1.x patches may not. *Decided (24 December 2026): yes.*
2. **What is public:** a declared list of public modules (`STABLE` plus the modules users are taught), each with an
   `__all__`; everything else internal. *Decided (24 December 2026): yes.*
3. **"Stable" in `STABLE`:** call it "the public modules for plugins" in the docs, so that "stable" means only the
   tier. *Decided (24 December 2026): yes.*
4. **Tier promises:**
   - stable: no removal or rename in 0.1;
   - beta: changes only through a deprecation;
   - experimental: may change with a CHANGELOG entry;
   - results may change in any tier as a marked bug fix.

   *Decided (24 December 2026): yes.*
5. **Tiers on functions and calls,** with category rules (results take their estimator's tier; data, output, errors
   and session types are interface-stable), and a test for untiered names. *Decided (24 December 2026): yes.*
6. **Positional arguments:** the promise covers only each callable's leading arguments by position. Warn now, and
   make the rest keyword-only in 0.2. *Decided (24 December 2026): yes.*
7. **Experimental marking:** the attribute, a badge in dialogs and docs, and the tier in provenance and reports. No
   runtime warning and no `experimental` namespace. *Decided (24 December 2026): yes.*
8. **Moving experimental features to plugins:** only when they bring a dependency or a release cadence of their own.
   The experimental plugins stay alpha, outside the promise. *Decided (24 December 2026): yes.*
9. **Deprecation length:**
   - in the beta tier, until the next minor version, with at least two betas in between before 0.1.0;
   - in the stable tier, nothing removed before 0.2;
   - `DeprecationWarning` first, then `FutureWarning` in the last minor before removal.

   *Decided (24 December 2026): yes.*
10. **The a23 renames** (74 callables): remove them at 0.1.0b1 as announced, keeping their migrations. *Decided (24 December
    2026): yes.*
11. **Saved projects:** every file from a public release (0.1.0a20 on) opens in every later release; migrations are
    never removed; removed steps are kept and marked; no forward compatibility. *Decided (24 December 2026): yes.*
12. **The extension API:** keep major 1, split the names into supported and provisional, pin them by test, and keep a
    previous major supported for at least one minor version of pymetrix. *Decided (24 December 2026): yes, option c.*
13. **Plugins' version ranges:** first-party plugins declare `pymetrix>=<floor>,<0.2`. *Decided (24 December 2026): yes.*
14. **Python and dependencies:**
    - SPEC 0 with a lag (Python four years, dependencies two and a half), with floors raised only in minor versions;
    - for the beta, add Python 3.14 and keep 3.11 through 0.1.

    *Decided (24 December 2026): yes.*
15. **V1 and P1** (`variable` -> `series`, `start` -> `start_params`): land them before the beta or drop them for good.
    *Decided (24 December 2026): drop V1, land P1 (5 callables, a clearer name for optimiser starting values).*
16. **`FactorModel`:** the core keeps `pymetrix.FactorModel`; pymetrix-finance's becomes
    `pymetrix_finance.FactorModel` only, removed from the lazy list. *Decided (24 December 2026): yes (the core's name came
    first and is in saved projects).*
17. **`PlannedError`:** deprecate it, with removal in 0.2, and fix the module docstring. *Decided (24 December 2026): yes.*
18. **Contribution terms:** confirm or change the decided DCO with inbound = outbound for the beta, and decide whether
    the sign-off is checked automatically and when broad code contributions open. *Decided (24 December 2026): the DCO
    with inbound = outbound under BSD-3-Clause stays, as GOVERNANCE.md records. Still open: whether the sign-off is
    checked automatically, and when broad code contributions open.*
19. **The schedule:** four alphas (a32 to a35) with a core feature freeze in the last, then 0.1.0b1. *Decided (24 December
    2026): yes.*
