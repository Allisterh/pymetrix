# Client applications: what they can rely on

> **Status (21 December 2026).** The owner's four questions are answered, and R9–R12, the framework stream and the
> phases are added from the owner's review, which recommends this note as the foundation for client integration.
> In 0.1.0a31, #20, #21, #23 and #26 are built (the table below); the rest is not yet built beyond what is marked
> *exists*. Prompted by fourteen issues (#20–#33) drafted for a planned client application, a separate program
> that would use pymetrix for its analysis. This note sets the rules those issues are built to and the order to
> build them in. That client is the first in view; the rules are for any.

## Why a note first

A client application is not a plugin. A plugin runs inside pymetrix and imports only `pymetrix.extension` and the
stable modules (`STABLE` in `src/pymetrix/extension.py`; the extension API is 1.24). A client sits outside: it
calls pymetrix, keeps the results, shows them in its own way and decides what is official. It needs four things
plugins mostly do not:

1. results it can read as data, not as formatted text;
2. failures it can act on without parsing an error message;
3. inputs and outputs matched by label, never by position;
4. a way to tell, before running anything, whether a saved project or result will work with what is installed.

The issues ask for these, case by case. Doing them case by case risks fourteen slightly different conventions.

## How the client calls pymetrix (decided)

*Owner, 21 December 2026:* the client imports pymetrix directly in Python, through an integration layer of its
own, and uses a `Session` for recording and replay. So:

- **The integration layer is the client's.** It is the one place the client imports pymetrix, and it imports
  only the stable surface (R1). pymetrix does not ship a facade for it; if the layer finds it needs something
  outside `STABLE`, that is a gap to add to pymetrix's public surface, not a private import to work around.
- **Every call the client relies on is a recorded call.** Functions decorated `@api("prefix:name")` (*exists*:
  `pymetrix._api`, exposed to plugins as `pymetrix.extension.api`) are recorded by a session with a stable ID and a
  schema version, and replay through `Session.script()` and saved projects. Each new function from the issues below
  gets an `@api` ID, a schema version and a replay test (record, save, reopen, replay, same numbers), as R8 says.
- **Changes to a recorded call follow the migration rules.** A renamed argument or changed default goes through
  `call_migration` / `renamed_arguments` (*exists*) and a schema version bump, so a client's project recorded with
  one pymetrix version replays, or fails clearly, with the next. A call removed outright (as `growth_at_risk` was in
  a31, by the owner's choice while nobody used it) is reported by name on opening (R5), never silently skipped.
- **The layer is a package of its own.** The client keeps a small internal analytics package (an engine, a
  capabilities check, and modules for forecasting, reconciliation, simulation, results, diagnostics and provenance).
  Only it talks to pymetrix; the rest of the client uses the package's own, application-specific representations of
  results. That absorbs pymetrix version changes, and leaves room for an institution's own models, external
  databases and other analytical engines.
- **Models and estimations travel both ways.** An economist can take one object out of the client, change it in
  pymetrix and return it, or build one in pymetrix with no client parent and export it; both are first-class
  (`model-exchange.md`, owner, 21 December 2026). Supporting a new model or estimation family includes supporting its
  exchange, tested in pymetrix without the client.
- **Recording is off the hot path.** Calls made outside a recording session run as plain functions; the client
  chooses when to record.

## Versions (decided)

*Owner, 21 December 2026:* institutional deployments pin exact, tested versions; during development the client
keeps to a supported compatibility range. So pymetrix has to make both workable:

- **Exact pins need a full, reproducible set.** A deployment pins pymetrix and every first-party plugin it uses, as a
  set that release CI has tested together. Each pymetrix release states that set (the plugin versions on PyPI at the
  release, which the plugin-floors job already checks), so a deployment can pin it as one lock file. A deployment
  that needs a fix without a feature change gets it as a new pinned set, never by loosening the pin.
- **The development range follows the extension API's version rules (R1).** Within one extension API major version,
  additive changes only: new functions, new optional arguments with today's behaviour as the default, new result
  fields. The client's range is "this major version, at or above the minor version that added what it uses".
  While pymetrix is in alpha (0.1.0aN), a change outside those rules can still happen, but only with a CHANGELOG
  entry under "Removed (breaking)" or "Results that change", as a31's `growth_at_risk` removal was; the client's
  CI should run against the newest release in its range to catch these before a deployment re-pins.
- **The installed set is checkable at run time.** `capabilities()` (#21) reports the installed pymetrix and plugin
  versions and the extension API version, so the integration layer can refuse to start outside its range, or tell a
  pinned deployment that what is installed is not what was tested. This raises #21's priority.
- **Recorded projects carry their versions.** A saved project already records the build it was made with (the version and source of
  pymetrix and its first-party plugins, *exists*: `commands/project.py`); replaying it under another version within the range goes through the call migrations (R8), and
  outside it is reported, not attempted.

## The rules

**R1. Reach pymetrix through the stable surface.** A client imports `pymetrix` and the stable modules, as a plugin
does, or drives a `Session` (the recorded steps that the app, scripts, notebooks and the MCP server share,
*exists*). New things a client needs join that surface under the extension API's version rules: additive changes
raise the minor version; anything else waits for a major one and is listed in the CHANGELOG.

**R2. Every number a result reports is readable as labelled data.** Results already keep their own numbers
(`docs/design/results-record.md`, *exists*) and most have `to_frame(view=...)` (*exists*). A chart's numbers come from
the same place the renderer takes them, with units, series roles and transformations named (#23; built in a31:
`result.plot_data(kind)`, read off the figure the plot method returns, mapped figure by figure in `docs/chart-data.md`). A view that does
not exist is a gap to fill, not a reason to parse `summary()`.

**R3. Failures carry a code and details.** Errors stay in the `pymetrix.errors` hierarchy (*exists*:
`SpecificationError`, `ModelError`, `NotFoundError`, `PluginUnavailable`, …). Where a client must act on the
reason, the error gains a stable `code` and a `details` mapping (#22: determinacy counts, the failing equation and
period). Wording can then change freely. A missing diagnostic never reads as success.

**R4. Labels, not positions.** Inputs with labels (periods, draw IDs, series names) are matched by them; inputs
without (plain arrays) are positional and documented as such; a mix is refused rather than guessed. #20 is the first
case (`Paths.from_draws`, fixed on `tempdisagg/pr2-p9-p11`, 9ba6266). Draw IDs, once given, are kept through
selection, reconciliation and export, and a failed draw keeps its ID (#24).

**R5. Inspection never executes.** Reading what a project, a model file or a saved result needs (#21, #30) does
not run its steps, load its data from the network or change its bytes. It reports what is missing by name: a
plugin, a version, a removed call (a31's `growth_at_risk`, replaced by `at_risk` with no compatibility layer, is the
first such case).

**R6. Choices stay explicit.** What is scored, which rounds and which outcome vintage (#26), whether parameters are
frozen on a refresh (#27), how partial years aggregate (#28): each is an argument with today's behaviour as the
default, and the result records the choice in its provenance (*exists*: every result has one).

**R7. The client keeps policy.** Thresholds, colour bands, house styles, spreadsheet templates, which forecast is
official, and institution-specific rules stay in the client. pymetrix supplies the numbers and the evidence
(calibration, coverage, failed-draw counts), not the judgement.

**R8. Replay and tests.** Each addition a client uses is an `@api` call with a schema version, and has a test that
records it in a session, saves and reopens the project, replays it and gets the same numbers, labels and
provenance. Each addition gets reference tests where an outside answer exists, joins the
validation register, and keeps the existing defaults' results unchanged unless the CHANGELOG says otherwise.

**R9. Analytical results are independently reproducible.** Every material calculation keeps enough to reproduce it
outside the application that made it: the input data's vintage and fingerprint, the model specification, the
parameter estimates, external assumptions, expert adjustments, random seeds and shock realisations, package and
extension versions, and solver settings. That is also what lets an institution restore a historical forecast round
after upgrading its software. *Exists:* every result's `Provenance` (`pymetrix.metadata`) holds the data vintages and
a data fingerprint, the specification and method, the seed, the package version, the library backend and its
options, automatic choices as resolved, convergence and optimiser messages, and the rows used; a saved project
records the build that made it. *Gaps:* shock realisations are kept only where a result keeps its draws (#24 makes
them first-class, with draw IDs); expert adjustments and external assumptions are recorded as steps in a session but
not yet as a named part of a result's provenance; plugin versions are in the project but not in each result; solver
settings are complete for estimators, less so for model solutions (#22). A reproduction test for each class of
result: rebuild it from its provenance alone, in a fresh environment, and get the same numbers.

**R10. Economic metadata survives calculations.** Macroeconomic series need more than labels: units (LCU millions,
USD billions), prices (current, constant, chain-linked), measurement (stock, flow, rate, index), timing (period
average, end-period), coverage (central government, general government), valuation (market, nominal, face value)
and status (actual, provisional, estimated, forecast). *Exists:* `Variable` has `units` and `scale`, `prices`
(current, constant, chained, with `base_period`), `measure` (stock, flow, rate, index, ratio, count), `adjustment`
and per-observation `Status` (normal, estimated, provisional, forecast, break, missing, edited). *Gaps:* timing,
coverage and valuation have no fields (only `extra`), and propagation is uneven: the requirement is that
forecasting, reconciliation, aggregation and simulation carry these through, combine them correctly (a stock is not
summed over a year; current and constant prices do not add), and refuse or flag a calculation that mixes them. Adding
the three fields is an additive extension-API change.

**R11. Closure and adjustments are explicit.** Every reconciliation or model solution says which variables were
fixed, which were allowed to adjust, which relationships were binding, which discrepancies remain unresolved, and
whether the solution changed an expert assumption. The client decides which adjustments are permitted; pymetrix
carries them out and reports them. *Exists in part:* `reconcile` and `Constraints` take fixed series, bounds and
weights, and `Paths.check()` (on the disaggregation branch, PRs #16–#18) reports the largest constraint gap. *Gaps:* a per-solution closure report (fixed,
adjusted, binding, residual discrepancy, overridden assumption) in one standard form for reconciliation, model
solutions (#22's plan) and aggregation (#28). This is the main lesson of the owner's four-sector example.

**R12. Long-running calculations support controlled execution.** A client running pymetrix behind a web application
manages progress, cancellation, timeouts, resource limits, partial failures and reproducible retries. The client owns
job scheduling and worker processes; pymetrix provides hooks and diagnostics. *Exists:* `pymetrix.progress`: long
computations call `report(fraction, message)`, which updates a task's progress and raises `Cancelled` when the task
is cancelled; outside a task it costs almost nothing; a cancelled step leaves the session's results as they were.
*Gaps:* the task API is shaped for the desktop app, not documented for a client's own workers; no deadline or
resource budget a computation can check; partial failure (some draws, origins or countries failed) is reported
differently by each result rather than in one form; a retry with the same seed reproduces a run, but only where the
result records its seed (R9).


## The issues, in order

| Order | Issue | What | Depends on | Size | Notes |
|---|---|---|---|---|---|
| done | #20 | `Paths.from_draws` aligns by label | — | small | Fixed on PR #17's branch, which landed: `Paths` is in 0.1.0a31. |
| done | #21 (part) | an a30 project with a removed step gives a clear message | — | small | In 0.1.0a31: the step is kept in the History marked as removed and not run, with what replaces it; the rest of the project runs. |
| done | #26 | `ForecastStore.scores(rounds=, outcomes=, path=)`, `errors()` | — | small | In 0.1.0a31. Not recorded calls (they only read). `backtest(outcomes=)` is left for a later release. |
| done | #23 | audit `to_frame` views against charts; `plot_data` for the gaps | — | medium | In 0.1.0a31: `plot_data` and `PlotData`, mapped chart by chart in `docs/chart-data.md`. |
| 2 | #22 | `model.plan(...)`; standard `solution.convergence`; `ModelError.code/details` | — | medium | Core model engine and pymetrix-macro. |
| done | #21 (rest) | `inspect_project(path)`, `capabilities()` | — | medium | In 0.1.0a31. Not recorded calls. No family declares exchange support yet, so none is reported as supporting it. |
| 2 | #29 | calibration evidence for heat maps and at-risk forecasts | density evaluation (landing) | medium | Built on `feat/issues-27-29-31`: `SurveillanceHeatmap.diagnostics()`, `coverage()`, `AtRisk.calibration()` / `tail_calibration`; `max_age=` leaves stale cells out of the composite. |
| 3 | #27 | nowcast refresh with frozen parameters | — | large | Built on `feat/issues-27-29-31` for factor, bridge and MIDAS models: `nowcast_refresh(update_policy="frozen", fitted=)`, `update(as_of=, refit=)`. A bridge's fill models are not yet frozen. Nothing from IMFNow was used. |
| 3 | #24 | joint innovations with stable draw IDs | `Paths` (on main since 0.1.0a31) | large | |
| 3 | #28 | aggregation with coverage, fiscal years | `Paths` (on main since 0.1.0a31) | medium | Audit `Constraints`, `reconcile_paths` first. |
| 3 | #25 | stochastic DSA over joint paths | #24 | large | pymetrix-fiscal. |
| later | #30 | inspect IRIS and Dynare files without running them | #22 | medium | Raise if a pilot needs legacy QPM models. |
| later | #31 | revision decomposition by grouped reruns | #24 | medium | Core built on `feat/issues-27-29-31` (`decompose_revision`, ordered and Shapley); matched draws by a shared seed until #24's draw IDs exist. |
| later | #32 | reverse stress tests, bounded feedback | #22, #24 | medium | |
| later | #33 | benchmark joint tails and panel pooling | #24, #29 | research | Adopt only if gains survive validation. |

### A second stream: building macroeconomic frameworks

The issues above are what a client needs to consume pymetrix. The owner's four-sector exercise found a second set of
needs, about building a macroeconomic framework itself. These go in a separate design note ([`macro-frameworks.md`](macro-frameworks.md), with [`model-exchange.md`](model-exchange.md)) and a separate development stream, alongside #20–#33:

| Addition | Where | Priority |
|---|---|---|
| Intertemporal reconciliation constraints | pymetrix | P1 |
| Reconciliation adjustment attribution (R11) | pymetrix | P1 |
| Macroeconomic framework specification | pymetrix-macro | P1 |
| Explicit closure and financing gaps (R11) | pymetrix-macro | P1 |
| Forecast rules and expert judgement | pymetrix-macro | P1 |
| Stock-flow consistency validation (R10) | pymetrix-macro | P1 |
| Stochastic macroframework simulation | pymetrix-macro | P2 |

Stochastic debt sustainability (#25) stays in pymetrix-fiscal.

### Three streams, in phases

| Phase | pymetrix for clients | Macroeconomic frameworks | The client application |
|---|---|---|---|
| 1 | a31 compatibility, #23, #26 (and #21, raised by the version decision) | the four-sector reference example | application shell, database adapters |
| 2 | #21, #22, #29 | intertemporal constraints and closure | framework editor, forecast rounds |
| 3 | #24, #27, #28 | conditional framework forecasting | reconciliation interface, spreadsheet reproduction |
| 4 | #25, #31 | joint stochastic simulation | vulnerability and risk module |
| 5 | #30, #32, #33 | advanced policy and stress analysis | AI-assisted institutional workflows |

The client's work can start at once against the current release; the pymetrix streams mature under it.

Order 1 can start after a31 with no dependencies. Order 3's draw-based items wait for the disaggregation PRs
(#16–#18) to land, which the owner has kept out of a31.

## Questions for the owner

1. ~~How will the client call pymetrix?~~ Decided: direct imports through the client's integration layer,
   with a `Session` for recording and replay (see above).
2. ~~Pinning?~~ Decided: exact tested versions for institutional deployments, a supported range during
   development (see "Versions" above).
3. ~~Public or private?~~ Decided (owner, 21 December 2026): pymetrix is a general-purpose public library; the
   client is distributed on its own and may stay private. So pymetrix depends on nothing in it (design notes may name it: owner, 21 December 2026), every
   addition the issues ask for is justified for any user of pymetrix, its tests use pymetrix's own fixtures, not the
   client's, and pymetrix's licence and release cadence are not tied to the client's.
4. ~~Who decides "official"?~~ Decided (owner, 21 December 2026): the client alone decides which forecast is
   official; pymetrix keeps the analytical results and their provenance, and has no notion of "official". This
   confirms R7. `ForecastStore` gets no official flag; the client picks the rounds it scores with `rounds=` (#26).
