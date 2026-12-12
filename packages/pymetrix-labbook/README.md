# pymetrix-labbook

A research lab book for pymetrix, as a plugin: an append-only, hash-chained record of the work, kept inside the
project and checked by replay. It records what a project's history does not keep: steps that were undone,
cancelled, failed or removed, as well as the steps kept. A reviewer can then see the paths not taken, not only the
one reported. The design is in pymetrix's `docs/design/research-audit.md`; this is its first stage.

```bash
pip install --pre "pymetrix[labbook]"           # from PyPI (0.1.0a2; also in pymetrix[all])
pip install -e packages/pymetrix-labbook        # or from a clone of the pymetrix repository
```

Once installed, it records every session (scripts, notebooks, the desktop app and the MCP server) with no set-up.
Each project saved then carries its lab book in `attachments/labbook/labbook.jsonl`.

```bash
pymetrix-labbook verify study.pymx              # check the lab book and replay; exit code 1 if it fails
pymetrix-labbook verify --strict study.pymx     # also exit 2 if the numerical replay was not complete
pymetrix-labbook verify --source us_macrodata.csv study.pymx   # compare a delivered source file with the one imported
pymetrix-labbook show study.pymx                # list its entries
pymetrix-labbook sessions study.pymx            # each session: account label, declared author, environment
pymetrix-labbook handover study.pymx --author "Ana" --note "taking over the endpoint check"
pymetrix-labbook declare-environment study.pymx --lock prep/requirements.txt --python 3.12.14 --note prepare.py
pymetrix-labbook declare-branches study.pymx study-r2.pymx study-k7.pymx
pymetrix-labbook declare-external-step study.pymx "clean the survey" --command "stata -b do prepare.do" \
    --input survey-raw.csv --output survey.csv  # a preparation step run outside PyMetrix
pymetrix-labbook submission deposit/study.pymx --dry-run   # what an export would write, writing nothing
pymetrix-labbook review-bundle study.pymx       # one zip a referee checks offline (see "A review bundle")
pymetrix-labbook verify-submission deposit/     # check a publication deposit (see "Verify submission")
pymetrix-labbook compare-submissions original/ revised.zip   # compare two deposits (see "Comparing two submissions")
```

```python
from pymetrix_labbook import verify

result = verify("study.pymx")    # result.headline, result.ok, result.complete, result.manifest, result.inputs
print(result)
```

## The project brief, notes and objectives

Before the work, record what it sets out to do. Steps run inside `objective(...)` are linked to what they address:

```python
from pymetrix_labbook import brief, note, objective

brief(session, "Consumption and income", "How much of a rise in income is consumed?",
      objectives={"O1": "Estimate the marginal propensity to consume"},
      hypotheses={"H1": {"statement": "The MPC is below one", "supports": "a coefficient on y under 1"}},
      primary_outcomes=["the coefficient on y"], data={"sources": "national accounts, 2024 vintage"})
with objective("O1", "H1"):
    session.run(FitEquation("c ~ y", name="fit"))
note(session, "Kept the full sample: no breaks found", about="O1")
```

- **Amendments, never edits:** calling `brief` again restates the brief with a `reason`; both stay in the chain.
- **No brief:** `skip_brief(session, reason)` records that there is none, and why.
- **A private brief:** `commit_brief(session, "brief.json", ...)` writes the brief, with a random salt, to a file you
  keep private, and puts only its hash in the lab book. Register the hash with a time-stamping service (OSF, an RFC
  3161 authority) to prove when it was written. At publication, `reveal_brief(session, "brief.json")` discloses it;
  `verify` checks it matches the commitment and counts it as written when committed. In the app: the brief form's
  "Keep it private" box, and **Reveal…**.
- **In the app:** the Lab book panel (View → Lab book) shows the brief, or a prompt to write one; **Brief…**,
  **Skip…** and **Note…** write the entries; ticking an objective links the steps run while it is ticked; the
  brief's checks and the latest entries update as you work. **Verify workfile** runs `verify` on the project as last
  saved, **Verify submission…** runs `verify_submission` on a deposit's folder, and **Preview submission…** lists
  what an export into a deposit folder would write (`preview_submission`), writing nothing; each shows the report the
  command line prints, with Copy. **Review bundle…** writes a review bundle (see "A review bundle").
- **What `verify` adds:** a brief written after the work began, objectives with no analysis, analyses linked to no
  objective (exploratory, labelled as such), and hypotheses added only after results on them existed.

## The pre-registered analysis plan

For confirmatory work, lock the exact specifications before reading the data:

```python
from pymetrix_labbook import lock_plan

lock_plan(session, [FitEquation("c ~ y", name="fit")], data=["data"], sample="1990Q1-2019Q4", hypotheses=["H1"])
```

Each later step is labelled **planned** (its code matches a specification, whatever its result is called) or
**exploratory**. Changing a locked plan needs a reason. `verify` reports the deviations: planned data read before
the plan was locked, planned specifications not run, exploratory steps since, and each change with the work done
before it. In the app: **Plan…** in the Lab book panel, which offers the session's steps to copy into the plan.

## What was tried

Every fit of an outcome counts, kept, undone or failed: the lab book says how many specifications were tried.

```python
from pymetrix_labbook import specification_curve, tried

tried(session, "fit")    # 'fit is 1 of 23 specifications fitted for c (31 fits, lab book entries 2-58)'
specification_curve(session, "c", "y", highlight="fit").savefig("curve.png")
```

`verify` lists the count for each outcome. In the app, the panel's checks show the counts and the line for the
selected result, and **Specification curve…** draws the specification curve.

In an exported report, tick **Plugins' notes** (Export report, Advanced; `ExportReport(..., plugin_notes=True)`):
a "What was tried" section gives this line for each result. The line comes from the session's record, so the
report's recorded script does not write it again.

## Auditing with an AI assistant

`pymetrix-labbook audit study.pymx` serves read-only tools over the project's lab book to an assistant (Claude
Desktop, VS Code and other MCP clients), for a reviewer, journal or funder:

```json
{"mcpServers": {"audit": {"command": "pymetrix-labbook", "args": ["audit", "C:/review/study.pymx"]}}}
```

The tools: `summary`, `entries` (by kind, outcome or range), `brief`, `deviations` (against the brief and plan),
`specifications` (each fit of an outcome), `verify_report`, `verify_submission` (the deposit beside the
project, against its `SUBMISSION.json`) and `compare_submission` (that deposit against another). They read the project file and never write it. The
assistant is told to cite entries, to flag patterns for a person to judge, and never to give a verdict. It is
separate from the researcher's own assistant, so the auditor is independent of the audited. Needs
`pip install "pymetrix-labbook[audit]"`.

## Verify submission

A publication deposit is more than the workfile: a manuscript, tables (CSV), figures (PNG) and a figure's point
index sit beside it, and `verify` checks none of them. A **submission inventory**, `SUBMISSION.json` in the
deposit folder, ties each of them to the workfile:

- the workfile, by its SHA-256 and its Lab Book head;
- each publication file: its path (relative to the deposit folder), kind (`table`, `figure`, `points`, `report`,
  `file`), label ("Table 1", "Figure 1"), SHA-256, and the results and lab-book entries it comes from;
- each file's archive scope: the workfile digest and Lab Book head it cites, and a citation for each fit entry it
  uses, with the result's name, the entry's number **and hash**, and the terms (coefficients) used. Two coauthor
  forks can each have an entry 8 named `headline`; the hashes tell them apart, and an item citing another workfile,
  or an entry hash this workfile does not have, is reported: "Table 1 cites another workfile.";
- the numbers behind each file, each tied to a result: by term, a coefficient (`coef`), its standard error (`se`),
  t statistic (`t`), p-value (`p`) or 95% confidence interval (`ci_low`, `ci_high`), as the fit's coefficient table
  gives them; or for the fit, N (`nobs`) and the statistics of its summary (`r2`, `r2_adj`, `se_regression`, `ssr`,
  `loglike`, `aic`, `bic`, `hq`, `df_resid`, `durbin_watson`); with the cell it sits in when read from a CSV. A figure's numbers are its points, read from its
  point index, so they are checked whatever fonts drew the PNG.

Exports made in pymetrix are inventoried automatically; files made by your own renderer are declared:

```bash
pymetrix-labbook submission deposit/study.pymx --stage revised       # writes deposit/SUBMISSION.json, runs the exports into deposit/
pymetrix-labbook declare deposit results/main-table.csv --label "Table 1"
pymetrix-labbook declare deposit results/curve.png --label "Figure 1" --points results/curve-points.csv --term "unemp[-1]"
pymetrix-labbook verify-submission deposit/ --strict
```

```python
from pymetrix_labbook import declare_output, export_submission, verify_submission

export_submission("deposit/study.pymx", stage="revised")     # the inventory, with the workfile's exports run into deposit/
declare_output("deposit", "results/main-table.csv", label="Table 1")
declare_output("deposit", "results/curve.png", label="Figure 1", points="results/curve-points.csv", term="unemp[-1]")
result = verify_submission("deposit")   # result.headline, .replay, .numbers, .files, .outputs, .ok, .complete
```

- **Exports** (`figure_of(fit).save("results/fit.png")`, reports) are held when a project opens. `submission`
  runs each into the deposit folder and inventories it with the results it reads and their numbers.
- **A CSV** (a table, a point index) gives its numbers from its columns: the result from `model` (or `result`,
  `name`), the lab-book entry from `labbook_entry` (default: the result's current entry), the term from `term` (or
  `--term`), and the numbers from `coefficient`/`coef`/`estimate`, `se`/`hac_se`/`std_err`, `t_stat`/`statistic`,
  `p_value`/`pvalue`, `ci_low`/`ci_lower`, `ci_high`/`ci_upper`, `n`/`nobs`, `r2`/`r_squared`, `adj_r2`/`r2_adj`,
  `aic`, `bic`, `hq`, `loglike`/`llf`, `ssr`, `se_regression`, `df_resid` and `durbin_watson`/`dw`. Columns named
  `t` or `p` alone are not read (in a point index they may be a time or a price): map them with `--column t=t`.
  `--column COLUMN=QUANTITY` (`columns=`) and `--result-column`, `--entry-column`, `--term-column` read others.
- **A figure** names its point index (`--points`), a CSV with a row for each point and its source fit; the point
  index is inventoried too, as "Figure 1 point index".
- `--stage` names the submission in messages ("revised": "... does not match the revised submission").
- **Preview first.** `pymetrix-labbook submission ... --dry-run` (`preview_submission(project)`, or
  `export_submission(..., dry_run=True)`, which returns the same preview) writes nothing: the exports run into a
  scratch folder. It lists each file the export would write, with its size, whether it is new or replaces a file, and
  the citations and terms it carries, and warns of what to look at first: files in the deposit that no inventory lists
  (undeclared outputs), files an existing inventory lists that are missing, an inventory the export would refuse to
  replace (or, with `--force`, the outputs declared by hand that replacing it drops), exports that failed or carry no
  numbers, and, in the app, the session's unsaved changes (the deposit is made from the workfile as last saved). A
  declared external step's files are noted as data, not as undeclared outputs.

```text
Preview of the submission (revised) in deposit: nothing has been written

Would write:
  - SUBMISSION.json (6,009 bytes): the inventory, workfile study.pymx (SHA-256 451677be1838bf91, Lab Book head 4b72b10435fd92b9, 6 entries), 1 publication file(s)
  - results/fit.png (32,860 bytes, new): Figure 1, figure, pymetrix export · 23 number(s)
      cites fit · entry 3 · hash ad933e68a3aad67c · terms const, y

Kept as it is:
  - study.pymx (the workfile, 12,306 bytes)

Warnings:
  - results/old-table.csv is in the deposit but no inventory lists it: declare it (declare_output, pymetrix-labbook declare) or move it out
```

`verify-submission` never writes into the deposit. It reports three statuses apart:

| Status | Values | What it checks |
|---|---|---|
| Workfile replay | verified, incomplete, not verified, not the inventoried workfile, missing | `verify` of the workfile, which must be the one inventoried (SHA-256 and Lab Book head). |
| Numerical output | match, differ, incomplete, none recorded, not checked | Each number recomputed from the replayed result, within a tolerance (relative 1e-6; N exactly). A fit no longer in the project (undone, replaced), or any fit with `--no-replay`, is compared with the estimates the lab book recorded when it was made: coefficients, standard errors, N and the t statistics they give; its p-values, intervals and statistics are then listed as not checked. A number read from a CSV is also compared with the file's cell. |
| Publication files | match, differ, missing, no inventory | Each file's SHA-256 against the inventory. A pymetrix export whose bytes differ is run again into a scratch folder: a file the workfile makes again byte for byte "matches rerun". |

The headline says what does not match, by label:

| Headline | Case |
|---|---|
| Workfile verified. All 3 publication files and their numbers match the revised submission. | Everything matches. |
| Workfile verified. Figure 1 does not match the revised submission. | A file's bytes match neither the inventory nor a rerun; the details name its path (`results/curve.png`). |
| Workfile verified. The numbers in Table 1 do not replay from the workfile. | The file is the one inventoried, but its numbers differ from the replay. |
| Workfile verified. Figure 1 is missing from the revised submission. | A file the inventory lists is not in the deposit. |
| Workfile verified. No submission inventory: the publication files are not checked. | No `SUBMISSION.json`. |
| Workfile is not the one inventoried. … / Workfile NOT verified. … | The workfile was replaced, or does not verify. |

`verify-submission` exits 0 when all three match, 1 when anything does not (or there is no inventory), and with
`--strict` 2 when nothing failed but something was not checked: the workfile's own strict problems (the replay not
complete), or numbers that could not be recomputed. Each publication file that is missing, differs or whose
numbers do not replay is also listed in the workfile's `Verification.publication` and `strict_problems`.

## What `verify` checks

1. **The chain:** each entry holds the hash of the one before it, so a changed, removed, inserted or reordered
   entry is found, and named.
2. **Coverage:** pymetrix's save log records which recording plugins were active at each save. A save made
   without the lab book, after it began, shows as a gap.
3. **The steps:** the project's steps are those the lab book recorded at its last save, so a project changed
   outside pymetrix, or given another project's lab book, is found.
4. **The replay:** the project is opened, which runs its steps again. Each current result is compared with the
   fingerprints recorded when it was made.
5. **The inputs:** which input the replay used for each dataset read from outside the project, and, separately,
   whether a delivered source file is the one imported.

Beside the checks, as context that never fails a verification, the report gives the **environment** status and the
**scope** (see "Environments, authors and handovers"):

```text
Chain, save coverage and project replay verified
3 results replayed
Environment: Environment differs: numpy 2.5.5 → 2.6.0rc1 (session 3f2a9c1e07b4, entry 8); pymetrix and the recorder unchanged (context, not a failure)
Scope: This workfile only · 2 fits recorded in this workfile
```

### The headline

The second line of the report says how far the checks went:

| Headline | What it means |
|---|---|
| Chain and save coverage verified · project replay not run | `--no-replay` (and the audit tools' `verify_report` by default): the steps and results were not checked. |
| Chain, save coverage and project replay verified | Every current result the lab book fingerprinted was replayed and matched. |
| Verified from prepared input · raw preparation outside this workfile | As above, but the first input is a file a declared external step produced, or a note or the brief says was prepared beforehand. The report names it and its SHA-256: the estimation is verified, a run from the raw data is not. |
| Record verified · numerical replay blocked by unavailable source | A file the project refers to (`embed=False`) was not read, or is missing: the report says "0 results replayed" and names the results that depend on it. |
| Record verified · project replay incomplete | Some steps were not run: typed code not trusted, or a plugin missing. |
| NOT VERIFIED: n error(s). | The chain is broken, the steps or a result differ, or the replay was refused because a referenced file changed. |

The next line counts the results replayed ("9 results replayed · 4 object(s) not checked").

### The replay manifest

With a replay, the report lists each object with the criteria compared for it:
- **Data values**, for a dataset;
- **Fit coefficients**, **Covariance or standard errors**, and **Actual sample** (the rows used, with N), for a
  fit: the same coefficients with other standard errors, or from another sample, do not match;
- **Publication outputs** (charts, tables, exports): listed as not checked, since they have no fingerprint.

Objects the replay did not compare are listed one by one, with the reason: steps not run (untrusted code, a
missing plugin, an unavailable source), exports (never run on opening), objects with no fingerprint (charts,
workbooks, diagnostics), and fits the lab book keeps that are no longer in the project, such as a fit recorded and
then undone. In Python, `result.manifest` holds the same, one `Artifact` per object.

Lab books written by pymetrix-labbook 0.1.0a1 recorded a fit's coefficients only. Their fits are compared on the
coefficients, and the other criteria show "older fingerprint: coefficients only", not a mismatch.

### The replay input and the delivered source

The report always says what each dataset was replayed from:
- **Replayed from embedded snapshot · delivered source not checked**: the copy of the data kept in the project, as
  by default. Without your approval, the file it was imported from is not read.
- **Replayed from embedded snapshot · delivered source matches / differs / unavailable**: with `--source FILE`
  (`verify(path, sources=[...])`, matched by file name, or `--source NAME=FILE` for one dataset), or with `--trust`,
  which approves reading the file at its recorded path (or beside the project), the file's SHA-256 is compared with
  the raw SHA-256 recorded when it was imported. A file that differs is a warning: the replay still used the
  embedded snapshot. Notices pymetrix gives while opening, such as "Using the saved copy: the source file has
  changed since import", are kept among the warnings.
- **Replayed from referenced file**: a dataset kept as a reference (`embed=False`) is read from its file, which
  pymetrix checks against the fingerprint saved with the project; a changed file refuses the replay.

### Strict mode, for editorial automation

`--strict` (or `result.complete` in Python) exits 2 when there is no error but the numerical replay was not
complete: not run, blocked by an unavailable source or incomplete, or a supplied or approved source differs or is
unavailable. Objects with no fingerprint and alternatives no longer in the project are listed, not counted against
it. The audit tools' `verify_report(strict=True)` says the same.

It lists what it cannot check, rather than passing over it:
- work done before the lab book was installed;
- typed code not run because it is not trusted;
- steps whose plugin is missing;
- results not computed because their source is unavailable;
- anything done to the data before the first recorded input.

## What an entry holds

The time, the event and the code of each step, and who acted: the person at the machine (their login, through the
app or Python) or an AI agent (the MCP client, as it names itself, through pymetrix's MCP server). For each step, also:
- the names and versions it read;
- for what it wrote: the type, a fingerprint and the number of observations.

Who acted is hashed with the rest of the entry, so it cannot be changed afterwards. `verify` counts each actor's
steps, and `show` lists them beside each entry.

Who acted is self-reported: it is what each interface says, not proof of identity. A Python script or notebook
that declares no actor is shown as **Python script · local account geoff · actor role unspecified**: the login
Python reports, with no claim that a person or an agent ran it. An agent, or a person, running a script can say
so for the steps inside a block:

```python
from pymetrix.commands.events import Actor, acting

with acting(session, Actor("agent", "my-research-agent", "python")):
    session.run(FitEquation("c ~ y", name="fit"))     # recorded as "agent my-research-agent (python)"
```

For a fitted model, also its outcome, sample and estimated coefficients with their standard errors. Entries hold
no data values, so a lab book can go to a reviewer without the data.

## Environments, authors and handovers

Each time a project is opened or saved, the lab book records the session's environment in that entry:

```json
"session": "3f2a9c1e07b4",
"environment": {"python": "3.12.14", "implementation": "CPython", "platform": "Linux-6.8.0-x86_64-with-glibc2.41",
                "machine": "x86_64",
                "packages": {"numpy": "2.5.5", "pandas": "3.1.2", "scipy": "1.17.0", "statsmodels": "0.15.0",
                             "pymetrix": "0.1.0a26", "pymetrix-labbook": "0.1.0a2"},
                "lock": {"sha256": "9c1e…", "distributions": 55},
                "distributions": ["certifi==2026.10.5", "…", "numpy==2.5.5", "…"]}
```

`packages` holds the numerical stack, pymetrix, the recorder and the installed pymetrix plugins. `lock.sha256` is a
lock digest: the SHA-256 of every installed distribution as `name==version`, sorted. The list itself is kept the
first time its digest appears in the lab book, so a later difference can be named
(`PYMETRIX_LABBOOK_DISTRIBUTIONS=0` keeps the digest only). No host name or file path is recorded. `session` links the
`opened` and `saved` entries of one session with the account label and interface each entry has (`by`).

`verify` reports one of three environment statuses beside the replay:

| Status | What it means |
|---|---|
| Same recorded environment | Every recorded session, and the environment replaying it, had the same versions. |
| Environment differs | It names what changed and where: "numpy 2.5.5 → 2.6.0rc1 (session …, entry 8); pymetrix and the recorder unchanged", between two authors' sessions or in this replay. |
| Original environment unspecified | The lab book was written before environments were recorded. |

A difference is context, never an error or a warning: compare the results to see whether it mattered.
`result.environment`, `result.environment_changes` and `result.sessions` hold the same in Python.

**An environment outside PyMetrix.** A preparation script run elsewhere can be declared, with its lock file:

```python
from pymetrix_labbook import declare_environment

declare_environment(session, "preparation", lock="prep/requirements.txt", python="3.12.14", note="prepare.py")
```

The entry keeps the lock file's name and SHA-256 and its `name==version` lines; `verify` lists it under its session
as declared. At a command line, `pymetrix-labbook declare-environment study.pymx --lock prep/requirements.txt
--python 3.12.14 --package numpy==2.5.5 --note prepare.py` (`--stage`, default `preparation`) records it and saves
the project in place.

**Preparation outside PyMetrix.** A step run elsewhere (a Stata do-file, an R script, an edit by hand in a
spreadsheet) can be declared with the files it read and wrote:

```python
from pymetrix_labbook import declare_external_step

declare_external_step(session, "clean the survey", command="stata -b do prepare.do",
                      inputs=["raw/survey-raw.csv"], outputs=["survey.csv"], note="dropped duplicate rows")
```

The `external_step` entry keeps each file's name (not its folder), SHA-256 and size, and the command as declared,
each absolute path in it reduced to its file name. `verify` lists the step under its session, and checks each output
present beside the workfile (or given with `--source FILE`, by name) against the SHA-256 declared:

```text
Prepared input matches declared step: survey.csv (SHA-256 33de3382aeefa50e…, external step clean the survey, entry 1)
Prepared input differs from declared step: survey.csv (SHA-256 7d1f0c2a9e4b5a61…; declared 33de3382aeefa50e…, external step clean the survey, entry 1)
Prepared input not checked: survey.csv is not present (declared SHA-256 33de3382aeefa50e…, external step clean the survey, entry 1)
```

An output that differs is a warning, and not complete for `--strict`; one not present is only "not checked". When the
first input imported is a declared step's output, the headline reads "Verified from prepared input" and the report
names the step. Like every declaration, the step is self-reported: the lab book proves the files' bytes, not what
ran. At a command line, `pymetrix-labbook declare-external-step study.pymx NAME --command ... --input FILE --output
FILE` (repeat `--input` and `--output`; with `--note`, `--author` and `--trust`) records it and saves the project in
place.

**Who did the work.** Each entry's `by` is the account label pymetrix reports (the login name), shown as "local
account qa-shared", or an AI agent's MCP client. To say who you are on a shared account, declare it:

```python
from pymetrix_labbook import declare_author, open_project

session = open_project("study.pymx", author="Ana")   # or: PYMETRIX_LABBOOK_AUTHOR=Ana
declare_author(session, "Ana")                        # or after opening: an "author" entry
```

The `opened` entry keeps the account label it was opened under and records the declared author; the entries after it
are by "declared author Ana (self-reported)". A declared name, like every label here, is not proof of identity.

**A handover.** Opening a project records an `opened` entry in memory only: it is kept when the project is saved, so
a project opened and closed without saving leaves no trace. To record that you took over the work, acknowledge it
(`acknowledge_handover(session, note=...)`, then save, or `pymetrix-labbook handover study.pymx --note ...`, which
saves in place): a `handover` entry naming the save it acknowledges (its entry, hash, session and who saved it).
Nothing is recorded unless you ask.

**Scope.** A verification covers one workfile: the report says "This workfile only" and counts the fits recorded in
it ("2 fits recorded in this workfile"). If coauthors work on copies, name them with
`declare_branches(session, ["study-r2.pymx", "study-k7.pymx"])` (or `pymetrix-labbook declare-branches study.pymx
study-r2.pymx study-k7.pymx`, which saves in place), and `verify` compares each one present beside the
project with it, and lists the rest as missing:

```
Scope: This workfile only · 1 fit recorded in this workfile · declared branches: study-k7.pymx: different sample
(2000Q1, 2000Q2 dropped), different results (1 shared fit; 1 only there); study-r2.pymx: same sample, identical
results (1 shared fit); missing study-gone.pymx
```

Each verdict is `compare_runs` on the fits both workfiles have, worded as its summary, with the fits in only one
counted ("1 only here", "1 only there"). With the replay, the branch is opened too, which runs its steps in memory;
without it (`--no-replay`), both are compared from their lab books' records ("from the lab book records"), as is a
branch that cannot be replayed (the verdict says why). A branch is only read, never written. A file that is not a
workfile with a lab book is "not compared (why)". The comparison is context: it never fails the verification.

## Comparing two runs

`compare_runs(a, b, tolerance=1e-8)` compares two projects (replayed by opening them), sessions or `Run` records,
keeping the criteria apart: the internal fingerprints, the exact sample membership, the coefficients and their
uncertainty, the bytes of the files read, which stages ran, and the environment.

```python
from pymetrix_labbook import Run, compare_runs
from pymetrix_labbook.compare import run_of

compare_runs(run_of(original, "exact"), run_of(rounded, "precision")).summary
# 'same sample, numerically equivalent results, different input bytes'
compare_runs(original, later_start).summary
# 'different sample (1960Q2 dropped), different results, same input bytes'
compare_runs(original, Run("numpy-only", stages={"preparation": "blocked: Pandas missing"})).summary
# 'Preparation blocked: Pandas missing; estimation from raw did not run'
compare_runs(run_of(original, "author"), run_of("study.pymx", "editor")).summary
# 'same sample, identical results, same input bytes; editor replayed from the archived design'
```

`run_of(..., stages={"preparation": error})` words an exception as the stage's reason (`blocked_reason`:
`ModuleNotFoundError` for pandas is "Pandas missing").

## Comparing two submissions

`compare_submissions(a, b, tolerance=1e-8)`, or `pymetrix-labbook compare-submissions A B`, compares two publication
deposits: an original and a revised submission, or two coauthors' forks. Each is a deposit folder, its
`SUBMISSION.json`, or a zip archive of the deposit (unpacked into a scratch folder, checked as pymetrix checks the
archives it opens, and removed afterwards). It keeps apart:

| Criterion | What it reports |
|---|---|
| Fits | the fits in only one workfile |
| Citations | by publication file (its label) and result: a result cited in only one, or with other terms |
| Shared fits | sample membership ("2000Q1, 2000Q2 dropped (N 100 → 98)"); coefficients and standard errors, each beyond the absolute tolerance listed and counted; the fingerprint scheme, when one lab book recorded coefficients only (scheme 1) |
| Publication files | each file's bytes by SHA-256, by label (a file moved to another path is still matched by its label) |
| Environment | what differs between the environments the workfiles were last saved in: context, never a failure |
| Workfile replay | each deposit's own `verify_submission` status: verified, incomplete, not verified, ... |

The fits are the replayed results when both workfiles replay, else (`replay=False`, `--no-replay`) the estimates the
lab books recorded (8 significant digits). The headline puts it in one line:

```
Same fits and numbers; Figure 1 bytes differ
Revised submission adds 1 fit; sample changed in classic; 2 coefficients changed beyond tolerance; 4 standard errors changed beyond tolerance; Table 1 bytes differ; citations differ in Table 1
Same fits and numbers; same publication files
```

A deposit is named by its stage ("revised submission") when its inventory has one, else by its folder or archive.

```bash
pymetrix-labbook compare-submissions original/ revised/ --tolerance 1e-6 --strict
```

It exits 0; with `--strict`, 1 when a shared fit's sample, terms, coefficients or standard errors differ beyond the
tolerance (`SubmissionComparison.numerical_differences`). Fits added or dropped, citations and file bytes are
reported, and are in the headline, but are not numerical differences. Nothing is written into either deposit, and
exports are not run again.

## A review bundle

`export_review_bundle(project, path)`, or `pymetrix-labbook review-bundle study.pymx [-o FILE_OR_FOLDER]`, writes one
zip (`study-review.zip` beside the workfile by default) that a referee or reviewer can check offline:

- the workfile, as it is, and `labbook.jsonl`, its lab book as the workfile keeps it;
- when the workfile has a deposit (`--deposit`, or its own folder when the `SUBMISSION.json` there names it), the
  inventory and each publication file it lists, at the paths it names, so `verify-submission .` runs in the unpacked
  bundle;
- `REVIEW.md`: the verification headline and how far it went, the sessions with their account labels, declared
  authors and environments, each current fit with its recorded estimates and what the replay compared, what was
  tried, the declared branches and their verdicts, the external preparation steps and their checks, the deposit's
  files with their statuses and citations, the bundle's files with their SHA-256, and **How to check this**: the exact
  `pymetrix-labbook verify`, `verify --strict`, `verify-submission`, `sessions` and `show` commands to run;
- `REVIEW.html`: the same report as a web page, for a reviewer who would rather not read Markdown. It is one
  self-contained file, its style inline, with no script and no link to anything outside it, so it opens offline in
  any browser.

```text
# Review bundle: study.pymx
## Verification
**Workfile verified. The publication file and its numbers match the revised submission.**
- Workfile: `study.pymx`, SHA-256 `451677be…`
- Workfile check: Verified from prepared input · raw preparation outside this workfile
…
## How to check this
pymetrix-labbook verify study.pymx
pymetrix-labbook verify-submission . --strict
```

The bundle is deterministic: its entries are sorted and each has the same fixed time and permissions, so the same
inputs give the same bytes. It records no personal path or host name of its own: files are named relative to the
bundle, and `REVIEW.md` (and `REVIEW.html`, made from its text) takes out the workfile's folder, writes the home
folder as `~` and the host name as `<host>`. The bundle's file table gives each file's SHA-256, and lists
`REVIEW.html` without one: the report cannot hold its own digest.
The workfile and its lab book are included as they are, since their entries are hash-chained: when the lab book
quotes the folders the work was done in (a file read by its full path, where the project was saved), the bundle says
so (`ReviewBundle.warnings`, and a note in `REVIEW.md`) without naming them. Declared branches and the prepared files
of external steps are not included. The bundle is written whether the checks pass or not; the command exits 1 when
the workfile (or its deposit) does not verify.

In the app, the Lab book panel's **Review bundle…** writes the same bundle from the saved workfile: it asks where to
save (`study-review.zip` beside the workfile by default), then reports the headline, the exit status the command
would give (0 verified, 1 not), the warnings and the files, with Copy. Like **Verify workfile**, it bundles the
project as last saved, and says so when the session has unsaved changes.

## Limits

The lab book proves what happened while it was installed, not that nothing happened elsewhere. Work done outside
pymetrix, or before installing it, leaves no entries. The save log makes gaps visible, but cannot fill them.
External time-stamping and signed data releases, which narrow this, are later stages of the design.

License: BSD-3-Clause.
