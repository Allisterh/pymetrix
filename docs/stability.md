# Stability and versions

pymetrix is a pre-release (0.1.0a*), so its interfaces can still change from one release to the next. This page says
what is kept stable already, what may change, and how to protect a course or a project from changes.

## What is kept stable now

- **Saved projects keep opening.** Each step a project records is versioned, and a later release migrates older
  steps when the project is opened, so a `.pymx` file made with an earlier release rebuilds its results in a later one.
- **Renamed names keep working for a while.** When a function, argument or dialog field is renamed, the old name
  keeps working with a `DeprecationWarning` that names the new one, and the [changelog](../CHANGELOG.md)'s Deprecated
  section says what to use instead and which version removes it: the names renamed in 0.1.0a23 go in 0.1.0b1, and
  anything deprecated since stays until 0.2 at least. Projects that use an old name keep opening after it goes.
- **Give options by keyword.** A function takes its leading arguments by position, the data and the specification
  (`date_cycles(data, "gdp")`, `choice_logit(data, "mode", ["cost", "time"])`), and the rest by keyword
  (`date_cycles(data, "gdp", method="bbq")`), so later releases can add options without moving them. Methods alike:
  their data and span (`var.fit(data, span)`), or what they work on (`fit.irf(8)`), then keywords
  (`var.forecast(data, span, dynamic=True)`). Settings classes take their required fields by position
  (`Equation("c ~ y")`, `VAR(["c", "y"], 2)`) and the rest by keyword (`Bootstrap("wild", draws=99)`). Passing one of
  the rest by position still works, with a `DeprecationWarning` naming it; from 0.2 they are keyword-only.
- **Command identifiers are stable.** Each dialog and recorded call has a fixed identifier, and a change to its
  fields comes with a migration, so recorded steps and scripts do not silently change meaning.
- **Defaults do not change silently.** A test guards every default, so a changed default is a deliberate change,
  recorded in the changelog.

## What may still change

- **Names and signatures before 0.1.** The public functions and classes are documented and tested, but their names
  and details may still change before version 1.0. Read the changelog when you upgrade.
- **The newest features.** Each feature carries a maturity tier in [features](features.md): *stable* (its numbers
  are checked against an independent implementation), *beta* or *experimental* (working but thinly checked, and
  likely to change).
- **The extension API** for plugins is versioned. A plugin states the pymetrix it needs, and additions are numbered
  (1.1, 1.2, ...) so a plugin can tell what the installed pymetrix offers. Its supported names
  (`pymetrix.extension.SUPPORTED`) only gain within major 1; its provisional ones (`PROVISIONAL`, a core feature's
  internals for one first-party plugin) may change in a minor version. A plugin declares
  `pymetrix>=<the release it needs>,<0.2`, as `new_plugin` writes it, since 0.2 may break.

## Protecting a course or a project

- **Pin the version.** For a course, a forecast round or a paper, install one release and keep it:
  `pip install "pymetrix==<version>"`, with the version `pip show pymetrix` reports. Everyone then gets the same results and the same interface.
- **The version is in the work.** Each result's provenance records the pymetrix version that made it, and a report's
  provenance appendix prints it, so the version to reinstall or to cite is in the project itself.
- **Upgrade on purpose.** Read the changelog, open the project in the new release, and compare its results with
  the old ones before relying on them.

Which pymetrix and plugin versions each capability needs, and how an older installation fails, is in
[compatibility](compatibility.md).

A fuller policy, with the guarantees that start at 0.1, is part of the [roadmap](roadmap.md).
