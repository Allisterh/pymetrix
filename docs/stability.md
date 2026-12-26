# Stability and versions

pymetrix is a pre-release (0.1.0a*), so its interfaces can still change from one release to the next. This page says
what is kept stable already, what may change, and how to protect a course or a project from changes.

## What is kept stable now

- **Saved projects keep opening.** Each step a project records is versioned, and a later release migrates older
  steps when the project is opened, so a `.pymx` file made with an earlier release rebuilds its results in a later one.
- **Renamed names keep working for a while.** When a function, argument or dialog field is renamed, the old name
  keeps working for at least one release with a `DeprecationWarning` that names the new one, and the
  [changelog](../CHANGELOG.md) entry says what to use instead.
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
  (1.1, 1.2, ...) so a plugin can tell what the installed pymetrix offers.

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
