# A one-step installer for Windows

> **Status (22 December 2026).** Built, and shipping with 0.1.0a31: `pymetrix-setup-<version>.exe`, attached to each release
> (`installer/windows/`; see [installing pymetrix](../install.md)). Not yet signed. The note below is the proposal as written on
> 6 December 2026.

Design note, 6 December 2026 · follows [known gaps](../known-gaps.md) ("A one-step installer for locked-down Windows
machines is not started") · builds on the `release` workflow (`.github/workflows/release.yml`) and its `github-release` job, which
attaches each release's files to its GitHub release (added in GeoffHeenan/pymetrix#5)

## Why

Today every route into PyMetrix starts with Python and a command line: a virtual environment, then
`pip install --pre "pymetrix[all]"` ([installing pymetrix](../install.md)). That suits people who write Python. It
does not suit the users PyMetrix most wants to reach in policy institutions: economists who use EViews today, have
never installed Python, and work on Windows machines where

- they have no administrator rights;
- PyPI (and often GitHub) is blocked or behind a proxy that `pip` cannot get through;
- software comes from IT, by an MSI pushed with Intune or Configuration Manager, and unsigned programs are blocked or
  warned about.

The policy-track demo (Lab 3, the forecast round) is aimed at exactly these reviewers
([roadmap](../roadmap.md), Open Decisions 1). A reviewer who cannot install the app cannot review it.

## Goals

1. **One download, no command line.** Double-click, accept, and PyMetrix is in the Start menu.
2. **No internet needed to install or run.** Everything the app needs is in the download.
3. **Fits locked-down machines.** No administrator rights for an individual install, and an MSI that IT can deploy.
4. **Signed,** so Windows and IT tools see a known publisher.
5. **The same PyMetrix.** The app, scripts, the Code window, plugins, projects and the MCP server behave as in a `pip`
   install. An installed PyMetrix is not a cut-down edition.
6. **Built by CI from the release,** so the installer and PyPI hold the same version, and nothing is built by hand.

## Not goals

- **Not a Python distribution for other work.** The Python inside is PyMetrix's own; it is not put on the PATH and
  does not replace anyone's Python.
- **No macOS or Linux installer** in this note. `pip` serves them, and a macOS app bundle can follow the same design
  later.
- **No automatic updates** (see D4).
- **Not every optional extra.** Java and TRAMO-SEATS, numba (`[fast]`, `pymetrix-ha`), JAX and the boosted-tree
  libraries stay out; they install afterwards as now.

## What the installer must keep working

These follow from the design, and rule out some ways of packaging:

- **Plugins are found by entry points and installed with `pip`.** **Help → Plugins** gives the `pip` command for the
  Python the app runs (`sys.executable`), and a plugin installed later must be found at the next start
  (`pymetrix.plugins`).
- **Typed code is ordinary Python.** The Code and Immediate windows, typed code in projects, and scripts import any
  installed library, not only those PyMetrix itself uses.
- **Commands are real commands.** `pymetrix-mcp` (for an outside AI assistant), `pymetrix-exercises` and
  `pymetrix-nowcast` are console programs that must run from the installed Python.
- **User data stays in `~/.pymetrix`** (or `PYMETRIX_HOME`): trusted projects, plugin choices, the connector cache.
  Uninstalling or upgrading leaves it alone.
- **The launcher shows its opening screen first** (`pymetrix_app.main`), then loads PyMetrix.

## Options

**A. A frozen application (PyInstaller, Nuitka or similar).** One folder or file with Python and the code inside.
*Rejected:* a frozen app has no `pip` and a fixed set of modules. Plugins installed later, typed code importing a
library PyMetrix does not use, and the console commands all break or need special cases. Entry-point discovery and
data files need hooks for every package that has them (PySide6, statsmodels, pyarrow, matplotlib). It would be a
second, different PyMetrix to test.

**B. A private, relocatable Python with PyMetrix installed in it (recommended).** The installer carries a complete,
standalone CPython for Windows and a `site-packages` already filled with PyMetrix, `[all]` and their dependencies.
It is an ordinary Python, so `pip`, entry points, the Code window and the commands work as they do everywhere else.
The Python Software Foundation's "embeddable package" for Windows lacks `pip` and `venv` and needs workarounds; a
standalone build made for this purpose (such as the python-build-standalone builds that `uv` uses) is the likely
choice, to be confirmed in stage 1.

**C. A small bootstrapper that installs from PyPI on first run.** *Rejected:* it needs PyPI, which is what
locked-down machines lack.

## Design (option B)

### Contents

- CPython 3.13 for 64-bit Windows (D6), with `pip`.
- `pymetrix[all]` at the release's version, from the release's own wheel (the file the `release` workflow builds), and
  every dependency at a version fixed by a lock file (below).
- Start-menu shortcuts, the icon (`src/pymetrix_app/icons/pymetrix.ico`), the licence and third-party notices.
- Optionally the Census Bureau's `x13as` (D3).

### Where it goes

| | Per user (D1) | Per machine (D1) |
| --- | --- | --- |
| Installed by | the user, no administrator rights | IT, or a user with administrator rights |
| Folder | `%LOCALAPPDATA%\Programs\PyMetrix\<version>` | `%ProgramFiles%\PyMetrix\<version>` |
| Plugins installed later | into the same Python | into the user's own site-packages (`pip install --user`), which that Python reads; **Help → Plugins** gives that command |
| Blocked by application allow-listing? | can be: rules often block programs in user-writable folders | no: the usual default rules allow Program Files |

Each version gets its own folder, so a new version installs beside the last and the old one can be removed after.
Nothing is written to the system PATH; nothing goes into the registry except the uninstall entry, the shortcuts and
the file associations.

### Shortcuts and files

- **Start menu:** PyMetrix (the app), and "PyMetrix command prompt", which opens a prompt with the private Python
  first on the PATH, for `pymetrix-mcp`, `pip` and scripts.
- **File associations:** `.pymx` (projects) opens in the app. `.pymxr` (a saved result) can follow.
- The shortcuts run the launcher with the private Python's `pythonw.exe`, as `pymetrix-gui --shortcut` does today.

### Plugins after installing

The plugins in `[all]` are installed already. Others (`pymetrix-r`, `-fiscal`, `-ha`, `-timeseriesdesk` until they are in
`[all]`) install as now, with **Help → Plugins** giving the command for the private Python. With no PyPI, a plugin's
wheel downloaded elsewhere installs from the file. This needs no change to `pymetrix.plugins`, except that a
per-machine install needs the `--user` form of the command.

### Updating and removing

- **Updating** is installing the new version's installer. It installs beside the last, moves the shortcuts and file
  associations to itself, and offers to remove the older version. Plugins installed into the old Python's
  `site-packages` must be installed again; per-user `--user` plugins carry over. The installer lists the old version's
  extra plugins and offers the `pip` command (or does it, with the user's yes).
- **Removing** deletes the version's folder, shortcuts and associations, never `~/.pymetrix`.

### What is left out, and size

Java and TRAMO-SEATS, `pymetrix-ha` (numba), `[fast]`, `[jax]` and the boosted-tree extras are left out, as in
`[all]` today. With `[all]`, a `pip` install takes about 1.3 GB on disk, mostly PySide6
([installing pymetrix](../install.md)); the installer is compressed and should be well under that. Stage 1 measures it
(D5 decides whether a smaller download without the app is worth offering).

## Build and release

A new job in the `release` workflow, for the package `pymetrix` only, after the PyPI upload:

1. **On `windows-latest`:** unpack the standalone CPython; install the release's wheel with `[all]` and a
   constraints file of exact versions (the lock), with `pip install --no-index` from a folder of wheels fetched in an
   earlier step, so that the build uses only files it has listed and checked.
2. **Smoke test the folder as installed:** `import pymetrix`, the version is the release's; a demo runs headless; the
   app starts with Qt's offscreen platform and opens a demo project; every `[all]` plugin's entry points load;
   `pymetrix-mcp --help` runs.
3. **Make the installer** (MSI, and the per-user `.exe` if D1 wants both), and **sign** it and the Python executables
   (D2).
4. **Install it on a clean runner,** run step 2 again from the installed copy, and uninstall it.
5. **Attach** the installer, its SHA-256 and the lock file to the GitHub release, as the `github-release` job does for
   the wheel.

The same lock and wheel folder also give a **wheelhouse**: a zip of every wheel, which installs on an offline machine
that has Python (`pip install --no-index --find-links`). It costs little to attach as well.

**CI to add first:** the full test suite on Windows with Python 3.13. The `release` scope runs Windows on 3.11 only
today, and the installer would ship 3.13.

## Security and trust

- **Signed** (D2): the installer, `python.exe`, `pythonw.exe` and the launcher. Unsigned, Windows SmartScreen warns,
  and allow-listing commonly blocks it.
- **Nothing on the network** when it installs or starts. No update check without D4's decision; the usage summary
  stays local, as now.
- **Checksums** on the release page, and the lock file, so IT can see exactly what is inside.
- The trust rules for projects and plugins ([SECURITY.md](../../SECURITY.md)) are unchanged: the installer adds no new
  way for code to run.

## Testing

- The smoke tests above, in CI, on every release.
- By hand once per stage: a standard-user Windows 11 account with no administrator rights; a machine with no
  internet; an MSI pushed by a test Intune or Group Policy set-up; a machine with AppLocker's default rules.
- A reviewer on the policy track installs it on their own work machine before the demo.

## Decisions needed

1. **D1. Per user, per machine, or both?** *Recommended:* both, from one build. An MSI for IT, which installs per
   machine, and a per-user `.exe` for individuals without administrator rights. Per-user only is simpler but can be
   blocked by allow-listing in exactly the institutions this is for.
2. **D2. How to sign.** An Authenticode certificate in the project's or the owner's name (organisation validation, or
   extended validation, which SmartScreen trusts at once), a cloud signing service, or a free signing programme for
   open-source projects. Each has a cost, an identity check and a key to keep safe. *Recommended:* compare current
   offers in stage 1. Signing is needed before the installer goes to reviewers, not before the first internal build.
3. **D3. Bundle `x13as`?** It is the US Census Bureau's program, distributed free. Bundling it means X-13 works with
   no set-up; it adds a file whose redistribution terms must be checked and recorded in the third-party notices.
   *Recommended:* yes, if its terms allow.
4. **D4. Update notices.** None (the user or IT installs the next version), or an opt-in check in **Help → Check for
   a new version**, which makes a network request only when clicked. *Recommended:* the opt-in menu item, never
   automatic, in line with "nothing sent silently".
5. **D5. One installer or two?** `[all]` with the desktop app only, or also a smaller download without the app for
   scripts and notebooks. *Recommended:* one, with the app; a person who wants no app can use `pip`.
6. **D6. Which Python.** *Recommended:* 3.13, PyMetrix's main test platform, moving to the next version only when every
   `[all]` dependency has Windows wheels for it.

## Stages

1. **A working folder** (no installer yet). Pick the standalone Python, build the folder in CI, run the smoke tests,
   measure the size, and add Windows 3.13 to CI.
2. **An unsigned installer** for internal testing. Per user and per machine, shortcuts, file associations, removal,
   installing over an older version, and the by-hand tests.
3. **Signed, and attached to releases** (after D2). The install guide gains a "Windows installer" section first, and
   known gaps loses its line.
4. **Later:** the opt-in version check (D4); a macOS app bundle on the same design.

## Documents to change when it is built

- [installing pymetrix](../install.md): the installer first for Windows users who don't write Python; `pip` for
  everyone else.
- [known gaps](../known-gaps.md): remove "A one-step installer … is not started".
- [releasing](../releasing.md): the installer job, its smoke tests, and what to do when signing fails.
- [SECURITY.md](../../SECURITY.md): how the installer is signed, and how to check it.
