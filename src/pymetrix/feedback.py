"""Report a problem: a zip a reviewer of the alpha emails to the maintainers, made only with their consent.

    from pymetrix import report_problem

    path = report_problem(session, "The forecast chart is empty after Re-run",
                          include={"script", "environment"})   # what goes in: see PARTS
    # ~/Downloads/pymetrix-report-20261205-143012.zip: attach it to an email to feedback@pymetrix.org

Nothing is sent: the bundle is written to a folder, and the reviewer sends it, if they choose, by an email of their
own. In the app, **Help → Report a problem…** shows what will go in, file by file, before saving,
and opens the reviewer's email program with the message filled in (``mailto_url``); the file itself is attached by
hand, since an email link cannot attach one.

What may go in, each part chosen (``PARTS``; ``DEFAULT_PARTS`` are those ticked to start with):

- ``screenshots``: pictures of pymetrix's own windows, never the rest of the screen (the app takes them);
- ``script``: the session as Python (``Session.script``) and its recent steps, with their status, warnings and
  errors (``session.py``, ``history.json``);
- ``environment``: the versions of pymetrix, its plugins, Python and the libraries, the operating system and the
  screens;
- ``data``: the datasets' values, as Parquet: **off unless chosen**;
- ``project``: the project file (.pymx), as saved: **off unless chosen**;
- ``usage``: the usage summary kept on this computer (``pymetrix.usage``: how often each command was used, succeeded,
  failed by error type, was cancelled, and how long it took; no data, names or paths): **off unless chosen**.

A traceback (an error the app caught, or one nothing caught) or the log of a hard crash goes in as ``crash.txt``
when given. Every text part is redacted (``redact``): the home folder becomes ``~``, the user's login name
``<user>``, and any credential (an API key given this session or set in the environment, an ``api_key=`` value, an
Authorization header) ``***``. A project whose assistant setting (``pymetrix.disclosure``) allows only metadata to leave the computer
(``metadata_only`` or ``local_model``) keeps its code, data, project file and screenshots out: its steps are listed
by dialog and what they made, as ``pymetrix.disclosure`` describes them. The usage summary holds no data, so it may go
in under any mode, when chosen (report.json's ``included_notes`` says so).
"""

from __future__ import annotations

import faulthandler
import getpass
import json
import os
import platform
import re
import sys
import time
import traceback as _traceback
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from ._version import __version__
from ._maturity import maturity

__all__ = ["DEFAULT_PARTS", "FEEDBACK_ADDRESS", "PARTS", "Bundle", "BundleFile", "check_report", "crash_logs",
           "dismiss_crash_log", "enable_crash_log", "gather", "mailto_url", "redact", "report_problem"]

#: Where reports go: one place to change it.
FEEDBACK_ADDRESS = "feedback@pymetrix.org"
SCHEMA = "pymetrix-report"
SCHEMA_VERSION = 1
PARTS = ("screenshots", "script", "environment", "data", "project", "usage")
DEFAULT_PARTS = frozenset({"screenshots", "script", "environment"})  # data, the project file, usage: only when chosen
PART_LABELS = {
    "screenshots": "Screenshots of pymetrix's windows",
    "script": "The session's script and recent steps",
    "environment": "Versions and system information",
    "data": "The data (the datasets' values)",
    "project": "The project file (.pymx)",
    "usage": "Usage summary",
}
USAGE_NOTE = ("counts of the commands and dialogs used on this computer, by ID (runs, failures by error type, "
              "cancellations, seconds), with versions, plugins, data frequencies and dates: no data, names, paths or text, "
              "so it may be included under any disclosure mode")
MAX_STEPS = 200  # the latest steps in history.json
MAX_BODY = 1500  # characters of the description in the email: links longer than about 2000 fail on Windows
RESTRICTED_MODES = ("metadata_only", "local_model")  # pymetrix.disclosure modes that let only metadata leave
_ASSISTANT_ATTACHMENT = "pymetrix-assistant"  # where the assistant plugin keeps the project's disclosure mode


# --- redaction -----------------------------------------------------------------------------------------------------

def _homes() -> list[str]:
    found = {str(Path.home()), os.path.expanduser("~"), os.environ.get("HOME", ""), os.environ.get("USERPROFILE", "")}
    out: set[str] = set()
    for home in found:
        home = home.rstrip("/\\")
        if len(home) > 1:  # never "/" itself
            out |= {home, home.replace("\\", "/"), home.replace("/", "\\")}
    return sorted(out, key=len, reverse=True)


def _user_names() -> list[str]:
    names = {os.environ.get(k, "") for k in ("USER", "USERNAME", "LOGNAME")}
    try:
        names.add(getpass.getuser())
    except Exception:  # noqa: BLE001 - no login name to be had: nothing to remove
        pass
    return sorted({n for n in names if len(n) >= 2}, key=len, reverse=True)


def redact(text: str) -> str:
    """``text`` without the personal details a path or a traceback carries: the home folder becomes ``~`` and the
    login name, wherever else it stands as a word, ``<user>``; and without credentials: API keys given this session
    or set in the environment, ``api_key=``/``token=`` values and Authorization headers become ``***`` (the
    connectors' own redaction)."""
    if not text:
        return text
    from .connectors import _redact_secrets

    text = _redact_secrets(text)
    flags = re.IGNORECASE if os.name == "nt" else 0
    for home in _homes():
        # also as Python writes it in a string literal (a script's repr of a Windows path doubles the backslashes)
        for form in dict.fromkeys((home.replace("\\", "\\\\"), home)):
            text = re.sub(re.escape(form) + r"(?=$|[\\/\s'\")\],:;])", "~", text, flags=flags)
    for name in _user_names():
        text = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", "<user>", text, flags=re.IGNORECASE)
    return text


def _redacted(value: Any) -> Any:
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: _redacted(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redacted(v) for v in value]
    return value


# --- what goes in ----------------------------------------------------------------------------------------------------

def disclosure_mode(session: Any) -> str:
    """The project's ``pymetrix.disclosure`` mode, as the assistant plugin keeps it with the project (``off`` when it
    has none)."""
    from .disclosure import DEFAULT_MODE, MODES

    raw = (getattr(session, "attachments", None) or {}).get(_ASSISTANT_ATTACHMENT, {}).get("mode", b"")
    mode = raw.decode("ascii", "replace") if isinstance(raw, bytes) else str(raw)
    return mode if mode in MODES else DEFAULT_MODE


def restricted(session: Any) -> bool:
    """Whether the project lets only metadata leave the computer: then only metadata goes in a report."""
    return session is not None and disclosure_mode(session) in RESTRICTED_MODES


def _version_of(dist: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(dist)
    except PackageNotFoundError:
        return None


def environment() -> dict[str, Any]:
    """Versions and system information: pymetrix and its build, the plugins, Python, the libraries, the operating
    system and, in the app, Qt and the screens. Paths are redacted where they are written out."""
    from .plugins import load_problems, plugins

    out: dict[str, Any] = {"pymetrix": __version__}
    try:
        from .commands.project import _build

        out["build"] = _build()
    except Exception as exc:  # noqa: BLE001 - say why it is missing rather than fail the report
        out["build"] = f"unavailable ({type(exc).__name__})"
    try:
        from .build import build_info

        out["source"] = build_info()
    except Exception:  # noqa: BLE001
        pass
    out["plugins"] = [{"name": p.name, "version": p.version} for p in plugins()]  # loaded
    out["installed"] = _installed()  # pymetrix's distributions, loaded or not
    problems = load_problems()
    if problems:
        out["plugin_problems"] = {k: str(v) for k, v in problems.items()}
    out["python"] = {"version": platform.python_version(), "implementation": platform.python_implementation(),
                     "executable": sys.executable}
    out["os"] = {"platform": platform.platform(), "system": platform.system(), "release": platform.release(),
                 "machine": platform.machine()}
    out["libraries"] = {name: _version_of(name) for name in
                        ("numpy", "pandas", "scipy", "statsmodels", "pyarrow", "matplotlib", "PySide6")}
    qt = _qt_environment()
    if qt:
        out["qt"] = qt
    return out


def _installed() -> dict[str, str]:
    from importlib.metadata import distributions

    out = {}
    for dist in distributions():
        name = (dist.metadata["Name"] or "").strip()
        if name.lower().replace("_", "-").startswith("pymetrix"):
            out[name] = dist.version
    return dict(sorted(out.items()))


def _qt_environment() -> dict[str, Any]:
    if "PySide6.QtWidgets" not in sys.modules:  # never start Qt for a report from code
        return {}
    from PySide6 import QtCore
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return {}
    screens = [{"size": [s.size().width(), s.size().height()], "device_pixel_ratio": s.devicePixelRatio(),
                "logical_dpi": round(s.logicalDotsPerInch(), 1)} for s in app.screens()]
    return {"version": QtCore.qVersion(), "platform": app.platformName(), "screens": screens}


def _history(session: Any, with_code: bool) -> dict[str, Any]:
    from .disclosure import _step, describe_session

    steps = []
    history = list(getattr(session, "history", []))
    first = max(0, len(history) - MAX_STEPS)
    for i, record in enumerate(history[first:], start=first + 1):
        if with_code:
            command = getattr(record, "command", None)
            step: dict[str, Any] = {
                "step": i, "kind": type(command).__name__, "dialog": getattr(type(command), "label", "") or "",
                "typed": bool(getattr(record, "code_step", False)), "ok": bool(record.ok),
                "error": record.error, "warnings": list(getattr(record, "cautions", ()) or ()),
                "made": list(getattr(record, "writes", {}) or {}),
                "skipped": record.skipped, "pruned": record.pruned, "deferred": record.deferred,
                "seconds": round(float(record.seconds or 0.0), 3), "created": record.created.isoformat(timespec="seconds"),
                "code": record.code,
            }
        else:  # pymetrix.disclosure's own description: the dialog and what it made, never code or text
            step = {"step": i, **_step(record)}
        steps.append(step)
    objects = describe_session(session, "metadata_only")["objects"]  # names, kinds and sizes: never values
    return {"steps": steps, "steps_total": len(history), "objects": objects}


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:80] or "dataset"


def _datasets(session: Any) -> dict[str, Any]:
    from .data import Dataset

    return {n: o for n, o in getattr(session, "objects", {}).items() if isinstance(o, Dataset)}


def data_files(session: Any) -> dict[str, bytes]:
    """The datasets' values, one Parquet file each (``data/<name>.parquet``)."""
    from .commands.project import _parquet_bytes

    out = {}
    for name, ds in _datasets(session).items():
        out[f"data/{_safe_name(name)}.parquet"] = _parquet_bytes(ds)
    return out


def project_bytes(session: Any) -> bytes:
    """The project as a .pymx file would hold it, saved as a copy: the session's own file and state are untouched."""
    import tempfile

    from .commands.project import save_project

    with tempfile.TemporaryDirectory() as folder:
        path = save_project(session, Path(folder) / "project.pymx", as_copy=True)
        return path.read_bytes()


def prepare(session: Any) -> dict[str, Any]:
    """The opt-in parts made once: ``data`` (files by name) and ``project`` (bytes, or None with ``project_error``
    saying why it could not be saved), so their size can be shown before they are chosen."""
    if session is None:
        return {"data": {}, "project": None, "project_error": "no session"}
    out: dict[str, Any] = {"data": {}, "project": None, "project_error": ""}
    try:
        out["data"] = data_files(session)
    except Exception:  # noqa: BLE001 - data that cannot be written as Parquet: offered as none
        out["data"] = {}
    try:
        out["project"] = project_bytes(session)
    except Exception as exc:  # noqa: BLE001 - a project that cannot be saved: offered as unavailable, with why
        out["project_error"] = redact(f"{type(exc).__name__}: {exc}")
    return out


def _error_text(error: Any) -> str:
    if error is None or error == "":
        return ""
    if isinstance(error, BaseException):
        return "".join(_traceback.format_exception(type(error), error, error.__traceback__))
    return str(error)


@dataclass(frozen=True)
class BundleFile:
    """One file of a report: its name in the zip and its content."""

    name: str
    data: bytes

    @property
    def is_text(self) -> bool:
        return self.name.endswith((".md", ".json", ".py", ".txt"))

    @property
    def text(self) -> str:
        return self.data.decode("utf-8") if self.is_text else f"({len(self.data):,} bytes)"


@dataclass
class Bundle:
    """What a report will hold, file by file (``files``), before it is written (``write``)."""

    files: list[BundleFile]
    report: dict[str, Any]
    created: datetime = field(default_factory=lambda: datetime.now().astimezone())

    @property
    def file_name(self) -> str:
        return f"pymetrix-report-{self.created.strftime('%Y%m%d-%H%M%S')}.zip"

    def names(self) -> list[str]:
        return [f.name for f in self.files]

    def file(self, name: str) -> BundleFile:
        return next(f for f in self.files if f.name == name)

    @property
    def size(self) -> int:
        return sum(len(f.data) for f in self.files)

    def write(self, path: str | Path | None = None) -> Path:
        """Write the zip, atomically: into ``path`` if it is a folder (``default_folder()`` if None), or as ``path``."""
        from ._atomic import replacing

        target = Path(path) if path is not None else default_folder()
        if target.suffix.lower() != ".zip":
            target = target / self.file_name
        with replacing(target) as tmp, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for f in self.files:
                info = zipfile.ZipInfo(f.name, date_time=self.created.timetuple()[:6])
                info.compress_type = zipfile.ZIP_STORED if f.name.endswith((".png", ".parquet", ".pymx")) else zipfile.ZIP_DEFLATED
                z.writestr(info, f.data)
        return target


def default_folder() -> Path:
    """Where reports are saved unless another folder is chosen: Downloads, if there is one, else the home folder."""
    home = Path.home()
    downloads = home / "Downloads"
    return downloads if downloads.is_dir() else home


def _readme(report: dict[str, Any], names: list[str]) -> str:
    version = report["pymetrix"]
    lines = [
        "# pymetrix problem report",
        "",
        (f"A reviewer of pymetrix {version} made this report with Help → Report a problem (or `pymetrix.report_problem`) "
         f"to send to {FEEDBACK_ADDRESS}. It holds only what they chose; personal details were taken out of the text "
         "(the home folder is `~`, the login name `<user>`)."),
        "",
        f"**{report['title'] or 'Untitled'}**",
        "",
        report["description"] or "(no description)",
        "",
    ]
    if report.get("steps_to_reproduce"):
        lines += ["## Steps to reproduce (as the reviewer gave them)", "", report["steps_to_reproduce"], ""]
    lines += ["## Contents", ""]
    about = {"README.md": "this file", "report.json": "the description, versions, what was included, the traceback",
             "session.py": "the session as Python (Session.script)", "history.json": "the recent steps, their status, warnings and errors",
             "project.pymx": "the project file as saved", "crash.txt": "the traceback or the log of a hard crash",
             "usage.json": "the usage summary kept on the reviewer's computer (pymetrix.usage): counts of commands by ID, no data"}
    for name in names:
        what = about.get(name) or ("a screenshot of a pymetrix window" if name.startswith("screenshots/")
                                   else "a dataset's values" if name.startswith("data/") else "")
        lines.append(f"- `{name}`: {what}")
    lines += ["", "## How to reproduce", "",
              f"1. `pip install \"pymetrix[qt]=={version}\"` (and the plugins listed in report.json under `environment`).",
              "2. With `project.pymx`: open it in the app (File → Open) or `pymetrix.commands.load_project(\"project.pymx\")`.",
              ("3. Otherwise run `python session.py`; the data files it reads are not included unless `data/` is, "
               "and `data/<name>.parquet` reads back with `pymetrix.Dataset.read`."),
              "4. `crash.txt` and report.json's `traceback` show where it failed.", ""]
    withheld = report.get("withheld") or {}
    if withheld:
        lines += ["## Left out", ""] + [f"- {part}: {why}" for part, why in withheld.items()] + [""]
    return "\n".join(lines)


def gather(session: Any = None, description: str = "", *, title: str = "", steps: str = "",
           include: Iterable[str] | None = None, error: Any = None, crash: str = "",
           screenshots: Mapping[str, bytes] | None = None, prepared: Mapping[str, Any] | None = None) -> Bundle:
    """What a report will hold, before anything is written: ``include`` the parts (``PARTS``; ``DEFAULT_PARTS`` when
    None), ``error`` an exception or its traceback, ``crash`` a hard crash's log, ``screenshots`` PNG files by
    window name (the app takes them; they go in only with ``"screenshots"`` in ``include``). ``prepared`` may hold
    the ``data`` files and ``project`` bytes already made (the dialog makes them once, to show their size)."""
    prepared = prepared or {}
    chosen = set(DEFAULT_PARTS if include is None else include)
    unknown = chosen - set(PARTS)
    if unknown:
        from .errors import PyMetrixError

        raise PyMetrixError(f"no part {', '.join(sorted(unknown))} in a report; the parts are {', '.join(PARTS)}")
    withheld: dict[str, str] = {}
    if session is None:
        for part in ("script", "data", "project"):
            if part in chosen:
                chosen.discard(part)
                withheld[part] = "no session was given"
    elif restricted(session):
        for part in ("screenshots", "script", "data", "project"):
            if part in chosen:
                chosen.discard(part)
                withheld[part] = (f"the project allows only metadata to leave the computer "
                                  f"(pymetrix.disclosure mode {disclosure_mode(session)!r})")
    if "screenshots" in chosen and not screenshots:
        chosen.discard("screenshots")
        withheld["screenshots"] = "no pymetrix window was open"

    created = datetime.now().astimezone()
    error_text = redact(_error_text(error))
    crash_text = redact(crash or "")
    files: list[BundleFile] = []
    if "script" in chosen:
        try:
            script = session.script()
        except Exception as exc:  # noqa: BLE001 - the report says why the script is missing
            script = f"# The script could not be made: {type(exc).__name__}: {exc}\n"
        files.append(BundleFile("session.py", redact(script).encode("utf-8")))
    if session is not None:  # the steps, always: in metadata only unless the script is included
        history = _redacted(_history(session, with_code="script" in chosen))
        files.append(BundleFile("history.json", json.dumps(history, indent=2, ensure_ascii=False, default=str).encode("utf-8")))
    if "screenshots" in chosen:
        for name, png in (screenshots or {}).items():
            files.append(BundleFile(f"screenshots/{_safe_name(name)}.png", png))
    if "data" in chosen:
        made = prepared.get("data")
        files += [BundleFile(n, b) for n, b in (made if made is not None else data_files(session)).items()]
    if "project" in chosen:
        made = prepared.get("project")
        if made is None and prepared.get("project_error"):
            chosen.discard("project")
            withheld["project"] = f"the project could not be saved ({prepared['project_error']})"
        else:
            files.append(BundleFile("project.pymx", made if made is not None else project_bytes(session)))
    if "usage" in chosen:
        from .usage import usage_summary

        summary = _redacted(usage_summary())
        files.append(BundleFile("usage.json", json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")))
    if error_text or crash_text:
        files.append(BundleFile("crash.txt", "\n\n".join(t for t in (crash_text, error_text) if t).encode("utf-8")))

    report: dict[str, Any] = {
        "schema": SCHEMA, "schema_version": SCHEMA_VERSION,
        "title": redact(title.strip()), "description": redact(description.strip()),
        "steps_to_reproduce": redact(steps.strip()),
        "created": created.isoformat(timespec="seconds"),
        "created_utc": created.astimezone(UTC).isoformat(timespec="seconds"),
        "pymetrix": __version__, "address": FEEDBACK_ADDRESS,
        "included": {part: part in chosen for part in PARTS},
        "withheld": withheld,
        "included_notes": {"usage": USAGE_NOTE} if "usage" in chosen else {},
        "disclosure_mode": disclosure_mode(session) if session is not None else None,
        "traceback": error_text or None,
        "crash": bool(crash_text),
    }
    if session is not None:
        report["session"] = {"steps": len(getattr(session, "history", [])), "objects": len(getattr(session, "objects", {}))}
    if "environment" in chosen:
        report["environment"] = _redacted(environment())
    report["files"] = ["README.md", "report.json"] + [f.name for f in files]
    head = [BundleFile("README.md", _readme(report, report["files"]).encode("utf-8")),
            BundleFile("report.json", json.dumps(report, indent=2, ensure_ascii=False, default=str).encode("utf-8"))]
    return Bundle(head + files, report, created)


def check_report(data: Mapping[str, Any]) -> list[str]:
    """What is wrong with a report.json (empty when it is valid): its schema, version, fields and their types."""
    problems = []
    expected = {"schema": str, "schema_version": int, "title": str, "description": str, "steps_to_reproduce": str,
                "created": str, "created_utc": str, "pymetrix": str, "address": str, "included": dict,
                "withheld": dict, "crash": bool, "files": list}
    for key, kind in expected.items():
        if key not in data:
            problems.append(f"missing {key}")
        elif not isinstance(data[key], kind):
            problems.append(f"{key} is not a {kind.__name__}")
    if data.get("schema") != SCHEMA:
        problems.append(f"schema is not {SCHEMA}")
    if data.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"schema_version is not {SCHEMA_VERSION}")
    included = data.get("included") or {}
    if isinstance(included, dict) and (set(included) != set(PARTS) or not all(isinstance(v, bool) for v in included.values())):
        problems.append("included does not list each part as true or false")
    if data.get("traceback") is not None and not isinstance(data.get("traceback"), str):
        problems.append("traceback is not text")
    for stamp in ("created", "created_utc"):
        try:
            datetime.fromisoformat(str(data.get(stamp)))
        except ValueError:
            problems.append(f"{stamp} is not a date and time")
    return problems


@maturity("beta")
def report_problem(session: Any = None, description: str = "", *, title: str = "", steps: str = "",
                   include: Iterable[str] | None = None, error: Any = None, path: str | Path | None = None) -> Path:
    """Write a problem report for the maintainers and return its path; nothing is sent (see the module's help).

    ``include`` lists the parts (``"screenshots"``, ``"script"``, ``"environment"``, ``"data"``, ``"project"``,
    ``"usage"``): by default the first three; the data's values, the project file and the usage summary
    (``pymetrix.usage_summary``) only when listed. ``error`` an exception or
    a traceback to include. ``path`` a folder or a ``.zip`` path (default: Downloads, else the home folder). Email
    the file to ``feedback@pymetrix.org``. Not a step of the session: it is not recorded."""
    include = None if include is None else set(include)
    shots: dict[str, bytes] = {}
    if (include is None or "screenshots" in include) and "PySide6.QtWidgets" in sys.modules:
        from .ui.feedback_qt import screenshots

        shots = screenshots()
    bundle = gather(session, description, title=title, steps=steps, include=include, error=error, screenshots=shots)
    return bundle.write(path)


def mailto_url(report: Mapping[str, Any], zip_path: str | Path) -> str:
    """The ``mailto:`` link that opens the reviewer's email program on a message to ``FEEDBACK_ADDRESS``: the subject
    ``[pymetrix report] <version> <title>``, the description and versions in the body, and a line asking them to
    attach the zip (an email link cannot attach a file)."""
    version = report.get("pymetrix", __version__)
    title = (report.get("title") or "").strip() or "problem report"
    subject = f"[pymetrix report] {version} {title[:80]}"
    description = report.get("description") or ""
    if len(description) > MAX_BODY:
        description = description[:MAX_BODY] + "… (the full text is in the report file)"
    env = report.get("environment") or {}
    versions = f"pymetrix {version}"
    if env:
        versions += f", Python {env.get('python', {}).get('version', '?')}, {env.get('os', {}).get('platform', '?')}"
    zip_path = Path(zip_path)
    body = "\n".join([
        description or "(no description)",
        "",
        f"Versions: {versions}",
        "",
        f"Please attach the report file before sending: {zip_path.name}",
        f"It was saved in: {redact(str(zip_path.parent))}",
    ])
    return f"mailto:{FEEDBACK_ADDRESS}?subject={quote(subject, safe='')}&body={quote(body, safe='')}"


# --- hard crashes ----------------------------------------------------------------------------------------------------

def crash_dir() -> Path:
    base = os.environ.get("PYMETRIX_HOME") or os.path.join(Path.home(), ".pymetrix")
    return Path(base) / "crashes"


_CRASH_FILE: Any = None  # the open log faulthandler writes to, in this process


def enable_crash_log() -> Path:
    """Have ``faulthandler`` write a hard crash's traceback (a segfault in a library, say) to a log in the pymetrix
    folder, offered at the next start (``crash_logs``). A run that ends normally removes its empty log."""
    import atexit

    global _CRASH_FILE
    if _CRASH_FILE is not None and not _CRASH_FILE.closed:
        return Path(_CRASH_FILE.name)
    folder = crash_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"crash-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.log"
    _CRASH_FILE = open(path, "w", encoding="utf-8")  # noqa: SIM115 - kept open for faulthandler until exit
    faulthandler.enable(_CRASH_FILE, all_threads=True)
    atexit.register(disable_crash_log)
    return path


def disable_crash_log() -> None:
    """Stop writing the crash log and remove it if nothing was written (a normal exit)."""
    global _CRASH_FILE
    if _CRASH_FILE is None:
        return
    handle, _CRASH_FILE = _CRASH_FILE, None
    try:
        faulthandler.disable()
    finally:
        handle.close()
        path = Path(handle.name)
        if path.exists() and path.stat().st_size == 0:
            path.unlink(missing_ok=True)


def crash_logs() -> list[Path]:
    """Logs of hard crashes not yet offered: those with something written, other than this process's own. Empty logs
    left by runs killed long ago (more than a week) are tidied away."""
    folder = crash_dir()
    if not folder.is_dir():
        return []
    own = Path(_CRASH_FILE.name) if _CRASH_FILE is not None else None
    out = []
    for path in sorted(folder.glob("crash-*.log")):
        if own is not None and path == own:
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        if stat.st_size:
            out.append(path)
        elif time.time() - stat.st_mtime > 7 * 86400:
            path.unlink(missing_ok=True)
    return out


def dismiss_crash_log(path: str | Path, keep: int = 10) -> Path | None:
    """Move an offered crash log to ``crashes/offered`` (kept: the latest ``keep``), so it is not offered again."""
    path = Path(path)
    if not path.exists():
        return None
    done = path.parent / "offered"
    done.mkdir(exist_ok=True)
    target = done / path.name
    os.replace(path, target)
    for old in sorted(done.glob("crash-*.log"), key=lambda p: p.stat().st_mtime)[:-keep]:
        old.unlink(missing_ok=True)
    return target


def read_crash_log(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")

