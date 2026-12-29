"""The environment each session ran in, the sessions of a lab book, and who declared they did the work.

At every ``opened`` and ``saved`` entry the lab book records the session's environment (``current_environment``)::

    "environment": {"python": "3.12.14", "implementation": "CPython", "platform": "Linux-6.8.0-x86_64-with-glibc2.41",
                    "machine": "x86_64",
                    "packages": {"numpy": "2.5.5", "pandas": "3.1.2", "scipy": "1.17.0", "statsmodels": "0.15.0",
                                 "pymetrix": "0.1.0a26", "pymetrix-labbook": "0.1.0a2", "pymetrix-macro": "0.1.0a1"},
                    "lock": {"sha256": "9c1e…", "distributions": 55},
                    "distributions": ["certifi==2026.10.5", "numpy==2.5.5", …]}

``lock.sha256`` is the SHA-256 of every installed distribution as ``name==version``, one a line, sorted: a lock
digest, so two sessions with the same digest had the same installed versions. The list itself
(``distributions``) is kept the first time a digest appears in the lab book, so a later difference can be named
(set ``PYMETRIX_LABBOOK_DISTRIBUTIONS=0`` to keep the digest only). Nothing else is recorded: no host name, no user
name beyond the account label each entry already has, and no file system path.

Each session (from opening, or starting, to its saves) has an identifier (``session`` in its ``start``, ``opened``,
``saved``, ``author``, ``handover`` and ``environment`` entries), which links the account label and interface of its
entries (``by``) with its environment. An ``opened`` entry is kept only when the project is saved: a project opened
and closed without saving leaves no trace in its file.

Who acted: each entry's ``by`` is the account label pymetrix reports (the login name, "local account geoff"), or an
AI agent's client. A name the author declares (``open_project(path, author=...)``, ``declare_author``, or
``PYMETRIX_LABBOOK_AUTHOR``) is recorded as declared (``"declared": true`` in ``by``), shown as "declared author …
(self-reported)", and the ``opened`` entry keeps the account label it was opened under.

``declare_environment`` records an environment run outside PyMetrix, such as the one that prepared the data, with
its lock file's SHA-256; ``acknowledge_handover`` records that the person now working took over the work, saved with
the project; ``declare_branches`` names sibling workfiles, so ``verify`` compares each one present beside it (read
only) and lists those missing; ``declare_external_step`` records a preparation step run outside PyMetrix (a Stata
do-file, an R script, an edit by hand in a spreadsheet) with its inputs' and outputs' file names and SHA-256, so
``verify`` can say whether a prepared input beside the project is still what the step produced.
"""

from __future__ import annotations

import hashlib
import os
import platform
import re
import uuid
import weakref
from collections.abc import Iterable, Mapping
from contextvars import ContextVar
from pathlib import Path
from typing import Any
from ._beta import positional

__all__ = ["CORE_PACKAGES", "DIFFERS", "SAME", "UNSPECIFIED", "acknowledge_handover", "current_environment",
           "declare_author", "declare_branches", "declare_environment", "declare_external_step", "environment_changes",
           "environment_report", "external_step_line", "open_project", "session_id", "sessions"]

CORE_PACKAGES = ("numpy", "pandas", "scipy", "statsmodels")  # the numerical stack, by distribution name

# the environment status (``Verification.environment``)
SAME = "Same recorded environment"
DIFFERS = "Environment differs"
UNSPECIFIED = "Original environment unspecified"

AUTHOR_VARIABLE = "PYMETRIX_LABBOOK_AUTHOR"  # a declared author for the sessions of this process
LIST_VARIABLE = "PYMETRIX_LABBOOK_DISTRIBUTIONS"  # "0": record the lock digest only, not the list

_IDS: weakref.WeakKeyDictionary[Any, str] = weakref.WeakKeyDictionary()
_DECLARED: weakref.WeakKeyDictionary[Any, str] = weakref.WeakKeyDictionary()  # session -> the author it declared
_OPENING_AS: ContextVar[str | None] = ContextVar("labbook_opening_as", default=None)
_CACHE: dict[str, Any] = {}


def session_id(session: Any) -> str:
    """The identifier of a session: one for each project opened (or started) in a process, kept in its entries."""
    sid = _IDS.get(session)
    if sid is None:
        sid = _IDS[session] = uuid.uuid4().hex[:12]
    return sid


def _canonical(name: str) -> str:
    return name.lower().replace("_", "-").replace(".", "-")


def _distributions() -> dict[str, str]:
    """Every installed distribution: canonical name -> version (the first found, as Python imports it)."""
    from importlib import metadata

    out: dict[str, str] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"] if dist.metadata else None
        if name:
            out.setdefault(_canonical(name), str(dist.version))
    return out


def _plugins() -> dict[str, str]:
    """The installed pymetrix plugins, by distribution: name -> version."""
    from importlib import metadata

    out: dict[str, str] = {}
    for group in ("pymetrix.plugins", "pymetrix.observers"):
        for ep in metadata.entry_points(group=group):
            dist = getattr(ep, "dist", None)
            if dist is not None and dist.metadata and dist.metadata["Name"]:
                out.setdefault(_canonical(dist.metadata["Name"]), str(dist.version))
    return out


def _lock(listed: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(listed)).encode("utf-8")).hexdigest()


@positional()
def current_environment(distributions: bool = True) -> dict[str, Any]:
    """The environment of this process, as the lab book records it (see the module docstring); ``distributions``:
    with the full list of installed distributions. Read once a process (the installed versions do not change while
    pymetrix runs them)."""
    if "environment" not in _CACHE:
        from pymetrix import __version__ as pymetrix_version

        from ._version import __version__

        installed = _distributions()
        listed = sorted(f"{name}=={version}" for name, version in installed.items())
        packages = {name: installed[name] for name in CORE_PACKAGES if name in installed}
        packages["pymetrix"] = pymetrix_version  # the code running, which is what the installed metadata may not say
        packages.update({k: v for k, v in sorted(_plugins().items()) if k != "pymetrix-labbook"})
        packages["pymetrix-labbook"] = __version__
        _CACHE["environment"] = {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "packages": packages,
            "lock": {"sha256": _lock(listed), "distributions": len(listed)},
        }
        _CACHE["distributions"] = listed
    out = {**_CACHE["environment"]}
    if distributions:
        out["distributions"] = list(_CACHE["distributions"])
    return out


def _known_locks(chain: Any) -> set[str]:
    """The lock digests whose distribution list the lab book already holds."""
    out = set()
    for entry in chain.entries:
        env = entry.get("data", {}).get("environment") if isinstance(entry.get("data"), dict) else None
        if isinstance(env, dict) and env.get("distributions"):
            out.add(env.get("lock", {}).get("sha256"))
    return out


def environment_for(chain: Any) -> dict[str, Any]:
    """The environment to record in ``chain`` now: with the distribution list the first time its lock appears."""
    env = current_environment(distributions=True)
    if os.environ.get(LIST_VARIABLE, "1").strip() in ("0", "no", "false") or env["lock"]["sha256"] in _known_locks(chain):
        env.pop("distributions", None)
    return env


# ---- who declared they did the work


def _login() -> str:
    import getpass

    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001 - no login name (some containers): unknown
        return ""


def declared_by(session: Any, by: dict[str, Any] | None) -> dict[str, Any] | None:
    """``by`` as recorded: a person named other than by the account label (a declared author, or a name a script
    gave pymetrix's ``acting``) is marked ``"declared": true``."""
    if not by or by.get("kind") != "person":
        return by
    name = by.get("name") or ""
    if name and (name == _DECLARED.get(session) or name != _login()):
        return {**by, "declared": True}
    return by


def declared_author(session: Any) -> str | None:
    """The author declared for ``session`` (``open_project``, ``declare_author`` or the environment variable)."""
    return _DECLARED.get(session)


def _set_author(session: Any, author: str) -> None:
    from pymetrix.commands import events

    _DECLARED[session] = author
    session.actor = events.Actor("person", author, events.INTERFACE)


def pending_author() -> tuple[str, str] | None:
    """The author declared for a project being opened now: (name, how), or None."""
    opening = _OPENING_AS.get()
    if opening:
        return opening, "open_project"
    variable = os.environ.get(AUTHOR_VARIABLE, "").strip()
    return (variable, AUTHOR_VARIABLE) if variable else None


def adopt_author(session: Any) -> dict[str, str] | None:
    """At an ``opened`` (or ``start``) entry: the declaration it records, the session then acting as that author."""
    pending = pending_author()
    if pending is None or session in _DECLARED:
        return None
    name, how = pending
    _set_author(session, name)
    return {"declared": name, "how": how}


@positional()
def open_project(path: str | Path, author: str | None = None, **kwargs: Any) -> Any:
    """``pymetrix.commands.load_project(path, **kwargs)``, declaring who works in the session: the ``opened`` entry
    keeps the account label it was opened under and records ``author`` as declared; the entries after it are by
    ``author`` (marked declared, self-reported). The ``opened`` entry, like the rest, is kept only when the project
    is saved."""
    from pymetrix.commands import load_project

    token = _OPENING_AS.set(author.strip() if author and author.strip() else None)
    try:
        session = load_project(path, **kwargs)
    finally:
        _OPENING_AS.reset(token)
    if author and author.strip() and session not in _DECLARED:  # a project with no lab-book event at opening
        declare_author(session, author)
    return session


@positional()
def declare_author(session: Any, author: str, note: str = "") -> dict[str, Any]:
    """Declare who works in ``session`` from now on, after it was opened: an ``author`` entry, linked to the session
    and distinct from the account label its ``opened`` entry has; the entries after it are by ``author``, marked
    declared (self-reported). Returns the entry."""
    from .recorder import lab_book

    author = author.strip()
    if not author:
        raise ValueError("declare_author: give the author's name")
    book = lab_book(session)
    by = _account(session)
    _set_author(session, author)
    data = {"session": session_id(session), "declared": author, "how": "declare_author"}
    if note:
        data["note"] = note
    return book.append("author", data, by=by)


def _account(session: Any) -> dict[str, Any]:
    """Who the session acts as now, as an entry's ``by`` records it."""
    from pymetrix.commands import events

    actor = getattr(session, "actor", None) or events.Actor("person", _login(), events.INTERFACE)
    return declared_by(session, actor.as_dict())


@positional(2)
def acknowledge_handover(session: Any, note: str = "") -> dict[str, Any]:
    """Record that the person now working in ``session`` took over the work as last saved: a ``handover`` entry naming
    the save it acknowledges (its entry, session and who saved it). Like every entry it is kept when the project is
    saved; opening a project without calling this (or saving) records nothing in its file. Returns the entry."""
    from .recorder import lab_book

    book = lab_book(session)
    saves = [e for e in book.entries if e.get("event") == "saved"]
    data: dict[str, Any] = {"session": session_id(session)}
    if saves:
        last = saves[-1]
        data["acknowledges"] = {"entry": last.get("seq"), "hash": last.get("hash"),
                                "session": last.get("data", {}).get("session"), "by": last.get("by")}
    if note:
        data["note"] = note
    return book.append("handover", data, by=_account(session))


@positional(2)
def declare_environment(session: Any, stage: str = "preparation", lock: str | Path | None = None,
                        python: str = "", platform: str = "", packages: Mapping[str, str] | None = None,
                        note: str = "") -> dict[str, Any]:
    """Record an environment run outside PyMetrix, for a stage of the work (the data's ``preparation``, by default):
    its Python, platform and package versions as declared, and a lock file (``requirements.txt``, ``uv.lock`` …)
    by its file name and SHA-256, with its ``name==version`` lines when it has them. An ``environment`` entry, linked
    to the session; ``verify`` lists it as declared. Returns the entry."""
    from .recorder import lab_book

    data: dict[str, Any] = {"session": session_id(session), "stage": stage, "declared": True}
    if python:
        data["python"] = python
    if platform:
        data["platform"] = platform
    if packages:
        data["packages"] = {_canonical(k): str(v) for k, v in packages.items()}
    if lock is not None:
        path = Path(lock)
        blob = path.read_bytes()
        pins = sorted({_canonical(n.strip()) + "==" + v.strip().split()[0].split(";")[0]
                       for n, sep, v in (line.split("#")[0].partition("==") for line in blob.decode("utf-8", "replace").splitlines())
                       if sep and n.strip() and v.strip()})
        data["lock"] = {"file": path.name, "sha256": hashlib.sha256(blob).hexdigest()}
        if pins:
            data["lock"]["distributions"] = len(pins)
            data["distributions"] = pins
    if note:
        data["note"] = note
    return lab_book(session).append("environment", data, by=_account(session))


@positional()
def declare_branches(session: Any, files: Iterable[str | Path], note: str = "") -> dict[str, Any]:
    """Name the workfiles that are branches of this one (sibling copies other authors worked on), so ``verify`` can say
    which are present beside it and compare each with this one (``compare_runs`` on the fits both have; the branch is
    only read). Relative paths are kept as given (from the project's folder); absolute ones by file name only.
    Returns the entry."""
    from .recorder import lab_book

    names = [str(p) if not Path(p).is_absolute() else Path(p).name for p in files]
    if not names:
        raise ValueError("declare_branches: name at least one workfile")
    data: dict[str, Any] = {"session": session_id(session), "files": names}
    if note:
        data["note"] = note
    return lab_book(session).append("branches", data, by=_account(session))


def _file_record(given: str | Path, what: str) -> dict[str, Any]:
    """A file of an external step, as the lab book keeps it: its name only (no folder), SHA-256 and size."""
    path = Path(given)
    if not path.is_file():
        raise ValueError(f"declare_external_step: the {what} {path.name} is not a file that can be read: give the file "
                         "as it is now, so its SHA-256 is recorded")
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"file": path.name, "sha256": digest, "bytes": path.stat().st_size}


@positional(3)
def declare_external_step(session: Any, name: str, command: str | None = None,
                          inputs: Iterable[str | Path] = (), outputs: Iterable[str | Path] = (),
                          note: str = "") -> dict[str, Any]:
    """Record a preparation step run outside PyMetrix: ``name`` ("clean the survey"), the ``command`` that ran it, as
    declared ("stata -b do prepare.do"), and its ``inputs`` and ``outputs``, files read now for their SHA-256 and
    size and kept by file name only (no folder). An ``external_step`` entry, linked to the session; ``verify`` lists
    it under its session and, for each output present beside the project (or supplied with ``sources``), says whether
    its bytes still match: "Prepared input matches declared step" or "differs". Returns the entry."""
    from .recorder import lab_book

    name = (name or "").strip()
    if not name:
        raise ValueError("declare_external_step: give the step a name")
    data: dict[str, Any] = {"session": session_id(session), "name": name, "declared": True,
                            "inputs": [_file_record(p, "input") for p in inputs],
                            "outputs": [_file_record(p, "output") for p in outputs]}
    if command:
        data["command"] = _command(str(command))
    if note:
        data["note"] = note
    return lab_book(session).append("external_step", data, by=_account(session))


_ABSOLUTE = re.compile(r"""(?<![\w:/.~-])(?:[A-Za-z]:[\\/]|\\\\|/)(?:[^\s"'`;|&<>]*[\\/])?([^\s"'`;|&<>\\/]+)""")


def _command(text: str) -> str:
    """A command line as an ``external_step`` keeps it: each absolute path reduced to its file name (a folder can name
    a person or a machine), then without the home folder or the host name (``_private``)."""
    return _private(_ABSOLUTE.sub(lambda m: m.group(1), text))


def _private(text: str) -> str:
    """``text`` without the home folder (as ``~``) or the host name: what a declaration may quote from a command line."""
    import socket

    for home in sorted({str(Path.home()), os.path.expanduser("~")}, key=len, reverse=True):
        if len(home.rstrip("/\\")) > 1:
            text = text.replace(home, "~")
    try:
        host = socket.gethostname()
    except OSError:
        host = ""
    if len(host) >= 3:
        text = re.sub(rf"(?<![\w-]){re.escape(host)}(?![\w-])", "<host>", text, flags=re.IGNORECASE)
    return text


# ---- reading the sessions back


def _interface(via: str) -> str:
    return {"python": "Python script", "app": "PyMetrix app", "mcp": "MCP server"}.get(via, via or "?")


def sessions(chain: Any) -> list[dict[str, Any]]:
    """The sessions in a lab book, in order: {"id", "entries": [first, last], "opened": seq or None, "saves": [seq],
    "by": the ``by`` of its opened (or first) entry, "declared": name or None, "environment": dict or None,
    "environment_entry": seq, "handover": [seq], "declared_environments": [entry], "external_steps": [entry]}. Lab
    books recorded before sessions had identifiers have none, and an empty list is returned for them."""
    out: dict[str, dict[str, Any]] = {}
    for entry in chain.entries:
        data = entry.get("data") if isinstance(entry.get("data"), dict) else {}
        sid = data.get("session") if entry.get("event") in ("start", "opened", "saved", "author", "handover",
                                                            "environment", "branches", "external_step") else None
        if not isinstance(sid, str):
            continue
        seq = entry.get("seq")
        record = out.setdefault(sid, {"id": sid, "entries": [seq, seq], "opened": None, "saves": [], "by": entry.get("by"),
                                      "declared": None, "environment": None, "environment_entry": None,
                                      "handover": [], "declared_environments": [],
                                      "external_steps": []})
        record["entries"][1] = seq
        if record["by"] is None:  # a start entry has none: who saved, or acted next, in the session
            record["by"] = entry.get("by")
        event = entry.get("event")
        if event == "opened":
            record["opened"], record["by"] = seq, entry.get("by")
        if event == "saved":
            record["saves"].append(seq)
        if event in ("opened", "saved") and isinstance(data.get("environment"), dict):
            record["environment"], record["environment_entry"] = data["environment"], seq
        if event == "opened" and isinstance(data.get("author"), dict):
            record["declared"] = data["author"].get("declared")
        if event == "author":
            record["declared"] = data.get("declared")
        if event == "handover":
            record["handover"].append(seq)
        if event == "environment":
            record["declared_environments"].append(entry)
        if event == "external_step":
            record["external_steps"].append(entry)
    return list(out.values())


def _files(items: Any) -> str:
    listed = [f"{i.get('file')} (SHA-256 {str(i.get('sha256', ''))[:16]}…)" for i in items or [] if isinstance(i, Mapping)]
    return ", ".join(listed) or "none declared"


def external_step_line(entry: Mapping[str, Any]) -> str:
    """One declared external step in a line: "external step clean the survey (declared, entry 7, run outside
    PyMetrix): stata -b do prepare.do · inputs survey-raw.csv (SHA-256 …) · outputs survey.csv (SHA-256 …)"."""
    data = entry.get("data", {}) if isinstance(entry.get("data"), Mapping) else {}
    parts = [f"external step {data.get('name') or '?'} (declared, entry {entry.get('seq')}, run outside PyMetrix)"
             + (f": {data['command']}" if data.get("command") else "")]
    parts.append(f"inputs {_files(data.get('inputs'))}")
    parts.append(f"outputs {_files(data.get('outputs'))}")
    if data.get("note"):
        parts.append(f"note: {data['note']}")
    return " · ".join(parts)


def _distribution_list(chain: Any, digest: str) -> list[str] | None:
    for entry in chain.entries:
        env = entry.get("data", {}).get("environment") if isinstance(entry.get("data"), dict) else None
        if isinstance(env, dict) and env.get("lock", {}).get("sha256") == digest and env.get("distributions"):
            return list(env["distributions"])
    return None


def environment_changes(before: Mapping[str, Any], after: Mapping[str, Any], chain: Any = None,
                        limit: int = 12) -> list[str]:
    """What differs from ``before`` to ``after`` (two recorded environments): "numpy 2.5.5 → 2.6.0rc1", "Python
    3.12.14 → 3.13.1"; with ``chain``, other installed distributions are named from the lists it holds. Empty when
    the two are the same."""
    out: list[str] = []
    for key, label in (("implementation", "Python implementation"), ("python", "Python"), ("platform", "platform"),
                       ("machine", "machine")):
        if before.get(key) != after.get(key):
            out.append(f"{label} {before.get(key) or 'not recorded'} → {after.get(key) or 'not recorded'}")
    old, new = dict(before.get("packages") or {}), dict(after.get("packages") or {})
    for name in list(old) + [n for n in new if n not in old]:
        if old.get(name) != new.get(name):
            out.append(f"{name} {old.get(name) or 'not installed'} → {new.get(name) or 'not installed'}")
    lock_before, lock_after = (before.get("lock") or {}).get("sha256"), (after.get("lock") or {}).get("sha256")
    if lock_before and lock_after and lock_before != lock_after:
        lists = [env.get("distributions") or (_distribution_list(chain, digest) if chain is not None else None)
                 for env, digest in ((before, lock_before), (after, lock_after))]
        named: list[str] = []
        if all(lists):
            a = dict(item.split("==", 1) for item in lists[0] if "==" in item)
            b = dict(item.split("==", 1) for item in lists[1] if "==" in item)
            named = [f"{n} {a.get(n) or 'not installed'} → {b.get(n) or 'not installed'}"
                     for n in sorted(set(a) | set(b)) if a.get(n) != b.get(n) and n not in set(old) | set(new)]
            out += named[:limit] + ([f"and {len(named) - limit} other distribution(s)"] if len(named) > limit else [])
        if not named and not any(line.split(" ")[0] in set(old) | set(new) for line in out):
            out.append(f"installed distributions differ (lock {lock_before[:12]} → {lock_after[:12]})")
    return out


def unchanged_note(changes: list[str]) -> str:
    """ "; pymetrix and the recorder unchanged" when neither is among the changes (as ``environment_changes`` words
    them)."""
    if not changes:
        return ""
    names = {line.split(" ")[0] for line in changes}
    kept = [label for name, label in (("pymetrix", "pymetrix"), ("pymetrix-labbook", "the recorder")) if name not in names]
    return f"; {' and '.join(kept)} unchanged" if kept else ""


def summary(env: Mapping[str, Any] | None) -> str:
    """One environment in a line: "CPython 3.12.14 · Linux-…-x86_64 · numpy 2.5.5, pandas 3.1.2 … · lock 9c1e… (55)"."""
    if not env:
        return "environment not recorded"
    packages = ", ".join(f"{k} {v}" for k, v in (env.get("packages") or {}).items())
    lock = env.get("lock") or {}
    parts = [f"{env.get('implementation', '')} {env.get('python', '')}".strip(), env.get("platform", ""), packages,
             f"lock {lock['sha256'][:12]} ({lock.get('distributions', '?')} distributions)" if lock.get("sha256") else ""]
    return " · ".join(p for p in parts if p)


def environment_report(chain: Any, replay: Mapping[str, Any] | None = None) -> tuple[str, list[str], list[str]]:
    """The environment status of a lab book: (status, changes, lines). ``status`` is ``SAME`` (every recorded session
    and, with ``replay``, the environment replaying it alike), ``DIFFERS`` or ``UNSPECIFIED`` (no environment
    recorded: lab books written before environments were). ``changes`` names each difference ("numpy 2.5.5 →
    2.6.0rc1 (session 3f2a…, entry 8)"); ``lines`` describe each session. Differences are context: they never fail
    verification."""
    from .verify import describe_actor

    found = sessions(chain)
    lines: list[str] = []
    changes: list[str] = []
    previous: tuple[dict[str, Any], dict[str, Any]] | None = None
    for record in found:
        first, last = record["entries"]
        opened = f"opened at entry {record['opened']}" if record["opened"] is not None else "started"
        saves = ", ".join(map(str, record["saves"]))
        line = (f"Session {record['id']} (entries {first}–{last}): {opened} by "
                f"{describe_actor(record['by']) if record['by'] else 'not recorded'}")
        if record["declared"]:
            line += f"; declared author {record['declared']} (self-reported)"
        line += f"; saved at entr{'y' if len(record['saves']) == 1 else 'ies'} {saves}" if saves else "; not saved"
        if record["handover"]:
            line += f"; handover acknowledged at entry {', '.join(map(str, record['handover']))}"
        env = record["environment"]
        line += f"\n    environment: {summary(env)}"
        for declared in record["declared_environments"]:
            data = declared.get("data", {})
            lock = data.get("lock") or {}
            what = ", ".join(x for x in (data.get("python") and f"Python {data['python']}", data.get("platform"),
                                         ", ".join(f"{k} {v}" for k, v in (data.get("packages") or {}).items()),
                                         lock and f"lock {lock.get('file')} SHA-256 {lock.get('sha256', '')[:16]}…") if x)
            line += (f"\n    {data.get('stage', 'other')} environment (declared, entry {declared.get('seq')}, run outside "
                     f"PyMetrix): {what or 'no details'}")
        for step in record["external_steps"]:
            line += f"\n    {external_step_line(step)}"
        lines.append(line)
        if env is None:
            continue
        if previous is not None:
            moved = environment_changes(previous[1], env, chain)
            changes += [f"{c} (session {record['id']}, entry {record['environment_entry']})" for c in moved]
        previous = (record, env)
    if previous is None:
        return UNSPECIFIED, [], lines
    if replay is not None:
        changes += [f"{c} (this replay)" for c in environment_changes(previous[1], replay, chain)]
    unrecorded = [r for r in found if r["environment"] is None and (r["opened"] is not None or r["saves"])]
    if unrecorded:
        lines.append(f"environment not recorded for {len(unrecorded)} session(s)")
    return (DIFFERS if changes else SAME), changes, lines
