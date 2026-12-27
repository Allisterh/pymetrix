"""Projects: a session saved as one ``.pymx`` file (a zip archive).

Contents::

    manifest.json     format version, package version, saved time, objects
    commands.json     the steps: each command's stable ID, schema version and field values
    session.py        the same commands as a Python script
    data/<name>.parquet   every dataset the session started from (with metadata), as read: a selection
                          (Dataset.read(..., columns=, where=, span=)) is kept as selected, not the whole file;
                          one read with embed=False is not copied: the manifest's "references" keep its path and
                          fingerprint, and opening reads the file again, refusing if it has changed
    data/loads/<sha>.parquet  the data an earlier load step read, when the same name was loaded again later (a file
                          refreshed after a revision): each step's data is kept once by content, the manifest's
                          "loads" maps its SHA-256 to the file (the last load of a name is data/<name>.parquet) and
                          the step's "loaded" names it, so each step replays on the data it read
    vintages/<sha>.json   the vintages each vintage read (Vintages from ALFRED…, read_vintages) read, as it read them,
                      kept once by content: the manifest's "vintage_reads" maps the SHA-256 to the file and the step's
                      "vintages" names it, so opening restores them rather than reading the real-time database again
    opened/<n>.pymxr  every saved result an Open result step read (pymetrix.saved), and every vintage file an Import
                      vintages step read (pymetrix.vintage_files), as it was read
    sources/<n>.txt   every model file an import step read (a Dynare .mod and the files it @#includes, an IRIS
                      .model), as it was read; the manifest's "sources" maps each file's original path to its copy
                      and its SHA-256 (pymetrix.models.source_files)
    results/<step>.pkl    results of slow steps, so opening does not compute them again
    course/<n>/...    course material attached to the session: notes, notebooks and the files they use
    attachments/<key>/<name>  plugins' own files (``session.attachments``), kept as they are even without the plugin

Saving never silently replaces another session's save. A session remembers the revision of its project file (the
SHA-256 of its bytes) as it opened or last saved it; saving to that file again checks, under the file's save lock (a
``.<name>.lock`` file beside it, held only while checking and replacing), that the file on disk is still that revision.
If another session or process saved it meanwhile, the save is refused with ``ProjectChangedOnDisk``, the file is left as
it is, and the session keeps its unsaved changes: save them to another file, or open the file again for its latest
version (``overwrite=True`` replaces it regardless). A file that no longer exists is simply written; so is a new
project, a save to another file (Save As), and a copy (``as_copy=True``, an autosave), which never replaces the
session's own file.

The manifest's ``save_log`` lists every save of the project: when, by which pymetrix (its version and, from a
checkout of its source, the commit and whether the code differed from it: ``pymetrix.build``), and which observers that keep
a record of the work (a lab book plugin, see ``pymetrix.commands.events``) were active, so work done without them
shows as a gap.

Opening a project restores the embedded datasets and replays the commands,
which rebuilds every estimate, test and forecast exactly (random seeds are
fixed). Data are embedded so a project still opens when the original files
have moved or been revised; loads (Load data, Load from connector and typed
``Dataset.read``) are taken from the embedded copy, so data from a service comes
back as it was read, not as revised since; ``Session.refresh`` reads it again. Course
material is unpacked to a folder in the user's cache and added to the help,
so an assignment's data, commands and notes travel as one file.

Opening does only the work needed. Dead ends (steps whose results were later replaced or
deleted, and nothing current uses) stay in the history and the script but are not run.
Results of slow steps (``EXPENSIVE`` seconds or more) are saved with the project and taken
from there, without running their steps again, when you saved them (trusting a project's typed code does not
admit results someone else saved: those are computed again) and the project is opened by the same build of pymetrix: the same version and the same
source code of pymetrix and its first-party plugins (a build between releases keeps the last release's version).
Otherwise, in Manual calculation mode, slow steps (and the steps that use their results) are
deferred, unless a later step changes their inputs (they then run in their place): listed as not computed until ``session.compute()`` (the app's Compute); in Automatic
mode they run on opening. A step that uses results not computed yet waits with them, and steps saved deferred
(``Session.add(cmd, deferred=True)``) stay deferred in Manual mode, computed later against their inputs as they are at
their place. A deferred step whose inputs are missing is kept deferred with a note (``CommandRecord.note``), in either
mode: opening never fails because of a pending step. The calculation mode and which results are frozen are saved with the project
(replaying the steps in order gives a frozen result its frozen value).

Steps that write files outside the project (Export report, Save figure, Save round, a recorded ``fig.save(...)``:
``Command.writes_files``) never run on opening, whoever saved the project: they are kept as not run
(``Session.held``, with a note saying what they write) until run with ``Session.run_held``, to the file they name or
to another; the desktop asks where to write for a project you did not save.

Every archive is checked before anything in it is read: limits on its number of files and on their unpacked
sizes, and no file named by a path outside it (``pymetrix._archive``).

Steps typed in the Code or Immediate windows are Python, so they run on opening
only when the project is trusted (see ``pymetrix.trust``): projects you saved
yourself, or ones you chose to trust after reading their code
(``project_code(path)``; ``load_project(path, trust=True)``). Otherwise the data
and dialog steps are restored, and the typed code is kept but not run.

Nothing outside the project is read when it is opened unless it is trusted in the same way (its typed code trusted,
opened with ``trust=True``, or saved by you: projects remember the files and data services they read when you save
them). A project that is not trusted replays from the copies it keeps: the original data files are not looked at (so
there is no notice that one has changed), a model file's ``@#include`` is found only among the copies, and a step whose
file or data service the project keeps no copy of (data kept as a reference with ``embed=False``, a load the project
did not keep) is not run on opening: it is kept pending (``CommandRecord.deferred``, with a ``note`` naming what it
reads) until you run it (``session.compute()``, the app's Compute), which reads it.
"""

from __future__ import annotations

import hashlib
import io
import json
import warnings
import zipfile
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from .._archive import open_archive
from ..errors import ProjectChangedOnDisk, SpecificationError
from .._version import __version__
from .registry import COMMAND_IDS, COMMANDS, MigrationError, upgrade
from .session import (HELD_NOTE, USES_NOTE, CommandRecord, Session, _deferred, _mentioned, _wait_note, _waits_for, load_target,
                      vintage_target,
                      written_files)

EXPENSIVE = 2.0  # seconds: slower steps have their results saved with the project, and are deferred on opening in Manual mode

__all__ = ["SUFFIX", "ProjectChangedOnDisk", "ProjectCode", "ProjectTrustWarning", "load_project", "outside_reads", "project_code",
           "save_project"]


class ProjectTrustWarning(UserWarning):
    """A project was opened without running its typed code, because the code is not trusted."""


@dataclass(frozen=True)
class ProjectCode:
    """The typed code a project would run when opened, and whether it is trusted."""

    steps: tuple[str, ...]
    fingerprint: str
    trusted: bool
    # what it reads outside itself (files, model files, data services): their fingerprint, and whether opening may
    # read them (it is trusted: saved by this user, opened with trust=True, or its typed code trusted)
    reads_fingerprint: str = ""
    reads_trusted: bool = True

    @property
    def needs_trust(self) -> bool:
        return any(not _comment_only(s) for s in self.steps) and not self.trusted  # notes in comments run anyway

    @property
    def confined(self) -> bool:
        """Opening it reads nothing outside it: steps that would read a file or data service it keeps no copy of wait
        (``outside_reads``) until the project is trusted (``load_project(path, trust=True, approved=...,
        approved_reads=...)``) or the step is run."""
        return not self.reads_trusted


def _code_steps(commands: list[dict[str, Any]]) -> list[str]:
    """Typed code that replay would run (IPython-only syntax is recorded but never run)."""
    from .code import _python

    return [e["fields"]["code"] for e in commands if (e.get("id") == "pymetrix:run_code" or e.get("command") == "RunCode")
            and _python(e["fields"]["code"]) is not None]


def _comment_only(code: str) -> bool:
    """Whether typed code is only comments (a note on the steps): there is nothing in it to run, trusted or not."""
    from .code import _python

    module = _python(code)
    return module is not None and not module.body


def _entry(command: Any, call: Any = None) -> dict[str, Any]:
    """A step as saved: stable ID, schema version, class name (for people reading the file) and fields; for a dialog
    built on an API call, also that call (for readers and tools: opening a project replays the dialog's fields). A
    step whose plugin is missing is written back as it was read."""
    from .missing import MissingStep

    if isinstance(command, MissingStep):
        return {k: v for k, v in command.entry.items() if k not in ("seconds", "outputs", "dead", "deferred", "proposed_by", "agent")}
    entry = {"id": command.command_id, "version": command.schema_version, "command": type(command).__name__,
             "fields": asdict(command)}
    if call is not None and call is not command:
        entry["call"] = {"function": call.function, "version": call.version, "receiver": call.receiver,
                         "arguments": dict(call.arguments), "output": call.output}
    return entry


def project_code(path: str | Path) -> ProjectCode:
    """What typed code opening the project would run: read it before trusting the project. Pass its ``fingerprint``
    to ``load_project(path, trust=True, approved=...)``, so the code run is the code read."""
    from ..trust import code_fingerprint, is_trusted

    with open_archive(Path(path)) as z:
        commands = json.loads(z.read("commands.json"))
        manifest = json.loads(z.read("manifest.json"))
    steps = _code_steps(commands)
    fp = code_fingerprint(steps)
    trusted = not steps or is_trusted(fp)
    reads = _outside_fingerprint(commands, manifest)
    reads_trusted = (not _reads_outside(commands, manifest) or is_trusted(reads)
                     or (bool(steps) and is_trusted(fp)))  # as _outside_allowed decides on opening
    return ProjectCode(tuple(steps), fp, trusted, reads, reads_trusted)


def outside_reads(session: Session) -> list[tuple[int, str]]:
    """The steps opening left waiting because they read outside a project that is not trusted: (step number, what it
    reads) for each, as the History shows them. Trusting the project (opening it again with ``trust=True``) reads
    them; ``session.compute()`` runs them one by one."""
    out = []
    for i, record in enumerate(session.history, 1):
        note = record.note or ""
        if record.deferred and "outside the project" in note:
            what = note.removeprefix("not run on opening: ").removeprefix("reads ")
            out.append((i, what.split(" outside the project")[0]))
    return out

_NOT_RUN = "not run: the project's typed code is not trusted"

FORMAT_VERSION = 2  # 1: steps by class name (to October 2026); 2: by stable ID and schema version
SUFFIX = ".pymx"
_SAFE_NAME = __import__("re").compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")  # an attachment's key or file name: no paths


def _starting_points(session: Session) -> tuple[dict[str, Any], dict[str, Any]]:
    """Datasets replay cannot recreate, as they were before any command changed them:
    those placed in the session directly, and those read by Load data."""
    from ..data import Dataset

    placed = dict(session.initial)
    for name, obj in session.objects.items():  # objects added directly after the last command
        if name not in session.made and name not in placed:
            placed[name] = obj
    datasets = {n: o for n, o in placed.items() if isinstance(o, Dataset)}
    datasets.update(session.loaded)
    unsaved = sorted(n for n, o in placed.items() if not isinstance(o, Dataset))
    return datasets, {"not_saved": unsaved, "placed": sorted(n for n in datasets if n not in session.loaded)}


def _same_file(a: str | Path, b: str | Path) -> bool:
    import os

    try:
        return os.path.samefile(a, b)
    except OSError:  # one of them does not exist (yet)
        return os.path.normcase(str(Path(a).resolve())) == os.path.normcase(str(Path(b).resolve()))


def _changed_on_disk(session: Session, path: Path) -> None:
    """Refuse (``ProjectChangedOnDisk``) when ``path``, the session's own project file, is no longer the revision the
    session opened or last saved. A file that is not there (deleted) is not refused."""
    from .._atomic import file_digest

    expected = getattr(session, "_revision", None)
    try:
        found = file_digest(path)
    except FileNotFoundError:
        return
    if found != expected:
        raise ProjectChangedOnDisk(
            f"{path.name} changed on disk since this session opened or last saved it (another session or program saved "
            "it), so it was not replaced: the work saved there is kept, and so are your unsaved changes. Save them to "
            f"another file, or open {path.name} again for its latest version; save_project(session, path, "
            "overwrite=True) replaces it regardless.", path)


def save_project(session: Session, path: str | Path, as_copy: bool = False, overwrite: bool = False) -> Path:
    """Save the session as a project. ``as_copy=True`` writes a copy (an autosave) and leaves the session's own path
    and unsaved-changes flag as they were.

    Saving to the session's own project file is refused (``ProjectChangedOnDisk``, the file left as it is and the
    session unchanged) when the file changed on disk since the session opened or last saved it: another session or
    process saved it. Save to another file instead, or open the file again; ``overwrite=True`` replaces it regardless,
    losing what was saved there since. A new session, a save to another file and a file that no longer exists are
    written without the check."""
    path = Path(path)
    if path.suffix != SUFFIX:
        path = path.with_suffix(SUFFIX)
    guarded = (not as_copy and not overwrite and session.path is not None
               and getattr(session, "_revision", None) is not None and _same_file(session.path, path))
    if guarded:  # before observers record a save (a lab book's "saved" entry) that is not going to happen
        _changed_on_disk(session, path)
    kept = {k: dict(v) for k, v in session.attachments.items()}
    try:
        return _save(session, path, as_copy, guarded)
    except BaseException:  # not saved after all (another session saved in between, or the write failed): the
        session.attachments = kept  # attachments as they were, so observers can tell their "saving" did not happen
        raise


def _save(session: Session, path: Path, as_copy: bool, guarded: bool) -> Path:
    """``save_project`` from the "saving" event on."""
    session._emit("saving", path=str(path), detail={"as_copy": as_copy})  # observers may update their attachments now
    attachments = _attachments(session)
    from .events import recorders

    from ..build import build_info

    save_log = [*session.save_log, {"saved": datetime.now().astimezone().isoformat(timespec="seconds"), "pymetrix": __version__,
                                    **build_info(), "recorders": recorders(), **({"copy": True} if as_copy else {})}]
    needed = dict(zip(map(id, session.history), session.needed()))
    records = [r for r in session.history if r.ok or r.skipped or r.pruned or r.deferred]
    roots, info = _starting_points(session)
    references = _references(roots)
    roots = {n: ds for n, ds in roots.items() if n not in references}
    root_files = {name: _parquet_bytes(ds) for name, ds in roots.items()}
    loads, step_loads = _step_loads(records, needed, roots, root_files)
    vintage_reads, step_vintages = _step_vintage_reads(records, needed)
    cache = _cache(session, records, needed)
    manifest = {
        "format_version": FORMAT_VERSION,
        "package_version": __version__,
        "saved": datetime.now().isoformat(timespec="seconds"),
        "datasets": sorted(roots),
        "placed": info["placed"],  # datasets put into the session directly rather than loaded
        "objects": sorted(session.objects),
        "not_saved": info["not_saved"],  # objects that neither data nor commands can rebuild
        "courses": [{"name": _course_name(folder), "dir": f"course/{i}"} for i, folder in enumerate(session.courses)],
        "plugins": _plugins_used(records),  # who provides the steps, so a missing plugin can be named on opening
        "mode": session.mode,
        "frozen": sorted(session.frozen & set(session.objects)),
        "working_sets": {k: v for k, v in session.working_sets.items() if k in session.objects},  # the app's view of large datasets
        "report_outline": session.report_outline,  # the report being put together
        "save_log": save_log,  # every save: when, by which pymetrix, with which recorders active
    }
    if attachments:
        manifest["attachments"] = {key: sorted(files) for key, files in attachments.items()}
    if references:
        manifest["references"] = references  # large data kept as a reference (Dataset.read(..., embed=False)), not a copy
    opened = _opened(session, records)
    if opened:
        manifest["opened"] = {p: f"opened/{i}.pymxr" for i, p in enumerate(opened)}  # copies of the saved results opened
    from ..models.source_files import digest

    sources = dict(session.sources)
    if sources:  # copies of the model files read, with their original paths and hashes: opening reads these
        manifest["sources"] = {p: {"file": f"sources/{i}.txt", "sha256": digest(text)} for i, (p, text) in enumerate(sources.items())}
    texts = {sha: text for sha, text in session.source_texts.items()
             if any(sha in r.sources.values() for r in records) and sha not in {digest(t) for t in sources.values()}}
    if sources or texts:  # every version a step read, once each: those not already kept as a path's last version
        last = {info["sha256"]: info["file"] for info in manifest.get("sources", {}).values()}
        manifest["source_texts"] = {**last, **{sha: f"sources/v{i}.txt" for i, sha in enumerate(texts)}}
    if loads:  # each load step's data as it read it, once each by content (the last of each name is data/<name>.parquet)
        manifest["loads"] = {sha: file for sha, (file, _) in loads.items()}
    if vintage_reads:  # each vintage read's vintages, once each by content
        manifest["vintage_reads"] = {sha: file for sha, (file, _) in vintage_reads.items()}
    commands = [_saved_entry(r, needed.get(id(r), False), step_loads.get(id(r)), step_vintages.get(id(r))) for r in records]
    if cache:
        from ..trust import code_fingerprint

        manifest["cache"] = {"package_version": __version__, "build": _build(), "steps": {str(i): f"results/{i}.pkl" for i in cache},
                             "fingerprint": code_fingerprint([hashlib.sha256(b).hexdigest() for _, b in sorted(cache.items())])}
    from .._atomic import LockTimeout, file_digest, replacing

    def check(target: Path) -> None:  # under the file's save lock, just before replacing it
        if guarded:
            _changed_on_disk(session, target)

    try:
        with replacing(path, None if as_copy else check) as written:  # the whole archive first: a failed save leaves the previous copy as it was
            _write_archive(written, session, manifest, commands, root_files, {**loads, **vintage_reads}, cache, opened, sources, texts,
                           attachments)
            revision = file_digest(written)
    except LockTimeout as exc:
        raise ProjectChangedOnDisk(f"{exc}: it was not replaced, and your unsaved changes are kept", path) from None
    if not as_copy:
        session.path = path
        session.dirty = False
        session.save_log = save_log
        session._revision = revision
    _trust_own_code(session, records, path)
    _trust_own_destinations(records, path)
    _trust_own_references(session, commands, manifest, path)
    if cache:
        from ..trust import remember

        remember(manifest["cache"]["fingerprint"], f"{path.name} (saved results)")
    return path


def _write_archive(written: Path, session: Session, manifest: dict[str, Any], commands: list[Any], root_files: dict[str, bytes],
                   loads: dict[str, Any], cache: dict[int, bytes], opened: dict[str, bytes], sources: dict[str, str],
                   texts: dict[str, str], attachments: dict[str, dict[str, bytes]]) -> None:
    """The project archive, written to ``written``."""
    with zipfile.ZipFile(written, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
        z.writestr("commands.json", json.dumps(commands, indent=2))
        z.writestr("session.py", session.script())
        for name, blob in root_files.items():
            z.writestr(f"data/{name}.parquet", blob)
        for file, blob in loads.values():
            if blob is not None:  # not already written as a dataset's own file
                z.writestr(file, blob)
        for i, blob in cache.items():
            z.writestr(f"results/{i}.pkl", blob)
        for p, blob in opened.items():
            z.writestr(manifest["opened"][p], blob)
        for p, text in sources.items():
            z.writestr(manifest["sources"][p]["file"], text.encode("utf-8"))
        for sha, text in texts.items():
            z.writestr(manifest["source_texts"][sha], text.encode("utf-8"))
        for i, folder in enumerate(session.courses):
            for file in _course_files(Path(folder)):
                z.write(file, f"course/{i}/{file.relative_to(folder).as_posix()}")
        for key, files in attachments.items():
            for name, blob in files.items():
                z.writestr(f"attachments/{key}/{name}", blob)


def _references(roots: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Datasets read with ``embed=False``: kept in the project as the file's path and fingerprint (the selection is in
    the load step), not as a copy of the data."""
    out = {}
    for name, ds in roots.items():
        request = ds.meta.vintage if isinstance(ds.meta.vintage, dict) else {}
        if request.get("policy") == "file" and request.get("embed") is False and request.get("fingerprint"):
            out[name] = {"path": request["path"], "source": request.get("source"), "fingerprint": request["fingerprint"]}
    return out


def _outside_fingerprint(commands: list[Any], manifest: dict[str, Any]) -> str:
    """A fingerprint of what a project reads outside itself: its steps (their files and data services), the files it
    keeps as references, and the copies it keeps in their place."""
    from ..trust import code_fingerprint

    keep = ("references", "loads", "sources", "opened")
    return code_fingerprint(["outside reads", json.dumps(json.loads(json.dumps(commands)), sort_keys=True),
                             json.dumps(json.loads(json.dumps({k: manifest.get(k) for k in keep})), sort_keys=True)])


def _reads_outside(commands: list[Any], manifest: dict[str, Any]) -> bool:
    """Whether a project may have anything outside itself to read when opened: any step may (a load, a model file, a
    file a step reads), or files it refers to."""
    return bool(commands or manifest.get("references"))


def _trust_own_references(session: Session, commands: list[Any], manifest: dict[str, Any], path: Path) -> None:
    """A project saved by this user reads its files when opened again: remember what it reads outside itself. Not when
    the session was opened from a project that was not trusted (its saves, autosaves too, stay untrusted)."""
    from ..trust import remember

    if not session._untrusted_open and _reads_outside(commands, manifest):
        remember(_outside_fingerprint(commands, manifest), f"{path.name} (files it reads)")


def _outside_allowed(path: Path, manifest: dict[str, Any], commands: list[Any], trust: bool | None) -> bool:
    """Whether opening may read files and data services outside the project (the files its copies were read from, to
    say whether they changed; files kept as references; model files not kept; data a load step kept no copy of): only
    when trusted, as typed code is (``trust=True``, its typed code trusted, or saved by this user). ``trust=False``
    (its typed code is not run) still reads them for a project this user saved."""
    from ..trust import code_fingerprint, is_trusted, remember

    if trust is True:
        if _reads_outside(commands, manifest):
            remember(_outside_fingerprint(commands, manifest), f"{path.name} (files it reads)")
        return True
    if is_trusted(_outside_fingerprint(commands, manifest)):
        return True
    steps = _code_steps(commands)
    return trust is None and bool(steps) and is_trusted(code_fingerprint(steps))


def _check_references(path: Path, manifest: dict[str, Any], changed_data: str, outside: bool = True) -> None:
    """Files a project refers to (rather than embeds) must be there, unchanged: otherwise opening would compute other
    numbers without saying so. ``changed_data="read"`` reads them as they are now. A project that is not trusted
    (``outside=False``) does not look at them: the steps that read them are kept pending."""
    from ..errors import DataError
    from ..io.selection import fingerprint

    if changed_data not in ("refuse", "read"):
        raise SpecificationError(f"changed_data is 'refuse' or 'read', not {changed_data!r}")
    for name, ref in (manifest.get("references", {}) if outside else {}).items():
        file = Path(ref["path"])
        if not file.exists():
            raise DataError(f"{path.name}: dataset {name} is kept as a reference to {file}, which does not exist; put the "
                            "file back there to open the project")
        if changed_data == "refuse" and fingerprint(file) != ref["fingerprint"]:
            raise DataError(f"{path.name}: dataset {name} is kept as a reference to {file}, which has changed since the "
                            "project was saved, so its results would change; restore the file, or open the project with "
                            "load_project(path, changed_data='read') to read the file as it is now")


def _attachments(session: Session) -> dict[str, dict[str, bytes]]:
    """The plugins' files to save, checked: plain names, and bytes."""
    out: dict[str, dict[str, bytes]] = {}
    for key, files in session.attachments.items():
        if not _SAFE_NAME.fullmatch(str(key)):
            raise SpecificationError(f"an attachment's key is a plain name (letters, digits, '_', '.', '-'): {key!r}")
        for name, blob in files.items():
            if not _SAFE_NAME.fullmatch(str(name)):
                raise SpecificationError(f"an attachment's file name is a plain name, with no folders: {key}/{name!r}")
            if not isinstance(blob, (bytes, bytearray)):
                raise SpecificationError(f"attachment {key}/{name} must be bytes, not {type(blob).__name__}")
        if files:
            out[str(key)] = {str(n): bytes(b) for n, b in files.items()}
    return out


def _read_attachments(z: zipfile.ZipFile, manifest: dict[str, Any]) -> dict[str, dict[str, bytes]]:
    """The plugins' files a project keeps (plain files: no trust needed, as nothing in them runs)."""
    out: dict[str, dict[str, bytes]] = {}
    for key, names in manifest.get("attachments", {}).items():
        if not _SAFE_NAME.fullmatch(str(key)):
            continue
        out[key] = {n: z.read(f"attachments/{key}/{n}") for n in names if _SAFE_NAME.fullmatch(str(n))}
    return out


def _opened(session: Session, records: list[CommandRecord]) -> dict[str, bytes]:
    """The files the project's Open result and Import vintages steps read (saved results; vintage archives), as
    read: the project opens without the files."""
    from .builtin import OpenResult
    from .nowcast_tools import ImportVintages

    paths = dict.fromkeys(r.command.path.strip() if isinstance(r.command, ImportVintages) else r.command.path
                          for r in records if isinstance(r.command, (OpenResult, ImportVintages)))
    return {p: session.opened[p] for p in paths if p in session.opened}


def _parquet_bytes(ds: Any) -> bytes:
    from ..io.parquet import write_parquet

    buffer = io.BytesIO()
    write_parquet(ds, buffer)
    return buffer.getvalue()


def _step_loads(records: list[CommandRecord], needed: dict[int, bool], roots: dict[str, Any],
                root_files: dict[str, bytes]) -> tuple[dict[str, tuple[str, bytes | None]], dict[int, str]]:
    """The data each load step read (``CommandRecord.loaded``), so a step replays against the data it used even when
    the same name was loaded again later (a file reloaded after a revision): ``(sha -> (archive file, bytes to write,
    None when the file is a dataset's own data/<name>.parquet), id(record) -> sha)``. Each content is kept once, by the
    SHA-256 of its Parquet bytes. Steps not replayed (dead ends) and data kept as a reference to its file are left out."""
    by_object = {id(ds): name for name, ds in roots.items()}
    out: dict[str, tuple[str, bytes | None]] = {}
    keys: dict[int, str] = {}
    for r in records:
        if r.loaded is None or not r.ok or r.pruned or not needed.get(id(r), False) or load_target(r.command) is None:
            continue
        if _references({"_": r.loaded}):
            continue  # read with embed=False: the step reads its file again, checked by its fingerprint
        root = by_object.get(id(r.loaded))
        blob = root_files[root] if root is not None else _parquet_bytes(r.loaded)
        sha = hashlib.sha256(blob).hexdigest()
        if sha not in out:
            same = next((n for n, b in root_files.items() if b == blob), None)
            out[sha] = (f"data/{same}.parquet", None) if same is not None else (f"data/loads/{sha[:16]}.parquet", blob)
        keys[id(r)] = sha
    return out, keys


def _vintage_json(obj: Any) -> bytes | None:
    """A vintage read's result as the project keeps it (a table, or tables by series), or None when it is neither."""
    from ..vintages import VintageTable

    if isinstance(obj, VintageTable):
        content: dict[str, Any] = {"table": obj.to_dict()}
    elif isinstance(obj, dict) and obj and all(isinstance(v, VintageTable) for v in obj.values()):
        content = {"tables": {str(k): v.to_dict() for k, v in obj.items()}}
    else:
        return None
    return json.dumps({"format": 1, **content}, sort_keys=True).encode("utf-8")


def _vintage_object(blob: bytes) -> Any:
    from ..vintages import VintageTable

    content = json.loads(blob)
    if "table" in content:
        return VintageTable.from_dict(content["table"])
    return {k: VintageTable.from_dict(v) for k, v in content["tables"].items()}


def _step_vintage_reads(records: list[CommandRecord], needed: dict[int, bool]) -> tuple[dict[str, tuple[str, bytes]], dict[int, str]]:
    """The vintages each vintage read read (``CommandRecord.loaded``), by the SHA-256 of their JSON: ``(sha -> (archive
    file, bytes), id(record) -> sha)``. Dead ends are left out."""
    out: dict[str, tuple[str, bytes]] = {}
    keys: dict[int, str] = {}
    for r in records:
        if r.loaded is None or not r.ok or r.pruned or not needed.get(id(r), False) or vintage_target(r.command) is None:
            continue
        blob = _vintage_json(r.loaded)
        if blob is None:
            continue
        sha = hashlib.sha256(blob).hexdigest()
        out.setdefault(sha, (f"vintages/{sha[:16]}.json", blob))
        keys[id(r)] = sha
    return out, keys


def _read_vintage_reads(z: zipfile.ZipFile, manifest: dict[str, Any], path: Path) -> dict[str, Any]:
    """The vintages each vintage read read, by SHA-256 (the manifest's "vintage_reads"), checked."""
    out = {}
    for sha, name in manifest.get("vintage_reads", {}).items():
        blob = z.read(name)
        if hashlib.sha256(blob).hexdigest() != sha:
            raise SpecificationError(f"{path.name}: the project's copy {name} of the vintages a step read is damaged (its "
                                     "SHA-256 does not match the one saved)")
        out[sha] = _vintage_object(blob)
    return out


def _saved_entry(record: CommandRecord, needed: bool, loaded: str | None = None, vintages: str | None = None) -> dict[str, Any]:
    entry = _entry(record.command, record.call)
    if loaded:  # a load step: the SHA-256 of the data it read (the manifest's "loads" names the file)
        entry["loaded"] = loaded
    if vintages:  # a vintage read: the SHA-256 of the vintages it read (the manifest's "vintage_reads" names the file)
        entry["vintages"] = vintages
    entry["seconds"] = round(record.seconds, 3)
    entry["outputs"] = list(record.outputs)
    if record.pruned or not needed:
        entry["dead"] = True
    if record.deferred:
        entry["deferred"] = True
    if record.random_generator != "pcg64":  # the default is not written: projects saved before it existed used it
        entry["random_generator"] = record.random_generator
    if record.proposed_by:
        entry["proposed_by"] = record.proposed_by
    if record.agent:
        entry["agent"] = record.agent
    if record.sources:  # the model files the step read: path -> SHA-256 of the version (manifest "source_texts")
        entry["sources"] = dict(record.sources)
    return entry


def _cache(session: Session, records: list[CommandRecord], needed: dict[int, bool]) -> dict[int, bytes]:
    """Pickled results to save, by step: those of slow steps, still current."""
    import pickle

    out: dict[int, bytes] = {}
    for i, r in enumerate(records):
        if not r.ok or r.typed or not needed.get(id(r), False):
            continue
        current = {n: session.objects[n] for n in r.outputs if n in session.objects and session.versions.get(n) == r.writes.get(n)}
        if not current or r.seconds < EXPENSIVE:
            continue
        if any(getattr(obj, "needs_backend", False) for obj in current.values()):
            continue  # it needs a library's own object, which projects never contain: computed again on opening
        try:
            out[i] = pickle.dumps(current, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:  # noqa: BLE001 - a result that cannot be saved is computed again on opening
            continue
    return out


def _trust_own_code(session: Session, records: list[CommandRecord], path: Path) -> None:
    """Code that ran in this session is the user's own: trust the saved project's code."""
    from ..trust import code_fingerprint, remember

    if any(r.skipped for r in records):
        return
    steps = _code_steps([_entry(r.command) for r in records])
    if steps:
        remember(code_fingerprint(steps), path.name)


def _destinations(records: list[CommandRecord]) -> list[str]:
    """The files the steps that write files (exports) write, step by step: what ``_trust_own_destinations`` remembers."""
    return [json.dumps([r.command.command_id, list(written_files(r.command))]) for r in records
            if not r.pruned and written_files(r.command)]


def _trust_own_destinations(records: list[CommandRecord], path: Path) -> None:
    """Exports that ran in this session are the user's own: remember where they write, so reopening the project
    runs them there when asked (``Session.run_held``) without asking where. Not while one is still held: a project
    someone else saved keeps asking until each of its exports has been run here."""
    from ..trust import code_fingerprint, remember

    written = _destinations(records)
    if written and not any(r.held for r in records):
        remember(code_fingerprint(["files written", *written]), f"{path.name} (files its exports write)")


def load_project(path: str | Path, trust: bool | None = None, changed_data: str = "refuse",
                 approved: str | None = None, approved_reads: str | None = None) -> Session:
    """Open a project: restore its data and replay its steps.

    ``trust``: None (default) runs the typed code only if it is trusted; True runs it and
    trusts it from now on; False never runs it. Code that is not run is kept in the
    history, marked as not run, and saved again with the project. ``approved``: the fingerprint of the code that was
    read and approved (``project_code(path).fingerprint``); if the file's code is no longer that code, opening is
    refused (``SpecificationError``) rather than running code nobody read. ``approved_reads`` does the same for what
    it reads outside itself (``project_code(path).reads_fingerprint``): with ``trust=True``, a project whose steps,
    references or kept copies changed since is refused rather than trusted to read files nobody saw listed.

    Results saved with the project are used only when this user saved them (their fingerprint is remembered when
    saving): trusting a project's code never admits its saved results, so those of a project someone else saved are
    computed again. Steps that write files outside the project (exports: a report, a figure, a forecast store) are
    never run on opening, whoever saved it: they are kept as not run (``Session.held``) until run with
    ``Session.run_held``.

    ``changed_data``: a dataset kept as a reference to its file (``Dataset.read(..., embed=False)``) is read from the
    file again; "refuse" (the default) raises ``DataError`` if the file's fingerprint differs from the one saved,
    "read" reads it as it is now. The same goes for a file a step is linked to (a release calendar kept linked to its
    table): "refuse" raises ``LinkedFileChanged`` if it is missing or its SHA-256 differs, "read" reads it as it is."""
    from ..figures import set_figure_defaults, set_house_style

    set_house_style(None)  # a project's house style is the one its own steps set
    set_figure_defaults(reset=True)  # and so are its figure defaults (gaps): its steps record any it set
    from ..trust import code_fingerprint, is_trusted, remember

    from ..io.parquet import read_parquet

    from .._atomic import file_digest

    path = Path(path)
    # the revision opened, read before the archive: a save in between makes a later save of this session refused (safe),
    # never accepted over work it did not see
    revision = file_digest(path) if path.is_file() else None
    with open_archive(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        if manifest.get("format_version", 1) > FORMAT_VERSION:
            raise SpecificationError(f"{path.name} was saved by a newer version of pymetrix ({manifest.get('package_version', '?')}); "
                             f"upgrade pymetrix to open it")
        commands = json.loads(z.read("commands.json"))
        steps = _code_steps(commands)
        fingerprint = code_fingerprint(steps)
        if approved is not None and fingerprint != approved:
            raise SpecificationError(f"{path.name}: its typed code is not the code that was read before opening it (the "
                                     "file changed since): read its code again before trusting it")
        if trust is True and approved_reads is not None and _outside_fingerprint(commands, manifest) != approved_reads:
            raise SpecificationError(f"{path.name}: what it reads outside itself is not what was listed before trusting "
                                     "it (the file changed since): look again before trusting it")
        outside = _outside_allowed(path, manifest, commands, trust)  # read files and data services outside it?
        _check_references(path, manifest, changed_data, outside)
        datasets = {name: read_parquet(io.BytesIO(z.read(f"data/{name}.parquet"))) for name in manifest.get("datasets", [])}
        loads = _read_loads(z, manifest, path, datasets)  # each load step's data as read (projects saved before: none)
        vintage_reads = _read_vintage_reads(z, manifest, path)  # each vintage read's vintages (projects saved before: none)
        course_dirs = _unpack_courses(z, manifest.get("courses", []))
        opened = {p: z.read(name) for p, name in manifest.get("opened", {}).items()}  # plain files: no trust needed
        sources = _read_sources(z, manifest, path)  # model files as read (projects saved before kept only their paths)
        source_texts = _read_source_texts(z, manifest, path)  # and every version a step read
        attachments = _read_attachments(z, manifest)
        cache = _usable_cache(z, manifest, path, trust)
    code = [s for s in steps if not _comment_only(s)]  # a note in comments runs (it does nothing) whether trusted or not
    run_code = not code or (is_trusted(fingerprint) if trust is None else trust)
    if steps and trust is True:
        remember(fingerprint, path.name)
    if code and not run_code:
        warnings.warn(ProjectTrustWarning(
            f"{path.name}: {len(code)} step(s) of typed code were not run, because the project's code is not trusted. "
            "Read it with project_code(path).steps; to run it, open the project with load_project(path, trust=True)."), stacklevel=2)
    from ..output import quiet_show
    from ..plugins import load

    load("commands")
    from ..models.source_files import confined_to_project, reading_changed_files

    # linked files that changed: refused, or read as now; not trusted: nothing outside the project is read
    with quiet_show(), reading_changed_files(changed_data == "read"), confined_to_project(not outside):
        session = _replay(path, manifest, commands, datasets, course_dirs, run_code, cache, opened, attachments, sources,
                          source_texts, loads, vintage_reads)
    session._revision = revision  # saving it again checks the file is still this revision (ProjectChangedOnDisk)
    return session


def _read_loads(z: zipfile.ZipFile, manifest: dict[str, Any], path: Path, datasets: dict[str, Any]) -> dict[str, Any]:
    """The data each load step read, by the SHA-256 of its Parquet bytes (the manifest's "loads"), checked; one that is
    also a dataset's own file is that dataset."""
    from ..io.parquet import read_parquet

    out = {}
    for sha, name in manifest.get("loads", {}).items():
        blob = z.read(name)
        if hashlib.sha256(blob).hexdigest() != sha:
            raise SpecificationError(f"{path.name}: the project's copy {name} of the data a load step read is damaged (its "
                                     "SHA-256 does not match the one saved)")
        own = name[len("data/"):-len(".parquet")] if name.startswith("data/") and name.count("/") == 1 else None
        out[sha] = datasets[own] if own in datasets else read_parquet(io.BytesIO(blob))
    return out


def _read_sources(z: zipfile.ZipFile, manifest: dict[str, Any], path: Path) -> dict[str, str]:
    """The model files a project keeps, by original path, checked against their saved SHA-256."""
    from ..models.source_files import digest

    out = {}
    for original, info in manifest.get("sources", {}).items():
        text = z.read(info["file"]).decode("utf-8")
        if info.get("sha256") and digest(text) != info["sha256"]:
            raise SpecificationError(f"{path.name}: the project's copy of the model file {original} is damaged (its SHA-256 "
                                     "does not match the one saved)")
        out[original] = text
    return out


def _read_source_texts(z: zipfile.ZipFile, manifest: dict[str, Any], path: Path) -> dict[str, str]:
    """Every version of the model files the project's steps read, by SHA-256 (projects saved before 0.1.0a25 keep
    only each path's last version, in "sources")."""
    from ..models.source_files import digest

    out = {}
    for sha, name in manifest.get("source_texts", {}).items():
        text = z.read(name).decode("utf-8")
        if digest(text) != sha:
            raise SpecificationError(f"{path.name}: the project's copy {name} of a model file is damaged (its SHA-256 does not "
                                     "match the one saved)")
        out[sha] = text
    return out


def _build() -> str:
    """The source code that computed saved results: a hash of pymetrix's own modules and those of the first-party
    plugins loaded (``pymetrix_*``). Saved results are reused only by the same build, so a build between releases,
    which keeps the last release's version, does not restore a release's results beside steps it recomputes."""
    global _BUILD
    if _BUILD is None:
        import sys

        roots = sorted({Path(m.__file__).parent for name, m in list(sys.modules.items())
                        if (name == "pymetrix" or (name.startswith("pymetrix_") and "." not in name)) and getattr(m, "__file__", None)})
        h = hashlib.sha256()
        for root in roots:
            for f in sorted(root.rglob("*.py")):
                h.update(f"{root.name}/{f.relative_to(root).as_posix()}".encode())
                h.update(hashlib.sha256(f.read_bytes()).digest())
        _BUILD = h.hexdigest()
    return _BUILD


_BUILD: str | None = None


def _usable_cache(z: zipfile.ZipFile, manifest: dict[str, Any], path: Path, trust: bool | None) -> dict[str, bytes]:
    """The saved results, if they may be used: saved by this build of pymetrix, and by this user (unpickling runs
    code): their fingerprint was remembered when this user saved them. Trusting the project's typed code
    (``trust=True``) does not admit them: that approves the code read, not results nobody can read. ``trust=False``
    never uses them."""
    from ..trust import code_fingerprint, is_trusted

    info = manifest.get("cache")
    if not info or trust is False or info.get("package_version") != __version__ or info.get("build") != _build():
        return {}  # results saved by other code: a build between releases keeps the last release's version
    blobs = {step: z.read(name) for step, name in info.get("steps", {}).items()}
    fingerprint = code_fingerprint([hashlib.sha256(b).hexdigest() for _, b in sorted(blobs.items(), key=lambda kv: int(kv[0]))])
    if fingerprint != info.get("fingerprint") or not is_trusted(fingerprint):
        return {}  # damaged, or not saved by this user: computed again
    return blobs


def _replay(path: Path, manifest: dict[str, Any], commands: list[Any], datasets: dict[str, Any], course_dirs: list[Path],
            run_code: bool = True, cache: dict[str, bytes] | None = None, opened: dict[str, bytes] | None = None,
            attachments: dict[str, dict[str, bytes]] | None = None, sources: dict[str, str] | None = None,
            source_texts: dict[str, str] | None = None, loads: dict[str, Any] | None = None,
            vintage_reads: dict[str, Any] | None = None) -> Session:
    session = Session()
    session.opened.update(opened or {})  # Open result steps read these copies, not the files
    from ..models.source_files import source_key

    # and model imports these copies of the model files, keyed the same whichever system saved the project
    session.sources.update({source_key(p): text for p, text in (sources or {}).items()})
    session.source_texts.update(source_texts or {})  # each step the version it read
    session.attachments = {k: dict(v) for k, v in (attachments or {}).items()}  # before the steps: observers may read them
    session.save_log = list(manifest.get("save_log", []))
    session._opening = True
    from ..models.source_files import outside_reads_refused

    session._untrusted_open = outside_reads_refused()  # opened confined to the project: its saves stay untrusted
    session._step_loads = dict(loads or {})  # load steps replay the data each read (CommandRecord.loaded)
    session._step_vintages = dict(vintage_reads or {})  # and vintage reads the vintages each read
    try:
        _replay_steps(session, path, manifest, commands, datasets, course_dirs, run_code, cache)
    finally:
        session._opening = False
        session._step_loads = {}
        session._step_vintages = {}
    session._emit("opened", path=str(path), records=tuple(session.history))
    return session


def _replay_steps(session: Session, path: Path, manifest: dict[str, Any], commands: list[Any], datasets: dict[str, Any],
                  course_dirs: list[Path], run_code: bool, cache: dict[str, bytes] | None) -> None:
    mode = manifest.get("mode", "manual")
    frozen = set(manifest.get("frozen", []))
    cache = cache or {}
    deferred: set[str] = set()  # results of deferred steps: steps that use them wait too
    for name in manifest.get("placed", []):
        session.objects[name] = datasets[name]
        session.initial[name] = datasets[name]
    unavailable: set[str] = set()  # what steps that could not run would have made: steps using it cannot run either
    session.missing_plugins = {}
    session.removed_steps = {}
    from .._random import get_random_generator, set_random_generator

    before = get_random_generator()
    try:
        _replay_entries(session, path, manifest, commands, datasets, run_code, cache, mode, deferred, unavailable)
    finally:
        set_random_generator(before)  # opening a project leaves the user's own setting as it was
    from ..trust import code_fingerprint, is_trusted

    held = [r for r in session.history if r.held]
    session.trusted_destinations = not held or is_trusted(code_fingerprint(["files written", *_destinations(session.history)]))
    for folder in course_dirs:
        session.attach_course(folder)
    session.frozen = frozen & set(session.objects)
    session.working_sets = {k: v for k, v in manifest.get("working_sets", {}).items() if k in session.objects}
    session.report_outline = list(manifest.get("report_outline", []))
    session.mode = mode
    session.path = path
    session.dirty = False
    session._undo.clear()  # an opened project starts afresh: its replayed steps are not undone one by one


def _use_generator(entry: dict[str, Any], path: Path) -> None:
    """Replay a step with the random generator it was run with (saved with the step when not the default PCG64)."""
    from .._random import GENERATORS, set_random_generator

    name = entry.get("random_generator", "pcg64")
    if name not in GENERATORS:
        warnings.warn(f"{path.name}: a step was run with the random generator {name!r}, which this pymetrix does not have; "
                      "it is replayed with PCG64, so its random draws differ", stacklevel=3)
        name = "pcg64"
    set_random_generator(name)


def _replay_entries(session: Session, path: Path, manifest: dict[str, Any], commands: list[Any], datasets: dict[str, Any],
                    run_code: bool, cache: dict[str, bytes], mode: str, deferred: set[str], unavailable: set[str]) -> None:
    """The steps of a project, replayed in order (see ``_replay_steps``)."""
    commands = _revive_used(commands)
    for i, entry in enumerate(commands):
        first = len(session.history)
        # the model files as this step read them (keys as saved; _pinned_sources reads them the same on every system)
        session._step_sources = dict(entry.get("sources") or {}) or None
        try:
            _replay_entry(session, path, manifest, commands, datasets, run_code, cache, mode, deferred, unavailable, i, entry)
        finally:
            session._step_sources = None
        by = entry.get("proposed_by")
        if by and len(session.history) > first:  # the step an assistant proposed: marked again, as saved
            session.history[first] = replace(session.history[first], proposed_by=" ".join(str(by).split())[:60])
        agent = entry.get("agent")
        if agent and len(session.history) > first:  # the step an AI agent took: marked again, as saved
            session.history[first] = replace(session.history[first], agent=" ".join(str(agent).split())[:60])


def _revive_used(commands: list[Any]) -> list[Any]:
    """Steps saved as dead ends that a deferred step after them uses are run again on opening: projects saved by
    pymetrix 0.1.0a16 and earlier marked them dead (a deferred step had no recorded inputs), and the deferred step
    could then not run. Which objects a step uses is told from its saved fields, as ``_mentioned`` does."""
    import re

    out = [dict(e) for e in commands]
    queue = [j for j, e in enumerate(out) if e.get("deferred") and not e.get("dead")]
    while queue:
        j = queue.pop()
        text = json.dumps(out[j].get("fields", {}))
        made: dict[str, int] = {}  # each name -> the last step before j that makes it
        for k in range(j):
            made.update(dict.fromkeys(out[k].get("outputs", ()), k))
        for name, k in made.items():
            if out[k].get("dead") and re.search(rf"(?<![\w.]){re.escape(name)}(?!\w)", text):
                del out[k]["dead"]
                queue.append(k)
    return out


class SourceFileChanged(UserWarning):
    """Opening a project: a load step used the copy of the data saved in the project, and the file it was read from has
    changed since (its modification time, then its SHA-256, differ from those recorded when it was read)."""


def _source_changed(data: Any) -> str:
    """A notice when the file ``data`` was read from (its ``meta.vintage``) has changed since: a cheap check of its
    modification time first, then its SHA-256 when one was recorded; "" when unchanged, gone, or not a file, and when
    the project being opened is not trusted (the file is not looked at)."""
    from ..models.source_files import outside_reads_refused

    if outside_reads_refused():
        return ""
    vintage = dict(getattr(getattr(data, "meta", None), "vintage", None) or {})
    if vintage.get("policy") != "file" or vintage.get("embed") is False or not vintage.get("source"):
        return ""
    source = Path(str(vintage["source"]))
    try:
        if not source.is_file():
            return ""
        modified = datetime.fromtimestamp(source.stat().st_mtime).isoformat(timespec="seconds")  # noqa: DTZ006 - as Dataset.read records it
        if modified == vintage.get("modified"):
            return ""
        if vintage.get("sha256"):
            with source.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() == vintage["sha256"]:
                    return ""  # touched, not changed
    except OSError:
        return ""
    return (f"Using the saved copy: the source file has changed since import ({source.name}, read "
            f"{vintage.get('modified') or 'earlier'}, now modified {modified}); load it again to use the new data")


def _kept_file_changed(session: Session, command: Any) -> str:
    """A notice when the file a replayed step read from the project's copy (Import vintages, Open result:
    ``Session.opened``) differs on disk from that copy; "" when it is the same, gone, or not such a step, and when the
    project being opened is not trusted (the file is not looked at)."""
    from ..models.source_files import outside_reads_refused

    if outside_reads_refused():
        return ""
    file = str(getattr(command, "path", "") or "").strip()
    kept = session.opened.get(file) if file else None
    if kept is None:
        return ""
    source = Path(file)
    try:
        if not source.is_file() or (source.stat().st_size == len(kept) and source.read_bytes() == kept):
            return ""
    except OSError:
        return ""
    return (f"Using the saved copy: the source file has changed since import ({source.name}); import it again to use "
            "the new data")


def _outside_source(command: Any) -> str:
    """What a load step reads: its data service, or its file's name."""
    provider = str(getattr(command, "provider", "") or "").strip()
    if provider:
        return provider
    source = str(getattr(command, "path", "") or (getattr(command, "arguments", None) or {}).get("source", "") or "")
    if "://" in source:
        return source.partition("://")[0]
    return Path(source).name or "a file"


def _keep_unread(session: Session, stub: CommandRecord, what: str, deferred: set[str], reason: bool = False) -> bool:
    """Opening a project that is not trusted: keep a step that would read ``what`` outside the project pending (not
    run; ``session.compute()`` runs it, reading it), and say why. False, doing nothing, when the project is trusted.
    ``reason``: ``what`` is already the reason (``ReadOutsideProject``)."""
    from ..models.source_files import outside_reads_refused, outside_reason

    if not outside_reads_refused():
        return False
    session.history.append(_deferred(session, stub, note=f"not run on opening: {what if reason else outside_reason(what)}"))
    deferred |= set(stub.outputs)
    return True


def _replay_entry(session: Session, path: Path, manifest: dict[str, Any], commands: list[Any], datasets: dict[str, Any],
                  run_code: bool, cache: dict[str, bytes], mode: str, deferred: set[str], unavailable: set[str], i: int,
                  entry: dict[str, Any]) -> None:
    """One saved step, replayed (or kept unrun, or restored from the cache)."""
    import pickle

    from .code import RunCode

    _use_generator(entry, path)
    outputs, seconds = tuple(entry.get("outputs", ())), float(entry.get("seconds", 0.0))
    missing = _missing_step(entry, manifest)
    if missing is not None:  # its plugin is not here: kept, not run, saved again as it was
        session.history.append(CommandRecord(missing, missing.to_code(), ok=False, skipped=True, outputs=outputs, seconds=seconds,
                                             error=f"not run: {missing.reason}"))
        if missing.removed:  # pymetrix no longer has it: no plugin to install
            session.removed_steps.setdefault(missing.command_id if missing.command_id != "pymetrix:call"
                                             else str((entry.get("fields") or {}).get("function", "")), missing.reason)
        else:
            session.missing_plugins.setdefault(missing.plugin_label, missing.reason)
        unavailable |= set(outputs)
        return
    info, fields = _resolve(entry, manifest, path)
    command = info.cls(**fields)
    if entry.get("dead"):
        session.history.append(CommandRecord(command, command.to_code(), ok=False, pruned=True, outputs=outputs, seconds=seconds))
        return
    if str(i) in cache:
        record = session.restore(command, pickle.loads(cache[str(i)]), seconds)  # noqa: S301 - trusted: saved by this user
        kept = session._step_vintages.get(entry.get("vintages") or "") if vintage_target(command) else None
        if kept is not None:  # a vintage read keeps its copy, to be saved again
            session.history[-1] = replace(record, loaded=kept)
        return
    from ..errors import PluginUnavailable

    try:
        code = command.to_code()
    except (PluginUnavailable, ImportError) as exc:  # even writing its code needs a method that is missing or disabled
        session.history.append(CommandRecord(command, f"# not run: {exc}", ok=False, skipped=True, outputs=outputs, seconds=seconds,
                                             error=f"not run: {exc}"))
        session.missing_plugins.setdefault(str(exc).split(":")[0], str(exc))
        unavailable |= set(outputs)
        return
    stub = CommandRecord(command, code, ok=False, outputs=outputs, seconds=seconds)
    needs = _mentioned(stub, sorted(unavailable))
    if needs:  # it uses what a step from a missing plugin would have made
        session.history.append(replace(stub, skipped=True, error=f"not run: it uses {', '.join(sorted(needs))}, made by a step "
                                                                 "that could not run (its plugin is not available, it was "
                                                                 "removed from pymetrix, or its row condition was refused)"))
        unavailable |= set(outputs)
        return
    files = written_files(command)
    if files:  # it writes files outside the project (an export): never on opening; Session.run_held runs it
        record = _deferred(session, stub)
        note = HELD_NOTE.format(files=", ".join(Path(f).name or f for f in files))
        using = sorted(_mentioned(stub, sorted(deferred)))  # results waiting themselves: compute them first
        note += USES_NOTE.format(names=", ".join(using)) if using else ""
        session.history.append(replace(record, held=True, note=note + (f"; {record.note}" if record.note else "")))
        deferred |= set(outputs)
        return
    later = {n for e in commands[i + 1:] if not e.get("dead") for n in e.get("outputs", ())}
    added = bool(entry.get("deferred"))  # deferred where it was saved (Session.add, or deferred on opening, not computed)
    read_into = load_target(command)
    # the data this step read (projects saved before 0.1.0a25 keep only the last load of each name: that one)
    read = session._step_loads.get(entry.get("loaded") or "", datasets.get(read_into)) if read_into else None
    vintages_into = vintage_target(command)
    kept = session._step_vintages.get(entry.get("vintages") or "") if vintages_into else None  # the vintages it read
    if (_mentioned(stub, sorted(deferred))  # it uses results not computed yet: it cannot run in its place
            or (added and mode == "manual")  # computed later against its inputs as they are here (Session.compute)
            # a slow step is deferred, but not a slow load whose data the project keeps: the copy is taken, as below
            or (mode == "manual" and seconds >= EXPENSIVE and read is None and kept is None
                and not _mentioned(stub, sorted(later - set(outputs))))):
        # deferred for another reason (slow, or using a pending result), but if it reads what held steps write, that is
        # what it waits for, and its note says so, whatever the step took when it was saved
        waits = _waits_for(session.history, stub)
        session.history.append(_deferred(session, stub, note=_wait_note(session.history, waits) if waits else None))
        deferred |= set(outputs)
        return
    if added and (record := _deferred(session, stub)).note:  # Automatic mode, an input missing: kept, never an error
        session.history.append(record)
        deferred |= set(outputs)
        return
    if read is not None:
        # the embedded copy stands in for the original file or connector: the data as it was read
        session._remember_initial()
        session.objects[read_into] = session.loaded[read_into] = read
        session.made.add(read_into)
        # the version it wrote, so the step counts as needed when the project is saved again (not a dead end)
        version = session._snapshot()[read_into]
        changed = _source_changed(read)
        if changed:
            warnings.warn(SourceFileChanged(f"{path.name}: {read_into}: {changed}"), stacklevel=4)
        session.history.append(CommandRecord(command, command.to_code(), ok=True, writes={read_into: version}, outputs=(read_into,),
                                             call=command if type(command).__name__ == "Call" else None, loaded=read,
                                             cautions=(changed,) if changed else ()))
        return
    if kept is not None:  # the project's copy stands in for the real-time database: the vintages as they were read
        session.made.add(vintages_into)
        record = session.restore(command, {vintages_into: kept}, seconds)
        session.history[-1] = replace(record, loaded=kept)
        return
    waits = _waits_for(session.history, stub)
    if waits:  # it reads what held steps write (a comparison of rounds held saves write): it waits with them
        session.history.append(_deferred(session, stub, note=_wait_note(session.history, waits)))
        deferred |= set(outputs)
        return
    example = type(command).__name__ == "LoadExample" or getattr(command, "function", "") == "pymetrix:dataset.example"
    if read_into and not example and _keep_unread(session, stub, _outside_source(command), deferred):  # no copy: not read when untrusted
        return  # (an example, from a project saved without its copy, is installed with pymetrix: read as always)
    if not run_code and isinstance(command, RunCode) and command.replayable and not _comment_only(command.code):
        session.history.append(CommandRecord(command, command.to_code(), ok=False, error=_NOT_RUN, skipped=True))
        return
    from ..data.conditions import ConditionError, check_condition
    from ..matrix_expr import NotAllowed

    try:
        where = getattr(command, "where", None)  # a row condition: checked before the step's own validation sees it
        if isinstance(where, str) and where.strip():
            check_condition(where.strip())
        _check_matrix_expression(command, session)
        session.run(command)
        changed = _kept_file_changed(session, command)
        if changed and session.history and session.history[-1].command is command:  # it used the copy: say so, as a load does
            warnings.warn(SourceFileChanged(f"{path.name}: {', '.join(outputs) or type(command).__name__}: {changed}"), stacklevel=4)
            session.history[-1] = replace(session.history[-1], cautions=(*session.history[-1].cautions, changed))
    except Exception as exc:
        from ..errors import PluginUnavailable
        from ..models.source_files import ReadOutsideProject

        if isinstance(exc, ReadOutsideProject):  # not trusted: it reads outside the project, which keeps no copy
            if session.history and session.history[-1].command is command:
                session.history.pop()
            _keep_unread(session, stub, str(exc), deferred, reason=True)
            return
        if isinstance(exc, (PluginUnavailable, ImportError)):  # a method or library it needs is missing or disabled
            if session.history and session.history[-1].command is command:
                session.history.pop()
            session.history.append(CommandRecord(command, command.to_code(), ok=False, skipped=True, outputs=outputs, seconds=seconds,
                                                 error=f"not run: {exc}"))
            session.missing_plugins.setdefault(str(exc).split(":")[0], str(exc))
            unavailable |= set(outputs)
            return
        if isinstance(exc, (ConditionError, NotAllowed)):  # a row condition that could run code (or is not one), or a
            # matrix expression reaching beyond numerical work: kept, never run
            if session.history and session.history[-1].command is command:
                session.history.pop()
            session.history.append(CommandRecord(command, command.to_code(), ok=False, skipped=True, outputs=outputs,
                                                 seconds=seconds, error=f"not run: {exc}"))
            unavailable |= set(outputs)
            return
        host = _unreachable(exc)
        if host is not None:  # a read from a service that cannot be reached now: the project still opens
            if session.history and session.history[-1].command is command:
                session.history.pop()
            session.history.append(_deferred(session, stub, note=UNREACHABLE_NOTE.format(host=host, error=_first_line(exc))))
            deferred |= set(outputs)  # the steps that use it wait with it
            warnings.warn(StepNotRun(f"{path.name}: {', '.join(outputs) or type(command).__name__}: "
                                     + UNREACHABLE_NOTE.format(host=host, error=_first_line(exc))), stacklevel=4)
            return
        if run_code:
            raise
        # it may need objects the code that was not run would have made: keep it, unrun
        if session.history and session.history[-1].command is command:
            session.history.pop()
        session.history.append(CommandRecord(command, command.to_code(), ok=False, skipped=True,
                                             error=f"not run: {exc} (it may need typed code that was not run)"))


UNREACHABLE_NOTE = ("not run on opening: {host} could not be reached ({error}); the project keeps no copy of what it "
                    "read: reopen online or press Compute")


class StepNotRun(UserWarning):
    """A step could not run when the project was opened (a service it reads could not be reached): it is kept, not
    computed, with a note, and the project opens."""


def _unreachable(exc: BaseException) -> str | None:
    """The host a failed step could not reach, when the failure is the network's (a connection refused or timed out,
    no route, no name), found anywhere in the exception's chain; else None. "" when the host is not known."""
    import re
    import socket
    import urllib.error

    seen: set[int] = set()
    current: BaseException | None = exc
    network = False
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (ConnectionError, TimeoutError, socket.gaierror, socket.timeout, urllib.error.URLError)):
            network = True
            break
        current = current.__cause__ or current.__context__
    text = "; ".join(str(e) for e in (exc, current) if e is not None)
    if not network and "could not reach" not in text:
        return None
    found = re.search(r"could not reach ([A-Za-z0-9.-]+)", text)
    return found.group(1) if found else "a data service"


def _first_line(exc: BaseException) -> str:
    return (str(exc).strip().splitlines() or [type(exc).__name__])[0]


def _check_matrix_expression(command: Any, session: Session) -> None:
    """A matrix step's expression, checked before the step's own validation sees it: ``NotAllowed`` when it reaches
    beyond numerical work (the step is then kept, never run); any other problem is left to running it."""
    from ..matrix_expr import MATRIX_EXPRESSION, ExpressionError, NotAllowed, check_expression

    expression: Any = None
    if getattr(command, "function", None) == MATRIX_EXPRESSION:
        expression = (getattr(command, "arguments", None) or {}).get("expression")
    elif type(command).__name__ in ("DefineMatrix", "MatrixFrom", "EnterMatrix"):
        try:
            expression = command.expression if isinstance(command.expression, str) else command.expression()
        except Exception:  # noqa: BLE001 - not written yet (a grid that does not read): running it says why
            return
    if not isinstance(expression, str):
        return
    try:
        check_expression(expression, session.objects)
    except NotAllowed:
        raise
    except ExpressionError:
        return


def _plugins_used(records: list[CommandRecord]) -> dict[str, str]:
    from .missing import MissingStep

    used: dict[str, str] = {}
    for r in records:
        if isinstance(r.command, MissingStep):  # still needed by the project: keep naming it
            if r.command.plugin_name:
                used[r.command.plugin_name] = r.command.plugin_version
            continue
        info = COMMAND_IDS.get(r.command.command_id)
        if info is not None:
            used[info.plugin] = info.plugin_version
    return dict(sorted(used.items()))


def _missing_step(entry: dict[str, Any], manifest: dict[str, Any]) -> Any:
    """A placeholder for a saved step this installation cannot run (its plugin is not installed, or is disabled),
    or None when it can."""
    from .. import _macro
    from ..calls import API_CALLS
    from ..plugins import PluginInfo, is_disabled
    from .missing import MissingStep, removed_reason

    saved = manifest.get("plugins", {})

    def owner(prefix: str, identifier: str = "") -> tuple[str, str]:
        if _macro.owns(identifier):  # pymetrix's own until 0.1.0a25, now pymetrix-macro's: saved under pymetrix: IDs
            return _macro.PLUGIN, saved.get(_macro.PLUGIN, "")
        for n, v in saved.items():
            if PluginInfo(n, v).prefix.replace("-", "_") == prefix.replace("-", "_"):
                return n, v
        return f"pymetrix-{prefix}" if prefix and prefix != "pymetrix" else prefix, ""

    if "id" in entry:
        cid = entry["id"]
        if cid == "pymetrix:call":  # a recorded API call: its function must be installed
            function = (entry.get("fields") or {}).get("function", "")
            if function and function not in API_CALLS and removed_reason(function):  # removed from pymetrix itself
                return MissingStep(entry, "", "", removed_reason(function) or "", removed=True)
            if function and function not in API_CALLS:
                name, version = owner(function.partition(":")[0], function)
                why = "disabled" if is_disabled(name) else "not installed"
                return MissingStep(entry, name, version, f"{function} comes from {name}, which is {why}{_hint(name, why)}")
            return None
        if cid in COMMAND_IDS:
            return None
        if removed_reason(cid):  # removed from pymetrix itself, with no migration
            return MissingStep(entry, "", "", removed_reason(cid) or "", removed=True)
        name, version = owner(cid.partition(":")[0], cid)
    else:
        if _LEGACY_COMMANDS.get(entry["command"], entry["command"]) in COMMANDS:
            return None
        name, version = "", ""
    why = "disabled" if name and is_disabled(name) else "not installed"
    what = entry.get("id") or entry.get("command")
    return MissingStep(entry, name, version, f"the step {what} comes from {name or 'a plugin'}, which is {why}{_hint(name, why)}")


def _hint(name: str, why: str) -> str:
    if not name:
        return ""
    from .._macro import install_hint

    return ": enable it in Help → Plugins" if why == "disabled" else f": {install_hint(name)}"


def _resolve(entry: dict[str, Any], manifest: dict[str, Any], path: Path) -> tuple[Any, dict[str, Any]]:
    """The installed command for a saved step, and its fields brought up to the command's schema."""
    from ..plugins import PluginInfo

    fields = dict(entry["fields"])
    if "id" in entry:  # format 2
        cid, version = entry["id"], int(entry.get("version", 1))
        info = COMMAND_IDS.get(cid)
        if info is None:
            prefix = cid.partition(":")[0]
            saved = manifest.get("plugins", {})
            source = next((f"{n} {v}" for n, v in saved.items() if PluginInfo(n, v).prefix.replace("-", "_") == prefix), prefix)
            raise SpecificationError(f"{path.name} uses the step {cid} from {source}, which is not installed (a missing plugin?)")
    else:  # format 1: steps by class name, with the renames made since
        name = _LEGACY_COMMANDS.get(entry["command"], entry["command"])
        info = COMMANDS.get(name)
        if info is None:
            raise SpecificationError(f"{path.name} uses a command that is not installed: {entry['command']} (a missing plugin?)")
        for old, new in _LEGACY_FIELDS.get(name, {}).items():
            if old in fields:
                fields[new] = fields.pop(old)
        cid, version = info.id, 1
    try:
        return info, upgrade(cid, version, fields)
    except MigrationError as exc:
        raise SpecificationError(f"{path.name}: {exc}") from None


# Format-1 projects named steps by class; these renames happened before steps had IDs and schema
# versions. Later changes are migrations (see pymetrix.commands.registry.migration).
_LEGACY_COMMANDS = {"DefineGroup": "SelectSeries"}
_LEGACY_FIELDS = {name: {"group": "selection"} for name in ("DeriveEach", "FitEach", "TestEach")}

_SKIP = {".ipynb_checkpoints", "__pycache__", ".git"}


def _course_files(folder: Path) -> list[Path]:
    """Everything in a course folder except checkpoints, caches and hidden files."""
    return sorted(f for f in folder.rglob("*") if f.is_file() and not (_SKIP & set(f.relative_to(folder).parts))
                  and not any(part.startswith(".") for part in f.relative_to(folder).parts))


def _course_name(folder: str) -> str:
    from ..help import courses

    return next((c.name for c in courses() if str(c.path) == folder), Path(folder).name)


def course_cache() -> Path:
    """Where course material from projects is unpacked: one folder per distinct content."""
    import os
    import tempfile

    base = os.environ.get("PYMETRIX_CACHE") or os.path.join(tempfile.gettempdir(), "pymetrix")
    return Path(base) / "courses"


def _unpack_courses(z: zipfile.ZipFile, entries: list[dict[str, Any]]) -> list[Path]:
    """Unpack each course into the cache (reused when the content is unchanged); refuses paths that escape it."""
    import hashlib

    out = []
    for entry in entries:
        prefix = entry["dir"].rstrip("/") + "/"
        members = sorted(n for n in z.namelist() if n.startswith(prefix) and not n.endswith("/"))
        digest = hashlib.sha256()
        for name in members:
            digest.update(name.encode())
            digest.update(z.read(name))
        target = (course_cache() / f"{_slug(entry.get('name', 'course'))}-{digest.hexdigest()[:12]}").resolve()
        if not target.exists():
            import tempfile

            target.parent.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=f".{target.name}-", suffix=".partial", dir=target.parent))  # this unpack's own
            try:
                for name in members:
                    dest = (staging / name[len(prefix):]).resolve()
                    if not dest.is_relative_to(staging.resolve()):
                        raise SpecificationError(f"unsafe path in project: {name}")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(z.read(name))
            except BaseException:
                import shutil

                shutil.rmtree(staging, ignore_errors=True)
                raise
            _move_into_place(staging, target)
        out.append(target)
    return out


def _move_into_place(staging: Path, target: Path) -> None:
    """Rename the unpacked folder into place. On Windows, OneDrive and antivirus scanners briefly lock
    new files, so retry, then fall back to copying."""
    import shutil
    import time

    for attempt in range(5):
        try:
            staging.replace(target)
            return
        except PermissionError:
            if target.exists():  # another process (a second window) unpacked the same content
                shutil.rmtree(staging, ignore_errors=True)
                return
            time.sleep(0.2 * (attempt + 1))
    shutil.copytree(staging, target, dirs_exist_ok=True)
    shutil.rmtree(staging, ignore_errors=True)


def _slug(text: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "course"
