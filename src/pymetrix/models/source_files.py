"""Model files as read by an import step, so a project can keep them (Dynare ``.mod`` files and the files they
``@#include``, IRIS ``.model`` files).

A session step that reads a model file (Model > Import Dynare file, Import IRIS file, or ``read_mod(path)`` /
``read_iris(path)`` in code) records the text of every file it read, by path. ``save_project`` keeps those texts in
the project with their SHA-256, and opening the project reads the model from the copies, not the files: the project
opens where the files are missing or have moved, and gives the same model when they have changed since. If a file is
there and differs from the copy, the copy is still used, and the step says so (a warning, and a caution on the step);
``Session.refresh(name)`` (File > Refresh data...) reads the files again.

Readers call ``read_model_file(path)`` and ``model_file_exists(path)`` instead of reading the disk themselves. Other
steps that read a file the same way use them too (``read_source_file``, ``read_source_bytes``): a release calendar's
table, a FRED-MD file's transformation codes, an aggregation matrix's table, FRB/US XML and EViews program files.

A step can instead be linked to its file (Release calendar… from a table, Keep linked to the file): opening the project
then checks the file is there and has the SHA-256 recorded, and refuses to open otherwise (``LinkedFileChanged``)
rather than read the project's copy; ``load_project(path, changed_data="read")`` reads it as it is now, and
``Session.refresh(name)`` reads it again in a session.

A project that is not trusted (see ``pymetrix.commands.project``) is opened confined to itself
(``confined_to_project``): its steps read only the copies it keeps, the files on disk are neither read nor compared, and
a step that would read a file (or ask a data service) the project keeps no copy of raises ``ReadOutsideProject``, so
it stays pending, not run, until the user runs it.

A file a step read is kept under its path as the step named it, written the same way on every system
(``source_key``: forward slashes, ``D:/a/m.mod`` for ``D:\\a\\m.mod``), so a project saved on one system finds its copies
when opened on another. Projects saved before (pymetrix 0.1.0a26 and earlier) keyed them as the system that saved them
wrote the path; those keys are read the same way, so they are found too.
"""

from __future__ import annotations

import base64
import hashlib
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from ..errors import DataError

__all__ = ["LinkedFileChanged", "ModelFileChanged", "ReadOutsideProject", "SourceReads", "confined_to_project", "digest",
           "linked_files", "model_file_exists", "outside_reads_refused", "read_model_file", "read_source_bytes",
           "read_source_file", "reading_changed_files", "reading_model_files", "refuse_outside_read", "source_file_exists", "source_key"]


class ModelFileChanged(UserWarning):
    """A project's model file has changed on disk since the project was saved; the project's copy was used."""


class LinkedFileChanged(DataError):
    """A file a step is linked to (rather than kept a copy of) is missing, or has changed since the project was saved."""


class ReadOutsideProject(DataError):
    """Opening a project that is not trusted: a step would read a file, or ask a data service, outside the project
    (the project keeps no copy of it). The step is kept, not run, until the user runs it."""


def digest(text: str) -> str:
    """The SHA-256 of a model file's text (as read: UTF-8, universal newlines)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class SourceReads:
    """What the model readers read during one step: ``files`` (path -> text, in the order read), and the paths whose
    file on disk differs from the copy used (``changed``) or is missing (``missing``)."""

    pinned: Mapping[str, str] | None = None
    files: dict[str, str] = field(default_factory=dict)
    changed: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


_READS: ContextVar[SourceReads | None] = ContextVar("pymetrix_model_file_reads", default=None)
_LINKED: ContextVar[bool] = ContextVar("pymetrix_linked_source_files", default=False)
_READ_CHANGED: ContextVar[bool] = ContextVar("pymetrix_read_changed_source_files", default=False)
_CONFINED: ContextVar[bool] = ContextVar("pymetrix_confined_to_project", default=False)
_BINARY = "pymetrix-base64:"  # a binary file (an Excel or Parquet table) kept as text: this prefix, then its bytes in base64


@contextmanager
def linked_files(linked: bool = True) -> Iterator[None]:
    """Files read inside the block are linked to: when a project is opened, each must be unchanged (``LinkedFileChanged``
    otherwise), not read from the project's copy."""
    token = _LINKED.set(linked)
    try:
        yield
    finally:
        _LINKED.reset(token)


@contextmanager
def reading_changed_files(read: bool = True) -> Iterator[None]:
    """While a project is opened with ``changed_data="read"``: linked files that changed are read as they are now."""
    token = _READ_CHANGED.set(read)
    try:
        yield
    finally:
        _READ_CHANGED.reset(token)


@contextmanager
def confined_to_project(confined: bool = True) -> Iterator[None]:
    """While a project that is not trusted is opened: nothing outside the project is read (see the module's notes)."""
    token = _CONFINED.set(confined)
    try:
        yield
    finally:
        _CONFINED.reset(token)


def outside_reads_refused() -> bool:
    """Whether a project that is not trusted is being opened, so that nothing outside it may be read."""
    return _CONFINED.get()


def refuse_outside_read(what: str | Path) -> None:
    """Raise ``ReadOutsideProject`` if a project that is not trusted is being opened: ``what`` (a file, by its name, or
    a data service) is outside the project."""
    if _CONFINED.get():
        raise ReadOutsideProject(outside_reason(what))


def outside_reason(what: str | Path) -> str:
    """Why a step is not run while a project that is not trusted is opened: it reads ``what`` outside the project."""
    name = (Path(what).name or str(what)) if isinstance(what, Path) else str(what)
    return f"reads {name} outside the project, which is not trusted; run it to read it"


@contextmanager
def reading_model_files(pinned: Mapping[str, str] | None = None) -> Iterator[SourceReads]:
    """Record the model files read inside the block; with ``pinned`` (path -> text), read those paths from it, not
    from the disk."""
    reads = SourceReads(None if pinned is None else {source_key(k): v for k, v in pinned.items()})
    token = _READS.set(reads)
    try:
        yield reads
    finally:
        _READS.reset(token)


def source_key(path: str | Path) -> str:
    """The key a project keeps a file a step read under: its path as the step named it, with forward slashes, the same
    whichever system saves or opens the project (``/a/m.mod``, ``D:/a/m.mod``, ``model.mod``). ``Path(path)`` is not
    used: it would write a path saved on Linux with backslashes on Windows, and the project's copy would not be found.
    Keys saved by earlier releases (each system's own spelling) give the same key."""
    return str(PurePosixPath(os.fspath(path).replace("\\", "/")))




def _on_disk(path: str | Path) -> Path:
    """The file a recorded path names on this system: its text as written (a ``PureWindowsPath`` read on Linux is not
    re-spelt with forward slashes, which would name another file)."""
    return Path(os.fspath(path))


def model_file_exists(path: str | Path) -> bool:
    """Whether a model file can be read: on disk, or kept by the project being opened."""
    reads = _READS.get()
    if reads is not None and reads.pinned is not None and source_key(path) in reads.pinned:
        return True
    if _CONFINED.get():  # a project that is not trusted: only its own copies (the disk is not looked at)
        return False
    return _on_disk(path).is_file()


def read_model_file(path: str | Path) -> str:
    """A model file's text: the project's copy while a project's step is replayed (comparing it with the file, if
    the file is there), else the file's. A linked file (``linked_files``) must be unchanged instead."""
    return _read(path, _text_of)


def _text_of(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _bytes_of(path: Path) -> str:
    return _BINARY + base64.b64encode(path.read_bytes()).decode("ascii")


def _read(path: str | Path, reader: Any) -> str:
    key = source_key(path)
    reads = _READS.get()
    if reads is not None and reads.pinned is not None and key in reads.pinned:
        text = reads.pinned[key]
        if _CONFINED.get():  # a project that is not trusted: its copy, not compared with the disk
            if _LINKED.get():  # linked: the file itself, never the copy, so it is not read on opening
                refuse_outside_read(Path(key))
            reads.files.setdefault(key, text)
            return text
        file = _on_disk(path)
        now = None
        if file.is_file():
            try:
                now = reader(file)
            except (OSError, UnicodeDecodeError):
                now = None
        differs = now is None or digest(now) != digest(text)
        if differs and _LINKED.get():  # linked: the file as recorded, or (changed_data="read") as it is now; never the copy
            if not (_READ_CHANGED.get() and now is not None):
                what = "is missing" if not file.is_file() else "has changed since the project was saved"
                was = f"SHA-256 then {digest(text)[:12]}..." + ("" if now is None else f", now {digest(now)[:12]}...")
                raise LinkedFileChanged(
                    f"{file} {what} ({was}); the step is linked to the file, so the project's copy is not used. Restore the "
                    "file, or read it as it is now: open the project with load_project(path, changed_data='read'), or "
                    "refresh it in a session (File > Refresh data..., session.refresh(name))")
            text = now
        elif differs:
            (reads.missing if not file.is_file() else reads.changed).append(str(file))  # as this system writes it
    else:
        refuse_outside_read(Path(key))  # no copy in the project: not read while one that is not trusted is opened
        text = reader(_on_disk(path))
    if reads is not None:
        reads.files.setdefault(key, text)
    return text


def read_source_file(path: str | Path) -> str:
    """A text file a step reads (a release calendar's CSV, a FRED-MD file): as ``read_model_file``."""
    return read_model_file(path)


def read_source_bytes(path: str | Path) -> bytes:
    """A binary file a step reads (an Excel or Parquet table), kept and compared as ``read_model_file`` keeps text."""
    text = _read(path, _bytes_of)
    if not text.startswith(_BINARY):  # a copy kept as text
        return text.encode("utf-8")
    return base64.b64decode(text[len(_BINARY):])


def source_file_exists(path: str | Path) -> bool:
    """Whether a file a step reads can be read: on disk, or kept by the project being opened."""
    return model_file_exists(path)
