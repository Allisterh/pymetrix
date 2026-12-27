"""Zip archives read by pymetrix (projects, the results they keep, course material): checked before anything in them
is read into memory or unpacked, so a damaged or hostile file cannot fill the memory or the disk, nor name a file
outside itself (an absolute path, a drive, or ``..``). Plugins open archives through ``pymetrix.extension.open_archive``
(extension API 1.15)."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import IO

from .errors import SpecificationError

__all__ = ["MAX_MEMBERS", "MAX_MEMBER_SIZE", "MAX_RATIO", "MAX_TOTAL_SIZE", "check_archive", "open_archive"]

MAX_MEMBERS = 20_000  # files in one archive
MAX_MEMBER_SIZE = 2 * 1024**3  # bytes, one file unpacked
MAX_TOTAL_SIZE = 4 * 1024**3  # bytes, every file unpacked
MAX_RATIO = 1_100  # unpacked to packed size, for files over RATIO_FROM bytes (DEFLATE itself cannot go much over 1,000)
RATIO_FROM = 16 * 1024**2


def _escapes(name: str) -> bool:
    """A member's name that points outside the archive's own folder: absolute, on a drive, or through ``..``."""
    path = name.replace("\\", "/")
    return path.startswith("/") or (len(path) > 1 and path[1] == ":") or ".." in path.split("/")


def check_archive(z: zipfile.ZipFile, label: str) -> zipfile.ZipFile:
    """Refuse (``SpecificationError``) an archive with too many files, a file too large unpacked, too much in all, a
    file packed far more tightly than real data is, or a file named by a path outside the archive (absolute, on a
    drive, or through ``..``). ``label`` names it in the message. Returns ``z``."""
    members = z.infolist()
    if len(members) > MAX_MEMBERS:
        raise SpecificationError(f"{label} holds {len(members)} files, more than the {MAX_MEMBERS} pymetrix opens: it is "
                                 "damaged or not a pymetrix file")
    total = 0
    for info in members:
        if _escapes(info.filename):
            raise SpecificationError(f"{label}: {info.filename!r} names a path outside the archive: it is damaged or "
                                     "hostile")
        if info.file_size > MAX_MEMBER_SIZE:
            raise SpecificationError(f"{label}: {info.filename} would unpack to {info.file_size:,} bytes, more than the "
                                     f"{MAX_MEMBER_SIZE:,} pymetrix reads from one file in it")
        if info.file_size > RATIO_FROM and info.file_size > MAX_RATIO * max(info.compress_size, 1):
            raise SpecificationError(f"{label}: {info.filename} is packed {info.file_size // max(info.compress_size, 1):,} "
                                     "times smaller than it unpacks to, far more than real data: it is damaged or hostile")
        total += info.file_size
        if total > MAX_TOTAL_SIZE:
            raise SpecificationError(f"{label} would unpack to more than {MAX_TOTAL_SIZE:,} bytes in all, more than "
                                     "pymetrix opens")
    return z


# public as pymetrix.extension.open_archive (supported: keep its parameters)
def open_archive(file: str | Path | IO[bytes], label: str = "") -> zipfile.ZipFile:
    """``zipfile.ZipFile(file)``, checked before anything in it is read (``check_archive``: the number of files, their
    unpacked sizes, how tightly they are packed and that no path leads outside it); a file that is not a zip archive is
    refused too, each with a ``SpecificationError``."""
    label = label or (Path(file).name if isinstance(file, (str, Path)) else "the archive")
    try:
        z = zipfile.ZipFile(file)
    except zipfile.BadZipFile as exc:
        raise SpecificationError(f"{label} is not a pymetrix file ({exc})") from exc
    try:
        return check_archive(z, label)
    except BaseException:
        z.close()
        raise
