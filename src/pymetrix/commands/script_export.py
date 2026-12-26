"""A session's script, with the files it reads named at its top, and the script exported with those files.

``Session.script()`` writes the steps as Python. Above the first step it lists the files the steps read (data files,
model files, a release calendar's table, saved results) with their SHA-256 as read, and checks them
(``pymetrix.script_inputs.check_inputs``): the script stops if one is missing or has changed, rather than compute other
numbers than the project, which keeps its inputs as read.

``export_script(session, folder)`` (File > Export > Script with its inputs...) writes the script into a folder with
those inputs as the session (or the project it was opened from) keeps them: each dataset as read (a Parquet file), each
model file and table as the step read it, each saved result, the vintages each vintage read read. The script reads the copies, so it computes what the
project does, wherever the original files are and whatever they hold by then.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .session import CommandRecord, Session

__all__ = ["build_script", "export_script", "script_inputs"]

_IMPORT = "from pymetrix.script_inputs import check_inputs\n"
_HERE = ('import os\n'
         'if "__file__" in globals():  # the inputs are kept beside this script: read them from there\n'
         '    os.chdir(os.path.dirname(os.path.abspath(__file__)))\n')


def _scripted(session: Session) -> list[CommandRecord]:
    """The steps a script writes: those that ran (or were kept unrun, pruned or deferred) and have code."""
    return [r for r in session.history if (r.ok or r.skipped or r.pruned or r.deferred) and r.code.strip()]


def _source_bytes(text: str) -> bytes:
    """A kept source file's bytes (text as UTF-8; a binary file kept as base64 decoded)."""
    import base64

    from ..models.source_files import _BINARY

    return base64.b64decode(text[len(_BINARY):]) if text.startswith(_BINARY) else text.encode("utf-8")


def _what(record: CommandRecord) -> str:
    made = ", ".join(record.writes) or ", ".join(record.outputs)
    return f"read by the step making {made}" if made else f"read by {type(record.command).__name__}"


def _opened_paths(records: list[CommandRecord]) -> dict[int, str]:
    """The files Open result and Import vintages steps read (the session keeps their bytes), by step."""
    from .builtin import OpenResult
    from .nowcast_tools import ImportVintages

    out = {}
    for r in records:
        if isinstance(r.command, ImportVintages):
            out[id(r)] = r.command.path.strip()
        elif isinstance(r.command, OpenResult):
            out[id(r)] = r.command.path
    return out


def _read_by(session: Session, record: CommandRecord, name: str, records: list[CommandRecord]) -> Any:
    """The dataset a load step read (``CommandRecord.loaded``: each load's own, even when the same name was loaded
    again later). A step recorded without it (a failed load has none) falls back to the session's data under that name
    only when it is the last successful load of the name, which is what the session holds."""
    if record.loaded is not None:
        return record.loaded
    if not record.ok:
        return None
    from .session import load_target

    last = next((r for r in reversed(records) if r.ok and load_target(r.command) == name), None)
    return session.loaded.get(name) if last is record else None


def script_inputs(session: Session, records: list[CommandRecord] | None = None) -> dict[str, tuple[str, str]]:
    """The files the session's script reads: path (as the script names it) -> (SHA-256 as read, what reads it)."""
    from .session import load_target

    records = _scripted(session) if records is None else records
    out: dict[str, tuple[str, str]] = {}
    opened = _opened_paths(records)
    for r in records:
        name = load_target(r.command)
        data = _read_by(session, r, name, records) if name else None
        request = getattr(getattr(data, "meta", None), "vintage", None)
        if isinstance(request, dict) and request.get("policy") == "file" and request.get("sha256") and request.get("source"):
            out.setdefault(str(request["source"]), (str(request["sha256"]), f"data read into {name}"))
        for key, sha in (r.sources or {}).items():
            text = session.source_texts.get(sha)
            path = _literals(r.code, key)[0]  # as the step's code names it (kept under models.source_files.source_key)
            out.setdefault(path, (hashlib.sha256(_source_bytes(text)).hexdigest() if text is not None else sha, _what(r)))
        path = opened.get(id(r))
        if path and path in session.opened:
            out.setdefault(path, (hashlib.sha256(session.opened[path]).hexdigest(), _what(r)))
    return out


def _inputs_block(inputs: dict[str, tuple[str, str]]) -> str:
    if not inputs:
        return ""
    rows = "".join(f"    {path!r}: {sha!r},  # {what}\n" for path, (sha, what) in inputs.items())
    return ("# Input files: this script reads these files. Before its first step it checks each is there with the SHA-256 it\n"
            "# had when the step read it, and stops if one is missing or has changed. To run it on the files as they are\n"
            "# now: check=False below, or set PYMETRIX_SKIP_INPUT_CHECK=1. A project keeps these inputs as read: File > Export >\n"
            "# Script with its inputs... writes a folder holding them and a script that reads them.\n"
            "check_inputs({\n" + rows + "}, check=True)\n")


def build_script(session: Session, code_of: Callable[[CommandRecord], str] | None = None,
                 inputs: dict[str, tuple[str, str]] | None = None, preamble: str = "") -> str:
    """The session's script (``Session.script``): each step's code (``code_of``, default its recorded code), with the
    imports it needs and its input files (``inputs``, default ``script_inputs``) checked before the first step."""
    from .session import SCRIPT_HEADER, _engine_line, _not_run, _plugin_imports, _standard_imports

    records = _scripted(session)
    code_of = code_of or (lambda r: r.code)
    lines, using = [], "pcg64"
    for r in records:
        if r.random_generator != using:
            lines.append(f"set_random_generator({r.random_generator!r})  # the random generator these steps used")
            using = r.random_generator
        if r.proposed_by:
            lines.append(f"# proposed by {r.proposed_by} (an assistant); run from its dialog")
        if r.agent:
            lines.append(f"# taken by {r.agent} (an AI agent, through pymetrix's MCP server)")
        if r.held:  # an export kept unrun when the project was opened: the script writes it
            lines.append("# not run when the project was opened in the session (it writes files)")
        elif r.deferred:
            lines.append(f"# not computed yet in the session (deferred): {', '.join(r.outputs) or 'the step'}")
        code = code_of(r)
        lines.append(code if (r.ok or r.pruned or r.deferred) else _not_run(code, r.error))
    body = "\n".join(lines)
    inputs = script_inputs(session, records) if inputs is None else inputs
    block = _inputs_block(inputs)
    imports = _standard_imports(body) + SCRIPT_HEADER + _plugin_imports(body) + (_IMPORT if block else "") + _engine_line()
    return imports + preamble + block + "\n" + body + "\n"


def _literals(code: str, path: str) -> list[str]:
    """The string literals in ``code`` that name ``path`` (as the step wrote it: 'model.mod', './model.mod'...)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [path]
    from ..models.source_files import source_key

    found = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
             and n.value.strip() and source_key(n.value.strip()) == source_key(path)}
    return sorted(found) or [path]


def _relink(code: str, path: str, new: str) -> str:
    for literal in _literals(code, path):
        code = code.replace(repr(literal), repr(new))
    return code


def _bundle_loads(session: Session, records: list[CommandRecord], folder: Path, code: dict[int, str],
                  inputs: dict[str, tuple[str, str]]) -> set[int]:
    """Write the data each load step read (its own, ``CommandRecord.loaded``, as a project keeps it by step) into
    ``folder/inputs/data``, point the step's code at that copy and add the copy to ``inputs`` with its SHA-256. Each
    content is written once: a name loaded once (or always with the same data) is ``<name>.parquet``; a name loaded
    with different data is ``<name>-1.parquet``, ``<name>-2.parquet``... in the order first read, so each load of it
    reads its own version. Returns the steps bundled (by ``id``)."""
    from .project import _parquet_bytes
    from .session import load_target

    reads: list[tuple[CommandRecord, str, Any, bytes, str]] = []
    for r in records:
        name = load_target(r.command)
        data = _read_by(session, r, name, records) if name and r.ok else None
        if data is None:
            continue
        blob = _parquet_bytes(data)
        reads.append((r, name, data, blob, hashlib.sha256(blob).hexdigest()))
    versions: dict[str, list[str]] = {}
    for _, name, _, _, sha in reads:
        if sha not in versions.setdefault(name, []):
            versions[name].append(sha)
    files: dict[str, str] = {}  # SHA-256 of the data -> its copy (the same data loaded twice is kept once)
    for r, name, data, blob, sha in reads:
        if sha not in files:
            shas = versions[name]
            stem = name if len(shas) == 1 else f"{name}-{shas.index(sha) + 1}"
            target = folder / "inputs" / "data" / f"{stem}.parquet"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blob)
            files[sha] = target.relative_to(folder).as_posix()
            inputs[files[sha]] = (sha, f"data read into {name}")
        rel = files[sha]
        request = getattr(getattr(data, "meta", None), "vintage", None)
        source = request.get("source") if isinstance(request, dict) else None
        code[id(r)] = f"{name} = Dataset.read({rel!r})  # the data as read" + (f" from {source}" if source else "")
    return {id(r) for r, *_ in reads}


def _bundle_vintages(records: list[CommandRecord], folder: Path, code: dict[int, str],
                     inputs: dict[str, tuple[str, str]]) -> None:
    """Write the vintages each vintage read read (``CommandRecord.loaded``, as a project keeps them) into
    ``folder/inputs/vintages`` and point the step's code at that copy (``VintageTable.read``), so the script does not
    ask the real-time database: ``<name>.json``, or ``<name>-<series>.json`` for each series of a list, numbered
    ``<name>-1``, ``<name>-2``... when the same name was read with different vintages."""
    from ..vintages import VintageTable
    from .session import vintage_target

    def tables(obj: Any) -> dict[str | None, VintageTable] | None:
        if isinstance(obj, VintageTable):
            return {None: obj}
        if isinstance(obj, dict) and obj and all(isinstance(v, VintageTable) for v in obj.values()):
            return {str(k): v for k, v in obj.items()}
        return None

    reads = [(r, name, found) for r in records if r.ok and (name := vintage_target(r.command))
             and (found := tables(r.loaded)) is not None]
    blobs: dict[int, dict[str | None, bytes]] = {}
    versions: dict[str, list[str]] = {}
    for r, name, found in reads:
        blobs[id(r)] = {k: json.dumps({"format": 1, "table": t.to_dict()}, sort_keys=True).encode("utf-8") for k, t in found.items()}
        whole = hashlib.sha256(b"".join(blobs[id(r)].values())).hexdigest()
        if whole not in versions.setdefault(name, []):
            versions[name].append(whole)
    for r, name, found in reads:
        whole = hashlib.sha256(b"".join(blobs[id(r)].values())).hexdigest()
        stem = name if len(versions[name]) == 1 else f"{name}-{versions[name].index(whole) + 1}"
        paths = {}
        for key, blob in blobs[id(r)].items():
            target = folder / "inputs" / "vintages" / (f"{stem}.json" if key is None else f"{stem}-{key}.json")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blob)
            paths[key] = target.relative_to(folder).as_posix()
            inputs[paths[key]] = (hashlib.sha256(blob).hexdigest(), f"vintages read into {name}")
        asked = getattr(r.command, "series", None) or (getattr(r.command, "arguments", None) or {}).get("series")
        asked = ", ".join(asked) if isinstance(asked, (list, tuple)) else asked
        said = f"  # the vintages as read from {asked}" if isinstance(asked, str) and asked.strip() else "  # the vintages as read"
        if None in paths:
            code[id(r)] = f"{name} = VintageTable.read({paths[None]!r})" + said
        else:
            listed = ", ".join(f"{k!r}: VintageTable.read({p!r})" for k, p in paths.items())
            code[id(r)] = f"{name} = {{{listed}}}" + said


def export_script(session: Session, folder: str | Path) -> Path:
    """Write the session's script into ``folder`` (``session.py``) with the inputs it reads, as the session keeps them
    (File > Export > Script with its inputs...): ``inputs/data/<name>.parquet`` for each dataset read (the data as read
    by each load step: ``<name>-1.parquet``, ``<name>-2.parquet``... when the same name was loaded with different data),
    ``inputs/files/<n>/...`` for the model files and tables steps read (as each step read them, keeping their layout,
    so a Dynare file's ``@#include`` files are found), ``inputs/opened/<n>/...`` for saved results and vintage files,
    ``inputs/vintages/<name>.json`` for the vintages a step read from a real-time database (``VintageTable.read``).
    The script reads those copies (from its own folder, wherever that is moved) and checks them, so it computes what
    the project does. Returns the script's path."""
    from ..script_inputs import file_sha256

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    records = _scripted(session)
    code: dict[int, str] = {id(r): r.code for r in records}
    inputs: dict[str, tuple[str, str]] = {}
    bundled = _bundle_loads(session, records, folder, code, inputs)
    _bundle_vintages(records, folder, code, inputs)
    groups: dict[tuple[tuple[str, str], ...], int] = {}
    for r in records:  # model files and tables, as each step read them
        if not r.sources or id(r) in bundled:
            continue
        key = tuple(sorted(r.sources.items()))
        group = groups.setdefault(key, len(groups))
        paths = [os.path.abspath(p) for p, _ in key]
        root = os.path.commonpath([os.path.dirname(p) for p in paths])
        for (path, sha), full in zip(key, paths):
            text = session.source_texts.get(sha)
            if text is None:
                continue
            target = folder / "inputs" / "files" / str(group) / os.path.relpath(full, root)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_source_bytes(text))
            rel = target.relative_to(folder).as_posix()
            code[id(r)] = _relink(code[id(r)], path, rel)
            inputs[rel] = (file_sha256(target), _what(r))
    for i, (step, path) in enumerate(_opened_paths(records).items()):  # saved results and vintage files, as read
        if path not in session.opened:
            continue
        target = folder / "inputs" / "opened" / str(i) / Path(path).name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(session.opened[path])
        rel = target.relative_to(folder).as_posix()
        code[step] = _relink(code[step], path, rel)
        inputs[rel] = (file_sha256(target), "a saved result or vintage file, as read")
    body = "\n".join(code.values())
    # files the copies do not stand in for (a step whose data or file the session does not keep) are read, and checked, in place
    rest = {p: v for p, v in script_inputs(session, records).items() if repr(p) in body}
    text = build_script(session, lambda r: code[id(r)], {**inputs, **rest}, _HERE)
    path = folder / "session.py"
    path.write_text(text, encoding="utf-8")
    return path
