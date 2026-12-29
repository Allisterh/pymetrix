"""Publication deposits: an inventory that ties each table and figure to the workfile, and ``verify_submission``.

A deposit is the workfile (``study.pymx``) with the files a paper shows: tables (CSV), figures (PNG) and a figure's
point index. ``verify`` checks the workfile; nothing in it says which files go with it, or whether they still do. The
**inventory** (``SUBMISSION.json``, beside the files) says so. It names the workfile by its SHA-256 and its Lab Book
head, and lists each publication file with:

- its path (relative to the inventory's folder), kind (``table``, ``figure``, ``points``, ``report`` or ``file``),
  label ("Table 1", "Figure 1") and SHA-256;
- its archive scope: the workfile it cites (``"workfile": {"sha256", "labbook_head"}``), and ``citations``, one for
  each fit entry it uses, with the result's name, the entry's number **and hash**, and the terms used. Two coauthor
  forks can each have an entry 8 named ``headline``; the entry hash and the workfile digest tell them apart;
- the results it comes from and their lab-book entries;
- the numbers behind it, each tied to a result: ``{"result": "fit", "entry": 12, "entry_hash": "3f2a…",
  "quantity": "coef", "term": "y", "value": 0.749}``, with where it sits in a CSV (``"at": {"file", "row",
  "column"}``) when it was read from one. Quantities, by term: ``coef`` (a coefficient), ``se`` (its standard
  error), ``t`` (its test statistic), ``p`` (its p-value), ``ci_low`` and ``ci_high`` (its 95% confidence interval,
  as the fit's coefficient table gives them); and for the fit: ``nobs`` (N) and the statistics of its summary when it
  has them (``STATISTICS``: R², adjusted R², the regression's standard error, the residual sum of squares, the
  log-likelihood, AIC, BIC, Hannan-Quinn, the residual degrees of freedom and Durbin-Watson).

Writing it:

- ``export_submission(project)`` starts the inventory for a saved workfile, and runs its exports (figures saved with
  ``figure_of(...).save(...)``, reports): each is written into the deposit folder and inventoried with the results it
  reads and their numbers, with no further declaration.
- ``preview_submission(project)`` (or ``export_submission(..., dry_run=True)``) lists what ``export_submission`` would
  write, each file with its size and the citations and terms it carries, and the warnings (files in the deposit no
  inventory lists, files missing, an inventory it would refuse to replace or the declarations replacing it drops, a
  session with unsaved changes), and writes nothing: the exports run into a scratch folder.
- ``declare_output(inventory, path, ...)`` adds a file made outside pymetrix (by your own renderer). A CSV table's
  numbers are read from its own columns, named as the fixture's are (``model``/``result``, ``labbook_entry``,
  ``term``, ``coefficient``, ``se``/``hac_se``, ``t_stat``, ``p_value``, ``ci_low``/``ci_high``, ``n``/``nobs``,
  ``r2``, ``adj_r2``, ``aic``...; ``columns=`` maps others). A figure names its point
  index (``points="results/curve-points.csv"``), whose rows are its points, each with its source fit; the point
  index is inventoried too.

Checking it, ``verify_submission(folder or inventory)`` reports three statuses apart:

1. **Workfile replay:** ``verify`` of the workfile, which must also be the one inventoried (SHA-256 and head).
2. **Numerical output:** each recorded number recomputed from the replayed result (or, for fits no longer in the
   project, and without a replay, from the value the lab book recorded when the fit was made: its coefficients,
   standard errors and N, and the t statistics they give; the other quantities are then not checked), within a
   tolerance; for numbers read from a CSV, the file's cell too. Rendering (fonts, anti-aliasing) plays no part.
3. **Publication files:** each file's SHA-256 against the inventory. A pymetrix export whose bytes differ is run
   again into a scratch folder: a file the workfile makes again byte for byte "matches rerun". Nothing is written
   into the deposit.

The headline names what does not match: "Workfile verified. Figure 1 does not match the revised submission."
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from .verify import Verification
from ._beta import positional

__all__ = ["INVENTORY", "QUANTITIES", "STATISTICS", "Inventory", "OutputCheck", "SubmissionPreview",
           "SubmissionVerification", "declare_output", "export_submission", "preview_submission", "verify_submission"]

INVENTORY = "SUBMISSION.json"  # the inventory's file name, beside the publication files
FORMAT = "pymetrix-labbook submission"
VERSION = 1
TOLERANCE = {"rel": 1e-6, "abs": 1e-9}  # numbers recomputed match within rel * magnitude + abs; N exactly
TERM_QUANTITIES = ("coef", "se", "t", "p", "ci_low", "ci_high")  # by term, as a fit's coefficient table gives them
# the fit's summary statistics, by their keys in ``fit.stats``
STATISTICS = ("r2", "r2_adj", "se_regression", "ssr", "loglike", "aic", "bic", "hq", "df_resid", "durbin_watson")
QUANTITIES = (*TERM_QUANTITIES, "nobs", *STATISTICS)
_TABLE_COLUMNS = {"t": "statistic", "p": "p_value", "ci_low": "ci_low", "ci_high": "ci_high"}  # in fit.coefficients()
KINDS = ("table", "figure", "points", "report", "file")
MAX_INVENTORY = 64 * 1024 * 1024  # bytes: an inventory larger than this is refused unread

# the column names a CSV's numbers are read from (any letter case); ``columns=`` maps others. Single letters other than
# N are not read ("t" or "p" may be a time index or a price in a point index): map them with ``columns={"t": "t"}``
RESULT_COLUMNS = ("model", "result", "name", "fit")
ENTRY_COLUMNS = ("labbook_entry", "lab_book_entry", "entry")
TERM_COLUMNS = ("term", "coefficient_name", "variable", "regressor")
QUANTITY_COLUMNS = {"coefficient": "coef", "coef": "coef", "estimate": "coef", "se": "se", "hac_se": "se",
                    "std_err": "se", "stderr": "se", "standard_error": "se", "n": "nobs", "nobs": "nobs",
                    "tstat": "t", "t_stat": "t", "t_value": "t", "statistic": "t", "pvalue": "p", "p_value": "p",
                    "ci_low": "ci_low", "ci_lower": "ci_low", "lower_ci": "ci_low",
                    "ci_high": "ci_high", "ci_upper": "ci_high", "upper_ci": "ci_high",
                    "r2": "r2", "r_squared": "r2", "rsquared": "r2", "r2_adj": "r2_adj", "adj_r2": "r2_adj",
                    "adjusted_r2": "r2_adj", "se_regression": "se_regression", "ssr": "ssr", "loglike": "loglike",
                    "log_likelihood": "loglike", "llf": "loglike", "aic": "aic", "bic": "bic", "hq": "hq",
                    "df_resid": "df_resid", "durbin_watson": "durbin_watson", "dw": "durbin_watson"}
_FIGURES = {".png", ".pdf", ".svg", ".eps", ".jpg", ".jpeg", ".tif", ".tiff"}
_TABLES = {".csv", ".tsv", ".xlsx"}
_REPORTS = {".docx", ".html", ".md"}
_RERUN_OK = ("matches", "matches rerun")


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _relative(folder: Path, given: str | Path) -> str:
    """``given`` as a path inside ``folder``, in the inventory's form (POSIX, relative); ValueError if outside it."""
    path = Path(given)
    if not path.is_absolute():
        inside = (folder / path)
        path = inside if inside.exists() or not path.exists() else path.resolve()
    try:
        return path.resolve().relative_to(folder.resolve()).as_posix()
    except ValueError:
        raise ValueError(f"{given} is not inside the deposit folder {folder}") from None


def _inside(folder: Path, rel: Any) -> Path | None:
    """The file an inventory names, or None when the name is not a plain relative path inside the deposit (absolute,
    on a drive, or through ``..``): an inventory from someone else never makes the check read elsewhere."""
    if not isinstance(rel, str) or not rel.strip():
        return None
    posix, windows = PurePosixPath(rel), PureWindowsPath(rel)
    if posix.is_absolute() or windows.is_absolute() or windows.drive or ".." in posix.parts or ".." in windows.parts:
        return None
    return folder / posix


def _kind_of(path: str) -> str:
    suffix = PurePosixPath(path).suffix.lower()
    return "figure" if suffix in _FIGURES else "table" if suffix in _TABLES else "report" if suffix in _REPORTS else "file"


def _number(text: Any) -> float | None:
    try:
        value = float(str(text).strip())
    except (TypeError, ValueError):
        return None
    return value


def _coefficient_table(obj: Any) -> Any:
    """A fit's coefficient table (``fit.coefficients()``: term, estimate, std_error, statistic, p_value, ci_low,
    ci_high), or None when it has none."""
    table = getattr(obj, "coefficients", None)
    if not callable(table):
        return None
    try:
        frame = table()
    except Exception:  # noqa: BLE001 - a result without a coefficient table: those quantities are not checked
        return None
    columns = getattr(frame, "columns", ())
    return frame if "term" in columns else None


def _quantity(obj: Any, quantity: str, term: str | None, table: Any = None) -> float | None:
    """A quantity of a result in the session: by term, a coefficient, its standard error, t statistic, p-value or
    confidence interval; or N, or a statistic of the fit's summary. ``table``: its coefficient table, if read already."""
    if quantity == "nobs":
        nobs = getattr(getattr(obj, "provenance", None), "nobs", None)
        return float(nobs) if isinstance(nobs, int) else None
    if quantity in STATISTICS:
        stats = getattr(obj, "stats", None)
        value = stats.get(quantity) if isinstance(stats, Mapping) else None
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    params = getattr(obj, "params", None)
    names = list(getattr(params, "names", None) or [])
    if term is None or term not in names:
        return None
    if quantity in _TABLE_COLUMNS:
        table = _coefficient_table(obj) if table is None else table
        if table is None:
            return None
        rows = table[table["term"].astype(str) == term]
        try:
            return float(rows[_TABLE_COLUMNS[quantity]].iloc[0]) if len(rows) else None
        except (KeyError, TypeError, ValueError):
            return None
    values = getattr(params, "values" if quantity == "coef" else "se", None)
    try:
        return float(list(values)[names.index(term)])
    except (TypeError, ValueError, IndexError):
        return None


def _recorded(write: Mapping[str, Any], quantity: str, term: str | None) -> float | None:
    """A quantity as the lab book recorded it when the fit was made (estimates to 8 significant digits, and N), and
    the t statistic they give; None for the quantities it does not record (p-values, intervals, statistics)."""
    if quantity == "nobs":
        nobs = write.get("nobs")
        return float(nobs) if isinstance(nobs, int) else None
    if quantity not in ("coef", "se", "t"):
        return None
    pair = write.get("estimates", {}).get(term) if term is not None else None
    if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(x, (int, float)) for x in pair):
        return None
    if quantity == "t":
        return float(pair[0]) / float(pair[1]) if pair[1] else None
    return float(pair[0] if quantity == "coef" else pair[1])


def _close(a: float, b: float, quantity: str, tolerance: Mapping[str, Any]) -> bool:
    if quantity == "nobs":
        return a == b
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return math.isclose(a, b, rel_tol=float(tolerance.get("rel", TOLERANCE["rel"])),
                        abs_tol=float(tolerance.get("abs", TOLERANCE["abs"])))


def _writes_by_entry(chain: Any) -> dict[int, dict[str, Any]]:
    return {e["seq"]: e.get("data", {}).get("writes", {}) for e in chain.entries
            if e.get("event") in ("step", "failed") and isinstance(e.get("seq"), int)}


def _entry_hashes(chain: Any) -> dict[int, str]:
    return {e["seq"]: str(e.get("hash", "")) for e in chain.entries if isinstance(e.get("seq"), int) and e.get("hash")}


def _citations(values: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """What an output cites, one line for each fit entry: the result, its entry number and hash, and the terms used."""
    out: dict[tuple[Any, Any], dict[str, Any]] = {}
    for v in values:
        key = (v.get("result"), v.get("entry"))
        cite = out.setdefault(key, {"result": v.get("result"), "entry": v.get("entry"),
                                    "entry_hash": v.get("entry_hash"), "terms": []})
        if v.get("term") and v["term"] not in cite["terms"]:
            cite["terms"].append(v["term"])
    return list(out.values())


def _results_of(values: Iterable[Mapping[str, Any]]) -> tuple[list[str], list[int]]:
    names = list(dict.fromkeys(str(v["result"]) for v in values if v.get("result")))
    entries = sorted({v["entry"] for v in values if isinstance(v.get("entry"), int)})
    return names, entries


def csv_values(folder: Path, rel: str, *, term: str = "", columns: Mapping[str, str] | None = None,
               result_column: str = "", entry_column: str = "", term_column: str = "",
               current: Mapping[str, Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    """The numbers of a CSV table or point index, one for each numeric cell of a quantity column, each tied to the
    result its row names (and the lab-book entry, from its column or the result's current entry)."""
    file = _inside(folder, rel)
    if file is None or not file.is_file():
        raise ValueError(f"{rel}: no such file in the deposit")
    with file.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        header = [h for h in (reader.fieldnames or []) if h is not None]
        rows = list(reader)
    by_lower = {h.strip().lower(): h for h in header}

    def pick(given: str, defaults: Iterable[str], what: str, required: bool) -> str:
        if given:
            if given not in header:
                raise ValueError(f"{rel} has no column {given!r} ({what})")
            return given
        found = next((by_lower[d] for d in defaults if d in by_lower), "")
        if required and not found:
            raise ValueError(f"{rel} has no column naming the result ({', '.join(defaults)}): give result_column")
        return found

    result_col = pick(result_column, RESULT_COLUMNS, "the result", True)
    entry_col = pick(entry_column, ENTRY_COLUMNS, "the lab-book entry", False)
    term_col = pick(term_column, TERM_COLUMNS, "the term", False)
    if columns:
        quantities = {}
        for col, q in columns.items():
            if col not in header:
                raise ValueError(f"{rel} has no column {col!r}")
            if q not in QUANTITIES:
                raise ValueError(f"{q!r} is not a quantity: {', '.join(QUANTITIES)}")
            quantities[col] = q
    else:
        quantities = {h: QUANTITY_COLUMNS[h.strip().lower()] for h in header if h.strip().lower() in QUANTITY_COLUMNS}
    out: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        name = (row.get(result_col) or "").strip()
        if not name:
            continue
        entry: int | None = None
        if entry_col and _number(row.get(entry_col)) is not None:
            entry = int(float(row[entry_col]))
        elif current and name in current:
            entry = current[name].get("seq")
        row_term = ((row.get(term_col) or "").strip() if term_col else "") or term or None
        for col, q in quantities.items():
            value = _number(row.get(col))
            by_term = q in TERM_QUANTITIES
            if value is None or (by_term and row_term is None):
                continue
            item: dict[str, Any] = {"result": name, "quantity": q, "value": int(value) if q == "nobs" else value}
            if by_term:
                item["term"] = row_term
            if entry is not None:
                item["entry"] = entry
            item["at"] = {"file": rel, "row": i, "column": col}
            out.append(item)
    return out


def _result_values(obj: Any, name: str, entry: int | None) -> list[dict[str, Any]]:
    """The numbers of a result in the session: by term, each coefficient, standard error, t statistic, p-value and
    confidence interval it has; N; and the statistics of its summary it has."""
    out: list[dict[str, Any]] = []
    params = getattr(obj, "params", None)
    table = _coefficient_table(obj)
    for term in list(getattr(params, "names", None) or []):
        for q in TERM_QUANTITIES:
            value = _quantity(obj, q, str(term), table)
            if value is not None and math.isfinite(value):
                out.append({"result": name, "quantity": q, "term": str(term), "value": value})
    nobs = _quantity(obj, "nobs", None)
    if nobs is not None:
        out.append({"result": name, "quantity": "nobs", "value": int(nobs)})
    for q in STATISTICS:
        value = _quantity(obj, q, None)
        if value is not None and math.isfinite(value):
            out.append({"result": name, "quantity": q, "value": value})
    if entry is not None:
        for item in out:
            item["entry"] = entry
    return out


@dataclass
class Inventory:
    """A deposit's inventory (``SUBMISSION.json``): the workfile, and each publication file with what it comes from.
    ``Inventory.load(path)`` reads one; ``declare`` adds a file; ``save`` writes it."""

    path: Path
    data: dict[str, Any]

    @property
    def folder(self) -> Path:
        return self.path.parent

    @property
    def outputs(self) -> list[dict[str, Any]]:
        return self.data.setdefault("outputs", [])

    @property
    def stage(self) -> str:
        return str(self.data.get("stage") or "")

    @classmethod
    def load(cls, path: str | Path) -> Inventory:
        path = Path(path)
        if path.is_dir():
            path = path / INVENTORY
        if path.stat().st_size > MAX_INVENTORY:
            raise ValueError(f"{path} is larger than an inventory can be ({MAX_INVENTORY // 2**20} MB)")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise ValueError(f"{path} is not a pymetrix-labbook submission inventory")
        if not isinstance(data.get("version"), int) or data["version"] > VERSION:
            raise ValueError(f"{path} is inventory version {data.get('version')}; this pymetrix-labbook reads {VERSION}")
        if not isinstance(data.get("outputs", []), list) or not isinstance(data.get("workfile", {}), dict):
            raise ValueError(f"{path} is not a pymetrix-labbook submission inventory")
        return cls(path, data)

    @classmethod
    def create(cls, project: str | Path, folder: str | Path | None = None, *, stage: str = "",
               name: str = INVENTORY) -> Inventory:
        """A new inventory for a saved workfile, in ``folder`` (the workfile's own by default, which must hold it)."""
        from ._version import __version__
        from .audit import read_lab_book

        project = Path(project)
        folder = Path(folder) if folder is not None else project.parent
        chain = read_lab_book(project)
        data = {"format": FORMAT, "version": VERSION, "created": datetime.now(UTC).isoformat(timespec="seconds"),
                "labbook": __version__, "stage": stage,
                "workfile": {"path": _relative(folder, project), "sha256": _sha256(project),
                             "labbook_head": chain.head, "entries": len(chain.entries)},
                "tolerance": dict(TOLERANCE), "outputs": []}
        return cls(folder / name, data)

    def _chain(self) -> Any:
        from .audit import read_lab_book

        file = _inside(self.folder, self.data.get("workfile", {}).get("path"))
        if file is None or not file.is_file():
            raise ValueError("the inventory's workfile is not in the deposit")
        return read_lab_book(file)

    def _label(self, kind: str, path: str) -> str:
        if kind not in ("table", "figure", "report"):
            return path
        n = 1 + sum(1 for o in self.outputs if o.get("kind") == kind and o.get("path") != path)
        return f"{kind.capitalize()} {n}"

    def _put(self, output: dict[str, Any]) -> dict[str, Any]:
        for i, old in enumerate(self.outputs):
            if old.get("path") == output["path"]:
                self.outputs[i] = output
                return output
        self.outputs.append(output)
        return output

    def declare(self, path: str | Path, kind: str = "", *, label: str = "", results: Iterable[str] = (),
                values: Iterable[Mapping[str, Any]] | None = None, points: str | Path | None = None, term: str = "",
                columns: Mapping[str, str] | None = None, result_column: str = "", entry_column: str = "",
                term_column: str = "", made_by: str = "external", step: Mapping[str, Any] | None = None,
                _source: Path | None = None) -> dict[str, Any]:
        """Add (or replace) a publication file: ``path`` inside the deposit folder, of ``kind`` (from its extension by
        default), with its ``label``. Its numbers: ``values`` given (each ``{"result", "quantity", "term", "value"}``,
        optionally ``"entry"``), or read from the file itself for a CSV table, or from a figure's point index
        (``points``, a CSV inventoried as well). ``term``, ``columns`` ({column: quantity}) and the ``*_column``
        names say how to read a CSV whose columns are not named as ``csv_values`` expects. ``_source``: where the file's
        bytes are now, when not yet at ``path`` in the deposit (a preview's scratch folder)."""
        from .verify import _current_writes

        if _source is not None:
            rel, file = PurePosixPath(str(path).replace("\\", "/")).as_posix(), Path(_source)
        else:
            rel = _relative(self.folder, path)
            file = self.folder / rel
        if not file.is_file():
            raise ValueError(f"{rel}: no such file in the deposit")
        kind = kind or _kind_of(rel)
        if kind not in KINDS:
            raise ValueError(f"{kind!r} is not a kind of output: {', '.join(KINDS)}")
        old = next((o for o in self.outputs if o.get("path") == rel), {})
        label = label or old.get("label") or self._label(kind, rel)
        chain = self._chain()
        current = _current_writes(chain)
        reading = {"term": term, "columns": columns, "result_column": result_column, "entry_column": entry_column,
                   "term_column": term_column, "current": current}
        index = _relative(self.folder, points) if points is not None else ""
        if values is not None:
            numbers = []
            for v in values:
                item = dict(v)
                if item.get("quantity") not in QUANTITIES or not isinstance(item.get("value"), (int, float)):
                    raise ValueError(f"a value needs a result, a quantity ({', '.join(QUANTITIES)}) and a number: {v}")
                if "entry" not in item and item.get("result") in current:
                    item["entry"] = current[item["result"]].get("seq")
                numbers.append(item)
        elif index:
            numbers = csv_values(self.folder, index, **reading)
        elif rel.lower().endswith(".csv") and kind in ("table", "points"):
            numbers = csv_values(self.folder, rel, **reading)
        else:
            numbers = []
        hashes = _entry_hashes(chain)
        for item in numbers:  # each number cites the exact lab-book entry, by its hash: names and numbers can repeat
            if isinstance(item.get("entry"), int) and item["entry"] in hashes:
                item["entry_hash"] = hashes[item["entry"]]
        names, entries = _results_of(numbers)
        workfile = self.data.get("workfile", {})
        output: dict[str, Any] = {"path": rel, "kind": kind, "label": label, "sha256": _sha256(file),
                                  "bytes": file.stat().st_size, "made_by": made_by,
                                  "workfile": {"sha256": workfile.get("sha256"), "labbook_head": workfile.get("labbook_head")},
                                  "results": list(dict.fromkeys([*results, *names])), "entries": entries,
                                  "citations": _citations(numbers)}
        if step:
            output["step"] = dict(step)
        if index:
            output["points"] = index
        output["values"] = numbers
        self._put(output)
        if index and not any(o.get("path") == index for o in self.outputs):
            self.declare(index, "points", label=f"{label} point index", term=term, columns=columns,
                         result_column=result_column, entry_column=entry_column, term_column=term_column)
        return output

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path is not None else self.path
        target.write_text(json.dumps(self.data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        self.path = target
        return target


def _held_exports(session: Any) -> list[Any]:
    """The workfile's exports that write one file (not a forecast store's folder), with the file each names."""
    out = []
    for record in session.held():
        try:
            files = tuple(record.command.written_files()) if getattr(record.command, "writes_files", False) else ()
        except Exception:  # noqa: BLE001 - a step that cannot say where it writes is not exported
            files = ()
        if len(files) == 1 and PurePosixPath(files[0].replace("\\", "/")).suffix:  # one file (not a store's folder)
            out.append((record, files[0]))
    return out


def _export_destination(written: str) -> str:
    """Where an export goes in the deposit: the path it names, when relative and inside; else its file name."""
    posix = PurePosixPath(written.replace("\\", "/"))
    if posix.is_absolute() or PureWindowsPath(written).drive or ".." in posix.parts:
        return posix.name
    return posix.as_posix()


def _build(project: str | Path, folder: str | Path | None, *, stage: str, exports: bool, trust: bool | None,
           into: Path | None = None) -> Inventory:
    """The inventory ``export_submission`` writes (not saved), with the workfile's exports run into the deposit, or,
    with ``into``, into that scratch folder instead (a preview: nothing is written into the deposit)."""
    inventory = Inventory.create(project, folder, stage=stage)
    if exports:
        from pymetrix.commands import load_project

        from .verify import _current_writes

        chain = inventory._chain()
        current = _current_writes(chain)
        steps = {e.get("data", {}).get("code"): e.get("seq") for e in chain.entries if e.get("event") == "step"}
        session = load_project(project, trust=trust)
        notes = inventory.data.setdefault("notes", [])
        for record, written in _held_exports(session):
            rel = _export_destination(written)
            target = (into if into is not None else inventory.folder) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                session.run_held(record, path=str(target))
            except Exception as exc:  # noqa: BLE001 - an export that cannot run is noted, the rest go on
                notes.append(f"{record.code}: not exported ({exc})")
                continue
            if not target.is_file():
                notes.append(f"{record.code}: wrote no file")
                continue
            values = [v for name in sorted(record.reads) if name in session.objects
                      for v in _result_values(session.objects[name], name, current.get(name, {}).get("seq"))]
            inventory.declare(rel if into is not None else target, results=sorted(record.reads), values=values,
                              made_by="pymetrix export", step={"entry": steps.get(record.code), "code": record.code},
                              _source=target if into is not None else None)
    return inventory


@positional(2)
def export_submission(project: str | Path, folder: str | Path | None = None, *, stage: str = "", exports: bool = True,
                      trust: bool | None = None, overwrite: bool = False, dry_run: bool = False,
                      session: Any = None) -> Inventory | SubmissionPreview:
    """Start a deposit's inventory (``SUBMISSION.json`` in ``folder``, the workfile's folder by default) for a saved
    workfile, and run the workfile's exports into the folder, each inventoried with the results it reads, their
    lab-book entries and their numbers. Files made outside pymetrix are added with ``declare_output``. ``stage``
    names the submission in messages ("revised": "... does not match the revised submission"). ``trust`` is passed to
    ``load_project`` to run the exports. An existing inventory is kept unless ``overwrite``. With ``dry_run``, nothing
    is written: it returns ``preview_submission(...)`` (``session``: the session the workfile is open in, if any, so
    its unsaved changes are named)."""
    if dry_run:
        return preview_submission(project, folder, stage=stage, exports=exports, trust=trust, overwrite=overwrite,
                                  session=session)
    inventory = Inventory.create(project, folder, stage=stage)
    if inventory.path.exists() and not overwrite:
        raise FileExistsError(f"{inventory.path} exists: declare into it, or overwrite it")
    inventory = _build(project, folder, stage=stage, exports=exports, trust=trust)
    inventory.save()
    return inventory


def _size(n: int) -> str:
    return f"{n:,} byte{'' if n == 1 else 's'}"


@dataclass
class SubmissionPreview:
    """What ``export_submission`` would write, from ``preview_submission``: the inventory and each file, with its
    size, what it carries and whether it is new, replaces a file or leaves it as it is, and the warnings. Nothing was
    written."""

    folder: str
    inventory: str  # the inventory's file name, in the folder
    stage: str = ""
    workfile: dict[str, Any] = field(default_factory=dict)  # path, sha256, labbook_head, entries, bytes
    inventory_bytes: int = 0
    files: list[dict[str, Any]] = field(default_factory=list)  # path, label, kind, bytes, sha256, citations, ...
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """No warnings: the export would write exactly what is listed, with nothing left out."""
        return not self.warnings

    def __str__(self) -> str:
        stage = f" ({self.stage})" if self.stage else ""
        w = self.workfile
        lines = [f"Preview of the submission{stage} in {self.folder}: nothing has been written", "",
                 "Would write:",
                 f"  - {self.inventory} ({_size(self.inventory_bytes)}): the inventory, workfile {w.get('path')} "
                 f"(SHA-256 {str(w.get('sha256'))[:16]}, Lab Book head {str(w.get('labbook_head'))[:16]}, "
                 f"{w.get('entries')} entries), {len(self.files)} publication file(s)"]
        for f in self.files:
            lines.append(f"  - {f['path']} ({_size(f['bytes'])}, {f['action']}): {f['label']}, {f['kind']}, "
                         f"{f['made_by']} · {f['numbers']} number(s)")
            lines += [f"      cites {c}" for c in f["citations"]] or ["      cites no lab-book entry"]
        lines += ["", "Kept as it is:", f"  - {w.get('path')} (the workfile, {_size(int(w.get('bytes') or 0))})"]
        lines += ["", "Warnings:"] + [f"  - {x}" for x in self.warnings] if self.warnings else ["", "Warnings: none"]
        if self.notes:
            lines += ["", "Notes:"] + [f"  - {x}" for x in self.notes]
        return "\n".join(lines)


def _cited(output: Mapping[str, Any]) -> list[str]:
    """What an output cites, a line for each fit entry: "classic · entry 3 · hash 3f2a… · terms Intercept, y"."""
    out = []
    for cite in output.get("citations", []) or []:
        terms = ", ".join(map(str, cite.get("terms") or []))
        out.append(f"{cite.get('result')} · entry {cite.get('entry')}"
                   + (f" · hash {str(cite.get('entry_hash'))[:16]}" if cite.get("entry_hash") else "")
                   + (f" · terms {terms}" if terms else " · no terms (fit statistics only)"))
    return out


MAX_LISTED = 5000  # files looked at in a deposit folder for undeclared outputs (a workfile kept in a large folder)


def _publication_files(folder: Path, skip: set[str]) -> list[str]:
    """The files in a deposit folder that look like publication files (tables, figures, reports), relative, sorted;
    hidden folders are not entered, and at most ``MAX_LISTED`` files are looked at."""
    import os

    out: list[str] = []
    seen = 0
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(files):
            seen += 1
            if seen > MAX_LISTED:
                return sorted(out)
            posix = (Path(root) / name).relative_to(folder).as_posix()
            if not name.startswith(".") and posix not in skip and _kind_of(posix) in ("table", "figure", "report"):
                out.append(posix)
    return sorted(out)


@positional(2)
def preview_submission(project: str | Path, folder: str | Path | None = None, *, stage: str = "",
                       exports: bool = True, trust: bool | None = None, overwrite: bool = False,
                       session: Any = None) -> SubmissionPreview:
    """What ``export_submission`` (with the same arguments) would write, and what to look at first, without writing
    anything: the workfile's exports run into a scratch folder, removed afterwards. Lists the inventory and each file
    with its size, whether it is new or replaces a file, and the citations and terms each output carries; warns of an
    inventory it would refuse to replace (``overwrite``) or the declarations replacing it would drop, files in the
    deposit no inventory lists (undeclared outputs), files an existing inventory lists that are missing, exports that
    failed, and, given the ``session`` the workfile is open in, its unsaved changes (the deposit is made from the
    workfile as last saved)."""
    project = Path(project)
    with tempfile.TemporaryDirectory(prefix="pymetrix-preview-") as scratch:
        inventory = _build(project, folder, stage=stage, exports=exports, trust=trust, into=Path(scratch))
    deposit = inventory.folder
    workfile = dict(inventory.data["workfile"])
    workfile["bytes"] = project.stat().st_size
    blob = json.dumps(inventory.data, indent=1, ensure_ascii=False) + "\n"
    preview = SubmissionPreview(str(deposit), inventory.path.name, stage, workfile,
                                len(blob.encode("utf-8")), notes=list(inventory.data.get("notes", [])))
    if session is not None and getattr(session, "dirty", False):
        preview.warnings.append("the session has unsaved changes: the deposit is made from the workfile as last saved, "
                                "without them; save first to include them")
    for output in inventory.outputs:
        existing = deposit / output["path"]
        action = ("new" if not existing.is_file() else "unchanged: the same bytes are there" if _sha256(existing) ==
                  output["sha256"] else "replaces the file there (different bytes)")
        preview.files.append({"path": output["path"], "label": output["label"], "kind": output["kind"],
                              "bytes": output["bytes"], "sha256": output["sha256"], "made_by": output["made_by"],
                              "citations": _cited(output), "numbers": len(output.get("values", [])), "action": action})
        if not output.get("values"):
            preview.warnings.append(f"{output['label']} ({output['path']}) carries no numbers: it reads no fit, so "
                                    "verify-submission can check only its bytes")
    for note in inventory.data.get("notes", []):
        preview.warnings.append(f"export not inventoried: {note}")
    old: Inventory | None = None
    if inventory.path.is_file():
        try:
            old = Inventory.load(inventory.path)
        except (ValueError, OSError, UnicodeDecodeError) as exc:
            preview.warnings.append(f"{inventory.path.name} exists but cannot be read ({exc})")
        if not overwrite:
            preview.warnings.append(f"{inventory.path.name} exists: the export would refuse to replace it (overwrite=True, "
                                    "--force), and write nothing")
    kept = {o["path"] for o in inventory.outputs}
    if old is not None:
        for output in old.outputs:
            if not isinstance(output, Mapping):
                continue
            rel = str(output.get("path", ""))
            file = _inside(deposit, rel)
            if file is None or not file.is_file():
                preview.warnings.append(f"{output.get('label') or rel} ({rel}), listed in the existing inventory, is "
                                        "missing from the deposit")
            if overwrite and output.get("made_by") != "pymetrix export" and rel not in kept:
                preview.warnings.append(f"replacing the inventory drops {output.get('label') or rel} ({rel}), declared "
                                        "by hand: declare it again afterwards (declare_output)")
        if not overwrite:
            kept |= {str(o.get("path")) for o in old.outputs if isinstance(o, Mapping)}
    prepared: dict[str, str] = {}  # a declared external step's file name -> the step: data, not a publication file
    for entry in inventory._chain().entries:
        if entry.get("event") == "external_step" and isinstance(entry.get("data"), dict):
            for item in [*(entry["data"].get("inputs") or []), *(entry["data"].get("outputs") or [])]:
                if isinstance(item, Mapping) and item.get("file"):
                    prepared[str(item["file"])] = f"{entry['data'].get('name')} (entry {entry.get('seq')})"
    undeclared = []
    for rel in _publication_files(deposit, kept | {inventory.path.name, str(workfile.get("path"))}):
        step = prepared.get(PurePosixPath(rel).name)
        if step is None:
            undeclared.append(rel)
        else:
            preview.notes.append(f"{rel} is a file of the declared external step {step}: data, not inventoried as a "
                                 "publication file")
    for rel in undeclared[:20]:
        preview.warnings.append(f"{rel} is in the deposit but no inventory lists it: declare it (declare_output, "
                                "pymetrix-labbook declare) or move it out")
    if len(undeclared) > 20:
        preview.warnings.append(f"… and {len(undeclared) - 20} more undeclared file(s)")
    if not inventory.outputs:
        preview.notes.append("the workfile holds no exports: the inventory would list no publication files until "
                             "they are declared (declare_output)")
    return preview


@positional(3)
def declare_output(inventory: str | Path | Inventory, path: str | Path, kind: str = "", **options: Any) -> dict[str, Any]:
    """Add a file made outside pymetrix to a deposit's inventory (``Inventory.declare``), and save the inventory.
    ``inventory``: the inventory file, its folder, or an ``Inventory``."""
    inv = inventory if isinstance(inventory, Inventory) else Inventory.load(inventory)
    output = inv.declare(path, kind, **options)
    inv.save()
    return output


@dataclass
class OutputCheck:
    """One publication file checked: its bytes (``file``: "matches", "matches rerun", "differs", "missing" or
    "outside the deposit") and its numbers (``numbers``: "match", "differ", "incomplete" or "none recorded")."""

    path: str
    label: str
    kind: str
    made_by: str = "external"
    file: str = "missing"
    numbers: str = "none recorded"
    sha256: str = ""  # the file's, as found
    expected: str = ""  # the inventory's
    rerun: str = ""  # "matches", "differs", "failed: ..." or "" (not run)
    values: int = 0
    replayed: int = 0  # recomputed from the replayed results
    recorded: int = 0  # compared with the lab book's record
    differing: list[str] = field(default_factory=list)
    unchecked: list[str] = field(default_factory=list)
    results: list[str] = field(default_factory=list)
    entries: list[int] = field(default_factory=list)
    points: str = ""
    cites: str = "not recorded"  # the workfile the output cites: "this workfile", "another workfile" or "not recorded"
    citations: list[str] = field(default_factory=list)  # "rr_late_hac8 unemp[-1] · entry 43 · hash 3f2a…"
    workfile_cited: str = ""  # "workfile <sha256[:16]> · head <hash[:16]>"
    miscited: list[str] = field(default_factory=list)  # numbers whose cited entry hash is not this workfile's

    @property
    def status(self) -> str:
        """For ``Verification.publication``: the file's status, or "numbers differ" when only its numbers do."""
        if self.file not in _RERUN_OK:
            return self.file
        if self.cites == "another workfile":
            return "cites another workfile"
        return "numbers differ" if self.numbers == "differ" else self.file

    def __str__(self) -> str:
        made = "pymetrix export" if self.made_by == "pymetrix export" else "made outside pymetrix"
        parts = [f"{self.label} ({self.path}, {self.kind}, {made})"]
        if self.file == "matches":
            parts.append(f"file matches (SHA-256 {self.sha256[:16]})")
        elif self.file == "matches rerun":
            parts.append(f"file matches the rerun from the workfile, not the inventory (SHA-256 {self.sha256[:16]}; "
                         f"inventory {self.expected[:16]})")
        elif self.file == "differs":
            rerun = ("rerun differs too" if self.rerun == "differs" else self.rerun if self.rerun.startswith("rerun")
                     else "no rerun: made outside pymetrix" if self.made_by != "pymetrix export" else "not rerun")
            parts.append(f"file differs (SHA-256 {self.sha256[:16]}; inventory {self.expected[:16]}; {rerun})")
        else:
            parts.append(f"file {self.file}")
        where = f" (point index {self.points})" if self.points else ""
        if self.numbers == "none recorded":
            parts.append("no numbers recorded")
        else:
            sources = [f"{n} {what}" for n, what in ((self.replayed, "replayed"), (self.recorded, "from the lab book record")) if n]
            checked = self.values - len(self.unchecked) - len(self.miscited)
            line = f"numbers{where} {self.numbers}: {checked - len(self.differing)} of {self.values} within tolerance"
            parts.append(line + (f" ({', '.join(sources)})" if sources else ""))
            if self.differing:
                parts.append("differ: " + "; ".join(self.differing[:5]) + (" …" if len(self.differing) > 5 else ""))
            if self.unchecked:
                parts.append("not checked: " + "; ".join(self.unchecked[:5]) + (" …" if len(self.unchecked) > 5 else ""))
        if self.cites == "another workfile":
            parts.append(f"cites another workfile ({self.workfile_cited})" if not self.miscited else
                         "cites entries not in this workfile: " + "; ".join(self.miscited[:5])
                         + (" …" if len(self.miscited) > 5 else ""))
        if self.citations:
            shown = "; ".join(self.citations[:6]) + (f"; … {len(self.citations) - 6} more" if len(self.citations) > 6 else "")
            parts.append(f"cites {self.workfile_cited}: {shown}" if self.workfile_cited else f"cites {shown}")
        elif self.results:
            entries = f", entries {', '.join(map(str, self.entries))}" if self.entries else ""
            parts.append(f"from {', '.join(self.results[:8])}{' …' if len(self.results) > 8 else ''}{entries}")
        return " · ".join(parts)


def _names(labels: list[str]) -> str:
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]


@dataclass
class SubmissionVerification:
    """What ``verify_submission`` found, with three statuses apart: ``replay`` (the workfile), ``numbers`` (the
    numbers behind the outputs) and ``files`` (the publication files' bytes)."""

    inventory: str = ""  # the inventory's path, "" when there is none
    stage: str = ""
    workfile: Verification | None = None
    workfile_path: str = ""
    workfile_matches: bool = True  # the workfile is the one inventoried (SHA-256 and Lab Book head)
    outputs: list[OutputCheck] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def replay(self) -> str:
        """Workfile replay: "verified", "incomplete" (no error, replay not complete), "not verified", "not the
        inventoried workfile" or "missing"."""
        w = self.workfile
        if w is None:
            return "missing"
        if not self.workfile_matches:
            return "not the inventoried workfile"
        if not w.ok:
            return "not verified"
        return "verified" if w.replay == "complete" else "incomplete"

    @property
    def numbers(self) -> str:
        """Numerical output: "match", "differ", "incomplete" (some not checked), "none recorded" or "not checked"."""
        if not self.inventory:
            return "not checked"
        found = [o.numbers for o in self.outputs if o.numbers != "none recorded"]
        if not found:
            return "none recorded"
        return "differ" if "differ" in found else "incomplete" if "incomplete" in found else "match"

    @property
    def files(self) -> str:
        """Publication files: "match", "differ", "missing", "none" (an empty inventory) or "no inventory"."""
        if not self.inventory:
            return "no inventory"
        if not self.outputs:
            return "none"
        statuses = {o.file for o in self.outputs}
        if statuses <= set(_RERUN_OK):
            return "match"
        return "missing" if statuses <= {*_RERUN_OK, "missing"} else "differ"

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def strict_problems(self) -> list[str]:
        """Why the check is not complete (``--strict``): the workfile's own (``Verification.strict_problems``, with
        each publication file that is missing, differs or whose numbers do not replay), numbers not checked, and no
        inventory."""
        out = [] if self.inventory else ["no submission inventory"]
        out += self.workfile.strict_problems if self.workfile is not None else ["workfile missing"]
        if not self.workfile_matches:
            out.append("the workfile is not the one inventoried")
        out += [f"numbers of {o.path} not checked: {len(o.unchecked)} value(s)" for o in self.outputs if o.unchecked]
        return out

    @property
    def complete(self) -> bool:
        return not self.strict_problems

    def _submission(self) -> str:
        return f"the {self.stage} submission" if self.stage else "the submission"

    @property
    def headline(self) -> str:
        """The workfile, then what in the deposit does not match, by label: "Workfile verified. Figure 1 does not
        match the revised submission." """
        w = self.workfile
        if w is None:
            first = "Workfile missing."
        elif not self.workfile_matches:
            first = "Workfile is not the one inventoried."
        elif not w.ok:
            first = "Workfile NOT verified."
        elif w.replay == "complete":
            first = "Workfile verified."
        elif w.replay == "not run":
            first = "Workfile record verified, replay not run."
        elif w.replay == "blocked":
            first = "Workfile record verified, replay blocked by an unavailable source."
        else:
            first = "Workfile record verified, replay incomplete."
        if not self.inventory:
            return f"{first} No submission inventory: the publication files are not checked."
        sentences = [first]
        missing = [o.label for o in self.outputs if o.file == "missing"]
        outside = [o.label for o in self.outputs if o.file == "outside the deposit"]
        differ = [o.label for o in self.outputs if o.file == "differs"]
        numbers = [o.label for o in self.outputs if o.numbers == "differ" and o.file in _RERUN_OK]
        foreign = [o.label for o in self.outputs if o.cites == "another workfile"]
        where = self._submission()
        if missing:
            sentences.append(f"{_names(missing)} {'is' if len(missing) == 1 else 'are'} missing from {where}.")
        if outside:
            sentences.append(f"{_names(outside)} {'names' if len(outside) == 1 else 'name'} a file outside the deposit.")
        if differ:
            sentences.append(f"{_names(differ)} {'does' if len(differ) == 1 else 'do'} not match {where}.")
        if foreign:
            sentences.append(f"{_names(foreign)} {'cites' if len(foreign) == 1 else 'cite'} another workfile.")
        if numbers:
            sentences.append(f"The numbers in {_names(numbers)} do not replay from the workfile.")
        if len(sentences) == 1:
            if not self.outputs:
                sentences.append(f"The inventory lists no publication files for {where}.")
            else:
                n = len(self.outputs)
                files = "the publication file" if n == 1 else f"all {n} publication files"
                if self.numbers == "match":
                    sentences.append(f"{files[0].upper()}{files[1:]} and {'its' if n == 1 else 'their'} numbers match {where}.")
                else:
                    unchecked = sum(len(o.unchecked) for o in self.outputs)
                    extra = f"; {unchecked} number(s) not checked" if unchecked else ""
                    sentences.append(f"{files[0].upper()}{files[1:]} match{'es' if n == 1 else ''} {where}{extra}.")
        return " ".join(sentences)

    def __str__(self) -> str:
        w = self.workfile
        head = w.head[:16] if w is not None and w.head else "-"
        lines = [f"Submission {self.inventory or '(no inventory)'}" + (f" ({self.stage})" if self.stage else "")
                 + f": workfile {self.workfile_path or '-'}, Lab Book head {head}, {len(self.outputs)} publication file(s)",
                 self.headline, "",
                 f"Workfile replay: {self.replay}" + (f" ({w.headline})" if w is not None else ""),
                 f"Numerical output: {self.numbers}",
                 f"Publication files: {self.files}"]
        for title, items in (("Errors", self.errors), ("Publication files", [str(o) for o in self.outputs]),
                             ("Notes", self.notes)):
            if items:
                lines += ["", f"{title}:"] + [f"  - {x}" for x in items]
        if w is not None:
            lines += ["", "Workfile check:"] + [f"  {x}" if x else "" for x in str(w).splitlines()]
        return "\n".join(lines)


def _check_numbers(check: OutputCheck, values: list[Any], folder: Path, session: Any, chain: Any,
                   tolerance: Mapping[str, Any], cells: dict[str, list[dict[str, str]] | None]) -> None:
    from .verify import _current_writes

    current = _current_writes(chain) if chain is not None else {}
    by_entry = _writes_by_entry(chain) if chain is not None else {}
    hashes = _entry_hashes(chain) if chain is not None else {}
    pending = set(session.pending()) if session is not None else set()
    check.values = len(values)
    tables: dict[str, Any] = {}  # each replayed fit's coefficient table, read once
    for v in values:
        if not isinstance(v, Mapping):
            check.unchecked.append(f"{v!r}: not a value")
            continue
        name, q, term, entry = v.get("result"), v.get("quantity"), v.get("term"), v.get("entry")
        what = f"{name} {q}" + (f" {term}" if term else "") + (f" (entry {entry})" if entry is not None else "")
        stated = v.get("value")
        if q not in QUANTITIES or not isinstance(stated, (int, float)) or isinstance(stated, bool):
            check.unchecked.append(f"{what}: not a recorded number")
            continue
        cited = v.get("entry_hash")
        if cited is not None and isinstance(entry, int) and hashes.get(entry) != cited:
            check.miscited.append(f"{what}: cites entry hash {str(cited)[:16]}, but the workfile's entry {entry} is "
                                  + (hashes[entry][:16] if entry in hashes else "not there"))
            check.cites = "another workfile"
            continue
        info = current.get(name) if isinstance(name, str) else None
        is_current = info is not None and (entry is None or entry == info.get("seq"))
        now: float | None = None
        source = ""
        if session is not None and is_current:
            if name in pending or name not in session.objects:
                check.unchecked.append(f"{what}: not computed on replay")
                continue
            obj = session.objects[name]
            if q in _TABLE_COLUMNS and name not in tables:
                tables[name] = _coefficient_table(obj)
            table = tables.get(name) if q in _TABLE_COLUMNS else None
            now = None if q in _TABLE_COLUMNS and table is None else _quantity(obj, q, term, table)
            source = "replayed"
        else:
            write = by_entry.get(entry, {}).get(name) if isinstance(entry, int) else info
            if isinstance(write, Mapping):
                now, source = _recorded(write, q, term), "recorded"
        if now is None:
            check.unchecked.append(f"{what}: the workfile has no such result" if source == "" else
                                   f"{what}: no such quantity in the {'replayed result' if source == 'replayed' else 'lab book'}")
            continue
        if source == "replayed":
            check.replayed += 1
        else:
            check.recorded += 1
        bad = []
        if not _close(float(stated), now, q, tolerance):
            bad.append(f"inventory {stated:.10g}")
        at = v.get("at")
        if isinstance(at, Mapping) and isinstance(at.get("row"), int):
            rows = _cells(folder, at.get("file"), cells)
            if rows is not None:
                cell = rows[at["row"]].get(str(at.get("column"))) if 0 <= at["row"] < len(rows) else None
                shown = _number(cell)
                if shown is None or not _close(shown, now, q, tolerance):
                    bad.append(f"{at.get('file')} row {at['row'] + 1} {at.get('column')} shows {cell}")
        if bad:
            check.differing.append(f"{what}: {'replays' if source == 'replayed' else 'lab book records'} {now:.10g}; "
                                   + ", ".join(bad))
    if not values:
        check.numbers = "none recorded"
    elif check.differing:
        check.numbers = "differ"
    elif check.unchecked or check.miscited:
        check.numbers = "incomplete"
    else:
        check.numbers = "match"


def _cells(folder: Path, rel: Any, cache: dict[str, list[dict[str, str]] | None]) -> list[dict[str, str]] | None:
    """A CSV's rows, read once (None when it is missing, outside the deposit or not a CSV)."""
    key = str(rel)
    if key not in cache:
        file = _inside(folder, rel)
        rows = None
        if file is not None and file.is_file():
            try:
                rows = list(csv.DictReader(io.StringIO(file.read_text(encoding="utf-8-sig"), newline="")))
            except (UnicodeDecodeError, csv.Error):
                rows = None
        cache[key] = rows
    return cache[key]


def _rerun(check: OutputCheck, output: Mapping[str, Any], session: Any) -> None:
    """Run the pymetrix export that made a file into a scratch folder, and compare its bytes."""
    step = output.get("step") or {}
    record = next((r for r in session.held() if r.code == step.get("code")), None)
    if record is None:
        check.rerun = "rerun not available: the export is not in the workfile"
        return
    with tempfile.TemporaryDirectory(prefix="pymetrix-submission-") as scratch:
        target = Path(scratch) / PurePosixPath(check.path).name
        try:
            session.run_held(record, path=str(target))
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            check.rerun = f"rerun failed: {exc}"
            return
        if not target.is_file():
            check.rerun = "rerun failed: it wrote no file"
            return
        check.rerun = "matches" if _sha256(target) == check.sha256 else "differs"


@positional(2)
def verify_submission(target: str | Path, project: str | Path | None = None, *, replay: bool = True,
                      trust: bool | None = None, sources: Any = None, rerun: bool = True) -> SubmissionVerification:
    """Check a publication deposit: ``target`` is its inventory (``SUBMISSION.json``) or the folder holding it;
    ``project``, the workfile, defaults to the one the inventory names. The workfile is checked with ``verify``
    (``replay``, ``trust`` and ``sources`` as there); each output's numbers are recomputed from the replay (or from the
    lab book's record), and its bytes compared with the inventory; with ``rerun``, a pymetrix export whose bytes
    differ is run again into a scratch folder. Nothing is written into the deposit."""
    return _verify_submission(target, project, replay=replay, trust=trust, sources=sources, rerun=rerun)[0]


def _verify_submission(target: str | Path, project: str | Path | None = None, *, replay: bool = True,
                       trust: bool | None = None, sources: Any = None,
                       rerun: bool = True) -> tuple[SubmissionVerification, Inventory | None, Any, Any]:
    """``verify_submission``, with the inventory, the replayed session and the workfile's lab book (each None when
    not read), for ``compare_submissions``."""
    from .verify import _verify

    target = Path(target)
    file = target / INVENTORY if target.is_dir() else target
    result = SubmissionVerification()
    inventory: Inventory | None = None
    if file.is_file():
        try:
            inventory = Inventory.load(file)
        except (ValueError, OSError, UnicodeDecodeError) as exc:
            result.errors.append(f"the inventory cannot be read: {exc}")
    else:
        result.errors.append(f"no submission inventory ({file.name}): nothing ties the publication files to the workfile")
    folder = file.parent
    recorded_workfile = inventory.data.get("workfile", {}) if inventory is not None else {}
    if inventory is not None:
        result.inventory, result.stage = str(file), inventory.stage
    if project is not None:
        workfile: Path | None = Path(project)
    elif inventory is not None:
        workfile = _inside(folder, recorded_workfile.get("path"))
    else:  # no inventory: the deposit's one workfile, if it has one, is still checked
        found = sorted(folder.glob("*.pymx")) if folder.is_dir() else []
        workfile = found[0] if len(found) == 1 else None
    if workfile is None:
        if inventory is not None:
            result.errors.append("the inventory names no workfile inside the deposit")
    elif not workfile.is_file():
        result.errors.append(f"the workfile {workfile} is missing")
    session = chain = None
    if workfile is not None and workfile.is_file():
        result.workfile_path = str(workfile)
        result.workfile, session = _verify(workfile, replay=replay, trust=trust, sources=sources)
        if not result.workfile.ok:
            result.errors.append(f"the workfile does not verify: {len(result.workfile.errors)} error(s)")
        if inventory is not None:
            digest = _sha256(workfile)
            if recorded_workfile.get("sha256") != digest:
                result.workfile_matches = False
                result.errors.append(f"the workfile is not the one inventoried: SHA-256 {digest[:16]}, inventory "
                                     f"{str(recorded_workfile.get('sha256'))[:16]}")
            elif recorded_workfile.get("labbook_head") != result.workfile.head:
                result.workfile_matches = False
                result.errors.append(f"the workfile's Lab Book head {result.workfile.head[:16]} is not the inventory's "
                                     f"{str(recorded_workfile.get('labbook_head'))[:16]}")
        try:
            from .audit import read_lab_book

            chain = read_lab_book(workfile)
        except (ValueError, KeyError):
            chain = None
    if inventory is None:
        return result, None, session, chain
    tolerance = inventory.data.get("tolerance") if isinstance(inventory.data.get("tolerance"), Mapping) else TOLERANCE
    cells: dict[str, list[dict[str, str]] | None] = {}
    for output in inventory.outputs:
        if not isinstance(output, Mapping):
            result.errors.append(f"the inventory lists something that is not an output: {output!r}")
            continue
        rel = str(output.get("path", ""))
        check = OutputCheck(rel, str(output.get("label") or rel), str(output.get("kind") or _kind_of(rel)),
                            str(output.get("made_by") or "external"), expected=str(output.get("sha256", "")),
                            results=[str(r) for r in output.get("results", []) or []],
                            entries=[e for e in output.get("entries", []) or [] if isinstance(e, int)],
                            points=str(output.get("points") or ""))
        cited = output.get("workfile") if isinstance(output.get("workfile"), Mapping) else {}
        if cited.get("sha256"):
            check.workfile_cited = f"workfile {str(cited['sha256'])[:16]} · head {str(cited.get('labbook_head'))[:16]}"
            actual = (recorded_workfile.get("sha256"), recorded_workfile.get("labbook_head"))
            same = (cited.get("sha256"), cited.get("labbook_head")) == actual
            check.cites = "this workfile" if same else "another workfile"
        for cite in output.get("citations", []) or []:
            if isinstance(cite, Mapping):
                terms = ", ".join(map(str, cite.get("terms") or []))
                check.citations.append(f"{cite.get('result')}{' ' + terms if terms else ''} · entry {cite.get('entry')}"
                                       + (f" · hash {str(cite.get('entry_hash'))[:16]}" if cite.get("entry_hash") else ""))
        path = _inside(folder, rel)
        if path is None:
            check.file = "outside the deposit"
        elif not path.is_file():
            check.file = "missing"
        else:
            check.sha256 = _sha256(path)
            check.file = "matches" if check.sha256 == check.expected else "differs"
            if check.file == "differs" and rerun and session is not None and check.made_by == "pymetrix export":
                _rerun(check, output, session)
                if check.rerun == "matches":
                    check.file = "matches rerun"
        values = output.get("values") or []
        _check_numbers(check, list(values) if isinstance(values, list) else [], folder, session, chain, tolerance, cells)
        result.outputs.append(check)
        if check.cites == "another workfile":
            why = f"{len(check.miscited)} entry hash(es) not in this workfile" if check.miscited else check.workfile_cited
            result.errors.append(f"{check.label} ({rel}) cites another workfile ({why})")
        if result.workfile is not None:
            result.workfile.publication[rel] = check.status
        if check.file == "missing":
            result.errors.append(f"{check.label} ({rel}) is missing")
        elif check.file == "outside the deposit":
            result.errors.append(f"{check.label} names a file outside the deposit ({rel})")
        elif check.file == "differs":
            result.errors.append(f"{check.label} ({rel}) does not match its inventory checksum"
                                 + ("" if check.made_by != "pymetrix export" else " nor a rerun from the workfile"))
        if check.numbers == "differ":
            result.errors.append(f"the numbers in {check.label} ({rel}) do not replay from the workfile: "
                                 f"{len(check.differing)} differ")
    for note in inventory.data.get("notes", []) or []:
        result.notes.append(f"at export: {note}")
    if session is None and replay is False:
        result.notes.append("the replay was not run: numbers were compared with the lab book's record, not replayed")
    return result, inventory, session, chain
