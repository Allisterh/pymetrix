"""SDMX output in the app: the recorded call the Write SDMX dialog makes, and the dialog (Compile → Write SDMX…).
``app`` puts it in the Compile menu and the workspace. pysdmx (the ``[sdmx]`` extra) is needed only to run the step:
without it the dialog opens and says how to install it, and nothing here imports pysdmx until then.

The step writes a file outside the session, so it is never run while a project is being opened (``writes_files``);
the project keeps it until it is run, to the file it names or another (``Session.run_held``). ``write_sdmx_file``
typed as code is held too: the call is registered as one that writes its ``path`` (extension API 1.23; with an older
pymetrix only the dialog's step is held)."""

from __future__ import annotations

import importlib.util
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

import pandas as pd
from pymetrix import extension
from pymetrix.errors import DataError, SpecificationError
from pymetrix.extension import Command, Widget, api, command, plugin_context

from . import PLUGIN
from .sdmx import FORMATS, INSTALL, ValidationReport

if TYPE_CHECKING:
    from pymetrix.commands import Session

if hasattr(extension, "register_writing_call"):  # extension API 1.23
    extension.register_writing_call("officialstats:write_sdmx", "path")

# the dialog's format names -> sdmx.FORMATS
_FORMATS = {"SDMX-CSV 1.0": "csv", "SDMX-CSV 2.0": "csv2", "SDMX-ML 2.1 (structure-specific)": "ml",
            "SDMX-ML 2.1 (generic)": "ml-generic", "SDMX-ML 3.0": "ml3"}
assert set(_FORMATS.values()) == set(FORMATS)
_ML = tuple(k for k, v in _FORMATS.items() if v.startswith("ml"))


def sdmx_available() -> bool:
    """Whether pysdmx, with the pandas and XML parts the output needs, is installed (the ``[sdmx]`` extra)."""
    return all(importlib.util.find_spec(m) is not None for m in ("pysdmx", "lxml"))


MISSING = ("writing SDMX needs pysdmx, which the plugin's [sdmx] extra installs: " + INSTALL +
           ", then restart pymetrix")


def pairs(text: str, what: str) -> dict[str, str]:
    """``FREQ=M, GEO_PICT=FJ`` -> {"FREQ": "M", "GEO_PICT": "FJ"}: pairs separated by commas, semicolons or lines."""
    out: dict[str, str] = {}
    for part in (p.strip() for p in re.split(r"[,;\n]+", text or "")):
        if not part:
            continue
        key, eq, value = (s.strip() for s in part.partition("="))
        if not eq or not key or not value:
            raise SpecificationError(f"{what}: write each as ID=code, not {part!r}")
        out[key] = value
    return out


def _table(data: Any) -> Any:
    """A compiled index as it is (``sdmx_frame`` takes it), or a dataset's table: a row per period, a column per code."""
    from .priceindex import PriceIndex

    if isinstance(data, PriceIndex):
        return data
    frame = getattr(data, "frame", None)
    if isinstance(frame, pd.DataFrame):
        return frame
    if isinstance(data, pd.DataFrame | pd.Series):
        return data
    raise SpecificationError(f"write a price index or a dataset with a column per code, not {type(data).__name__}")


def _frame(data: Any, structure: Any, code_dimension: str, fixed: dict[str, str], attributes: dict[str, str],
           codes: dict[str, str], columns: tuple[str, ...]) -> pd.DataFrame:
    from .sdmx import sdmx_frame

    table = _table(data)
    if columns:
        wide = table.to_frame() if hasattr(table, "to_frame") and not isinstance(table, pd.DataFrame | pd.Series) else table
        if isinstance(wide, pd.Series):
            wide = wide.to_frame()
        missing = [c for c in columns if c not in wide.columns.astype(str)]
        if missing:
            raise SpecificationError(f"the table has no column {', '.join(missing)}")
        table = wide[[c for c in wide.columns if str(c) in columns]]
    return sdmx_frame(table, structure, code_dimension=code_dimension, fixed=fixed, attributes=attributes, codes=codes)


def check_sdmx(data: Any, *, structure: str, code_dimension: str, fixed: dict[str, str] | None = None,
               attributes: dict[str, str] | None = None, codes: dict[str, str] | None = None,
               columns: tuple[str, ...] = (), flow: str = "") -> ValidationReport:
    """What ``write_sdmx_file`` would find wrong, without writing: the table in SDMX's long form checked against the
    structure message's data structure and code lists (``sdmx.validate``)."""
    from .sdmx import read_structure, validate

    dsd = read_structure(structure, flow=flow.strip() or None)
    frame = _frame(data, dsd, code_dimension, dict(fixed or {}), dict(attributes or {}), dict(codes or {}), tuple(columns))
    return validate(frame, dsd)


@api("officialstats:write_sdmx")
def write_sdmx_file(data: Any, *, structure: str, code_dimension: str, path: str, fixed: dict[str, str] | None = None,
                    attributes: dict[str, str] | None = None, codes: dict[str, str] | None = None,
                    columns: tuple[str, ...] = (), format: str = "csv", flow: str = "",
                    sender: str = "PYMETRIX") -> ValidationReport:
    """A compiled index (or a dataset with a row per period and a column per code) written to ``path`` as SDMX (the
    Write SDMX dialog's call): the office's data structure and code lists read from the ``structure`` message
    (``sdmx.read_structure``; ``flow`` its dataflow when it has several), the table's ``columns`` (all by default)
    taken as codes of ``code_dimension``, recoded by ``codes``, the other dimensions ``fixed`` and the
    ``attributes`` set (``sdmx.sdmx_frame``), checked against the structure (``sdmx.validate``) and written as
    ``format`` (``sdmx.write_sdmx``). Nothing is written when the check finds a problem: a ``DataError`` lists them.
    Returns the check's report."""
    from .sdmx import read_structure, validate, write_sdmx

    if format not in FORMATS:
        raise SpecificationError(f"format is one of {', '.join(FORMATS)}, not {format!r}")
    if not str(path).strip():
        raise SpecificationError("name the file to write")
    dsd = read_structure(structure, flow=flow.strip() or None)
    frame = _frame(data, dsd, code_dimension, dict(fixed or {}), dict(attributes or {}), dict(codes or {}), tuple(columns))
    report = validate(frame, dsd).raise_if_invalid()
    header = {"sender": sender} if format.startswith("ml") else {}
    write_sdmx(frame, dsd, str(path).strip(), format=format, check=False, **header)
    return report


with plugin_context(PLUGIN):  # the module is imported under it already (register()); stated for the reader
    @command(menu="Compile/Write SDMX...", id="officialstats:write_sdmx_dialog")
    @dataclass(frozen=True)
    class WriteSdmx(Command):
        """Write a compiled index as SDMX for transmission, checked first against the office's own data structure.

        The structure message is the office's (or its partner's) SDMX-ML or SDMX-JSON file with the data structure
        definition and its code lists: from its registry, or a provider's answer to a dataflow query with
        references=all. pymetrix never makes one up. The table's columns are codes of one dimension (COMMODITY for a
        CPI); every other dimension takes a fixed value, as ID=code. Before anything is written the table is checked
        against the structure: codes in their code lists, mandatory values filled, numbers, periods in the form the
        frequency gives (2024-01 for M) and no duplicate keys. Each problem is listed and nothing is written until
        they are fixed. Output: SDMX-CSV 1.0 or 2.0, or SDMX-ML 2.1 or 3.0. Needs the plugin's [sdmx] extra
        (pip install "pymetrix-official-stats[sdmx]"), which brings pysdmx.
        """

        dialog_title: ClassVar[str] = "Write SDMX for transmission"
        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("price-index-compilation",)
        writes_files: ClassVar[bool] = True  # the SDMX file: never written while a project opens
        # no runnable example: it needs the office's structure message (the help topic and README show the Python)

        data: Annotated[str, Widget("object", label="Compiled table", source="PriceIndex,Dataset",
                                    help="a price index, or a dataset with a row per period and a column per code")] = "cpi"
        structure: Annotated[str, Widget("file", label="Structure message",
                                         source="SDMX structure messages (*.xml *.json);;All files (*)",
                                         help="the office's SDMX-ML or SDMX-JSON file with the data structure and its "
                                              "code lists")] = ""
        code_dimension: Annotated[str, Widget("text", label="Dimension of the table's codes",
                                              help="the dimension the table's columns are codes of, e.g. COMMODITY")] = ""
        fixed: Annotated[str, Widget("text", label="Other dimensions",
                                     help="each other dimension's value as ID=code, e.g. FREQ=M, GEO_PICT=FJ, "
                                          "INDICATOR=IDX")] = ""
        codes: Annotated[str, Widget("text", label="Codes recoded",
                                     help="the table's codes that differ from the code list's, as code=listed code, "
                                          "e.g. all=_T (empty: none)")] = ""
        columns: Annotated[str, Widget("text", label="Columns to write",
                                       help="the table's columns to write, separated by commas (empty: every column)")] = ""
        format: Annotated[Literal["SDMX-CSV 1.0", "SDMX-CSV 2.0", "SDMX-ML 2.1 (structure-specific)",
                                  "SDMX-ML 2.1 (generic)", "SDMX-ML 3.0"],
                          Widget("choice", label="SDMX format", help="SDMX-CSV (.csv) or SDMX-ML (.xml), and its version")
                          ] = "SDMX-CSV 1.0"
        path: Annotated[str, Widget("savefile", label="Output file",
                                    source="SDMX-CSV (*.csv);;SDMX-ML (*.xml);;All files (*)",
                                    help="the file to write: .csv for SDMX-CSV, .xml for SDMX-ML")] = ""
        attributes: Annotated[str, Widget("text", label="Attributes of every observation", advanced=True,
                                          help="attributes' values for every observation as ID=code, e.g. "
                                               "UNIT_MEASURE=INDEX (empty: none)")] = ""
        flow: Annotated[str, Widget("text", label="Dataflow ID", advanced=True,
                                    help="the dataflow's ID when the structure message has several (empty: its one)")] = ""
        sender: Annotated[str, Widget("text", label="Sender ID", advanced=True, show_if=("format", _ML),
                                      help="the sender's ID in the SDMX-ML message's header, e.g. the office's agency ID"
                                      )] = "PYMETRIX"

        def _arguments(self) -> dict[str, Any]:
            out: dict[str, Any] = {"structure": self.structure.strip(), "code_dimension": self.code_dimension.strip(),
                                   "fixed": pairs(self.fixed, "other dimensions")}
            if pairs(self.attributes, "attributes"):
                out["attributes"] = pairs(self.attributes, "attributes")
            if pairs(self.codes, "codes recoded"):
                out["codes"] = pairs(self.codes, "codes recoded")
            columns = tuple(c for c in (s.strip() for s in re.split(r"[,;\n]+", self.columns or "")) if c)
            if columns:
                out["columns"] = columns
            if self.flow.strip():
                out["flow"] = self.flow.strip()
            return out

        def validate(self, session: Session) -> list[str]:
            if not sdmx_available():
                return [MISSING]
            problems = []
            if not self.structure.strip():
                problems.append("choose the structure message: the office's data structure and code lists (pymetrix "
                                "never makes one up)")
            if not self.code_dimension.strip():
                problems.append("name the dimension the table's columns are codes of, e.g. COMMODITY")
            fmt = _FORMATS[self.format]
            suffix = ".csv" if fmt.startswith("csv") else ".xml"
            if not self.path.strip():
                problems.append("choose the file to write")
            elif not self.path.strip().lower().endswith(suffix):
                problems.append(f"save {self.format} as {suffix}")
            try:
                arguments = self._arguments()
            except SpecificationError as exc:
                return [*problems, str(exc)]
            if problems or self.data not in session.objects:
                return problems  # (a missing object is the session's to report)
            try:
                report = check_sdmx(session.objects[self.data], **arguments)
            except (SpecificationError, DataError) as exc:
                return [str(exc)]
            except Exception as exc:  # noqa: BLE001 - an unreadable structure message: say so, write nothing
                return [f"the structure message could not be read: {exc}"]
            return [f"not written, the data do not match {report.structure}: {issue}" for issue in report.issues]

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            extra: dict[str, Any] = {"format": _FORMATS[self.format]}
            if _FORMATS[self.format].startswith("ml") and self.sender.strip() != "PYMETRIX":
                extra["sender"] = self.sender.strip()
            return make_call("officialstats:write_sdmx", recorded_by=self.command_id, data=Ref(self.data),
                             path=self.path.strip(), **self._arguments(), **extra)

        def run(self, session: Session) -> Any:
            if not sdmx_available():
                from pymetrix.errors import PluginUnavailable

                raise PluginUnavailable(MISSING)
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()


DIALOGS = ("WriteSdmx",)

__all__ = ["DIALOGS", "MISSING", "WriteSdmx", "check_sdmx", "pairs", "sdmx_available", "write_sdmx_file"]
