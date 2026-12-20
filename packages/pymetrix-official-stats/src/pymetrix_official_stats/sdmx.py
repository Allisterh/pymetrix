"""SDMX for transmission (a trial, docs/design/pysdmx-trial.md): the office's data structure, a compiled dataset
checked against it, and the dataset written as SDMX. Needs the optional extra: ``pip install
"pymetrix-official-stats[sdmx]"`` (pysdmx, the BIS's Apache-2.0 SDMX library, with its data and XML extras).

Core pymetrix *reads* SDMX (``sdmx://`` addresses, the Series browser); this module does what core does not:

- ``read_structure``: an SDMX-ML (2.1 or 3.0) or SDMX-JSON structure message with the data structure definition and
  its code lists, from a file, a string or bytes (a recorded answer or the office's own registry export). Codes are
  resolved by pysdmx: the component's own code list or its concept's.
- ``sdmx_frame``: a compiled index (a ``PriceIndex``, or any table with a row per period and a column per code) as a
  long table with a column per component: the codes go to one dimension, the others are fixed values.
- ``validate``: the table checked against the structure. Missing or unknown components, codes not in their code list,
  empty mandatory values, observations that are not numbers, periods that do not match the frequency, duplicate keys.
  It returns a ``ValidationReport`` and changes nothing.
- ``write_sdmx``: the table written as SDMX-CSV 1.0 or 2.0, or SDMX-ML 2.1 (structure-specific or generic) or 3.0,
  validated first. The data structure definitions are the office's; nothing here invents one.

    from pymetrix_official_stats.sdmx import read_structure, sdmx_frame, validate, write_sdmx
    dsd = read_structure("DF_CPI.xml")
    frame = sdmx_frame(cpi, dsd, code_dimension="COMMODITY", fixed={"FREQ": "M", "GEO_PICT": "FJ", "INDICATOR": "IDX"})
    validate(frame, dsd).raise_if_invalid()
    write_sdmx(frame, dsd, "cpi.xml", format="ml", sender="FJ_BOS")
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from pymetrix.errors import DataError, PluginUnavailable, SpecificationError

__all__ = ["FORMATS", "SdmxStructure", "ValidationIssue", "ValidationReport", "read_structure", "sdmx_frame", "validate",
           "write_sdmx"]

INSTALL = 'pip install "pymetrix-official-stats[sdmx]"'

# format name -> pysdmx.io.format.Format member
FORMATS = {"csv": "DATA_SDMX_CSV_1_0_0", "csv2": "DATA_SDMX_CSV_2_0_0", "ml": "DATA_SDMX_ML_2_1_STR",
           "ml-generic": "DATA_SDMX_ML_2_1_GEN", "ml3": "DATA_SDMX_ML_3_0"}

# a period's form by SDMX frequency code (CL_FREQ); other frequencies are not checked
_PERIOD = {"A": r"\d{4}(-A1)?", "S": r"\d{4}-S[12]", "Q": r"\d{4}-Q[1-4]", "M": r"\d{4}-(0[1-9]|1[0-2])",
           "W": r"\d{4}-W(0[1-9]|[1-4]\d|5[0-3])", "D": r"\d{4}-\d{2}-\d{2}", "B": r"\d{4}-\d{2}-\d{2}"}


def _pysdmx() -> Any:
    try:
        import pysdmx.io  # noqa: F401
        import pysdmx.io.pd  # noqa: F401
    except ImportError as exc:  # pysdmx, or its pandas or XML extras, missing
        raise PluginUnavailable(f"SDMX structures and output need pysdmx: {INSTALL} ({exc})") from exc
    import pysdmx

    return pysdmx


@dataclass(frozen=True)
class SdmxStructure:
    """A dataflow's (or a data structure's) components and their codes, read from a structure message. ``schema`` is
    pysdmx's ``Schema``, what the writer refers to; ``urn`` names it (``Dataflow=SPC:DF_CPI(3.2)``)."""

    schema: Any
    urn: str
    name: str = ""

    @property
    def components(self) -> list[Any]:
        return list(self.schema.components)

    @property
    def dimensions(self) -> list[str]:
        """The dimensions in key order, the time dimension last."""
        return [c.id for c in self.components if c.role.name == "DIMENSION"]

    @property
    def measures(self) -> list[str]:
        return [c.id for c in self.components if c.role.name == "MEASURE"]

    @property
    def attributes(self) -> list[str]:
        return [c.id for c in self.components if c.role.name == "ATTRIBUTE"]

    @property
    def time_dimension(self) -> str | None:
        return "TIME_PERIOD" if "TIME_PERIOD" in self.dimensions else None

    def component(self, cid: str) -> Any:
        for c in self.components:
            if c.id == cid:
                return c
        raise SpecificationError(f"{self.urn} has no component {cid!r}; it has {', '.join(c.id for c in self.components)}")

    def codes(self, cid: str) -> dict[str, str] | None:
        """A coded component's codes and their names; None for an uncoded one (free text, numbers, periods)."""
        enum = self.component(cid).enumeration
        if enum is None:
            return None
        return {str(code.id): str(code.name or "") for code in enum.items}

    def __repr__(self) -> str:
        return f"SdmxStructure({self.urn}: {', '.join(self.dimensions)} | {', '.join(self.measures)})"


def read_structure(source: str | bytes | Path, flow: str | None = None) -> SdmxStructure:
    """A structure message (SDMX-ML 2.1 or 3.0, or SDMX-JSON) with a data structure definition and its code lists: a
    path, the message as a string or bytes. With a dataflow in it (``flow=`` its id, when there are several), data
    written refer to the dataflow; else to the data structure. The message is checked against the SDMX schemas
    (XSD) as it is read."""
    _pysdmx()
    from msgspec.structs import replace
    from pysdmx.io import read_sdmx

    if isinstance(source, bytes):
        source = source.decode("utf-8-sig")
    if isinstance(source, Path) or (isinstance(source, str) and not source.lstrip().startswith(("<", "{"))):
        path = Path(source)
        if not path.is_file():
            raise SpecificationError(f"no structure message at {path}")
        source = path
    message = read_sdmx(source, validate=True)
    dsds = message.get_data_structure_definitions() if message.structures else []
    if not dsds:
        raise DataError("the structure message has no data structure definition (ask with references=all or "
                        "references=descendants, or the data structure itself)")
    try:
        flows = message.get_dataflows()
    except Exception:  # pysdmx raises when a message has none
        flows = []
    if flow is not None:
        flows = [f for f in flows if f.id.upper() == flow.upper()]
        if not flows:
            raise SpecificationError(f"the structure message has no dataflow {flow!r}")
    if len(flows) > 1:
        raise SpecificationError(f"the structure message has {len(flows)} dataflows ({', '.join(f.id for f in flows)}); "
                                 "choose one with flow=")
    if flows:
        f = flows[0]
        ref = f.structure if isinstance(f.structure, str) else getattr(f.structure, "short_urn", "")
        dsd = next((d for d in dsds if d.short_urn == ref), None)
        if dsd is None:
            raise DataError(f"the dataflow {f.id} refers to {ref}, which the message does not hold")
        schema = replace(f, structure=dsd).to_schema()
        return SdmxStructure(schema, f.short_urn, str(f.name or ""))
    if len(dsds) > 1:
        raise SpecificationError(f"the structure message has {len(dsds)} data structures and no dataflow")
    return SdmxStructure(dsds[0].to_schema(), dsds[0].short_urn, str(dsds[0].name or ""))


def _period(p: Any, freq: str | None = None) -> str:
    """A period in SDMX's form: 2024, 2024-Q1, 2024-01, 2024-01-31."""
    if isinstance(p, pd.Period):
        code = p.freqstr[0]
        if code in "AY":
            return str(p.year)
        if code == "Q":
            return f"{p.year}-Q{p.quarter}"
        if code == "M":
            return f"{p.year}-{p.month:02d}"
        return p.strftime("%Y-%m-%d")
    if isinstance(p, pd.Timestamp):
        if freq == "M":
            return f"{p.year}-{p.month:02d}"
        if freq == "Q":
            return f"{p.year}-Q{p.quarter}"
        if freq == "A":
            return str(p.year)
        return p.strftime("%Y-%m-%d")
    return str(p)


def sdmx_frame(data: Any, structure: SdmxStructure, *, code_dimension: str, fixed: Mapping[str, str] | None = None,
               attributes: Mapping[str, str] | None = None, codes: Mapping[str, str] | None = None) -> pd.DataFrame:
    """A table with a row per period and a column per code (a ``PriceIndex``'s ``to_frame()``, which is taken as it is)
    as SDMX's long form: a column per component, the codes in ``code_dimension``, ``fixed`` the other dimensions'
    values and ``attributes`` the attributes' (both by component id). ``codes`` maps the office's codes to the code
    list's (e.g. ``{"0": "_T"}`` for the all-items code); a code it does not map is kept as it is, for ``validate`` to
    report. Missing values are left out."""
    if hasattr(data, "to_frame") and not isinstance(data, pd.DataFrame | pd.Series):
        data = data.to_frame()
    if isinstance(data, pd.Series):
        data = data.to_frame(data.name or "_T")
    if not isinstance(data, pd.DataFrame):
        raise SpecificationError("give a table with a row per period and a column per code, or a PriceIndex")
    fixed = dict(fixed or {})
    attributes = dict(attributes or {})
    for cid in [code_dimension, *fixed, *attributes]:
        structure.component(cid)  # each named component exists
    time = structure.time_dimension or "TIME_PERIOD"
    freq = fixed.get("FREQ")
    measure = structure.measures[0] if structure.measures else "OBS_VALUE"
    long = data.rename(columns=lambda c: (codes or {}).get(str(c), str(c))).stack(future_stack=True).dropna()
    out = pd.DataFrame({code_dimension: long.index.get_level_values(1).astype(str),
                        time: [_period(p, freq) for p in long.index.get_level_values(0)],
                        measure: long.to_numpy(dtype=float)})
    for cid, value in {**fixed, **attributes}.items():
        out[cid] = str(value)
    order = [c.id for c in structure.components if c.id in out.columns]
    return out[order].sort_values([d for d in structure.dimensions if d in out.columns], kind="stable").reset_index(drop=True)


@dataclass(frozen=True)
class ValidationIssue:
    """One problem: the component, what is wrong (``kind``), how many rows, and an example."""

    component: str
    kind: str
    rows: int
    detail: str

    def __str__(self) -> str:
        return f"{self.component}: {self.kind} ({self.rows} row{'s' if self.rows != 1 else ''}): {self.detail}"


@dataclass(frozen=True)
class ValidationReport:
    """What ``validate`` found: ``issues`` (errors) and ``warnings`` (e.g. a column the structure does not have,
    which SDMX output leaves out). ``ok`` when there are no errors."""

    structure: str
    rows: int
    issues: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_frame(self) -> pd.DataFrame:
        rows = [{"severity": s, **vars(i)} for s, found in (("error", self.issues), ("warning", self.warnings)) for i in found]
        return pd.DataFrame(rows, columns=["severity", "component", "kind", "rows", "detail"])

    def raise_if_invalid(self) -> ValidationReport:
        if self.issues:
            raise DataError(f"the data do not match {self.structure}:\n" + "\n".join(f"- {i}" for i in self.issues))
        return self

    def __str__(self) -> str:
        head = f"{self.rows} rows against {self.structure}: " + ("valid" if self.ok else f"{len(self.issues)} problem(s)")
        return "\n".join([head, *(f"- {i}" for i in self.issues), *(f"- (warning) {w}" for w in self.warnings)])


def _example(values: pd.Series, limit: int = 5) -> str:
    seen = list(dict.fromkeys(values.astype(str)))
    return ", ".join(repr(v) for v in seen[:limit]) + (f" and {len(seen) - limit} more" if len(seen) > limit else "")


def validate(data: pd.DataFrame, structure: SdmxStructure) -> ValidationReport:
    """``data`` (a column per component, a row per observation) checked against the structure: every dimension and
    the measure present and filled, mandatory attributes filled, coded values in their code lists, the measure a
    number, each period in its frequency's form, and no two rows for one key and period."""
    if not isinstance(data, pd.DataFrame):
        raise SpecificationError("validate a table with a column per component (sdmx_frame makes one)")
    issues: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []
    n = len(data)
    known = {c.id for c in structure.components}
    for col in data.columns:
        if str(col) not in known and str(col) not in ("DATAFLOW", "STRUCTURE", "STRUCTURE_ID", "ACTION"):
            warnings.append(ValidationIssue(str(col), "not in the structure", n, "left out of SDMX output"))
    for comp in structure.components:
        role = comp.role.name
        mandatory = role in ("DIMENSION", "MEASURE") or bool(comp.required)
        if comp.id not in data.columns:
            if mandatory:
                issues.append(ValidationIssue(comp.id, f"missing {role.lower()}", n, "no such column"))
            continue
        col = data[comp.id]
        empty = col.isna() | (col.astype(str).str.strip() == "")
        if mandatory and empty.any():
            issues.append(ValidationIssue(comp.id, "empty", int(empty.sum()), f"rows {_example(data.index[empty].to_series())}"))
        filled = col[~empty]
        allowed = structure.codes(comp.id)
        if allowed is not None:
            bad = ~filled.astype(str).isin(allowed)
            if bad.any():
                issues.append(ValidationIssue(comp.id, "not in the code list", int(bad.sum()), _example(filled[bad])))
        elif role == "MEASURE" or (comp.dtype is not None and comp.dtype.name in ("DOUBLE", "FLOAT", "DECIMAL", "INTEGER",
                                                                                   "LONG", "SHORT")):
            numeric = pd.to_numeric(filled, errors="coerce")
            bad = numeric.isna()
            if bad.any():
                issues.append(ValidationIssue(comp.id, "not a number", int(bad.sum()), _example(filled[bad])))
    time = structure.time_dimension
    if time and time in data.columns and "FREQ" in data.columns:
        periods, freqs = data[time].astype(str), data["FREQ"].astype(str)
        bad = pd.Series(False, index=data.index)
        for f, pattern in _PERIOD.items():
            rows = freqs == f
            bad |= rows & ~periods.str.fullmatch(pattern)
        if bad.any():
            pairs = freqs[bad] + " " + periods[bad]
            issues.append(ValidationIssue(time, "period does not match FREQ", int(bad.sum()), _example(pairs)))
    key = [d for d in structure.dimensions if d in data.columns]
    if key and len(key) == len(structure.dimensions):
        dup = data.duplicated(subset=key, keep=False)
        if dup.any():
            examples = data.loc[dup, key].astype(str).agg(".".join, axis=1)
            issues.append(ValidationIssue(".".join(key), "duplicate key and period", int(dup.sum()), _example(examples)))
    return ValidationReport(structure.urn, n, issues, warnings)


def write_sdmx(data: pd.DataFrame, structure: SdmxStructure, path: str | Path | None = None, *, format: str = "csv",
               sender: str = "PYMETRIX", check: bool = True, **header: Any) -> str:
    """``data`` written as SDMX ``format``: ``"csv"`` (SDMX-CSV 1.0), ``"csv2"`` (SDMX-CSV 2.0), ``"ml"`` (SDMX-ML
    2.1 structure-specific, a series per key), ``"ml-generic"`` (SDMX-ML 2.1 generic) or ``"ml3"`` (SDMX-ML 3.0).
    Validated first (``check=False`` to skip); columns the structure does not have are left out. ``sender`` and
    other ``header`` fields (``id``, ``test``, ``prepared``, ``receiver``) go to an SDMX-ML message's header.
    Returns the message, and writes it to ``path`` when given."""
    _pysdmx()
    from pysdmx.io import write_sdmx as _write
    from pysdmx.io.format import Format
    from pysdmx.io.pd import PandasDataset
    from pysdmx.model.message import Header

    if format not in FORMATS:
        raise SpecificationError(f"format is one of {', '.join(FORMATS)}, not {format!r}")
    if check:
        validate(data, structure).raise_if_invalid()
    columns = [c.id for c in structure.components if c.id in data.columns]
    frame = data[columns].reset_index(drop=True)
    measure = structure.measures[0] if structure.measures else None
    if measure in frame.columns:
        frame[measure] = pd.to_numeric(frame[measure], errors="coerce")
    for c in columns:
        if c != measure:
            frame[c] = frame[c].astype("string")
    dataset = PandasDataset(structure=structure.schema, data=frame)
    fmt = Format[FORMATS[format]]
    kwargs: dict[str, Any] = {}
    if format.startswith("ml"):
        receiver = header.pop("receiver", None)
        if receiver is not None:
            from pysdmx.model import Organisation

            header["receiver"] = [Organisation(id=str(receiver))]
        kwargs["header"] = Header(sender=sender, **header)
        if structure.time_dimension:  # time series: a series per key, its observations by period
            kwargs["dimension_at_observation"] = {structure.schema.short_urn: structure.time_dimension}
    elif header:
        raise SpecificationError(f"header fields ({', '.join(header)}) are for SDMX-ML; SDMX-CSV has no header")
    out = _write([dataset], fmt, **kwargs)
    # the same message on every platform: pysdmx's CSV ends lines with os.linesep (\r\n on Windows)
    text = (out if isinstance(out, str) else str(out)).replace("\r\n", "\n")
    if path is not None:
        Path(path).write_text(text, encoding="utf-8", newline="")  # as returned, not translated again
    return text
