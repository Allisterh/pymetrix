"""Changes made in the spreadsheet editor, as steps: recorded in the history and script,
saved in projects and replayed. Each replaces the dataset with an edited copy.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

from ..errors import SpecificationError
from .registry import Command, Widget, command, existing_series, migration
from .._positional import positional

if TYPE_CHECKING:
    from .session import Session

_DATA = Widget("object", source="Dataset", help="the dataset to change (it is replaced by the changed copy)")


def _key(parts: list[str]) -> Any:
    return parts[0] if len(parts) == 1 else tuple(parts)


@positional()
@command(menu=None)
@dataclass(frozen=True)
class EditData(Command):
    """Values typed or pasted into the spreadsheet editor."""
    maturity: ClassVar[str] = "beta"

    label: ClassVar[str] = "Spreadsheet"  # where the step came from, in the History panel

    data: Annotated[str, _DATA]
    edits: Annotated[str, Widget("text", help='JSON list of [series, row key parts, value or null], e.g. [["c", ["2020Q1"], 1.2]]')]

    def cells(self) -> dict[str, dict[Any, Any]]:
        out: dict[str, dict[Any, Any]] = {}
        for name, parts, value in json.loads(self.edits):
            out.setdefault(name, {})[_key(parts)] = value
        return out

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:dataset.edit", Ref(self.data), output=self.data, recorded_by=self.command_id, values=self.cells())

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu=None)
@dataclass(frozen=True)
class RenameSeries(Command):
    """Rename a series; recipes of derived series that use it follow."""
    maturity: ClassVar[str] = "stable"

    label: ClassVar[str] = "Spreadsheet"  # where the step came from, in the History panel

    data: Annotated[str, _DATA]
    old: Annotated[str, Widget("text", help="the series to rename")]
    new: Annotated[str, Widget("text", help="its new name")]

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:dataset.rename", Ref(self.data), output=self.data, recorded_by=self.command_id, **{self.old: self.new})

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu=None)
@dataclass(frozen=True)
class DropSeries(Command):
    """Remove series from a dataset."""
    maturity: ClassVar[str] = "stable"

    label: ClassVar[str] = "Spreadsheet"  # where the step came from, in the History panel

    data: Annotated[str, _DATA]
    series: Annotated[str, Widget("text", help="comma-separated series to remove")]

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:dataset.drop", Ref(self.data), output=self.data, recorded_by=self.command_id,
                         names=tuple(s.strip() for s in self.series.split(",") if s.strip()))

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu=None)
@dataclass(frozen=True)
class FreezeSeries(Command):
    """Keep a derived series' values but drop its recipe, so it can be edited."""
    maturity: ClassVar[str] = "beta"

    label: ClassVar[str] = "Spreadsheet"  # where the step came from, in the History panel

    data: Annotated[str, _DATA]
    series: Annotated[str, Widget("text", help="comma-separated derived series to freeze")]

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:dataset.freeze", Ref(self.data), output=self.data, recorded_by=self.command_id,
                         names=tuple(s.strip() for s in self.series.split(",") if s.strip()))

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu=None)
@dataclass(frozen=True)
class SeriesInfo(Command):
    """A series' description: label, units, description, source and how it is measured."""
    maturity: ClassVar[str] = "stable"

    label: ClassVar[str] = "Spreadsheet"  # where the step came from, in the History panel

    data: Annotated[str, _DATA]
    series: Annotated[str, Widget("text", help="the series to describe")]
    info: Annotated[str, Widget("text", help='JSON object of the fields to set, e.g. {"units": "USD bn"}')]

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:dataset.with_info", Ref(self.data), output=self.data, recorded_by=self.command_id,
                         name=self.series, **json.loads(self.info))

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Data/Calculate series...")
@dataclass(frozen=True)
class GenerateSeries(Command):
    """Add a series from a formula, such as `dlog(y)` or `c / y * 100`.

    With Keep up to date (the default) it is a derived series: it keeps its formula, and is recomputed when a series it
    uses changes, and so is anything derived from it in turn. Untick it for values computed once that stay as
    computed (like EViews' genr). To make one for each of several series, fill in *For each*: a list
    (`gdp cons inv`), wildcards (`*_sa`, `ip_*`) or the series picked in the dataset's series browser (Generate for
    each…), or choose a Selection made with Data → Select series. Series and Formula are then templates: `{x}` (or
    `{s}`) is each series, `{1}`, `{2}`... the parts a wildcard matched (`ip_*` with `{1}_growth`). The preview lists
    every new series before it is made, and the step records them all, written out, in one call.

    Within (under Advanced) assigns only the periods or rows of a sample, a named one or a first and last period,
    and keeps the other values (missing in a new series): EViews' smpl, then y = .... A formula that uses the series
    it assigns is then computed one period at a time, so y[-1]*1.02 grows y through the sample.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("derived-series", "generate-for-each")

    series: Annotated[str, Widget("text", help="name of the new series: a plain name, e.g. ly or growth; "
                                               "with For each, a template such as {x}_g or dl_{x}")]
    formula: Annotated[str, Widget("formula", help="expression of existing series, e.g. log(y), c / y * 100, y[-1]; computed over "
                                                   "all periods; with For each, a template such as 100*d(log({x}))")]
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    keep_updated: Annotated[bool, Widget("checkbox", help="keep the formula, so the series follows its inputs (a derived series); "
                                                          "untick for values computed once")] = True
    replace: Annotated[bool, Widget("checkbox", help="replace a series of the same name, if there is one")] = False
    for_each: Annotated[str, Widget("text", group="For each", help="make one series for each of these: names (gdp cons inv), "
                                                                   "wildcards (*_sa, ip_*) or both; empty: just one series")] = ""
    selection: Annotated[str, Widget("object", source="Selection", group="For each",
                                     help="or a selection made with Data > Select series: one series for each of its series")] = ""
    within: Annotated[str, Widget("object", source="Sample", advanced=True, group="Within",
                                  help="assign only the rows of this named sample and keep the others' values; "
                                       "empty: every row, or the periods below")] = ""
    start: Annotated[str, Widget("period", advanced=True, group="Within", help="assign from this period only (with End: "
                                                                               "EViews' smpl before y = ...)")] = ""
    end: Annotated[str, Widget("period", advanced=True, group="Within", help="assign up to this period only")] = ""

    schema_version: ClassVar[int] = 4  # 2: replace (schema-1 steps replaced silently); for_each added with a default;
    # 3: within, start and end (assignment within a sample), so a step that uses them is refused by older versions by name;
    # 4: keep_updated on by default (steps saved before without it keep fixed values); selection added with a default

    def _each(self, session: Session | None = None) -> Any:
        """What *For each* runs over: the named selection's series, or the list and wildcards typed."""
        if self.selection and session is not None and self.selection in session.objects:
            return list(session.objects[self.selection])
        return self.for_each

    def _looping(self) -> bool:
        return bool(self.for_each.strip() or self.selection)

    def _within(self) -> Any:
        """The sample to assign within, for the call: the named one (a reference), the periods given, or None."""
        from ..codec import Ref
        from ..data import Sample

        if self.within:
            return Ref(self.within)
        return Sample(start=self.start or None, end=self.end or None) if self.start or self.end else None

    def preview(self, session: Session) -> Any:
        """What *For each* would make (``pymetrix.data.each.preview_each``): a row per new series, checked."""
        from ..data.each import preview_each

        data = session.objects.get(self.data)
        return preview_each(data, self._each(session), self.series, self.formula, replace=self.replace, derived=self.keep_updated,
                            data_name=self.data)

    def preview_rows(self, session: Session) -> dict[str, Any] | None:
        """The dialog's preview table (None: nothing to preview, a single series): ``headings``, ``rows`` (new series,
        formula, note), ``marks`` per row (``"error"``, ``"warning"`` or ``""``), a ``summary`` and whether it can run
        (``ok``)."""
        if not self._looping():
            return None
        headings = ["New series", "Formula", "Note"]
        if self.data not in session.objects:
            return {"headings": headings, "rows": [], "marks": [], "summary": f"no dataset named {self.data!r}", "ok": False}
        found = self.preview(session)
        marks = {"error": "error", "exists": "error", "replaces": "warning"}
        errors = found.errors()
        replacing = sum(r.status == "replaces" for r in found.rows)
        summary = "; ".join(errors) if errors else (f"{len(found.rows)} new series" + (f", {replacing} replacing existing ones"
                                                                                         if replacing else ""))
        return {"headings": headings, "rows": [(r.name, r.formula, r.note) for r in found.rows],
                "marks": [marks.get(r.status, "") for r in found.rows], "summary": summary, "ok": not errors}

    def validate(self, session: Session) -> list[str]:
        if self.within and (self.start or self.end):
            return ["Within: choose a named sample or give periods, not both"]
        if self.keep_updated and (self.within or self.start or self.end):
            return ["Keep up to date makes a series that follows its formula in every period: clear Within, or untick Keep up to date"]
        if self.within and self.within not in session.objects:
            return [f"no sample named {self.within!r}"]
        if self.selection and self.for_each.strip():
            return ["For each: list the series or choose a selection, not both"]
        if self.selection and self.selection not in session.objects:
            return [f"no selection named {self.selection!r}"]
        if self._looping():
            return self.preview(session).errors() if self.data in session.objects else [f"no dataset named {self.data!r}"]
        if not self.series.isidentifier():
            return [f"{self.series!r} is not a valid series name"]
        if self.data not in session.objects:
            return [f"no dataset named {self.data!r}"]
        if self.keep_updated and re.search(rf"(?<![\w.]){re.escape(self.series)}(?!\w)", self.formula):
            return [f"the formula uses {self.series} itself, which a series kept updated cannot: untick Keep up to date to "
                    "compute it once, or give the new series another name"]
        return existing_series(session, self.data, [self.series], self.replace)

    def formulas(self, session: Session | None = None) -> dict[str, str]:
        """New name -> formula: the one series, or with *For each* each series it stands for in the dataset."""
        if not self._looping():
            return {self.series: self.formula}
        if session is None or self.data not in session.objects:
            raise SpecificationError("For each needs the dataset, to find the series it names")
        found = self.preview(session)
        if not found.ok:
            raise SpecificationError("; ".join(found.errors()))
        return found.formulas()

    def to_call(self, session: Session | None = None) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        verb = "derive" if self.keep_updated else "with_series"
        within = self._within()
        return make_call(f"pymetrix:dataset.{verb}", Ref(self.data), output=self.data, recorded_by=self.command_id,
                         **({"within": within} if within is not None else {}), **self.formulas(session))

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        if self._looping():  # without the dataset to expand it in: the helper that does (the step records the expansion)
            within = self._within()
            options = (", derived=True" if self.keep_updated else "") + (", replace=True" if self.replace else "") + (
                f", within={self.within if self.within else repr(within)}" if within is not None else "")
            each = self.selection or repr(self.for_each)
            return f"{self.data} = {self.data}.with_each({each}, {self.series!r}, {self.formula!r}{options})"
        return self.to_call().to_code()


@migration("pymetrix:generate_series", 2)
def _generate_within(fields: dict[str, Any]) -> dict[str, Any]:  # schema 3: within, start and end, empty by default
    """A step saved before assignment within a sample assigned every row: empty Within fields do the same."""
    return fields


@migration("pymetrix:generate_series", 3)
def _generate_fixed_before(fields: dict[str, Any]) -> dict[str, Any]:  # schema 4: keep_updated on by default
    """A step saved before Keep up to date was on by default, and that left it out, made fixed values: it still does."""
    fields.setdefault("keep_updated", False)
    return fields
