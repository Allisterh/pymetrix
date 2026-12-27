"""The report dialog: workspace objects to an Excel, Word, HTML or Markdown report."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

from .registry import Command, Widget, command
from .._positional import positional

if TYPE_CHECKING:
    from .session import Session


def _names(text: str) -> list[str]:
    return [s.strip() for s in text.split(",") if s.strip()]


def report_notes(rep: Any, session: Session, names: list[str]) -> Any:
    """Add the plugins' notes (extension API 1.6, the ``report_notes`` group) on the results ``names``: one section per
    note's heading, a line per result. A note that fails is left out, with a warning; it never stops the report."""
    import warnings

    from ..extension import ReportNote
    from ..plugins import load, registry

    load("report_notes")
    sections: dict[str, list[str]] = {}
    for entry in registry("report_notes").entries(available=True):
        spec = entry.obj
        if not isinstance(spec, ReportNote):
            continue
        for name in names:
            try:
                line = spec.note(session, name)
            except Exception as exc:  # noqa: BLE001 - a plugin's note must not stop the report
                warnings.warn(f"the report note {entry.qualified} failed on {name}: {exc}", stacklevel=2)
                continue
            if line:
                sections.setdefault(spec.heading, []).append(str(line))
    for heading, lines in sections.items():
        rep.heading(heading, 1)
        for line in lines:
            rep.text(line)
    return rep


def _short(code: str, limit: int = 160) -> str:
    code = " ".join(code.split())
    return code if len(code) <= limit else code[: limit - 1] + "…"


def _names_of(values: list[str]) -> str:
    unique = list(dict.fromkeys(values))
    return unique[0] if len(unique) == 1 else ", ".join(unique[:-1]) + " and " + unique[-1]


def ai_use_statement(session: Session) -> list[str]:
    """How AI was used in the session's recorded work, as sentences for a report's "Use of AI" section
    (``Report.ai_use``): the steps an AI assistant proposed and a person ran (``CommandRecord.proposed_by``), the steps
    an AI agent took itself through the MCP server (``CommandRecord.agent``), each with its code, and what plugins add
    (the ``ai_use`` group, ``AIUseNote``: an assistant's questions, model and what was sent). An empty list when the
    record shows no AI use: then a report has no such section. A plugin's note that fails is left out, with a warning."""
    import warnings

    from ..extension import AIUseNote
    from ..plugins import load, registry

    steps = [(i, r) for i, r in enumerate(session.history, 1) if r.ok]
    proposed = [(i, r) for i, r in steps if r.proposed_by]
    taken = [(i, r) for i, r in steps if r.agent]
    lines: list[str] = []
    if proposed or taken:
        parts = []
        if proposed:
            parts.append(f"{len(proposed)} {'was' if len(proposed) == 1 else 'were'} proposed by an AI assistant "
                         f"({_names_of([r.proposed_by for _, r in proposed])}) and run by a person from "
                         f"{'its dialog' if len(proposed) == 1 else 'their dialogs'}")
        if taken:
            parts.append(f"{len(taken)} {'was' if len(taken) == 1 else 'were'} taken by an AI agent "
                         f"({_names_of([r.agent for _, r in taken])}) through pymetrix's MCP server")
        lines.append(f"Of the {len(steps)} steps recorded in this project, {', and '.join(parts)}.")
        for i, r in sorted([*proposed, *taken]):
            who = f"proposed by {r.proposed_by}" if r.proposed_by else f"taken by {r.agent}"
            lines.append(f"Step {i} ({who}): {_short(r.code)}")
    load("ai_use")
    for entry in registry("ai_use").entries(available=True):
        spec = entry.obj
        if not isinstance(spec, AIUseNote):
            continue
        try:
            added = [str(line) for line in (spec.lines(session) or ()) if str(line).strip()]
        except Exception as exc:  # noqa: BLE001 - a plugin's note must not stop the report
            warnings.warn(f"the AI-use note {entry.qualified} failed: {exc}", stacklevel=2)
            continue
        lines += added
    if not lines:
        return []
    code_by_agent = sum(1 for _, r in taken if type(r.command).__name__ == "RunCode")
    how = ("An AI assistant only proposes steps, which a person checks and runs; an AI agent runs pymetrix's own "
           "commands" + (f", and here also {code_by_agent} step{'s' if code_by_agent != 1 else ''} of Python it wrote"
                          if code_by_agent else "") + ". Every step is recorded with the project and replays when it "
           "is opened. Work done outside pymetrix is not recorded here.")
    return [*lines, how]


def _source_cautions(session: Session, names: list[str]) -> list[str]:
    """The "Using the saved copy" notices of the files the reported results were made from (``Session.source_cautions``)."""
    found = getattr(session, "source_cautions", None)
    return list(found(names)) if found is not None else []


@positional()
@command(menu="File/Export report...")
@dataclass(frozen=True)
class ExportReport(Command):
    """Write results to a report: Excel (each table on its own sheet), Word, HTML or Markdown (in order).

    Each result adds its summary and its graph (a forecast round its paths and graph with its judgement and
    conditions, reasons and all), under a heading with its name; Sections all adds every tab of its
    window. A template chooses the views instead: estimation_summary (summary, graph, diagnostics), forecast_round
    (fan charts, paths, judgement, accuracy) or technical_appendix (everything). The theme sets how figures look and
    the decimals in tables; the sample limits the dates drawn in figures. An appendix lists where the numbers come
    from: data vintages, samples, methods and the pymetrix version. Plugins' notes (Advanced) add a line about each
    result from a plugin, such as the lab book's count of the specifications tried. Word reports need python-docx
    (pip install "pymetrix[report]").
    """
    maturity: ClassVar[str] = "stable"

    topics: ClassVar[tuple[str, ...]] = ("reports",)
    writes_files: ClassVar[bool] = True  # the report's file: never written while a project opens

    objects: Annotated[str, Widget("object", source="Reportable", multiple=True, ordered=True, show_if=("use_outline", (False,)), help="results to include, in order")]
    path: Annotated[str, Widget("savefile", source="Excel (*.xlsx);;Word (*.docx);;Web page (*.html);;Markdown (*.md)",
                                help="the file to write: .xlsx, .docx, .html or .md")] = "report.xlsx"
    title: Annotated[str, Widget("text", help="the heading at the top of the report (and the Word document's title)")] = "Report"
    author: Annotated[str, Widget("text", help="the author shown under the title, with the date; empty = none")] = ""
    template: Annotated[str, Widget("named", source="report_templates", show_if=("use_outline", (False,)), empty="summary and graph",
                                    help="which views of each result; empty = summary and graph")] = ""
    theme: Annotated[str, Widget("named", advanced=True, source="themes", empty="the session's default",
                                 help="how figures look and the decimals in tables; empty = the session's default")] = ""
    start: Annotated[str, Widget("period", group="Dates in figures")] = ""
    end: Annotated[str, Widget("period", group="Dates in figures")] = ""
    all_sections: Annotated[bool, Widget("checkbox", advanced=True, show_if=("use_outline", (False,)),
                                         help="every tab of each result's window, not just its summary and graph")] = False
    provenance: Annotated[bool, Widget("checkbox", advanced=True, help="add the appendix of data vintages and methods")] = True
    plugin_notes: Annotated[bool, Widget("checkbox", advanced=True,
                                         help="add the plugins' notes on each result, such as the lab book's count of "
                                              "the specifications tried; they come from this session's record, so the "
                                              "recorded script does not write them again")] = False
    use_outline: Annotated[bool, Widget("checkbox", help="the report outline (the Report panel's items, headings and text) "
                                                         "instead of results")] = False
    date: Annotated[str, Widget("text", advanced=True, help="the date printed under the title; empty = today")] = ""
    figure_width: Annotated[float, Widget("number", min=2.0, max=20.0, step=0.5, advanced=True,
                                          help="the width figures are drawn at, in inches (their height keeps their shape)")] = 6.0
    outline: Annotated[str, Widget("hidden", help="the report outline, as JSON: taken from the Report panel when it opens this")] = ""
    cautions: Annotated[str, Widget("hidden", help="the cautions the report says at its top, as JSON: set from the session "
                                                   "when the step runs, so the recorded script says them too")] = ""
    ai_use: Annotated[bool, Widget("checkbox", advanced=True,
                                   help="add a statement of how AI was used (Use of AI) when the session's record shows "
                                        "any: the steps an assistant proposed or an AI agent took, and what an "
                                        "assistant was asked and sent")] = True
    ai_statement: Annotated[str, Widget("hidden", help="the statement of AI use, as JSON: set from the session when the step "
                                                       "runs, so the recorded script writes it too")] = ""

    @classmethod
    def from_outline(cls, session: Session, **fields: Any) -> ExportReport:
        """The dialog on the session's report outline (the Report panel's Export…)."""
        import json

        return cls(**{"objects": "", "path": "report.docx", **fields, "use_outline": True, "outline": json.dumps(session.report_outline)})

    def _items(self) -> list[dict[str, Any]]:
        import json

        return list(json.loads(self.outline)) if self.outline else []

    def _span(self) -> tuple[str | None, str | None] | None:
        return (self.start or None, self.end or None) if self.start or self.end else None

    def validate(self, session: Session) -> list[str]:
        if self.use_outline and not self.outline:
            return ["export the outline from the Report panel (its Export…), which gives this dialog the outline"]
        if self.use_outline:
            items = self._items()
            missing = sorted({i["source"] for i in items if i["kind"] == "item" and i["source"] not in session.objects})
            errors = [f"no object named {n!r} (it was added to the report, then removed or renamed)" for n in missing]
            if not self.path.lower().endswith((".xlsx", ".docx", ".html", ".htm", ".md")):
                errors.append("save the report as .docx, .html, .md or .xlsx")
            return errors + ([] if any(i["kind"] == "item" for i in items) else
                             ["the report outline is empty: use Add to report on a figure, a table or a result"])
        missing = [n for n in _names(self.objects) if n not in session.objects]
        errors = [f"no object named {n!r}" for n in missing]
        if not self.path.lower().endswith((".xlsx", ".docx", ".html", ".htm", ".md")):
            errors.append("save the report as .xlsx, .docx, .html or .md")
        if self.template and self.all_sections:
            errors.append("choose a template or all sections, not both")
        return errors + ([] if _names(self.objects) else ["choose what to put in the report"])

    def run(self, session: Session) -> Any:
        from ..report import Report

        if self.use_outline:  # the outline's items, headings and text, in its order
            rep = Report(self.title, author=self.author, provenance=self.provenance, theme=self.theme or None, span=self._span(), **self._extra())
            for item in self._items():
                if item["kind"] == "heading":
                    rep.heading(item["text"], item.get("level", 2))
                elif item["kind"] == "text":
                    rep.text(item["text"])
                else:
                    rep.add(session[item["source"]], caption=item.get("caption", ""), sections=[item["tab"]] if item.get("tab") else None)
            return self._cautioned(rep, session).save(self.path)
        if self.template:
            rep = Report.from_template(self.template, {n: session[n] for n in _names(self.objects)}, title=self.title, author=self.author,
                                       theme=self.theme or None, span=self._span(), date=self.date.strip() or None)
            rep.provenance = self.provenance
            if "figure_size" in self._extra():
                rep.figure_size = self._extra()["figure_size"]
            return self._cautioned(rep, session).save(self.path)
        rep = Report(self.title, author=self.author, provenance=self.provenance, theme=self.theme or None, span=self._span(), **self._extra())
        for name in _names(self.objects):
            rep.heading(name, 2)
            rep.add(session[name], sections="all" if self.all_sections else None)
        return self._cautioned(rep, session).save(self.path)

    def _extra(self) -> dict[str, Any]:
        """The date and figure size, when not the defaults."""
        out: dict[str, Any] = {"date": self.date.strip()} if self.date.strip() else {}
        if self.figure_width != 6.0:
            out["figure_size"] = (self.figure_width, None)
        return out

    def _reported(self) -> list[str]:
        """The results in the report, each once, in order."""
        names = [i["source"] for i in self._items() if i["kind"] == "item"] if self.use_outline else _names(self.objects)
        return list(dict.fromkeys(names))

    def _session_cautions(self, session: Session) -> list[str]:
        """What the report says at its top, from the session as it is: results out of date (or frozen while their
        inputs changed, or not computed), then what the results say about themselves (``metadata.result_cautions``:
        an optimiser that did not converge, "name: ...")."""
        from ..metadata import result_cautions

        reported = self._reported()
        about = _source_cautions(session, reported)  # a reopened project's changed source files: first, as the replay says them
        about += [] if getattr(session, "_recomputing", False) else session.cautions(reported)  # brought up to date
        about += [f"{n}: {c}" for n in reported for c in result_cautions(session.objects.get(n))]
        return list(dict.fromkeys(about))

    def as_recorded(self, session: Session) -> ExportReport:
        """The step as recorded: with the cautions the report says (``cautions``), worked out from the session each
        time it runs, so the recorded script writes the same report, cautions and all."""
        import json
        from dataclasses import replace

        shown = self._session_cautions(session)
        statement = ai_use_statement(session) if self.ai_use else []
        return replace(self, cautions=json.dumps(shown) if shown else "",
                       ai_statement=json.dumps(statement) if statement else "")

    def _recorded_statement(self) -> list[str]:
        import json

        return [str(line) for line in json.loads(self.ai_statement)] if self.ai_statement else []

    def _recorded_cautions(self) -> list[str]:
        import json

        return [str(c) for c in json.loads(self.cautions)] if self.cautions else []

    def _cautioned(self, rep: Any, session: Session) -> Any:
        """Results that were out of date (or frozen while their inputs changed), or whose optimiser did not converge
        (``metadata.result_cautions``), are said so at the top, as the recorded script says them (``cautions``); with
        ``plugin_notes``, the plugins' notes on the reported results (``ReportNote``) go in sections at the end."""
        recorded = self._recorded_cautions() if self.cautions else self._session_cautions(session)
        # a project reopened with a changed source file replays this step from its copy: the report says so first, as
        # the load does (and as the recorded cautions of a report exported after reopening list it)
        for caution in dict.fromkeys([*_source_cautions(session, self._reported()), *session.current_cautions, *recorded]):
            rep.caution(caution)
        if self.plugin_notes:
            report_notes(rep, session, self._reported())
        if self.ai_use:  # how AI was used, from the record: as recorded when the step was, so a replay writes the same
            rep.ai_use(self._recorded_statement() if self.ai_statement else ai_use_statement(session))
        return rep

    def to_code(self) -> str:
        code = self._code()
        if self.plugin_notes:  # they come from the session's record, which a script does not have
            code = "# the plugins' notes in this report came from the session's record; this script does not add them\n" + code
        return code

    def _code(self) -> str:
        options = ([f"author={self.author!r}"] if self.author else []) + ([f"theme={self.theme!r}"] if self.theme else []) \
            + ([f"span={self._span()!r}"] if self._span() else [])
        extra = self._extra()
        said = [f"report.caution({c!r})" for c in self._recorded_cautions()]  # as the report said them when written
        if self.ai_use and self._recorded_statement():  # the statement of AI use, as written from the session's record
            said.append(f"report.ai_use({self._recorded_statement()!r})")
        if self.template and not self.use_outline:  # the outline wins: run ignores template and all_sections with it
            results = "{" + ", ".join(f"{n!r}: {n}" for n in _names(self.objects)) + "}"
            dated = [f"date={extra['date']!r}"] if "date" in extra else []
            lines = [f"report = Report.from_template({self.template!r}, {results}, title={self.title!r}{''.join(', ' + o for o in options + dated)})"]
            lines += [] if self.provenance else ["report.provenance = False"]
            lines += [f"report.figure_size = {extra['figure_size']!r}"] if "figure_size" in extra else []
            lines += said
            lines.append(f"report.save({self.path!r})")
            return "\n".join(lines)
        args = [repr(self.title)] + options + ([] if self.provenance else ["provenance=False"]) + [f"{k}={v!r}" for k, v in extra.items()]
        sections = ', sections="all"' if self.all_sections else ""
        lines = [f"report = Report({', '.join(args)})"]
        if self.use_outline:  # every item written out, so the report is written again without the app
            for item in self._items():
                if item["kind"] == "heading":
                    lines.append(f"report.heading({item['text']!r}, {item.get('level', 2)})")
                elif item["kind"] == "text":
                    lines.append(f"report.text({item['text']!r})")
                else:
                    caption = f", caption={item['caption']!r}" if item.get("caption") else ""
                    tab = f", sections=[{item['tab']!r}]" if item.get("tab") else ""
                    lines.append(f"report.add({item['source']}{caption}{tab})")
            lines += said
            lines.append(f"report.save({self.path!r})")
            return "\n".join(lines)
        lines += [f"report.heading({n!r}, 2).add({n}{sections})" for n in _names(self.objects)]
        lines += said
        lines.append(f"report.save({self.path!r})")
        return "\n".join(lines)

