"""A review bundle: one zip a referee or reviewer can check offline.

``export_review_bundle(project, path)`` (``pymetrix-labbook review-bundle``) writes a zip holding:

- the workfile, as it is (at the path its deposit's inventory gives it, else by its file name);
- ``labbook.jsonl``: its lab book, the hash chain as the workfile keeps it, readable without pymetrix;
- the deposit's inventory (``SUBMISSION.json``) and each publication file it lists that is present, at the paths the
  inventory names, when the workfile has a deposit (the one given, or the workfile's folder when its inventory names
  this workfile), so ``pymetrix-labbook verify-submission`` runs in the unpacked bundle as it did in the deposit;
- ``REVIEW.md``: what the checks found, for a person to read: the verification headline and how far it went, the
  sessions, their authors and environments, the fits with their estimates, the declared branches and their verdicts,
  the external preparation steps and whether their outputs still match, the deposit's files, the bundle's contents
  with their SHA-256, and **How to check this**: the commands that repeat each check;
- ``REVIEW.html``: the same report as a web page, rendered from ``REVIEW.md``'s text: one self-contained file, its
  style inline, with no script and no link out, so it reads offline in any browser.

The bundle is deterministic: its entries are sorted, each with the same fixed time and permissions, so the same inputs
give the same bytes (``REVIEW.md`` and ``REVIEW.html`` hold no time of their own). It records no personal path or host
name: files are named relative to the bundle, and the report's text has the workfile's folder taken out, the home
folder written as ``~`` and the host name as ``<host>``, as the lab book's own environment records keep neither. The
workfile and its lab book are included as they are: their entries were hash-chained when written, so they cannot be
edited here. When the lab book quotes the folders the work was done in (a step reading a file by its full path, a
save's path), ``ReviewBundle.warnings`` and ``REVIEW.md`` say so, without naming them.
"""

from __future__ import annotations

import hashlib
import html
import io
import os
import re
import tempfile
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any
from ._beta import positional

__all__ = ["REVIEW", "REVIEW_HTML", "ReviewBundle", "export_review_bundle"]

REVIEW = "REVIEW.md"  # the summary for a person, at the top of the bundle
REVIEW_HTML = "REVIEW.html"  # the same summary as a self-contained web page
CHAIN = "labbook.jsonl"  # the workfile's lab book, as it keeps it
FIXED_TIME = (1980, 1, 1, 0, 0, 0)  # every entry's time: the earliest a zip can hold, so the bytes do not depend on when
MAX_TERMS = 6  # estimates shown for each fit in REVIEW.md


@dataclass
class ReviewBundle:
    """A review bundle written by ``export_review_bundle``: where, its files (name, bytes, SHA-256; ``REVIEW.md`` and
    ``REVIEW.html`` included), the text of ``REVIEW.md``, the headline, whether the workfile (and its deposit)
    verified, and the text of ``REVIEW.html``."""

    path: Path
    files: list[tuple[str, int, str]] = field(default_factory=list)
    review: str = ""
    headline: str = ""
    ok: bool = True
    # what the bundle could not keep out: e.g. the lab book quotes the folders the work was done in (hash-chained)
    warnings: list[str] = field(default_factory=list)
    html: str = ""  # REVIEW.html: the report as a self-contained web page

    def __str__(self) -> str:
        return f"Review bundle {self.path.name}: {len(self.files)} file(s) · {self.headline}"


def _sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _private(text: str, folders: Iterable[Path]) -> str:
    """``text`` without personal paths or the host name: the workfile's (and deposit's) folder taken out, the home
    folder as ``~``, the host name as ``<host>``."""
    from .environment import _private as without_home

    forms: set[str] = set()
    for folder in folders:
        for form in (str(folder), str(folder.resolve()), folder.resolve().as_posix()):
            if len(form.rstrip("/\\")) > 1:
                forms.add(form.rstrip("/\\"))
    for form in sorted(forms, key=len, reverse=True):
        text = re.sub(re.escape(form) + r"[\\/]", "", text)
        text = re.sub(re.escape(form) + r"(?![\w.-])", ".", text)
    return without_home(text)


def _md(text: Any) -> str:
    """A value for a Markdown table cell: one line, its pipes escaped."""
    return str(text).replace("\n", " ").replace("|", "\\|")


def _number(value: Any) -> str:
    return "–" if not isinstance(value, (int, float)) or isinstance(value, bool) else f"{value:.6g}"


def _find_inventory(project: Path, deposit: str | Path | None) -> Any:
    """The deposit's inventory: the one given (a folder or its ``SUBMISSION.json``), else the workfile's folder's,
    when it names this workfile; None when there is none."""
    from .submission import INVENTORY, Inventory, _inside

    if deposit is not None:
        given = Path(deposit)
        return Inventory.load(given / INVENTORY if given.is_dir() else given)
    beside = project.parent / INVENTORY
    if not beside.is_file():
        return None
    try:
        inventory = Inventory.load(beside)
    except (ValueError, OSError, UnicodeDecodeError):
        return None
    named = _inside(inventory.folder, inventory.data.get("workfile", {}).get("path"))
    same = named is not None and named.is_file() and named.resolve() == project.resolve()
    return inventory if same else None


def _members(project: Path, inventory: Any, chain_blob: bytes, notes: list[str]) -> tuple[dict[str, bytes], str]:
    """The bundle's files (all but ``REVIEW.md``), name -> bytes, and the workfile's name among them."""
    from .submission import INVENTORY, _inside

    members: dict[str, bytes] = {}
    workfile_name = project.name
    if inventory is not None:
        recorded = inventory.data.get("workfile", {}).get("path")
        if _inside(inventory.folder, recorded) is not None:
            workfile_name = PurePosixPath(str(recorded)).as_posix()
        members[INVENTORY] = inventory.path.read_bytes()
        for output in inventory.outputs:
            if not isinstance(output, Mapping):
                continue
            rel = str(output.get("path", ""))
            file = _inside(inventory.folder, rel)
            name = PurePosixPath(rel).as_posix()
            if file is None:
                notes.append(f"{output.get('label') or rel} names a file outside the deposit: not included")
            elif name in (REVIEW, REVIEW_HTML, CHAIN, INVENTORY, workfile_name):
                notes.append(f"{output.get('label') or rel} ({name}) has the name of a file the bundle keeps for "
                             "itself: not included")
            elif not file.is_file():
                notes.append(f"{output.get('label') or rel} ({name}) is missing from the deposit: not included")
            else:
                members[name] = file.read_bytes()
    members[workfile_name] = project.read_bytes()
    members[CHAIN] = chain_blob
    return members, workfile_name


def _quoted_folders(chain_blob: bytes, project: Path) -> bool:
    """Whether the lab book quotes the workfile's folder or the home folder (a step's code reading a file by its
    absolute path, a save's path): kept, as the hash chain covers it, and said."""
    text = chain_blob.decode("utf-8", "replace").replace("\\\\", "\\")
    folders = {str(project.parent.resolve()), str(project.parent.absolute()), str(Path.home())}
    return any(len(f.rstrip("/\\")) > 1 and f in text for f in folders)


def _fits_section(chain: Any, result: Any) -> list[str]:
    from .tried import outcome_counts
    from .verify import _replayable

    current, alternatives = _replayable(chain)
    fits = {n: w for n, w in current.items() if isinstance(w.get("estimates"), Mapping)}
    by_name = {a.name: a for a in result.manifest}
    lines = ["## Fits", ""]
    if not fits:
        lines.append("The workfile has no fits the lab book recorded.")
    else:
        lines += ["Each current fit, with the estimates the lab book recorded when it was made (8 significant digits; "
                  "standard errors in brackets) and what the replay compared.", "",
                  "| Result | Entry | Outcome | Sample | N | Estimates (SE) | Replay |", "|---|---|---|---|---|---|---|"]
        for name, w in sorted(fits.items(), key=lambda kv: (kv[1].get("seq") or 0, kv[0])):
            pairs = list(w["estimates"].items())
            shown = "; ".join(f"{t} {_number(p[0] if isinstance(p, list) and p else None)} "
                              f"({_number(p[1] if isinstance(p, list) and len(p) > 1 else None)})"
                              for t, p in pairs[:MAX_TERMS])
            if len(pairs) > MAX_TERMS:
                shown += f"; … {len(pairs) - MAX_TERMS} more"
            art = by_name.get(name)
            if result.replay == "not run":
                replay = "not run (record only)"
            elif art is None:
                replay = "not in the replay"
            elif art.differs:
                replay = "differs: " + ", ".join(art.differs)
            elif art.compared:
                replay = "matched: " + ", ".join(k for k, v in art.criteria.items() if v == "matched")
            else:
                replay = art.reason or "not checked"
            lines.append(f"| {_md(name)} | {w.get('seq')} | {_md(w.get('outcome', ''))} | {_md(w.get('sample', ''))} | "
                         f"{w.get('nobs', '–')} | {_md(shown)} | {_md(replay)} |")
    if alternatives:
        lines += ["", f"Fits kept in the lab book and no longer in the project ({len(alternatives)}): "
                  + "; ".join(f"{n} (entry {w.get('seq')}, {w.get('gone')})" for n, w in alternatives) + "."]
    counts = outcome_counts(chain)
    if counts:
        lines += ["", "What was tried: " + "; ".join(f"{o}: {s} specification(s) in {n} fit(s), kept or not"
                                                     for o, (s, n) in sorted(counts.items())) + "."]
    return lines


def _external_section(chain: Any, result: Any) -> list[str]:
    from .verify import describe_actor

    steps = [e for e in chain.entries if e.get("event") == "external_step" and isinstance(e.get("data"), dict)]
    lines = ["## External preparation", ""]
    if not steps:
        return lines + ["No preparation step run outside PyMetrix was declared (`declare_external_step`). Work done "
                        "outside PyMetrix leaves no entry unless it is declared."]
    lines.append("Steps run outside PyMetrix, as declared (self-reported), with their files' SHA-256. The prepared "
                 "files are not in this bundle: put one beside the workfile, or give it with `--source FILE`, to check "
                 "it.")
    for entry in steps:
        data = entry["data"]
        lines += ["", f"- **{_md(data.get('name') or '?')}** (entry {entry.get('seq')}, declared by "
                  f"{describe_actor(entry.get('by'))})" + (f": `{data['command']}`" if data.get("command") else "")]
        for what in ("inputs", "outputs"):
            for item in data.get(what, []) or []:
                if isinstance(item, Mapping):
                    lines.append(f"  - {what[:-1]}: {item.get('file')} ({item.get('bytes', '?')} bytes, SHA-256 "
                                 f"`{item.get('sha256')}`)")
        if data.get("note"):
            lines.append(f"  - note: {data['note']}")
    if result.external:
        lines += ["", "Checked:"] + [f"- {line}" for line in result.external]
    return lines


def _review(project: Path, name: str, chain: Any, result: Any, submission: Any, members: dict[str, bytes],
            notes: list[str], bundle_name: str, warnings: list[str]) -> str:
    from ._version import __version__
    from .submission import INVENTORY

    digest = _sha256(members[name])
    lines = [f"# Review bundle: {name}", "",
             f"Made with pymetrix-labbook {__version__} from the workfile in this bundle. What follows is what the "
             "checks found when it was made; **How to check this**, at the end, repeats each one.", "",
             "## Verification", "", f"**{submission.headline if submission is not None else result.headline}**", "",
             f"- Workfile: `{name}`, SHA-256 `{digest}`",
             f"- Lab book: {result.entries} entries, head `{result.head}`"]
    if submission is not None:
        lines.append(f"- Workfile check: {result.headline}")
    if result.replay != "not run":
        lines.append(f"- {result.replayed} result(s) replayed" + (f" · {len(result.unchecked)} object(s) not checked"
                                                                   if result.unchecked else ""))
    if result.environment:
        lines.append(f"- Environment: {result.environment_line}")
    lines.append(f"- Scope: {result.scope_line}")
    if result.boundary:
        lines.append(f"- {result.boundary}")
    lines += [f"- {x}" for x in result.inputs]
    for title, items in (("Errors", result.errors), ("Warnings", result.warnings), ("Not checked", result.notes)):
        if items:
            lines += ["", f"### {title}", ""] + [f"- {x}" for x in items]
    lines += ["", "## Sessions and authors", "",
              "Who acted, as each interface reports it: account labels and declared authors are self-reported, not "
              "proof of identity.", ""]
    sessions = [f"- {line}".replace("\n    ", "\n  - ") for line in result.sessions]
    lines += sessions or ["- No session was recorded with an identifier (a lab book written before sessions were "
                          "recorded)."]
    if result.actors:
        lines += ["", "Steps by who took them:", ""] + [f"- {actor}: {n} step(s)" for actor, n in result.actors.items()]
    lines += [""] + _fits_section(chain, result)
    lines += ["", "## Declared branches", ""]
    if result.branches:
        lines.append("Sibling workfiles the author declared (`declare_branches`), compared with this one when the "
                     "bundle was made (they are not in the bundle):")
        lines.append("")
        for branch, status in result.branches.items():
            verdict = result.branch_verdicts.get(branch, "present, not compared") if status == "present" else "missing"
            lines.append(f"- {branch}: {verdict}")
    else:
        lines.append("No branches were declared: the verification covers this workfile only.")
    lines += [""] + _external_section(chain, result)
    lines += ["", "## Submission", ""]
    if submission is None:
        lines.append(f"No submission inventory ({INVENTORY}) names this workfile: the bundle has no publication files.")
    else:
        stage = f" ({submission.stage})" if submission.stage else ""
        lines += [f"The deposit's inventory{stage}: {submission.headline}", "",
                  f"Workfile replay: {submission.replay} · numerical output: {submission.numbers} · publication "
                  f"files: {submission.files}", ""]
        if submission.outputs:
            lines += ["| Label | File | Kind | Made by | File check | Numbers | Cites |", "|---|---|---|---|---|---|---|"]
            for o in submission.outputs:
                cites = "; ".join(o.citations) or ", ".join(o.results) or "–"
                lines.append(f"| {_md(o.label)} | `{_md(o.path)}` | {o.kind} | {_md(o.made_by)} | {o.file} | "
                             f"{o.numbers} ({o.values}) | {_md(cites)} |")
        if submission.errors:
            lines += ["", "Errors:", ""] + [f"- {x}" for x in submission.errors]
    if notes:
        lines += ["", "Left out of the bundle:", ""] + [f"- {x}" for x in notes]
    lines += ["", "## Contents of this bundle", "", f"Besides this report, as `{REVIEW}` and as `{REVIEW_HTML}` (the "
              "same report as a web page, which cannot hold its own SHA-256):", "",
              "| File | Bytes | SHA-256 |", "|---|---|---|"]
    listed = {**members, REVIEW_HTML: None}
    lines += [f"| `{_md(n)}` | – | – (this report as a web page) |" if b is None else
              f"| `{_md(n)}` | {len(b)} | `{_sha256(b)}` |" for n, b in sorted(listed.items())]
    lines += ["", f"The workfile and `{CHAIN}` are included as they are. Lab-book entries are hash-chained when written, "
              "so nothing in them is taken out here."]
    lines += [f"Note: {w}." for w in warnings]
    folder = bundle_name.removesuffix(".zip") or "review"
    check = ["## How to check this", "",
             "Each check runs offline, from the files in this bundle. With Python 3.11 or later:", "", "```bash",
             'pip install --pre "pymetrix[labbook]"',
             f"python -m zipfile -e {bundle_name} {folder}      # or unzip it",
             f"cd {folder}",
             f"pymetrix-labbook verify {name}             # the chain, the save log, the steps, and a replay",
             f"pymetrix-labbook verify --strict {name}    # exit 2 unless the numerical replay was complete"]
    if submission is not None:
        check.append("pymetrix-labbook verify-submission . --strict   # the inventory, each file's bytes and numbers")
    check += [f"pymetrix-labbook sessions {name}           # who worked, declared authors, environments",
              f"pymetrix-labbook show {name}               # every lab-book entry", "```", "",
              f"Compare each file's SHA-256 with the table above (`sha256sum FILE`, or `Get-FileHash FILE` in "
              f"PowerShell). `{CHAIN}` is the workfile's lab book as it keeps it: each line is an entry holding the "
              "SHA-256 of the one before it, so it can be read and checked without pymetrix."]
    if any(e.get("event") == "external_step" for e in chain.entries):
        check.append("")
        check.append(f"To check a declared preparation step's output, put the file beside `{name}` (or add "
                     f"`--source FILE` to `verify`): the report then says \"Prepared input matches declared step\" "
                     "or \"differs\".")
    text = "\n".join(lines + [""] + check) + "\n"
    return _private(text, [project.parent])


STYLE = """
body { font: 15px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color: #1d232a; background: #fff;
       max-width: 72rem; margin: 0 auto; padding: 1.5rem 1rem 3rem; }
h1 { font-size: 1.6rem; margin: 0 0 .75rem; }
h2 { font-size: 1.25rem; margin: 2rem 0 .5rem; padding-bottom: .25rem; border-bottom: 1px solid #d0d7de; }
h3 { font-size: 1.05rem; margin: 1.25rem 0 .4rem; }
p, ul { margin: .5rem 0; }
ul ul { margin: .15rem 0; }
code, pre { font: 13px/1.45 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
code { background: #f2f4f6; padding: .05rem .3rem; border-radius: 3px; overflow-wrap: anywhere; }
pre { background: #f2f4f6; padding: .75rem 1rem; border-radius: 4px; overflow-x: auto; }
pre code { background: none; padding: 0; }
.table { overflow-x: auto; margin: .5rem 0; }
table { border-collapse: collapse; font-size: 14px; }
th, td { border: 1px solid #d0d7de; padding: .3rem .55rem; text-align: left; vertical-align: top; }
th { background: #f2f4f6; }
@media (prefers-color-scheme: dark) {
  body { color: #e6e8eb; background: #16191d; }
  h2, th, td { border-color: #3a4048; }
  code, pre, th { background: #23282e; }
}
@media print { body { max-width: none; } pre, .table { overflow: visible; } }
"""


def _inline(text: str) -> str:
    """One line of the report's Markdown as HTML: escaped, with ``code`` and **bold**."""
    out = []
    for i, part in enumerate(re.split(r"(`[^`]*`)", text)):
        if i % 2:
            out.append(f"<code>{html.escape(part[1:-1], quote=False)}</code>")
        else:
            escaped = html.escape(part, quote=False)
            out.append(re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped))
    return "".join(out)


def _cells(row: str) -> list[str]:
    """A Markdown table row's cells, its escaped pipes kept as pipes."""
    row = row.strip()[1:]
    if row.endswith("|") and not row.endswith("\\|"):
        row = row[:-1]
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", row)]


def _review_html(review: str) -> str:
    """``REVIEW.md``'s text as a self-contained web page: headings, paragraphs, lists (one level nested), tables and
    code blocks, the style inline; no script, no link, nothing fetched. The same text, the same bytes."""
    lines = review.splitlines()
    title = lines[0].lstrip("# ").strip() if lines and lines[0].startswith("# ") else "Review bundle"
    body: list[str] = []
    paragraph: list[str] = []
    depth = 0  # lists open: 0, 1 or 2

    def close_lists(to: int = 0) -> None:
        nonlocal depth
        while depth > to:
            body.append("</li></ul>")
            depth -= 1

    def flush() -> None:
        if paragraph:
            body.append(f"<p>{_inline(' '.join(paragraph))}</p>")
            paragraph.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            flush()
            close_lists()
            block = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i])
                i += 1
            body.append("<pre><code>" + html.escape("\n".join(block), quote=False) + "</code></pre>")
        elif line.startswith("|"):
            flush()
            close_lists()
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            i -= 1
            head, rest = _cells(rows[0]), [r for r in rows[1:] if not re.fullmatch(r"\|(\s*:?-+:?\s*\|)+", r.strip())]
            body.append('<div class="table"><table><thead><tr>' + "".join(f"<th>{_inline(c)}</th>" for c in head)
                        + "</tr></thead><tbody>")
            body += ["<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in _cells(r)) + "</tr>" for r in rest]
            body.append("</tbody></table></div>")
        elif m := re.match(r"(#{1,3}) (.*)", line):
            flush()
            close_lists()
            level = len(m.group(1))
            body.append(f"<h{level}>{_inline(m.group(2))}</h{level}>")
        elif m := re.match(r"( *)- (.*)", line):
            flush()
            want = 2 if m.group(1) else 1
            if want > depth:
                while depth < want:
                    body.append("<ul><li>")
                    depth += 1
            else:
                close_lists(want)
                body.append("</li><li>")
            body.append(_inline(m.group(2)))
        elif not line.strip():
            flush()
            close_lists()
        else:
            close_lists()
            paragraph.append(line.strip())
        i += 1
    flush()
    close_lists()
    return ("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">\n"
            f"<title>{_inline(title)}</title>\n<style>{STYLE}</style>\n</head>\n<body>\n"
            + "\n".join(body) + "\n</body>\n</html>\n")


def _zip(members: dict[str, bytes]) -> bytes:
    """The members in a zip with sorted entries, a fixed time and fixed permissions: the same members, the same bytes."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3  # Unix, whatever system writes it
            info.external_attr = 0o100644 << 16  # a regular file, rw-r--r--
            z.writestr(info, members[name], compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return out.getvalue()


@positional(2)
def export_review_bundle(project: str | Path, path: str | Path | None = None, *, deposit: str | Path | None = None,
                         replay: bool = True, trust: bool | None = None, sources: Any = None) -> ReviewBundle:
    """Write a review bundle for a saved workfile (see the module docstring) to ``path``: a zip file, or a folder for
    ``<workfile>-review.zip`` (by default, beside the workfile). ``deposit``: the deposit's folder or its
    ``SUBMISSION.json`` (by default, the workfile's folder when its inventory names this workfile). ``replay``,
    ``trust`` and ``sources`` are passed to ``verify`` (and ``verify_submission``). The bundle is written whether the
    checks pass or not: ``ReviewBundle.ok`` says whether they did, and ``REVIEW.md`` what they found."""
    from ._archive import open_project
    from .chain import Chain
    from .recorder import FILE, KEY
    from .submission import verify_submission
    from .verify import verify

    project = Path(project)
    if not project.is_file():
        raise ValueError(f"{project}: no such workfile")
    with open_project(project) as z:
        try:
            chain_blob = z.read(f"attachments/{KEY}/{FILE}")
        except KeyError:
            raise ValueError(f"{project.name} has no lab book: it was never saved with pymetrix-labbook installed") from None
    chain = Chain.from_bytes(chain_blob)
    inventory = _find_inventory(project, deposit)
    submission = None
    if inventory is not None:
        submission = verify_submission(inventory.path, project, replay=replay, trust=trust, sources=sources)
        result = submission.workfile
    else:
        result = verify(project, replay=replay, trust=trust, sources=sources)
    target = Path(path) if path is not None else project.parent
    if target.is_dir():
        target = target / f"{project.stem}-review.zip"
    notes: list[str] = []
    members, name = _members(project, inventory, chain_blob, notes)
    warnings = []
    if _quoted_folders(chain_blob, project):
        warnings.append("the lab book quotes the folders the work was done in (a file read by its full path, where the "
                        "project was saved); they are part of its hash chain, so the workfile and its lab book keep "
                        "them, while this report names none")
    review = _review(project, name, chain, result, submission, members, notes, target.name, warnings)
    members[REVIEW] = review.encode("utf-8")
    page = _review_html(review)  # from the report's text, its paths and host name already taken out
    members[REVIEW_HTML] = page.encode("utf-8")
    blob = _zip(members)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, scratch = tempfile.mkstemp(prefix=".review-", suffix=".zip", dir=target.parent)
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(blob)
        os.replace(scratch, target)
    except BaseException:
        Path(scratch).unlink(missing_ok=True)
        raise
    ok = result.ok and (submission is None or submission.ok)
    return ReviewBundle(target, [(n, len(b), _sha256(b)) for n, b in sorted(members.items())], review,
                        submission.headline if submission is not None else result.headline, ok, warnings, page)
