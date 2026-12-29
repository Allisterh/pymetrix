"""Checking a project's lab book: deterministic checks, with no AI involved.

``verify(path)`` reads the project file and checks, in order:

1. **The chain:** every entry's hash, its number and its link to the entry before (``Chain.check``).
2. **Coverage:** the project's save log against the lab book. A save made without the lab book active, or more saves
   than the lab book recorded, means work the lab book did not see.
3. **The steps:** the project's steps, as saved, are those the lab book recorded at its last save.
4. **The replay** (``replay=True``): the project is opened, which runs its steps again, and each current result is
   compared with the fingerprints the lab book recorded when it was made. The replay manifest
   (``Verification.manifest``) names each object and what was compared for it: **Data values** for a dataset; **Fit
   coefficients**, **Covariance or standard errors** and **Actual sample** (with N) for a fit. Lab books recorded
   before pymetrix-labbook 0.1.0a2 hold a fit's coefficients only: those fits are compared on their coefficients,
   and the rest is shown as "older fingerprint: coefficients only", not as a mismatch.
5. **The inputs:** which input the replay used for each dataset read from outside the project (the snapshot embedded
   in the project, or the file it refers to), and, when a source file is supplied (``sources``) or outside reads are
   approved (``trust=True``), whether that file matches the raw SHA-256 recorded when it was imported.
6. **The brief** (``brief_report``): whether one was written before the work, objectives with no analysis, analyses
   linked to no objective, and hypotheses added only after results on them existed.
7. **The plan** (``plan.plan_report``): planned data read before the plan was locked, planned specifications not run,
   exploratory steps since, and changes to the plan.
8. **What was tried** (``tried.outcome_counts``): how many specifications of each outcome were fitted.

Beside these, and never counted as a failure:

- **The environment** (``Verification.environment``): "Same recorded environment", "Environment differs" (naming
  what changed, "numpy 2.5.5 → 2.6.0rc1", between the recorded sessions or in this replay) or "Original environment
  unspecified" (lab books from before environments were recorded); each session's account label, declared author,
  interface and environment (``Verification.sessions``).
- **The scope** (``Verification.scope``): "This workfile only", with the fits recorded in this workfile, and the sibling
  workfiles the author declared (``environment.declare_branches``): each present beside it is compared with it
  (``compare_runs`` on the fits both have; the branch replayed in memory when this workfile is, else both from their
  lab books' records; never written), in a few words ("study-r2.pymx: same sample, identical results (2 shared
  fits)"); the rest are listed as missing.
- **External preparation** (``Verification.external``): each step declared with ``declare_external_step`` (a Stata
  do-file, an R script, an edit by hand), and for each of its outputs present beside the workfile (or supplied with
  ``sources``, by file name) whether its bytes still have the SHA-256 declared: "Prepared input matches declared
  step" or "Prepared input differs from declared step" (a warning, and not complete for ``--strict``); an output
  not present is "not checked".

What the replay cannot check is listed object by object rather than passed over: typed code not run because it is not
trusted, steps whose plugin is missing, results not computed because their source is unavailable, exports (which are
never run on opening), objects with no fingerprint (charts, tables, workbooks, diagnostics) and fits the lab book
recorded that are no longer in the project (undone, removed or replaced).

``Verification.headline`` says how far the checks went, and ``Verification.complete`` (``pymetrix-labbook verify
--strict``) whether the numerical replay was complete.
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._archive import open_project
from .chain import Chain
from ._beta import positional
from .recorder import (COEFFICIENTS, DATA_VALUES, FILE, KEY, OUTPUTS, SAMPLE, UNCERTAINTY, fingerprint_parts,
                       saved_history_fingerprint)

__all__ = ["Artifact", "Verification", "actors", "brief_report", "describe_actor", "verify"]

SCOPE = "This workfile only"  # what a verification of one workfile covers

# the headlines (Verification.headline)
NOT_RUN = "Chain and save coverage verified · project replay not run"
BLOCKED = "Record verified · numerical replay blocked by unavailable source"
INCOMPLETE = "Record verified · project replay incomplete"
PREPARED = "Verified from prepared input · raw preparation outside this workfile"
COMPLETE = "Chain, save coverage and project replay verified"
OLDER = "older fingerprint: coefficients only"
EMBEDDED = "Replayed from embedded snapshot"
REFERENCED = "Replayed from referenced file"
NOT_COMPARED = "delivered source not checked"
SAVED_COPY = "Using the saved copy"  # how pymetrix's notice of a changed source file begins

# a note or brief that says the data were prepared before they came in (a cleaned file, a design made elsewhere)
_PREPARED_WORDS = re.compile(r"prepar|pre-?process|clean(ed|ing)|outside (this|the) (session|workfile|project)", re.IGNORECASE)
_OUTPUT_TYPES = re.compile(r"figure|chart|plot|table|report|workbook|export", re.IGNORECASE)


@dataclass
class Artifact:
    """One object in the replay manifest: what it is, the lab-book entry that made it, and each criterion checked
    ("matched", "differs", "not recorded", or "older fingerprint: coefficients only"); ``reason`` says why an object
    was not checked at all."""

    name: str
    kind: str
    entry: int | None = None
    criteria: dict[str, str] = field(default_factory=dict)
    reason: str = ""
    nobs: int | None = None

    @property
    def compared(self) -> bool:
        return any(v in ("matched", "differs") for v in self.criteria.values())

    @property
    def differs(self) -> list[str]:
        return [k for k, v in self.criteria.items() if v == "differs"]

    def __str__(self) -> str:
        where = f"{self.kind}, entry {self.entry}" if self.entry is not None else self.kind
        parts = []
        for criterion, status in self.criteria.items():
            n = f" (N {self.nobs})" if criterion == SAMPLE and self.nobs is not None and status == "matched" else ""
            parts.append(f"{criterion} {status}{n}")
        if self.reason:
            parts.append(f"not checked: {self.reason}")
        return f"{self.name} ({where}): " + " · ".join(parts)


@dataclass
class Verification:
    """What ``verify`` found: errors (the lab book or the project is not what it should be), warnings (gaps the lab
    book cannot account for) and notes (what could not be checked, and why); with a replay, the manifest of what was
    compared for each object and the inputs the replay used."""

    path: str
    entries: int = 0
    head: str = ""
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    checked: list[str] = field(default_factory=list)  # what was checked and passed
    actors: dict[str, int] = field(default_factory=dict)  # who took the steps: "agent claude-ai (mcp)" -> steps
    replay: str = "not run"  # "not run", "complete", "incomplete", "blocked" (a source unavailable) or "refused"
    manifest: list[Artifact] = field(default_factory=list)  # each object, and what was compared for it
    inputs: list[str] = field(default_factory=list)  # the input each dataset was replayed from, and the source check
    sources: dict[str, str] = field(default_factory=dict)  # dataset -> "matches", "differs", "unavailable" or "not checked"
    blocked: list[str] = field(default_factory=list)  # results not replayed because a source was unavailable
    boundary: str = ""  # the first recorded input, when its preparation happened outside the workfile
    # publication file -> "matches", "matches rerun", "differs", "missing" or "numbers differ" (``verify_submission``)
    publication: dict[str, str] = field(default_factory=dict)
    # the environment: "Same recorded environment", "Environment differs" or "Original environment unspecified";
    # context only, never an error
    environment: str = ""
    environment_changes: list[str] = field(default_factory=list)  # "numpy 2.5.5 → 2.6.0rc1 (session …, entry 8)"
    sessions: list[str] = field(default_factory=list)  # each session: who, declared author, interface, environment
    scope: str = SCOPE
    fits: int = 0  # the fits recorded in this workfile's lab book (kept or not)
    branches: dict[str, str] = field(default_factory=dict)  # declared sibling workfile -> "present" or "missing"
    branch_verdicts: dict[str, str] = field(default_factory=dict)  # present branch -> its comparison, in a few words
    # each declared external step's outputs: "Prepared input matches declared step: survey.csv (…)", "… differs …",
    # "… not checked …"; and prepared file -> "matches", "differs" or "not checked"
    external: list[str] = field(default_factory=list)
    prepared: dict[str, str] = field(default_factory=dict)

    @property
    def environment_line(self) -> str:
        """The environment status in a line, with what changed: "Environment differs: numpy 2.5.5 → 2.6.0rc1
        (session …, entry 8); pymetrix and the recorder unchanged"."""
        if not self.environment:
            return ""
        from .environment import unchanged_note

        if not self.environment_changes:
            return self.environment
        return (f"{self.environment}: {'; '.join(self.environment_changes)}"
                f"{unchanged_note([c.split(' (')[0] for c in self.environment_changes])} (context, not a failure)")

    @property
    def scope_line(self) -> str:
        """"This workfile only · 2 fits recorded in this workfile", with each declared branch present beside it and how
        it compares ("study-r2.pymx: same sample, identical results (2 shared fits)"), and those missing."""
        line = f"{self.scope} · {self.fits} fit{'' if self.fits == 1 else 's'} recorded in this workfile"
        if self.branches:
            present = [f"{n}: {self.branch_verdicts.get(n, 'present, not compared')}"
                       for n, s in self.branches.items() if s == "present"]
            missing = [n for n, s in self.branches.items() if s != "present"]
            line += f" · declared branches: {'; '.join(present) or 'none present'}; missing {', '.join(missing) or 'none'}"
        return line

    @property
    def ok(self) -> bool:
        """No errors (warnings and notes may remain)."""
        return not self.errors

    @property
    def replayed(self) -> int:
        """How many results the replay compared with the lab book's fingerprints."""
        return sum(1 for a in self.manifest if a.compared)

    @property
    def unchecked(self) -> list[Artifact]:
        """The objects the replay did not compare (each with its reason)."""
        return [a for a in self.manifest if not a.compared]

    @property
    def headline(self) -> str:
        """How far the checks went, in one line."""
        if self.errors:
            return f"NOT VERIFIED: {len(self.errors)} error(s)."
        if self.replay == "not run":
            return NOT_RUN
        if self.replay == "blocked":
            return BLOCKED
        if self.replay != "complete":
            return INCOMPLETE
        return PREPARED if self.boundary else COMPLETE

    @property
    def strict_problems(self) -> list[str]:
        """Why the verification is not complete, for editorial automation (``--strict``): errors, a replay not run or
        not complete, a supplied or approved source that differs or is unavailable, and (``verify_submission``) a
        publication file that is missing, differs, or whose numbers do not replay. Objects with no fingerprint
        (charts, workbooks) and alternatives no longer in the project are listed in the manifest, not counted here."""
        out = []
        if self.errors:
            out.append(f"{len(self.errors)} error(s)")
        if self.replay == "not run":
            out.append("project replay not run")
        elif self.replay != "complete":
            missing = self.blocked or [a.name for a in self.manifest if a.reason.startswith("not run")]
            out.append(f"project replay {self.replay}" + (f": not replayed {', '.join(missing)}" if missing else ""))
        out += [f"source of {name} {status}" for name, status in self.sources.items() if status in ("differs", "unavailable")]
        out += [f"prepared input {name} differs from its declared step" for name, status in self.prepared.items()
                if status == "differs"]
        out += [f"publication file {name} {status}" for name, status in self.publication.items()
                if status not in ("matches", "matches rerun")]
        return out

    @property
    def complete(self) -> bool:
        """No errors, a complete numerical replay, and no supplied or approved source that differs or is unavailable."""
        return not self.strict_problems

    def __str__(self) -> str:
        lines = [f"Lab book of {self.path}: {self.entries} entries, head {self.head[:16] or '-'}", self.headline]
        if self.replay != "not run":
            n = self.replayed
            line = f"{n} result{'' if n == 1 else 's'} replayed"
            if self.unchecked:
                line += f" · {len(self.unchecked)} object(s) not checked"
            lines.append(line)
        if self.environment:
            lines.append(f"Environment: {self.environment_line}")
        lines.append(f"Scope: {self.scope_line}")
        lines += self.external
        if self.boundary:
            lines.append(self.boundary)
        lines += self.inputs
        who = [f"{actor}: {n} step(s)" for actor, n in self.actors.items()]
        for title, items in (("Errors", self.errors), ("Warnings", self.warnings), ("Not checked", self.notes),
                             ("Replay manifest", [str(a) for a in self.manifest]), ("Who acted", who),
                             ("Sessions", self.sessions), ("Checked", self.checked)):
            if items:
                lines += ["", f"{title}:"] + [f"  - {x}" for x in items]
        return "\n".join(lines)


def _replayable(chain: Chain) -> tuple[dict[str, dict[str, Any]], list[tuple[str, dict[str, Any]]]]:
    """What the lab book says each current object is: the last recorded write of each name (with ``seq``, its entry),
    after taking out steps later undone (the latest of each undone code) and steps removed; and the fits it recorded
    that are no longer current (undone, removed or replaced), as (name, write)."""
    steps: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for entry in chain.entries:
        event, data = entry.get("event"), entry.get("data", {})
        if event == "step":
            steps.append({**data, "seq": entry.get("seq")})
        elif event in ("undone", "removed"):
            for code in reversed(data.get("codes", [])) if event == "undone" else data.get("codes", []):
                found = range(len(steps) - 1, -1, -1) if event == "undone" else range(len(steps))
                for i in found:
                    if steps[i].get("code") == code:
                        dropped.append({**steps.pop(i), "gone": f"{event} at entry {entry.get('seq')}"})
                        break
    writes: dict[str, dict[str, Any]] = {}
    replaced: list[tuple[str, dict[str, Any]]] = []
    for step in steps:
        for name, info in step.get("writes", {}).items():
            if name in writes:
                replaced.append((name, {**writes[name], "gone": f"replaced at entry {step['seq']}"}))
            writes[name] = {**info, "seq": step["seq"]}
    alternatives = [(n, {**w, "seq": s["seq"], "gone": s["gone"]}) for s in dropped for n, w in s.get("writes", {}).items()]
    alternatives += replaced
    fits = [(n, w) for n, w in alternatives if "estimates" in w or "outcome" in w]
    return writes, sorted(fits, key=lambda item: item[1].get("seq") or 0)


def _current_writes(chain: Chain) -> dict[str, dict[str, Any]]:
    """The last recorded write of each current name (see ``_replayable``)."""
    return _replayable(chain)[0]


def describe_actor(by: dict[str, Any] | None) -> str:
    """One actor as a line reads it: "PyMetrix app · local account geoff", "agent claude-ai 0.1.0 (mcp)"; for a
    Python call that declared no actor, "Python script · local account geoff · actor role unspecified" (the account
    label, as Python reports it); a name the author declared, "declared author Ana (self-reported) · Python script";
    "not recorded" for entries written before the lab book recorded who acted."""
    if not by:
        return "not recorded"
    if by.get("kind") == "person" and by.get("declared"):
        how = {"python": "Python script", "app": "PyMetrix app"}.get(by.get("via", ""), by.get("via", "?"))
        return f"declared author {by.get('name') or 'unknown'} (self-reported) · {how}"
    if by.get("kind") == "person" and by.get("via") == "python":
        return f"Python script · local account {by.get('name') or 'unknown'} · actor role unspecified"
    if by.get("kind") == "person" and by.get("via") == "app":
        return f"PyMetrix app · local account {by.get('name') or 'unknown'}"
    name = f" {by['name']}" if by.get("name") else ""
    return f"{by.get('kind', '?')}{name} ({by.get('via', '?')})"


def actors(chain: Chain) -> dict[str, int]:
    """How many steps (run or failed) each actor took, in the order they first acted."""
    counts: dict[str, int] = {}
    for entry in chain.entries:
        if entry.get("event") in ("step", "failed"):
            key = describe_actor(entry.get("by"))
            counts[key] = counts.get(key, 0) + 1
    return counts


def brief_report(chain: Chain) -> tuple[list[str], list[str], list[str]]:
    """What the lab book shows about the project brief: (warnings, notes, checked)."""
    warn: list[str] = []
    notes: list[str] = []
    checked: list[str] = []
    from .brief import _digest
    from .brief import briefs as all_briefs

    entries = [e for e in chain.entries if "unreadable" not in e]
    steps = [e for e in entries if e.get("event") == "step"]
    skipped = [e for e in entries if e.get("event") == "brief_skipped"]
    commitments = {e["seq"]: e for e in entries if e.get("event") == "brief_commitment"}
    revealed = [e for e in entries if e.get("event") == "brief_revealed"]
    for r in revealed:  # a revealed brief must be the one committed to
        data = r.get("data", {})
        committed = commitments.get(data.get("commitment"), {}).get("data", {}).get("hash")
        payload = {k: data[k] for k in ("brief", "salt") if k in data}
        if committed is None or _digest(payload) != committed:
            warn.append(f"the brief revealed at entry {r['seq']} does not match the commitment it names")
        else:
            checked.append(f"the brief revealed at entry {r['seq']} matches its commitment at entry {data['commitment']}")
    pending = sorted(set(commitments) - {r["data"].get("commitment") for r in revealed})
    for seq in pending:
        notes.append(f"a private brief was committed at entry {seq} (hash {commitments[seq]['data']['hash'][:16]}…) and "
                     "is not yet revealed: it cannot be checked until it is")
    briefs = [{"seq": seq, "data": data} for seq, data in all_briefs(chain)]
    if not briefs:
        if pending:
            first = pending[0]
            before = [e for e in steps if e["seq"] < first]
            if before:
                warn.append(f"the private brief was committed at entry {first}, after {len(before)} step(s) of work")
            return warn, notes, checked
        if skipped:
            notes.append(f"no project brief: skipped at entry {skipped[0]['seq']} ({skipped[0]['data'].get('reason', '')})")
        else:
            notes.append("no project brief was recorded: objectives and hypotheses cannot be checked")
        return warn, notes, checked
    first = briefs[0]["seq"]
    before = [e for e in steps if e["seq"] < first]
    if before:
        warn.append(f"the brief was written at entry {first}, after {len(before)} step(s) of work")
    else:
        checked.append(f"the brief: written at entry {first}, before any step")
    for amendment in briefs[1:]:
        notes.append(f"the brief was amended at entry {amendment['seq']}: {amendment['data'].get('reason', '')}")
    latest = briefs[-1]["data"]
    known = {**latest.get("objectives", {}), **latest.get("hypotheses", {})}
    tagged: dict[str, int] = {}  # id -> the entry of the first step linked to it
    untagged = 0
    for step in steps:
        ids = step.get("data", {}).get("objectives", [])
        if not ids:
            untagged += 1
        for i in ids:
            tagged.setdefault(i, step["seq"])
    unaddressed = [i for i in known if i not in tagged]
    if unaddressed:
        warn.append(f"objectives or hypotheses with no analysis linked to them: {', '.join(unaddressed)}")
    elif known:
        checked.append(f"every objective and hypothesis in the brief has analysis linked to it ({len(known)})")
    unknown = sorted(i for i in tagged if i not in known)
    if unknown:
        warn.append(f"steps are linked to ids the brief does not name: {', '.join(unknown)}")
    if untagged:
        notes.append(f"{untagged} step(s) are linked to no objective: exploratory work")
    for i, at in sorted(tagged.items(), key=lambda kv: kv[1]):
        added = next((b["seq"] for b in briefs if i in {**b["data"].get("objectives", {}), **b["data"].get("hypotheses", {})}), None)
        if added is not None and added > at:
            warn.append(f"{i} was added to the brief at entry {added}, after a step on it at entry {at}")
    return warn, notes, checked


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _source_for(name: str, recorded: str, sources: Any, project: Path, approved: bool) -> Path | None:
    """The file to compare with dataset ``name``'s recorded source: the one supplied for it (by the dataset's name, or
    with the same file name), else, when outside reads are approved, the recorded path (or the file of that name
    beside the project); None when there is nothing to compare with."""
    if isinstance(sources, Mapping):
        if name in sources:
            return Path(sources[name])
        given: Iterable[Any] = sources.values()
    else:
        given = sources or ()
    for path in map(Path, given):
        if recorded and path.name == Path(recorded).name:
            return path
    if approved and recorded:
        path = Path(recorded)
        beside = project.parent / path.name
        return path if path.is_file() or not beside.is_file() else beside
    return None


def _inputs(result: Verification, session: Any, manifest: dict[str, Any], path: Path, sources: Any,
            approved: bool) -> None:
    """Which input the replay used for each dataset read from outside the project, and the source check."""
    from pymetrix import Dataset

    references = manifest.get("references", {})
    pending = set(session.pending()) if session is not None else set(references)
    objects = session.objects if session is not None else {}
    for name in sorted(set(objects) | set(references)):
        obj = objects.get(name)
        if name in references and (obj is None or name in pending):
            file = references[name].get("source") or references[name].get("path", "")
            result.inputs.append(f"Not replayed · referenced file not read: {name} ({file})")
            result.sources[name] = "unavailable"
            continue
        if not isinstance(obj, Dataset):
            continue
        vintage = dict(getattr(obj.meta, "vintage", None) or {})
        policy = vintage.get("policy")
        if policy == "file" and vintage.get("embed") is False:
            result.inputs.append(f"{REFERENCED} · source matches the fingerprint saved with the project: {name} "
                                 f"({vintage.get('path') or vintage.get('source')})")
            result.sources[name] = "matches"
            continue
        if policy in ("as_of", "latest"):
            result.inputs.append(f"{EMBEDDED} · data service not checked: {name}")
            continue
        if policy != "file" or not vintage.get("source"):
            continue
        recorded, raw = str(vintage["source"]), str(vintage.get("sha256") or "")
        label = Path(recorded).name
        compare = _source_for(name, recorded, sources, path, approved)
        if compare is None:
            result.inputs.append(f"{EMBEDDED} · {NOT_COMPARED}: {name} ({label}"
                                 + (f", raw SHA-256 at import {raw})" if raw else ")"))
            result.sources[name] = "not checked"
        elif not raw:
            result.inputs.append(f"{EMBEDDED} · delivered source not checked, no raw SHA-256 was recorded at import: "
                                 f"{name} ({label})")
            result.sources[name] = "not checked"
        elif not compare.is_file():
            result.inputs.append(f"{EMBEDDED} · delivered source unavailable: {name} ({compare} not found)")
            result.sources[name] = "unavailable"
        else:
            delivered = _sha256(compare)
            if delivered == raw:
                result.inputs.append(f"{EMBEDDED} · delivered source matches: {name} ({compare.name}, SHA-256 {raw})")
                result.sources[name] = "matches"
            else:
                result.inputs.append(f"{EMBEDDED} · delivered source differs: {name} ({compare.name}, SHA-256 "
                                     f"{delivered}; at import {raw})")
                result.warnings.append(f"the source delivered for {name} ({compare.name}) is not the file imported: the "
                                       "replay used the embedded snapshot, not that file")
                result.sources[name] = "differs"


def _boundary(result: Verification, chain: Chain, session: Any) -> None:
    """The input boundary: the first recorded input read from a file, when a note or the brief says it was prepared
    before (the preparation is then not in this workfile)."""
    first = next((e for e in chain.entries if e.get("event") == "step" and not e.get("data", {}).get("reads")
                  and any(w.get("type") == "Dataset" for w in e.get("data", {}).get("writes", {}).values())), None)
    if first is None:
        return
    name = next(n for n, w in first["data"]["writes"].items() if w.get("type") == "Dataset")
    obj = session.objects.get(name) if session is not None else None
    vintage = dict(getattr(getattr(obj, "meta", None), "vintage", None) or {})
    if vintage.get("policy") != "file" or not vintage.get("source"):
        return
    file = Path(str(vintage["source"]).replace("\\", "/")).name
    digest = vintage.get("sha256") or "not recorded"
    declared = [e for e in chain.entries if e.get("event") == "external_step"
                and any(isinstance(o, dict) and (o.get("file") == file or (vintage.get("sha256") and o.get("sha256") == vintage["sha256"]))
                        for o in e.get("data", {}).get("outputs", []) or [])]
    said = [json.dumps(e.get("data", {}), ensure_ascii=False) for e in chain.entries if e.get("event") in ("note", "brief")]
    if declared:
        how = f"declared as external step {declared[-1]['data'].get('name')} (entry {declared[-1]['seq']})"
    elif any(_PREPARED_WORDS.search(text) for text in said):
        how = "described in a note"
    else:
        return
    result.boundary = (f"First recorded input: {name} from {file} (SHA-256 {digest}), entry {first['seq']}; its "
                       f"preparation is {how}, not recorded in this workfile")


def _manifest(result: Verification, chain: Chain, session: Any) -> None:
    """Each object of the replayed project, with what was compared for it; then exports, and the fits the lab book
    recorded that are no longer in the project."""
    current, alternatives = _replayable(chain)
    pending = session.pending()
    skipped = {n: r for r in session.history if getattr(r, "skipped", False) for n in r.outputs}
    held = {n: r for r in session.history if getattr(r, "held", False) for n in r.outputs}
    for name in sorted(set(session.objects) | set(pending) | set(skipped)):
        info = current.get(name, {})
        seq = info.get("seq")
        kind = info.get("type") or type(session.objects.get(name)).__name__
        if name in held:
            continue
        if name in pending or name in skipped:
            record = pending.get(name) or skipped[name]
            why = (getattr(record, "note", "") or record.error or "not computed on opening").removeprefix("not run on opening: ")
            result.manifest.append(Artifact(name, kind, seq, reason=f"not run on replay ({why})"))
            continue
        obj = session.objects[name]
        now = fingerprint_parts(obj)
        if not now:
            criteria = {OUTPUTS: "not checked"} if _OUTPUT_TYPES.search(kind) else {}
            result.manifest.append(Artifact(name, kind, seq, criteria, reason=f"no fingerprint for a {kind}"))
            continue
        if not info.get("fingerprint"):
            result.manifest.append(Artifact(name, kind, seq, reason="not made by a step the lab book recorded, so it has no fingerprint for it"))
            continue
        art = Artifact(name, kind, seq, nobs=info.get("nobs"))
        if DATA_VALUES in now:
            art.criteria[DATA_VALUES] = "matched" if now[DATA_VALUES] == info["fingerprint"] else "differs"
        else:
            art.criteria[COEFFICIENTS] = "matched" if now[COEFFICIENTS] == info["fingerprint"] else "differs"
            checks = info.get("checks")
            for criterion in (UNCERTAINTY, SAMPLE):
                if not isinstance(checks, dict):
                    art.criteria[criterion] = OLDER
                elif criterion not in checks or criterion not in now:
                    art.criteria[criterion] = "not recorded"
                else:
                    art.criteria[criterion] = "matched" if now[criterion] == checks[criterion] else "differs"
        result.manifest.append(art)
    for name, record in sorted(held.items()):
        result.manifest.append(Artifact(name, "export", current.get(name, {}).get("seq"), {OUTPUTS: "not checked"},
                                        reason="exports write files outside the project, so they are not run on opening"))
    for name, info in alternatives:
        result.manifest.append(Artifact(name, info.get("type", "fit"), info.get("seq"),
                                        reason=f"kept in the lab book, {info['gone']}; not in the project, so not "
                                               "replayed"))


@positional()
def verify(path: str | Path, replay: bool = True, trust: bool | None = None,
           sources: Mapping[str, str | Path] | Iterable[str | Path] | None = None) -> Verification:
    """Check a project's lab book (see the module docstring). ``trust`` is passed to ``load_project`` for the replay:
    None runs typed code only if it is trusted; True also approves reading the files the project reads outside
    itself, so the files its data were imported from are compared with the raw SHA-256 recorded at import.
    ``sources``: files to compare with those recorded at import, by dataset name ({"data": "us_macrodata.csv"}) or as
    a list matched by file name; each is reported as matching, differing or unavailable."""
    return _verify(path, replay, trust, sources)[0]


def _verify(path: str | Path, replay: bool = True, trust: bool | None = None,
            sources: Mapping[str, str | Path] | Iterable[str | Path] | None = None) -> tuple[Verification, Any]:
    """``verify``, with the replayed session (None when the project was not opened), for ``verify_submission``."""
    path = Path(path)
    result = Verification(str(path))
    with open_project(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        names = manifest.get("attachments", {}).get(KEY, [])
        blob = z.read(f"attachments/{KEY}/{FILE}") if FILE in names else None
    if blob is None:
        result.errors.append("the project has no lab book: it was never saved with pymetrix-labbook installed")
        return result, None
    chain = Chain.from_bytes(blob)
    result.entries, result.head = len(chain.entries), chain.head
    result.actors = actors(chain)

    # 1. the chain
    problems = chain.check()
    result.errors += [f"the chain is broken: {p}" for p in problems]
    if not problems:
        result.checked.append(f"the chain: {len(chain.entries)} entries, each hash and link intact")
    start = chain.entries[0] if chain.entries else {}
    if start.get("event") == "start" and start.get("data", {}).get("existing_steps"):
        result.notes.append(f"the lab book began on a project that already had {start['data']['existing_steps']} step(s); "
                            "the work before it is not recorded")

    # the brief (from the lab book alone)
    brief_warnings, brief_notes, brief_checked = brief_report(chain)
    result.warnings += brief_warnings
    result.notes += brief_notes
    result.checked += brief_checked
    from .plan import plan_report

    plan_warnings, plan_notes, plan_checked = plan_report(chain)
    result.warnings += plan_warnings
    result.notes += plan_notes
    result.checked += plan_checked
    from .tried import outcome_counts

    for outcome, (specs, n) in sorted(outcome_counts(chain).items()):
        result.notes.append(f"{outcome}: {specs} specification(s) fitted ({n} fit(s), kept or not)")

    # 2. coverage: the save log against the lab book's saves
    log = [s for s in manifest.get("save_log", []) if not s.get("copy")]
    first = next((i for i, s in enumerate(log) if KEY in s.get("recorders", {})), None)
    if first is None:
        result.errors.append("the save log has no save with the lab book active")
    else:
        for s in log[first:]:
            if KEY not in s.get("recorders", {}):
                result.warnings.append(f"saved on {s.get('saved', '?')} without the lab book active: work before that save "
                                       "may not be recorded")
        saves = [e for e in chain.entries if e.get("event") == "saved" and not e.get("data", {}).get("as_copy")]
        own = sum(1 for s in log[first:] if KEY in s.get("recorders", {}))
        if own != len(saves):
            result.warnings.append(f"the save log lists {own} save(s) with the lab book active, but the lab book recorded "
                                   f"{len(saves)}")
        elif not result.warnings:
            result.checked.append(f"coverage: every one of the {len(log) - first} save(s) since the lab book began had it active")

    _context(result, chain, path, replay)
    _external(result, chain, path, sources)

    # 3. and 4. the steps, and the replay
    last = chain.entries[-1] if chain.entries else {}
    if last.get("event") != "saved":
        result.errors.append("the lab book does not end with the save that wrote it: entries after it were removed, or it "
                             "was replaced")
    if not replay:
        result.notes.append("the replay was not run (replay=False): steps and results not checked")
        _compare_branches(result, chain, path, None, trust)
        return result, None
    from pymetrix.commands import load_project
    from pymetrix.errors import DataError

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            session = load_project(path, trust=trust)
    except DataError as exc:  # a file the project refers to is missing (blocked) or changed (refused)
        current, _ = _replayable(chain)
        refs = manifest.get("references", {})
        missing = [n for n, ref in refs.items() if not Path(ref.get("path", "")).exists()]
        if missing:
            result.replay = "blocked"
            result.blocked = sorted(n for n in current if n not in missing)
            for name in sorted(current):
                info = current[name]
                result.manifest.append(Artifact(name, info.get("type", "?"), info.get("seq"),
                                                reason="not run on replay: the project could not be opened"))
            _inputs(result, None, manifest, path, sources, trust is True)
            result.notes.append(f"the replay could not run: {exc}")
        else:
            result.replay = "refused"
            result.errors.append(f"the replay was refused: {exc}")
        _blocked_note(result)
        _compare_branches(result, chain, path, None, trust)
        return result, None
    expected = last.get("data", {}).get("history_fingerprint")
    if expected and saved_history_fingerprint(session.history) != expected:
        result.errors.append("the project's steps are not those the lab book recorded at its last save: the project was "
                             "changed outside pymetrix, or its lab book was copied from another project")
    elif expected:
        result.checked.append(f"the steps: the project's {len(session.history)} step(s) are those recorded at the last save")
    if any("not trusted" in str(w.message) for w in caught):
        result.notes.append("typed code was not run, because it is not trusted; run with trust=True after reading it")
    for message in dict.fromkeys(str(w.message) for w in caught if SAVED_COPY in str(w.message)):
        result.warnings.append(message)  # pymetrix's notice that a source file changed since import, kept
    _manifest(result, chain, session)
    _inputs(result, session, manifest, path, sources, trust is True)
    for art in result.manifest:
        if art.differs:
            result.errors.append(f"{art.name} differs on replay from the result the lab book recorded "
                                 f"({', '.join(art.differs)})")
    matched = [a for a in result.manifest if a.compared and not a.differs]
    if matched:
        result.checked.append(f"the replay: {len(matched)} result(s) match the fingerprints recorded when they were made")
    pending = session.pending()
    outside = [n for n, r in pending.items() if "outside the project" in (getattr(r, "note", "") or "")]
    not_run = [a.name for a in result.manifest if a.reason.startswith("not run on replay")]
    if outside:
        result.replay = "blocked"
        result.blocked = sorted(set(pending) - set(manifest.get("references", {})))
        result.notes.append("the files the project refers to were not read, because the project is not trusted: run with "
                            "trust=True (--trust) after reading what it reads, to replay from them")
    elif not_run:
        result.replay = "incomplete"
    else:
        result.replay = "complete"
        _boundary(result, chain, session)
    _blocked_note(result)
    _compare_branches(result, chain, path, session, trust)
    return result, session


def _context(result: Verification, chain: Chain, path: Path, replay: bool) -> None:
    """The environment, the sessions and the scope: context, never an error."""
    from .environment import current_environment, environment_report
    from .tried import fits

    status, changes, lines = environment_report(chain, current_environment() if replay else None)
    if lines:
        lines.append("an opened entry is kept only when the project is saved: opening without saving leaves no trace")
    result.environment, result.environment_changes, result.sessions = status, changes, lines
    result.fits = sum(1 for f in fits(chain) if not f["failed"])
    declared = [e for e in chain.entries if e.get("event") == "branches"]
    if declared:
        for name in declared[-1].get("data", {}).get("files", []):
            result.branches[str(name)] = "present" if (path.parent / str(name)).is_file() else "missing"


def _external(result: Verification, chain: Chain, path: Path, sources: Any) -> None:
    """Each declared external step's outputs, checked where present: beside the workfile, or among ``sources`` (by
    file name). Context and a warning when one differs; never an error."""
    given: list[Path] = []
    if isinstance(sources, Mapping):
        given = [Path(p) for p in sources.values()]
    elif sources:
        given = [Path(p) for p in sources]
    for entry in chain.entries:
        if entry.get("event") != "external_step" or not isinstance(entry.get("data"), dict):
            continue
        data = entry["data"]
        step = f"external step {data.get('name') or '?'}, entry {entry.get('seq')}"
        outputs = [o for o in data.get("outputs", []) or [] if isinstance(o, dict) and o.get("file")]
        if not outputs:
            result.external.append(f"External step declared: {data.get('name') or '?'} (entry {entry.get('seq')}), "
                                   "no outputs declared: nothing to check")
            continue
        for output in outputs:
            name, declared = str(output["file"]), str(output.get("sha256") or "")
            found = next((p for p in given if p.name == name and p.is_file()), None)
            if found is None and (path.parent / name).is_file():
                found = path.parent / name
            if found is None:
                result.external.append(f"Prepared input not checked: {name} is not present (declared SHA-256 "
                                       f"{declared[:16]}…, {step})")
                result.prepared.setdefault(name, "not checked")
                continue
            now = _sha256(found)
            if now == declared:
                result.external.append(f"Prepared input matches declared step: {name} (SHA-256 {now[:16]}…, {step})")
                result.prepared[name] = "matches" if result.prepared.get(name) != "differs" else "differs"
            else:
                result.external.append(f"Prepared input differs from declared step: {name} (SHA-256 {now[:16]}…; "
                                       f"declared {declared[:16]}…, {step})")
                result.warnings.append(f"the prepared input {name} is not the file that external step "
                                       f"{data.get('name') or '?'} (entry {entry.get('seq')}) declared it produced")
                result.prepared[name] = "differs"


def _compare_branches(result: Verification, chain: Chain, path: Path, session: Any, trust: bool | None) -> None:
    """Compare this workfile with each declared branch present beside it (``compare_runs`` on the fits both have):
    replayed, when this workfile was (the branch is opened, which runs its steps in memory; it is never written), else
    from the two lab books' records. Context for the Scope line, never an error."""
    present = [n for n, s in result.branches.items() if s == "present"]
    if not present:
        return
    from .audit import read_lab_book
    from .compare import Run, align_precision, branch_verdict, compare_runs, merged_fits, recorded_fits

    for name in present:
        file = path.parent / name
        try:
            other = read_lab_book(file)
        except Exception as exc:  # noqa: BLE001 - a branch that cannot be read is reported, not raised
            result.branch_verdicts[name] = f"not compared ({str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__})"
            continue
        how = ""
        if session is not None:
            here = Run("this workfile", merged_fits(session, chain))
            try:
                from pymetrix.commands import load_project

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    there = Run(name, merged_fits(load_project(file, trust=trust), other))
            except Exception as exc:  # noqa: BLE001 - a branch that cannot be replayed is compared from its record
                from .compare import blocked_reason

                here, there = Run("this workfile", recorded_fits(chain)), Run(name, recorded_fits(other))
                how = f"from the lab book records, the branch not replayed: {blocked_reason(exc)}"
        else:
            here, there = Run("this workfile", recorded_fits(chain)), Run(name, recorded_fits(other))
            how = "from the lab book records"
        align_precision(here, there)
        result.branch_verdicts[name] = branch_verdict(compare_runs(here, there), how)


def _blocked_note(result: Verification) -> None:
    if result.replay == "blocked":
        result.notes.append("numerical replay blocked by unavailable source; results that depend on it, not replayed: "
                            + (", ".join(result.blocked) or "none"))
