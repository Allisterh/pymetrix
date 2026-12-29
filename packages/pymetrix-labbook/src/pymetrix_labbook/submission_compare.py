"""Comparing two publication deposits (an original and a revised submission, or two coauthors' forks), criterion by
criterion.

``compare_submissions(a, b, tolerance=1e-8)`` takes two deposits, each a folder holding ``SUBMISSION.json``, the
inventory itself, or a zip archive of a deposit, and keeps apart:

- **fits**: the fits in only one of the two workfiles (their current fits, by name);
- **citations**: which fits each publication file cites, by label and result ("Figure 1 cites rr_late (unemp) only in
  the revised submission"), and the terms it cites when they changed;
- **shared fits**: their sample membership ("2000Q1 dropped"), their coefficients and standard errors (each beyond the
  absolute ``tolerance`` counted), and their fingerprint scheme when the two lab books recorded different ones;
- **publication files**: each file's bytes by SHA-256, by label ("Figure 1 bytes differ");
- **environment**: what differs between the environments the two workfiles were last saved in: context, never a
  failure;
- **workfile replay**: each deposit's own ``verify_submission`` status ("verified", "incomplete", ...).

The fits are the replayed results when both workfiles were replayed (``replay=True``, the default), else the lab
books' records (estimates to 8 significant digits). ``SubmissionComparison.headline`` puts it in one line: "Same fits
and numbers; Figure 1 bytes differ"; "Revised submission adds 1 fit; 2 coefficients changed beyond tolerance".
``SubmissionComparison.numerical_differences`` (``pymetrix-labbook compare-submissions --strict``: exit 1) is whether
a shared fit's sample, terms, coefficients or standard errors differ beyond the tolerance. Nothing is written into
either deposit: an archive is unpacked into a scratch folder, removed afterwards.
"""

from __future__ import annotations

import contextlib
import hashlib
import tempfile
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from ._beta import positional

__all__ = ["SubmissionComparison", "SubmissionSide", "compare_submissions"]


@dataclass
class SubmissionSide:
    """One deposit as compared: its label ("revised submission", else its folder or archive name), where it is, its
    stage, its own ``verify_submission`` statuses and headline, and where its fits came from."""

    label: str
    path: str
    stage: str = ""
    replay: str = "missing"  # SubmissionVerification.replay
    numbers: str = "not checked"  # SubmissionVerification.numbers
    files: str = "no inventory"  # SubmissionVerification.files
    headline: str = ""
    fits_from: str = "the lab book's record"  # or "the replay"
    errors: list[str] = field(default_factory=list)


_REPLAY = {"incomplete": "workfile replay incomplete", "not verified": "workfile not verified",
           "not the inventoried workfile": "workfile is not the one inventoried", "missing": "workfile missing"}


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _names(labels: list[str]) -> str:
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]


@dataclass
class SubmissionComparison:
    """What ``compare_submissions`` found, criterion by criterion (see the module docstring)."""

    a: SubmissionSide
    b: SubmissionSide
    tolerance: float
    replay: bool = True  # whether the workfiles were replayed (False: an incomplete replay is not news)
    fits_only: dict[str, str] = field(default_factory=dict)  # fit -> "only in <label>"
    shared: list[str] = field(default_factory=list)  # the fits both have
    samples: dict[str, str] = field(default_factory=dict)  # shared fit -> "same membership (N 98)", "2000Q1 dropped…"
    estimates: dict[str, str] = field(default_factory=dict)  # shared fit -> "identical", "differ (…)"
    changed: dict[str, list[str]] = field(default_factory=dict)  # shared fit -> "coef y 0.749 → 0.761", beyond tolerance
    fingerprints: dict[str, str] = field(default_factory=dict)  # shared fit -> "same", "differ", or the scheme note
    citations: list[str] = field(default_factory=list)  # "Figure 1: rr_late cited only in revised submission"
    files: dict[str, str] = field(default_factory=dict)  # label -> "same bytes", "bytes differ (…)", "only in <label>"
    inputs: dict[str, str] = field(default_factory=dict)  # input dataset -> "same bytes", "different bytes" (replayed)
    environment: list[str] = field(default_factory=list)  # "numpy 2.5.5 → 2.6.0rc1": context, never a failure
    _sample_changed: list[str] = field(default_factory=list, repr=False)
    _terms_changed: list[str] = field(default_factory=list, repr=False)
    _coef: int = field(default=0, repr=False)  # coefficients changed beyond tolerance
    _se: int = field(default=0, repr=False)  # standard errors changed beyond tolerance

    @property
    def added(self) -> list[str]:
        return [n for n, v in self.fits_only.items() if v == f"only in {self.b.label}"]

    @property
    def dropped(self) -> list[str]:
        return [n for n, v in self.fits_only.items() if v == f"only in {self.a.label}"]

    @property
    def numerical_differences(self) -> bool:
        """A shared fit's sample, terms, coefficients or standard errors differ beyond the tolerance (``--strict``)."""
        return bool(self._sample_changed or self._terms_changed or self._coef or self._se)

    @property
    def errors(self) -> list[str]:
        return [f"{side.label}: {e}" for side in (self.a, self.b) for e in side.errors]

    @property
    def headline(self) -> str:
        """The comparison in one line (see the module docstring)."""
        subject = self.b.label[:1].upper() + self.b.label[1:]
        fit_parts: list[str] = []
        if self.added or self.dropped:
            moves = ([f"adds {_plural(len(self.added), 'fit')}"] if self.added else []) + (
                [f"drops {_plural(len(self.dropped), 'fit')}"] if self.dropped else [])
            fit_parts.append(f"{subject} {' and '.join(moves)}")
        numbers: list[str] = []
        if self._sample_changed:
            numbers.append(f"sample changed in {_names(self._sample_changed)}" if len(self._sample_changed) <= 2
                           else f"sample changed in {len(self._sample_changed)} fits")
        if self._terms_changed:
            numbers.append(f"terms changed in {_names(self._terms_changed)}" if len(self._terms_changed) <= 2
                           else f"terms changed in {len(self._terms_changed)} fits")
        if self._coef:
            numbers.append(f"{_plural(self._coef, 'coefficient')} changed beyond tolerance")
        if self._se:
            numbers.append(f"{_plural(self._se, 'standard error')} changed beyond tolerance")
        if not fit_parts and not numbers:
            parts = ["Same fits and numbers" if self.shared else "No fits to compare"]
        else:
            parts = fit_parts + (numbers if numbers else
                                 [f"same numbers in the {_plural(len(self.shared), 'shared fit')}"] if self.shared else [])
        differ = [k for k, v in self.files.items() if v.startswith("bytes differ")]
        new = [k for k, v in self.files.items() if v == f"only in {self.b.label}"]
        gone = [k for k, v in self.files.items() if v == f"only in {self.a.label}"]
        missing = [k for k, v in self.files.items() if v.startswith("missing")]
        if differ:
            parts.append(f"{_names(differ)} bytes differ")
        if new:
            parts.append(f"{_names(new)} new in {self.b.label}")
        if gone:
            parts.append(f"{_names(gone)} not in {self.b.label}")
        if missing:
            parts.append(f"{_names(missing)} missing from a deposit")
        if self.citations:
            cited = list(dict.fromkeys(c.split(":")[0] for c in self.citations))
            parts.append(f"citations differ in {_names(cited)}")
        if self.files and not (differ or new or gone or missing or self.citations) and parts[0] == "Same fits and numbers":
            parts.append("same publication files")
        for side in (self.a, self.b):
            if side.replay == "incomplete" and not self.replay:
                continue  # not replayed, as asked
            if side.replay != "verified":
                parts.append(f"{side.label} {_REPLAY.get(side.replay, 'workfile ' + side.replay)}")
        line = "; ".join(parts)
        return line[:1].upper() + line[1:]

    def __str__(self) -> str:
        lines = [f"Comparing {self.a.label} ({self.a.path}) with {self.b.label} ({self.b.path}) "
                 f"(absolute tolerance {self.tolerance:g})", self.headline]
        replay = [f"{s.label}: {s.replay}" + (f" ({s.headline})" if s.headline else "")
                  + f" · numbers {s.numbers} · files {s.files} · fits from {s.fits_from}" for s in (self.a, self.b)]
        estimates = [f"{k}: {v}" + (f" — beyond tolerance: {'; '.join(self.changed[k][:6])}"
                                    + (" …" if len(self.changed[k]) > 6 else "") if self.changed.get(k) else "")
                     for k, v in self.estimates.items()]
        for title, items in (("Errors", self.errors), ("Workfile replay", replay),
                             ("Fits in only one", [f"{k}: {v}" for k, v in self.fits_only.items()]),
                             ("Citations", self.citations),
                             ("Sample membership (shared fits)", [f"{k}: {v}" for k, v in self.samples.items()]),
                             ("Coefficients and standard errors (shared fits)", estimates),
                             ("Internal fingerprints (shared fits)", [f"{k}: {v}" for k, v in self.fingerprints.items()]),
                             ("Publication files", [f"{k}: {v}" for k, v in self.files.items()]),
                             ("Input bytes", [f"{k}: {v}" for k, v in self.inputs.items()]),
                             ("Environment (context, never a failure)", self.environment)):
            if items:
                lines += ["", f"{title}:"] + [f"  - {x}" for x in items]
        return "\n".join(lines)


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _unpack(archive: Path, stack: contextlib.ExitStack) -> Path:
    """A deposit archive unpacked into a scratch folder (checked as pymetrix checks the archives it opens), and the
    folder holding its inventory: the top, or the one folder that holds it."""
    from ._archive import open_project as open_checked
    from .submission import INVENTORY

    scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="pymetrix-deposit-")))
    with open_checked(archive) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            target = scratch / info.filename.replace("\\", "/")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as source, target.open("wb") as sink:
                while chunk := source.read(1 << 20):
                    sink.write(chunk)
    if (scratch / INVENTORY).is_file():
        return scratch
    found = sorted(p.parent for p in scratch.rglob(INVENTORY) if len(p.relative_to(scratch).parts) <= 3)
    if len(found) == 1:
        return found[0]
    raise ValueError(f"{archive.name}: " + ("no" if not found else "more than one") + f" {INVENTORY} in the archive")


def _folder(target: Path, stack: contextlib.ExitStack) -> Path:
    if target.is_dir():
        return target
    if target.is_file() and zipfile.is_zipfile(target) and target.suffix.lower() != ".pymx":
        return _unpack(target, stack)
    if target.is_file():
        return target  # the inventory itself
    raise ValueError(f"{target}: no such deposit folder, inventory or archive")


def _outputs(inventory: Any) -> dict[str, dict[str, Any]]:
    """Each publication file of an inventory, by label: its path, its SHA-256 as found (or None when missing) and
    what it cites ({result: terms})."""
    from .submission import _inside

    out: dict[str, dict[str, Any]] = {}
    for output in inventory.outputs if inventory is not None else []:
        if not isinstance(output, Mapping):
            continue
        path = str(output.get("path", ""))
        label = str(output.get("label") or path)
        if label in out:
            label = f"{label} ({path})"
        file = _inside(inventory.folder, path)
        cites: dict[str, list[str]] = {}
        for cite in output.get("citations", []) or []:
            if isinstance(cite, Mapping) and cite.get("result"):
                terms = cites.setdefault(str(cite["result"]), [])
                terms += [str(t) for t in cite.get("terms") or [] if str(t) not in terms]
        for name in output.get("results", []) or []:
            cites.setdefault(str(name), [])
        out[label] = {"path": path, "sha256": _sha256(file) if file is not None and file.is_file() else None,
                      "cites": cites}
    return out


def _inputs(session: Any) -> dict[str, str]:
    from pymetrix import Dataset

    out = {}
    for name, obj in session.objects.items():
        if isinstance(obj, Dataset):
            sha = dict(getattr(obj.meta, "vintage", None) or {}).get("sha256")
            if sha:
                out[name] = str(sha)
    return out


def _side(target: Path, folder: Path, replay: bool, trust: bool | None) -> tuple[SubmissionSide, Any, Any, Any]:
    from .submission import _verify_submission

    checked, inventory, session, chain = _verify_submission(folder, replay=replay, trust=trust, rerun=False)
    side = SubmissionSide(checked.stage + " submission" if checked.stage else target.name, str(target), checked.stage,
                          checked.replay, checked.numbers, checked.files, checked.headline)
    side.errors = [e for e in checked.errors if e.startswith(("no submission inventory", "the inventory", "the workfile "))
                   and "does not verify" not in e and "is not the one inventoried" not in e]
    return side, inventory, session, chain


@positional(3)
def compare_submissions(a: str | Path, b: str | Path, tolerance: float = 1e-8, *, replay: bool = True,
                        trust: bool | None = None) -> SubmissionComparison:
    """Compare two publication deposits (folders, inventories or zip archives; see the module docstring) under an
    absolute numerical ``tolerance``. ``replay``: replay both workfiles (``verify_submission``), and compare their
    replayed fits; False compares the lab books' records only. ``trust`` is passed to the replays."""
    from .compare import Run, align_precision, compare_runs, merged_fits, recorded_fits, scheme_note
    from .environment import environment_changes, sessions

    with contextlib.ExitStack() as stack:
        sides = []
        for given in (Path(a), Path(b)):
            sides.append(_side(given, _folder(given, stack), replay, trust))
        (sa, inv_a, session_a, chain_a), (sb, inv_b, session_b, chain_b) = sides
        if sa.label == sb.label:
            sa.label, sb.label = "first submission", "second submission"
        replayed = session_a is not None and session_b is not None
        runs = []
        for side, session, chain in ((sa, session_a, chain_a), (sb, session_b, chain_b)):
            fits = (merged_fits(session, chain) if replayed else recorded_fits(chain)) if chain is not None else {}
            if replayed:
                side.fits_from = "the replay"
            envs = [s["environment"] for s in sessions(chain) if s.get("environment")] if chain is not None else []
            runs.append(Run(side.label, fits=fits, environment=envs[-1] if envs else None))
        ra, rb = runs
        align_precision(ra, rb)
        runs_compared = compare_runs(ra, rb, tolerance=tolerance)
        out = SubmissionComparison(sa, sb, tolerance, replay)
        out.fits_only = {k: v for k, v in runs_compared.fingerprints.items() if v.startswith("only in ")}
        out.shared = [n for n in ra.fits if n in rb.fits]
        out.samples, out.estimates = runs_compared.samples, runs_compared.estimates
        same_sample = dict(zip(out.shared, runs_compared._same_sample))  # compare_runs goes through them in this order
        for name in out.shared:
            fa, fb = ra.fits[name], rb.fits[name]
            note = scheme_note(fa, fb)
            out.fingerprints[name] = note or runs_compared.fingerprints.get(name, "")
            if same_sample.get(name) is False:
                out._sample_changed.append(name)
            if fa["terms"] != fb["terms"]:
                out._terms_changed.append(name)
                continue
            changed = []
            for label, key in (("coef", "coef"), ("se", "se")):
                xs, ys = fa.get(key), fb.get(key)
                if xs is None or ys is None or len(xs) != len(ys):
                    continue
                for term, x, y in zip(fa["terms"], xs, ys):
                    if x != x and y != y:  # both NaN
                        continue
                    if not abs(x - y) <= tolerance:
                        changed.append(f"{label} {term} {x:.8g} → {y:.8g}")
                        if key == "coef":
                            out._coef += 1
                        else:
                            out._se += 1
            if changed:
                out.changed[name] = changed
        if replayed:
            ia, ib = _inputs(session_a), _inputs(session_b)
            for name in sorted(set(ia) | set(ib)):
                out.inputs[name] = (("same bytes" if ia[name] == ib[name] else "different bytes")
                                    if name in ia and name in ib else f"only in {sa.label if name in ia else sb.label}")
        if ra.environment and rb.environment:
            out.environment = environment_changes(ra.environment, rb.environment) or ["same recorded environment"]
        else:
            out.environment = [f"environment not recorded in {s.label}" for s, r in ((sa, ra), (sb, rb)) if not r.environment]
        oa, ob = _outputs(inv_a), _outputs(inv_b)
        for label in list(oa) + [k for k in ob if k not in oa]:
            if label not in ob or label not in oa:
                out.files[label] = f"only in {sa.label if label in oa else sb.label}"
                continue
            xa, xb = oa[label], ob[label]
            moved = f"; path {xa['path']} → {xb['path']}" if xa["path"] != xb["path"] else ""
            if xa["sha256"] is None or xb["sha256"] is None:
                where = _names([s.label for s, x in ((sa, xa), (sb, xb)) if x["sha256"] is None])
                out.files[label] = f"missing from {where}{moved}"
            elif xa["sha256"] == xb["sha256"]:
                out.files[label] = "same bytes" + moved
            else:
                out.files[label] = f"bytes differ (SHA-256 {xa['sha256'][:12]} → {xb['sha256'][:12]}{moved})"
            ca, cb = xa["cites"], xb["cites"]
            for result in list(ca) + [r for r in cb if r not in ca]:
                if result not in cb or result not in ca:
                    terms = ca.get(result) or cb.get(result) or []
                    out.citations.append(f"{label}: {result}{' (' + ', '.join(terms) + ')' if terms else ''} cited only "
                                         f"in {sa.label if result in ca else sb.label}")
                elif ca[result] and cb[result] and ca[result] != cb[result]:
                    out.citations.append(f"{label}: {result} terms {', '.join(ca[result])} → {', '.join(cb[result])}")
        return out
