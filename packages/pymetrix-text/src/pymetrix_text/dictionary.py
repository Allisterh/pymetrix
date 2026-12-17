"""Dictionaries and tone (docs/design/text-plugin.md, section 4, "Dictionaries and tone").

A ``Dictionary`` maps categories (positive, negative; hawkish, dovish; uncertainty; jargon) to entries: words
("growth"), prefixes ("tighten*") and phrases ("inflationary pressure*"). Published word lists, such as Loughran and
McDonald's, are read from the user's own copy (``Dictionary.read``); the plugin ships only small lists written for its
example (``Dictionary.example``). The file's name, its fingerprint and the source the user states go into provenance.

**Matching.** Each sentence's words (lower case, punctuation left out, numbers kept) are matched left to right, the
longest entry first (an entry's words split as the text's are, so "u.s. slowdown" matches "U.S. slowdown"), each
word counted at most once; an entry in several categories counts in each. With ``negation=k``, a match with a
negator ("not", "no", "never", a word ending in n't, ...) among the ``k`` words before it counts for the opposite
category (positive and negative, hawkish and dovish), or not at all when its category has none.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from pymetrix.extension import api

from . import rules
from .corpus import PLUGIN_LABEL, Corpus, _provenance
from .lang import rules as language_rules

KNOWN_OPPOSITES = (("positive", "negative"), ("hawkish", "dovish"), ("optimistic", "pessimistic"))
_TERM_COLUMNS = ("term", "word", "entry", "terms", "words")
_CATEGORY_COLUMNS = ("category", "topic", "categories", "class")


def _clean_entry(entry: str) -> str:
    return " ".join(str(entry).lower().replace("’", "'").split())


def _entry_tokens(entry: str) -> tuple[str, ...]:
    """An entry's words, split as the text's words are (``rules.words``: "u.s. slowdown" is u, s, slowdown), a final
    ``*`` kept on the last word of the part it ends ("tighten*")."""
    out: list[str] = []
    for part in entry.split():
        star = part.endswith("*")
        words = [w.lower() for w in rules.words(part.rstrip("*"))]
        if words and star:
            words[-1] += "*"
        out += words
    return tuple(out)


@dataclass(frozen=True)
class Dictionary:
    """Categories of entries (words, prefixes ending in ``*``, phrases), in lower case. ``name`` and ``source`` say
    what the list is and where it came from (the user's statement for a published list); ``fingerprint`` identifies
    the file it was read from; ``opposites`` are the pairs of categories a negation swaps and net tone compares
    (default: positive and negative, hawkish and dovish, where both are categories)."""

    entries: Mapping[str, tuple[str, ...]]
    name: str = ""
    source: str = ""
    fingerprint: str = ""
    opposites: tuple[tuple[str, str], ...] = ()

    stage: ClassVar[str] = "data"

    def __post_init__(self) -> None:
        from pymetrix.errors import SpecificationError

        cleaned = {}
        for category, items in dict(self.entries).items():
            name = re.sub(r"\W+", "_", str(category).strip().lower()).strip("_")
            if not name:
                raise SpecificationError(f"a category needs a name, not {category!r}")
            values = [items] if isinstance(items, str) else list(items)
            cleaned[name] = tuple(sorted({_clean_entry(e) for e in values if _clean_entry(e)}))
            empty = [e for e in cleaned[name] if not _entry_tokens(e)]
            if empty:
                raise SpecificationError(f"category {name!r}: the entries {', '.join(map(repr, empty))} have no word "
                                         "(an entry is a word, a prefix such as tighten*, or a phrase)")
        if not cleaned or not any(cleaned.values()):
            raise SpecificationError("a dictionary needs at least one category with entries")
        object.__setattr__(self, "entries", cleaned)
        pairs = tuple((a, b) for a, b in self.opposites) or tuple(p for p in KNOWN_OPPOSITES if set(p) <= set(cleaned))
        for a, b in pairs:
            if a not in cleaned or b not in cleaned:
                raise SpecificationError(f"opposites ({a!r}, {b!r}): both must be categories ({', '.join(cleaned)})")
        object.__setattr__(self, "opposites", pairs)

    @property
    def categories(self) -> list[str]:
        return list(self.entries)

    @property
    def provenance(self) -> Any:
        """Where the list came from: its name, source, fingerprint and size, in the form results record."""
        return _provenance({"dictionary": self.name, "source": self.source, "fingerprint": self.fingerprint,
                            "categories": {k: len(v) for k, v in self.entries.items()}},
                           {"made": "Dictionary", "opposites": [list(p) for p in self.opposites]},
                           wraps="pymetrix_text.Dictionary")

    def record(self) -> dict[str, Any]:
        """What a result's provenance says about the list (not its entries)."""
        return {"name": self.name, "source": self.source, "fingerprint": self.fingerprint or _entries_fingerprint(self),
                "categories": {k: len(v) for k, v in self.entries.items()}}

    @classmethod
    @api("text:dictionary.read")
    def read(cls, path: str, categories: Mapping[str, str] | None = None, *, term: str = "", category: str = "",
             name: str = "", source: str = "", opposites: Sequence[tuple[str, str]] = ()) -> Dictionary:
        """Read a word list from your own copy of it.

        - a ``.txt`` file: one entry per line (lines starting with # are notes), all in one category, ``category``
          (default: the file's name);
        - a CSV file with a column of entries and one of categories (``term`` and ``category`` name them; by default
          the columns called term, word or entry, and category or topic): ``categories`` maps the categories you want
          (as you name them) to the values in the file;
        - a CSV file with a column of entries and a column per category, where a cell that is not empty or 0 puts the
          word in that category (as in Loughran and McDonald's master dictionary): ``categories`` maps the categories
          you want to those columns, ``{"positive": "Positive", "negative": "Negative"}``.

        The project keeps a copy of the file, so it opens without it. ``source`` says where the list came from and
        under which terms (kept in provenance)."""
        from pymetrix.errors import DataError
        from pymetrix.extension import read_model_file

        file = Path(path)
        text = read_model_file(file).lstrip("﻿")
        fp = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        label = name or file.stem
        if file.suffix.lower() == ".txt":
            items = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
            return cls({category or label: tuple(items)}, label, source, fp, tuple(opposites))
        if file.suffix.lower() not in (".csv", ".tsv"):
            raise DataError(f"{file.name}: a dictionary is a .txt or .csv file")
        reader = csv.DictReader(io.StringIO(text), delimiter="\t" if file.suffix.lower() == ".tsv" else ",")
        rows = list(reader)
        columns = list(reader.fieldnames or [])
        lower = {c.lower(): c for c in columns}
        term_col = term or next((lower[c] for c in _TERM_COLUMNS if c in lower), "")
        if not term_col or term_col not in columns:
            raise DataError(f"{file.name}: no column of entries (term=); the columns are {', '.join(columns)}")
        cat_col = category or next((lower[c] for c in _CATEGORY_COLUMNS if c in lower), "")
        entries: dict[str, list[str]] = {}
        if cat_col and cat_col in columns:  # long: an entry and its category on each row
            wanted = dict(categories) if categories else None
            values = {v: k for k, v in wanted.items()} if wanted else None
            for row in rows:
                value = str(row.get(cat_col) or "").strip()
                if not value or (values is not None and value not in values):
                    continue
                entries.setdefault(values[value] if values is not None else value, []).append(str(row[term_col]))
        else:  # wide: a column per category
            wanted = dict(categories) if categories else {c: c for c in columns if c != term_col}
            missing = [c for c in wanted.values() if c not in columns]
            if missing:
                raise DataError(f"{file.name}: no column {', '.join(map(repr, missing))}; the columns are {', '.join(columns)}")
            for ours, column in wanted.items():
                entries[ours] = [str(r[term_col]) for r in rows if str(r.get(column) or "").strip() not in ("", "0", "0.0")]
            entries = {k: v for k, v in entries.items() if v}
        if not entries:
            raise DataError(f"{file.name}: no entries in the categories asked for")
        return cls({k: tuple(v) for k, v in entries.items()}, label, source, fp, tuple(opposites))

    @classmethod
    @api("text:dictionary.example", show=lambda arguments: {"name"})
    def example(cls, name: str = "hawkish_dovish") -> Dictionary:
        """A small word list written for the plugin's example: ``"hawkish_dovish"`` (hawkish and dovish words and
        phrases, for the example corpus) or ``"jargon"`` (central-bank jargon by topic). Not a published list."""
        from .datasets import dictionary_path

        path = dictionary_path(name)
        text = path.read_text(encoding="utf-8")
        entries: dict[str, list[str]] = {}
        for row in csv.DictReader(io.StringIO(text)):
            entries.setdefault(row["category"], []).append(row["term"])
        fp = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        return cls({k: tuple(v) for k, v in entries.items()}, name,
                   "written for pymetrix-text's example (BSD-3-Clause); not a published list", fp)

    def summary(self) -> Any:
        from pymetrix.output import Table

        rows = [[k, f"{len(v):,}", ", ".join(v[:6]) + (", ..." if len(v) > 6 else "")] for k, v in self.entries.items()]
        notes = [f"Source: {self.source}" if self.source else "Source: not stated",
                 f"Fingerprint: {self.fingerprint or _entries_fingerprint(self)}"]
        if self.opposites:
            notes.append("Opposites: " + "; ".join(f"{a} and {b}" for a, b in self.opposites))
        return Table(["entries", "first entries"], [r[1:] for r in rows], index=[r[0] for r in rows],
                     index_name="category", title=f"Dictionary: {self.name or 'dictionary'}", notes=notes)

    def entries_table(self) -> Any:
        from pymetrix.extension import frame_table

        rows = [{"category": k, "entry": e} for k, v in self.entries.items() for e in v]
        return frame_table(pd.DataFrame(rows), f"{sum(len(v) for v in self.entries.values())} entries")

    def matcher(self) -> _Matcher:
        return _Matcher(self)


def _entries_fingerprint(d: Dictionary) -> str:
    h = hashlib.sha256()
    for k, v in d.entries.items():
        h.update(f"{k}\0{chr(1).join(v)}\n".encode())
    return h.hexdigest()[:16]


class _Matcher:
    """Entries as token patterns, indexed by their first word (exact, or a prefix)."""

    def __init__(self, dictionary: Dictionary) -> None:
        by_entry: dict[str, set[str]] = {}
        for category, items in dictionary.entries.items():
            for e in items:
                by_entry.setdefault(e, set()).add(category)
        self.patterns: list[tuple[tuple[str, ...], str, frozenset[str]]] = [
            (_entry_tokens(e), e, frozenset(c)) for e, c in by_entry.items()]
        self.exact: dict[str, list[int]] = {}
        self.prefixes: list[tuple[str, int]] = []
        for i, (parts, _, _) in enumerate(self.patterns):
            first = parts[0]
            if first.endswith("*"):
                self.prefixes.append((first[:-1], i))
            else:
                self.exact.setdefault(first, []).append(i)
        self._cache: dict[str, list[int]] = {}

    def _candidates(self, token: str) -> list[int]:
        hit = self._cache.get(token)
        if hit is None:
            hit = list(self.exact.get(token, ())) + [i for p, i in self.prefixes if token.startswith(p)]
            self._cache[token] = hit
        return hit

    @staticmethod
    def _fits(part: str, token: str) -> bool:
        return token.startswith(part[:-1]) if part.endswith("*") else token == part

    def find(self, tokens: Sequence[str]) -> list[tuple[int, int, list[str], frozenset[str]]]:
        """The matches in ``tokens``: (start, end, entries, categories), longest first, left to right."""
        out = []
        i = 0
        while i < len(tokens):
            best, entries, cats = 0, [], set()
            for k in self._candidates(tokens[i]):
                parts, entry, categories = self.patterns[k]
                n = len(parts)
                if i + n <= len(tokens) and all(self._fits(p, t) for p, t in zip(parts, tokens[i:i + n])):
                    if n > best:
                        best, entries, cats = n, [entry], set(categories)
                    elif n == best:
                        entries.append(entry)
                        cats |= categories
            if best:
                out.append((i, i + best, sorted(entries), frozenset(cats)))
                i += best
            else:
                i += 1
        return out


def _words(sentence: str) -> list[str]:
    return [w.lower().replace("’", "'") for w in rules.words(sentence)]


def match_document(text: str, matcher: _Matcher, language: str, negation: int,
                   opposites: Mapping[str, str]) -> tuple[dict[str, int], int, list[dict[str, Any]]]:
    """A document's matches: counts by category (negations applied), its words, and the evidence rows."""
    lang = language_rules(language)
    counts: dict[str, int] = {}
    words = 0
    evidence = []
    for s, sentence in enumerate(rules.sentences(text, language), 1):
        tokens = _words(sentence)
        words += len(tokens)
        for start, end, entries, cats in matcher.find(tokens):
            negated = negation > 0 and any(lang.is_negator(t) for t in tokens[max(0, start - negation):start])
            counted = []
            for c in sorted(cats):
                target = opposites.get(c) if negated else c
                if target is not None:
                    counts[target] = counts.get(target, 0) + 1
                    counted.append(target)
            evidence.append({"sentence": s, "words": " ".join(tokens[start:end]), "entry": "; ".join(entries),
                             "category": ", ".join(sorted(cats)), "negated": negated,
                             "counted_as": ", ".join(counted) or "not counted"})
    return counts, words, evidence


@api("text:tone")
def tone(corpus: Corpus, dictionary: Dictionary, measure: str = "net", per: str = "words", negation: int = 0,
         name: str = "") -> Any:
    """Dictionary tone by document (or sentence, for a sentence-level corpus).

    ``measure``: ``"count"`` (each category's matches), ``"share"`` (matches over ``per``: the document's
    ``"words"``, its ``"matches"`` in all categories, or its ``"sentences"``) or ``"net"`` (the shares, and net tone
    (a - b) / (a + b) for each pair of opposite categories: ``net`` for one pair, ``net_<a>_<b>`` for more).
    ``negation``: how many words before a match are searched for a negator, which swaps the match to the opposite
    category (0, the default: none). Matching is described in the module's notes; ``matches`` keeps each match."""
    from pymetrix.errors import SpecificationError

    from .results import ToneResult

    if measure not in ("count", "share", "net"):
        raise SpecificationError(f"measure is 'net', 'share' or 'count', not {measure!r}")
    if per not in ("words", "matches", "sentences"):
        raise SpecificationError(f"per is 'words', 'matches' or 'sentences', not {per!r}")
    if negation < 0:
        raise SpecificationError("negation is a number of words, 0 or more")
    matcher = dictionary.matcher()
    opposites = {a: b for a, b in dictionary.opposites} | {b: a for a, b in dictionary.opposites}
    cats = dictionary.categories
    rows, evidence = [], []
    for d in corpus.documents:
        counts, words, found = match_document(d.text, matcher, corpus.language, negation, opposites)
        sentences = len(rules.sentences(d.text, corpus.language))
        total = sum(counts.values())
        denominator = {"words": words, "matches": total, "sentences": sentences}[per]
        row: dict[str, Any] = {"date": d.date}
        for c in cats:
            n = counts.get(c, 0)
            row[c] = float(n) if measure == "count" else (n / denominator if denominator else np.nan)
        if measure == "net":
            for a, b in dictionary.opposites:
                na, nb = counts.get(a, 0), counts.get(b, 0)
                key = "net" if len(dictionary.opposites) == 1 else f"net_{a}_{b}"
                row[key] = (na - nb) / (na + nb) if na + nb else np.nan
        row.update({"matches": float(total), "words": float(words), "sentences": float(sentences)})
        rows.append((d.id, row))
        evidence += [{"document": d.id, **e} for e in found]
    frame = pd.DataFrame([r for _, r in rows], index=pd.Index([i for i, _ in rows], name=corpus.level))
    nets = [c for c in frame.columns if c == "net" or c.startswith("net_")]
    measures = (*nets, *cats) if measure == "net" else tuple(cats)
    unit = {"count": "matches", "share": f"matches per {per[:-1]}", "net": f"net tone; categories as matches per {per[:-1]}"}[measure]
    descriptions = {c: f"{c}: {'matches' if measure == 'count' else f'matches per {per[:-1]}'} ({dictionary.name or 'dictionary'})"
                    for c in cats}
    descriptions.update({n: f"{n}: (a - b) / (a + b) of the opposite categories' matches" for n in nets})
    descriptions.update({"words": "words in the document", "matches": "matches in all categories"})
    settings = {"dictionary": dictionary.name or "dictionary", "measure": measure, "per": per, "negation": negation,
                "units": unit}
    prov = _provenance({"corpus": corpus.name, "documents": len(corpus), "corpus_fingerprint": corpus.fingerprint,
                        "dictionary": dictionary.record()},
                       {**settings, "matching": "longest entry first, each word once; within sentences",
                        "opposites": [list(p) for p in dictionary.opposites]},
                       inputs=[corpus], wraps="pymetrix_text.tone")
    columns = ["document", "sentence", "words", "entry", "category", "negated", "counted_as"]
    return ToneResult(frame, measures, name or "tone", settings, descriptions, prov,
                      matches=pd.DataFrame(evidence, columns=columns))


def jargon_counts(text: str, jargon: Dictionary, language: str) -> int:
    """The words of ``text`` that are in jargon entries (a phrase counts each of its words)."""
    matcher = jargon.matcher()
    return sum(end - start for s in rules.sentences(text, language) for start, end, _, _ in matcher.find(_words(s)))


__all__ = ["Dictionary", "tone", "PLUGIN_LABEL"]
