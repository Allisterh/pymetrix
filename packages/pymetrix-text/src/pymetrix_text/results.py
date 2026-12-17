"""The measures' results: a value per document (or per pair of documents), dated, with the settings, the evidence and
the provenance; ``data`` is the same as a pymetrix ``Dataset`` (a daily time axis and an entity axis ``document``),
which ``to_series`` turns into regular series for the core's estimators (docs/design/text-plugin.md, sections 5-6).

Each result keeps its own numbers (``frame``), so a saved project shows them without the corpus."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from .corpus import PLUGIN_LABEL


@dataclass(frozen=True, eq=False)
class TextMeasures:
    """Measures of a corpus: ``frame`` has a row per document (its id the index) with its ``date``, the measures
    named in ``measures`` and ``words``; ``settings`` how they were made; ``descriptions`` what each column is."""

    frame: pd.DataFrame
    measures: tuple[str, ...]
    name: str = ""
    settings: Mapping[str, Any] = field(default_factory=dict)
    descriptions: Mapping[str, str] = field(default_factory=dict)
    provenance: Any = field(default=None, repr=False)

    title: ClassVar[str] = "Text measures"
    entity: ClassVar[str] = "document"
    stage: ClassVar[str] = "results"
    next_steps: ClassVar[tuple[tuple[str, str, str, str], ...]] = (
        ("Text to time series…", "TextToSeries", "measures", "data"),)

    @property
    def data(self) -> Any:
        """The measures as a pymetrix ``Dataset``: a daily time axis (the documents' dates) and an entity axis (the
        documents), or a cross-section of documents when they are undated."""
        from pymetrix import Dataset
        from pymetrix.metadata import Variable

        columns = [c for c in (*self.measures, "words") if c in self.frame.columns]
        frame = self.frame[columns].astype(float).copy()
        frame.insert(0, self.entity, [str(i) for i in self.frame.index])
        variables = {c: Variable(c, description=self.descriptions.get(c, ""), source=PLUGIN_LABEL) for c in columns}
        dated = "date" in self.frame.columns and self.frame["date"].notna().all()
        if dated:
            frame.insert(0, "date", pd.to_datetime(self.frame["date"].astype(str)).values)
            data = Dataset.from_frame(frame.reset_index(drop=True), time="date", entity=self.entity, freq="D",
                                      variables=variables)
        else:
            data = Dataset.from_frame(frame.reset_index(drop=True), entity=self.entity, variables=variables)
        return data.mark_confidential() if getattr(self.provenance, "confidential", False) else data

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The numbers, a row per document; or one of the views as a frame (``view="Matches"``...)."""
        if view is None:
            return self.frame.copy()
        from pymetrix.extension import views_frame

        return views_frame(self, view)

    def series(self, measure: str | None = None) -> pd.Series:
        """One measure by document (the first by default)."""
        return self.frame[measure or self.measures[0]]

    def summary(self) -> Any:
        from pymetrix.output import Table

        f = self.frame
        dates = f["date"].dropna() if "date" in f.columns else pd.Series(dtype=object)
        rows = [[f"{self.entity}s", f"{len(f):,}", "", "", ""],
                ["dates", f"{min(dates)} to {max(dates)}" if len(dates) else "undated", "", "", ""]]
        for m in self.measures:
            values = pd.to_numeric(f[m], errors="coerce")
            rows.append([m, f"{values.mean():.4g}", f"{values.min():.4g}", f"{values.max():.4g}", f"{values.isna().sum()}"])
        notes = [f"{k}: {v}" for k, v in self.settings.items()] + [f"Made by {PLUGIN_LABEL}."]
        return Table(["mean", "min", "max", "missing"], [r[1:] for r in rows], index=[r[0] for r in rows], index_name="",
                     title=f"{self.title}: {self.name}", notes=notes)

    def table(self) -> Any:
        from pymetrix.extension import frame_table

        frame = self.frame.copy()
        if "date" in frame.columns:
            frame["date"] = frame["date"].astype(str)
        return frame_table(frame, f"{self.title} by {self.entity}")

    def monthly(self, measure: str | None = None) -> pd.DataFrame:
        """A measure's mean over the documents of each month (and quarter for spans over ten years), with the counts:
        what the graph draws."""
        from .series import to_series

        span = self.frame["date"].dropna()
        freq = "Q" if len(span) and (max(span).year - min(span).year) >= 10 else "M"
        data = to_series(self, freq=freq, columns=(measure or self.measures[0],))
        return data.frame

    def plot(self) -> Any:
        """The first measures over time (the mean of each period's documents), with the number of documents."""
        from pymetrix.figures import Bars, Figure, Line, Panel

        if "date" not in self.frame.columns or self.frame["date"].isna().any():
            raise ValueError("undated documents: nothing to draw over time")
        from .series import to_series

        span = self.frame["date"]
        freq = "Q" if (max(span).year - min(span).year) >= 10 else "M"
        shown = self.measures[:3]
        data = to_series(self, freq=freq, columns=shown).frame
        lines = tuple(Line(data[m], m) for m in shown)
        word = {"Q": "quarter", "M": "month"}[freq]
        return Figure((Panel(lines, title=f"{self.title}, mean by {word}", ylabel=self.settings.get("units", "")),
                       Panel((Bars(data["n_docs"], f"{self.entity}s"),), title=f"{self.entity.capitalize()}s per {word}")),
                      columns=1, title=f"{self.title}: {self.name}", footnote=f"{PLUGIN_LABEL}.")


@dataclass(frozen=True, eq=False)
class ToneResult(TextMeasures):
    """Dictionary tone by document: each category's matches (counts, or shares of the words or matches), net tone for
    each pair of opposite categories, and the words; ``matches`` is the evidence, one row per match (the document,
    the sentence, the words matched, the entry and its category, and whether a negation reversed it)."""

    matches: pd.DataFrame = field(default_factory=pd.DataFrame)

    title: ClassVar[str] = "Tone"

    def matches_table(self, limit: int = 1000) -> Any:
        from pymetrix.extension import frame_table

        shown = self.matches.head(limit)
        return frame_table(shown.reset_index(drop=True), "Matches: each sentence's words that set its tone"
                                                         + (f" (the first {limit} of {len(self.matches)})" if len(self.matches) > limit else ""))


@dataclass(frozen=True, eq=False)
class ComplexityResult(TextMeasures):
    """Readability and jargon by document: Flesch-Kincaid grade, Flesch reading ease, words, sentences, syllables,
    words per sentence, syllables per word and the share of jargon, with the counters used."""

    title: ClassVar[str] = "Complexity"


@dataclass(frozen=True, eq=False)
class ConceptualComplexityResult(TextMeasures):
    """Conceptual complexity by document, with its components (the jargon share, the share dispersed within topics,
    the coverage weight and the topics covered); ``by_topic`` is the evidence: each document's topics with their
    jargon words, the terms used, the concentration psi, its scale 2^(log10 psi) and the adjusted count."""

    by_topic: pd.DataFrame = field(default_factory=pd.DataFrame)

    title: ClassVar[str] = "Conceptual complexity"

    def by_topic_table(self, limit: int = 1000) -> Any:
        from pymetrix.extension import frame_table

        shown = self.by_topic.head(limit)
        return frame_table(shown.reset_index(drop=True), "Each document's jargon by topic"
                           + (f" (the first {limit} of {len(self.by_topic)})" if len(self.by_topic) > limit else ""))


@dataclass(frozen=True, eq=False)
class SimilarityResult(TextMeasures):
    """The cosine similarity of paired documents: one row per pair (its key, the date of the left side's first
    document, both sides' ids and words)."""

    title: ClassVar[str] = "Similarity"
    entity: ClassVar[str] = "pair"


def finite(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]
