"""Terms, tf-idf and similarity (docs/design/text-plugin.md, section 4, "Terms, tf-idf and similarity").

``DocumentTermMatrix`` holds a corpus's sparse term counts (or tf-idf weights) with its vocabulary, document ids and
dates and the settings. It wraps scikit-learn's ``CountVectorizer`` and ``TfidfTransformer``, given the plugin's own
tokens, so that cleaning is the same everywhere. ``similarity`` gives the cosine similarity of documents paired by a
metadata field (what a governor says and what journalists ask at the same press conference).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from pymetrix.extension import api

from .corpus import PLUGIN_LABEL, Corpus, _derived, _provenance


@dataclass(frozen=True)
class Terms:
    """Which terms a document-term matrix counts: ``ngrams`` (the shortest and longest runs of words, (1, 2) for words
    and pairs), ``min_df`` and ``max_df`` (a term in fewer documents than ``min_df``, or in a larger share of them than
    ``max_df``, is left out; ``min_df`` below 1 is a share), ``max_terms`` (only the most frequent; 0 for all) and
    ``vocabulary`` (exactly these terms, in this order, instead)."""

    ngrams: tuple[int, int] = (1, 1)
    min_df: float = 1
    max_df: float = 1.0
    max_terms: int = 0
    vocabulary: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        from pymetrix.errors import SpecificationError

        object.__setattr__(self, "ngrams", tuple(int(n) for n in self.ngrams))  # a saved list reads back as a tuple
        object.__setattr__(self, "vocabulary", tuple(self.vocabulary))
        lo, hi = self.ngrams
        if not (1 <= lo <= hi):
            raise SpecificationError(f"ngrams is (shortest, longest) with 1 <= shortest <= longest, not {self.ngrams}")
        if self.min_df <= 0 or self.max_df <= 0 or self.max_df > 1:
            raise SpecificationError("min_df is a count (1 or more) or a share (between 0 and 1); max_df a share in (0, 1]")
        if self.max_terms < 0:
            raise SpecificationError("max_terms is 0 (all) or a positive number")

    def vectorizer(self) -> Any:
        """scikit-learn's ``CountVectorizer`` for these settings, on the plugin's tokens."""
        from sklearn.feature_extraction.text import CountVectorizer

        lo, hi = self.ngrams
        min_df = int(self.min_df) if self.min_df >= 1 and float(self.min_df).is_integer() else float(self.min_df)
        max_df = 1.0 if self.max_df == 1 else float(self.max_df)
        return CountVectorizer(analyzer=_Ngrams(lo, hi), min_df=min_df, max_df=max_df,
                               max_features=self.max_terms or None, vocabulary=list(self.vocabulary) or None,
                               dtype=np.float64)

    def describe(self) -> str:
        lo, hi = self.ngrams
        size = "words" if (lo, hi) == (1, 1) else f"{lo}- to {hi}-grams"
        cut = []
        if self.min_df != 1:
            cut.append(f"in at least {self.min_df:g} {'documents' if self.min_df >= 1 else 'of the documents'}")
        if self.max_df != 1:
            cut.append(f"in at most {self.max_df:.0%} of documents")
        if self.max_terms:
            cut.append(f"the {self.max_terms} most frequent")
        if self.vocabulary:
            cut = [f"a vocabulary of {len(self.vocabulary)} terms"]
        return size + (f" ({'; '.join(cut)})" if cut else "")


class _Ngrams:
    """The analyzer ``CountVectorizer`` is given: the n-grams of a document's tokens, or of each of several token
    sequences (documents joined for a comparison), never across them."""

    def __init__(self, lo: int, hi: int) -> None:
        self.lo, self.hi = lo, hi

    def __call__(self, doc: Any) -> list[str]:
        parts = doc if doc and isinstance(doc[0], tuple) else (doc,)
        out: list[str] = []
        for tokens in parts:
            for n in range(self.lo, self.hi + 1):
                out.extend(" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
        return out


def _fit(vectorizer: Any, documents: list[Any]) -> Any:
    from pymetrix.errors import SpecificationError

    try:
        return vectorizer.fit_transform(documents)
    except ValueError as exc:  # no terms left after the cut-offs, or min_df above the documents
        raise SpecificationError(f"no document-term matrix: {exc}; loosen min_df or max_df") from None


@dataclass(frozen=True, eq=False)
class DocumentTermMatrix:
    """A corpus's term counts (``weighting="counts"``) or tf-idf weights (``"tfidf"``): ``matrix`` (SciPy sparse, a
    row per document and a column per term), ``vocabulary`` (in the columns' order), the documents' ``ids`` and
    ``dates``, the ``terms`` settings, ``idf`` (the weights, for tf-idf) and the documents' metadata ``meta``."""

    matrix: Any
    vocabulary: tuple[str, ...]
    ids: tuple[str, ...]
    dates: tuple[date | None, ...]
    terms: Terms = Terms()
    weighting: str = "counts"
    idf: Any = None
    tfidf_settings: Mapping[str, Any] | None = None
    meta: tuple[Mapping[str, Any], ...] = ()
    corpus: str = ""
    provenance: Any = field(default=None, repr=False)
    words: tuple[int, ...] = ()  # each document's words as written (a topic model's shares weighted by them)
    level: str = "document"  # "sentence" for a sentence-level corpus's terms

    stage: ClassVar[str] = "results"

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.matrix.shape)  # type: ignore[return-value]

    @api("text:document_term_matrix.tfidf")
    def tfidf(self, norm: str = "l2", smooth: bool = True, sublinear: bool = False) -> DocumentTermMatrix:
        """The tf-idf weights of these counts, as scikit-learn's ``TfidfTransformer`` computes them: each count times
        idf = ln((1 + n) / (1 + df)) + 1 (``smooth``; ln(n / df) + 1 without), with ``sublinear`` counts 1 + ln(tf),
        and each row scaled to length one (``norm="l2"``), to a sum of one (``"l1"``) or not (``"none"``)."""
        from pymetrix.errors import SpecificationError
        from sklearn.feature_extraction.text import TfidfTransformer

        if self.weighting != "counts":
            raise SpecificationError("these are tf-idf weights already; take tf-idf of the counts")
        if norm not in ("l1", "l2", "none"):
            raise SpecificationError(f"norm is 'l2', 'l1' or 'none', not {norm!r}")
        tt = TfidfTransformer(norm=None if norm == "none" else norm, use_idf=True, smooth_idf=smooth, sublinear_tf=sublinear)
        weights = tt.fit_transform(self.matrix)
        settings = {"norm": norm, "smooth": smooth, "sublinear": sublinear}
        return replace(self, matrix=weights.tocsr(), weighting="tfidf", idf=np.asarray(tt.idf_), tfidf_settings=settings,
                       provenance=_derived(self.provenance, tfidf=settings))

    def to_frame(self, view: str | None = None, max_terms: int = 2000) -> pd.DataFrame:
        """The matrix as a (dense) frame: a row per document, a column per term (the first ``max_terms`` by total);
        or one of the views as a frame (``view="Top terms"``)."""
        if view is not None:
            from pymetrix.extension import views_frame

            return views_frame(self, view)
        totals = np.asarray(self.matrix.sum(axis=0)).ravel()
        keep = np.sort(np.argsort(-totals, kind="stable")[:max_terms])
        dense = self.matrix[:, keep].toarray()
        return pd.DataFrame(dense, index=pd.Index(self.ids, name="document"), columns=[self.vocabulary[j] for j in keep])

    def top_terms(self, n: int = 20, by: str | None = None) -> pd.DataFrame:
        """The ``n`` terms with the largest total weight, overall or ``by`` year (``"year"``), by date (``"date"``)
        or by a metadata field: one row per group and rank."""
        groups: dict[str, list[int]] = {}
        for i in range(len(self.ids)):
            if by is None:
                key = "all"
            elif by == "year":
                key = str(self.dates[i].year) if self.dates[i] else "undated"
            elif by == "date":
                key = str(self.dates[i])
            else:
                key = str(self.meta[i].get(by, "")) if self.meta else ""
            groups.setdefault(key, []).append(i)
        rows = []
        for key, rows_of in groups.items():
            totals = np.asarray(self.matrix[rows_of].sum(axis=0)).ravel()
            order = np.argsort(-totals, kind="stable")[:n]
            rows += [{"group": key, "rank": r + 1, "term": self.vocabulary[j], "weight": float(totals[j])}
                     for r, j in enumerate(order) if totals[j] > 0]
        return pd.DataFrame(rows, columns=["group", "rank", "term", "weight"])

    def cosine(self) -> pd.DataFrame:
        """The cosine similarity of every pair of documents (rows of length zero give NaN)."""
        unit = _unit_rows(self.matrix)
        sims = (unit @ unit.T).toarray()
        zero = np.asarray(unit.multiply(unit).sum(axis=1)).ravel() == 0
        sims[zero, :] = np.nan
        sims[:, zero] = np.nan
        return pd.DataFrame(sims, index=list(self.ids), columns=list(self.ids))

    def summary(self) -> Any:
        from pymetrix.output import Table

        nnz = int(self.matrix.nnz)
        docs, terms = self.shape
        rows = [["documents", f"{docs:,}"], ["terms", f"{terms:,}"], ["terms counted", self.terms.describe()],
                ["weighting", "counts" if self.weighting == "counts" else
                 "tf-idf (" + ", ".join(f"{k} {v}" for k, v in (self.tfidf_settings or {}).items()) + ")"],
                ["non-zero cells", f"{nnz:,} ({nnz / max(1, docs * terms):.1%})"],
                ["corpus", self.corpus or "-"]]
        return Table(["value"], [[r[1]] for r in rows], index=[r[0] for r in rows], index_name="",
                     title="Document-term matrix", notes=[f"Counted with scikit-learn's CountVectorizer on {PLUGIN_LABEL}'s tokens."])

    def top_terms_table(self, n: int = 30) -> Any:
        from pymetrix.extension import frame_table

        top = self.top_terms(n).set_index("rank")[["term", "weight"]]
        return frame_table(top, f"The {n} terms with the largest total {'count' if self.weighting == 'counts' else 'weight'}")


def _unit_rows(matrix: Any) -> Any:
    from sklearn.preprocessing import normalize

    return normalize(matrix.astype(np.float64), norm="l2", axis=1, copy=True)


def document_terms(corpus: Corpus, terms: Terms) -> DocumentTermMatrix:
    vec = terms.vectorizer()
    counts = _fit(vec, [corpus.tokens(d) for d in corpus.documents]).tocsr()
    vocabulary = tuple(str(t) for t in vec.get_feature_names_out())
    prov = _provenance({"corpus": corpus.name, "documents": len(corpus), "corpus_fingerprint": corpus.fingerprint},
                       {"terms": terms.describe(), "ngrams": list(terms.ngrams), "min_df": terms.min_df,
                        "max_df": terms.max_df, "max_terms": terms.max_terms, "vocabulary_size": len(vocabulary),
                        "cleaning": corpus.cleaning.describe() if corpus.cleaning else "none",
                        "backend": _sklearn()}, inputs=[corpus], wraps="sklearn.feature_extraction.text.CountVectorizer")
    return DocumentTermMatrix(counts, vocabulary, tuple(corpus.ids), tuple(d.date for d in corpus.documents), terms,
                              meta=tuple(dict(d.meta) for d in corpus.documents), corpus=corpus.name, provenance=prov,
                              words=tuple(corpus.word_count(d) for d in corpus.documents), level=corpus.level)


def _sklearn() -> str:
    from importlib.metadata import version

    return f"scikit-learn {version('scikit-learn')}"


# -- similarity --------------------------------------------------------------------------------------------------------------


def _key(doc: Any, by: str) -> str:
    from .corpus import _key as key

    return key(doc, by)


def _units(corpus: Corpus, by: str, combine: bool) -> list[tuple[str, list[Any]]]:
    """(key, documents) units of one side: one per key when ``combine``, else one per document (its key kept)."""
    if not combine:
        return [(_key(d, by), [d]) for d in corpus.documents]
    groups: dict[str, list[Any]] = {}
    for d in corpus.documents:
        groups.setdefault(_key(d, by), []).append(d)
    return list(groups.items())


@api("text:similarity")
def similarity(left: Corpus, right: Corpus, pair_by: str = "event", weighting: str = "tfidf", fit_on: Any = "both",
               terms: Terms | Mapping[str, Any] | None = None, combine: bool = True, smooth: bool = True, sublinear: bool = False,
               name: str = "") -> Any:
    """The cosine similarity of ``left``'s and ``right``'s documents paired by the metadata field ``pair_by`` (or
    ``"date"``, ``"id"``): what a governor answers and what journalists ask at the same press conference
    (``pair_by="event"``). With ``combine`` the documents on each side that share a key are taken together as one
    text (all of a conference's questions against all its answers); without it every pair of documents is compared.

    ``weighting``: ``"tfidf"`` (counts times idf, as ``DocumentTermMatrix.tfidf`` computes it, ``smooth`` and
    ``sublinear`` as there) or ``"counts"``. ``fit_on`` says which texts set the vocabulary and the idf weights:
    ``"both"`` sides (the paired texts), ``"left"``, ``"right"``, or another ``Corpus`` (a reference corpus, each
    document a text). ``terms`` (a ``Terms``) chooses the terms. Each side's words are its corpus's terms after its
    cleaning."""
    from pymetrix.errors import SpecificationError
    from sklearn.feature_extraction.text import TfidfTransformer

    from .results import SimilarityResult

    if weighting not in ("tfidf", "counts"):
        raise SpecificationError(f"weighting is 'tfidf' or 'counts', not {weighting!r}")
    terms = Terms(**terms) if isinstance(terms, Mapping) else terms or Terms()
    lefts, rights = _units(left, pair_by, combine), _units(right, pair_by, combine)
    by_key: dict[str, list[int]] = {}
    for j, (k, _) in enumerate(rights):
        by_key.setdefault(k, []).append(j)
    pairs = [(i, j) for i, (k, _) in enumerate(lefts) for j in by_key.get(k, []) if k not in ("", "None")]
    if not pairs:
        raise SpecificationError(f"no documents of the two sides share a value of {pair_by!r}")

    def text(corpus: Corpus, docs: list[Any]) -> tuple[tuple[str, ...], ...]:
        return tuple(corpus.tokens(d) for d in docs)

    used_l = sorted({i for i, _ in pairs})
    used_r = sorted({j for _, j in pairs})
    l_texts = {i: text(left, lefts[i][1]) for i in used_l}
    r_texts = {j: text(right, rights[j][1]) for j in used_r}
    if isinstance(fit_on, Corpus):
        fit_docs = [(fit_on.tokens(d),) for d in fit_on.documents]
        fit_label = f"the reference corpus {fit_on.name or ''}".strip()
    elif fit_on == "both":
        fit_docs, fit_label = [*l_texts.values(), *r_texts.values()], "both sides"
    elif fit_on == "left":
        fit_docs, fit_label = list(l_texts.values()), "the left side"
    elif fit_on == "right":
        fit_docs, fit_label = list(r_texts.values()), "the right side"
    else:
        raise SpecificationError(f"fit_on is 'both', 'left', 'right' or a Corpus, not {fit_on!r}")
    vec = terms.vectorizer()
    fit_counts = _fit(vec, fit_docs)
    L = vec.transform([l_texts[i] for i in used_l])
    R = vec.transform([r_texts[j] for j in used_r])
    if weighting == "tfidf":
        tt = TfidfTransformer(norm=None, use_idf=True, smooth_idf=smooth, sublinear_tf=sublinear).fit(fit_counts)
        L, R = tt.transform(L), tt.transform(R)
    Lu, Ru = _unit_rows(L), _unit_rows(R)
    l_pos = {i: p for p, i in enumerate(used_l)}
    r_pos = {j: p for p, j in enumerate(used_r)}
    l_zero = np.asarray(Lu.multiply(Lu).sum(axis=1)).ravel() == 0
    r_zero = np.asarray(Ru.multiply(Ru).sum(axis=1)).ravel() == 0
    rows = []
    for i, j in pairs:
        a, b = l_pos[i], r_pos[j]
        value = float(Lu[a].multiply(Ru[b]).sum()) if not (l_zero[a] or r_zero[b]) else float("nan")
        ldocs, rdocs = lefts[i][1], rights[j][1]
        dates = [d.date for d in ldocs if d.date is not None]
        rows.append({"pair": lefts[i][0] if combine else f"{ldocs[0].id}|{rdocs[0].id}", "key": lefts[i][0],
                     "date": min(dates) if dates else None, "left": ", ".join(d.id for d in ldocs),
                     "right": ", ".join(d.id for d in rdocs), "similarity": value,
                     "left_words": sum(left.word_count(d) for d in ldocs),
                     "right_words": sum(right.word_count(d) for d in rdocs)})
    frame = pd.DataFrame(rows).set_index("pair")
    frame["words"] = frame["left_words"] + frame["right_words"]
    settings = {"pair_by": pair_by, "weighting": weighting, "fit_on": fit_label, "terms": terms.describe(),
                "combine": combine, "smooth": smooth, "sublinear": sublinear}
    reference = fit_on if isinstance(fit_on, Corpus) else None  # its idf weights: an input like the two sides
    prov = _provenance({"left": left.name, "right": right.name, "left_fingerprint": left.fingerprint,
                        "right_fingerprint": right.fingerprint, "pairs": len(frame),
                        **({"reference_fingerprint": reference.fingerprint} if reference is not None else {})},
                       {**settings, "vocabulary_size": len(vec.vocabulary_), "backend": _sklearn()},
                       inputs=[left, right, *([reference] if reference is not None else [])],
                       wraps="pymetrix_text.similarity")
    return SimilarityResult(frame, ("similarity",), name or "similarity", settings, provenance=prov)
