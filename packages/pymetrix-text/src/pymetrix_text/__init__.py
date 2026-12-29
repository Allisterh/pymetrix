"""First-party plugin: text as data for policy communication (``pymetrix-text``; in a clone,
``pip install -e packages/pymetrix-text``).

Phase 1 of docs/design/text-plugin.md: read a corpus of documents with dates and metadata, clean it, and compute
document-level measures that arrive as pymetrix datasets for the core's estimators:

    from pymetrix_text import Cleaning, Corpus, Dictionary, Terms, complexity, similarity, to_series, tone
    corpus = Corpus.read("statements/", date="filename:%Y-%m-%d")      # or a CSV, JSON or JSON Lines file
    corpus = Corpus.example("fictional_mpc").clean(Cleaning())          # a fictional central bank, written for the plugin
    dtm = corpus.terms(Terms(ngrams=(1, 2), min_df=2)).tfidf()          # a DocumentTermMatrix (scikit-learn)
    t = tone(corpus, Dictionary.example("hawkish_dovish"), negation=3)  # ToneResult: net tone by document
    c = complexity(corpus, jargon=Dictionary.example("jargon"))         # Flesch-Kincaid, reading ease, jargon share
    s = similarity(corpus.where(role="answer"), corpus.where(role="question"), pair_by="event")
    monthly = to_series(t, freq="M")                                    # a Dataset, with n_docs beside each measure

Phase 2 adds topic models and conceptual complexity:

    from pymetrix_text import TopicModel, conceptual_complexity
    fit = TopicModel(topics=8, seed=20261208).fit(corpus.terms(min_df=2))  # LDA: scikit-learn (or engine="gibbs")
    fit.top_terms(10); fit.label({0: "inflation"}); shares = fit.shares()   # TopicShares: by document, dated
    cc = conceptual_complexity(corpus, Dictionary.example("jargon"))     # jargon spread over terms and topics

Every step is a recorded call (``text:...``), so dialogs' steps replay in saved scripts and projects. A corpus is
kept in a project by reference to its files (with their fingerprints), or embedded on request. In the app: the Text
menu. Temporal orientation, embeddings and text regression come in later phases.
"""

from __future__ import annotations

from pymetrix.extension import PluginInfo, plugin_context

from ._version import __version__

# the tier of this plugin's public names that state none of their own: an experimental plugin (docs/design/beta-plan.md, decision 8)
__maturity__ = "experimental"

PLUGIN = PluginInfo(
    name="pymetrix-text",
    version=__version__,
    license="BSD-3-Clause",
    maintainer="Geoffrey Heenan",
    description="Text as data for policy communication: corpora with dates and metadata, document-term matrices, tf-idf "
                "and similarity, dictionary tone, readability and jargon, topic models and conceptual complexity, and the "
                "measures as time series",
    install="pip install -e packages/pymetrix-text",
    api="1.16",  # the oldest it works with: read_model_file, refuse_outside_read and derived_provenance (1.16)
)

with plugin_context(PLUGIN):  # the recorded calls (@api) register under the plugin
    from .complexity import complexity, conceptual_complexity  # noqa: E402
    from .corpus import Cleaning, Corpus, CorpusChanged, Document  # noqa: E402
    from .dictionary import Dictionary, tone  # noqa: E402
    from .results import (ComplexityResult, ConceptualComplexityResult, SimilarityResult, TextMeasures,  # noqa: E402
                          ToneResult)
    from .series import to_series  # noqa: E402
    from .terms import DocumentTermMatrix, Terms, similarity  # noqa: E402
    from .topics import FittedTopicModel, TopicComparison, TopicModel, TopicShares  # noqa: E402

_registered = False


def register() -> None:
    """The entry point: the help topics, recorded calls, dialogs (the Text menu), views, workspace and example data.
    Importing the package registers them too; a second call does nothing."""
    global _registered
    if _registered:
        return
    _registered = True
    with plugin_context(PLUGIN):
        from . import app  # noqa: F401
        from . import datasets  # noqa: F401


register()

__all__ = ["PLUGIN", "Cleaning", "ComplexityResult", "ConceptualComplexityResult", "Corpus", "CorpusChanged", "Dictionary",
           "Document", "DocumentTermMatrix", "FittedTopicModel", "SimilarityResult", "Terms", "TextMeasures",
           "TopicComparison", "TopicModel", "TopicShares", "ToneResult", "__version__", "complexity",
           "conceptual_complexity", "register", "similarity", "to_series", "tone"]
