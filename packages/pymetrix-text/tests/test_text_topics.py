"""Topic models (docs/design/text-plugin.md, section 4, "Topic models"; section 12, checks 3 and 4): the same seed
gives the same topics in one process and in two, and after a saved project is reopened; topics simulated from an LDA
are recovered by each engine and agree across scikit-learn, tomotopy and gensim (matched by the Hungarian assignment on
the Hellinger distance); coherence equals gensim's UMass; shares, sentences, transform and labels."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from pymetrix.errors import SpecificationError
from pymetrix_text import Corpus, DocumentTermMatrix, FittedTopicModel, TopicModel, TopicShares, to_series
from pymetrix_text.topics import hellinger


@pytest.fixture(scope="module")
def statements():
    return Corpus.example("fictional_mpc").where(kind="statement").clean()


@pytest.fixture(scope="module")
def dtm(statements):
    return statements.terms(min_df=2, max_df=0.9)


@pytest.fixture(scope="module")
def fit(dtm):
    return TopicModel(topics=5, seed=20261208).fit(dtm)


def _simulated(seed=1, docs=500, topics=10, terms=200, length=100):
    """An LDA corpus with known topics: each topic puts most of its weight on its own block of 20 terms; shares drawn
    from a Dirichlet(0.5)."""
    rng = np.random.default_rng(seed)
    own = terms // topics
    base = np.full((topics, terms), 0.01)
    for k in range(topics):
        base[k, k * own:(k + 1) * own] += 1.0
    phi = np.vstack([rng.dirichlet(base[k]) for k in range(topics)])
    theta = rng.dirichlet(np.full(topics, 0.5), size=docs)
    counts = np.vstack([rng.multinomial(length, theta[d] @ phi) for d in range(docs)]).astype(float)
    vocab = tuple(f"w{j:03d}" for j in range(terms))
    dtm = DocumentTermMatrix(csr_matrix(counts), vocab, tuple(f"d{i}" for i in range(docs)), (None,) * docs)
    return phi, counts, dtm


@pytest.mark.reference("pymetrix_text.TopicModel", ref="the same fit repeated: twice in one process, in a second "
                                                        "process, and from a saved project reopened",
                       what="topic-term matrix and document shares", tol="0 (identical)")
def test_the_same_seed_gives_the_same_topics(dtm, fit, tmp_path):
    again = TopicModel(topics=5, seed=20261208).fit(dtm)
    np.testing.assert_array_equal(again.topic_term, fit.topic_term)
    np.testing.assert_array_equal(again.doc_topic, fit.doc_topic)
    other = TopicModel(topics=5, seed=7).fit(dtm)
    assert not np.array_equal(other.topic_term, fit.topic_term)  # the seed matters, so it is recorded
    assert fit.provenance.method["seed"] == 20261208 and fit.provenance.method["backend"].startswith("scikit-learn")
    code = ("import json; from pymetrix_text import Corpus, TopicModel\n"
            "dtm = Corpus.example('fictional_mpc').where(kind='statement').clean().terms(min_df=2, max_df=0.9)\n"
            "f = TopicModel(topics=5, seed=20261208).fit(dtm)\n"
            "print(json.dumps(f.topic_term.tolist()))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=os.environ.copy())
    np.testing.assert_array_equal(np.array(json.loads(out.stdout.strip().splitlines()[-1])), fit.topic_term)

    from pymetrix.commands import Session
    from pymetrix.commands.project import load_project, save_project
    from pymetrix_text.app import CleanCorpus, LoadExampleCorpus, SelectDocuments, TextTopicModel, TextTopicShares

    s = Session()
    s.run(LoadExampleCorpus())
    s.run(SelectDocuments(conditions="kind=statement", name="statements"))
    s.run(CleanCorpus(corpus="statements", name="clean"))
    s.run(TextTopicModel(corpus="clean", n_topics=5, seed=20261208))
    s.run(TextTopicShares())
    np.testing.assert_array_equal(s.objects["topics"].topic_term, fit.topic_term)
    opened = load_project(save_project(s, tmp_path / "topics.pymx"))
    assert opened.objects["topic_shares"].frame.equals(s.objects["topic_shares"].frame)
    np.testing.assert_array_equal(opened.objects["topics"].topic_term, fit.topic_term)


def test_the_gibbs_engine_repeats_and_records(dtm):
    pytest.importorskip("tomotopy")
    a = TopicModel(topics=4, engine="gibbs", iterations=100, burn=20, seed=3).fit(dtm)
    b = TopicModel(topics=4, engine="gibbs", iterations=100, burn=20, seed=3).fit(dtm)
    np.testing.assert_array_equal(a.topic_term, b.topic_term)
    method = a.provenance.method
    assert method["backend"].startswith("tomotopy") and method["alpha"] == 0.1 and method["eta"] == 0.01
    assert method["iterations_run"] == 120 and method["hyperparameter_optimisation"] == "off" and method["workers"] == 1
    np.testing.assert_allclose(np.nansum(a.doc_topic, axis=1), 1.0, rtol=0, atol=1e-6)


@pytest.mark.reference("pymetrix_text.TopicModel", ref="an LDA corpus simulated with ten known topics (500 documents, "
                                                        "seed 1); scikit-learn, tomotopy and gensim (LdaModel) fitted to it",
                       what="each engine's topics against the true ones, and against each other, matched by the "
                            "Hungarian assignment on the Hellinger distance",
                       tol="every matched distance under 0.2 (scikit-learn, tomotopy) and 0.35 (gensim)")
def test_simulated_topics_are_recovered():
    from scipy.optimize import linear_sum_assignment

    phi, counts, dtm = _simulated()
    variational = TopicModel(topics=10, iterations=100, alpha=0.5, eta=0.01, seed=1).fit(dtm)
    assert variational.match(phi)["hellinger"].max() < 0.2
    assert sorted(variational.match(phi)["matched"]) == list(range(10))
    pytest.importorskip("tomotopy", reason="the Gibbs engine is an extra (in the plugin's test extra)")
    gibbs = TopicModel(topics=10, engine="gibbs", iterations=500, alpha=0.5, eta=0.01, seed=1).fit(dtm)
    assert gibbs.match(phi)["hellinger"].max() < 0.2
    assert variational.match(gibbs)["hellinger"].max() < 0.2  # the two engines agree with each other
    fits = [variational.topic_term, gibbs.topic_term]
    gensim = pytest.importorskip("gensim.models")
    bow = [[(j, int(c)) for j, c in enumerate(row) if c] for row in counts]
    lda = gensim.LdaModel(bow, num_topics=10, id2word=dict(enumerate(dtm.vocabulary)), passes=30, iterations=200,
                          random_state=1, alpha=0.5, eta=0.01)
    theirs = lda.get_topics()
    for topics in (phi, *fits):
        distance = hellinger(theirs, topics)
        rows, cols = linear_sum_assignment(distance)
        assert distance[rows, cols].max() < 0.35


def test_coherence_is_gensims_umass(dtm, fit):
    gensim = pytest.importorskip("gensim")
    from gensim.corpora import Dictionary as GensimDictionary
    from gensim.models import CoherenceModel

    terms = fit.top_terms(10)
    topics = [list(terms[terms["topic"] == t]["term"]) for t in range(fit.topics)]
    matrix = dtm.matrix.tocsr()
    texts = [[dtm.vocabulary[j] for j in matrix[i].indices] for i in range(matrix.shape[0])]
    vocabulary = GensimDictionary(texts)
    model = CoherenceModel(topics=topics, corpus=[vocabulary.doc2bow(t) for t in texts], dictionary=vocabulary,
                           coherence="u_mass", topn=10)
    np.testing.assert_allclose(fit.coherence().to_numpy(), model.get_coherence_per_topic(), rtol=0, atol=1e-10)
    np.testing.assert_allclose(fit.coherence(10, dtm).to_numpy(), fit.coherence().to_numpy(), rtol=0, atol=0)
    stats = fit.statistics().set_index("statistic")["value"]
    assert gensim is not None and stats["coherence"] == pytest.approx(np.mean(model.get_coherence_per_topic()))


def test_umass_and_perplexity_by_hand():
    from pymetrix_text.topics import _perplexity, umass

    binary = csr_matrix(np.array([[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 0]], dtype=float))
    # top terms 0, 1, 2: pairs (1, 0), (2, 0), (2, 1); D(0) = 3, D(1) = 3, D(0, 1) = 2, D(0, 2) = 2, D(1, 2) = 1; N = 4
    expected = np.mean([np.log((2 / 4 + 1e-12) / (3 / 4)), np.log((2 / 4 + 1e-12) / (3 / 4)),
                        np.log((1 / 4 + 1e-12) / (3 / 4))])
    assert umass(binary, [0, 1, 2]) == pytest.approx(expected, abs=1e-14)
    counts = csr_matrix(np.array([[2.0, 0.0], [1.0, 1.0]]))
    theta, phi = np.array([[1.0, 0.0], [0.5, 0.5]]), np.array([[0.8, 0.2], [0.2, 0.8]])
    loglik = 2 * np.log(0.8) + np.log(0.5) + np.log(0.5)
    assert _perplexity(counts, theta, phi) == pytest.approx(np.exp(-loglik / 4), abs=1e-14)


def test_shares_transform_and_labels(statements, dtm, fit):
    shares = fit.shares()
    assert isinstance(shares, TopicShares) and shares.measures == tuple(f"topic_{k}" for k in range(5))
    np.testing.assert_allclose(shares.frame[list(shares.measures)].sum(axis=1), 1.0, rtol=0, atol=1e-12)
    assert list(shares.frame.index) == statements.ids and shares.frame["words"].iloc[0] == statements.word_count(statements[0])
    again = fit.transform(dtm)  # the training documents at the fitted topics: scikit-learn's own E-step, rebuilt
    np.testing.assert_allclose(again.frame[list(shares.measures)], shares.frame[list(shares.measures)], rtol=0, atol=1e-8)
    later = Corpus.example("fictional_mpc").where(role="opening").clean().terms()  # other documents, other terms
    new = fit.transform(later)
    assert len(new.frame) == 20 and new.provenance.spec["terms_not_in_model"] > 0
    q = to_series(shares, freq="Q")
    assert {"topic_0", "topic_4", "n_docs"} <= set(q.names) and q.frame["n_docs"].sum() == 60
    named = fit.label({0: "inflation", "3": "decisions"})
    assert named.name_of(0) == "inflation" and named.name_of(3) == "decisions" and named.name_of(1) == "topic 1"
    assert "share of inflation" in named.shares().descriptions["topic_0"]
    assert named.label({0: ""}).name_of(0) == "topic 0"
    with pytest.raises(SpecificationError, match="there is no topic 9"):
        fit.label({9: "x"})
    terms = fit.top_terms(4)
    assert len(terms) == 20 and list(terms.columns) == ["topic", "label", "rank", "term", "weight"]
    assert (terms.groupby("topic")["weight"].apply(lambda w: (np.diff(w.to_numpy()) <= 0).all())).all()


def test_sentences_averaged_within_documents(statements):
    sentences = statements.sentences()
    sdtm = sentences.terms(min_df=2)
    fit = TopicModel(topics=3, seed=5, iterations=50).fit(sdtm)
    by_sentence = fit.shares(level="sentence").frame
    by_document = fit.shares().frame
    weighted = fit.shares(weights="words").frame
    first = statements.ids[0]
    rows = by_sentence[[i.startswith(first + "#") for i in by_sentence.index]]
    cols = ["topic_0", "topic_1", "topic_2"]
    ok = rows[cols].notna().all(axis=1)
    # one row of a frame with text columns is an object Series on the oldest pandas: compare as floats
    np.testing.assert_allclose(by_document.loc[first, cols].astype(float), rows.loc[ok, cols].mean(), rtol=0, atol=1e-12)
    w = rows.loc[ok, "words"]
    np.testing.assert_allclose(weighted.loc[first, cols].astype(float), (rows.loc[ok, cols].mul(w, axis=0)).sum() / w.sum(),
                               rtol=0, atol=1e-12)
    assert list(by_document.index) == statements.ids and by_document.loc[first, "sentences"] == len(rows)
    whole = fit.transform(sdtm, level="document")
    assert list(whole.frame.index) == statements.ids
    with pytest.raises(SpecificationError, match="fitted to documents"):
        TopicModel(topics=3, seed=5, iterations=5).fit(statements.terms(min_df=2)).shares(level="sentence")


def test_compare_numbers_of_topics(dtm):
    comparison = TopicModel(seed=1, iterations=30).compare(dtm, topics=(4, 2, 3), holdout_every=4)
    assert list(comparison.frame.index) == [2, 3, 4]
    assert list(comparison.frame.columns) == ["coherence", "perplexity", "heldout_perplexity"]
    assert (comparison.frame["heldout_perplexity"] > 1).all() and comparison.provenance.spec["held_out"] == 15
    assert comparison.settings["alpha"] == "1/K"


def test_what_is_refused(dtm):
    with pytest.raises(SpecificationError, match="needs a seed"):
        TopicModel(topics=3).fit(dtm)
    with pytest.raises(SpecificationError, match="not to tf-idf weights"):
        TopicModel(topics=3, seed=1).fit(dtm.tfidf())
    with pytest.raises(SpecificationError, match="engine is"):
        TopicModel(engine="nmf")
    with pytest.raises(SpecificationError, match="burn is for the Gibbs engine"):
        TopicModel(burn=10)
    with pytest.raises(SpecificationError, match="topics is a whole number"):
        TopicModel(topics=1)


def test_without_tomotopy_the_gibbs_engine_says_how_to_install(dtm, monkeypatch):
    monkeypatch.setitem(sys.modules, "tomotopy", None)  # an import of it fails
    with pytest.raises(ImportError, match=r"pymetrix-text\[gibbs\].*engine=\"variational\""):
        TopicModel(topics=3, engine="gibbs", seed=1).fit(dtm)
    from pymetrix.commands import Session
    from pymetrix_text.app import TextTopicModel

    monkeypatch.setattr("importlib.util.find_spec", lambda name, *a: None if name == "tomotopy" else object())
    assert any("needs tomotopy" in p for p in TextTopicModel(corpus="x", engine="gibbs").validate(Session()))


def test_a_fit_keeps_no_library_object(fit):
    import pickle

    from pymetrix.testing import check_axes

    check_axes(fit)
    restored = pickle.loads(pickle.dumps(fit))
    assert isinstance(restored, FittedTopicModel) and restored.components is not None
    assert all(type(v).__module__.split(".")[0] != "sklearn" for v in vars(restored).values())
