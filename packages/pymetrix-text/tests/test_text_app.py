"""The plugin in the app: its registrations (help, dialogs, views, menu, workspace, example data), the dialogs run as
steps, their recorded script and saved project replaying to the same numbers, corpora kept by reference or embedded
(decision 3), and the path into the core's estimators (docs/design/text-plugin.md, section 12, check 9)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from pymetrix.commands import LoadExample, Session
from pymetrix.commands.project import load_project, save_project
from pymetrix.plugins import registry
from pymetrix.testing import check_form, check_help, check_result
from pymetrix.views import view_sections
from pymetrix_text import (PLUGIN, ComplexityResult, ConceptualComplexityResult, Corpus, CorpusChanged, DocumentTermMatrix,
                           FittedTopicModel, TopicShares, ToneResult)
from pymetrix_text.app import (DIALOGS, CleanCorpus, LoadCorpus, LoadExampleCorpus, PseudonymiseCorpus, SelectDocuments,
                               SplitSentences, TextCompareTopics, TextComplexity, TextConceptualComplexity,
                               TextDocumentTerms, TextLabelTopics, TextSimilarity, TextTone, TextTopicModel, TextTopicShares,
                               TextToSeries)

ALL = [LoadCorpus, LoadExampleCorpus, CleanCorpus, SelectDocuments, SplitSentences, PseudonymiseCorpus, TextDocumentTerms,
       TextTone, TextComplexity, TextConceptualComplexity, TextSimilarity, TextTopicModel, TextLabelTopics, TextTopicShares,
       TextCompareTopics, TextToSeries]


@pytest.fixture(scope="module")
def session():
    s = Session()
    s.run(LoadExampleCorpus())
    s.run(SelectDocuments(conditions="kind=statement", name="statements"))
    s.run(CleanCorpus(corpus="statements", numbers="placeholder", name="clean"))
    s.run(TextDocumentTerms(corpus="clean", longest=2, min_df=2.0))
    s.run(TextTone(corpus="statements", negation=3))
    s.run(TextComplexity(corpus="statements", jargon="Example jargon list"))
    s.run(TextSimilarity())
    s.run(SplitSentences(corpus="statements"))
    s.run(PseudonymiseCorpus(fields="speaker, outlet", name="anonymous"))
    s.run(TextConceptualComplexity(corpus="statements"))
    s.run(TextTopicModel(corpus="clean", n_topics=4, iterations=50))
    s.run(TextLabelTopics(labels="0=first; 3=fourth"))
    s.run(TextTopicShares())
    s.run(TextCompareTopics(corpus="clean", numbers="2, 3", iterations=20))
    s.run(LoadExample(dataset="fictional_mpc_macro", name="macro"))
    s.run(TextToSeries(measures="tone_index", onto="macro", name="data"))
    s.run(TextToSeries(measures="readability", columns="flesch_kincaid", prefix="fk_", carry=True, onto="data", name="data"))
    s.run(TextToSeries(measures="topic_shares", columns="topic_0", carry=True, onto="data", name="data", prefix="lda_"))
    s.run_code("eq = Equation('d(yield_10y) ~ net + d(bank_rate)').fit(data)\n"
               "lp = LocalProjection(response='yield_10y', shock='fk_flesch_kincaid', horizons=4, controls=('bank_rate',)).fit(data)")
    return s


def test_the_plugin_registers_through_the_extension_api():
    from pymetrix.plugins import GROUPS

    assert PLUGIN.supported and PLUGIN.version and PLUGIN.license == "BSD-3-Clause" and PLUGIN.api == "1.16"
    groups = {g for g in GROUPS for e in registry(g).entries() if e.plugin.name == PLUGIN.name}
    assert {"commands", "views", "menus", "workspaces", "datasets"} <= groups
    assert registry("menus").get("text").obj.entries == DIALOGS
    assert registry("workspaces").get("text").obj.title == "Text"
    from pymetrix import help as hp

    assert {"text-as-data", "text-tone-and-dictionaries", "text-complexity", "text-topic-models"} <= set(hp._TOPICS)


@pytest.mark.parametrize("cls", ALL)
def test_the_dialogs_forms_and_help(cls):
    check_form(cls)
    check_help(cls, background_required=True)


@pytest.mark.reference("pymetrix_text.to_series", ref="the core's Equation and LocalProjection on the example corpus's "
                                                      "tone, readability and economy (the yield jumps by 0.1 times "
                                                      "net tone in statement months)",
                       what="names, dates, counts and provenance through to_series; the planted response; the run "
                            "replayed from its recorded calls in a script and a saved project", tol="1e-12 (replays)")
def test_into_the_core_and_replayed(session, tmp_path):
    data, eq, lp = session.objects["data"], session.objects["eq"], session.objects["lp"]
    assert {"net", "hawkish", "dovish", "n_docs", "fk_flesch_kincaid", "fk_n_docs", "yield_10y", "lda_topic_0"} <= set(data.names)
    assert str(data.frame.index[0]) == "2015-01" and data.frame["n_docs"].sum() == 60
    assert data.variables["net"].source.startswith("pymetrix-text")
    estimate = dict(zip(eq.params.names, eq.params.values))
    assert 0.05 < estimate["net"] < 0.15  # the planted 0.1
    assert eq.provenance.nobs == data.frame["net"].notna().sum()  # the months with a statement whose tone is defined
    script = session.script()
    assert "from pymetrix_text import tone" in script and "Corpus.example('fictional_mpc')" in script
    assert "statements = corpus.where(kind='statement')" in script and "clean = statements.clean(numbers='placeholder')" in script
    ns: dict = {}
    exec(script, ns)  # noqa: S102 - the script the steps recorded replays
    np.testing.assert_allclose(ns["eq"].params.values, eq.params.values, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ns["lp"].irf["response"], lp.irf["response"], rtol=0, atol=1e-12)
    path = save_project(session, tmp_path / "text.pymx")
    opened = load_project(path)
    np.testing.assert_allclose(opened.objects["eq"].params.values, eq.params.values, rtol=0, atol=1e-12)
    np.testing.assert_allclose(opened.objects["dtm"].matrix.toarray(), session.objects["dtm"].matrix.toarray(), rtol=0, atol=0)
    assert opened.objects["tone_index"].frame.equals(session.objects["tone_index"].frame)
    np.testing.assert_array_equal(opened.objects["topics"].topic_term, session.objects["topics"].topic_term)
    assert opened.objects["topics"].labels == {0: "first", 3: "fourth"}
    assert opened.objects["conceptual"].frame.equals(session.objects["conceptual"].frame)
    np.testing.assert_array_equal(ns["topic_shares"].frame.iloc[:, 1:].to_numpy(dtype=float),
                                  session.objects["topic_shares"].frame.iloc[:, 1:].to_numpy(dtype=float))
    assert "topics = TopicModel(topics=4, iterations=50, seed=20261208).fit(clean.terms(min_df=2.0, max_df=0.9))" in script


def test_the_views(session):
    expected = {
        "corpus": ["Summary", "Documents", "By year", "Provenance"],
        "dtm": ["Summary", "Top terms", "Top terms by year", "Provenance"],
        "tone_index": ["Summary", "Graph", "Table", "Matches", "Provenance"],
        "readability": ["Summary", "Graph", "Table", "Provenance"],
        "qa_similarity": ["Summary", "Graph", "Table", "Provenance"],
        "conceptual": ["Summary", "Graph", "Table", "By topic", "Provenance"],
        "topics": ["Summary", "Top terms", "Graph", "Statistics", "Coherence", "Provenance"],
        "topic_shares": ["Summary", "Graph", "Table", "Provenance"],
        "topic_comparison": ["Summary", "Graph", "Provenance"],
    }
    for key, tabs in expected.items():
        assert [t for t, _ in view_sections(session.objects[key])] == tabs, key
        check_result(session.objects[key], plugin="pymetrix-text")
    from pymetrix_text import Dictionary

    assert [t for t, _ in view_sections(Dictionary.example())] == ["Summary", "Entries", "Provenance"]
    assert isinstance(session.objects["tone_index"], ToneResult) and isinstance(session.objects["dtm"], DocumentTermMatrix)
    assert isinstance(session.objects["readability"], ComplexityResult) and session.objects["sentences"].level == "sentence"
    assert isinstance(session.objects["conceptual"], ConceptualComplexityResult)
    assert isinstance(session.objects["topics"], FittedTopicModel) and isinstance(session.objects["topic_shares"], TopicShares)
    anonymous, corpus = session.objects["anonymous"], session.objects["corpus"]
    names = {d.meta["speaker"] for d in corpus} | {d.meta["outlet"] for d in corpus if d.meta["outlet"]}
    assert {d.meta["speaker"] for d in anonymous} <= {f"Speaker {i}" for i in range(1, len(names) + 1)}
    assert not any(n in d.text for d in anonymous for n in names if " " in n)  # no full name left in the text
    assert "anonymous = corpus.pseudonymise(fields=('speaker', 'outlet'))" in session.script()


def test_a_result_saved_and_read_back(session, tmp_path):
    from pymetrix import load_result, save_result

    for key in ("tone_index", "readability", "corpus", "topics", "topic_shares", "conceptual"):
        saved = load_result(save_result(session.objects[key], tmp_path / key))
        assert [t for t, _ in view_sections(saved)][:-1] == [t for t, _ in view_sections(session.objects[key])]


def _statements(folder, n=4):
    corpus = Corpus.example("fictional_mpc").where(kind="statement")
    folder.mkdir()
    for d in list(corpus)[:n]:
        (folder / f"mpc-{d.date.isoformat()}.txt").write_text(d.text, encoding="utf-8")
    return folder


def test_a_corpus_kept_by_reference(tmp_path):
    folder = _statements(tmp_path / "statements")
    s = Session()
    s.run(LoadCorpus(source=str(folder)))
    s.run(TextTone())
    step = s.history[0].command
    assert step.fingerprint == s.objects["corpus"].fingerprint and step.files == ()  # the files are not listed
    path = save_project(s, tmp_path / "ref.pymx")
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorpusChanged)
        load_project(path)  # unchanged: no warning
    first = sorted(folder.iterdir())[0]
    first.write_text(first.read_text(encoding="utf-8") + " The Committee will tighten policy.", encoding="utf-8")
    with pytest.warns(CorpusChanged, match="has changed since it was first read"):
        changed = load_project(path)
    assert not changed.objects["tone_index"].frame.equals(s.objects["tone_index"].frame)
    first.unlink()
    with pytest.warns(CorpusChanged):  # a file gone from the folder: the corpus differs
        load_project(path)
    table = tmp_path / "docs.csv"
    Corpus.example("fictional_mpc").where(role="answer").to_frame().to_csv(table, index=False)
    s = Session()
    s.run(LoadCorpus(source=str(table), id="id"))
    path = save_project(s, tmp_path / "table.pymx")
    table.unlink()
    with pytest.raises(Exception, match="docs.csv is missing: the corpus is kept by reference"):
        load_project(path)


def test_an_embedded_corpus_opens_without_its_files(tmp_path):
    import shutil

    folder = _statements(tmp_path / "statements")
    table = tmp_path / "docs.csv"
    Corpus.example("fictional_mpc").where(role="answer").to_frame().to_csv(table, index=False)
    s = Session()
    s.run(LoadCorpus(source=str(folder), embed=True))
    s.run(LoadCorpus(source=str(table), id="id", embed=True, name="answers"))
    s.run(TextTone())
    assert s.history[0].command.files == tuple(sorted(p.name for p in folder.iterdir()))
    path = save_project(s, tmp_path / "embedded.pymx")
    shutil.rmtree(folder)
    table.unlink()
    opened = load_project(path)
    assert opened.objects["tone_index"].frame.equals(s.objects["tone_index"].frame)
    assert opened.objects["answers"].ids == s.objects["answers"].ids and opened.objects["corpus"].embedded


def test_the_dialogs_validate():
    s = Session()
    assert LoadCorpus(source=" ").validate(s)
    assert SelectDocuments(corpus="x").validate(s)
    assert TextTone(corpus="x", dictionary="A file").validate(s) == ["no object named 'x'", "choose the word list's file"]
    assert SelectDocuments(conditions="role").validate(s)[-1].startswith("write each condition")
    assert PseudonymiseCorpus(fields=" ").validate(s) == ["no object named 'corpus'", "name at least one metadata field "
                                                                                      "(speaker, outlet)"]
    assert TextSimilarity(left_conditions="role answer").validate(s)
    assert CleanCorpus(corpus="", strip_boilerplate="(").validate(s)
    assert TextLabelTopics(labels="inflation").validate(s)[-1].startswith("write each name as number=name")
    assert TextLabelTopics(labels=" ").validate(s)[-1] == "give at least one name: number=name"
    assert TextCompareTopics(numbers="5, ten").validate(s)[-1].startswith("numbers of topics are whole numbers")
    assert TextTopicModel(n_topics=1).validate(s)[-1].startswith("topics is a whole number")
    assert TextConceptualComplexity(jargon="A file").validate(s) == ["no object named 'corpus'", "choose the jargon list's file"]
