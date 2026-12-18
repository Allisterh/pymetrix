# pymetrix-text

Text as data for [pymetrix](https://github.com/GeoffHeenan/pymetrix): read a corpus of statements, speeches or
press-conference transcripts with their dates and metadata, measure what they say (tone, readability, jargon,
similarity) and use the measures as time series in pymetrix's regressions, VARs and local projections, with the same
provenance and replay as the rest of your work. Experimental, 0.1.0a1, phases 1 and 2 of
[the design note](https://github.com/GeoffHeenan/pymetrix/blob/main/docs/design/text-plugin.md). On PyPI, and not
yet in `"pymetrix[all]"`; install it on its own:

```bash
python -m pip install "pymetrix[text]"
python -m pip install "pymetrix-text[readability]"   # with pyphen's syllable counts as well
python -m pip install "pymetrix-text[gibbs]"         # with tomotopy, for LDA by Gibbs sampling
```

In a clone of pymetrix: `python -m pip install -e packages/pymetrix-text` (and `-e "packages/pymetrix-text[gibbs]"`,
say, for an extra).

It needs scikit-learn (BSD-3-Clause) and nothing else beyond pymetrix's own dependencies. Sentence splitting,
words, syllables and dictionary matching are the plugin's own rules, in pure Python. The extras are optional:
without one, what needs it says how to install it.

## What it does

- **`Corpus`**: documents with ids, dates and metadata. `Corpus.read` reads a folder of `.txt`, `.md` or `.html`
  files (dated by their names) or a CSV, JSON or JSON Lines file (a row per document). A corpus is immutable:
  - `clean(Cleaning(...))`: how words become terms (lower case, stop words, numbers and dates kept, folded to
    placeholders or dropped, boilerplate removed);
  - `where(role="answer", start="2020-01-01")`: a sub-corpus;
  - `sentences()`: a sentence-level corpus, each sentence keyed to its document;
  - `pair(other, by="event")`: documents matched by a field;
  - `pseudonymise(("speaker",))`: names replaced by codes, in the text too, with no key kept;
  - `mark_confidential()`: results made from it are confidential, and none of it goes to an outside assistant.
- **Kept by reference or embedded.** A project keeps a corpus as its files' paths and fingerprint (SHA-256 of
  their text) and reads them again on opening, saying if they have changed (`CorpusChanged`); with `embed=True`
  (*Embed corpus in project*) it keeps a copy of them instead.
- **`DocumentTermMatrix`**: `corpus.terms(Terms(ngrams=(1, 2), min_df=2))` counts terms with scikit-learn's
  `CountVectorizer` on the plugin's tokens; `.tfidf()` weights them as `TfidfTransformer` does; `top_terms`, `cosine`.
- **`similarity(left, right, pair_by="event")`**: the cosine similarity of tf-idf vectors of paired texts (a press
  conference's answers against its questions), with the texts that set the idf weights a setting.
- **`Dictionary` and `tone`**: word lists of words, prefixes (`tighten*`) and phrases, read from your own copy of a
  list (`Dictionary.read`: a text file, a CSV file of entries and categories, or one with a column per category);
  `tone(corpus, dictionary, negation=3)` gives each category's matches, net tone and the evidence (every match, with
  its sentence and any negation).
- **`complexity`**: Flesch-Kincaid grade, Flesch reading ease, words, sentences, syllables and words per sentence,
  with the counters as settings (the plugin's rules; textstat 0.7's sentence rules; pyphen's syllables), and the
  share of jargon from a jargon list you give.
- **`conceptual_complexity(corpus, jargon)`**: the jargon share adjusted for how jargon spreads over the terms of
  each topic and over topics (the jargon list's categories, each term in one): within a topic, the count is scaled
  up as its concentration psi falls (W / 2^(log10 psi)); across topics, it is weighted by log10(T + v) / (log10(T +
  v) - log10 T_d) for the T_d of T topics covered (v = 90). It equals the jargon share for one term of one topic.
  The components (jargon share, dispersed share, coverage weight, topics covered) come with it, and `by_topic` keeps
  each document's topics. Published under this neutral name until the authors of the working paper it follows agree
  to its being named after them.
- **`TopicModel` and `FittedTopicModel`**: latent Dirichlet allocation fitted to a document-term matrix of counts,
  `TopicModel(topics=8, seed=20261208).fit(dtm)`, by scikit-learn's variational Bayes (batch) or, with
  `engine="gibbs"`, tomotopy's collapsed Gibbs sampler (the `[gibbs]` extra). A seed is required and one worker is
  used, so a fit repeats exactly. The fit keeps its own numbers (topic-term matrix, vocabulary, shares), so a project
  reopens with the same topics: `top_terms`, `label({0: "inflation"})`, `shares()` (a measure by document for
  `to_series`; fitted to sentences, by sentence or averaged within each document), `transform(dtm)` (other documents
  at the fitted topics), `coherence()` (UMass), `perplexity()`, `statistics()` and `match(other)`.
  `TopicModel(seed=1).compare(dtm, topics=(5, 10, 15))` gives coherence and held-out perplexity by number of topics.
- **`to_series(measures, freq="M")`**: the measures by document as a regular `Dataset` (the mean, sum or last of each
  period's documents, `n_docs` beside each measure, `fill="carry"` for a stance in force), or added to a dataset of
  the same frequency (`onto=`).
- **In the app**: the Text menu (Load corpus…, Load example corpus…, Clean corpus…, Select documents…, Split into
  sentences…, Pseudonymise corpus…, Document-term matrix…, Tone…, Complexity…, Conceptual complexity…, Similarity…,
  Topic model…, Label topics…, Topic shares…, Compare numbers of topics…, Text to time series…) and a Text workspace.
  Each dialog is a recorded step. Views: a corpus's documents and years, top terms, a word list's entries, each
  measure's summary, graph over time and table, tone's matches, conceptual complexity by topic, a topic model's top
  terms, heat map of shares by year, statistics and coherence, and provenance.
- **Help topics**: `text-as-data`, `text-tone-and-dictionaries`, `text-complexity` and `text-topic-models`, and the
  task page *Measure central bank communication and use it in a regression* (Help → How do I…), which goes from the
  example corpus to an equation and a local projection.

```python
from pymetrix import Dataset, Equation
from pymetrix_text import Corpus, Dictionary, complexity, to_series, tone

corpus = Corpus.example("fictional_mpc")
statements = corpus.where(kind="statement")
t = tone(statements, Dictionary.example("hawkish_dovish"), negation=3)
c = complexity(statements, jargon=Dictionary.example("jargon"))
data = to_series(t, freq="M", fill="carry", onto=Dataset.example("fictional_mpc_macro"))
Equation("yield_10y ~ net + bank_rate").fit(data)

from pymetrix_text import TopicModel, conceptual_complexity

fit = TopicModel(topics=4, seed=20261208).fit(statements.clean().terms(min_df=2, max_df=0.9))
fit.top_terms(8)
topics = to_series(fit.label({0: "inflation"}).shares(), freq="Q")
cc = conceptual_complexity(statements, Dictionary.example("jargon"))
```

## Data, licences and privacy

- **No copyrighted text or word list is shipped.** The example corpus, `Corpus.example("fictional_mpc")`, is the
  statements and press conferences of the Bank of Meridia, a fictional central bank, 2015-2026, written for the
  plugin by `scripts/make_example_corpus.py` (a fixed seed), with known properties the tests check: a policy cycle,
  jargon planted in 2022, direct and evasive answers. `Dataset.example("fictional_mpc_macro")` is its economy,
  monthly. The two word lists (`Dictionary.example("hawkish_dovish")`, `"jargon"`) are small lists written for the
  example, as are the stop words and negators in `pymetrix_text.lang.en`.
- **Published word lists** (Loughran and McDonald's, the Harvard General Inquirer, hawkish-dovish lists) are read
  from the copy you download under its authors' terms; the file, its fingerprint and the source you state go in
  provenance.
- **People in the text.** Pseudonymise speakers and journalists before publishing anything made from transcripts.
- **English only**, with the rules in one module per language (`pymetrix_text.lang`).

## Checks

- tf-idf and cosine similarity equal scikit-learn's `TfidfVectorizer` and `cosine_similarity` to 1e-12 on the example
  corpus, and gensim's `TfidfModel` (given scikit-learn's smoothed idf) to 1e-10; a three-document example is worked by
  hand.
- Flesch-Kincaid grade and reading ease equal textstat 0.7.13's to 1e-9 with textstat's sentence rules and pyphen's
  syllables (textstat's CMU pronouncing dictionary switched off); with the plugin's sentence rules and pyphen they
  differ by less than half a grade on average; the formulas match a passage counted by hand; the syllable rules match
  a list of words counted by hand.
- Dictionary counts (prefixes, phrases, negation, overlapping entries) match counts made by hand.
- Topic models: the same seed gives identical topics twice in one process, in a second process and after a project
  is saved and reopened; on a corpus simulated from ten known topics (500 documents), scikit-learn's and tomotopy's
  topics are each within a Hellinger distance of 0.2 of the true ones and of each other, and gensim's `LdaModel`'s
  within 0.35 (matched by the Hungarian assignment); coherence equals gensim's UMass `CoherenceModel` to 1e-10.
- Conceptual complexity: the components and index on a toy corpus match values worked by hand, its jargon share
  equals `complexity`'s, and it ranks the example corpus's 2022 statements (planted jargon) first.
- The example corpus's tone, readability and similarity go through `to_series` into `Equation.fit` and
  `LocalProjection.fit`, and the whole run replays from its recorded calls, in a script and in a saved project.

The tests are in `tests/`; gensim and textstat are test dependencies only (`pip install -e
"packages/pymetrix-text[test]"`), never imported by the plugin; the test extra also installs tomotopy for the Gibbs
engine's tests.

## Not yet

Temporal orientation, embeddings, text regression and PDF reading come in later phases (the design note, section
14). Of phase 2, a replayed topic model is refitted, not compared with the topics a project saved, and conceptual
complexity has not been compared with the working paper's own numbers (none of its replication files has been
published).
