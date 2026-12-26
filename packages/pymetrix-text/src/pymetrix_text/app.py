"""The text plugin in the app: its help topics, dialogs (the Text menu), the views of its objects and results, and the
Text workspace and menu; all through the extension API. The dialogs' calls are the plugin's own recorded calls
(``text:corpus.read``, ``text:tone``, ...), so their steps replay in saved scripts and projects."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

import numpy as np

from pymetrix.extension import Command, Widget, add_help_topic, command, plugin_context, register, register_view

from . import PLUGIN
from .corpus import Cleaning, Corpus
from .dictionary import Dictionary
from .results import ComplexityResult, ConceptualComplexityResult, SimilarityResult, TextMeasures, ToneResult
from .terms import DocumentTermMatrix, Terms
from .topics import FittedTopicModel, TopicComparison, TopicModel, TopicShares

if TYPE_CHECKING:
    from pymetrix.commands import Session

REFERENCES = (
    "Byrne, D., Goodhead, R., McMahon, M. and Parle, C. (2023). The central bank crystal ball: temporal information in "
    "monetary policy communication. Central Bank of Ireland Research Technical Paper 1/RT/23.",
    "Gentzkow, M., Kelly, B. and Taddy, M. (2019). Text as data. Journal of Economic Literature 57(3), 535-574.",
    "Hansen, S., McMahon, M. and Prat, A. (2018). Transparency and deliberation within the FOMC: a computational "
    "linguistics approach. Quarterly Journal of Economics 133(2), 801-870.",
)
TONE_REFERENCES = (
    "Loughran, T. and McDonald, B. (2011). When is a liability not a liability? Textual analysis, dictionaries, and "
    "10-Ks. Journal of Finance 66(1), 35-65.",
)
COMPLEXITY_REFERENCES = (
    "McMahon, M. and Naylor, M. (2023). Getting through: communicating complex central bank messages. Draft, August "
    "2023 (preliminary).",
    "Flesch, R. (1948). A new readability yardstick. Journal of Applied Psychology 32(3), 221-233.",
    "Kincaid, J. P., Fishburne, R. P., Rogers, R. L. and Chissom, B. S. (1975). Derivation of new readability formulas "
    "for Navy enlisted personnel. Research Branch Report 8-75, Naval Technical Training Command.",
)

TOPIC_REFERENCES = (
    "Blei, D. M., Ng, A. Y. and Jordan, M. I. (2003). Latent Dirichlet allocation. Journal of Machine Learning Research "
    "3, 993-1022.",
    "Griffiths, T. L. and Steyvers, M. (2004). Finding scientific topics. Proceedings of the National Academy of "
    "Sciences 101(suppl. 1), 5228-5235.",
    "Hoffman, M., Bach, F. and Blei, D. M. (2010). Online learning for latent Dirichlet allocation. Advances in Neural "
    "Information Processing Systems 23.",
    "Mimno, D., Wallach, H., Talley, E., Leenders, M. and McCallum, A. (2011). Optimizing semantic coherence in topic "
    "models. Proceedings of EMNLP 2011, 262-272.",
)

add_help_topic("text-as-data", "Text as data (pymetrix-text)", """
    Central banks are judged by what they say as much as by what they do, and economists measure that speech: how
    hawkish a statement is, how hard it is to read, how closely a governor's answers follow journalists' questions.
    The measures are built from text and then used as time series. The pymetrix-text plugin goes from a folder of
    statements to those series, with the same provenance and replay as the rest of your work. Install it with
    `pip install "pymetrix[text]"` (in a clone, `pip install -e packages/pymetrix-text`); it needs scikit-learn and
    nothing else beyond pymetrix.

    **Text in, series out.** The plugin keeps everything with words in it in its own objects: a `Corpus` (documents
    with ids, dates and metadata), a `DocumentTermMatrix`, a `Dictionary`. What leaves it is a value per document on
    a date (`tone`, `complexity`, `similarity`), which `to_series` turns into a monthly or quarterly `Dataset` for the
    core's regressions, VARs and local projections.

    **The corpus.** `Corpus.read` reads a folder of `.txt`, `.md` or `.html` files (one document each, the date in
    the file's name), or a CSV, JSON or JSON Lines file (one document per row, with columns for the text, the date,
    an id and metadata such as the speaker or the event). A document without a date is refused unless you read the
    corpus undated. `corpus.where(role="answer")` selects documents by their metadata or dates;
    `corpus.sentences()` splits each document into sentences (the plugin's own rules: abbreviations such as Mr. and
    e.g., initials, numbers such as 2.5 and list items do not end a sentence where they should not), each keyed to
    its document; `corpus.pseudonymise(fields=("speaker",))` replaces names with codes (Speaker 1, Speaker 2), in the text
    too, and keeps no key: do it before publishing anything made from press-conference transcripts.

    **Kept by reference or embedded.** A project keeps a corpus by reference: the paths of its files and the
    fingerprint of their text (SHA-256). Opening the project reads the files again; if they have changed, a
    `CorpusChanged` warning says so, and a missing file stops the step with its name. Tick *Embed corpus in project*
    (`embed=True`) to keep a copy of the files in the project instead, so that it opens anywhere. Mark internal
    drafts or minutes before release confidential: results made from them are marked too, and no text from them is
    sent to an outside assistant.

    **Cleaning keeps numbers and dates.** `corpus.clean(Cleaning(...))` sets how words become terms: lower case, the
    plugin's short list of stop words (function words; written for the plugin, not a published list), and numbers
    ("2.5", "2%") and dates (years, Q3) kept, folded to `<num>`, `<year>` and `<quarter>`, or dropped. Boilerplate
    (headers, disclaimers) is removed by regular expressions. Tone and readability read the text itself, not the
    cleaned terms.

    **Terms, tf-idf and similarity.** `corpus.terms(Terms(ngrams=(1, 2), min_df=2))` counts terms with scikit-learn's
    `CountVectorizer` on the plugin's tokens; `.tfidf()` weights them as scikit-learn's `TfidfTransformer` does
    (idf = ln((1 + n)/(1 + df)) + 1, rows of length one). `similarity(answers, questions, pair_by="event")` gives
    the cosine similarity of the tf-idf vectors of texts paired by a metadata field: all of a press conference's
    answers against all its questions, or each pair (`combine=False`). `fit_on` says which texts set the idf weights:
    both sides, one side or a reference corpus.

    **Series.** `to_series(measures, freq="M")` averages (or sums, or takes the last of) the documents in each month,
    with `n_docs` beside each measure so that months without a statement show; `fill="carry"` holds a statement's
    value until the next; `weights="words"` weights by length; `onto=data` adds the series to a monthly dataset
    you have. `Dataset.to_freq` is not the tool here: it leaves a period missing when any day in it is.

    **A whole task.** The How do I… page *Measure central bank communication and use it in a regression* goes from
    the example corpus to tone, topic shares and conceptual complexity, puts them beside the economy's monthly series
    and uses them in an equation for the bond yield and a local projection.

    **The example.** `Corpus.example("fictional_mpc")` is the statements and press conferences of the Bank of
    Meridia, a fictional central bank, 2015-2026, written for the plugin: a policy cycle (cuts, then rises), jargon
    planted in 2022, and answers that take up their question's words or do not. `Dataset.example("fictional_mpc_macro")`
    is its economy, monthly. No central bank's text and no published word list is shipped; read your own copy of a
    list under its own terms.

    **Topics and conceptual complexity.** `TopicModel(topics=8, seed=1).fit(corpus.terms(min_df=2))` fits latent
    Dirichlet allocation, and `fit.shares()` gives each document's topic shares as measures for `to_series`
    (text-topic-models). `conceptual_complexity(corpus, jargon)` adjusts the share of jargon for how it is spread over
    terms and topics (text-complexity).

    **In the app:** the Text menu: Load corpus…, Clean corpus…, Select documents…, Split into sentences…,
    Pseudonymise corpus…, Document-term matrix…, Tone…, Complexity…, Conceptual complexity…, Similarity…, Topic
    model…, Label topics…, Topic shares…, Compare numbers of topics… and Text to time series…, each a recorded step.

    **In Python:**
    ```
    from pymetrix import Dataset, Equation
    from pymetrix_text import Corpus, Dictionary, to_series, tone
    corpus = Corpus.example("fictional_mpc")
    statements = corpus.where(kind="statement")
    t = tone(statements, Dictionary.example("hawkish_dovish"), negation=3)
    data = to_series(t, freq="M", fill="carry", onto=Dataset.example("fictional_mpc_macro"))
    Equation("yield_10y ~ net + bank_rate").fit(data)
    ```

    **Checks.** The tf-idf matrix and cosine similarities equal scikit-learn's `TfidfVectorizer` and
    `cosine_similarity` to 1e-12 on the example corpus, and gensim's `TfidfModel` (with scikit-learn's smoothed idf)
    to 1e-10; a three-document example is worked by hand. The whole path from the example corpus to an equation and a
    local projection replays from its recorded calls.

    **Not yet.** Temporal orientation (the share of sentences about the future and the past), embeddings and text
    regression come in later phases (docs/design/text-plugin.md). The rules are for English only.
    """, REFERENCES, ("text-tone-and-dictionaries", "text-complexity", "text-topic-models", "local-projections",
                      "frequency-conversion"))

add_help_topic("text-tone-and-dictionaries", "Tone and dictionaries (pymetrix-text)", """
    Dictionary tone counts the words of a document that are in a word list's categories: positive and negative,
    hawkish and dovish, uncertainty. `tone(corpus, dictionary)` gives, by document, each category's matches and net
    tone, (a - b)/(a + b) for each pair of opposite categories (positive and negative, hawkish and dovish).

    **Dictionaries.** A `Dictionary` maps categories to entries: words (`growth`), prefixes (`tighten*` matches
    tighten, tightened, tightening) and phrases (`inflationary pressure*`). `Dictionary.read` reads your own copy of a
    list: a text file of one entry per line; a CSV file of entries and their categories; or a CSV file with a column
    per category (as Loughran and McDonald's master dictionary has): `categories={"positive": "Positive",
    "negative": "Negative"}` takes those columns, where a cell that is not empty or 0 means the word is in. The
    plugin ships no published list: their authors distribute them under their own terms, which you accept when you
    download one. Say where yours came from with `source=`; it goes in provenance with the file's fingerprint and the
    categories' sizes, so a result says exactly which list made it. The project keeps a copy of the file.
    `Dictionary.example("hawkish_dovish")` is a toy list written for the example corpus.

    **Matching.** Each sentence's words are matched left to right in lower case, the longest entry first, each word
    counted once: "inflationary pressures" is one match of the phrase, not one of the phrase and one of
    "inflationary". An entry in two categories counts in both. With `negation=3`, a match with "not", "no", "never",
    "neither", "nor", "without", "cannot" or a word ending in n't among the three words before it counts for the
    opposite category ("no case to ease policy" is hawkish), or not at all when its category has none. Negation is
    off by default.

    **Measures.** `measure="net"` (the default) gives net tone and each category's matches per word;
    `measure="share"` the shares alone, per word, per match (`per="matches"`) or per sentence; `measure="count"` the
    counts. Each result keeps its evidence: the Matches view lists every match with its sentence, the entry, the
    category and whether a negation swapped it, which is how you check a list on your own text.

    **In the app:** Text → Tone… (the example list, or your file).

    **In Python:**
    ```
    from pymetrix_text import Corpus, Dictionary, tone
    corpus = Corpus.example("fictional_mpc").where(kind="statement")
    hawk = Dictionary({"hawkish": ["tighten*", "inflationary pressure*"], "dovish": ["accommodat*", "ease", "easing"]})
    t = tone(corpus, hawk, negation=3)
    t.matches.head()
    ```

    **Checks.** Counts on sentences written to cover prefixes, phrases, negation and overlapping entries match counts
    made by hand.
    """, TONE_REFERENCES, ("text-as-data", "text-complexity"))

add_help_topic("text-complexity", "Readability and jargon (pymetrix-text)", """
    How hard is a statement to read? `complexity(corpus)` gives, by document, the Flesch-Kincaid grade (0.39 words
    per sentence + 11.8 syllables per word - 15.59: the years of schooling a reader needs), Flesch reading ease
    (206.835 - 1.015 words per sentence - 84.6 syllables per word: higher is easier), the words, the words per
    sentence and, with a jargon list, the share of words that are jargon.

    **The counters are settings.** Both formulas depend on how sentences, words and syllables are counted, so the
    counters are named in provenance:
    - `sentences="rules"` (the default): the plugin's sentence rules, which do not end a sentence at Mr., e.g. or an
      initial; `"textstat"`: textstat 0.7's rules, rewritten in the plugin (a sentence is a run of text ending in a
      full stop, question or exclamation mark, those of two words or fewer not counted; hyphenated words are one
      word);
    - `syllables="rules"` (the default): the plugin's English rules (vowel groups, then silent and spoken endings);
      `"pyphen"`: hyphenation points plus one, as textstat counts with pyphen (`pip install
      "pymetrix-text[readability]"`).

    Hyphenation is not pronunciation: pyphen finds no hyphenation point in "above" or "over", so it counts fewer
    syllables than a reader hears, and grades made with it are lower (by about one and a half grades on the example
    corpus). The plugin's rules count syllables as spoken, checked against a list of words counted by hand.

    **Jargon.** `complexity(corpus, jargon=Dictionary.read("jargon.csv"))` adds the share of words in the list's
    entries (a phrase counts each of its words). Bring your own list, by topic if you like (term, category);
    `Dictionary.example("jargon")` is a small one written for the example corpus, whose 2022 statements carry
    planted jargon.

    **In the app:** Text → Complexity….

    **In Python:**
    ```
    from pymetrix_text import Corpus, Dictionary, complexity
    corpus = Corpus.example("fictional_mpc").where(kind="statement")
    c = complexity(corpus, jargon=Dictionary.example("jargon"))
    c.summary()
    ```

    **Checks.** With textstat's rules and pyphen's syllables, the grade and reading ease equal textstat 0.7.13's
    to 1e-9 on the example corpus (textstat's lookup in the CMU pronouncing dictionary switched off, so that it counts
    with pyphen alone). With the plugin's sentence rules and pyphen, they differ from textstat's by less than half a
    grade on average. A passage whose sentences, words and syllables were counted by hand gives the formulas' values.

    **Conceptual complexity.** Two statements with the same share of jargon are not equally hard if one repeats a
    single term and the other uses a dozen, across monetary policy, the labour market and financial stability.
    `conceptual_complexity(corpus, jargon)` adjusts the jargon share for that. The jargon list's categories are the
    topics (a file of term and topic, each term in one topic; T is the number of topics). For a document of N words:
    - the jargon share J = jargon words / N;
    - within each topic, the concentration psi = the square root of the sum of the squared shares of its terms in the
      topic's jargon words W (1 for a single term), and the count scaled up as jargon disperses, W* = W / 2^(log10
      psi): ten times less concentrated doubles it;
    - a weight for the T_d topics covered, Phi = log10(T + v) / (log10(T + v) - log10 T_d), with v = 90 by default so
      that covering all of ten topics doubles the count;
    - the index, (sum of W*) x Phi / N, which equals J when the document uses one term of one topic.

    The components come with the index (the jargon share, the dispersed share, Phi and T_d), and the By topic view
    lists each document's topics with W, the terms used, psi and W*. The construction follows a 2023 working paper
    on communicating complex central bank messages; it is published here under a neutral name, from your own jargon
    list (the paper's list merges published glossaries, which are not ours to redistribute). On the example corpus the
    2022 statements, with their planted jargon, have the highest index.

    **In the app:** Text → Conceptual complexity….

    **In Python:**
    ```
    from pymetrix_text import Corpus, Dictionary, conceptual_complexity
    cc = conceptual_complexity(Corpus.example("fictional_mpc").where(kind="statement"), Dictionary.example("jargon"))
    cc.by_topic.head()
    ```

    **Checks.** The components and the index on a toy corpus match values worked by hand, and the index ranks the
    example corpus's 2022 statements first.
    """, COMPLEXITY_REFERENCES, ("text-as-data", "text-tone-and-dictionaries"))

add_help_topic("text-topic-models", "Topic models (pymetrix-text)", """
    What do monetary policy statements talk about, and how does the mix change over time? A topic model finds groups
    of words that occur together (topics) and gives each document a share of each topic. `TopicModel` fits latent
    Dirichlet allocation (LDA) to a document-term matrix of counts, and the shares become series for the core's
    regressions and local projections like any other measure.

    **Fitting.** `TopicModel(topics=10, seed=20261208).fit(corpus.terms(min_df=2, max_df=0.9))`. Fit to counts, not
    tf-idf weights: LDA models how often each term occurs. Leave out very rare terms (`min_df`) and those in nearly
    every document (`max_df`), which carry no topic. Two engines:
    - `engine="variational"` (the default, in the base install): scikit-learn's variational Bayes, in batch mode;
    - `engine="gibbs"`: tomotopy's collapsed Gibbs sampler (`pip install "pymetrix-text[gibbs]"`); `burn` sweeps
      are discarded before `iterations`. Without tomotopy the dialog says how to install it.

    The priors are `alpha` (on each document's shares; small values give documents few topics) and `eta` (on each
    topic's terms); left empty, the engine's defaults are used (1/K for scikit-learn, 0.1 and 0.01 for tomotopy) and
    recorded as used.

    **Reproducible by construction.** A seed is required (the dialog fills one in) and one worker is used, because a
    multithreaded fit is not repeatable bit for bit. Provenance records the engine and its version, every setting,
    the vocabulary's fingerprint and the iterations run. The fitted topics, the vocabulary and the shares are the
    result's own numbers, so a saved project opens with the same topics without refitting, even on another library
    version. A Gibbs fit can differ between machines whose processors tomotopy drives with different instruction sets
    (provenance names the set used).

    **Reading the topics.** The Top terms view lists each topic's most probable terms. A topic has no name until you
    give it one: `fit.label({0: "inflation", 3: "labour market"})` (Text → Label topics…). The Graph view is a heat
    map of mean shares by year. Coherence (UMass, as gensim computes it, over each topic's top ten terms: nearer zero
    is more coherent) and perplexity (lower fits better) are in Statistics.

    **How many topics?** The model does not choose. `TopicModel(seed=1).compare(dtm, topics=(5, 10, 15, 20))` (Text →
    Compare numbers of topics…) fits each number and reports mean coherence and perplexity on held-out documents
    (every fifth, in date order). Read it beside the top terms of two or three candidates.

    **Sentences.** Fitted to a sentence corpus (`corpus.sentences().terms(...)`, or Fit to: Sentences), each sentence
    has its shares, and `fit.shares(level="document")` averages them within each document (`weights="words"` by their
    words). `fit.transform(dtm)` gives the shares of documents not in the fit at the fitted topics: a later statement,
    or whole documents from a fit on sentences.

    **Into series.** `fit.shares()` is a measure by document (`topic_0`, `topic_1`, ...; each document's shares add up
    to one) for `to_series`. Shares add up to one, so leave one topic out of a regression with a constant.

    **In the app:** Text → Topic model…, Label topics…, Topic shares… and Compare numbers of topics….

    **In Python:**
    ```
    from pymetrix_text import Corpus, TopicModel, to_series
    corpus = Corpus.example("fictional_mpc").where(kind="statement").clean()
    fit = TopicModel(topics=4, seed=20261208).fit(corpus.terms(min_df=2, max_df=0.9))
    fit.top_terms(8)
    monthly = to_series(fit.shares(), freq="Q")
    ```

    **Checks.** The same seed gives the same topics twice in one process and in two processes, and a saved project
    reopens with identical shares. On a corpus simulated from an LDA with ten known topics (500 documents), each engine
    recovers every topic (matched by the Hungarian assignment on the Hellinger distance), and scikit-learn's, tomotopy's
    and gensim's topics agree with each other. Coherence equals gensim's `CoherenceModel(coherence="u_mass")`.
    """, TOPIC_REFERENCES, ("text-as-data", "text-complexity"))


# -- the dialogs -------------------------------------------------------------------------------------------------------------

_CORPUS_FILES = "Corpora (*.csv *.tsv *.json *.jsonl *.txt *.md *.html);;All files (*)"
_LISTS = "Word lists (*.csv *.tsv *.txt);;All files (*)"


def _pairs(text: str) -> dict[str, Any]:
    """``"role=answer; speaker=Governor, Deputy"`` as ``{"role": "answer", "speaker": ["Governor", "Deputy"]}``."""
    from pymetrix.errors import SpecificationError

    out: dict[str, Any] = {}
    for part in (p for p in re.split(r"[;\n]", text or "") if p.strip()):
        key, eq, value = (x.strip() for x in part.partition("="))
        if not eq or not re.fullmatch(r"[A-Za-z_]\w*", key) or not value:
            raise SpecificationError(f"write each condition as field=value (or field=a, b), not {part.strip()!r}")
        values = [v.strip() for v in value.split(",") if v.strip()]
        out[key] = values[0] if len(values) == 1 else values
    return out


def _mapping(text: str) -> dict[str, str]:
    """``"positive=Positive, negative=Negative"`` as a mapping."""
    from pymetrix.errors import SpecificationError

    out = {}
    for part in (p for p in re.split(r"[,;\n]", text or "") if p.strip()):
        key, eq, value = (x.strip() for x in part.partition("="))
        if not eq or not key or not value:
            raise SpecificationError(f"write each category as name=column (or name=value), not {part.strip()!r}")
        out[key] = value
    return out


def _words(text: str) -> tuple[str, ...]:
    return tuple(w.strip() for w in re.split(r"[,\n]", text or "") if w.strip())


def _problem(check: Any) -> list[str]:
    from pymetrix.errors import SpecificationError

    try:
        check()
    except SpecificationError as exc:
        return [str(exc)]
    return []


def _missing(session: Session, *names: str) -> list[str]:
    return [f"no object named {n!r}" for n in names if n and n not in session.objects]


def _dictionary_call(source: str, path: str, categories: str, origin: str, example: str) -> Any:
    from pymetrix.extension import make_call

    if source.startswith("Example"):
        return make_call("text:dictionary.example", name=example)
    return make_call("text:dictionary.read", path=path.strip(), categories=_mapping(categories) or None,
                     source=origin.strip())


with plugin_context(PLUGIN):  # the module is imported under it already (register()); stated for the reader
    @command(menu="Text/Load corpus...", id="text:load_corpus")
    @dataclass(frozen=True)
    class LoadCorpus(Command):
        """Read a corpus: documents with dates and metadata, from a folder of text files or a table of documents.

        A folder of .txt, .md or .html files gives one document per file, dated by the date (YYYY-MM-DD) in its name.
        A CSV, JSON or JSON Lines file gives one document per row: name its text, date and id columns; the other
        columns are kept as metadata (the speaker, the event, the role). The project keeps the corpus by reference to
        its files, with their fingerprint, so that opening it says if they have changed, or, with Embed corpus in
        project, a copy of them.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("text-as-data",)
        example: ClassVar[str] = """
            from pymetrix_text import Corpus

            corpus = Corpus.example("fictional_mpc")   # or Corpus.read("statements.csv", text="text", date="date", id="id")
            corpus.summary()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "the documents, words, dates, metadata fields, how the project keeps it and its fingerprint"),
            ("Documents", "each document's id, date, metadata, words and the start of its text"),
        )

        source: Annotated[str, Widget("file", source=_CORPUS_FILES,
                                      help="a CSV, JSON or JSON Lines file of documents, or a folder of text files "
                                           "(type the folder's path)")]
        text: Annotated[str, Widget("text", label="Text column", help="the column of the documents' text (a table)")] = "text"
        date: Annotated[str, Widget("text", label="Date column",
                                    help="the column of dates (a table); for a folder, 'date' takes YYYY-MM-DD from "
                                         "each file's name and 'filename:%Y%m%d' another format")] = "date"
        id: Annotated[str, Widget("text", label="Identifier column", help="the column of document ids (empty: row numbers)")] = ""
        meta: Annotated[str, Widget("text", label="Metadata columns", advanced=True,
                                    help="columns to keep as metadata, separated by commas (empty: all the others)")] = ""
        date_format: Annotated[str, Widget("text", advanced=True, label="Format of the dates",
                                           help="how the dates are written, e.g. %d/%m/%Y (empty: YYYY-MM-DD)")] = ""
        undated: Annotated[bool, Widget("checkbox", advanced=True, label="Documents without dates",
                                        help="read documents without dates (their measures cannot become series)")] = False
        embed: Annotated[bool, Widget("checkbox", label="Embed corpus in project",
                                      help="keep a copy of the files in the project, so it opens without them (by "
                                           "default the project keeps their paths and fingerprint)")] = False
        confidential: Annotated[bool, Widget("checkbox", advanced=True, label="Confidential text",
                                             help="internal text: results made from it are marked confidential and none "
                                                  "of it is sent to an outside assistant")] = False
        fingerprint: Annotated[str, Widget("hidden", help="the files' fingerprint when the step first ran (set then, so "
                                                          "opening the project says if they have changed)")] = ""
        files: Annotated[tuple[str, ...], Widget("hidden", help="the files read from a folder (set when the step first "
                                                                "runs, so an embedded corpus opens without the folder)")] = ()
        name: str = "corpus"

        def as_recorded(self) -> LoadCorpus:
            """The step as recorded: with the files' fingerprint (and, embedded, the folder's files), fixed when it
            first runs."""
            from .corpus import source_files, source_fingerprint

            if self.fingerprint or not self.source.strip():
                return self
            try:
                files = self.files
                folder = Path(self.source.strip())
                if folder.is_dir() and not files:
                    files = tuple(p.name for p in source_files(str(folder)))
                return replace(self, fingerprint=source_fingerprint(self.source.strip(), files),
                               files=files if self.embed else self.files)
            except Exception:  # noqa: BLE001 - a source that cannot be read: the step says why when it runs
                return self

        def validate(self, session: Session) -> list[str]:
            if not self.source.strip():
                return ["choose a file of documents, or type a folder's path"]
            if self.undated and self.date.strip() not in ("", "date"):
                return ["a corpus is either dated (a date column) or undated, not both"]
            return []

        def to_call(self) -> Any:
            from pymetrix.extension import make_call

            meta = _words(self.meta)
            return make_call("text:corpus.read", output=self.name, recorded_by=self.command_id, source=self.source.strip(),
                             text=self.text.strip() or "text", date=None if self.undated else (self.date.strip() or "date"),
                             id=self.id.strip(), meta=meta or None, date_format=self.date_format.strip(),
                             files=tuple(self.files), embed=bool(self.embed), fingerprint=self.fingerprint,
                             confidential=bool(self.confidential), name=self.name)

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Text/Load example corpus...", id="text:load_example_corpus")
    @dataclass(frozen=True)
    class LoadExampleCorpus(Command):
        """Load the plugin's example corpus: the Bank of Meridia, a fictional central bank, written for the plugin.

        Sixty policy statements (2015-2026) and twenty press conferences, each an opening statement and three
        questions with their answers. Its metadata: the event (a meeting), kind, role, speaker, outlet, the decision
        and Bank Rate after it, and each answer's style (direct or evasive). Its economy is the example dataset
        fictional_mpc_macro.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("text-as-data",)
        example: ClassVar[str] = """
            from pymetrix_text import Corpus

            Corpus.example("fictional_mpc").where(kind="statement").summary()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "the documents, words, dates and metadata fields"),)

        example_name: Annotated[Literal["fictional_mpc"], Widget("choice", label="Example",
                                                                 help="fictional_mpc: a fictional central bank's "
                                                                      "statements and press conferences")] = "fictional_mpc"
        name: str = "corpus"

        def to_call(self) -> Any:
            from pymetrix.extension import make_call

            return make_call("text:corpus.example", output=self.name, recorded_by=self.command_id, name=self.example_name)

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Text/Clean corpus...", id="text:clean_corpus")
    @dataclass(frozen=True)
    class CleanCorpus(Command):
        """Set how a corpus's words become terms: case, stop words, numbers, dates and boilerplate.

        Numbers ("2.5", "2%") and dates (years, Q3) are kept by default, because dictionaries and the measures of time
        need them; fold them to placeholders (<num>, <year>, <quarter>) or drop them. The basic stop words are the
        plugin's own short list of function words. Boilerplate patterns (regular expressions, one a line) are taken out
        of the text itself. Tone and readability read the text, not the terms.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("text-as-data",)
        example: ClassVar[str] = """
            from pymetrix_text import Cleaning, Corpus

            corpus = Corpus.example("fictional_mpc").clean(Cleaning(numbers="placeholder", dates="placeholder"))
            corpus.tokens(corpus[0])[:12]
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (("Summary", "the corpus, with the cleaning it now has"),)

        corpus: Annotated[str, Widget("object", source="Corpus", label="Text corpus", help="the corpus to clean")] = "corpus"
        lowercase: Annotated[bool, Widget("checkbox", label="Lower case", help="fold every word to lower case")] = True
        numbers: Annotated[Literal["keep", "placeholder", "drop"],
                           Widget("choice", label="Numbers in the text", help="keep numbers as written, fold them to <num>, or drop them")] = "keep"
        dates: Annotated[Literal["keep", "placeholder", "drop"],
                         Widget("choice", label="Years and quarters", help="keep years and quarters as written, fold them to <year> and <quarter>, "
                                               "or drop them")] = "keep"
        stopwords: Annotated[Literal["basic", "none"],
                             Widget("choice", label="Stop words",
                                    help="basic: the plugin's short list of function words; none: keep every word")] = "basic"
        extra_stopwords: Annotated[str, Widget("text", label="More stop words",
                                               help="other words to leave out, separated by commas")] = ""
        min_length: Annotated[int, Widget("number", min=1, max=20, label="Shortest word",
                                          help="words shorter than this many characters are left out")] = 2
        strip_boilerplate: Annotated[str, Widget("multiline", advanced=True, label="Boilerplate",
                                                 help="regular expressions, one a line, whose matches are taken out of "
                                                      "the text (headers, disclaimers)")] = ""
        name: str = "corpus"

        def _cleaning(self) -> Cleaning:
            return Cleaning(lowercase=bool(self.lowercase), numbers=self.numbers, dates=self.dates,
                            stopwords=self.stopwords, extra_stopwords=_words(self.extra_stopwords),
                            min_length=int(self.min_length),
                            strip_boilerplate=tuple(p for p in self.strip_boilerplate.splitlines() if p.strip()))

        def validate(self, session: Session) -> list[str]:
            return _missing(session, self.corpus) + _problem(self._cleaning)

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            from dataclasses import asdict

            settings = {k: v for k, v in asdict(self._cleaning()).items() if v != getattr(Cleaning(), k)}
            return make_call("text:corpus.clean", Ref(self.corpus), output=self.name, recorded_by=self.command_id,
                             **settings)

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Text/Select documents...", id="text:select_documents")
    @dataclass(frozen=True)
    class SelectDocuments(Command):
        """Select documents by their metadata and dates: the answers at press conferences, one speaker, a period.

        Write conditions as field=value, separated by semicolons; field=a, b takes either value.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("text-as-data",)
        example: ClassVar[str] = """
            from pymetrix_text import Corpus

            answers = Corpus.example("fictional_mpc").where(role="answer", start="2020-01-01")
            len(answers)
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (("Summary", "the documents selected"),)

        corpus: Annotated[str, Widget("object", source="Corpus", label="Text corpus", help="the corpus to select from")] = "corpus"
        conditions: Annotated[str, Widget("text", help="field=value; field=a, b (e.g. role=answer; speaker=Governor)")] = ""
        start: Annotated[str, Widget("text", help="the first date, YYYY-MM-DD (empty: from the first)")] = ""
        end: Annotated[str, Widget("text", help="the last date, YYYY-MM-DD (empty: to the last)")] = ""
        name: str = "selected"

        def validate(self, session: Session) -> list[str]:
            problems = _missing(session, self.corpus) + _problem(lambda: _pairs(self.conditions))
            if not (self.conditions.strip() or self.start.strip() or self.end.strip()):
                problems.append("give a condition or a date")
            return problems

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            return make_call("text:corpus.where", Ref(self.corpus), output=self.name, recorded_by=self.command_id,
                             start=self.start.strip() or None, end=self.end.strip() or None, **_pairs(self.conditions))

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Text/Split into sentences...", id="text:split_sentences")
    @dataclass(frozen=True)
    class SplitSentences(Command):
        """Split a corpus into sentences: each sentence a document, keyed to its document, date and metadata.

        The plugin's own sentence rules: a full stop, question or exclamation mark followed by a capital, a digit or
        the end ends a sentence, except after an abbreviation (Mr., e.g., U.S. before a word that does not start a
        sentence) or an initial; a blank line and each item of a list end one too.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("text-as-data",)
        example: ClassVar[str] = """
            from pymetrix_text import Corpus

            sentences = Corpus.example("fictional_mpc").sentences()
            sentences[0].meta["document"], sentences[0].text
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (("Summary", "the sentences and their words"),)

        corpus: Annotated[str, Widget("object", source="Corpus", label="Text corpus", help="the corpus to split")] = "corpus"
        name: str = "sentences"

        def validate(self, session: Session) -> list[str]:
            return _missing(session, self.corpus)

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            return make_call("text:corpus.sentences", Ref(self.corpus), output=self.name, recorded_by=self.command_id)

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Text/Pseudonymise corpus...", id="text:pseudonymise_corpus")
    @dataclass(frozen=True)
    class PseudonymiseCorpus(Command):
        """Replace the names in a corpus's metadata fields with codes, in the text too, keeping no key.

        Press-conference transcripts name journalists and their outlets. Each value of the fields chosen (the speaker,
        the outlet) becomes a code, Speaker 1, Speaker 2, ... in the order the values first appear, and, with Also in
        the text, each whole-word mention of it in the documents becomes the same code. No table of names and codes is
        kept, in the corpus or its provenance, so the names cannot be recovered from what is made from it: do this
        before publishing anything made from transcripts.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("text-as-data",)
        example: ClassVar[str] = """
            from pymetrix_text import Corpus

            corpus = Corpus.example("fictional_mpc").pseudonymise(fields=("speaker", "outlet"))
            sorted({d.meta["speaker"] for d in corpus})[:3]
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "the corpus, its names replaced by codes"),
            ("Documents", "each document's metadata and text, with the codes"))

        corpus: Annotated[str, Widget("object", source="Corpus", label="Text corpus", help="the corpus whose names to replace")] = "corpus"
        fields: Annotated[str, Widget("text", label="Fields that hold names",
                                      help="the metadata fields that hold names, separated by commas")] = "speaker"
        in_text: Annotated[bool, Widget("checkbox", label="Also in the text",
                                        help="replace each whole-word mention of a name in the documents too")] = True
        label: Annotated[str, Widget("text", advanced=True, label="Code word",
                                     help="the codes' word, e.g. Person (empty: each field's name)")] = ""
        name: str = "corpus"

        def validate(self, session: Session) -> list[str]:
            if not _words(self.fields):
                return [*_missing(session, self.corpus), "name at least one metadata field (speaker, outlet)"]
            return _missing(session, self.corpus)

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            return make_call("text:corpus.pseudonymise", Ref(self.corpus), output=self.name, recorded_by=self.command_id,
                             fields=_words(self.fields), in_text=bool(self.in_text), label=self.label.strip())

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Text/Document-term matrix...", id="text:document_terms")
    @dataclass(frozen=True)
    class TextDocumentTerms(Command):
        """Count a corpus's terms: words or runs of words, with cut-offs, as counts or tf-idf weights.

        Terms are the corpus's words after its cleaning. A term in fewer documents than the minimum, or in a larger
        share of them than the maximum, is left out. Tf-idf multiplies each count by ln((1 + n) / (1 + df)) + 1 and
        scales each document to length one, as scikit-learn's TfidfTransformer does.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("text-as-data",)
        example: ClassVar[str] = """
            from pymetrix_text import Cleaning, Corpus, Terms

            dtm = Corpus.example("fictional_mpc").clean(Cleaning()).terms(Terms(ngrams=(1, 2), min_df=2)).tfidf()
            dtm.top_terms(10)
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "the documents, terms, weighting and how sparse the matrix is"),
            ("Top terms", "the terms with the largest total count or weight"),
        )

        corpus: Annotated[str, Widget("object", source="Corpus", label="Text corpus", help="the corpus whose terms to count")] = "corpus"
        shortest: Annotated[int, Widget("number", min=1, max=5, label="Shortest n-gram",
                                        help="1: single words")] = 1
        longest: Annotated[int, Widget("number", min=1, max=5, label="Longest n-gram",
                                       help="2: words and pairs of words")] = 1
        min_df: Annotated[float, Widget("number", min=0.0, max=1000.0, step=1.0, label="Least documents",
                                        help="leave out terms in fewer documents than this (below 1: a share)")] = 1.0
        max_df: Annotated[float, Widget("number", min=0.01, max=1.0, step=0.05, label="Most documents (share)",
                                        help="leave out terms in a larger share of documents than this")] = 1.0
        max_terms: Annotated[int, Widget("number", min=0, max=1000000, advanced=True, label="Most terms",
                                         help="keep only this many of the most frequent terms (0: all)")] = 0
        tfidf: Annotated[bool, Widget("checkbox", label="Tf-idf", help="weight the counts by tf-idf")] = True
        norm: Annotated[Literal["l2", "l1", "none"],
                        Widget("choice", advanced=True, show_if=("tfidf", (True,)),
                               help="scale each document's weights to length one (l2), a sum of one (l1), or not")] = "l2"
        smooth: Annotated[bool, Widget("checkbox", advanced=True, show_if=("tfidf", (True,)),
                                       help="idf = ln((1 + n) / (1 + df)) + 1 (without: ln(n / df) + 1)")] = True
        sublinear: Annotated[bool, Widget("checkbox", advanced=True, label="Logarithmic term counts", show_if=("tfidf", (True,)),
                                          help="count 1 + ln(count) rather than the count")] = False
        name: str = "dtm"

        def _terms(self) -> Terms:
            return Terms(ngrams=(int(self.shortest), int(self.longest)), min_df=float(self.min_df),
                         max_df=float(self.max_df), max_terms=int(self.max_terms))

        def validate(self, session: Session) -> list[str]:
            return _missing(session, self.corpus) + _problem(self._terms)

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            from dataclasses import asdict

            settings = {k: v for k, v in asdict(self._terms()).items() if v != getattr(Terms(), k)}
            counts = make_call("text:corpus.terms", Ref(self.corpus), **settings,
                               **({} if self.tfidf else {"output": self.name, "recorded_by": self.command_id}))
            if not self.tfidf:
                return counts
            return make_call("text:document_term_matrix.tfidf", counts, output=self.name, recorded_by=self.command_id,
                             norm=self.norm, smooth=bool(self.smooth), sublinear=bool(self.sublinear))

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Text/Tone...", id="text:tone")
    @dataclass(frozen=True)
    class TextTone(Command):
        """Measure tone with a dictionary: each category's matches and net tone, by document.

        Use the example list of hawkish and dovish words, or your own copy of a word list (a text file of entries, a
        CSV file of entries and categories, or one with a column per category). Entries are words, prefixes
        (tighten*) and phrases; each sentence's words are matched, the longest entry first. With negation, a negator
        among the words before a match swaps it to the opposite category. The Matches view shows every match.
        """

        dialog_title: ClassVar[str] = "Dictionary tone"

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("text-tone-and-dictionaries",)
        example: ClassVar[str] = """
            from pymetrix_text import Corpus, Dictionary, tone

            t = tone(Corpus.example("fictional_mpc").where(kind="statement"), Dictionary.example("hawkish_dovish"),
                     negation=3)
            t.summary()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "net tone and each category's share: mean, lowest, highest"),
            ("Graph", "net tone over time, with the documents per period"),
            ("Matches", "every match: the sentence, the words, the entry, its category and any negation"),
        )

        corpus: Annotated[str, Widget("object", source="Corpus", label="Text corpus", help="the corpus to measure")] = "corpus"
        dictionary: Annotated[Literal["Example: hawkish and dovish", "A file"],
                              Widget("choice", label="Word list",
                                     help="the toy hawkish-dovish list written for the example corpus, or your own file")] = \
            "Example: hawkish and dovish"
        path: Annotated[str, Widget("file", source=_LISTS, label="Word list file", show_if=("dictionary", ("A file",)),
                                    help="your copy of a word list (.txt or .csv)")] = ""
        categories: Annotated[str, Widget("text", label="Categories to read", show_if=("dictionary", ("A file",)),
                                          help="the categories to take, as name=column (or name=value), e.g. "
                                               "positive=Positive, negative=Negative (empty: all)")] = ""
        list_source: Annotated[str, Widget("text", advanced=True, label="Where the list came from",
                                           show_if=("dictionary", ("A file",)),
                                           help="its authors and terms, kept in provenance")] = ""
        measure: Annotated[Literal["net", "share", "count"],
                           Widget("choice", label="Tone measure", help="net tone and shares, shares alone, or counts of matches")] = "net"
        per: Annotated[Literal["words", "matches", "sentences"],
                       Widget("choice", label="Shares per", help="what the shares are of")] = "words"
        negation: Annotated[int, Widget("number", min=0, max=10, label="Negation window",
                                        help="words before a match searched for a negator that swaps it (0: off)")] = 0
        name: str = "tone_index"

        def validate(self, session: Session) -> list[str]:
            problems = _missing(session, self.corpus) + _problem(lambda: _mapping(self.categories))
            if self.dictionary == "A file" and not self.path.strip():
                problems.append("choose the word list's file")
            return problems

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            words = _dictionary_call(self.dictionary, self.path, self.categories, self.list_source, "hawkish_dovish")
            return make_call("text:tone", output=self.name, recorded_by=self.command_id, corpus=Ref(self.corpus),
                             dictionary=words, measure=self.measure, per=self.per, negation=int(self.negation),
                             name=self.name)

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Text/Complexity...", id="text:complexity")
    @dataclass(frozen=True)
    class TextComplexity(Command):
        """Measure readability and jargon: Flesch-Kincaid grade, reading ease, words per sentence, jargon share.

        Both readability formulas depend on how sentences and syllables are counted: the plugin's rules by default;
        textstat 0.7's sentence rules and pyphen's syllables to compare with textstat. With a jargon list (the example
        list, or your own file of terms and topics), the share of words that are jargon is added.
        """

        dialog_title: ClassVar[str] = "Readability and jargon"

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("text-complexity",)
        example: ClassVar[str] = """
            from pymetrix_text import Corpus, Dictionary, complexity

            c = complexity(Corpus.example("fictional_mpc").where(kind="statement"), jargon=Dictionary.example("jargon"))
            c.summary()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "each measure's mean, lowest and highest"),
            ("Graph", "the grade over time, with the documents per period"),
        )

        corpus: Annotated[str, Widget("object", source="Corpus", label="Text corpus", help="the corpus to measure")] = "corpus"
        flesch_kincaid: Annotated[bool, Widget("checkbox", label="Flesch-Kincaid grade",
                                               help="0.39 words per sentence + 11.8 syllables per word - 15.59")] = True
        reading_ease: Annotated[bool, Widget("checkbox", label="Flesch reading ease",
                                             help="206.835 - 1.015 words per sentence - 84.6 syllables per word")] = True
        words_per_sentence: Annotated[bool, Widget("checkbox", label="Mean words per sentence",
                                                   help="the mean sentence length")] = True
        syllables_per_word: Annotated[bool, Widget("checkbox", label="Mean syllables per word",
                                                   help="the mean word length in syllables")] = False
        jargon: Annotated[Literal["None", "Example jargon list", "A file"],
                          Widget("choice", label="Jargon list",
                                 help="no jargon share, the small list written for the example, or your own file")] = "None"
        jargon_path: Annotated[str, Widget("file", source=_LISTS, label="Jargon file", show_if=("jargon", ("A file",)),
                                           help="your jargon list: a .txt file of terms, or a CSV file of terms and topics")] = ""
        syllables: Annotated[Literal["rules", "pyphen"],
                             Widget("choice", advanced=True, label="Syllable counter", help="the plugin's English rules, or pyphen's hyphenation "
                                                                  "points plus one (the readability extra)")] = "rules"
        sentences: Annotated[Literal["rules", "textstat"],
                             Widget("choice", advanced=True, label="Sentence counter", help="the plugin's sentence rules, or textstat 0.7's (to "
                                                                  "compare with textstat)")] = "rules"
        name: str = "readability"

        def _measures(self) -> tuple[str, ...]:
            chosen = [m for m in ("flesch_kincaid", "reading_ease", "words_per_sentence", "syllables_per_word")
                      if getattr(self, m)]
            return (*chosen[:2], "words", *chosen[2:], *(("jargon_share",) if self.jargon != "None" else ()))

        def validate(self, session: Session) -> list[str]:
            problems = _missing(session, self.corpus)
            if self.jargon == "A file" and not self.jargon_path.strip():
                problems.append("choose the jargon list's file")
            return problems

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            jargon = None if self.jargon == "None" else _dictionary_call(
                "Example" if self.jargon.startswith("Example") else "A file", self.jargon_path, "", "", "jargon")
            return make_call("text:complexity", output=self.name, recorded_by=self.command_id, corpus=Ref(self.corpus),
                             measures=self._measures(), jargon=jargon, syllables=self.syllables,
                             sentences=self.sentences, name=self.name)

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Text/Similarity...", id="text:similarity")
    @dataclass(frozen=True)
    class TextSimilarity(Command):
        """Compare paired texts: the cosine similarity of their tf-idf vectors, pair by pair.

        Choose the two sides (two corpora, or one corpus and a condition for each side, such as role=answer and
        role=question) and the metadata field that pairs them (the event: a press conference). The documents on each
        side that share a value are taken together as one text, or compared one by one. The idf weights come from both
        sides' texts, or from one side.
        """

        dialog_title: ClassVar[str] = "Text similarity"

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("text-as-data",)
        example: ClassVar[str] = """
            from pymetrix_text import Corpus, similarity

            corpus = Corpus.example("fictional_mpc")
            s = similarity(corpus.where(role="answer"), corpus.where(role="question"), pair_by="event")
            s.summary()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "the pairs and their similarity: mean, lowest, highest"),
            ("Table", "each pair: its key, date, both sides' documents and words, and the similarity"),
        )

        left: Annotated[str, Widget("object", source="Corpus", label="First side", help="the corpus of the first texts")] = "corpus"
        left_conditions: Annotated[str, Widget("text", label="First side's documents",
                                               help="field=value conditions (e.g. role=answer; empty: all)")] = "role=answer"
        right: Annotated[str, Widget("object", source="Corpus", label="Second side",
                                     help="the corpus of the second texts")] = "corpus"
        right_conditions: Annotated[str, Widget("text", label="Second side's documents",
                                                help="field=value conditions (e.g. role=question; empty: all)")] = "role=question"
        pair_by: Annotated[str, Widget("text", label="Pair the texts by", help="the metadata field that pairs texts (or date)")] = "event"
        combine: Annotated[bool, Widget("checkbox", label="Combine each side",
                                        help="take each side's documents with the same key together as one text")] = True
        weighting: Annotated[Literal["tfidf", "counts"], Widget("choice", label="Term weights", help="tf-idf weights or plain counts")] = "tfidf"
        fit_on: Annotated[Literal["both", "left", "right"],
                          Widget("choice", label="Weights fitted on", help="the texts that set the vocabulary and idf weights")] = "both"
        longest: Annotated[int, Widget("number", min=1, max=5, advanced=True, label="Longest n-gram",
                                       help="1: single words; 2: words and pairs")] = 1
        name: str = "qa_similarity"

        def validate(self, session: Session) -> list[str]:
            return (_missing(session, self.left, self.right) + _problem(lambda: _pairs(self.left_conditions))
                    + _problem(lambda: _pairs(self.right_conditions)) + ([] if self.pair_by.strip() else ["name the field that pairs texts"]))

        def _side(self, corpus: str, conditions: str) -> Any:
            from pymetrix.extension import Ref, make_call

            where = _pairs(conditions)
            return make_call("text:corpus.where", Ref(corpus), **where) if where else Ref(corpus)

        def to_call(self) -> Any:
            from pymetrix.extension import make_call

            terms = {"ngrams": (1, int(self.longest))} if int(self.longest) != 1 else None
            return make_call("text:similarity", output=self.name, recorded_by=self.command_id,
                             left=self._side(self.left, self.left_conditions),
                             right=self._side(self.right, self.right_conditions), pair_by=self.pair_by.strip(),
                             weighting=self.weighting, fit_on=self.fit_on, terms=terms, combine=bool(self.combine),
                             name=self.name)

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Text/Text to time series...", id="text:to_series")
    @dataclass(frozen=True)
    class TextToSeries(Command):
        """Turn measures by document into regular time series, with the number of documents in each period.

        Each period's documents are averaged (or summed, or the last taken); a period with none is missing, or holds
        the last value (a statement's stance in force until the next). The result is an ordinary dataset for the
        core's regressions, VARs and local projections, or the series are added to a dataset of the same frequency.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("text-as-data",)
        example: ClassVar[str] = """
            from pymetrix import Dataset
            from pymetrix_text import Corpus, Dictionary, to_series, tone

            t = tone(Corpus.example("fictional_mpc").where(kind="statement"), Dictionary.example("hawkish_dovish"))
            data = to_series(t, freq="M", fill="carry", onto=Dataset.example("fictional_mpc_macro"))
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Data", "the measures by period, with n_docs, the documents in each"),)

        measures: Annotated[str, Widget("object", source="TextMeasures", label="Text measures",
                                        help="tone, complexity or similarity by document")] = "tone_index"
        freq: Annotated[Literal["Monthly", "Quarterly", "Annual", "Weekly", "Daily"],
                        Widget("choice", label="Frequency", help="the periods of the series")] = "Monthly"
        how: Annotated[Literal["mean", "sum", "last", "first", "max", "min", "median"],
                       Widget("choice", label="Aggregation", help="what each period takes of its documents")] = "mean"
        weight_by_words: Annotated[bool, Widget("checkbox", label="Weight each document by its words", show_if=("how", ("mean",)),
                                                help="a mean weighted by each document's words")] = False
        carry: Annotated[bool, Widget("checkbox", label="Carry the last value",
                                      help="a period with no document holds the last value, rather than missing")] = False
        onto: Annotated[str, Widget("object", source="Dataset", label="Add to dataset",
                                    help="a dataset of the same frequency to add the series to (empty: a new one)")] = ""
        columns: Annotated[str, Widget("text", advanced=True, help="the measures to take, by name, separated by commas "
                                                                   "(empty: all)")] = ""
        prefix: Annotated[str, Widget("text", advanced=True, label="Before each series name", help="written before each series' name")] = ""
        name: str = "text_series"

        def validate(self, session: Session) -> list[str]:
            return _missing(session, self.measures, self.onto)

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            freq = {"Monthly": "M", "Quarterly": "Q", "Annual": "Y", "Weekly": "W", "Daily": "D"}[self.freq]
            return make_call("text:to_series", output=self.name, recorded_by=self.command_id, measures=Ref(self.measures),
                             freq=freq, how=self.how, weights="words" if self.weight_by_words and self.how == "mean" else "",
                             fill="carry" if self.carry else "none", onto=Ref(self.onto) if self.onto else None,
                             columns=_words(self.columns), prefix=self.prefix.strip())

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Text/Conceptual complexity...", id="text:conceptual_complexity")
    @dataclass(frozen=True)
    class TextConceptualComplexity(Command):
        """Measure conceptual complexity: the share of jargon, scaled up as it spreads over terms and topics.

        The jargon list's categories are the topics, each term in one (the example list written for the plugin, or
        your file of term and topic). Within a topic, jargon spread over many terms counts for more than one term
        repeated; a document covering many topics is weighted up. The components come with the index, and the By
        topic view shows each document's topics.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("text-complexity",)
        example: ClassVar[str] = """
            from pymetrix_text import Corpus, Dictionary, conceptual_complexity

            cc = conceptual_complexity(Corpus.example("fictional_mpc").where(kind="statement"), Dictionary.example("jargon"))
            cc.summary()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "the index and its components: mean, lowest, highest"),
            ("Graph", "the index over time, with the documents per period"),
            ("By topic", "each document's jargon by topic: words, terms used, concentration and the adjusted count"),
        )

        corpus: Annotated[str, Widget("object", source="Corpus", label="Text corpus", help="the corpus to measure")] = "corpus"
        jargon: Annotated[Literal["Example jargon list", "A file"],
                          Widget("choice", label="Jargon list",
                                 help="the small list written for the example, or your own file of terms and topics")] = \
            "Example jargon list"
        jargon_path: Annotated[str, Widget("file", source=_LISTS, label="Jargon file", show_if=("jargon", ("A file",)),
                                           help="your jargon list: a CSV file of terms and their topics")] = ""
        coverage_v: Annotated[float, Widget("number", min=0.0, max=10000.0, step=10.0, label="Coverage constant",
                                            help="in log10(T + v) / (log10(T + v) - log10 T_d); 90 doubles the count "
                                                 "of a document covering all of ten topics")] = 90.0
        n_topics: Annotated[int, Widget("number", min=0, max=1000, advanced=True, label="Number of topics (T)",
                                        help="0: the jargon list's categories")] = 0
        count: Annotated[Literal["words", "terms"],
                         Widget("choice", advanced=True, label="Count jargon by",
                                help="words: a phrase counts each of its words (as the jargon share); terms: each use "
                                     "of an entry counts one")] = "words"
        name: str = "conceptual"

        def validate(self, session: Session) -> list[str]:
            problems = _missing(session, self.corpus)
            if self.jargon == "A file" and not self.jargon_path.strip():
                problems.append("choose the jargon list's file")
            return problems

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            jargon = _dictionary_call("Example" if self.jargon.startswith("Example") else "A file", self.jargon_path, "",
                                      "", "jargon")
            return make_call("text:conceptual_complexity", output=self.name, recorded_by=self.command_id,
                             corpus=Ref(self.corpus), jargon=jargon, coverage_v=float(self.coverage_v),
                             topics=int(self.n_topics), count=self.count, name=self.name)

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Text/Topic model...", id="text:topic_model")
    @dataclass(frozen=True)
    class TextTopicModel(Command):
        """Fit a topic model (LDA): groups of words that occur together, and each document's share of each.

        The corpus's terms are counted (words after its cleaning, with the cut-offs given), and latent Dirichlet
        allocation is fitted to the counts: scikit-learn's variational Bayes, or tomotopy's collapsed Gibbs sampler
        (the gibbs extra). The seed is recorded, so the fit repeats exactly. Fit to sentences to average their shares
        within each document afterwards.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("text-topic-models",)
        example: ClassVar[str] = """
            from pymetrix_text import Corpus, TopicModel

            corpus = Corpus.example("fictional_mpc").where(kind="statement").clean()
            fit = TopicModel(topics=4, seed=20261208).fit(corpus.terms(min_df=2, max_df=0.9))
            fit.top_terms(8)
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "each topic's mean share, coherence and top terms, with the engine and its settings"),
            ("Top terms", "each topic's most probable terms"),
            ("Graph", "a heat map of the mean topic shares by year"),
            ("Statistics", "topics, documents, terms, iterations, perplexity and mean coherence"),
        )

        corpus: Annotated[str, Widget("object", source="Corpus", label="Text corpus",
                                      help="the corpus (clean it first: stop words out)")] = "corpus"
        level: Annotated[Literal["Documents", "Sentences"],
                         Widget("choice", label="Fit to", help="the documents, or each document's sentences")] = "Documents"
        n_topics: Annotated[int, Widget("number", min=2, max=500, label="Number of topics", help="K, the topics to find")] = 10
        engine: Annotated[Literal["variational", "gibbs"],
                          Widget("choice", label="Engine",
                                 help="variational: scikit-learn's variational Bayes; gibbs: tomotopy's collapsed Gibbs "
                                      "sampler (pip install \"pymetrix-text[gibbs]\")")] = "variational"
        seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, label="Seed",
                                    help="the fit depends on it; recorded, so the fit repeats exactly")] = 20261208
        iterations: Annotated[int, Widget("number", min=1, max=100000, label="Iterations",
                                          help="passes over the documents (Gibbs: sampling sweeps after the burn-in)")] = 200
        burn: Annotated[int, Widget("number", min=0, max=100000, advanced=True, label="Burn-in",
                                       show_if=("engine", ("gibbs",)), help="Gibbs sweeps discarded first")] = 0
        alpha: Annotated[float, Widget("number", min=0.0, max=100.0, step=0.01, advanced=True, label="Prior on shares (alpha)",
                                       help="0: the engine's default (1/K for variational, 0.1 for Gibbs)")] = 0.0
        eta: Annotated[float, Widget("number", min=0.0, max=100.0, step=0.01, advanced=True, label="Prior on terms (eta)",
                                     help="0: the engine's default (1/K for variational, 0.01 for Gibbs)")] = 0.0
        min_df: Annotated[float, Widget("number", min=0.0, max=1000.0, step=1.0, label="Least documents",
                                        help="leave out terms in fewer documents than this (below 1: a share)")] = 2.0
        max_df: Annotated[float, Widget("number", min=0.01, max=1.0, step=0.05, label="Most documents (share)",
                                        help="leave out terms in a larger share of documents than this")] = 0.9
        longest: Annotated[int, Widget("number", min=1, max=3, advanced=True, label="Longest n-gram",
                                       help="1: single words; 2: words and pairs")] = 1
        name: str = "topics"

        def _model(self) -> TopicModel:
            return TopicModel(topics=int(self.n_topics), engine=self.engine, alpha=float(self.alpha) or None,
                              eta=float(self.eta) or None, iterations=int(self.iterations),
                              burn=int(self.burn) if self.engine == "gibbs" else 0, seed=int(self.seed))

        def _terms(self) -> Terms:
            return Terms(ngrams=(1, int(self.longest)), min_df=float(self.min_df), max_df=float(self.max_df))

        def validate(self, session: Session) -> list[str]:
            return _missing(session, self.corpus) + _problem(self._model) + _problem(self._terms) + _engine_problem(self.engine)

        def to_call(self) -> Any:
            from pymetrix.extension import make_call

            return make_call("text:topic_model.fit", self._model(), output=self.name, recorded_by=self.command_id,
                             dtm=_counts_call(self.corpus, self.level, self._terms()))

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Text/Label topics...", id="text:label_topics")
    @dataclass(frozen=True)
    class TextLabelTopics(Command):
        """Name a topic model's topics, from what their top terms say: 0=inflation; 3=labour market.

        Topics are numbered from 0, as the Top terms view shows them. The names go into the views, the shares'
        descriptions and provenance; the model's numbers do not change.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("text-topic-models",)
        example: ClassVar[str] = """
            from pymetrix_text import Corpus, TopicModel

            corpus = Corpus.example("fictional_mpc").where(kind="statement").clean()
            fit = TopicModel(topics=4, seed=1).fit(corpus.terms(min_df=2)).label({0: "inflation", 3: "decisions"})
            fit.top_terms(5)
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (("Summary", "the topics with their names"),)

        model: Annotated[str, Widget("object", source="FittedTopicModel", label="Topic model",
                                     help="the fitted topic model")] = "topics"
        labels: Annotated[str, Widget("text", label="Names", help="number=name, separated by semicolons (e.g. "
                                                                  "0=inflation; 3=labour market)")] = ""
        name: str = "topics"

        def validate(self, session: Session) -> list[str]:
            problems = _missing(session, self.model) + _problem(lambda: _labels(self.labels))
            return problems + ([] if self.labels.strip() else ["give at least one name: number=name"])

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            return make_call("text:fitted_topic_model.label", Ref(self.model), output=self.name,
                             recorded_by=self.command_id, labels=_labels(self.labels))

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Text/Topic shares...", id="text:topic_shares")
    @dataclass(frozen=True)
    class TextTopicShares(Command):
        """Take a topic model's shares as measures by document, for Text to time series.

        Each document's shares of the topics add up to one. From a model fitted to sentences, the shares are by
        sentence, or by document: the mean of its sentences' shares, each alike or weighted by its words.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("text-topic-models",)
        example: ClassVar[str] = """
            from pymetrix_text import Corpus, TopicModel, to_series

            corpus = Corpus.example("fictional_mpc").where(kind="statement").clean()
            shares = TopicModel(topics=4, seed=1).fit(corpus.terms(min_df=2)).shares()
            to_series(shares, freq="Q")
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "each topic's share: mean, lowest, highest"),
            ("Graph", "a heat map of the mean shares by year"),
            ("Table", "each document's shares, date and words"),
        )

        model: Annotated[str, Widget("object", source="FittedTopicModel", label="Topic model",
                                     help="the fitted topic model")] = "topics"
        level: Annotated[Literal["Documents", "Sentences"],
                         Widget("choice", label="Shares by", help="by document, or by sentence (a model fitted to "
                                                                  "sentences)")] = "Documents"
        weight_by_words: Annotated[bool, Widget("checkbox", label="Weight sentences by their words",
                                                show_if=("level", ("Documents",)),
                                                help="a document's share is its sentences' mean, weighted by words")] = False
        name: str = "topic_shares"

        def validate(self, session: Session) -> list[str]:
            return _missing(session, self.model)

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            level = "sentence" if self.level == "Sentences" else "document"
            return make_call("text:fitted_topic_model.shares", Ref(self.model), output=self.name,
                             recorded_by=self.command_id, level=level,
                             weights="words" if self.weight_by_words and level == "document" else "")

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Text/Compare numbers of topics...", id="text:compare_topics")
    @dataclass(frozen=True)
    class TextCompareTopics(Command):
        """Compare topic models with several numbers of topics: coherence and held-out perplexity.

        Each number of topics is fitted to all the documents (for coherence) and to all but every fifth (for
        perplexity on those held out). A helper to choose the number, not a choice: read it beside the top terms.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("text-topic-models",)
        example: ClassVar[str] = """
            from pymetrix_text import Corpus, TopicModel

            corpus = Corpus.example("fictional_mpc").where(kind="statement").clean()
            TopicModel(seed=1).compare(corpus.terms(min_df=2), topics=(2, 4, 6, 8)).summary()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "by number of topics: mean coherence, perplexity and held-out perplexity"),
            ("Graph", "coherence and perplexity against the number of topics"),
        )

        corpus: Annotated[str, Widget("object", source="Corpus", label="Text corpus", help="the corpus")] = "corpus"
        level: Annotated[Literal["Documents", "Sentences"],
                         Widget("choice", label="Fit to", help="the documents, or each document's sentences")] = "Documents"
        numbers: Annotated[str, Widget("text", label="Numbers of topics", help="separated by commas")] = "5, 10, 15, 20"
        engine: Annotated[Literal["variational", "gibbs"],
                          Widget("choice", label="Engine", help="variational (scikit-learn) or gibbs (tomotopy)")] = "variational"
        seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, label="Seed", help="recorded, so the fits repeat")] = 20261208
        iterations: Annotated[int, Widget("number", min=1, max=100000, label="Iterations", help="passes over the documents")] = 200
        holdout_every: Annotated[int, Widget("number", min=2, max=100, advanced=True, label="Hold out every",
                                             help="every n-th document, in date order, is held out")] = 5
        min_df: Annotated[float, Widget("number", min=0.0, max=1000.0, step=1.0, label="Least documents",
                                        help="leave out terms in fewer documents than this (below 1: a share)")] = 2.0
        max_df: Annotated[float, Widget("number", min=0.01, max=1.0, step=0.05, label="Most documents (share)",
                                        help="leave out terms in a larger share of documents than this")] = 0.9
        name: str = "topic_comparison"

        def _numbers(self) -> tuple[int, ...]:
            from pymetrix.errors import SpecificationError

            try:
                values = tuple(int(w) for w in _words(self.numbers))
            except ValueError:
                raise SpecificationError(f"numbers of topics are whole numbers separated by commas, not {self.numbers!r}") from None
            if not values or min(values) < 2:
                raise SpecificationError("give numbers of topics, each 2 or more")
            return values

        def validate(self, session: Session) -> list[str]:
            return _missing(session, self.corpus) + _problem(self._numbers) + _engine_problem(self.engine)

        def to_call(self) -> Any:
            from pymetrix.extension import make_call

            model = TopicModel(engine=self.engine, iterations=int(self.iterations), seed=int(self.seed))
            terms = Terms(min_df=float(self.min_df), max_df=float(self.max_df))
            return make_call("text:topic_model.compare", model, output=self.name, recorded_by=self.command_id,
                             dtm=_counts_call(self.corpus, self.level, terms), topics=self._numbers(),
                             holdout_every=int(self.holdout_every))

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()


def _labels(text: str) -> dict[int, str]:
    """``"0=inflation; 3=labour market"`` as ``{0: "inflation", 3: "labour market"}``."""
    from pymetrix.errors import SpecificationError

    out: dict[int, str] = {}
    for part in (p for p in re.split(r"[;\n]", text or "") if p.strip()):
        key, eq, value = (x.strip() for x in part.partition("="))
        if not eq or not key.isdigit() or not value:
            raise SpecificationError(f"write each name as number=name (0=inflation), not {part.strip()!r}")
        out[int(key)] = value
    return out


def _counts_call(corpus: str, level: str, terms: Terms) -> Any:
    """The call counting a corpus's terms (of its sentences, for ``level="Sentences"``), the settings that differ from
    the defaults given."""
    from dataclasses import asdict

    from pymetrix.extension import Ref, make_call

    source = make_call("text:corpus.sentences", Ref(corpus)) if level == "Sentences" else Ref(corpus)
    settings = {k: v for k, v in asdict(terms).items() if v != getattr(Terms(), k)}
    return make_call("text:corpus.terms", source, **settings)


def _engine_problem(engine: str) -> list[str]:
    if engine != "gibbs":
        return []
    import importlib.util

    if importlib.util.find_spec("tomotopy") is None:
        return ['the Gibbs engine needs tomotopy: pip install "pymetrix-text[gibbs]" (in a clone, pip install -e '
                '"packages/pymetrix-text[gibbs]"), or choose the variational engine']
    return []


DIALOGS = ["LoadCorpus", "LoadExampleCorpus", "CleanCorpus", "SelectDocuments", "SplitSentences", "PseudonymiseCorpus", None,
           "TextDocumentTerms", "TextTone", "TextComplexity", "TextConceptualComplexity", "TextSimilarity", None,
           "TextTopicModel", "TextLabelTopics", "TextTopicShares", "TextCompareTopics", None, "TextToSeries"]


# -- views ---------------------------------------------------------------------------------------------------------------------

def _provenance_view(obj: Any) -> list[Any]:
    prov = getattr(obj, "provenance", None)
    return [("Provenance", prov.table())] if prov is not None else []


def _graphs(title: str, make: Any) -> list[Any]:
    from pymetrix.extension import figure_views

    return [(title, f) for _, f in figure_views(make)]


def _corpus_views(obj: Corpus) -> list[Any]:
    from pymetrix.extension import frame_table

    return [("Summary", obj.summary()), ("Documents", obj.documents_table()),
            ("By year", frame_table(obj.by_year(), "Documents and words by year")), *_provenance_view(obj)]


def _dtm_views(obj: DocumentTermMatrix) -> list[Any]:
    from pymetrix.extension import frame_table

    out = [("Summary", obj.summary()), ("Top terms", obj.top_terms_table())]
    if any(d is not None for d in obj.dates):
        by_year = obj.top_terms(10, by="year").set_index(["group", "rank"])
        out.append(("Top terms by year", frame_table(by_year, "The 10 terms with the largest total in each year")))
    return [*out, *_provenance_view(obj)]


def _dictionary_views(obj: Dictionary) -> list[Any]:
    return [("Summary", obj.summary()), ("Entries", obj.entries_table()), *_provenance_view(obj)]


def _measure_views(obj: TextMeasures) -> list[Any]:
    out: list[Any] = [("Summary", obj.summary()), *_graphs("Graph", obj.plot), ("Table", obj.table())]
    if isinstance(obj, ToneResult):
        out.append(("Matches", obj.matches_table()))
    if isinstance(obj, ConceptualComplexityResult):
        out.append(("By topic", obj.by_topic_table()))
    return [*out, *_provenance_view(obj)]


def _topic_model_views(obj: FittedTopicModel) -> list[Any]:
    from pymetrix.extension import frame_table

    out: list[Any] = [("Summary", obj.summary()), ("Top terms", obj.top_terms_table())]
    if any(d is not None for d in obj.dates):
        out += _graphs("Graph", obj.plot)
    stats = obj.statistics().set_index("statistic")
    coherence = obj.coherence().to_frame()
    coherence["mean share"] = np.nanmean(obj.doc_topic, axis=0)
    out += [("Statistics", frame_table(stats, "The fit's diagnostics")),
            ("Coherence", frame_table(coherence, "Each topic's UMass coherence (top 10 terms) and mean share"))]
    return [*out, *_provenance_view(obj)]


def _topic_settings_views(obj: TopicModel) -> list[Any]:
    """A topic model's settings, before it is fitted (registered so that scripts import the class too)."""
    return [("Summary", obj.summary())]


def _comparison_views(obj: TopicComparison) -> list[Any]:
    return [("Summary", obj.summary()), *_graphs("Graph", obj.plot), *_provenance_view(obj)]


register_view(Corpus, _corpus_views, plugin=PLUGIN)
register_view(DocumentTermMatrix, _dtm_views, plugin=PLUGIN)
register_view(Dictionary, _dictionary_views, plugin=PLUGIN)
for _cls in (ToneResult, ComplexityResult, ConceptualComplexityResult, SimilarityResult, TopicShares):
    register_view(_cls, _measure_views, plugin=PLUGIN)
register_view(FittedTopicModel, _topic_model_views, plugin=PLUGIN)
register_view(TopicComparison, _comparison_views, plugin=PLUGIN)
register_view(TopicModel, _topic_settings_views, plugin=PLUGIN)


def _workspace_and_menu() -> None:
    from pymetrix.extension import MenuLayout, Workspace

    register("workspaces", Workspace("text", "Text", ("Text",), ("Objects", "History", "Problems"),
                                     tuple(d for d in DIALOGS if d), "corpora, tone, readability, similarity, topics "
                                                                     "and their series"),
             name="text", plugin=PLUGIN)
    register("menus", MenuLayout("Text", list(DIALOGS)), name="text", plugin=PLUGIN)


_workspace_and_menu()
