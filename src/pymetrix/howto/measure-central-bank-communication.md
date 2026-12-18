---
summary: turn a central bank's statements into series (dictionary tone, topic shares from a topic model, conceptual complexity), put them on the economy's monthly axis, and use them in a regression and a local projection.
audience: central bank and policy economists, applied macroeconomists
order: 25
plugin: pymetrix-text
---

# Measure central bank communication and use it in a regression

Take a central bank's policy statements, measure what they say, and use the measures as monthly series beside the
economy's. Tone counts hawkish and dovish words, a topic model finds what the statements talk about, and conceptual
complexity says how much jargon they use and how widely it ranges. The measures then go into an equation for the bond
yield and a local projection, with the same provenance and replay as the rest of the work. All of this is the
`pymetrix-text` plugin's, a separate install.

## Before you start

- The plugin, `pymetrix-text`: `pip install "pymetrix[text]"` (in a clone of pymetrix, `pip install -e
  packages/pymetrix-text`). Restart the app and,
  when it asks about the new plugin, choose Enable. The plugin adds the Text menu and a Text workspace.
- The texts, with a date for each. This page uses the plugin's example corpus, `fictional_mpc`: the statements and
  press conferences of the Bank of Meridia, a fictional central bank, 2015 to 2026, written for the plugin, and its
  economy, the example dataset `fictional_mpc_macro` (monthly Bank Rate, inflation, unemployment and the 10-year
  yield). With your own statements, use Text → Load corpus… on a folder of text files named by date, or a CSV file
  with a column of text and one of dates.
- A word list for tone and a jargon list by topic. The example lists are small and written for the example; for
  your own work read your copy of a published list under its own terms.

## In the app

1. Text → Load example corpus…, with Save as: corpus.
2. Text → Select documents…, with Text corpus: corpus, Conditions: kind=statement and Save as: statements.
3. Text → Tone…, with Text corpus: statements, Negation window: 3 and Save as: tone_index. The Matches tab lists
   every word that set a statement's tone; net tone is 1.00 on average for the statements that raised Bank Rate and
   -0.97 for those that cut it.
4. Text → Clean corpus…, with Text corpus: statements and Save as: clean (stop words out, numbers kept).
5. Text → Topic model…, with Text corpus: clean, Number of topics: 3 and Save as: topics. Least documents stays 2,
   Most documents (share) 0.9 and, under Advanced, Seed 20261208. The Top terms tab shows the topics: raise, output, pressures,
   ...; remain, maintain, close, ...; demand, economy, growth, ....
6. Text → Label topics…, with Topic model: topics, Names: 0=tightening; 1=steady; 2=weak demand and Save as: topics.
7. Text → Topic shares…, with Topic model: topics and Save as: topic_shares.
8. Text → Conceptual complexity…, with Text corpus: statements and Save as: conceptual. Its Graph shows the planted
   jargon of 2022.
9. File → Examples → Load example data…, with Example dataset: fictional_mpc_macro and Save as: macro.
10. Text → Text to time series…, with Text measures: tone_index, Add to dataset: macro and Save as: data. Then again
    with Text measures: topic_shares, Carry the last value ticked, Add to dataset: data, and, under Advanced, Columns:
    topic_0 and Before each series name: lda_. Save as: data.
11. Estimate → Equation…, with Formula: `d(yield_10y) ~ net + d(bank_rate)` and Save as: eq.
12. Estimate → VARs and local projections → Local projections…, with Response: yield_10y, Shock: lda_topic_0,
    Horizon: 6, Controls (lagged): bank_rate and Save as: lp.

## In code

```python
from pymetrix import Dataset, Equation, LocalProjection
from pymetrix_text import Corpus, Dictionary, TopicModel, conceptual_complexity, to_series, tone

corpus = Corpus.example("fictional_mpc")
statements = corpus.where(kind="statement")                    # 60 policy statements, 2015 to 2026
tone_index = tone(statements, Dictionary.example("hawkish_dovish"), negation=3)
clean = statements.clean()
topics = TopicModel(topics=3, seed=20261208).fit(clean.terms(min_df=2.0, max_df=0.9))
topics = topics.label({0: "tightening", 1: "steady", 2: "weak demand"})
topic_shares = topics.shares()                                 # each statement's shares of the three topics
conceptual = conceptual_complexity(statements, Dictionary.example("jargon"))
```

```python
macro = Dataset.example("fictional_mpc_macro")
data = to_series(tone_index, freq="M", onto=macro)             # net, hawkish, dovish and n_docs by month
data = to_series(topic_shares, freq="M", fill="carry", columns=("topic_0",), prefix="lda_", onto=data)
eq = Equation("d(yield_10y) ~ net + d(bank_rate)").fit(data)   # net: 0.110 (standard error 0.018), 38 months
lp = LocalProjection(response="yield_10y", shock="lda_topic_0", horizons=6, controls=("bank_rate",)).fit(data)
```

The steps record calls to the plugin's functions (`tone`, `TopicModel.fit`, `conceptual_complexity`, `to_series`),
so the script the steps write replays them, and a saved project reopens with the same topics without refitting.

## Check the result

- **Tone follows the policy cycle.** Net tone is 1.00 on average in the statements that raised Bank Rate and -0.97
  in those that cut it; the Matches tab of tone_index shows the words behind each.
- **The topics are about policy.** The tightening topic takes 0.99 of the statements that raised Bank Rate, and
  weak demand 0.93 of those that cut it; steady takes 0.54 of the statements that held it. The labels are yours: the
  model only finds words that occur together.
- **Conceptual complexity finds the planted jargon.** Its mean is 0.240 in 2022 against at most 0.038 in any other
  year, with a jargon share of 0.125 in 2022: the 2022 statements use more jargon, and spread it over more terms and
  topics.
- **The regression.** In months with a statement, the 10-year yield moves by 0.110 (standard error 0.018) for each
  unit of net tone, beside the change in Bank Rate; the example's economy was written with 0.1. The equation uses
  the 38 months whose statement has a net tone (a statement without hawkish or dovish words has none).
- **The local projection.** After a rise in the tightening topic's share, held until the next statement, the yield
  is 0.36 higher on impact and 0.96 higher six months on. That is an association in the example's data, not a causal
  effect: statements and the yield both follow the policy cycle.
- **Another package.** The tone counts can be checked by hand in the Matches tab; the plugin's tests check its tf-idf
  against scikit-learn, its topic models against tomotopy and gensim, and its coherence against gensim's.

## Pitfalls

- **Fit topics to counts after cleaning.** A topic model fitted to tf-idf weights, or to text with its stop words,
  finds topics of "the" and "will". Clean the corpus first; Topic model… counts the terms itself.
- **Topic numbers are not names.** Read the Top terms before labelling, and label again after refitting: another
  seed or number of topics numbers the topics differently. Compare two fits with `topics.match(other)`.
- **Shares add up to one.** Put at most all but one topic's share in a regression with a constant.
- **Months without a statement.** Without Carry the last value, a month with no statement is missing, so an
  equation uses only statement months; with it, a statement's measure holds until the next. Choose by what the
  measure means: a stance in force, or news on the day.
- **Your own word lists.** The example lists are toys. Published lists (Loughran and McDonald's, hawkish-dovish
  lists) are read from your copy, under their authors' terms, and named in provenance.

## See also

- The help topics *Text as data (pymetrix-text)*, *Topic models (pymetrix-text)* and *Readability and jargon
  (pymetrix-text)*, which the plugin adds.
- [Estimate an equation and test its residuals](estimate-and-test-an-equation.md): the equation's tests and standard
  errors.
- [Save, reopen and share a project, and replay its script](save-and-share-a-project.md): a corpus kept by reference
  to its files, or embedded in the project.
