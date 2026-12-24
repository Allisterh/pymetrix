"""Haldane and McMahon (2018): the code shared by the notebook (haldane_mcmahon_2018.ipynb) and the test.

The Bank of England's pages and survey file are not kept in the repository (the Bank's terms are not an open
licence): ``fetch()`` downloads them into ~/.cache/pymetrix/replications/haldane_mcmahon/, and everything else reads
them from there.

- ``texts()``: the two documents the paper scores, as the Bank's site serves them now: the November 2017 Monetary
  Policy Summary and the new layered content (the Inflation Report's "Visual summary"). The text is each page's
  visible paragraphs (``<p>`` elements without a class, in the page's main content, outside hidden blocks), which
  leaves out headings, figures, chart captions, the quotation and the site's navigation.
- ``readability()``: the Flesch-Kincaid grade of each, by pymetrix-text's ``complexity`` with its own counters and
  with textstat's sentence rules and pyphen's syllables.
- ``survey()`` and ``table1()``: the Inflation Attitudes Survey's individual responses, and the four regressions of
  the paper's Table 1 that the published data allow, under the assumptions set out in ``survey``.
"""

from __future__ import annotations

import datetime
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path.home() / ".cache" / "pymetrix" / "replications" / "haldane_mcmahon"  # gallery.CACHE / "haldane_mcmahon"
BOE = "https://www.bankofengland.co.uk"
SOURCES = {
    "mps_november_2017.html": f"{BOE}/monetary-policy-summary-and-minutes/2017/november-2017",
    "visual_summary_november_2017.html": f"{BOE}/inflation-report/2017/november-2017-visual-summary",
    "ias_individual_responses.xlsx": f"{BOE}/-/media/boe/files/inflation-attitudes-survey/individual-responses.xlsx",
}
DOCUMENTS = {"layered content": "visual_summary_november_2017.html",
             "Monetary Policy Summary": "mps_november_2017.html"}


def fetch(folder: Path = FOLDER) -> Path:
    """Download the Bank's two pages and the survey file into ``folder`` (once)."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        target = folder / name
        if not target.is_file():
            request = urllib.request.Request(url, headers={"User-Agent": "pymetrix replication gallery"})
            with urllib.request.urlopen(request, timeout=300) as response:
                target.write_bytes(response.read())
    return folder


def available(folder: Path = FOLDER) -> bool:
    return all((folder / name).is_file() for name in SOURCES)


# -- the texts ------------------------------------------------------------------------------------------------------

class _Paragraphs(HTMLParser):
    """The text of the ``<p>`` elements without attributes inside ``<main>``, outside elements hidden by
    ``display:none``, leaving out those whose whole text is a link (the site's navigation)."""

    VOID = {"br", "img", "hr", "input", "meta", "link", "source", "wbr", "area", "base", "col", "embed", "param", "track"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, bool]] = []  # (tag, hidden)
        self.paragraphs: list[str] = []
        self.current: list[str] | None = None
        self.unlinked = False  # the current paragraph has text outside a link
        self.in_main = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.VOID:
            return
        attrs = dict(attrs)
        hidden = (self.stack[-1][1] if self.stack else False) or "display:none" in (attrs.get("style") or "").replace(" ", "")
        self.stack.append((tag, hidden))
        if tag == "main":
            self.in_main += 1
        if tag == "p" and not attrs and self.in_main and not hidden:
            self.current = []
            self.unlinked = False

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        while self.stack:
            open_tag, _ = self.stack.pop()
            if open_tag == "main":
                self.in_main -= 1
            if open_tag == "p" and self.current is not None:
                text = " ".join("".join(self.current).split())
                if text and self.unlinked:
                    self.paragraphs.append(text)
                self.current = None
            if open_tag == tag:
                break

    def handle_data(self, data):
        if self.current is not None:
            self.current.append(data)
            if data.strip() and not any(tag == "a" for tag, _ in self.stack):
                self.unlinked = True


def paragraphs(html: str) -> list[str]:
    parser = _Paragraphs()
    parser.feed(html)
    return parser.paragraphs


def texts(folder: Path = FOLDER) -> dict[str, list[str]]:
    """Each document's visible paragraphs."""
    return {name: paragraphs((folder / file).read_text(encoding="utf-8")) for name, file in DOCUMENTS.items()}


def readability(folder: Path = FOLDER) -> pd.DataFrame:
    """Flesch-Kincaid grade, words, sentences and syllables of each document, by both sets of counters."""
    from pymetrix_text import Corpus, Document, complexity

    corpus = Corpus(tuple(Document(name, datetime.date(2017, 11, 2), "\n\n".join(paras))
                          for name, paras in texts(folder).items()))
    frames = {}
    for label, settings in {"pymetrix-text's counters": {}, "textstat's sentences, pyphen's syllables":
                            {"syllables": "pyphen", "sentences": "textstat"}}.items():
        frame = complexity(corpus, **settings).frame
        frame.index = list(DOCUMENTS)
        frames[label] = frame[["flesch_kincaid", "words", "sentences", "syllables"]]
    return pd.concat(frames, axis=1)


# -- the survey -----------------------------------------------------------------------------------------------------

DEMOGRAPHICS = ("sex", "age", "income", "class", "work", "tenure", "educ", "sreg")


def survey(folder: Path = FOLDER) -> pd.DataFrame:
    """The February rounds of 2001-2017 (the knowledge questions are asked only then), with the paper's variables as
    this replication builds them. The paper does not give its rules; these are assumptions:

    - ``knowledge`` (0 to 6), from the three questions on the institutions: who the group that sets interest rates is
      (q11: the Monetary Policy Committee 2, the Bank of England 1), who sets the rates (q12: the Bank of England 2),
      and what the MPC is (q13: an independent body partly appointed by the government 2, completely independent 1);
      any other answer, "don't know" included, 0;
    - ``satisfaction``: q14 turned round, 5 very satisfied to 1 very dissatisfied, "don't know" missing;
    - ``dev1``, ``dev2``, ``dev5``: the distance of expected inflation one, two and five years ahead from the 2%
      target, the Bank's bucket midpoints on its wider scale (``E1y_all``, ``E2y_all``, ``E5y_all``; "no idea"
      missing);
    - the demographic controls as categories, with a missing income or education a category of its own.
    """
    parquet = folder / "ias_individual_responses.parquet"
    if not parquet.is_file():  # reading the 50 MB workbook takes minutes: keep a copy of its data sheet
        pd.read_excel(folder / "ias_individual_responses.xlsx", sheet_name="Dataset").to_parquet(parquet)
    data = pd.read_parquet(parquet)
    data["year"] = data["yyyyqq"].astype(str).str[:4].astype(int)
    data = data[(data["year"] <= 2017) & data["q11"].notna()].copy()
    data["knowledge"] = (data["q11"].map({1: 2, 2: 1}).fillna(0) + data["q12"].map({3: 2}).fillna(0)
                         + data["q13"].map({3: 2, 4: 1}).fillna(0))
    data["satisfaction"] = np.where(data["q14"].between(1, 5), 6 - data["q14"], np.nan)
    for h in (1, 2, 5):
        e = data[f"E{h}y_all"]
        data[f"dev{h}"] = np.where(e < 99, (e - 2).abs(), np.nan)
    for name in ("income", "educ"):
        data[name] = data[name].fillna(-1)
    keep = ["id", "year", "knowledge", "satisfaction", "dev1", "dev2", "dev5", *DEMOGRAPHICS]
    return data[keep].reset_index(drop=True)


COLUMNS = {"(1)": ("dev1", ["knowledge", "satisfaction"]), "(2)": ("dev2", ["knowledge", "satisfaction"]),
           "(3)": ("dev5", ["knowledge", "satisfaction"]), "(4)": ("satisfaction", ["knowledge"])}


def table1(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Columns (1) to (4) of Table 1 by pymetrix's least squares with White (HC1) standard errors: the regressors,
    the demographic categories and year effects (as dummies, the first category of each left out), on the rows
    complete in the column's variables. Column (5), credibility in 2017, needs a question the published file does
    not have."""
    from pymetrix import OLS, Dataset, Equation

    out = {}
    for column, (y, regressors) in COLUMNS.items():
        rows = frame.dropna(subset=[y, *regressors])
        dummies = pd.get_dummies(rows[[*DEMOGRAPHICS, "year"]].astype(int).astype(str), drop_first=True, dtype=float)
        dummies = dummies.loc[:, dummies.std() > 0]
        dummies.columns = [f"d_{c}".replace("-", "m") for c in dummies.columns]
        data = Dataset.from_frame(pd.concat([rows[["id", y, *regressors]], dummies], axis=1), entity="id")
        fit = Equation(f"{y} ~ {' + '.join([*regressors, *dummies.columns])}").fit(data, method=OLS(cov="white"))
        params = dict(zip(fit.params.names, fit.params.values))
        out[column] = {**{r: float(params[r]) for r in regressors}, "constant": float(params["const"]),
                       "observations": int(fit.stats["nobs"]), "r_squared": float(fit.stats["r2"])}
    return out
