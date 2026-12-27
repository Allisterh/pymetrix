"""Hansen, McMahon and Prat (2018): the code shared by the notebook (hansen_mcmahon_prat_2018.ipynb), the script that
makes the bundled counts (data/make_hansen_mcmahon_prat_counts.py) and the test.

The paper asks whether FOMC members spoke differently once they knew, from October 1993, that their meetings'
transcripts would be published. Its difference regressions (Tables V(a) and VI(a)) take four counts for each member
in each meeting's two policy rounds: the words they spoke, their statements (turns), questions and numbers. These are
rebuilt here from the Federal Reserve's transcripts; the paper's own counts were never released.

- ``fetch()``: the 71 meeting transcripts of 1989-1997 from federalreserve.gov (about 280 MB of PDF) and two monthly
  series from FRED (the economic policy uncertainty index and the NBER recession indicator), into
  ~/.cache/pymetrix/replications/hansen_mcmahon_prat/.
- ``turns()``: each transcript's text (poppler's ``pdftotext``, which must be installed) split into speaker turns.
- ``sections()``: each turn labelled FOMC1 (the economic round: from the staff's economic presentation to the
  Bluebook's), FOMC2 (the policy round: from the last Bluebook presentation to the reading of the short-run
  directive) or other. The rules are set out in ``_bounds``.
- ``counts()``: the four counts for the 19 members who served in October 1993, at the meetings they attended as
  members, November 1989 to November 1997, with the controls.
- ``table()``: the paper's DIFF regression, one per count and round: member fixed effects, D(Trans), D(Recession),
  the EPU index, D(2 day) and the number of members holding PhDs, with Driscoll and Kraay's standard errors over 8
  meetings (pymetrix's FixedEffects).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import pandas as pd

FOLDER = Path.home() / ".cache" / "pymetrix" / "replications" / "hansen_mcmahon_prat"  # gallery.CACHE / ...
FED = "https://www.federalreserve.gov/monetarypolicy/files/FOMC{}meeting.pdf"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
SERIES = ("USEPUINDXM", "USREC")  # Baker, Bloom and Davis's EPU index; the NBER recession indicator
MEETINGS = (
    "19890208 19890328 19890516 19890706 19890822 19891003 19891114 19891219 19900207 19900327 19900515 19900703 "
    "19900821 19901002 19901113 19901218 19910206 19910326 19910514 19910703 19910820 19911001 19911105 19911217 "
    "19920205 19920331 19920519 19920701 19920818 19921006 19921117 19921222 19930203 19930323 19930518 19930707 "
    "19930817 19930921 19931116 19931221 19940204 19940322 19940517 19940706 19940816 19940927 19941115 19941220 "
    "19950201 19950328 19950523 19950706 19950822 19950926 19951115 19951219 19960131 19960326 19960521 19960703 "
    "19960820 19960924 19961113 19961217 19970205 19970325 19970702 19970819 19970930 19971112 19971216").split()
# the members at the meetings either side of October 1993 (the paper's core sample; its Table C.1 marks them)
CORE = ("GREENSPAN", "ANGELL", "KELLEY", "LAWARE", "LINDSEY", "MULLINS", "PHILLIPS", "MCDONOUGH", "BOEHNE", "BROADDUS",
        "FORRESTAL", "HOENIG", "JORDAN", "KEEHN", "MCTEER", "MELZER", "PARRY", "STERN", "SYRON")
WINDOW = ("19891101", "19971130")  # four years either side of November 1993
TRANSPARENT_FROM = "19931116"  # the first meeting after members learned the transcripts would be released
MEASURES = ("Words", "Statements", "Questions", "Numbers")
CONTROLS = ("Recession", "EPU", "TwoDay", "PhDs")
# The governors and Reserve Bank presidents at the meetings of the window, and whether each holds a doctorate (any
# field: Ferguson's is in economics after a law degree, Seger's and Phillips's in finance), as the biographies on
# Federal Reserve History (www.federalreservehistory.org/people/<name>) give them, read in December 2026. That site has
# no page for Roger Guffey (Kansas City, to 1991): he is counted without one, an assumption (``table`` can be run with
# him counted either way, by changing this entry). Honorary doctorates do not count.
PHD = {
    "GREENSPAN": True, "JOHNSON": True, "ANGELL": True, "KELLEY": False, "LAWARE": False, "SEGER": True,
    "MULLINS": True, "PHILLIPS": True, "LINDSEY": True, "BLINDER": True, "YELLEN": True, "RIVLIN": True, "MEYER": True,
    "FERGUSON": True, "GRAMLICH": True, "CORRIGAN": True, "MCDONOUGH": False, "BOEHNE": True, "KEEHN": False,
    "BLACK": True, "FORRESTAL": False, "HOSKINS": True, "JORDAN": True, "MELZER": False, "STERN": True,
    "GUFFEY": False, "HOENIG": True, "BOYKIN": False, "MCTEER": True, "PARRY": True, "SYRON": True, "MINEHAN": False,
    "BROADDUS": True, "MOSKOW": True, "GUYNN": False,
}


def fetch(folder: Path = FOLDER, pause: float = 1.0) -> Path:
    """Download the transcripts and the two FRED series into ``folder`` (each once), ``pause`` seconds apart."""
    (folder / "transcripts").mkdir(parents=True, exist_ok=True)
    targets = [(FED.format(m), folder / "transcripts" / f"FOMC{m}meeting.pdf") for m in MEETINGS]
    targets += [(FRED.format(s), folder / f"{s}.csv") for s in SERIES]
    for url, target in targets:
        if target.is_file():
            continue
        # FRED closes the connection on a User-Agent of its own (December 2026) but serves urllib's default one
        headers = {} if url.startswith("https://fred.") else {"User-Agent": "pymetrix replication gallery"}
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=300) as response:
            data = response.read()
        target.with_suffix(".part").write_bytes(data)
        target.with_suffix(".part").replace(target)
        time.sleep(pause)
    return folder


def available(folder: Path = FOLDER) -> bool:
    return all((folder / "transcripts" / f"FOMC{m}meeting.pdf").is_file() for m in MEETINGS) and all(
        (folder / f"{s}.csv").is_file() for s in SERIES)


def text(meeting: str, folder: Path = FOLDER) -> str:
    """A transcript's text, by poppler's pdftotext (kept beside the PDFs once made)."""
    out = folder / "text" / f"FOMC{meeting}meeting.txt"
    if not out.is_file():
        if shutil.which("pdftotext") is None:
            raise RuntimeError("pdftotext (poppler-utils) is needed to read the transcripts")
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["pdftotext", str(folder / "transcripts" / f"FOMC{meeting}meeting.pdf"), str(out)],
                       check=True, capture_output=True)
    return out.read_text(encoding="utf-8", errors="replace")


# -- speaker turns ---------------------------------------------------------------------------------------------------

_SPEAKER = re.compile(r"^(VICE CHAIRMAN|CHAIRMAN|MR\.|MS\.|MRS\.|MISS|MESSRS\.)\s+"
                      r"((?:[A-Z]\. )?[A-Z][A-Z'\-]+(?:,? (?:and|&) [A-Z]+|, [A-Z]+)*)\.\s*(.*)$")
_UNKNOWN = re.compile(r"^(SPEAKER\(\?\)|SEVERAL|PARTICIPANT\(\?\))\.\s*(.*)$")
# a turn that starts inside a line, as an interruption does ("...not sure-MR. KOHN. In terms of...")
_INLINE = re.compile(r"(?<=[^A-Za-z(])\s*(?=(?:VICE CHAIRMAN|CHAIRMAN|MR\.|MS\.|MRS\.) (?:[A-Z]\. )?[A-Z][A-Z'\-]+\.\s)")
_PAGE = re.compile(r"^(\d{1,2}/\d{1,2}(?:-\d{1,2})?/\d{2}|-\s*\d+\s*-?|\d+)$")  # running heads and page numbers


def _speaker(role: str, name: str, meeting: str) -> str:
    if role == "MESSRS.":
        return "STAFF_GROUP"
    # David Lindsey (staff) is "MR. LINDSEY" until Governor Lawrence Lindsey joins in November 1991, then "MR. D. LINDSEY"
    if name == "D. LINDSEY" or (name == "LINDSEY" and meeting < "19911217"):
        return "D_LINDSEY"
    return name.split(". ", 1)[1] if ". " in name else name


def turns(folder: Path = FOLDER) -> pd.DataFrame:
    """One row per speaker turn: meeting, order, speaker (surname in capitals) and text, from the line
    "Transcript of ..." on. A speaker's name inside a line (an interruption) starts a turn too; words broken across
    lines are joined."""
    rows = []
    for meeting in MEETINGS:
        lines = [part for line in text(meeting, folder).replace("\f", "\n").splitlines() for part in _INLINE.split(line)]
        start = next((i for i, line in enumerate(lines) if line.strip().startswith("Transcript of")), 0)
        found: list[dict] = []
        for raw in lines[start:]:
            line = raw.strip()
            if not line or _PAGE.match(line):
                continue
            m = _SPEAKER.match(line)
            u = None if m else _UNKNOWN.match(line)
            if m:
                found.append({"speaker": _speaker(m.group(1), m.group(2), meeting), "text": [m.group(3)]})
            elif u:
                found.append({"speaker": "UNKNOWN", "text": [u.group(2)]})
            elif found:
                found[-1]["text"].append(line)
        for k, turn in enumerate(found):
            joined = re.sub(r"(\w)- (\w)", r"\1\2", " ".join(turn["text"]))
            rows.append({"meeting": meeting, "order": k, "speaker": turn["speaker"], "text": joined})
    out = pd.DataFrame(rows)
    out["words"] = out.text.str.split().str.len()
    return out


# -- the two policy rounds -------------------------------------------------------------------------------------------

_ECON = {"PRELL", "STOCKTON", "SLIFMAN", "STAFF_GROUP"}  # the economic outlook (Greenbook) presenters
_BLUE = {"KOHN", "D_LINDSEY", "MADIGAN"}  # the policy alternatives (Bluebook) presenters
_SHORT_RUN = ("immediate future", "reserve positions", "contemplated reserve conditions")
_AGENDA = r"next item|on (?:the|our|today's) agenda|we now move|let us move on|let's move on|move on now"


def _vote(text: str) -> bool:
    return ("In furtherance" in text or any(s in text for s in _SHORT_RUN) or text.count("Yes") >= 4
            or text.lower().count("president") + text.lower().count("governor") >= 4)


def _bounds(d: pd.DataFrame) -> tuple[int, int, int, int]:
    """(start1, end1, start2, end2), turn positions in one meeting: FOMC1 is [start1, end1), FOMC2 [start2, end2).

    A staff presentation is a turn by one of its presenters that is marked "[Statement--see Appendix.]" (the
    transcripts before 1997 move presentations to an appendix; the marker can slip into the next turn), that runs to
    800 words or more (later ones are printed in full), or that opens "Thank you, Mr. Chairman".

    - end2: the Secretary's (Bernard's) last reading of the short-run directive; failing that, his last vote.
    - start2: the last Bluebook presentation before it.
    - start1: the first economic presentation after the last ratification of the Desk's operations before start2
      (the chart show of two-day meetings comes after the Desk); moved back up to two turns to take in the
      international presentation given with it.
    - end1: the first Bluebook presentation after start1 (in February and July, the one on the year's ranges), or
      earlier, the Chairman's turn to another agenda item once at least eight members have spoken at length.
    """
    d = d.reset_index(drop=True)
    marker = d.text.str.contains("ppendix")
    marked = marker | marker.shift(1, fill_value=False)
    presents = marked | (d.words >= 800) | d.text.str.strip().str.startswith("Thank you, Mr. Chairman")
    blue = (d.speaker.isin(_BLUE) & presents) | (marker & d.text.str.contains("Kohn|Lindsey"))
    econ = ((d.speaker.isin(_ECON) & presents) | d.text.str.contains("Statements--see Appendix")
            | (d.text.str.count("ppendix") >= 2))
    secretary = d.index[d.speaker == "BERNARD"]
    reading = [i for i in secretary if any(s in d.text[i] for s in _SHORT_RUN) and "In furtherance" not in d.text[i]]
    end2 = (reading or [i for i in secretary if _vote(d.text[i])])[-1]
    start2 = max(i for i in d.index[blue] if i < end2)
    ratified = [i for i in d.index if i < start2 and "ratif" in d.text[i].lower()]
    after = [i for i in d.index[econ] if (ratified[-1] if ratified else -1) < i < start2]
    start1 = after[0] if after else max(i for i in d.index[econ] if i < start2)
    for k in range(start1 - 1, max(start1 - 3, -1), -1):
        if marker[k] or d.speaker[k] in _ECON | {"TRUMAN"}:
            start1 = k
    end1 = min(i for i in d.index[blue] if i > start1)
    at_length = (d.words >= 300) & ~d.speaker.isin(_ECON | _BLUE | {"GREENSPAN", "TRUMAN"})
    turn = [i for i in d.index if start1 < i < end1 and d.speaker[i] == "GREENSPAN"
            and re.search(_AGENDA, d.text[i], re.I) and at_length[start1:i].sum() >= 8]
    return int(start1), int(turn[0] if turn else end1), int(start2), int(end2)


def sections(all_turns: pd.DataFrame) -> pd.DataFrame:
    """``all_turns`` with a column ``section``: FOMC1, FOMC2 or other."""
    out = []
    for _, d in all_turns.groupby("meeting", sort=True):
        d = d.sort_values("order").reset_index(drop=True)
        start1, end1, start2, end2 = _bounds(d)
        d["section"] = "other"
        d.loc[start1:end1 - 1, "section"] = "FOMC1"
        d.loc[start2:end2 - 1, "section"] = "FOMC2"
        out.append(d)
    return pd.concat(out, ignore_index=True)


# -- members, counts and controls ------------------------------------------------------------------------------------

def attendance(folder: Path = FOLDER) -> set[tuple[str, str]]:
    """(meeting, surname) for everyone the transcript lists as present before the Secretary: the members, the
    alternate members and the other Reserve Bank presidents."""
    out = set()
    for meeting in MEETINGS:
        body = text(meeting, folder)
        start = body.find("PRESENT")
        head = body[start: body.find("Secretary", start)] if start >= 0 else ""
        out |= {(meeting, n.upper()) for n in re.findall(r"\b([A-Z][a-z]+(?:[A-Z][a-z]+)?)\b", head)}
    return out


def phds(folder: Path = FOLDER, present: set[tuple[str, str]] | None = None) -> dict[str, int]:
    """Each meeting's number of governors and Reserve Bank presidents present who hold a doctorate (``PHD``); first
    vice presidents sitting in for a president are not counted."""
    present = attendance(folder) if present is None else present
    return {m: sum(PHD.get(name, False) for meeting, name in present if meeting == m) for m in MEETINGS}


def _two_day(meeting: str, folder: Path) -> int:
    head = " ".join(text(meeting, folder)[:1500].split())
    return int(bool(re.search(r"continu(?:ed|ing) on", head, re.I)))


def _monthly(folder: Path, series: str) -> pd.Series:
    s = pd.read_csv(folder / f"{series}.csv", parse_dates=["observation_date"]).set_index("observation_date").iloc[:, 0]
    s.index = s.index.to_period("M")
    return s


def counts(folder: Path = FOLDER) -> pd.DataFrame:
    """One row per core member, meeting and round in which the member spoke: the four counts and the controls.

    Words are the tokens of letters (and apostrophes) in the member's turns, after editorial brackets such as
    "[Laughter]" are removed; Numbers the tokens of digits only ("3-1/2" is three); Questions the question marks;
    Statements the turns. ``meeting_number`` counts all 71 meetings from 0, for the covariance's lags."""
    labelled = sections(turns(folder))
    present = attendance(folder)
    d = labelled[labelled.section.isin(["FOMC1", "FOMC2"]) & labelled.speaker.isin(CORE)].copy()
    d = d[[(m, s) in present for m, s in zip(d.meeting, d.speaker)]]
    d = d[(d.meeting >= WINDOW[0]) & (d.meeting <= WINDOW[1])]
    clean = d.text.str.replace(r"\[[^\]]*\]", " ", regex=True).str.replace(r"\d+/\s*Secretary's note:.*", " ", regex=True)
    tokens = clean.str.findall(r"[A-Za-z0-9']+")
    d["Words"] = tokens.apply(lambda t: sum(not w.isdigit() for w in t))
    d["Numbers"] = tokens.apply(lambda t: sum(w.isdigit() for w in t))
    d["Questions"] = clean.str.count(r"\?")
    d["Statements"] = 1
    out = d.groupby(["meeting", "section", "speaker"], as_index=False)[list(MEASURES)].sum()
    month = pd.PeriodIndex(pd.to_datetime(out.meeting), freq="M")
    out["Trans"] = (out.meeting >= TRANSPARENT_FROM).astype(int)
    out["Recession"] = _monthly(folder, "USREC").reindex(month).to_numpy().astype(int)
    out["EPU"] = _monthly(folder, "USEPUINDXM").reindex(month).to_numpy()
    out["TwoDay"] = out.meeting.map({m: _two_day(m, folder) for m in out.meeting.unique()})
    out["PhDs"] = out.meeting.map(phds(folder, present))
    out["meeting_number"] = out.meeting.map({m: i for i, m in enumerate(MEETINGS)})
    return out


def word_shares(folder: Path = FOLDER) -> pd.Series:
    """All speakers' words in FOMC1, FOMC2 and the rest, over the 71 meetings."""
    return sections(turns(folder)).groupby("section").words.sum()


# -- the regressions -------------------------------------------------------------------------------------------------

def table(data: pd.DataFrame, lags: int = 8) -> pd.DataFrame:
    """The DIFF regression for each round and count: the coefficient on D(Trans), its standard error and p-value
    (Driscoll and Kraay, ``lags`` meetings), the coefficient on the number of PhDs and its p-value, and the
    observations."""
    from pymetrix import Dataset, Equation, FixedEffects

    rows = []
    for section in ("FOMC1", "FOMC2"):
        d = data[data.section == section].copy()
        d["meeting_no"] = pd.PeriodIndex.from_ordinals(d.meeting_number.to_numpy(), freq="Y")  # consecutive periods
        panel = Dataset.from_frame(d.drop(columns=["meeting", "section", "meeting_number"]), entity="speaker",
                                   time="meeting_no")
        for y in MEASURES:
            fit = Equation(f"{y} ~ Trans + {' + '.join(CONTROLS)}").fit(panel, method=FixedEffects(cov="hac", hac_lags=lags))
            k = fit.coefficients().set_index("term")
            rows.append({"section": section, "measure": y, "coef": k.estimate["Trans"], "se": k.std_error["Trans"],
                         "p": k.p_value["Trans"], "phd_coef": k.estimate["PhDs"], "phd_p": k.p_value["PhDs"],
                         "nobs": int(fit.stats["nobs"])})
    return pd.DataFrame(rows)
