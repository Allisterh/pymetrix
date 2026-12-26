"""How hansen_mcmahon_prat_counts.csv was made: for each of the 19 FOMC members serving in October 1993, each meeting
from November 1989 to November 1997 that the member attended as a member, and each of the two policy rounds
(FOMC1, FOMC2) in which the member spoke, the counts of words, statements, questions and numbers, with the controls of
Hansen, McMahon and Prat's (2018) difference regressions. Counts only: no transcript text.

    python examples/replications/data/make_hansen_mcmahon_prat_counts.py

It needs the transcripts and FRED series that ``hansen_mcmahon_prat.fetch()`` downloads, and poppler's pdftotext.
Sources: the FOMC meeting transcripts published by the Board of Governors of the Federal Reserve System
(federalreserve.gov, FOMC historical materials); the monthly Economic Policy Uncertainty index of Baker, Bloom and
Davis (2016), www.policyuncertainty.com, as FRED serves it (USEPUINDXM); the NBER recession indicator from FRED
(USREC); for the number of members holding doctorates, the biographies on Federal Reserve History
(www.federalreservehistory.org). How the counts are made is set out in examples/replications/hansen_mcmahon_prat.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hansen_mcmahon_prat as hmp  # noqa: E402


def main() -> None:
    frame = hmp.counts()
    out = Path(__file__).with_name("hansen_mcmahon_prat_counts.csv")
    header = ("# Hansen, McMahon and Prat (2018): counts per FOMC member, meeting and round, rebuilt from the Federal\n"
              "# Reserve's transcripts; EPU is Baker, Bloom and Davis's index (policyuncertainty.com, via FRED USEPUINDXM),\n"
              "# Recession the NBER indicator (FRED USREC), PhDs the governors and presidents present with a doctorate\n"
              "# (Federal Reserve History's biographies). Made by make_hansen_mcmahon_prat_counts.py.\n")
    out.write_text(header + frame.to_csv(index=False, lineterminator="\n", float_format="%.6g"), encoding="utf-8")


if __name__ == "__main__":
    main()
