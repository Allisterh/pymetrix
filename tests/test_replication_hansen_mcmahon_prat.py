"""Replication: Hansen, McMahon and Prat (2018), transparency and deliberation within the FOMC
(examples/replications/hansen_mcmahon_prat_2018.ipynb).

The paper's counts were never released. They are rebuilt from the Federal Reserve's transcripts by
examples/replications/hansen_mcmahon_prat.py and kept, as counts only, in
examples/replications/data/hansen_mcmahon_prat_counts.csv (made by make_hansen_mcmahon_prat_counts.py); the
difference regressions run on that file offline. Rebuilding the file needs the transcripts, which the notebook
downloads into ~/.cache/pymetrix/replications/hansen_mcmahon_prat/: that test is skipped without them.

A partial replication, recorded as documented differences (data/published/hansen_mcmahon_prat2018.json): the sample
is the paper's (19 members, 919 member-meetings attended against its 920) and FOMC1 has 2.35 times FOMC2's words, as
in the paper. Six of the eight coefficients on D(Trans) have the published sign, and those on words and numbers are
significant at 1% in both rounds, but the effects on words are larger than the paper's and the falls in statements
and questions in FOMC2 are smaller and not significant. All eight coefficients on the number of members holding PhDs
(counted from Federal Reserve History's biographies) have the published sign. pymetrix's numbers are pinned so that a
change shows.
"""

import importlib.util

import pandas as pd
import pytest

from _replications import FOLDER, gallery

pytest.importorskip("linearmodels")

_spec = importlib.util.spec_from_file_location("hansen_mcmahon_prat", FOLDER / "hansen_mcmahon_prat.py")
hmp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hmp)

PUBLISHED = gallery.published("hansen_mcmahon_prat2018")
VALUES, OURS = PUBLISHED["values"], PUBLISHED["documented_differences"]
COUNTS = FOLDER / "data" / "hansen_mcmahon_prat_counts.csv"


def _bundled() -> pd.DataFrame:
    return pd.read_csv(COUNTS, comment="#", dtype={"meeting": str})


@pytest.mark.reference("FixedEffects", ref="Hansen, McMahon and Prat (2018), Tables V(a) and VI(a), count measures "
                       "(documented difference: counts rebuilt from the transcripts)",
                       what="D(Trans) in the DIFF regressions with Driscoll-Kraay errors over 8 meetings: the sample, "
                            "the signs of six of eight coefficients, and of all eight on # of PhDs; pymetrix's numbers pinned",
                       tol="pinned 1e-6")
def test_difference_regressions_on_the_bundled_counts():
    data = _bundled()
    assert data.speaker.nunique() == VALUES["members"]
    assert (data.meeting.min(), data.meeting.max()) == ("19891114", "19971112")
    table = hmp.table(data).set_index(["section", "measure"])
    for (section, measure), row in table.iterrows():
        key = f"{section}_{measure}"
        assert row.coef == pytest.approx(OURS["coef"][key], abs=1e-6)
        assert row.phd_coef == pytest.approx(OURS["phd_coef"][key], abs=1e-6)
        assert (row.phd_coef > 0) == (PUBLISHED["phd_values"][key] > 0)
        assert int(row.nobs) == OURS["observations"][section]
    # within a dozen observations of the paper's in each round
    for section in ("FOMC1", "FOMC2"):
        assert abs(OURS["observations"][section] - VALUES[f"{section}_observations"]) <= 12
    same_sign = [key for key, value in OURS["coef"].items() if (value > 0) == (VALUES[key] > 0)]
    assert sorted(same_sign) == ["FOMC1_Numbers", "FOMC1_Words", "FOMC2_Numbers", "FOMC2_Questions",
                                 "FOMC2_Statements", "FOMC2_Words"]
    for key in ("FOMC1_Words", "FOMC1_Numbers", "FOMC2_Words", "FOMC2_Numbers"):
        assert table.loc[tuple(key.split("_")), "p"] < 0.01


@pytest.mark.slow
def test_the_bundled_counts_rebuild_from_the_transcripts():
    if not hmp.available():
        pytest.skip("the transcripts are not kept here: run examples/replications/hansen_mcmahon_prat_2018.ipynb once "
                    "to fetch them into ~/.cache/pymetrix/replications/hansen_mcmahon_prat")
    rebuilt = hmp.counts()
    bundled = _bundled()
    pd.testing.assert_frame_equal(rebuilt.drop(columns="EPU"), bundled.drop(columns="EPU"), check_dtype=False)
    assert (rebuilt.EPU - bundled.EPU).abs().max() < 1e-3
    words = hmp.word_shares()
    assert words["FOMC1"] / words["FOMC2"] == pytest.approx(OURS["FOMC1_to_FOMC2_words"], abs=0.001)
    assert round(words["FOMC1"] / words["FOMC2"], 2) == VALUES["FOMC1_to_FOMC2_words"]
