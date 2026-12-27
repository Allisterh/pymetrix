"""Sketch, not a replication: Haldane and McMahon (2018), central bank communication
(examples/replications/haldane_mcmahon_2018.ipynb).

The Bank of England's pages and survey file are not kept here (the Bank's terms are not an open licence): the notebook
downloads them into ~/.cache/pymetrix/replications/haldane_mcmahon/, and these tests read them from there, never from
the network, and are skipped when they are absent.

A sketch, not a replication: the paper does not publish what a replication would need. The results under stated
assumptions are recorded as documented differences (data/published/haldane_mcmahon2018.json):
- Readability: the paper names neither its tool nor the exact text. Scored on the pages' visible paragraphs, each
  document comes within a quarter of a grade of the published grade by one of pymetrix-text's two sets of counters, but not by
  the same one: the layered content (7.8) by the plugin's own counters, the Monetary Policy Summary (13.4) by
  textstat's sentences and pyphen's syllables. The grades are pinned to 0.01.
- Table 1: the paper does not give its knowledge index, sample rules or expectation scale, so the regressions run
  under stated assumptions (examples/replications/haldane_mcmahon.py) on the Bank's current release of the survey.
  Every coefficient has the published sign; the knowledge coefficients for two- and five-year expectations come
  within 0.003 of the published ones; the others, the samples and the R-squared differ. pymetrix's numbers are
  pinned so that a change shows.
"""

import importlib.util

import pytest

from _replications import FOLDER, gallery

_spec = importlib.util.spec_from_file_location("haldane_mcmahon", FOLDER / "haldane_mcmahon.py")
hm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hm)

PUBLISHED = gallery.published("haldane_mcmahon2018")
VALUES, OURS = PUBLISHED["values"], PUBLISHED["documented_differences"]


@pytest.fixture(scope="module")
def cached():
    if not hm.available():
        pytest.skip("the Bank of England's pages and survey file are not kept here: run "
                    "examples/replications/haldane_mcmahon_2018.ipynb once to fetch them into "
                    "~/.cache/pymetrix/replications/haldane_mcmahon")
    return hm.FOLDER


@pytest.mark.reference("pymetrix_text.complexity", ref="Published: Haldane and McMahon (2018), Section III",
                       what="Flesch-Kincaid grades of the Bank of England's November 2017 layered content and Monetary Policy Summary (documented difference: different counters match each)",
                       tol="0.25 grades by one of the two sets of counters; pinned to 0.01")
def test_the_readability_grades(cached):
    pytest.importorskip("pymetrix_text")
    pytest.importorskip("pyphen")
    grades = hm.readability(cached).xs("flesch_kincaid", axis=1, level=1)
    for counters, pinned in OURS["readability"].items():
        assert grades.loc["layered content", counters] == pytest.approx(pinned["fk_layered"], abs=0.01)
        assert grades.loc["Monetary Policy Summary", counters] == pytest.approx(pinned["fk_mps"], abs=0.01)
    assert abs(grades.loc["layered content", "pymetrix-text's counters"] - VALUES["fk_layered"]) <= 0.25
    assert abs(grades.loc["Monetary Policy Summary", "textstat's sentences, pyphen's syllables"] - VALUES["fk_mps"]) <= 0.25


@pytest.mark.reference("OLS", ref="Published: Haldane and McMahon (2018), Table 1, columns (1)-(4)",
                       what="knowledge and satisfaction coefficients on the Inflation Attitudes Survey, under stated assumptions (documented difference)",
                       tol="signs as published; knowledge in (2) and (3) within 0.003; pinned to 1e-4")
def test_table_1(cached):
    results = hm.table1(hm.survey(cached))
    ours = {f"c{column[1]}_{name}": value for column, row in results.items() for name, value in row.items()
            if name != "constant"}
    for key, pinned in OURS["table1"].items():
        assert ours[key] == pytest.approx(pinned, abs=1e-4 if key.endswith(("knowledge", "satisfaction", "squared")) else 0)
    for key, published in VALUES.items():
        if key.endswith(("knowledge", "satisfaction")):
            assert (ours[key] > 0) == (published > 0), key
    assert abs(ours["c2_knowledge"] - VALUES["c2_knowledge"]) <= 0.003
    assert abs(ours["c3_knowledge"] - VALUES["c3_knowledge"]) <= 0.003
