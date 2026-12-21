"""Quarterly national accounts in the app: the dialogs (Compile → QNA round…, QNA compilation…, QNA revisions…), their
forms and help, the recorded script replaying to the same numbers, the results' views, a result saved and read back,
and the example data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.commands import LoadExample, Session
from pymetrix.plugins import registry
from pymetrix.testing import check_form, check_help, check_result
from pymetrix.views import view_sections
from pymetrix_official_stats import QNAResult, QNARevisions, QNARound, compile_qna
from pymetrix_official_stats.datasets import example_qna_round
from pymetrix_official_stats.qna_app import CompareQNARounds, CompileQNA, DefineQNARound

DIALOGS = [DefineQNARound, CompileQNA, CompareQNARounds]


@pytest.fixture(scope="module")
def session():
    s = Session()
    s.run(LoadExample(dataset="qna_annual_example", name="qna_annual"))
    s.run(LoadExample(dataset="qna_quarterly_example", name="qna_quarterly"))
    s.run(DefineQNARound(title="expenditure"))
    s.run(CompileQNA(release="2026-02-15", name="qna_2025q4"))
    # the flash estimate a month earlier: the quarterly data without 2025Q4's construction output
    early = s.objects["qna_quarterly"].frame.copy()
    early.loc[early.index[-1], "construction"] = np.nan
    s.objects["qna_early"] = Dataset.from_frame(early)
    s.run(CompileQNA(indicators="qna_early", release="2026-01-30", flash=True, name="qna_flash"))
    s.run(CompareQNARounds(rounds="qna_flash, qna_2025q4", series="GDP"))
    return s


@pytest.mark.parametrize("cls", DIALOGS)
def test_the_dialogs_forms_and_help(cls):
    check_form(cls)
    check_help(cls, background_required=True)
    assert cls.topics == ("quarterly-national-accounts",)


def test_the_registrations():
    assert registry("report_templates").get("qna_release").obj.name == "qna_release"
    workspace = registry("workspaces").get("official_statistics").obj
    assert {"DefineQNARound", "CompileQNA", "CompareQNARounds"} <= set(workspace.tools)
    for name in ("qna_annual_example", "qna_quarterly_example"):
        assert Dataset.example(name).meta.description


def test_the_dialogs_give_what_the_api_gives(session):
    spec = session.objects["qna_spec"]
    assert isinstance(spec, QNARound) and spec.name == "expenditure" and spec.total_names == ["GDP"]
    assert [a.name for a in spec.aggregates] == [a.name for a in example_qna_round().aggregates]
    assert spec.aggregate("imports").sign == -1 and spec.aggregate("government").kind == "volume"
    direct = compile_qna(example_qna_round(), Dataset.example("qna_annual_example"), Dataset.example("qna_quarterly_example"))
    got = session.objects["qna_2025q4"]
    assert isinstance(got, QNAResult) and got.release == "2026-02-15"
    pd.testing.assert_frame_equal(got.volume, direct.volume, rtol=1e-12)
    pd.testing.assert_frame_equal(got.adjusted["volume"], direct.adjusted["volume"], rtol=1e-12)
    flash = session.objects["qna_flash"]
    assert flash.stage == "flash" and flash.flash_filled == {"investment": 1}
    rev = session.objects["qna_revisions"]
    assert isinstance(rev, QNARevisions) and len(rev.flash()) == 1


def test_the_script_replays_to_the_same_numbers(session):
    script = session.script()
    assert "from pymetrix_official_stats import compile_qna" in script
    assert "qna_spec = qna_round(" in script and "aggregation='GDP'" in script
    assert "compile_qna(qna_spec, qna_annual, qna_early, release='2026-01-30', flash=True, name='qna_flash')" in script
    assert "qna_revisions((qna_flash, qna_2025q4), series='GDP'" in script
    ns = dict(session.initial)
    ns["qna_early"] = session.objects["qna_early"]  # made in Python above, not by a step
    exec(script, ns)  # noqa: S102 - the script the steps recorded replays
    for key in ("qna_2025q4", "qna_flash"):
        pd.testing.assert_frame_equal(ns[key].volume, session.objects[key].volume, rtol=1e-14)
        pd.testing.assert_frame_equal(ns[key].current, session.objects[key].current, rtol=1e-14)
    pd.testing.assert_frame_equal(ns["qna_revisions"].triangle(), session.objects["qna_revisions"].triangle(), rtol=1e-14)


def test_the_views(session):
    tabs = [t for t, _ in view_sections(session.objects["qna_2025q4"])]
    assert tabs[:6] == ["Summary", "Levels", "Graph", "Growth", "Contributions", "Contributions table"]
    assert {"Discrepancy", "Benchmarking", "Seasonal adjustment", "Residual seasonality", "Provenance"} <= set(tabs)
    check_result(session.objects["qna_2025q4"], plugin="pymetrix-official-stats")
    rev = [t for t, _ in view_sections(session.objects["qna_revisions"])]
    assert rev[:2] == ["Summary", "Revision triangle"] and {"Revisions indicators", "Flash estimates"} <= set(rev)
    check_result(session.objects["qna_revisions"], plugin="pymetrix-official-stats")
    assert [t for t, _ in view_sections(session.objects["qna_spec"])] == ["Summary", "Aggregates", "Provenance"]
    frame = session.objects["qna_2025q4"].to_frame()
    assert "GDP: volume" in frame.columns and "imports: deflator" in frame.columns
    assert session.objects["qna_2025q4"].to_frame("Discrepancy").shape[0] == 44


def test_a_result_saved_and_read_back(session, tmp_path):
    from pymetrix import load_result, save_result

    for key in ("qna_2025q4", "qna_revisions"):
        saved = load_result(save_result(session.objects[key], tmp_path / key))
        assert [t for t, _ in view_sections(saved)][:-1] == [t for t, _ in view_sections(session.objects[key])]


def test_a_project_saved_and_reopened(tmp_path):
    from pymetrix.commands import load_project, save_project

    s = Session()
    s.run(LoadExample(dataset="qna_annual_example", name="qna_annual"))
    s.run(LoadExample(dataset="qna_quarterly_example", name="qna_quarterly"))
    s.run(DefineQNARound(chain="One-quarter overlap (smoother across years)", reference=2020))
    s.run(CompileQNA(release="2026-02-15"))
    again = load_project(save_project(s, tmp_path / "qna.pymx"), trust=True)
    pd.testing.assert_frame_equal(again.objects["qna"].volume, s.objects["qna"].volume)
    assert again.objects["qna_spec"].chain == "one-quarter-overlap" and again.objects["qna"].reference == 2020


def test_the_dialogs_validate():
    s = Session()
    assert CompareQNARounds(rounds="one").validate(s)
    assert not CompareQNARounds(rounds="one, two").validate(s)
    assert DefineQNARound(aggregates="x: sideways").validate(s)
    assert not DefineQNARound().validate(s)


def test_a_round_that_reconciles_through_the_dialogs_and_its_script():
    s = Session()
    s.run(LoadExample(dataset="qna_annual_example", name="qna_annual"))
    s.run(LoadExample(dataset="qna_quarterly_example", name="qna_quarterly"))
    s.run(DefineQNARound(title="expenditure"))
    plain = s.run(CompileQNA(release="2026-02-15", name="qna_plain"))
    # an independent GDP estimate: the components' sum moved within each year (+1%, -1%, +1%, -1% of its mean)
    gdp = plain.current["GDP"]
    wiggle = gdp.groupby(gdp.index.year).transform("mean") * 0.01 * np.tile([1.0, -1.0, 1.0, -1.0], len(gdp) // 4)
    s.objects["gdp_output"] = Dataset.from_frame(pd.DataFrame({"GDP": (gdp + wiggle).to_numpy()},
                                                              index=pd.PeriodIndex(gdp.index, name="time")))
    s.run(DefineQNARound(title="expenditure", reconcile="Two-step: benchmark, then balance (Examples 6.7 and 6.8)",
                         name="qna_rec_spec"))
    rec = s.run(CompileQNA(round="qna_rec_spec", controls="gdp_output", release="2026-02-15", name="qna_rec"))
    np.testing.assert_allclose(rec.current["GDP"].to_numpy(), (gdp + wiggle).to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(rec.annual("current")["GDP"], plain.annual("current")["GDP"], rtol=1e-10)  # years kept
    tabs = [t for t, _ in view_sections(rec)]
    assert "Reconciliation" in tabs
    check_result(rec, plugin="pymetrix-official-stats")
    script = s.script()
    assert "reconcile='two-step'" in script and "controls=gdp_output" in script
    ns = dict(s.initial)
    ns["gdp_output"] = s.objects["gdp_output"]  # made in Python above, not by a step
    exec(script, ns)  # noqa: S102 - the script the steps recorded replays
    pd.testing.assert_frame_equal(ns["qna_rec"].current, rec.current, rtol=1e-14)
