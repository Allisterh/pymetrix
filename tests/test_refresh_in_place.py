"""File → Refresh data… and recalculation for a dataset changed in place by later steps (series added from another
dataset, generated into it): every step that made it counts, not only the last, and they run again in order, from the
data as read, so the in-place changes reflect the new data (found building the capital inflows demo)."""

import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.commands import AddSeriesFrom, GenerateSeries, LoadData, Session, ToWide


def _quarterly(x: list[float]) -> Dataset:
    rows = [("A", p, v) for p, v in zip(pd.period_range("2000Q1", periods=len(x), freq="Q"), x)]
    return Dataset.from_frame(pd.DataFrame(rows, columns=["country", "time", "x"]), entity="country", time="time", freq="Q")


def _annual(gdp: list[float]) -> Dataset:
    return Dataset.from_frame(pd.DataFrame({"country": ["A", "A"], "year": ["2000", "2001"], "gdp": gdp}),
                              entity="country", time="year", freq="Y")


@pytest.fixture
def project(tmp_path):
    """aa read first, then zz; zz's gdp added to aa, a series generated from it, aa's x changed in place by a formula
    of itself (so running it twice on the same data would show), and a result computed from aa."""
    target, other = tmp_path / "target.parquet", tmp_path / "other.parquet"
    _quarterly([float(i) for i in range(8)]).write(str(target))
    _annual([1.0, 2.0]).write(str(other))
    s = Session()
    s.run(LoadData(str(target), name="aa"))
    s.run(LoadData(str(other), name="zz"))
    s.run(AddSeriesFrom(data="aa", other="zz", series="gdp"))
    s.run(GenerateSeries("x", "x + 100", data="aa", replace=True, keep_updated=False))
    s.run(GenerateSeries("y", "x*gdp", data="aa", keep_updated=False))
    s.run(ToWide(data="aa", series="y", name="wide"))
    return s, target, other


def _expected(gdp: list[float]) -> list[float]:
    return [(i + 100.0) * gdp[i // 4] for i in range(8)]


def test_refresh_adds_the_other_datasets_refreshed_series_whichever_was_read_first(project):
    s, _, other = project
    _annual([5.0, 6.0]).write(str(other))
    s.refresh()
    aa = s["aa"].frame
    assert aa["gdp"].tolist() == [5.0] * 4 + [6.0] * 4 and aa["y"].tolist() == _expected([5.0, 6.0])
    assert aa["x"].tolist() == [i + 100.0 for i in range(8)]
    assert set(s.stale()) == {"wide"}  # Manual mode: what was computed from aa is marked
    s.recompute()
    assert s.stale() == {} and s["wide"].frame.iloc[:, 0].tolist() == _expected([5.0, 6.0])


def test_refreshing_only_the_other_dataset_marks_the_one_it_was_added_to(project):
    s, target, other = project
    _annual([5.0, 6.0]).write(str(other))
    _quarterly([-1.0] * 8).write(str(target))  # aa's own file changes too: it is not read again
    s.refresh("zz")
    stale = s.stale()
    assert set(stale) == {"aa", "wide"} and "zz" in stale["aa"]
    s.recompute()
    aa = s["aa"].frame
    assert s.stale() == {}
    assert aa["x"].tolist() == [i + 100.0 for i in range(8)]  # from aa as read, its formula of itself applied once
    assert aa["y"].tolist() == _expected([5.0, 6.0]) and s["wide"].frame.iloc[:, 0].tolist() == _expected([5.0, 6.0])
    assert [r.code for r in s.history].count(s.history[0].code) == 2  # aa put back as read, recorded as its load


def test_automatic_mode_recomputes_the_dataset_changed_in_place(project):
    s, _, other = project
    s.set_mode("automatic")
    _annual([5.0, 6.0]).write(str(other))
    s.refresh("zz")
    assert s.stale() == {}
    assert s["aa"].frame["y"].tolist() == _expected([5.0, 6.0]) and s["wide"].frame.iloc[:, 0].tolist() == _expected([5.0, 6.0])


def test_a_change_to_the_other_dataset_without_a_refresh_counts_too(project):
    s = project[0]
    s.run(GenerateSeries("gdp", "gdp*10", data="zz", replace=True, keep_updated=False))
    assert set(s.stale()) == {"aa", "wide"}
    s.recompute()
    assert s["aa"].frame["y"].tolist() == _expected([10.0, 20.0])
    assert s["aa"].frame["x"].tolist() == [i + 100.0 for i in range(8)]


def test_a_series_added_to_the_other_dataset_changes_nothing(project):
    s = project[0]
    s.run(GenerateSeries("other", "gdp*10", data="zz", keep_updated=False))  # aa used zz's gdp only
    assert s.stale() == {}


def test_a_result_made_by_a_step_then_changed_in_place_is_made_again_whole(project, tmp_path):
    from pymetrix.commands.project import load_project, save_project

    s, _, other = project
    s.run(GenerateSeries("z", "2*y_A", data="wide", keep_updated=False))  # wide: made by a step, then a series generated into it
    _annual([5.0, 6.0]).write(str(other))
    s.refresh("zz")
    assert set(s.stale()) == {"aa", "wide"}
    s.recompute()
    assert s.stale() == {} and s["wide"].frame["z"].tolist() == [2 * v for v in _expected([5.0, 6.0])]
    opened = load_project(save_project(s, tmp_path / "refreshed.pymx"), trust=True)  # as saved: the same numbers
    assert opened.stale() == {} and opened["wide"].frame["z"].tolist() == [2 * v for v in _expected([5.0, 6.0])]
