"""The evidence behind a surveillance heatmap's cells (GitHub #29): each cell's reading, its period and age, how it
was filled, its effective sample and reference window, whether it is one-sided, and its status under an age limit;
and each date's coverage. Hand calculations on a small monthly and quarterly panel."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, surveillance_heatmap

A = [1, 2, 3, 2, 5, 4, 3, 6, 7, 2, 1, 3.0]
B = [5, 4, 4, 3, 2, 2] + [np.nan] * 6  # stops in June: sparse at the end


def _panel(a=A):
    idx = pd.period_range("2020-01", periods=12, freq="M")
    m = Dataset.from_frame(pd.DataFrame({"a": a, "b": B}, index=idx))
    q = Dataset.from_frame(pd.DataFrame({"c": [1.0, 3.0, 2.0, 4.0]}, index=pd.period_range("2020Q1", periods=4, freq="Q")))
    q = Dataset(q.frame, q.axes, {"c": replace(q.variables["c"], release_lag=40)}, q.flags, q.meta)  # published 40 days after the quarter
    return m, q


def _heatmap(a=A, **kw):
    m, q = _panel(a)
    options = {"normalise": "pctrank", "fill": "latest", "higher_is_worse": {"b": False}, "composite": "equal", **kw}
    return surveillance_heatmap([m, q], ["a", "b", "c"], **options)


def test_each_cell_reports_its_reading_age_fill_and_sample():
    d = _heatmap().diagnostics(max_age=2).set_index(["series", "period"])
    # percentile rank over every period up to the date: 100 x the reading's average rank (ties share it) / readings
    # b = 5, 4, 4, 3, 2, 2, flipped (higher is better): 100 - rank
    expected_b = [100 - 100 * 1 / 1, 100 - 100 * 1 / 2, 100 - 100 * 1.5 / 3, 100 - 100 * 1 / 4, 100 - 100 * 1 / 5, 100 - 100 * 1.5 / 6]
    np.testing.assert_allclose([d.loc[("b", f"2020-0{k}"), "normalised"] for k in range(1, 7)], expected_b)
    assert [d.loc[("b", f"2020-0{k}"), "effective sample"] for k in range(1, 7)] == [1, 2, 3, 4, 5, 6]
    late = d.loc[("b", "2020-08")]
    assert late["status"] == "unavailable" and late["fill"] == "none" and np.isnan(late["effective sample"])
    # the quarterly series: 2020Q1 published 40 days after March ends, so first shown in May and carried forward
    first = [d.loc[("c", p)] for p in ("2020-04", "2020-05", "2020-06", "2020-07", "2020-08")]
    assert first[0]["status"] == "unavailable"
    assert (first[1]["observed"], first[1]["age"], first[1]["fill"], first[1]["status"]) == ("2020Q1", 2, "published", "available")
    assert (first[2]["age"], first[2]["fill"], first[2]["status"]) == (3, "carried forward", "stale")  # older than max_age=2
    assert first[4]["observed"] == "2020Q2" and first[4]["effective sample"] == 2
    np.testing.assert_allclose([d.loc[("c", p), "normalised"] for p in ("2020-05", "2020-08", "2020-11")], [100.0, 100.0, 200 / 3])
    assert set(d["reference window"]) == {"every period up to the date"} and d.loc[("a", "2020-03"), "one-sided"]


def test_coverage_counts_what_stands_on_evidence():
    h = _heatmap()
    cov = h.coverage(max_age=2)
    assert list(cov.loc["2020-05", ["series", "with a value", "available"]]) == [3, 3, 3]
    assert list(cov.loc["2020-06", ["with a value", "available"]]) == [3, 2]  # c is stale
    assert list(cov.loc["2020-07", ["with a value", "available"]]) == [2, 1]  # b has ended, c is stale
    assert cov.loc["2020-07", "share available"] == pytest.approx(1 / 3) and cov.loc["2020-07", "weight available"] == pytest.approx(1 / 3)
    np.testing.assert_allclose(cov["composite"].to_numpy(float), h.values.loc["Composite"].to_numpy(float))  # the numbers the plot draws
    without = h.coverage()  # no age limit: every value counts
    assert (without["available"] == without["with a value"]).all()


def test_a_one_sided_signal_ignores_later_readings():
    base, moved = _heatmap(), _heatmap(a=A[:9] + [100.0, -50.0, 3.0])  # October and November changed
    early = [c for c in base.values.columns if c < pd.Period("2020-10", "M")]
    pd.testing.assert_frame_equal(base.values[early], moved.values[early])
    assert base.diagnostics()["one-sided"].dropna().all()
    # a two-sided filter, a fixed reference ending later, or a quarter repeated before it ends are flagged
    hp = _heatmap(normalise="gap").diagnostics()
    assert not hp["one-sided"].dropna().any() and hp["reference window"].str.contains("two-sided").all()
    ref = _heatmap(normalise="zscore", reference=("2020-01", "2020-06")).diagnostics().set_index(["series", "period"])
    assert not ref.loc[("a", "2020-03"), "one-sided"] and ref.loc[("a", "2020-07"), "one-sided"]
    assert ref.loc[("a", "2020-11"), "effective sample"] == 6 and ref.loc[("a", "2020-11"), "reference window"] == "2020-01 to 2020-06 (fixed)"
    rep = _heatmap(fill="repeat").diagnostics().set_index(["series", "period"])
    assert rep.loc[("c", "2020-01"), "fill"] == "repeated" and not rep.loc[("c", "2020-01"), "one-sided"]
    assert rep.loc[("c", "2020-03"), "one-sided"] and rep.loc[("c", "2020-01"), "age"] == 0


def test_adverse_direction_and_ties_by_hand():
    # a higher reading of a series where higher is worse ranks higher; flipped, it ranks lower; ties take the average rank
    idx = pd.period_range("2021-01", periods=4, freq="M")
    data = Dataset.from_frame(pd.DataFrame({"x": [1.0, 2.0, 2.0, 3.0], "y": [1.0, 2.0, 2.0, 3.0]}, index=idx))
    h = surveillance_heatmap(data, ["x", "y"], normalise="pctrank", reference=("2021-01", "2021-04"), higher_is_worse=["x"])
    # against the four readings: rank of 2 is (1 below + half of 2 equal) / 4 = 50%, of 3 is 100 * (3 + 0.5) / 4
    np.testing.assert_allclose(h.values.loc["x"].to_numpy(float), [12.5, 50.0, 50.0, 87.5])
    np.testing.assert_allclose(h.values.loc["y"].to_numpy(float), [87.5, 50.0, 50.0, 12.5])
    assert h.diagnostics()["effective sample"].eq(4).all()


def test_a_heatmap_without_evidence_says_so():
    h = replace(_heatmap(), evidence=None)
    with pytest.raises(Exception, match="draw it again"):
        h.diagnostics()
    with pytest.raises(Exception, match="max_age"):
        _heatmap().diagnostics(max_age=-1)


@pytest.mark.reference("surveillance_heatmap", ref="hand calculation", what="with max_age, the composite and the group averages "
                       "are the means of the normalised readings no older than max_age periods; the stale cells still show", tol="1e-12")
def test_stale_cells_are_left_out_of_the_composite_under_max_age():
    loose, h = _heatmap(), _heatmap(max_age=2)
    d = h.diagnostics().set_index(["period", "series"])  # max_age defaults to the spec's
    assert d.loc[("2020-06", "c"), "status"] == "stale" and d.equals(loose.diagnostics(max_age=2).set_index(["period", "series"]))
    for p in h.values.columns.astype(str):
        cells = d.loc[p]
        fresh = cells.loc[cells["status"] == "available", "normalised"]
        every = cells.loc[cells["status"] != "unavailable", "normalised"]
        assert h.values.loc["Composite", pd.Period(p)] == pytest.approx(fresh.mean() if len(fresh) else np.nan, nan_ok=True, abs=1e-12)
        assert loose.values.loc["Composite", pd.Period(p)] == pytest.approx(every.mean() if len(every) else np.nan, nan_ok=True, abs=1e-12)
    # June: a and b only (c, published in May, is 3 months old); the cell itself still shows its colour
    june = pd.Period("2020-06")
    assert h.values.loc["Composite", june] == pytest.approx((d.loc[("2020-06", "a"), "normalised"] + d.loc[("2020-06", "b"), "normalised"]) / 2)
    assert h.values.loc["c", june] == loose.values.loc["c", june] and np.isfinite(h.values.loc["c", june])
    np.testing.assert_allclose(h.coverage()["composite"].to_numpy(float), h.values.loc["Composite"].to_numpy(float))
    assert h.provenance.method["stale cells left out of the averages"] == int((d["status"] == "stale").sum())
    assert "Averages leave out readings older than 2 periods (stale)." in h._notes()
    assert not any("older than" in n for n in loose._notes())


def test_max_age_applies_to_the_group_averages_too():
    grouped = _heatmap(groups={"monthly": ["a", "b"], "quarterly": ["c"]}, max_age=2)
    d = grouped.diagnostics().set_index(["period", "series"])
    july = pd.Period("2020-07")  # b has ended and c is stale: the quarterly group has nothing, the composite is a's group alone
    assert np.isnan(grouped.values.loc["quarterly (average)", july])
    assert grouped.values.loc["Composite", july] == pytest.approx(d.loc[("2020-07", "a"), "normalised"])
    june = pd.Period("2020-06")  # the quarterly group stale too; the monthly group the mean of a and b
    assert np.isnan(grouped.values.loc["quarterly (average)", june])
    assert grouped.values.loc["monthly (average)", june] == pytest.approx(d.loc["2020-06"].loc[["a", "b"], "normalised"].mean())
    latest = grouped.latest.loc["quarterly (average)"]  # December's c (2020Q3) is 3 months old: the latest average is November's
    assert (latest["date"], latest["rows with a value"]) == ("2020-11", 1.0)
    for bad in (-1, 1.5, True):
        with pytest.raises(Exception, match="max_age"):
            _heatmap(max_age=bad)
