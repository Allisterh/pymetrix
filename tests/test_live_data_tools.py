"""Tools for projects that read live data and refresh it: the kmeans() formula function, Data → Panel → Add series from another
dataset… (Dataset.add_from), the filters' Gaps setting (gaps="last") and File → Refresh data… reading datasets again in
the order they were first read."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Hamilton
from pymetrix.errors import DataError


def _panel(values: dict[str, list[float]], start: str = "2000Q1") -> Dataset:
    rows = [(c, p, v) for c, vs in values.items() for p, v in zip(pd.period_range(start, periods=len(vs), freq="Q"), vs)]
    frame = pd.DataFrame(rows, columns=["country", "time", "x"])
    return Dataset.from_frame(frame, entity="country", time="time", freq="Q")


# kmeans(x, k, group)

def test_kmeans_numbers_each_groups_clusters_from_the_lowest_centre():
    data = _panel({"A": [1, 1.1, 0.9, 5, 5.2, 9, 9.1, np.nan], "B": [100, 101, 50, 51, 0, 1, 2, 0.5]})
    out = data.eval("kmeans(x, 3, country)")
    assert out.xs("A", level="country").tolist()[:7] == [1, 1, 1, 2, 2, 3, 3] and np.isnan(out.xs("A", level="country").iloc[-1])
    assert out.xs("B", level="country").tolist() == [3, 3, 2, 2, 1, 1, 1, 1]  # each country's own clusters
    assert data.eval("kmeans(x, 2, by=country)").equals(data.eval("kmeans(x, 2, country)"))
    pooled = data.eval("kmeans(x, 2)")  # without a group: all rows together
    assert set(pooled.dropna()) == {1, 2} and pooled.xs("B", level="country").iloc[0] == 2
    few = _panel({"A": [1.0, 2.0, 3.0]}).eval("kmeans(x, 3)")  # k or fewer values: no clusters
    assert few.isna().all()
    again = data.eval("kmeans(x, 3, country)")
    assert again.equals(out)  # the same each time (seeded starts)


def test_kmeans_is_checked_as_it_is_written():
    from pymetrix.expr.parser import parse_expression

    assert str(parse_expression("kmeans(x, 3, by=country) == 3")) == "kmeans(x, 3, country) == 3"
    for bad, message in (("kmeans(x)", "takes a series, the number of clusters"), ("kmeans(x, 1)", "at least 2"),
                         ("kmeans(x, 2.5)", "whole number"), ("kmeans(x, 3, country[-1])", "group by")):
        with pytest.raises(Exception, match=message):
            parse_expression(bad)


# Dataset.add_from and its dialog

def test_add_from_repeats_annual_values_in_each_quarter_matching_entities_by_code():
    quarterly = _panel({"MEX": list(range(8)), "BRA": list(range(8))})
    annual = Dataset.from_frame(pd.DataFrame({"COUNTRY": ["MEX", "MEX", "BRA"], "year": ["2000", "2001", "2000"],
                                              "gdp": [10.0, 11.0, 20.0]}), entity="COUNTRY", time="year", freq="Y")
    out = quarterly.add_from(annual)
    mex, bra = out.frame["gdp"].xs("MEX", level="country"), out.frame["gdp"].xs("BRA", level="country")
    assert mex.tolist() == [10.0] * 4 + [11.0] * 4
    assert bra.tolist()[:4] == [20.0] * 4 and bra.iloc[4:].isna().all()  # a year the other dataset lacks: missing
    assert "annual values repeated in each quarter" in out.variables["gdp"].description
    world = Dataset.from_frame(pd.DataFrame({"time": pd.period_range("2000Q1", periods=8, freq="Q").astype(str),
                                             "oil": np.arange(8.0)}), time="time", freq="Q")
    assert quarterly.add_from(world).frame["oil"].xs("BRA", level="country").tolist() == list(range(8))  # the same for every entity
    with pytest.raises(DataError, match="already has x"):
        quarterly.add_from(quarterly)
    with pytest.raises(DataError, match="shorter than this one's"):
        annual.add_from(quarterly, "x")


def test_the_add_series_dialog_records_the_call():
    from pymetrix.commands import AddSeriesFrom, LoadExample, Session

    s = Session()
    s.run(LoadExample("em_gdp", name="gdp"))
    s.run(LoadExample("em_capital_flows", name="flows"))
    assert AddSeriesFrom(data="flows", other="gdp", series="nonsense").validate(s) == ["no series 'nonsense' in gdp"]
    assert AddSeriesFrom(data="flows", other="flows").validate(s) == ["choose another dataset to add from"]
    s.run(AddSeriesFrom(data="flows", other="gdp", series="gdp"))
    assert "flows = flows.add_from(gdp, 'gdp')" in s.script()
    value = s["flows"].frame.loc[("MEX", pd.Period("2010Q3", "Q")), "gdp"]
    assert value == s["gdp"].frame.loc[("MEX", pd.Period("2010", "Y")), "gdp"]


# filters: gaps="last"

def test_a_filter_can_use_each_series_last_unbroken_stretch():
    from pymetrix.commands import Filter, LoadExample, Session

    idx = pd.period_range("2000Q1", periods=60, freq="Q")
    y = pd.Series(np.sin(np.arange(60) / 3) + 0.1 * np.arange(60), index=idx)
    y.iloc[10] = np.nan
    data = Dataset.from_frame(y.to_frame("y"))
    with pytest.raises(Exception, match="missing 2002Q3 inside its sample"):
        data.filter("y", Hamilton())  # refused, as before
    out = data.filter("y", Hamilton(), gaps="last")
    alone = Dataset.from_frame(y.iloc[11:].to_frame("y")).filter("y", Hamilton())
    assert out.frame["y_cycle"].iloc[:11].isna().all()
    assert np.allclose(out.frame["y_cycle"].iloc[11:], alone.frame["y_cycle"], equal_nan=True)
    assert "last unbroken stretch" in out.variables["y_cycle"].recipe.describe(out)
    changed = out.with_series(y=y * 2)  # a derived trend and cycle are recomputed with the same setting
    assert np.allclose(changed.frame["y_cycle"].iloc[11:], 2 * alone.frame["y_cycle"], equal_nan=True)
    s = Session()
    s.run(LoadExample("em_capital_flows", name="flows"))
    s.run(Filter("l_nil_t_p_f3", data="flows", method="Hamilton", gaps="last"))  # China's 2006 gap
    assert "flows = flows.filter('l_nil_t_p_f3', Hamilton(), gaps='last')" in s.script()
    assert "gaps" not in Filter("y").to_code()  # the default, as before


def test_an_entity_whose_last_stretch_is_too_short_gets_no_trend_or_cycle():
    idx = pd.period_range("2000Q1", periods=40, freq="Q")
    a = pd.Series(np.sin(np.arange(40) / 3) + 0.1 * np.arange(40), index=idx)
    b = a.copy()
    b.iloc[30] = np.nan  # its last stretch: 9 quarters, too few for Hamilton's filter (more than 16)
    frame = pd.concat({"A": a, "B": b}, names=["country", "time"]).to_frame("y").reset_index()
    panel = Dataset.from_frame(frame, time="time", entity="country")
    out = panel.filter("y", Hamilton(), gaps="last")
    assert out.frame.loc["B", "y_cycle"].isna().all() and out.frame.loc["A", "y_cycle"].notna().sum() == 40 - 11
    with pytest.raises(Exception, match="needs more than 16 observations"):  # refused when no entity can be filtered
        Dataset.from_frame(frame[frame.country == "B"], time="time", entity="country").filter("y", Hamilton(), gaps="last")
    with pytest.raises(Exception, match="missing"):
        panel.filter("y", Hamilton())  # and the default still refuses the gap


# File > Refresh data...: in the order the datasets were first read

def test_refresh_reads_datasets_again_in_the_order_they_were_first_read(tmp_path):
    from pymetrix.commands import AddSeriesFrom, LoadData, Session

    other, target = tmp_path / "other.parquet", tmp_path / "target.parquet"
    annual = Dataset.from_frame(pd.DataFrame({"country": ["A", "A"], "year": ["2000", "2001"], "gdp": [1.0, 2.0]}),
                                entity="country", time="year", freq="Y")
    annual.write(str(other))
    _panel({"A": list(range(8))}).write(str(target))
    s = Session()
    s.run(LoadData(str(other), name="zz"))  # read first, though its name sorts last
    s.run(LoadData(str(target), name="aa"))
    s.run(AddSeriesFrom(data="aa", other="zz", series="gdp"))
    revised = Dataset.from_frame(pd.DataFrame({"country": ["A", "A"], "year": ["2000", "2001"], "gdp": [5.0, 6.0]}),
                                 entity="country", time="year", freq="Y")
    revised.write(str(other))
    s.refresh()
    assert s["aa"].frame["gdp"].tolist() == [5.0] * 4 + [6.0] * 4  # added from the refreshed zz
