"""Filling the ragged edge from the other series published in the same period (pymetrix.nowcast.fill_edge_cross,
IMFNow's imputation): each regression cell against statsmodels' OLS on the same rows and regressors; the clip to the
series' range; the last published value where no regressor is published or the rows are too few; fills never used as
regressors; and the dialog."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.errors import SpecificationError
from pymetrix.nowcast import cross_edge_fills, fill_edge_cross

sm = pytest.importorskip("statsmodels.api")


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(1)
    n = 120
    f = rng.normal(size=n)
    idx = pd.period_range("2015-01", periods=n, freq="M", name="time")
    df = pd.DataFrame({"a": f + 0.3 * rng.normal(size=n), "b": 2 * f + 0.5 * rng.normal(size=n), "c": -f + 0.4 * rng.normal(size=n),
                       "d": rng.normal(size=n)}, index=idx)
    df.loc[idx[-2]:, "a"] = np.nan
    df.loc[idx[-3]:, "b"] = np.nan
    df.loc[idx[-1]:, ["c", "d"]] = np.nan
    df.loc[idx[-2], "c"] = 9.0  # published far out of line: a's and b's fills on it in 2024-11 leave their ranges
    return Dataset.from_frame(df)


@pytest.mark.reference("Dataset.fill_edge_cross", ref="statsmodels OLS", what="each fill: the regression on the series published in that period, "
                       "fitted on the earlier complete rows", tol="1e-10")
def test_each_fill_is_an_ols_prediction_from_the_published_series(panel):
    df = panel.frame
    fills = cross_edge_fills(panel, clip=False)
    regression = fills[fills["how"] == "regression"]
    assert len(regression) == 3
    for row in regression.itertuples(index=False):
        used = row.regressors.split(", ")
        last = df[row.series].last_valid_index()
        block = df.loc[:last, [row.series, *used]].dropna()
        ols = sm.OLS(block[row.series], sm.add_constant(block[used])).fit()
        expected = ols.params["const"] + df.loc[row.period, used].to_numpy(float) @ ols.params[used].to_numpy()
        assert row.value == pytest.approx(expected, abs=1e-10) and row.rows == len(block)
        assert all(pd.notna(df.loc[row.period, p]) for p in used)  # published figures only
    assert set(fills.loc[fills["series"] == "b", "regressors"].iloc[:2]) == {"a, c, d", "c, d"}  # a's 2024-11 fill is not a predictor
    filled = fill_edge_cross(panel, clip=False)
    for row in fills.itertuples(index=False):
        assert filled.frame.loc[row.period, row.series] == row.value
    published = df.notna().to_numpy()
    assert np.array_equal(filled.frame.to_numpy()[published], df.to_numpy()[published])  # published values kept
    assert filled.frame.notna().all().all()


def test_fills_are_clipped_to_the_range_of_the_regression_rows(panel):
    df = panel.frame
    clipped = cross_edge_fills(panel)
    free = cross_edge_fills(panel, clip=False)
    for c, f in zip(clipped.itertuples(index=False), free.itertuples(index=False)):
        if c.how == "regression, clipped":
            y = df.loc[:df[c.series].last_valid_index(), [c.series, *c.regressors.split(", ")]].dropna()[c.series]
            assert c.value == pytest.approx(np.clip(f.value, y.min(), y.max())) and not y.min() <= f.value <= y.max()
        else:
            assert c.value == f.value
    assert "regression, clipped" in set(clipped["how"])


def test_the_last_published_value_where_no_fit_can_be_made(panel):
    df = panel.frame
    fills = cross_edge_fills(panel).set_index(["series", "period"])
    last = pd.Period("2024-12", "M")
    for name in "abcd":  # nothing is published in the last month
        assert fills.loc[(name, last), "how"] == "last value"
        assert fills.loc[(name, last), "value"] == df[name].dropna().iloc[-1]
    few = cross_edge_fills(panel, names=["a"], min_df=200)
    assert set(few["how"]) == {"last value"} and (few["rows"] == 0).all()
    only = cross_edge_fills(panel, names=["b"], regressors=["d"])
    assert set(only.loc[only["how"] != "last value", "regressors"]) == {"d"}


def test_settings_are_refused(panel):
    with pytest.raises(SpecificationError, match="no series 'z'"):
        cross_edge_fills(panel, names=["z"])
    with pytest.raises(SpecificationError, match="min_df"):
        cross_edge_fills(panel, min_df=0)


def test_through_extends_the_data_and_the_method_is_on_the_dataset(panel):
    filled = panel.fill_edge_cross(through="2025-02")
    assert str(filled.frame.index[-1]) == "2025-02" and filled.frame.loc["2025-01":].notna().all().all()
    pd.testing.assert_frame_equal(panel.fill_edge_cross().frame, fill_edge_cross(panel).frame)


def test_the_dialog_records_a_call_that_replays(panel):
    from pymetrix.commands import Session
    from pymetrix.commands.nowcast import FillEdge

    session = Session()
    session.objects["data"] = panel
    dialog = FillEdge(method="cross", regressors="c, d", clip=False, name="crossed")
    assert dialog.validate(session) == []
    session.run(dialog)
    code = session.history[-1].code
    assert code == "crossed = data.fill_edge_cross(regressors=['c', 'd'], clip=False)"
    namespace = dict(session.namespace) | {"data": panel}
    exec(code, namespace)
    pd.testing.assert_frame_equal(namespace["crossed"].frame, session["crossed"].frame)
    assert FillEdge(method="cross", regressors="z").validate(session) == ["no series 'z' in data"]
    session.run(FillEdge(name="ar"))
    assert session.history[-1].code == "ar = data.fill_edge()"  # the autoregression as before
