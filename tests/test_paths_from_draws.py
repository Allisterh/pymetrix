"""Paths.from_draws lines up labelled draws by their labels, not by position (issue #20): a frame whose draws or
periods come in another order is reordered to the first frame's, and frames whose labels differ are refused with
the series and the axis named. Arrays are still taken by position."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix.errors import SpecificationError
from pymetrix.paths import Paths

Q = pd.period_range("2026Q1", periods=3, freq="Q")


def _x() -> pd.DataFrame:
    return pd.DataFrame([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], index=["a", "b"], columns=Q)


def _y_matches_x(p: Paths) -> None:
    """Every cell of y is ten times the same draw's and period's x."""
    np.testing.assert_array_equal(p.frame("y").to_numpy(), 10 * p.frame("x").to_numpy())
    np.testing.assert_array_equal(p.frame("x").to_numpy(), _x().to_numpy().T)


def test_the_reproducer_from_issue_20():
    x = pd.DataFrame([[1, 2], [3, 4]], index=["a", "b"], columns=pd.period_range("2026Q1", periods=2, freq="Q"))
    y = (10 * x).iloc[::-1, ::-1]
    p = Paths.from_draws({"x": x, "y": y})
    np.testing.assert_array_equal(p.values[0], [1, 2, 10, 20])
    np.testing.assert_array_equal(p.values[1], [3, 4, 30, 40])


@pytest.mark.parametrize("rows, cols", [(True, False), (False, True), (True, True)])
def test_reordered_draws_or_periods_are_lined_up(rows, cols):
    y = 10 * _x()
    if rows:
        y = y.iloc[::-1]
    if cols:
        y = y.iloc[:, [2, 0, 1]]
    _y_matches_x(Paths.from_draws({"x": _x(), "y": y}))


def test_columns_as_strings_or_timestamps_are_read_as_periods():
    y = 10 * _x()
    y.columns = [str(c) for c in y.columns]
    _y_matches_x(Paths.from_draws({"x": _x(), "y": y.iloc[:, ::-1]}))


def test_an_explicit_index_orders_the_periods():
    order = Q[[2, 0, 1]]
    p = Paths.from_draws({"x": _x(), "y": 10 * _x()}, order)
    assert list(p.index) == list(order)
    np.testing.assert_array_equal(p.frame("x").to_numpy(), _x()[order].to_numpy().T)
    np.testing.assert_array_equal(p.frame("y").to_numpy(), 10 * p.frame("x").to_numpy())


@pytest.mark.parametrize("change, match", [
    (lambda f: f.drop(columns=Q[2]), r"y: the periods \(columns\) are not the same.*missing 2026Q3"),
    (lambda f: f.assign(**{"extra": 0.0}), r"y: the periods \(columns\) are not|y: the columns are the periods"),
    (lambda f: f.rename(index={"b": "c"}), r"y: the draws \(rows\) are not the same.*extra c.*missing b"),
    (lambda f: f.drop(index="b"), r"y: the draws \(rows\) are not the same.*missing b"),
    (lambda f: pd.concat([f, f.iloc[[0]]]), r"y: the draws \(rows\) repeat a"),
    (lambda f: f.set_axis(Q[[0, 0, 1]], axis=1), r"y: the periods \(columns\) repeat 2026Q1"),
])
def test_frames_whose_labels_differ_are_refused_naming_the_series_and_axis(change, match):
    with pytest.raises(SpecificationError, match=match):
        Paths.from_draws({"x": _x(), "y": change(10 * _x())})


def test_another_frequency_or_an_index_the_frames_lack_is_refused():
    monthly = 10 * _x()
    monthly.columns = pd.period_range("2026-01", periods=3, freq="M")
    with pytest.raises(SpecificationError, match="y: the periods are M"):
        Paths.from_draws({"x": _x(), "y": monthly})
    with pytest.raises(SpecificationError, match=r"x: the periods \(columns\) are not the same"):
        Paths.from_draws({"x": _x(), "y": 10 * _x()}, pd.period_range("2027Q1", periods=3, freq="Q"))


def test_frames_and_arrays_together_are_refused():
    with pytest.raises(SpecificationError, match="not both: y is an array"):
        Paths.from_draws({"x": _x(), "y": 10 * _x().to_numpy()})


def test_arrays_are_still_taken_by_position():
    a = _x().to_numpy()
    p = Paths.from_draws({"x": a, "y": a[::-1]}, Q)
    np.testing.assert_array_equal(p.values[0], [1, 2, 3, 4, 5, 6])  # y's first row, by position
    with pytest.raises(SpecificationError, match="index"):
        Paths.from_draws({"x": a})


def test_a_labelled_point_is_lined_up_and_an_array_point_is_positional():
    point = {"x": pd.Series([7.0, 8.0, 9.0], index=Q)[::-1], "y": np.array([70.0, 80.0, 90.0])}
    p = Paths.from_draws({"x": _x(), "y": 10 * _x()}, point=point)
    np.testing.assert_array_equal(p.point, [7, 8, 9, 70, 80, 90])
    with pytest.raises(SpecificationError, match="point has no values for y"):
        Paths.from_draws({"x": _x(), "y": 10 * _x()}, point={"x": point["x"]})
    with pytest.raises(SpecificationError, match="x: point's periods"):
        Paths.from_draws({"x": _x(), "y": 10 * _x()}, point={"x": point["x"].iloc[:2], "y": point["y"]})


def test_the_inputs_are_not_changed():
    x, y = _x(), (10 * _x()).iloc[::-1, ::-1]
    x0, y0 = x.copy(), y.copy()
    Paths.from_draws({"x": x, "y": y})
    pd.testing.assert_frame_equal(x, x0)
    pd.testing.assert_frame_equal(y, y0)


def test_repeated_draw_labels_in_the_first_frame_are_refused():
    """The first frame sets the draws' order: its own labels must each come once, or the pairing is ambiguous."""
    x = pd.concat([_x(), _x().iloc[[0]]])
    with pytest.raises(SpecificationError, match=r"x: the draws \(rows\) repeat a"):
        Paths.from_draws({"x": x, "y": 10 * x})
    with pytest.raises(SpecificationError, match=r"x: the draws \(rows\) repeat a"):
        Paths.from_draws({"x": x})
