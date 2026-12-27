"""Simulated paths saved and read back (issues #20 and #23): a saved Paths or PathAggregation keeps every draw,
unrounded, with its label, so joint shocks stay paired across series; ``Paths.from_saved`` gives them back, and the
fan's numbers (point "central", bands "lower" and "upper" with their coverage) are saved with them. Synthetic data."""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from pymetrix import Constraints, Dataset, Paths, aggregate_paths, load_result, plot_data, plot_kinds, reconcile_paths, save_result
from pymetrix.errors import NotFoundError
from pymetrix.saved import result_bytes, result_from_bytes

Q = pd.period_range("2026Q1", periods=4, freq="Q")
LABELS = [f"scenario {k}" for k in (3, 0, 5, 1, 4, 2)]


def _reconciled() -> Paths:
    """Three series from labelled frames, one with its rows and columns reversed, reconciled so total = a + b."""
    rng = np.random.default_rng(11)
    a = pd.DataFrame(rng.normal(10, 1, (6, 4)), index=LABELS, columns=Q)
    b = pd.DataFrame(rng.normal(5, 1, (6, 4)), index=LABELS, columns=Q)
    total = a + b + rng.normal(0, 0.5, (6, 4))
    paths = Paths.from_draws({"a": a, "b": b.iloc[::-1, ::-1], "total": total}, seed=11)
    c = Constraints.from_identities(Dataset.from_frame(paths.mean()), ["total = a + b"])
    return reconcile_paths(paths, c)


def test_saved_paths_keep_each_draws_series_together(tmp_path):
    paths = _reconciled()
    back = Paths.from_saved(load_result(save_result(paths, tmp_path / "paths.pymxr")))
    assert back.draw_labels == paths.draw_labels == tuple(LABELS)
    assert list(back.index) == list(paths.index) and back.index.freqstr == "Q-DEC"
    assert back.names == paths.names and back.source == paths.source and back.seed == paths.seed
    np.testing.assert_array_equal(back.values, paths.values)  # unrounded
    np.testing.assert_array_equal(back.point, paths.point)
    for label in LABELS:
        gap = back.frame("total")[label] - back.frame("a")[label] - back.frame("b")[label]
        assert float(gap.abs().max()) < 1e-12
    assert back.check() < 1e-12 and back.G is not None
    agg = aggregate_paths(back, "Y", "sum")
    assert agg.labels == LABELS
    np.testing.assert_allclose(agg.frame("total").to_numpy(), agg.frame("a").to_numpy() + agg.frame("b").to_numpy(), atol=1e-12)


def test_a_saved_path_aggregation_gives_back_its_aggregated_draws(tmp_path):
    agg = aggregate_paths(_reconciled(), "Y", {"a": "sum", "b": "sum", "total": "sum"})
    saved = load_result(save_result(agg, tmp_path / "agg.pymxr"))
    assert [t for t, _ in saved.views][:5] == ["Summary", "Graph", "Coverage", "Mean", "Draws"]
    back = Paths.from_saved(saved)
    assert back.labels == LABELS and list(back.index) == list(agg.paths.index)
    np.testing.assert_array_equal(back.values, agg.paths.values)
    np.testing.assert_array_equal(back.point, agg.paths.point)
    assert saved.record["aggregation"]["rules"] == {"a": "sum", "b": "sum", "total": "sum"}


def test_numbered_and_numeric_ids_come_back_as_text_ids(tmp_path):
    arrays = Paths.from_draws({"x": np.arange(6.0).reshape(2, 3) / 3}, Q[:3])
    back = Paths.from_saved(save_result(arrays, tmp_path / "a.pymxr"))  # a path is read too
    assert back.draw_ids == ("draw 1", "draw 2") == back.draw_labels
    np.testing.assert_array_equal(back.values, arrays.values)
    frame = pd.DataFrame(np.arange(6.0).reshape(2, 3) / 7, index=[2027, 2031], columns=Q[:3])
    back = Paths.from_saved(save_result(Paths.from_draws({"x": frame}), tmp_path / "b.pymxr"))
    assert back.draw_ids == ("2027", "2031")  # IDs are text (issue #24)
    np.testing.assert_array_equal(back.frame("x").to_numpy(), frame.to_numpy().T)


def test_status_weights_kind_and_units_survive_saving(tmp_path):
    values = np.array([[1.0, 2.0, 3.0], [np.nan, np.nan, np.nan], [0.1, 0.2, 0.3]]) / 3
    paths = Paths.from_draws({"shock": values}, Q[:3], kind="innovations", units={"shock": "per cent"},
                             draw_ids=["k7", "k2", "k9"], status=["ok", "failed", "ok"], weights=[0.5, 0.25, 0.25])
    back = Paths.from_saved(save_result(paths, tmp_path / "s.pymxr"))
    assert back.draw_ids == ("k7", "k2", "k9") and back.status == ("ok", "failed", "ok")
    np.testing.assert_array_equal(back.weights, paths.weights)
    assert back.kind == "innovations" and back.units == {"shock": "per cent"}
    np.testing.assert_array_equal(back.values, paths.values)  # the failed draw's missing values stay missing, in place
    np.testing.assert_array_equal(back.point, paths.point)


def test_the_fan_has_central_lower_and_upper_with_their_coverage():
    paths = _reconciled()
    assert plot_kinds(paths) == {"fan": "plot"}
    out = plot_data(paths)
    s = out.series
    assert set(s.loc[s["panel"] == "a", "role"]) == {"central", "lower", "upper"}
    assert s.at["a: a", "role"] == "central"
    assert s.at["a: 90% lower", "coverage"] == 0.9 and s.at["a: 50% upper", "coverage"] == 0.5
    assert s.at["a: 90% lower", "quantile"] == pytest.approx(0.05)
    q = paths.quantiles((0.05, 0.95), name="a")
    np.testing.assert_array_equal(out.data["a: 90% lower"].to_numpy(), q[0.05].to_numpy())
    np.testing.assert_array_equal(out.data["a: a"].to_numpy(), paths.point[:4])
    agg = paths.aggregate("Y", "sum")
    assert set(plot_data(agg).series["role"]) == {"central", "lower", "upper"}


@pytest.mark.parametrize("which", ["paths", "aggregation"])
def test_the_saved_copy_keeps_the_fan_data(tmp_path, which):
    result = _reconciled() if which == "paths" else _reconciled().aggregate("Y", "sum")
    saved = load_result(save_result(result, tmp_path / "r.pymxr"))
    assert saved.plot_kinds == ["fan"]
    live, back = result.plot_data("fan"), saved.plot_data("fan")
    pd.testing.assert_frame_equal(back.data, live.data, check_exact=True, check_column_type=False, check_index_type=False)
    pd.testing.assert_frame_equal(back.series, live.series, check_dtype=False, check_index_type=False)


def test_a_file_saved_before_the_draws_were_kept_still_opens():
    """An older file (no record, no Draws view) opens as before; from_saved says what it lacks."""
    blob = result_bytes(_reconciled(), "old")
    old = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(blob)) as z, zipfile.ZipFile(old, "w") as out:
        manifest = json.loads(z.read("manifest.json"))
        manifest["views"] = [v for v in manifest["views"] if v["title"] != "Draws"]
        manifest.pop("charts", None)
        for name in z.namelist():
            if name not in ("record.json", "manifest.json") and not name.startswith("charts/"):
                out.writestr(name, z.read(name))
        out.writestr("manifest.json", json.dumps(manifest))
    saved = result_from_bytes(old.getvalue(), name="old")
    assert saved.kind == "Paths" and "Summary" in [t for t, _ in saved.views]
    with pytest.raises(NotFoundError, match="holds no paths"):
        Paths.from_saved(saved)
