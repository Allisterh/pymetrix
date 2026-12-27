"""The numbers behind the principal charts (issue #23): ``plot_data`` rebuilds each chart's data without drawing it
and without reading a formatted summary, and the values, dates, labels, missing cells, forecast boundaries and
quantile ordering are those the renderer draws (checked against matplotlib's artists). Display precision does not
touch them, a saved result keeps them, and a result made from confidential data exports no rows."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pymetrix as pm  # noqa: E402
from pymetrix import PlotData, load_result, plot_data, plot_kinds, save_result  # noqa: E402
from pymetrix.errors import NotFoundError  # noqa: E402
from _gallery import BUILDERS  # noqa: E402


@pytest.fixture(scope="module")
def heatmap():
    return BUILDERS["SurveillanceHeatmap"]()


@pytest.fixture(scope="module")
def fan():
    return BUILDERS["FanChart"]()


@pytest.fixture(scope="module")
def risk():
    return BUILDERS["AtRisk"]()


@pytest.fixture(scope="module")
def study():
    return BUILDERS["DisaggregationStudy"]()


@pytest.fixture(scope="module")
def debt_path():
    pytest.importorskip("pymetrix_fiscal")
    return BUILDERS["DebtPath"]()


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _axes(figure):
    """The panels' axes as drawn (colour bars left out)."""
    return [ax for ax in figure.to_matplotlib().axes if ax.get_label() != "<colorbar>"]


def _line(ax, label):
    found = [line for line in ax.get_lines() if line.get_label() == label]
    assert found, f"no line {label!r} among {[line.get_label() for line in ax.get_lines()]}"
    return found[0]


def _dates(values) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(np.asarray(values)))


# -- the heat map ----------------------------------------------------------------------------------------------------


def test_heatmap_data_are_the_values_drawn(heatmap):
    data = heatmap.plot_data()
    assert data.kind == "heatmap" and data.source == "SurveillanceHeatmap"
    expected = heatmap.values.astype(float).copy()
    expected.index = heatmap._shown(expected.index)
    pd.testing.assert_frame_equal(data.data, expected, check_exact=True, check_names=False, check_column_type=False)
    # the rows: what each is, as the result keeps it
    assert list(data.rows["name"]) == list(heatmap.values.index)
    assert dict(zip(data.rows["name"], data.rows["kind"])) == {r: heatmap.kinds[r] for r in heatmap.values.index}
    assert data.rows.loc[data.rows["name"] == "gy", "flipped"].item()
    assert set(data.series["units"]) == {heatmap.label}
    # matplotlib's image holds the same numbers, rows and dates
    ax = _axes(heatmap.plot())[0]
    image = ax.get_images()[0]
    np.testing.assert_array_equal(image.pymetrix_values, data.data.to_numpy(float))
    assert [t.get_text() for t in ax.get_yticklabels()] == [str(r) for r in data.data.index]
    assert isinstance(data.data.columns, pd.PeriodIndex) and list(data.data.columns) == list(heatmap.values.columns)


def test_heatmap_missing_cells_are_missing_not_zero(heatmap):
    data = heatmap.plot_data()
    mask = data.missing.to_numpy()
    np.testing.assert_array_equal(mask, heatmap.values.isna().to_numpy())
    if mask.any():  # each missing cell is hatched in the drawing, and no zero stands in for it
        ax = _axes(heatmap.plot())[0]
        hatched = [p for p in ax.patches if p.get_hatch()]
        assert len(hatched) == int(mask.sum())


def test_heatmap_group_and_latest(heatmap):
    group = next(iter(dict.fromkeys(heatmap.groups.values())))
    data = heatmap.plot_data(group=group)
    assert list(data.rows["group"]) == [group] * len(data.rows)
    latest = heatmap.plot_data("latest")
    np.testing.assert_array_equal(latest.data["latest"].to_numpy(float), heatmap.latest["normalised"].to_numpy(float))


# -- the fan chart ---------------------------------------------------------------------------------------------------


def test_fan_chart_data_match_the_drawing(fan):
    data = fan.plot_data(history=8)
    figure = fan.plot(history=8)
    ax = _axes(figure)[0]
    mode = data.columns(role="central")
    assert mode == ["mode"]
    line = _line(ax, "mode")
    np.testing.assert_array_equal(line.get_ydata(), data.data["mode"].dropna().to_numpy(float))
    assert list(_dates(line.get_xdata())) == list(data.data["mode"].dropna().index.to_timestamp())
    actual = _line(ax, "actual")
    np.testing.assert_array_equal(actual.get_ydata(), data.data["actual"].dropna().to_numpy(float))
    assert data.series.at["actual", "role"] == "history"
    # the forecast's mode and bands are the result's own numbers, past the last actual value
    after = data.data.loc[fan.parameters.index]
    np.testing.assert_array_equal(after["mode"].to_numpy(), fan.parameters["mode"].to_numpy())
    edges = fan.band_edges()
    for c in fan.coverages:
        pct = int(round(100 * c))
        np.testing.assert_array_equal(after[f"{pct}% lower"].to_numpy(), edges[f"lo{pct}"].to_numpy())
        np.testing.assert_array_equal(after[f"{pct}% upper"].to_numpy(), edges[f"hi{pct}"].to_numpy())
        assert data.series.at[f"{pct}% lower", "coverage"] == pytest.approx(c)
    # each band is drawn as a filled polygon between its edges
    fills = [c for c in ax.collections if c.get_label() in {f"{int(round(100 * c))}%" for c in fan.coverages}]
    assert len(fills) == len(fan.coverages)


def test_fan_chart_boundary_and_quantile_ordering(fan):
    data = fan.plot_data()
    assert data.forecast_start == str(fan.parameters.index[0])
    after = data.data.loc[fan.parameters.index]
    widest_first = sorted(fan.coverages, reverse=True)
    lower = [after[f"{int(round(100 * c))}% lower"] for c in widest_first]
    upper = [after[f"{int(round(100 * c))}% upper"] for c in widest_first]
    for wide, narrow in zip(lower, lower[1:]):
        assert (wide <= narrow + 1e-12).all()
    for wide, narrow in zip(upper, upper[1:]):
        assert (wide >= narrow - 1e-12).all()
    assert (lower[-1] <= after["mode"] + 1e-12).all() and (after["mode"] <= upper[-1] + 1e-12).all()
    # before the forecast: the history, and no band (the fan opens at the last actual value)
    before = data.data.loc[data.data.index < pd.Period(data.forecast_start)]
    assert before["actual"].notna().all()


def test_solution_fan_from_draws():
    from test_stochastic_simulation import SPAN, _data

    data = _data()
    fit = pm.Equation("y ~ y[-1]").fit(data)
    sol = pm.Model([fit]).solve(data, SPAN, draws=500, seed=1)
    out = sol.plot_data(variables=["y"], coverages=(0.5, 0.9))
    assert out.forecast_start == SPAN[0]
    bands = sol.bands((0.5, 0.9), ["y"])
    solved = out.data.loc[bands.index]
    np.testing.assert_array_equal(solved["forecast"].to_numpy(), bands["y"].to_numpy())
    np.testing.assert_array_equal(solved["90% lower"].to_numpy(), bands["y_lo90"].to_numpy())
    np.testing.assert_array_equal(solved["50% upper"].to_numpy(), bands["y_hi50"].to_numpy())
    assert out.series.at["90% lower", "quantile"] == pytest.approx(0.05)
    assert out.series.at["forecast", "quantile"] == 0.5
    assert (solved["90% lower"] <= solved["50% lower"]).all() and (solved["50% lower"] <= solved["forecast"]).all()
    assert (solved["forecast"] <= solved["50% upper"]).all() and (solved["50% upper"] <= solved["90% upper"]).all()
    assert ((out.marks["orientation"] == "vertical") & (out.marks["value"] == SPAN[0])).any()


def test_saved_solution_fan_round_trips(tmp_path):
    from test_stochastic_simulation import SPAN, _data

    data = _data()
    sol = pm.Model([pm.Equation("y ~ y[-1]").fit(data)]).solve(data, SPAN, draws=200, seed=2)
    saved = load_result(save_result(sol, tmp_path / "sol.pymxr"))
    assert "fan" in saved.plot_kinds
    live, back = sol.plot_data("fan"), saved.plot_data("fan")
    pd.testing.assert_frame_equal(back.data, live.data, check_exact=True, check_column_type=False, check_index_type=False)
    pd.testing.assert_frame_equal(back.series, live.series, check_dtype=False, check_index_type=False)
    assert back.forecast_start == live.forecast_start == SPAN[0]


# -- at-risk quantiles -------------------------------------------------------------------------------------------------


def test_at_risk_quantiles_match_the_drawing(risk):
    data = risk.plot_data()
    h = risk.horizons[-1]
    q = risk.quantiles(h)
    band = data.columns(role="lower")[0]
    np.testing.assert_array_equal(data.data[band].dropna().to_numpy(), q[risk.levels[0]].to_numpy())
    np.testing.assert_array_equal(data.data[data.columns(role="upper")[0]].dropna().to_numpy(), q[risk.levels[-1]].to_numpy())
    median = data.columns(role="median")[0]
    np.testing.assert_array_equal(data.data[median].dropna().to_numpy(), q[0.5].to_numpy())
    # the at-risk quantile is the fitted distribution's, which the result's at_risk table also reports
    at = data.columns(role="at risk")[0]
    assert data.series.at[at, "quantile"] == 0.05
    np.testing.assert_allclose(data.data[at].dropna().to_numpy(), risk.at_risk(h).iloc[:, 0].to_numpy(), rtol=0, atol=0)
    # ordering: the outer quantiles' band holds the median
    lo, hi = q[risk.levels[0]], q[risk.levels[-1]]
    assert (lo <= q[0.5]).all() and (q[0.5] <= hi).all()
    ax = _axes(risk.plot())[0]
    np.testing.assert_array_equal(_line(ax, "median").get_ydata(), q[0.5].to_numpy())
    assert list(_dates(_line(ax, "median").get_xdata())) == list(q.index.to_timestamp())
    assert data.series.loc[data.columns(role="density"), "units"].eq("density").all()


def test_at_risk_term_structure_kind(risk):
    assert plot_kinds(risk) == {"distribution": "plot", "term_structure": "plot_term_structure"}
    out = risk.plot_data("term_structure")
    assert out.series["role"].tolist() == ["at risk"]


# -- the fiscal decomposition -------------------------------------------------------------------------------------------


def test_fiscal_decomposition_bars_add_up_and_match(debt_path):
    data = debt_path.plot_data("decomposition")
    parts = data.columns(role="contribution")
    total = data.columns(role="total")
    assert total == ["change in debt"]
    np.testing.assert_allclose(data.data[parts].sum(axis=1).to_numpy(), data.data["change in debt"].to_numpy(), atol=1e-9)
    from pymetrix_fiscal.results import _label

    labels = _label(debt_path.style)
    whole = debt_path.decomposition()
    for column in parts:  # each bar is the result's own contribution, unrounded
        key = next(k for k, v in labels.items() if v == column)
        np.testing.assert_array_equal(data.data[column].to_numpy(), whole[key].to_numpy())
    left_out = [labels[c] for c in whole.columns if c in labels and labels[c] not in parts]
    for name in left_out:  # what the chart leaves out, the data say
        assert name in data.series.at[parts[0], "transformation"]
    assert set(data.series["units"]) == {"points of GDP"}
    # the stacked bars drawn have these heights
    ax = _axes(debt_path.plot_decomposition())[0]
    heights = sorted(round(p.get_height(), 12) for p in ax.patches if p.get_height() != 0)
    expected = sorted(round(v, 12) for v in data.data[parts].to_numpy().ravel() if v != 0)
    assert heights == expected


def test_fiscal_path_forecast_boundary(debt_path):
    data = debt_path.plot_data("path")
    assert data.forecast_start == str(debt_path.frame.index[0])
    assert data.series.at["Public debt: history", "role"] == "history"
    np.testing.assert_array_equal(data.data["Public debt: baseline"].dropna().to_numpy(), debt_path.debt.to_numpy())


# -- interpolation and disaggregation comparisons -----------------------------------------------------------------------


def test_disaggregation_comparison(study):
    data = study.plot_data()
    levels, rates = data.series["panel"].unique()
    actual = data.columns(role="actual", panel=levels)[0]
    np.testing.assert_array_equal(data.data[actual].dropna().to_numpy(), study.actual.to_numpy())
    for method in study.methods:
        level = data.columns(label=method, panel=levels)[0]
        rate = data.columns(label=method, panel=rates)[0]
        fit = study.fits[(method, study.scenarios[0].label, 0)]
        np.testing.assert_array_equal(data.data[level].dropna().to_numpy(), fit.series.to_numpy())
        assert data.series.at[rate, "transformation"] == "100 x log difference"
        rebuilt = 100 * np.log(data.data[level].dropna()).diff().dropna()
        np.testing.assert_allclose(data.data[rate].dropna().to_numpy(), rebuilt.to_numpy(), rtol=1e-14)
    axes = _axes(study.plot())
    np.testing.assert_array_equal(_line(axes[0], "actual").get_ydata(), study.actual.to_numpy())


def test_interpolation_against_low_frequency_and_average():
    fit = BUILDERS["FittedDisaggregation"]()
    data = fit.plot_data()
    spread = data.data["low-frequency, spread evenly"]
    assert data.series.at["low-frequency, spread evenly", "role"] == "low-frequency"
    yearly = spread.groupby(spread.index.year).sum()  # spread evenly, each year adds back to its annual value
    np.testing.assert_allclose(yearly.to_numpy(), np.asarray(fit.low_values, float)[: len(yearly)], rtol=1e-12)
    np.testing.assert_array_equal(data.data["disaggregated"].to_numpy(), fit.series.to_numpy())
    average = BUILDERS["DisaggregationAverage"]()
    out = average.plot_data()
    np.testing.assert_array_equal(out.data["average"].to_numpy(), average.series.to_numpy())
    assert set(out.columns(role="specification")) == {str(n) for n in average.fits}


# -- display precision, saving, confidentiality -------------------------------------------------------------------------


def test_display_precision_leaves_the_values_unchanged(heatmap, fan):
    before = heatmap.plot_data().data
    with pd.option_context("display.precision", 1, "display.float_format", "{:.1f}".format):
        during = heatmap.plot_data().data
        text = heatmap.table().to_markdown(digits=1)
    pd.testing.assert_frame_equal(before, during, check_exact=True)
    assert text  # the table was formatted at one decimal; its source values were not touched
    finite = before.to_numpy(float)[np.isfinite(before.to_numpy(float))]
    assert (np.abs(finite * 10 - np.round(finite * 10)) > 1e-9).any()  # unrounded: more than the decimal shown
    # the heat map writes each cell at its format; the data keep every digit
    ax = _axes(heatmap.plot())[0]
    shown = {t.get_text() for t in ax.texts}
    assert all("." not in s for s in shown if s)  # percentile ranks written as whole numbers
    narrow = fan.plot().with_options(ylim=(None, None))
    pd.testing.assert_frame_equal(PlotData.from_figure(narrow).data, fan.plot_data().data, check_exact=True)


@pytest.mark.parametrize("name", ["SurveillanceHeatmap", "FanChart", "AtRisk", "DisaggregationStudy"])
def test_saved_result_keeps_the_chart_data(tmp_path, name, request):
    result = BUILDERS[name]()
    path = save_result(result, tmp_path / "r.pymxr")
    saved = load_result(path)
    assert saved.plot_kinds == [k for k in plot_kinds(result) if k in saved.plot_kinds]
    for kind in saved.plot_kinds:
        live, back = result.plot_data(kind), saved.plot_data(kind)
        pd.testing.assert_frame_equal(back.data, live.data, check_exact=True, check_column_type=False, check_index_type=False)
        assert list(back.data.index) == list(live.data.index)
        pd.testing.assert_frame_equal(back.series, live.series, check_dtype=False, check_index_type=False)
        assert back.forecast_start == live.forecast_start and back.kind == live.kind
        assert back.provenance == json.loads(json.dumps(live.provenance, default=str))
        assert (back.rows is None) == (live.rows is None)
    assert plot_data(saved).kind == saved.plot_kinds[0]


def test_saved_result_refuses_options_rather_than_ignoring_them(tmp_path, fan):
    """A saved chart is the one drawn with no options: plot_data(saved, history=2) is refused, not the whole fan."""
    from pymetrix.errors import SpecificationError

    saved = load_result(save_result(fan, tmp_path / "fan.pymxr"))
    with pytest.raises(SpecificationError, match="history"):
        plot_data(saved, "fan", history=2)


def test_saved_debt_path_keeps_its_charts(tmp_path, debt_path):
    saved = load_result(save_result(debt_path, tmp_path / "dsa.pymxr"))
    assert saved.plot_kinds == ["path", "decomposition", "financing"]
    live, back = debt_path.plot_data("decomposition"), saved.plot_data("decomposition")
    pd.testing.assert_frame_equal(back.data, live.data, check_exact=True, check_index_type=False, check_column_type=False)
    assert dict(back.transformations) == dict(live.transformations)


def test_confidential_data_export_no_rows(tmp_path):
    mq = BUILDERS["SurveillanceHeatmap"].__globals__["_monthly_quarterly"]()
    monthly = mq[0].mark_confidential()
    hm = pm.surveillance_heatmap(monthly, ["pmi", "gr"], normalise="zscore", window=24, last=12)
    out = hm.plot_data()
    assert out.confidential and out.provenance["confidential"] is True
    for key in ("rows", "presample"):
        assert key not in out.provenance
    assert "rows" not in (out.provenance.get("dropped_rows") or {})
    exported = out.to_json()
    back = PlotData.from_dict(json.loads(exported))
    assert back.confidential and "rows" not in back.provenance
    saved = load_result(save_result(hm, tmp_path / "secret.pymxr")).plot_data()
    assert saved.confidential and "rows" not in saved.provenance
    # a result that names its rows in provenance has them left out of the export when confidential
    from pymetrix.chart_data import _provenance

    prov, secret = _provenance({"confidential": True, "rows": [["2001Q1", "2005Q4"]], "presample": 2,
                                "dropped_rows": {"by_reason": {"missing": 1}, "rows": [["outlet 7", "missing"]]}})
    assert secret and "rows" not in prov and "presample" not in prov and prov["dropped_rows"] == {"by_reason": {"missing": 1}}


# -- any result, and the shared preparation ---------------------------------------------------------------------------


def test_figure_data_and_plot_data_share_one_preparation(fan, risk):
    for figure in (fan.plot(), risk.plot()):
        # the same columns and values; plot_data puts dates in order where panels' dates differ
        drawn = figure.data()
        if isinstance(drawn.index, pd.PeriodIndex):
            drawn = drawn.sort_index()
        pd.testing.assert_frame_equal(PlotData.from_figure(figure).data, drawn, check_exact=True)


def test_any_result_with_plot_methods():
    fit = pm.Equation("c ~ y").fit(pm.Dataset.example("sample_macro"))
    kinds = plot_kinds(fit)
    assert "plot" in kinds
    out = plot_data(fit)
    assert out.kind == "plot" and out.data.shape[1] >= 1
    with pytest.raises(NotFoundError, match="its charts"):
        plot_data(fit, "nope")


def test_long_form(fan):
    data = fan.plot_data()
    long = data.to_frame()
    assert len(long) == data.data.size
    assert {"column", "role", "units", "x", "value"} <= set(long.columns)
    mode = long[long["column"] == "mode"]
    np.testing.assert_array_equal(mode["value"].to_numpy(), data.data["mode"].to_numpy())
