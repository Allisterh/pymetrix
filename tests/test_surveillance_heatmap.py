"""Surveillance heatmaps (pymetrix.heatmap): the normalised values against hand computations and the formula
functions, flips, groups and composites (the PCA composite against the package's PCA), cluster ordering against
scipy's leaves order, mixed frequencies, the latest snapshot, regime bands, the figure's options, the saved spec
redrawn on newer data, and reports with coloured cells."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, SurveillanceSpec, kmeans, surveillance_heatmap
from pymetrix.errors import PyMetrixError
from pymetrix.heatmap import normalise


def _monthly(n: int = 120, seed: int = 5) -> Dataset:
    rng = np.random.default_rng(seed)
    index = pd.period_range("2010-01", periods=n, freq="M", name="time")
    common = rng.standard_normal(n).cumsum() * 0.3
    frame = pd.DataFrame({"ip": common + rng.standard_normal(n), "retail": common + rng.standard_normal(n),
                          "pmi": 50 + 2 * common + rng.standard_normal(n), "unemp": 5 - common + 0.5 * rng.standard_normal(n),
                          "spread": np.round(1 + 0.5 * rng.standard_normal(n), 1)}, index=index)
    frame.iloc[40, 1] = np.nan
    return Dataset.from_frame(frame)


def _quarterly(n: int = 40, seed: int = 6) -> Dataset:
    rng = np.random.default_rng(seed)
    index = pd.period_range("2010Q1", periods=n, freq="Q", name="time")
    return Dataset.from_frame(pd.DataFrame({"gy": 2 + rng.standard_normal(n)}, index=index))


NAMES = ["ip", "retail", "pmi", "unemp", "spread"]


# -- normalising -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("method, window, formula", [("zscore", 24, "movzscore({}, 24)"), ("robust_zscore", 12, "movrzscore({}, 12)"),
                                                     ("pctrank", 36, "movpctrank({}, 36)"), ("zscore", None, "expzscore({})"),
                                                     ("robust_zscore", None, "exprzscore({})"), ("pctrank", None, "exppctrank({})")])
def test_normalised_values_are_the_formula_functions(method, window, formula):
    data = _monthly()
    got = normalise(data, series=NAMES, method=method, window=window)
    for name in NAMES:
        want = data.eval(formula.format(name))
        np.testing.assert_allclose(got[name].to_numpy(), want.to_numpy(), atol=1e-12, equal_nan=True, err_msg=name)


@pytest.mark.reference("surveillance_heatmap", ref="hand calculation (z-scores, percentiles)",
                       what="normalised values", tol="1e-12")
def test_normalised_values_by_hand():
    from scipy import stats

    data = _monthly()
    x = data.frame["spread"]
    z = normalise(data, series=["spread"], method="zscore", window=10)["spread"]
    t = 50
    w = x.iloc[t - 9: t + 1]
    assert z.iloc[t] == pytest.approx((x.iloc[t] - w.mean()) / w.std(ddof=1), abs=1e-12)
    # against a fixed reference span: its mean and standard deviation for every date
    ref = x.loc["2012-01":"2014-12"]
    zr = normalise(data, series=["spread"], method="zscore", reference=("2012", "2014"))["spread"]
    np.testing.assert_allclose(zr.to_numpy(), ((x - ref.mean()) / ref.std(ddof=1)).to_numpy(), atol=1e-12)
    rr = normalise(data, series=["spread"], method="robust_zscore", reference=("2012-01", "2014-12"))["spread"]
    mad = np.median(np.abs(ref - ref.median()))
    np.testing.assert_allclose(rr.to_numpy(), ((x - ref.median()) / (1.482602218505602 * mad)).to_numpy(), atol=1e-12)
    pr = normalise(data, series=["spread"], method="pctrank", reference=("2012", "2014"))["spread"]
    np.testing.assert_allclose(pr.to_numpy(), [stats.percentileofscore(ref, v, kind="mean") for v in x], atol=1e-12)
    # gaps: from the HP filter's trend, Hamilton's, and a trailing mean
    hp = normalise(data, series=["pmi"], method="gap")["pmi"]
    np.testing.assert_allclose(hp.to_numpy(), data.filter("pmi", __import__("pymetrix").HP()).frame["pmi_cycle"].to_numpy(), atol=1e-10)
    ham = normalise(data, series=["pmi"], method="gap", gap_filter="hamilton")["pmi"]
    np.testing.assert_allclose(ham.to_numpy(), data.filter("pmi", __import__("pymetrix").Hamilton()).frame["pmi_cycle"].to_numpy(),
                               atol=1e-10, equal_nan=True)
    mean = normalise(data, series=["pmi"], method="gap", window=6, gap_filter="mean")["pmi"]
    np.testing.assert_allclose(mean.to_numpy(), (data.frame["pmi"] - data.eval("movavg(pmi, 6)")).to_numpy(), atol=1e-12, equal_nan=True)
    assert normalise(data, series=["pmi"], method="level")["pmi"].equals(data.frame["pmi"])


def test_flips_invert_the_sign_or_the_rank():
    data = _monthly()
    plain = surveillance_heatmap(data, NAMES, normalise="zscore", window=24)
    flipped = surveillance_heatmap(data, NAMES, normalise="zscore", window=24, higher_is_worse={"pmi": False, "ip": False})
    for name in NAMES:
        sign = -1 if name in ("pmi", "ip") else 1
        np.testing.assert_allclose(flipped.values.loc[name].to_numpy(), sign * plain.values.loc[name].to_numpy(), equal_nan=True)
    ranks = surveillance_heatmap(data, NAMES, normalise="pctrank", window=24)
    as_list = surveillance_heatmap(data, NAMES, normalise="pctrank", window=24, higher_is_worse=["retail", "unemp", "spread"])
    np.testing.assert_allclose(as_list.values.loc["pmi"].to_numpy(), 100 - ranks.values.loc["pmi"].to_numpy(), equal_nan=True)
    np.testing.assert_allclose(as_list.values.loc["unemp"].to_numpy(), ranks.values.loc["unemp"].to_numpy(), equal_nan=True)
    assert "Flipped (higher is better): ip, pmi." in flipped.latest_table().notes
    assert flipped.raw.loc["pmi"].equals(plain.raw.loc["pmi"])  # the readings are never flipped


def test_groups_and_the_equal_composite():
    data = _monthly()
    groups = {"activity": ["ip", "retail", "pmi"], "labour": ["unemp"], "financial": ["spread"]}
    hm = surveillance_heatmap(data, NAMES, normalise="zscore", window=24, groups=groups, higher_is_worse={"ip": False, "retail": False, "pmi": False})
    assert list(hm.values.index) == ["activity (average)", "ip", "retail", "pmi", "labour (average)", "unemp",
                                     "financial (average)", "spread", "Composite"]
    z = normalise(data, series=NAMES, method="zscore", window=24)
    z[["ip", "retail", "pmi"]] *= -1
    activity = z[["ip", "retail", "pmi"]].mean(axis=1)  # skipping a missing value
    np.testing.assert_allclose(hm.history["activity (average)"].to_numpy(), activity.to_numpy(), equal_nan=True)
    composite = pd.concat([activity, z["unemp"], z["spread"]], axis=1).mean(axis=1)
    np.testing.assert_allclose(hm.history["Composite"].to_numpy(), composite.to_numpy(), equal_nan=True)
    assert hm.kinds["Composite"] == "composite" and hm.groups["unemp"] == "labour"
    assert hm.weights["spread"] == pytest.approx(1 / 3) and hm.weights.sum() == pytest.approx(1.0)
    layer = hm.plot().panels[0].layers[0]
    assert layer.separators == (4, 6, 8)  # lines between the groups and above the composite


def test_the_pca_composite_is_the_packages_first_component():
    from pymetrix import PCA

    data = _monthly()
    hm = surveillance_heatmap(data, NAMES, normalise="zscore", window=24, composite="pca", higher_is_worse={"unemp": False})
    z = normalise(data, series=NAMES, method="zscore", window=24)
    z["unemp"] *= -1
    pca = PCA(NAMES, n=1).fit(Dataset.from_frame(z.dropna()))
    weights = pca.loadings["pc1"] / pca.loadings["pc1"].sum()
    np.testing.assert_allclose(hm.weights.to_numpy(), weights.to_numpy(), rtol=1e-12)
    complete = z.dropna()
    np.testing.assert_allclose(hm.history["Composite"].loc[complete.index].to_numpy(), (complete @ weights).to_numpy(), rtol=1e-10)
    # proportional to the first component's scores up to the centring of PCA's standardisation
    scores = pca.scores["pc1"]
    assert np.corrcoef(scores, (((complete - complete.mean()) / complete.std()) @ pca.loadings["pc1"]))[0, 1] == pytest.approx(1.0)
    # a period with a missing series: the weights of those observed, scaled to add up to one
    t = data.frame.index[40]
    seen = [n for n in NAMES if np.isfinite(z.loc[t, n])]
    assert hm.history.loc[t, "Composite"] == pytest.approx(float((z.loc[t, seen] * weights[seen]).sum() / weights[seen].sum()))


@pytest.mark.reference("surveillance_heatmap", ref="scipy.cluster.hierarchy leaves_list",
                       what="series order", tol="exact")
def test_cluster_order_is_scipys_leaves_order():
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    data = _monthly()
    hm = surveillance_heatmap(data, NAMES, normalise="zscore", window=24, order="cluster", last=60, dendrogram=True)
    shown = hm.history.iloc[-60:][NAMES]
    tree = linkage(squareform(1 - shown.corr().to_numpy(), checks=False), "average")
    assert list(hm.values.index) == [NAMES[i] for i in leaves_list(tree)]
    np.testing.assert_allclose(hm.linkage, tree)
    assert hm.dendrogram().style[-1].props["kwargs"]["labels"] == tuple(hm.values.index)  # its leaves in the rows' order
    grouped = surveillance_heatmap(data, NAMES, normalise="zscore", window=24, order="cluster",
                                   groups={"a": ["spread", "ip", "retail", "pmi"], "b": ["unemp"]})
    inside = grouped.history.iloc[:, :0]  # the order within the group a: scipy's on its four series
    sub = ["spread", "ip", "retail", "pmi"]
    tree_a = linkage(squareform(1 - grouped.history[sub].corr().to_numpy(), checks=False), "average")
    assert list(grouped.values.index)[1:5] == [sub[i] for i in leaves_list(tree_a)] and inside.empty


def test_span_and_last_cut_the_dates_not_the_history():
    data = _monthly()
    full = surveillance_heatmap(data, NAMES, normalise="pctrank", window=36)
    cut = surveillance_heatmap(data, NAMES, normalise="pctrank", window=36, span=(None, "2018-12"), last=12)
    assert [str(c) for c in cut.values.columns] == [str(p) for p in pd.period_range("2018-01", "2018-12", freq="M")]
    pd.testing.assert_frame_equal(cut.values, full.values.loc[:, cut.values.columns])
    assert cut.latest.loc["ip", "date"] == "2018-12"


def test_the_latest_snapshot():
    data = _monthly()
    hm = surveillance_heatmap(data, NAMES, normalise="zscore", window=24, changes=(1, 3, 12))
    latest = hm.latest
    z = hm.history
    for name in NAMES:
        assert latest.loc[name, "normalised"] == pytest.approx(z[name].iloc[-1])
        assert latest.loc[name, "value"] == pytest.approx(data.frame[name].iloc[-1])
        assert latest.loc[name, "change over 3"] == pytest.approx(z[name].iloc[-1] - z[name].iloc[-4])
        assert latest.loc[name, "change over 12"] == pytest.approx(z[name].iloc[-1] - z[name].iloc[-13])
    table = hm.latest_table()
    assert table.columns == ["date", "value", "normalised", "change over 1", "change over 3", "change over 12"]
    assert table.fills is not None and table.fills[0][2].startswith("#") and table.fills[0][0] is None
    fig = hm.latest_plot()
    assert fig.panels[0].layers[0].values.shape == (5, 1) and fig.panels[0].layers[0].annotate


def test_mixed_frequencies_on_one_calendar():
    monthly, quarterly = _monthly(), _quarterly()
    quarterly = quarterly.with_info("gy", release_lag=30)
    q = quarterly.frame["gy"]
    for fill in ("repeat", "once", "latest"):
        hm = surveillance_heatmap([monthly, quarterly], ["ip", "gy"], normalise="level", fill=fill)
        gy = hm.raw.loc["gy"]
        assert gy.index.freqstr.startswith("M")
        if fill == "repeat":  # each month of a quarter shows the quarter's value
            assert gy[pd.Period("2011-04", "M")] == gy[pd.Period("2011-06", "M")] == q[pd.Period("2011Q2", "Q")]
        elif fill == "once":  # only in the quarter's last month
            assert np.isnan(gy[pd.Period("2011-04", "M")]) and gy[pd.Period("2011-06", "M")] == q[pd.Period("2011Q2", "Q")]
        else:  # published 30 days after the quarter ends (late July), the latest known until the next
            assert gy[pd.Period("2011-06", "M")] == q[pd.Period("2011Q1", "Q")]
            assert gy[pd.Period("2011-07", "M")] == gy[pd.Period("2011-09", "M")] == q[pd.Period("2011Q2", "Q")]
    # a release calendar dates the readings it lists by their release day, the lag the rest, as as_of does
    from pymetrix import ReleaseCalendar

    calendar = ReleaseCalendar.from_table(pd.DataFrame({"series": ["gy", "gy"], "period": ["2011Q1", "2011Q2"],
                                                        "date": ["2011-05-20", "2011-08-03"]}))
    dated = surveillance_heatmap([monthly, quarterly], ["ip", "gy"], normalise="level", fill="latest", calendar=calendar).raw.loc["gy"]
    assert dated[pd.Period("2011-04", "M")] == q[pd.Period("2010Q4", "Q")]  # Q1 not out until 20 May
    assert dated[pd.Period("2011-05", "M")] == dated[pd.Period("2011-07", "M")] == q[pd.Period("2011Q1", "Q")]
    assert dated[pd.Period("2011-08", "M")] == q[pd.Period("2011Q2", "Q")]  # 3 August, not late July
    assert dated[pd.Period("2011-12", "M")] == gy[pd.Period("2011-12", "M")]  # Q3 is not listed: the 30-day lag
    for when in ("2011-04-30", "2011-07-31", "2011-08-31"):  # the column for a month holds what as_of that month's end knows
        known = quarterly.as_of(when, calendar=calendar).frame["gy"].dropna()
        assert dated[pd.Period(when[:7], "M")] == known.iloc[-1]
    spec = SurveillanceSpec(["ip", "gy"], normalise="level", fill="latest")
    assert spec.draw([monthly, quarterly], calendar=calendar).raw.loc["gy"].equals(dated)
    assert spec.draw([monthly, quarterly], calendar=calendar).provenance.method["release calendar"]
    with pytest.raises(PyMetrixError, match="fill='latest'"):
        surveillance_heatmap([monthly, quarterly], ["ip", "gy"], normalise="level", fill="repeat", calendar=calendar)
    with pytest.raises(PyMetrixError, match="ReleaseCalendar"):
        surveillance_heatmap([monthly, quarterly], ["ip", "gy"], normalise="level", fill="latest", calendar="calendar")
    # normalised at its own frequency: a 24-month window is 8 quarters for gy
    hm = surveillance_heatmap([monthly, quarterly], ["ip", "gy"], normalise="zscore", window=24, fill="once")
    own = quarterly.eval("movzscore(gy, 8)")
    assert hm.history.loc[pd.Period("2015-12", "M"), "gy"] == pytest.approx(own[pd.Period("2015Q4", "Q")])
    # a quarterly calendar: monthly series converted down (their average)
    hq = surveillance_heatmap([monthly, quarterly], ["ip", "gy"], normalise="level", frequency="Q")
    assert hq.raw.loc["ip", pd.Period("2011Q1", "Q")] == pytest.approx(monthly.frame["ip"].loc["2011-01":"2011-03"].mean())


def test_regime_bands():
    data = _monthly()
    km = kmeans(data, ["ip", "pmi", "unemp"], k=3)
    recession = (data.frame["ip"] < data.frame["ip"].quantile(0.2)).astype(float).rename("recession")
    data = data.with_series(recession=recession)
    hm = surveillance_heatmap(data, NAMES, normalise="zscore", window=24, last=36, regimes={"clusters": km, "recession": "recession"})
    bands = hm.bands
    assert list(bands.index) == ["clusters", "recession"] and list(bands.columns) == list(hm.values.columns)
    np.testing.assert_allclose(bands.loc["clusters"].to_numpy(), km.labels.reindex(hm.values.columns).to_numpy(float), equal_nan=True)
    np.testing.assert_allclose(bands.loc["recession"].to_numpy(), recession.reindex(hm.values.columns).to_numpy())
    layer = hm.plot().panels[0].layers[0]
    assert layer.bands is bands and layer.hatch == "///"
    # a quarterly regime on a monthly calendar: each month its quarter's
    q = pd.Series([1.0, 2.0] * 20, index=pd.period_range("2010Q1", periods=40, freq="Q"), name="state")
    one = surveillance_heatmap(data, NAMES, normalise="zscore", window=24, regimes=q)
    assert one.bands.loc["state", pd.Period("2010-05", "M")] == 2.0
    with pytest.raises(PyMetrixError, match="no clusters by date"):
        surveillance_heatmap(data, NAMES, regimes=kmeans(data, NAMES, k=2, by="series"))


def test_the_figure_and_its_options():
    from pymetrix.figures import Heatmap

    data = _monthly()
    hm = surveillance_heatmap(data, NAMES, normalise="pctrank", window=36, thresholds=(10, 25, 75, 90), last=48, date_format="%b %y",
                              annotate=False, regimes=kmeans(data, NAMES, k=2), groups={"real": ["ip", "retail", "pmi", "unemp"]})
    fig = hm.plot()
    layer = fig.panels[0].layers[0]
    assert isinstance(layer, Heatmap) and layer.thresholds == (10, 25, 75, 90) and layer.center == 50 and layer.date_format == "%b %y"
    assert len(fig.png()) > 1000
    code = fig.matplotlib_code()
    assert "BoundaryNorm" in code and "hatch='///'" in code and "band_colours" in code and "axhline" in code
    import matplotlib

    matplotlib.use("Agg")
    exec(compile(code, "heatmap code", "exec"), {"__name__": "heatmap_code"})  # noqa: S102 - generated here
    # the hatched cells are the missing ones; the colour of a cell is its band's
    from pymetrix.heatmap import cell_colours

    colours = cell_colours(hm.values, layer)
    values = hm.values.to_numpy()
    assert all((c is None) == (not np.isfinite(v)) for row, vrow in zip(colours, values) for c, v in zip(row, vrow))
    low = [c for row, vrow in zip(colours, values) for c, v in zip(row, vrow) if np.isfinite(v) and v < 10]
    assert low and len(set(low)) == 1  # one colour for the band below 10
    with pytest.raises(PyMetrixError, match="lowest to the highest"):
        Heatmap(hm.values, thresholds=(90, 10))


def test_saved_figure_keeps_the_new_options(tmp_path):
    from pymetrix import load_result, save_result

    data = _monthly()
    hm = surveillance_heatmap(data, NAMES, normalise="zscore", window=24, last=24, regimes=kmeans(data, NAMES, k=2), thresholds=(-2, -1, 1, 2))
    path = save_result(hm, tmp_path / "hm.pymxr")
    again = load_result(path)
    graph = dict(again.views)["Graph"]
    layer = graph.panels[0].layers[0]
    assert layer.thresholds == (-2, -1, 1, 2) and layer.hatch == "///" and layer.bands.shape == (1, 24)
    assert dict(again.views)["Latest"].fills == hm.latest_table().fills


def test_the_spec_redraws_on_newer_data():
    data = _monthly()
    spec = SurveillanceSpec(NAMES, normalise="pctrank", window=36, groups={"a": ["ip", "retail"], "b": ["pmi", "unemp", "spread"]}, last=24)
    first = spec.draw(data.select(span=(None, "2018-12")))
    newer = spec.draw(data)
    assert str(first.values.columns[-1]) == "2018-12" and str(newer.values.columns[-1]) == "2019-12"
    again = first.redraw(data)
    pd.testing.assert_frame_equal(again.values, newer.values)
    pd.testing.assert_frame_equal(newer.values, surveillance_heatmap(data, NAMES, normalise="pctrank", window=36,
                                                                     groups={"a": ["ip", "retail"], "b": ["pmi", "unemp", "spread"]},
                                                                     last=24).values)


def test_settings_are_checked():
    for kwargs, message in [({"normalise": "minmax"}, "normalise is one of"), ({"window": 1}, "at least 2"),
                            ({"groups": {"a": ["nope"]}}, "not among the series"), ({"order": "group"}, "needs the groups"),
                            ({"thresholds": (2, 1)}, "lowest to the highest"), ({"fill": "spread"}, "fill is one of"),
                            ({"higher_is_worse": {"nope": True}}, "not among the series"), ({"composite": "median"}, "composite is")]:
        with pytest.raises(PyMetrixError, match=message):
            surveillance_heatmap(_monthly(), NAMES, **kwargs)
    with pytest.raises(PyMetrixError, match="no series"):
        surveillance_heatmap(_monthly(), ["nope"])
    with pytest.raises(PyMetrixError, match="reference span"):
        normalise(_monthly(), series=["ip"], reference=("1990", "1991"))


@pytest.mark.parametrize("suffix", [".xlsx", ".docx", ".html"])
def test_reports_colour_the_cells(tmp_path, suffix):
    from pymetrix import Report

    if suffix == ".xlsx":
        pytest.importorskip("openpyxl")
    if suffix == ".docx":
        pytest.importorskip("docx")
    hm = surveillance_heatmap(_monthly(), NAMES, normalise="zscore", window=24, last=6)
    colour = hm.latest_table().fills[0][2]
    path = Report("Surveillance").add(hm, sections=["Graph", "Latest", "Normalised"]).save(tmp_path / f"r{suffix}")
    if suffix == ".xlsx":
        from openpyxl import load_workbook

        book = load_workbook(path)
        sheet = next(ws for ws in book.worksheets if "Latest" in ws.title)
        fills = {c.fill.start_color.rgb[-6:].lower() for row in sheet.iter_rows() for c in row if c.fill.fill_type == "solid"}
        assert colour[1:] in fills
    elif suffix == ".docx":
        import docx

        doc = docx.Document(str(path))
        xml = "".join(t._tbl.xml for t in doc.tables)
        assert f'w:fill="{colour[1:].upper()}"' in xml
    else:
        text = path.read_text(encoding="utf-8")
        assert f"background:{colour}" in text and "<img" in text


def test_a_line_above_the_composite_without_groups():
    """With no groups the composite is still set apart (it was drawn straight under the indicators)."""
    hm = surveillance_heatmap(_monthly(), NAMES, "zscore", window=24, composite="pca", last=12)
    assert list(hm.values.index)[-1] == "Composite"
    assert hm.plot().panels[0].layers[0].separators == (5,) and hm.latest_plot().panels[0].layers[0].separators == (5,)
    assert hm.table().separators == (5,) and hm.latest_table().separators == (5,)
    plain = surveillance_heatmap(_monthly(), NAMES, "zscore", window=24, composite="none", last=12)
    assert plain.table().separators == () and plain.plot().panels[0].layers[0].separators == ()


@pytest.mark.parametrize("suffix", [".xlsx", ".docx", ".html"])
def test_reports_draw_the_groups_lines(tmp_path, suffix):
    """The heatmap's tables in a report have the chart's lines between the groups and above the composite."""
    from pymetrix import Report, load_result, save_result

    if suffix == ".xlsx":
        pytest.importorskip("openpyxl")
    if suffix == ".docx":
        pytest.importorskip("docx")
    groups = {"activity": ["ip", "retail", "pmi"], "labour": ["unemp"], "financial": ["spread"]}
    hm = surveillance_heatmap(_monthly(), NAMES, "zscore", window=24, groups=groups, last=6)
    assert hm.table().separators == (4, 6, 8) == hm.latest_table().separators
    again = load_result(save_result(hm, tmp_path / "hm.pymxr"))  # kept when the result is saved
    assert tuple(dict(again.views)["Latest"].separators) == (4, 6, 8)
    path = Report("Surveillance").add(hm, sections=["Latest"]).save(tmp_path / f"r{suffix}")
    rows = list(hm.latest_table().index)
    if suffix == ".xlsx":
        from openpyxl import load_workbook

        sheet = next(ws for ws in load_workbook(path).worksheets if "Latest" in ws.title)
        ruled = [str(row[0].value) for row in sheet.iter_rows() if row[0].border.top.style == "thin"]
        assert ruled == [rows[k] for k in (4, 6, 8)]
    elif suffix == ".docx":
        import docx

        table = next(t for t in docx.Document(str(path)).tables if t.cell(1, 0).text == rows[0])
        ruled = [r.cells[0].text for r in table.rows if "w:tcBorders" in r.cells[0]._tc.xml]
        assert ruled == [rows[k] for k in (4, 6, 8)]
    else:
        text = path.read_text(encoding="utf-8")
        assert text.count("<tr style='border-top:2px solid #444'>") == 3
