"""The capital inflows demo (pymetrix.demo("capital_inflows")): built offline from the bundled IMF snapshots, with the
numbers its heatmaps show, each surge and stop rule recomputed by hand, and its live version (live=True) built, and
refreshed, from a stand-in for the IMF's service."""

import socket

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, demo

HEATMAPS = ("inflows_heatmap", "types_heatmap", "surges_heatmap", "stops_heatmap", "net_surges_heatmap", "net_stops_heatmap")


@pytest.fixture
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("no network in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def imf(monkeypatch, offline):
    """The IMF's SDMX service, stood in for by the snapshots: the countries the address asks for, up to ``until``,
    without the (country, quarter) rows in ``unreported``."""
    from pymetrix.io import registry

    served = {"until": "2026Q2", "unreported": [], "asked": []}

    def read(source, **kw):
        served["asked"].append(source)
        which = "em_gdp" if "IMF.RES,WEO" in source else "em_capital_flows"
        data = Dataset.example(which)
        countries = source.split("/")[-1].split(".")[0].split("+")
        rows = data.frame.index.get_level_values("COUNTRY").isin(countries)
        time = data.frame.index.get_level_values("time")
        cut = pd.Period(served["until"], "Q")
        rows &= (time <= cut) if which == "em_capital_flows" else (time.year <= cut.year)
        if which == "em_capital_flows":
            rows &= ~data.frame.index.isin([(c, pd.Period(p, "Q")) for c, p in served["unreported"]])
        return Dataset(data.frame[rows], data.axes, data.variables, data.flags, data.meta)

    monkeypatch.setitem(registry._READERS, "sdmx", read)
    return served


def test_the_snapshots_are_the_two_reads_as_the_connector_returns_them():
    from pymetrix.demos import imf_reads

    flows, gdp = Dataset.example("em_capital_flows"), Dataset.example("em_gdp")
    countries = flows.meta.extra["countries"]
    assert len(countries) == 56 and flows.kind == gdp.kind == "panel" and flows.entity_axes[0].name == "COUNTRY"
    assert sorted(flows.names) == ["a_nfa_t_d_f", "a_nfa_t_o_f", "a_nfa_t_p_f", "a_nfa_t_p_f3", "a_nfa_t_p_f5", "l_nil_t_d_f",
                           "l_nil_t_o_f", "l_nil_t_o_f12_s1n", "l_nil_t_p_f", "l_nil_t_p_f3", "l_nil_t_p_f5"]
    assert gdp.names == ["gdp"] and gdp.time_axis.freq.startswith("Y")
    assert flows.variables["l_nil_t_p_f3"].source_key == "IMF.STA,BOP/ZAF.L_NIL_T.P_F3.USD.Q"  # each series' IMF code
    assert gdp.variables["gdp"].source_key == "IMF.RES,WEO/ZAF.NGDPD.A"
    bop, weo = imf_reads(countries)  # the live version reads these addresses
    assert bop == f"IMF/IMF.STA,BOP/{'+'.join(countries)}.L_NIL_T+A_NFA_T.D_F+P_F3+P_F5+O_F+O_F12_S1N+P_F.USD.Q"
    assert weo == f"IMF/IMF.RES,WEO/{'+'.join(countries)}.NGDPD.A"
    used = ["l_nil_t_d_f", "l_nil_t_p_f3", "l_nil_t_p_f5", "l_nil_t_o_f", "a_nfa_t_d_f", "a_nfa_t_p_f", "a_nfa_t_o_f"]
    inflows = flows.frame.loc[(slice(None), slice(pd.Period("2014Q4", "Q"), pd.Period("2025Q4", "Q"))), used[:4]]
    assert inflows.notna().all().all() and len(inflows) == 56 * 45  # each country's inflows complete from 2014Q4 to 2025Q4
    assert {"CHN", "IND", "BRA", "RUS", "EGY", "QAT", "URY"} <= set(countries) and "SAU" not in countries  # from 2018 only
    assert np.isnan(flows.frame.loc[("CHN", pd.Period("2006Q2", "Q")), "l_nil_t_p_f3"])  # a gap, as the IMF has it
    sdr = flows.frame["l_nil_t_o_f12_s1n"].groupby(level="time").sum()
    assert sdr[sdr.abs() > 1e9].index.astype(str).tolist() == ["2009Q3", "2021Q3"]  # the IMF's two allocations
    for data in (flows, gdp):
        assert "International Monetary Fund" in data.meta.license and "copyright-and-terms" in data.meta.license
        assert data.meta.extra["retrieved"] == "2026-12-12"


def test_the_demo_builds_offline_with_the_numbers_it_shows(offline):
    s = demo("capital_inflows")
    assert all(r.ok for r in s.history) and not s.dirty
    assert "RunCode" not in [type(r.command).__name__ for r in s.history]  # no typed code: a shared copy opens untrusted
    countries = s["inflows_heatmap"].to_frame()
    types = s["types_heatmap"].to_frame()
    assert countries.shape == (62, 71) and types.shape == (5, 71)  # 56 countries, 5 regions and the composite; 2008Q4-2026Q2
    assert {s[f"{w}_heatmap"].to_frame().shape for w in ("surges", "stops", "net_surges", "net_stops")} == {(61, 78)}
    q = lambda p: pd.Period(p, "Q")
    em = s["em"].frame
    assert em.loc[q("2009Q2"), "em_total_gdp"] == pytest.approx(2.422, abs=1e-3)  # the group's inflows, % of their GDP
    total = em["em_total_gdp"]  # over those reporting when they have 95% of the group's GDP: from 2008 (with India's
    assert (str(total.first_valid_index()), str(total.last_valid_index())) == ("2008Q4", "2026Q1")  # four quarters)
    assert types.loc["em_total_gdp", q("2009Q2")] == pytest.approx(-1.289, abs=1e-3)  # the stop after Lehman
    assert types.loc["em_total_gdp", q("2015Q4")] == pytest.approx(-1.890, abs=1e-3)  # China's devaluation and outflows
    assert types.loc["em_pdebt_gdp", q("2022Q4")] == pytest.approx(-2.873, abs=1e-3)  # portfolio debt as the Fed tightened
    assert types.loc["em_other_gdp", q("2021Q3")] == pytest.approx(0.111, abs=1e-3)  # the SDR allocation left out
    assert countries.loc["Composite", q("2026Q2")] == pytest.approx(-0.2957, abs=1e-4)
    f = s["flows"].frame
    count = f["surges"].unstack("COUNTRY")
    assert count.loc[q("2007Q4")].mean() == pytest.approx(2.029, abs=1e-3)  # the pre-crisis boom (35 countries counted)
    assert count.loc[q("2009Q2")].mean() == pytest.approx(0.514, abs=1e-3)  # after Lehman
    assert count["BRA"].loc[q("2007Q2"):q("2008Q2")].tolist() == [4, 4, 3, 2, 0]
    stops = f["stops"].unstack("COUNTRY")
    assert stops.loc[q("2007Q4")].mean() == pytest.approx(0.286, abs=1e-3)  # few stops in the boom
    assert stops.loc[q("2009Q2")].mean() == pytest.approx(1.595, abs=1e-3)  # after Lehman
    assert stops.loc[q("2020Q2")].mean() == pytest.approx(0.857, abs=1e-3)  # COVID
    assert stops["BRA"].loc[q("2008Q3"):q("2009Q4")].tolist() == [0, 0, 2, 2, 2, 0]
    assert f["net_stops"].unstack("COUNTRY").loc[q("2009Q2")].mean() == pytest.approx(1.25, abs=1e-3)  # residents brought money home
    assert f.loc[("CHN", q("2015Q4")), "net_gdp"] == pytest.approx(-3.8, abs=0.05)  # China's capital flight
    assert {c: str(count[c].first_valid_index()) for c in ("CHN", "IND", "MYS", "QAT", "URY")} == \
        {"CHN": "2013Q3", "IND": "2014Q3", "MYS": "2008Q3", "QAT": "2017Q3", "URY": "2018Q3"}  # once all four rules can apply
    assert f.loc["LKA", "net_surges"].isna().all()  # Sri Lanka's net flows since its 2021 gap: too short for the Hamilton filter


def test_a_cell_is_the_z_score_against_the_countrys_own_reference_span():
    s = demo("capital_inflows")
    x = s["by_country"].frame["inflows_MEX"]
    ref = x.loc[pd.Period("2008Q4", "Q"):pd.Period("2019Q4", "Q")]
    z = (x - ref.mean()) / ref.std(ddof=1)
    assert np.allclose(s["inflows_heatmap"].to_frame().loc["inflows_MEX"].to_numpy(float), z.loc["2008Q4":].to_numpy(), equal_nan=True)


def test_its_script_reads_the_snapshots_and_says_how_to_read_them_live():
    script = demo("capital_inflows").script()
    assert 'pymetrix.demo("capital_inflows", live=True)' in script
    assert "flows = Dataset.example('em_capital_flows')" in script and "gdp = Dataset.example('em_gdp')" in script
    assert "gdp = gdp.with_series(group_gdp='sum(gdp, time)')" in script and "flows = flows.add_from(gdp, 'gdp', 'group_gdp')" in script
    assert "kmeans(inflows, 3, COUNTRY) == 3" in script and "flows.filter('inflows', Hamilton(), gaps='last')" in script


def test_surges_are_red_and_stops_blue():
    s = demo("capital_inflows")
    assert {n: s.objects[f"{n}_heatmap"].spec.cmap for n in ("surges", "net_surges", "stops", "net_stops", "inflows")} == \
        {"surges": "Reds", "net_surges": "Reds", "stops": "Blues", "net_stops": "Blues", "inflows": ""}
    assert s.objects["surges_heatmap"].plot().panels[0].layers[0].cmap == "Reds"


def test_the_types_heatmap_names_its_rows_in_words():
    from pymetrix.commands import MakeSurveillanceHeatmap, Session

    h = demo("capital_inflows")["types_heatmap"]
    words = ["Total", "Direct investment", "Portfolio debt", "Portfolio equity", "Other investment"]
    assert h.table().index == words and h.latest_table().index == words
    assert [t.get_text() for t in h.plot().draw().axes[0].get_yticklabels()] == words
    assert h.to_frame().index.tolist()[0] == "em_total_gdp"  # its data keep the series' names
    s = Session()
    s.run_code("import pandas as pd\ndata = Dataset.from_frame(pd.DataFrame({'a': range(20), 'b': range(20)}, "
               "index=pd.period_range('2000Q1', periods=20, freq='Q')))")
    assert MakeSurveillanceHeatmap("a, b", labels="a: Alpha; c: Gamma").validate(s) == ["'c' (a label) is not among the series shown"]
    assert MakeSurveillanceHeatmap("a, b", labels="Alpha").validate(s) == ["write the labels as series: name, separated by semicolons, not 'Alpha'"]


def test_its_legends_and_notes_say_what_the_colours_and_rows_show():
    s = demo("capital_inflows")
    surges, stops, inflows = s["surges_heatmap"], s["stops_heatmap"], s["inflows_heatmap"]
    assert surges.table().notes[0] == "Colours: rules that flag a surge (0 to 4); the darker, the higher."
    assert stops.table().notes[0] == "Colours: rules that flag a sudden stop (0 to 4); the darker, the higher."
    assert inflows.table().notes[0] == "Colours: z-score (against 2008Q4 to 2019Q4); red is worse, blue is better."
    assert surges.table().notes[-1].startswith("Hatched: too little history for all four rules. Latest: where each country")
    assert not any(n.startswith("Hatched: no value") for n in surges.table().notes)  # the note says why instead
    assert "Group rows (average): the mean over the group's rows with a value in each period." in surges.table().notes
    assert "11 of 56 rows' latest readings are from before 2026Q2." in surges.latest_table().notes
    latest = surges.latest
    assert latest.loc["Emerging and Developing Asia (average)", "rows with a value"] == 9  # all nine report 2026Q2
    assert latest["rows with a value"].loc[[r for r, k in surges.kinds.items() if k == "series"]].isna().all()
    assert [t for t, _ in __import__("pymetrix.views", fromlist=["x"]).view_sections(surges)][5:11] == [
        "Graph: Emerging and Developing Asia", "Graph: Emerging and Developing Europe", "Graph: Latin America and the Caribbean",
        "Graph: Middle East and Central Asia", "Graph: Sub-Saharan Africa", "About"]  # a region at a time, and how it is made
    assert surges.latest_table().index[:3] == ["Emerging and Developing Asia (average)", "CHN", "IDN"]  # rows by code
    assert surges.to_frame().index[1] == "surges_CHN"  # its data keep the series' names
    region = surges.plot(group="Latin America and the Caribbean")
    assert region.title == "Latin America and the Caribbean: rules that flag a surge (0 to 4)"
    assert region.panels[0].layers[0].values.shape == (19, 78)  # the region's average and its 18 countries
    about = surges.about_table()
    assert len(about.rows) == 5 and 'pymetrix.demo("capital_inflows", live=True)' in about.rows[0][0]
    assert about.rows[3][0].startswith("Historical flags, not monitoring at the time")


def test_why_brazil_traces_one_reading_to_its_four_rules():
    s = demo("capital_inflows")
    why, count = s["why_brazil"], s["surges_heatmap"].values.loc["surges_BRA"]
    q = pd.Period("2010Q4", "Q")
    assert why.values[q].to_dict() == {"forbes_warnock_BRA": 0, "ghosh_threshold_BRA": 1, "ghosh_clusters_BRA": 1, "hamilton_BRA": 1}
    assert count[q] == 3 and np.allclose(why.values.sum(), count.loc[why.values.columns])  # the count is their sum, every quarter
    assert why.table().index == ["Forbes and Warnock", "Ghosh et al., threshold", "Ghosh et al., clusters", "Hamilton filter"]
    assert (str(why.values.columns[0]), str(why.values.columns[-1])) == ("2009Q1", "2012Q4")


def test_its_provenance_names_both_imf_reads_and_their_dates():
    from pymetrix.views import provenance_table

    rows = dict(provenance_table(demo("capital_inflows")["surges_heatmap"].provenance).rows)
    asked = rows["data asked for"]
    assert asked.startswith("example data em_capital_flows (pymetrix ") and "; and example data em_gdp (pymetrix " in asked
    assert "retrieved 2026-12-12; BOP updated 2026-12-09; WEO released 2026-10-13" in asked
    assert "shown: 2007Q1 to 2026Q2" in rows["method"] and "cells without a value: 698 of 4368" in rows["method"]


def test_a_shared_copy_opens_untrusted_and_its_script_carries_the_imf_data(tmp_path, monkeypatch, offline):
    import json
    import runpy
    from dataclasses import replace
    from zipfile import ZipFile

    from pymetrix.commands import load_project, save_project
    from pymetrix.commands.script_export import export_script

    s = demo("capital_inflows")
    # its steps as quick ones: timed as they ran, a step of a slow runner can take EXPENSIVE seconds, and the reopened
    # (Manual) project then defers it rather than rebuilding it, which this test is about
    s.history[:] = [replace(r, seconds=0.0) for r in s.history]
    project = save_project(s, tmp_path / "flows.pymx")
    with ZipFile(project) as archive:
        assert json.loads(archive.read("manifest.json"))["datasets"] == ["flows", "gdp"]  # the snapshots, as read
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "reviewer"))
    opened = load_project(project, trust=False)  # a reviewer who does not trust typed code: every result rebuilt
    assert set(opened.objects) == set(s.objects)
    script = export_script(s, tmp_path / "bundle")
    text = script.read_text()
    assert "Dataset.example(" not in text and "flows = Dataset.read('inputs/data/flows.parquet')" in text
    replayed = runpy.run_path(str(script), run_name="__main__")
    for name in HEATMAPS:
        for got in (opened[name], replayed[name]):
            for part in ("raw", "values", "latest"):
                pd.testing.assert_frame_equal(getattr(s[name], part), getattr(got, part), check_exact=True)


def test_its_headline_windows_open_on_views_they_have():
    from pymetrix.demos import headline
    from pymetrix.views import view_sections

    s = demo("capital_inflows")
    for obj, view in headline("capital_inflows")[0]:
        assert view in [t for t, _ in view_sections(s[obj])]


def _rules_by_hand(flow: pd.DataFrame, gdp: pd.DataFrame, country: str) -> dict[str, pd.Series]:
    """The four rules and their mirror images for one country, recomputed with pandas and numpy: flow (US dollars,
    quarters x countries) summed over four quarters, as % of GDP for the level rules; Ghosh et al.'s second
    percentile over all the countries."""
    c4 = flow.rolling(4).sum()
    level = 100 * c4 / gdp
    x = level[country]
    out = {}

    change = c4[country] - c4[country].shift(4)
    z = (change - change.rolling(20).mean()) / change.rolling(20).std(ddof=1)  # Forbes and Warnock: 2 SD over 5 years
    out["forbes_warnock"], out["forbes_warnock_stop"] = ((cond).astype(float).where(z.notna()) for cond in (z > 2, z < -2))

    pooled = level.stack()  # Ghosh et al.'s threshold: top (bottom) 30% of the country's and of all the countries' readings
    for name, own, everyone in (("ghosh_threshold", x.rank() > 0.7 * x.count(), pooled.rank() > 0.7 * pooled.count()),
                                ("ghosh_threshold_stop", x.rank() <= 0.3 * x.count(), pooled.rank() <= 0.3 * pooled.count())):
        out[name] = (own & everyone.xs(country, level=1).reindex(x.index, fill_value=False)).astype(float).where(x.notna())

    v = x.dropna().sort_values()  # Ghosh et al.'s clusters: the best split of the sorted readings into three runs
    a = v.to_numpy()
    ss = lambda lo, hi: ((a[lo:hi] - a[lo:hi].mean()) ** 2).sum()
    i, j = min(((i, j) for i in range(1, len(a) - 1) for j in range(i + 1, len(a))), key=lambda c: ss(0, c[0]) + ss(*c) + ss(c[1], len(a)))
    rank = pd.Series(np.arange(len(a)), index=v.index).reindex(x.index)
    out["ghosh_clusters"], out["ghosh_clusters_stop"] = ((r).astype(float).where(rank.notna()) for r in (rank >= j, rank < i))

    y = x.dropna()  # Hamilton: y[t] on a constant and y[t-8] .. y[t-11]; more than one SD above (below) the fit
    lags = pd.concat({k: y.shift(k) for k in range(8, 12)}, axis=1).dropna()
    X = np.column_stack([np.ones(len(lags)), lags.to_numpy()])
    beta = np.linalg.lstsq(X, y.loc[lags.index].to_numpy(), rcond=None)[0]
    cycle = (y.loc[lags.index] - X @ beta).reindex(x.index)
    sd = cycle.std(ddof=1)
    out["hamilton"], out["hamilton_stop"] = ((cond).astype(float).where(cycle.notna()) for cond in (cycle > sd, cycle < -sd))
    return out


@pytest.mark.parametrize("prefix", ["", "net_"])
def test_the_surge_and_stop_counts_are_the_four_published_rules(prefix):
    """Each rule and its mirror image recomputed by hand from the snapshots for Mexico, for gross inflows and net flows."""
    s = demo("capital_inflows")
    f = s["flows"].frame
    raw = Dataset.example("em_capital_flows").frame
    flow = raw["l_nil_t_d_f"] + raw["l_nil_t_p_f3"] + raw["l_nil_t_p_f5"] + raw["l_nil_t_o_f"] - raw["l_nil_t_o_f12_s1n"].fillna(0)
    if prefix:
        flow = flow - raw["a_nfa_t_d_f"] - raw["a_nfa_t_p_f"] - raw["a_nfa_t_o_f"]
    annual = Dataset.example("em_gdp").frame["gdp"]
    gdp = pd.Series([annual.get((c, pd.Period(str(t.year), "Y")), np.nan) for c, t in flow.index], index=flow.index)
    rules = _rules_by_hand(flow.unstack("COUNTRY"), gdp.unstack("COUNTRY"), "MEX")
    mex = f.xs("MEX", level="COUNTRY")
    for name, expected in rules.items():
        assert np.allclose(mex[prefix + name], expected.reindex(mex.index), equal_nan=True), name
    for what, end in (("surges", ""), ("stops", "_stop")):
        expected = sum(rules[r + end] for r in ("forbes_warnock", "ghosh_threshold", "ghosh_clusters", "hamilton"))
        assert np.allclose(mex[prefix + what], expected.reindex(mex.index), equal_nan=True)
        assert set(np.unique(f[prefix + what].dropna())) == {0, 1, 2, 3, 4}


def test_the_live_version_reads_the_imf_and_refresh_brings_it_up_to_date(imf):
    imf["until"] = "2024Q4"  # the service as it was two years ago
    s = demo("capital_inflows", live=True)
    assert all(r.ok for r in s.history) and "RunCode" not in [type(r.command).__name__ for r in s.history]
    assert s.refreshable() == ["flows", "gdp"]
    assert any(".L_NIL_T+A_NFA_T." in a and "startPeriod=2000-Q1" in a for a in imf["asked"])
    assert s["surges_heatmap"].to_frame().columns[-1] == pd.Period("2024Q4", "Q")
    imf["until"] = "2026Q2"  # and today: File > Refresh data..., then the results recomputed
    s.refresh()
    assert {"em", "by_country", "counts", "surges_heatmap", "types_heatmap"} <= set(s.stale())
    s.recompute()
    assert s.stale() == {}
    offline = demo("capital_inflows")  # the same steps on the same data: the same numbers
    for name in HEATMAPS:
        a, b = s[name].to_frame().astype(float), offline[name].to_frame().astype(float)
        assert a.shape == b.shape and np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True), name


def test_the_live_version_takes_other_countries_and_totals_only_quarters_nearly_all_report(imf):
    imf["unreported"] = [("ZAF", "2026Q2")]  # one country yet to report the latest quarter
    s = demo("capital_inflows", live=True, countries=["mex", "BRA", "TUR", "ZAF"])
    assert all(r.ok for r in s.history)
    assert s["surges_heatmap"].to_frame().index.tolist() == ["Emerging and Developing Europe (average)", "surges_TUR",
                                                            "Latin America and the Caribbean (average)", "surges_BRA", "surges_MEX",
                                                            "Sub-Saharan Africa (average)", "surges_ZAF"]
    em = s["em"].frame["em_total_gdp"]  # South Africa: about 7% of the four's GDP, so the three are not enough
    assert np.isfinite(em[pd.Period("2026Q1", "Q")]) and np.isnan(em[pd.Period("2026Q2", "Q")])
