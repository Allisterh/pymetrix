"""The QPM demo (pymetrix.demo("qpm")): Canada's data from the bundled Statistics Canada and FRED snapshots, the
calibration with a source for every value, the filtered gaps and trends, the forecast and its fan, the Bank of Canada's
rate path as a scenario and the policy-rule benchmarks; offline, opened as another user would, live through stand-ins
for the two services, and saved and reopened."""

import json
import socket

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, demo

pytest.importorskip("pymetrix_macro")
Q = pd.Period("2026Q3", "Q")


@pytest.fixture
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("no network in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(scope="module")
def built():
    return demo("qpm")


def test_the_snapshots_are_the_connectors_reads_to_2026q3():
    quarterly, monthly, daily = (Dataset.example(f"ca_{n}") for n in ("quarterly", "monthly", "daily"))
    assert quarterly.names == ["v62305752", "gdpc1", "gdppot"]
    assert sorted(monthly.names) == ["cpiaucsl", "fedfunds", "v2062815", "v41690914"]
    assert daily.names == ["v39079", "dexcaus"]
    assert [str(d.frame.index[-1]) for d in (quarterly, monthly, daily)] == ["2026Q3", "2026-09", "2026-09-30"]
    gdp = quarterly.variables["v62305752"]
    assert gdp.source == "Statistics Canada, table 36-10-0104-01, vector v62305752" and gdp.scale == 6
    assert "Chained (2017) dollars" in gdp.label and str(gdp.vintage.released) == "2026-11-30"  # 2026Q3's GDP, 28 November
    assert "Unemployment rate" in monthly.variables["v2062815"].label
    assert monthly.variables["v2062815"].source == "Statistics Canada, table 14-10-0287-01, vector v2062815"
    assert daily.variables["v39079"].source == "Statistics Canada, table 10-10-0139-01, vector v39079"
    for data in (quarterly, monthly, daily):
        assert data.meta.extra["end"] == "2026Q3" and data.meta.extra["retrieved"] == "2026-12-12"
        assert "Open Licence" in data.meta.license and "public domain" in data.meta.license
        assert all(r.split("://")[0] in ("statcan", "fred") for r in data.meta.extra["reads"])
    assert np.isnan(monthly.frame.loc[pd.Period("2025-10", "M"), "cpiaucsl"])  # never published (the US shutdown)


def test_the_demo_builds_offline_with_the_numbers_it_shows(offline):
    s = demo("qpm")
    assert all(r.ok for r in s.history) and not s.dirty
    assert "RunCode" not in [type(r.command).__name__ for r in s.history]  # every step a dialog: no typed code
    data = s["quarterly"]
    assert data.frame.loc[Q, "obs_rs"] == pytest.approx(2.25) and np.isnan(data.frame.loc[pd.Period("2025Q4", "Q"), "obs_l_cpi_rw"])
    assert data.variables["obs_l_s"].label == "Canadian dollars per US dollar (100 x log)"
    fit = dict(zip(s["qpm_fit"].params.names, s["qpm_fit"].params.values))
    assert fit == pytest.approx({"sd_e_y_gap": 0.805, "sd_e_pi": 2.119, "sd_e_rs": 1.213, "sd_e_z": 2.309}, abs=1e-3)
    own = s["filtered"].frame.loc[Q]  # the QPM's own reading
    assert own["y_gap"] == pytest.approx(-0.724, abs=1e-3) and own["g_bar"] == pytest.approx(1.555, abs=1e-3)
    assert own["u_bar"] == pytest.approx(6.178, abs=1e-3)  # the NAIRU, below the 6.43% unemployment rate: slack
    mvf = dict(zip(s["mvf_fit"].params.names, s["mvf_fit"].params.values))
    assert mvf["theta"] == pytest.approx(0.083, abs=1e-3) and mvf["beta"] == pytest.approx(0.182, abs=1e-3)
    assert mvf["tau1"] == pytest.approx(0.474, abs=1e-3)  # Okun's law, estimated on Canada's unemployment rate
    years = s["potential"].frame  # the multivariate filter's potential growth: faster, with the population surge
    assert years.loc[pd.Period("2025", "Y"), "g_bar"] == pytest.approx(2.410, abs=1e-3)
    assert years.loc[pd.Period("2025", "Y"), "g_bar_se"] == pytest.approx(0.361, abs=1e-3)
    f = s["filtered_mvf"].frame.loc[Q]  # with it as soft tunes: more slack
    assert f["y_gap"] == pytest.approx(-1.400, abs=1e-3) and f["y_gap_se"] == pytest.approx(0.571, abs=1e-3)
    assert f["rr_bar"] == pytest.approx(0.713, abs=1e-3) and f["g_bar"] == pytest.approx(1.788, abs=1e-3)
    assert f["u_bar"] == pytest.approx(5.995, abs=1e-3) and f["u"] == pytest.approx(6.433, abs=1e-3)
    assert f["z_bar"] == pytest.approx(99.44, abs=0.01)  # a level (100*log): a little platform noise and f["pi4"] == pytest.approx(2.995, abs=1e-3)
    assert s["filtered_mvf"].variables["y_gap"].label == "output gap, percent of potential"
    base, bank = s["baseline"].frame, s["bank_path"].frame
    assert base.loc[pd.Period("2026Q4", "Q"), "rs"] == pytest.approx(3.250, abs=1e-3)  # BKL's rule: well above the Bank's
    assert base.loc[pd.Period("2027Q3", "Q"), "rs"] == pytest.approx(4.156, abs=1e-3)
    assert bank.loc[pd.Period("2026Q4", "Q"), "rs"] == pytest.approx(2.48, abs=1e-8)  # the Bank's path, held exactly
    assert bank.loc[pd.Period("2027Q1", "Q"), "rs"] == pytest.approx(2.75, abs=1e-8)
    more = s["comparison"].deviations("pi4")["bank_path"]
    assert more.max() == pytest.approx(0.196, abs=1e-3) and str(more.idxmax()) == "2028Q4"  # inflation higher for longer
    fan = s["fan"]
    assert fan.description == "CPI inflation, year on year, percent"
    row = fan.parameters.loc[pd.Period("2027Q4", "Q")]
    assert row["mode"] == pytest.approx(2.506, abs=1e-3) and row["mean"] - row["mode"] == pytest.approx(0.2, abs=1e-9)
    assert row["uncertainty"] == pytest.approx(1.610, abs=1e-3)  # the draws' standard deviation in that quarter
    assert fan.probabilities().loc[pd.Period("2027Q4", "Q"), "P(above 3)"] == pytest.approx(0.419, abs=1e-3)
    assert fan.parameters.loc[pd.Period("2028Q1", "Q"), "skew"] == pytest.approx(0, abs=1e-12)  # balanced after five quarters
    rules = s["rules"].prescriptions
    assert rules.loc[Q, "Taylor (1993)"] == pytest.approx(3.489, abs=1e-3)


def test_every_value_of_the_calibration_has_a_source(built):
    from pymetrix.views import view_sections

    qpm = built["qpm"]
    named = {*qpm.model.params, *(f"sd_{s}" for s in qpm.shocks)}
    assert set(qpm.sources) == named and all(v.strip() for v in qpm.sources.values())
    assert qpm.model.params["g_ss"] == 1.5 and "Table A-1" in qpm.sources["g_ss"]
    assert qpm.model.params["u_ss"] == 7.0 and "2000-2019" in qpm.sources["u_ss"] and "tau1" in qpm.sources
    assert qpm.model.params["rr_bar_ss"] == 0.75 and "2.25%-3.25%" in qpm.sources["rr_bar_ss"]
    assert "Berg, Karam and Laxton (2006" in qpm.sources["beta_lag"] and "estimated" in qpm.sources["sd_e_pi"]
    params = dict(view_sections(qpm))["Parameters"]
    assert params.columns[-1] == "source" and all(row[-1] for row in params.rows)


def test_the_multivariate_filters_potential_growth_goes_in_as_soft_tunes_with_its_source(built):
    from pymetrix.commands import ForecastModel

    mvf = built["mvf"]
    assert set(mvf.sources) == {*mvf.model.params, *(f"sd_{s}" for s in mvf.shocks)} and "Table B2" in mvf.sources["sd_e_g_bar"]
    script = built.script()
    tunes = "tunes={'g_bar': {'2023Q4': 2.41, '2024Q4': 2.47, '2025Q4': 2.41}}"
    assert f"filtered_mvf = qpm_fit.filter(quarterly, {tunes}" in script and "tune_source={'g_bar': ('potential', potential)}" in script
    assert script.count(tunes) == 3  # the filter, and the two forecasts that start from its state
    assert "tune_sd={'g_bar': {'2023Q4': 0.28, '2024Q4': 0.31, '2025Q4': 0.36}}" in script
    assert ForecastModel("qpm_fit", "2026Q4", "2027Q4", tunes="g_bar[2025Q4]=2").validate(built) == [
        "tunes are judgement on the data filtered again: give the Data to filter (under Advanced)"]
    assert ForecastModel("qpm_fit", "2026Q4", "2027Q4", data="quarterly", tune_sd="g_bar[2025Q4]=0.4").validate(built) == [
        "give the tunes whose standard deviations these are"]


def test_its_headline_windows_open_on_views_they_have_and_its_script_has_no_typed_code(built):
    from pymetrix.demos import headline, needs, title
    from pymetrix.views import view_sections

    windows, note = headline("qpm")
    assert windows[-1] == ("fan", "Graph") and "fan chart" in note  # on top: the forecast and its balance of risks
    for obj, view in windows:
        assert view in [t for t, _ in view_sections(built[obj])]
    assert title("qpm") == "Quarterly projection model for Canada" and "PolicyRuleBenchmarks" in needs("qpm")
    assert [p.title for p in built["comparison"].plot(deviations=True).panels][0] == "CPI inflation, year on year, percent (pi4)"
    script = built.script()
    assert "quarterly = Dataset.example('ca_quarterly')" in script and ".with_sources({" in script
    assert "compare_solutions(baseline=baseline, bank_path=bank_path).showing(['pi4', 'y_gap', 'rs', 'z_gap'])" in script


def test_it_opens_as_another_user_would_without_asking_to_trust_it(built, tmp_path, monkeypatch, tmp_path_factory):
    from pymetrix.commands import load_project, save_project
    from pymetrix.commands.project import outside_reads, project_code

    path = save_project(built, tmp_path / "qpm.pymx")
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path_factory.mktemp("another_user")))  # one who trusts nothing yet
    info = project_code(path)
    assert not info.steps and not info.needs_trust
    reopened = load_project(path)
    reopened.compute()
    assert outside_reads(reopened) == [] and all(r.ok for r in reopened.history)
    assert reopened["filtered_mvf"].frame.loc[Q, "y_gap"] == pytest.approx(built["filtered_mvf"].frame.loc[Q, "y_gap"])
    assert reopened.script() == built.script()


@pytest.fixture
def services(monkeypatch, offline):
    """Statistics Canada's and FRED's answers, stood in for by the snapshots."""
    from pymetrix.ext import canada, connectors

    data = {n: Dataset.example(f"ca_{n}") for n in ("quarterly", "monthly", "daily")}
    column = {v: d for d in data.values() for v in d.names}
    asked = []

    def wds(url, body=None):
        asked.append(url)
        if url.endswith("/getSeriesInfoFromVector"):
            out = []
            for b in body:
                var = column[f"v{b['vectorId']}"].variables[f"v{b['vectorId']}"]
                freq = {"Q": 9, "M": 6, "D": 1}[column[f"v{b['vectorId']}"].frame.index.freqstr[0]]
                out.append({"status": "SUCCESS", "object": {"vectorId": b["vectorId"], "productId": int(var.source.split("table ")[1][:11].replace("-", "")[:8]),
                                                             "frequencyCode": freq, "scalarFactorCode": var.scale, "memberUomCode": 0,
                                                             "SeriesTitleEn": var.label.replace("; ", ";")}})
            return json.dumps(out).encode()
        out = []
        for vector in url.split("vectorIds=")[1].split("&")[0].replace("%22", "").replace('"', "").split(","):
            values = column[f"v{vector}"].frame[f"v{vector}"]
            released = str(column[f"v{vector}"].variables[f"v{vector}"].vintage.released)
            points = [{"refPer": str(p.start_time.date()), "value": None if np.isnan(v) else float(v),
                       "releaseTime": f"{released}T08:30"} for p, v in values.items()]
            out.append({"status": "SUCCESS", "object": {"vectorId": int(vector), "vectorDataPoint": points}})
        return json.dumps(out).encode()

    def fred(url):
        asked.append(url)
        sid = url.split("id=")[1].split("&")[0]
        values = column[sid.lower()].frame[sid.lower()]
        dates = values.index.to_timestamp().strftime("%Y-%m-%d")
        return (f"observation_date,{sid}\n" + "".join(f"{d},{'.' if np.isnan(v) else repr(float(v))}\n" for d, v in zip(dates, values))).encode()

    monkeypatch.setattr(canada, "_fetch", wds)
    monkeypatch.setattr(connectors, "_get", fred)
    return asked


def test_the_live_version_reads_statcan_and_fred_with_the_same_results(services, built):
    s = demo("qpm", live=True)
    assert all(r.ok for r in s.history), [str(getattr(r, "error", "")) for r in s.history if not r.ok]
    assert "RunCode" not in [type(r.command).__name__ for r in s.history]
    assert sum("statcan.gc.ca" in a and "getDataFromVector" in a for a in services) == 3
    assert sorted(a.split("id=")[1] for a in services if "fredgraph" in a) == ["CPIAUCSL", "DEXCAUS", "FEDFUNDS", "GDPC1", "GDPPOT"]
    a, b = s["quarterly"].frame, built["quarterly"].frame
    assert np.allclose(a[b.columns].to_numpy(float), b.to_numpy(float), equal_nan=True)
    # the same data (FRED's CSV parsed to within a few units in the last place), so the same results to the optimiser's
    # tolerance: the likelihood is flat enough at its peak that the shock sizes, and so the gap, move in the fourth decimal
    assert s["filtered_mvf"].frame.loc[Q, "y_gap"] == pytest.approx(built["filtered_mvf"].frame.loc[Q, "y_gap"], abs=1e-3)
    assert "statcan://v62305752" in s.script() and "fred://GDPC1,GDPPOT" in s.script()
