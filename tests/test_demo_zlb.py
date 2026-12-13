"""The zero-lower-bound demo (pymetrix.demo("policy_and_nonlinear")): a calibrated New Keynesian model with a floor on the
policy rate, a source for every value, beside the federal funds rate and PCE inflation of 2006-2016 from the us_macro
snapshot; the shock sized by the Fed's cut, the time at the floor, its cost, optimal policy, the best simple rule and
the sweep of the shock's persistence; offline, its script replayed, saved and reopened, and live through a stand-in
for FRED."""

import json
import socket
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, demo

pytest.importorskip("pymetrix_macro")
VINTAGE = "2026-12-11"


@pytest.fixture
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("no network in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(scope="module")
def built():
    return demo("policy_and_nonlinear")


def test_the_demo_builds_offline_with_the_numbers_it_shows(offline):
    from pymetrix.demos import zlb_numbers

    s = demo("policy_and_nonlinear")
    assert all(r.ok for r in s.history) and not s.dirty
    assert "RunCode" not in [type(r.command).__name__ for r in s.history]  # every step a dialog: no typed code
    n = zlb_numbers(s)
    # the data: the Fed cut 5.1 points (2007Q1 to 2009Q1) and stayed below 0.25% for 28 quarters, 2009Q1-2015Q4
    assert n["fed_cut"] == pytest.approx(5.073, abs=1e-3)
    assert (n["data_quarters"], n["data_from"], n["data_to"]) == (28, "2009Q1", "2015Q4")
    # the model: the shock cuts the rate without the bound about as far, and keeps it at the floor 3 quarters
    assert n["model_cut"] == pytest.approx(5.126, abs=1e-3) and abs(n["model_cut"] - n["fed_cut"]) < 0.1
    assert n["model_quarters"] == 3 and n["model_to"] == "2009Q3"
    path = s["zlb_episode"]
    floor = s["nk_zlb"].model.params["i_floor"]
    assert floor == pytest.approx(-1.0)  # a 0% floor, 4 points below the steady-state rate, in quarterly units
    assert list(path.binding.iloc[:, 0][path.binding.iloc[:, 0]].index) == [1, 2, 3]
    assert np.allclose(path.frame["i"].iloc[:3], floor) and path.measured["rate"].iloc[:3].abs().max() < 1e-9
    assert path.linear["i"].min() < floor  # without the bound the rate goes below it
    # the cost: the output gap's trough doubles, inflation falls further
    assert n["y_min"] == pytest.approx(-1.019, abs=1e-3) and n["y_min_without"] == pytest.approx(-0.500, abs=1e-3)
    assert n["infl_min"] == pytest.approx(-1.763, abs=1e-3) and n["infl_min_without"] == pytest.approx(-1.251, abs=1e-3)
    assert n["y_sum"] < n["y_sum_without"] < 0
    # beside the data, dated from 2009Q1
    us = s["us"].frame
    assert np.isnan(us.loc[pd.Period("2008Q4", "Q"), "model_rate"]) and us.loc[pd.Period("2009Q1", "Q"), "model_rate"] == pytest.approx(0)
    assert us.loc[pd.Period("2009Q1", "Q"), "model_rate_without"] == pytest.approx(4 - n["model_cut"], abs=0.05)
    assert us.loc[pd.Period("2008Q4", "Q"), "pce_infl"] == pytest.approx(400 * np.log(88.78 / 90.22), abs=0.05)


def test_optimal_policy_and_the_best_simple_rule(built):
    commitment, discretion, best = built["commitment"], built["discretion"], built["best_rule"]
    assert commitment.loss() < discretion.loss()  # the gain from steering expectations
    assert commitment.loss() == pytest.approx(0.0281, abs=5e-4) and discretion.loss() == pytest.approx(0.0357, abs=5e-4)
    assert best.converged and best.loss > commitment.loss()  # a simple rule cannot beat commitment
    assert best.values["phi_pi"] == pytest.approx(10.0, abs=1e-3)  # at its bound: the harder the better, in this model
    assert best.values["phi_y"] == pytest.approx(0.307, abs=0.01)
    assert dict(commitment.weights) == {"pi": 1.0, "y": 0.019}  # Galí's welfare-based weight, kappa/epsilon


def test_the_time_at_the_floor_rises_with_the_shocks_persistence(built):
    runs = built["runs"]
    assert runs.what == "occbin" and runs.points == ((0.8,), (0.85,), (0.9,), (0.925,), (0.95,))
    table = runs.table()
    assert [row[0] for row in table.rows] == [0, 1, 3, 5, 9]  # quarters at the floor
    assert runs[{"rho_d": 0.9}].frame.equals(built["zlb_episode"].frame)  # the episode's own run
    assert built["rbc_second"] is not None  # the nonlinear half: a growth model at second order


def test_every_value_of_the_calibration_has_a_source(built):
    from pymetrix.views import view_sections

    for name in ("nk_zlb", "nk"):
        t = built[name]
        named = {*t.model.params, *(f"sd_{s}" for s in t.shocks)}
        assert set(t.sources) == named and all(v.strip() for v in t.sources.values()), name
    zlb = built["nk_zlb"]
    assert zlb.model.params["rho_d"] == 0.9 and "Eggertsson and Woodford (2003)" in zlb.sources["rho_d"]
    assert zlb.model.params["kappa"] == 0.17 and "Galí (2015)" in zlb.sources["kappa"]
    assert "Holston, Laubach and Williams 2017" in zlb.sources["i_floor"] and "16 December 2008" in zlb.sources["i_floor"]
    params = dict(view_sections(zlb))["Parameters"]
    assert params.columns[-1] == "source" and all(row[-1] for row in params.rows)
    prov = built["zlb_episode"].provenance
    assert "Guerrieri and Iacoviello 2015" in json.dumps(prov.method, default=str)


def test_its_opening_windows_ask_the_question_on_views_they_have(built):
    from pymetrix.demos import headline, needs, title, zlb_numbers
    from pymetrix.views import view_sections

    windows, note = headline("policy_and_nonlinear")
    assert windows[-1] == ("floor", "Figure")  # on top
    assert len(f"Demo policy_and_nonlinear: {note}. History shows each step.") <= 130  # whole in the status bar at 1366 pixels
    for obj, view in windows:
        assert view in [t for t, _ in view_sections(built[obj])]
    assert title("policy_and_nonlinear") == "Monetary policy at the zero lower bound"
    assert {"OccasionallyBinding", "AddToDataset", "ParameterSweep"} <= set(needs("policy_and_nonlinear"))
    figure = dict(view_sections(built["floor"]))["Figure"]
    assert figure.title == "How long does a demand shock the size of 2008–09 keep the policy rate at the floor?"
    assert figure.subtitle.startswith("Illustrative calibration, not an estimate of the episode")
    n = zlb_numbers(built)
    assert f"{n['model_quarters']} quarters in the model" in figure.footnote and "28 in the data (2009Q1-2015Q4)" in figure.footnote
    cost = dict(view_sections(built["cost"]))["Figure"]
    assert "with and without the bound" in cost.title and "Illustrative calibration" in cost.subtitle
    assert "Graph" in [t for t, _ in view_sections(built["zlb_episode"])]


def test_its_script_reads_the_snapshot_as_a_file_and_replays(built, tmp_path):
    script = built.script()
    assert "us = Dataset.read(" in script and "us_macro.parquet" in script
    assert "zlb_episode = occbin(nk_zlb, {'ey': {1: -0.6}}, start='2009Q1')" in script
    assert "us = us.with_series(model_rate=zlb_episode.dated()['rate'])" in script
    assert "runs = sweep(nk_zlb, {'rho_d': [0.8, 0.85, 0.9, 0.925, 0.95]}, what='occbin'" in script
    path = tmp_path / "zlb.py"
    path.write_text(script + "\nimport json\nprint(json.dumps({'binds': int(zlb_episode.binding.iloc[:, 0].sum()), "
                             "'loss': float(commitment.loss())}))\n", encoding="utf-8")
    run = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert out["binds"] == 3 and out["loss"] == pytest.approx(built["commitment"].loss())


def test_it_saves_and_reopens_without_trusting_code(built, tmp_path, monkeypatch, tmp_path_factory):
    from pymetrix.commands import load_project, save_project
    from pymetrix.commands.project import outside_reads, project_code

    path = save_project(built, tmp_path / "zlb.pymx")
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path_factory.mktemp("another_user")))  # one who trusts nothing yet
    info = project_code(path)
    assert not info.steps and not info.needs_trust
    reopened = load_project(path)
    reopened.compute()
    assert outside_reads(reopened) == [] and all(r.ok for r in reopened.history)
    assert reopened["zlb_episode"].start == "2009Q1"
    assert np.allclose(reopened["us"].frame["model_rate"].dropna(), built["us"].frame["model_rate"].dropna())
    assert reopened.script() == built.script()


@pytest.fixture
def fred(monkeypatch, offline):
    """ALFRED's monthly downloads, stood in for by the snapshot: each quarter's three months its average."""
    from pymetrix.ext import connectors

    snapshot = Dataset.example("us_macro").frame
    asked = []

    def get(url):
        asked.append(url)
        sid = url.split("id=")[1].split("&")[0]
        day = url.split("vintage_date=")[1].split("&")[0]
        values = snapshot[sid.lower()]
        values = pd.Series(np.repeat(values.to_numpy(), 3), index=pd.period_range("1960-01", periods=3 * len(values), freq="M"))
        dates = values.index.to_timestamp().strftime("%Y-%m-%d")
        body = f"observation_date,{sid}_{day.replace('-', '')[:6]}09\n" + "".join(f"{d},{v!r}\n" for d, v in zip(dates, values))
        return body.encode()

    monkeypatch.setattr(connectors, "_get", get)
    return asked


def test_the_live_version_reads_fred_with_the_same_results(fred, built):
    from pymetrix.demos import zlb_numbers

    s = demo("policy_and_nonlinear", live=True)
    assert all(r.ok for r in s.history), [str(getattr(r, "error", "")) for r in s.history if not r.ok]
    assert "RunCode" not in [type(r.command).__name__ for r in s.history]
    assert len(fred) == 2 and all("alfredgraph.csv" in a and f"vintage_date={VINTAGE}" in a for a in fred)
    span = slice(pd.Period("2006Q1", "Q"), pd.Period("2016Q4", "Q"))
    for series in ("fedfunds", "pce_infl", "model_rate"):
        assert np.allclose(s["us"].frame.loc[span, series], built["us"].frame.loc[span, series], equal_nan=True), series
    assert zlb_numbers(s) == pytest.approx(zlb_numbers(built))
