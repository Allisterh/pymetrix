"""The New Keynesian estimation demo (pymetrix.demo("nk_estimation")): a New Keynesian model estimated on US data from
the bundled FRED snapshot (us_macro, ALFRED's vintage of 11 December 2026), 1985Q1-2019Q4: the output gap, PCE inflation
and the federal funds rate; the posterior mode, Metropolis-Hastings, phi_pi's posterior against its prior, identification,
contributions and impulse responses with posterior bands. The numbers its windows show, every value's source, the
opening chart, and (slow: each builds the demo again, some 20 s) its script replayed in a fresh process, a project
reopened without trusting code, and the live version read through a stand-in for ALFRED."""

import json
import socket
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, demo

pytestmark = pytest.mark.macro

VINTAGE = "2026-12-11"
QUESTION = "How strongly has the Fed responded to inflation?"
ESTIMATED = ("phi_pi", "kappa", "rho", "rho_d", "rho_u", "sd_ey", "sd_epi", "sd_ei")
PHI_PI_MODE = 2.3461  # the posterior mode; the mean 2.37, 90% HPD 2.13-2.61 (the docstring's)


def _refuse(*args, **kwargs):
    raise OSError("no network in this test")


@pytest.fixture(scope="module")
def built():
    """The demo, built once with the network refused: it reads only the snapshot installed with pymetrix."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(socket.socket, "connect", _refuse)
        mp.setattr(socket, "create_connection", _refuse)
        return demo("nk_estimation")


def test_the_demo_builds_offline_with_the_numbers_it_shows(built):
    from pymetrix.demos import nk_means
    from pymetrix.mcmc import hpd

    s = built
    assert all(r.ok for r in s.history) and not s.dirty
    assert "RunCode" not in [type(r.command).__name__ for r in s.history]  # every step a dialog: no typed code
    assert {"data", "nk", "estimated", "posterior", "fed_response", "identification", "contributions"} <= set(s.objects)
    nk = s["nk"]
    assert {"d", "u"} <= set(nk.model.endogenous if hasattr(nk.model, "endogenous") else nk.model.variables)  # AR(1) shocks
    assert [m.observable for m in nk.measurement.measurements] == ["infl", "rate", "gap"]  # the gap observed, not growth
    assert nk.model.params["phi_y"] == 0.125 and nk.model.params["sigma"] == 1 and nk.model.params["beta"] == 0.99
    means = nk_means(s["data"])  # the sample's means: the model fits the data demeaned
    assert means == pytest.approx({"gap_ss": -0.4918, "pi_ss": 2.1545, "r_ss": 1.4308}, abs=1e-4)
    assert dict(nk.measurement.params) == pytest.approx(means)
    fit = s["estimated"]
    assert fit.params.names == ESTIMATED and fit.provenance.sample == ("1985Q1", "2019Q4")
    p = dict(zip(fit.params.names, map(float, fit.params.values)))
    assert p["phi_pi"] == pytest.approx(PHI_PI_MODE, abs=0.01)
    assert p["kappa"] == pytest.approx(0.636, abs=0.02) and p["rho"] == pytest.approx(0.855, abs=0.01)
    assert fit.stats["loglike"] == pytest.approx(-445.37, abs=0.1)
    post = s["posterior"]
    assert post.names == ESTIMATED and post.draws.shape == (2, 3000, len(ESTIMATED))
    assert np.all((post.acceptance > 0.2) & (post.acceptance < 0.4))
    notes = " ".join(post.summary().notes)
    assert "Acceptance rate: " + ", ".join(f"{a:.2f}" for a in post.acceptance) in notes
    rhat = post.summary().to_frame()["R-hat"].astype(float)
    assert rhat.max() < 1.05  # converged (1000 draws a chain do not, with these shocks)
    low, high = hpd(post["phi_pi"], 0.9)
    assert post.mean["phi_pi"] == pytest.approx(2.37, abs=0.03) and 1 < low < 2.2 and 2.5 < high < 2.75
    assert (post.mean["phi_pi"] - 1.5) / 0.25 > 3  # moved some 3.5 prior standard deviations from its prior's mean
    ident = s["identification"]
    assert ident.identified  # full rank, 8 of 8; but collinear pairs:
    table = ident.summary().to_frame()
    assert table.loc["phi_pi", "status"] == "identified" and table.loc["kappa", "status"] == "highly collinear"
    assert table.loc["kappa", "most like"] == "sd_epi" and float(table.loc["kappa", "pairwise"]) > 0.99


def test_every_value_has_a_source(built):
    data = built["data"]
    for name in ("gap", "infl", "rate"):
        var = data.variables[name]
        assert var.label and var.units and var.source and f"vintage of {VINTAGE}" in var.source, name
    assert "GDPPOT" in data.variables["gap"].source and "Congressional Budget Office" in data.variables["gap"].source
    sources = built["nk"].sources
    assert set(ESTIMATED) | {"sigma", "beta", "phi_y", "gap_ss", "pi_ss", "r_ss"} <= set(sources)
    for name in ("phi_pi", "rho", "rho_d", "rho_u"):
        assert "Smets and Wouters (2007)" in sources[name] and "prior" in sources[name]
    assert "Taylor (1993)" in sources["phi_y"] and "two modes" in sources["phi_y"]
    assert "not their exact values" in sources["kappa"]  # cited "after", honestly
    load = built.history[0].command  # the snapshot, read as a file, at ALFRED's vintage
    assert type(load).__name__ == "LoadData" and str(load.path).endswith("us_macro.parquet")
    assert built["data"].meta.extra["vintage"] == VINTAGE
    prov = built["estimated"].provenance
    assert prov.sample_source == "explicit" and prov.nobs == 140 and prov.data_fingerprint and prov.converged
    method = built["posterior"].provenance.method
    assert method["chains"] == 2 and method["draws"] == 3000 and len(method["acceptance"]) == 2


def test_its_opening_windows_ask_the_question_on_views_they_have(built):
    from pymetrix.demos import headline, needs, title
    from pymetrix.views import view_sections

    windows, note = headline("nk_estimation")
    assert windows[-1] == ("fed_response", "Figure")  # on top
    assert len(f"Demo nk_estimation: {note}. History shows each step.") <= 130  # whole in the status bar at 1366 pixels
    for obj, view in windows:
        assert view in [t for t, _ in view_sections(built[obj])]
    assert title("nk_estimation") == "New Keynesian estimation"
    assert {"EstimateModel", "RunMCMC", "CheckIdentification", "DataContributions", "FigureOptions"} <= set(needs("nk_estimation"))
    figure = dict(view_sections(built["fed_response"]))["Figure"]
    assert figure.title == QUESTION and figure.panels[0].title == "phi_pi"
    assert f"posterior mean {built['posterior'].mean['phi_pi']:.2f}" in figure.subtitle
    for caveat in ("conditional on phi_y = 0.125", "teaching shorthand", "generalised Taylor principle", "zero lower bound",
                   "1987-2007"):
        assert caveat in figure.footnote, caveat
    sections = dict(view_sections(built["posterior"]))
    assert "Impulse responses" in sections and sections["Impulse responses"].panels  # posterior bands


@pytest.mark.slow  # the demo again in a fresh process: some 25 s
def test_its_script_reads_the_snapshot_as_a_file_and_replays(built, tmp_path):
    script = built.script()
    assert "data = Dataset.read(" in script and "us_macro.parquet" in script and "Dataset.example" not in script
    assert "observe_gap=True" in script and "rho_d=0.5" in script and "rho_u=0.5" in script
    path = tmp_path / "nk_estimation.py"
    path.write_text(script + "\nimport json\nprint(json.dumps({'mode': [float(v) for v in estimated.params.values], "
                             "'draws': [float(v) for v in posterior.draws.mean(axis=(0, 1))]}))\n", encoding="utf-8")
    run = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-2000:]
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert np.allclose(out["mode"], built["estimated"].params.values)
    assert np.allclose(out["draws"], built["posterior"].draws.mean(axis=(0, 1)))  # the same seed: the same draws


@pytest.mark.slow  # reopened, its steps run again: some 25 s
def test_it_saves_and_reopens_without_trusting_code(built, tmp_path, monkeypatch, tmp_path_factory):
    from zipfile import ZipFile

    from pymetrix.commands import load_project, save_project
    from pymetrix.commands.project import outside_reads, project_code

    path = save_project(built, tmp_path / "nk_estimation.pymx")
    assert "data/data.parquet" in set(ZipFile(path).namelist())  # its input, kept
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path_factory.mktemp("another_user")))  # one who trusts nothing yet
    info = project_code(path)
    assert not info.steps and not info.needs_trust
    reopened = load_project(path)
    reopened.compute()
    assert outside_reads(reopened) == [] and all(r.ok for r in reopened.history)
    assert np.allclose(reopened["estimated"].params.values, built["estimated"].params.values)
    assert reopened.script() == built.script()


@pytest.fixture
def alfred(monkeypatch):
    """ALFRED's downloads, stood in for by the snapshot: each monthly series' three months the quarter's average."""
    from pymetrix.ext import connectors

    monkeypatch.setattr(socket.socket, "connect", _refuse)
    monkeypatch.setattr(socket, "create_connection", _refuse)
    snapshot = Dataset.example("us_macro").frame
    asked = []

    def get(url):
        asked.append(url)
        sid = url.split("id=")[1].split("&")[0]
        day = url.split("vintage_date=")[1].split("&")[0]
        values = snapshot[sid.lower()]
        if sid.lower() in ("pcepi", "fedfunds"):
            values = pd.Series(np.repeat(values.to_numpy(), 3), index=pd.period_range("1960-01", periods=3 * len(values), freq="M"))
        dates = values.index.to_timestamp().strftime("%Y-%m-%d")
        body = f"observation_date,{sid}_{day.replace('-', '')[:6]}09\n" + "".join(f"{d},{v!r}\n" for d, v in zip(dates, values))
        return body.encode()

    monkeypatch.setattr(connectors, "_get", get)
    return asked


@pytest.mark.slow  # the demo again, on the stand-in's data: some 25 s
def test_the_live_version_reads_alfred_with_the_same_results(alfred, built):
    s = demo("nk_estimation", live=True)
    assert all(r.ok for r in s.history), [str(getattr(r, "error", "")) for r in s.history if not r.ok]
    assert "RunCode" not in [type(r.command).__name__ for r in s.history]
    assert len(alfred) == 4 and all("alfredgraph.csv" in a and f"vintage_date={VINTAGE}" in a for a in alfred)
    a, b = s["data"].frame.loc["1985Q1":"2019Q4"], built["data"].frame.loc["1985Q1":"2019Q4"]
    assert np.allclose(a[["gap", "infl", "rate"]].to_numpy(float), b[["gap", "infl", "rate"]].to_numpy(float))
    assert np.allclose(s["estimated"].params.values, built["estimated"].params.values, atol=1e-6)
