"""Inspecting IRIS and Dynare model files without running them (issue #30): equivalent files give the same economic
mapping, diagnostics carry codes and lines, ambiguous names are refused, nothing is changed, and the mapping is what
the readers build."""

from __future__ import annotations

import os

import pytest

from pymetrix_macro import read_iris, read_mod
from pymetrix_macro.inspection import inspect_model_file

IRIS = """\
% a small new Keynesian model, IRIS's way
!transition_variables
    "Output gap" y, "Inflation" pi, "Policy rate" i
!transition_shocks
    "Demand shock" ey, epi, ei
!measurement_variables
    obs_y, obs_pi
!parameters
    beta = 0.99, kappa = 0.1, sigma = 1, rho = 0.8, phi_pi = 1.5, phi_y = 0.5
!transition_equations
    "IS curve" y = y{+1} - (1/sigma)*(i - pi{+1}) + ey;
    pi = beta*pi{+1} + kappa*y + epi;
    i = rho*i{-1} + (1 - rho)*(phi_pi*pi + phi_y*y) + ei;
!measurement_equations
    obs_y = y;
    obs_pi = pi;
"""

DYNARE = """\
// the same model, Dynare's way
var y (long_name='Output gap') pi (long_name='Inflation') i (long_name='Policy rate');
varexo ey (long_name='Demand shock') epi ei;
parameters beta kappa sigma rho phi_pi phi_y;
beta = 0.99; kappa = 0.1; sigma = 1; rho = 0.8; phi_pi = 1.5; phi_y = 0.5;
model;
[name='IS curve'] y = y(+1) - (1/sigma)*(i - pi(+1)) + ey;
pi = beta*pi(+1) + kappa*y + epi;
i = rho*i(-1) + (1 - rho)*(phi_pi*pi + phi_y*y) + ei;
end;
shocks;
var ey; stderr 1;
end;
varobs y pi;
steady;
stoch_simul(order=1, irf=20);
"""


@pytest.fixture
def files(tmp_path):
    (tmp_path / "nk.model").write_text(IRIS, encoding="utf-8")
    (tmp_path / "nk.mod").write_text(DYNARE, encoding="utf-8")
    return tmp_path / "nk.model", tmp_path / "nk.mod"


def test_equivalent_iris_and_dynare_files_give_the_same_mapping(files):
    iris, dyn = (inspect_model_file(f) for f in files)
    assert (iris.dialect, dyn.dialect) == ("iris", "dynare") and iris.ok and dyn.ok
    a, b = iris.mapping(), dyn.mapping()
    for role in ("endogenous", "shocks", "parameters"):
        assert a[role] == b[role], role
    assert a["endogenous"] == ["y", "pi", "i"] and a["shocks"] == ["ey", "epi", "ei"]
    # IRIS observes obs_y and obs_pi through measurement equations, Dynare y and pi directly: the same variables
    assert a["observables"] == {"obs_y": ["y"], "obs_pi": ["pi"]} and b["observables"] == {"y": ["y"], "pi": ["pi"]}
    assert sorted(v for vs in a["observables"].values() for v in vs) == sorted(v for vs in b["observables"].values() for v in vs)
    # labels and lines from both
    for r in (iris, dyn):
        y = r.symbols.set_index("name").loc["y"]
        assert y["label"] == "Output gap" and y["role"] == "endogenous"
    assert iris.symbols.set_index("name").loc["y", "line"] == 3 and dyn.symbols.set_index("name").loc["y", "line"] == 2
    eq = iris.equations[iris.equations["block"] == "measurement"].set_index("observable")
    assert eq.loc["obs_pi", "line"] == 16 and eq.loc["obs_pi", "equation"] == "obs_pi = pi"
    assert iris.equations.iloc[0]["label"] == "IS curve" and dyn.equations.iloc[0]["label"] == "IS curve"
    # Dynare's commands are listed, never run
    assert [c for c, _ in dyn.commands] == ["steady", "stoch_simul(order=1, irf=20)"]
    assert set(dyn.diagnostics.loc[dyn.diagnostics["code"] == "not_run", "symbol"]) == {"steady", "stoch_simul"}


def test_the_mapping_is_what_the_readers_build(files):
    iris_file, dyn_file = files
    iris, dyn = inspect_model_file(iris_file), inspect_model_file(dyn_file)
    assert iris.compare(read_iris(iris_file)) == []
    assert dyn.compare(read_mod(dyn_file)) == []
    # and a mismatch is reported: the Dynare model against the IRIS inspection's observables
    assert any(d.startswith("observables") for d in iris.compare(read_mod(dyn_file)))


def test_the_shipped_qpm_and_dynare_fixtures_agree_with_their_readers():
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    qpm = root / "tests" / "fixtures" / "iris" / "qpm_bkl.model"
    report = inspect_model_file(qpm)
    assert report.ok and len(report.names("endogenous")) == len(report.equations[report.equations["block"] == "transition"])
    mod = root / "tests" / "fixtures" / "dynare" / "me_corr_priors.mod"
    report = inspect_model_file(mod)
    assert report.ok and report.compare(read_mod(mod)) == []
    assert set(report.diagnostics.loc[report.diagnostics["code"] == "measurement_error", "symbol"]) <= set(report.mapping()["observables"])


def test_unrecognised_directives_unresolved_symbols_and_collisions_have_lines():
    text = IRIS.replace("!measurement_equations", "!autoswaps\n    i := ei;\n!mystery_block\n    x;\n!measurement_equations")
    text = text.replace("pi = beta*pi{+1} + kappa*y + epi;", "pi = beta*pi{+1} + kappa*y + epi + zeta;")
    text = text.replace("!parameters\n", "!variables\n    sigma\n!parameters\n")
    r = inspect_model_file(text, dialect="iris")
    assert not r.ok
    d = r.diagnostics.set_index("code")
    assert d.loc["ignored_section", "severity"] == "warning" and d.loc["ignored_section", "line"] == 16
    assert d.loc["unknown_section", "severity"] == "error" and d.loc["unknown_section", "line"] == 18
    assert d.loc["unresolved_symbol", "symbol"] == "zeta" and d.loc["unresolved_symbol", "line"] == 14
    dup = d.loc["duplicate_name"]
    assert dup["symbol"] == "sigma" and "endogenous" in dup["message"] and "parameter" in dup["message"]
    assert "ambiguous" in dup["message"]
    assert d.loc["section_alias", "severity"] == "note"  # !variables and !transition_variables are one section
    assert d.loc["equation_count", "severity"] == "error"  # sigma made a fourth transition variable
    # Dynare: an unknown statement, a varobs that is not a variable, a name in two roles
    bad = DYNARE.replace("varobs y pi;", "varobs y pi gdp;\nfrobnicate(1);").replace("parameters beta", "parameters y beta")
    r = inspect_model_file(bad, dialect="dynare")
    d = r.diagnostics.set_index("code")
    assert d.loc["unknown_observable", "symbol"] == "gdp" and d.loc["unknown_observable", "line"] == 14
    assert d.loc["unknown_statement", "symbol"] == "frobnicate" and d.loc["unknown_statement", "severity"] == "warning"
    assert d.loc["duplicate_name", "symbol"] == "y" and not r.ok


def test_inspection_leaves_the_file_and_the_session_unchanged(files, tmp_path):
    from pymetrix.calls import API_CALLS
    from pymetrix.commands import Session

    iris_file, dyn_file = files
    before = {f: (f.read_bytes(), os.stat(f).st_mtime_ns) for f in files}
    listing = sorted(p.name for p in tmp_path.iterdir())
    s = Session()
    for f in files:
        report = inspect_model_file(f)
        assert report.fingerprint.startswith("sha256:")
    assert {f: (f.read_bytes(), os.stat(f).st_mtime_ns) for f in files} == before
    assert sorted(p.name for p in tmp_path.iterdir()) == listing  # no output folders, as Dynare would make
    assert not s.history and not any(spec.function.__name__ == "inspect_model_file" for spec in API_CALLS.values())
    # a Dynare file whose commands would write files: listed, not run
    text = DYNARE + "write_latex_dynamic_model;\nsave_params_and_steady_state('out.txt');\n"
    report = inspect_model_file(text, dialect="dynare")
    assert len(report.commands) == 4 and sorted(p.name for p in tmp_path.iterdir()) == listing


def test_the_dialect_is_found_or_asked_for(files):
    assert inspect_model_file(IRIS).dialect == "iris" and inspect_model_file(DYNARE).dialect == "dynare"
    with pytest.raises(ValueError, match="dialect='iris' or 'dynare'"):
        inspect_model_file("y = 1;\nx = 2;")
    with pytest.raises(ValueError, match="dialect is one of"):
        inspect_model_file(files[0], dialect="matlab")
    r = inspect_model_file(files[0])
    assert "endogenous" in str(r.summary()) and r.to_frame("commands").empty
