"""Release gates, continued: the journeys users take most often, each run three ways, which must agree.

As in tests/test_release_gates.py (whose helpers are repeated here, so that these run without openpyxl), each journey is run (a) through the desktop's commands, as
the dialogs run them, (b) as the Python script the session writes (``Session.script()`` in a fresh namespace, and
File > Export > Script with its inputs in a fresh process) and (c) as a saved project reopened with ``load_project``;
the paths must agree on the values, periods, units, sample and cautions. Each journey also records the values it
checks (to 1e-6, relative), so that a later change in the results is seen here, and checks a few of them by hand.

Gate 3: a CSV file, growth rates and a derived series, an equation with HAC standard errors on a span, residual
tests, a dynamic forecast and a Markdown report (and a static forecast past the data's end, which says why it fails).

Gate 4: a VAR: lag length compared and chosen by Akaike's criterion, impulse responses with bootstrap bands and the
variance decomposition.

Gate 5: every bundled demo, on its bundled data (no network): built, its script run both ways, the project reopened by
its author and by another user (every step computed again). The four slowest are marked slow.

Gate 6: forecast evaluation: two models backtested, compared by Diebold and Mariano's test, combined with equal weights,
and a fan chart from the combination's errors.

Gate 7: a nowcast from the bundled vintages (the GDP nowcast demo's): release calendar, data as known on a day, a
bridge equation and its nowcast, and the nowcast tracked release by release with each release's news.

Gate 8: one estimation on a sub-sample set five ways (Set sample, Start and End, Generate series within a named sample
and within Start and End, Rows where), which must agree; and year-only ends on quarterly data, recorded as read today.

Gate 9: a project with matrix steps and typed code, opened by someone who does not trust its code: the safe steps run,
the typed code and what needs it are marked not run, nothing raises; saved again and trusted, everything runs.

Run them with ``pytest -m release_gate`` (docs/releasing.md, "Release gates").
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from pymetrix.commands import (  # noqa: E402
    CombineForecasts,
    CompareBacktests,
    DataAsOf,
    DefineMatrix,
    DeriveSeries,
    EnterMatrix,
    ExportReport,
    FitBridge,
    FitEquation,
    FitVAR,
    GenerateSeries,
    ImpulseResponse,
    LoadData,
    LoadExample,
    MakeFanChart,
    MakeRound,
    MatrixFrom,
    NewSample,
    ReleaseCalendarFromVintages,
    RunBacktest,
    RunTest,
    Session,
    TrackNowcast,
    VarianceDecomposition,
    VARLagOrder,
)
from pymetrix.commands.builtin import Forecast  # noqa: E402
from pymetrix.commands.code import RunCode  # noqa: E402
from pymetrix.commands.nowcast import CombineNowcasts  # noqa: E402
from pymetrix.commands.nowcast_tools import ImportVintages  # noqa: E402
from pymetrix.commands.project import load_project, save_project  # noqa: E402
from pymetrix.commands.samples import SetSample  # noqa: E402
from pymetrix.commands.script_export import export_script  # noqa: E402
from pymetrix.errors import FormulaWarning, SpecificationError  # noqa: E402

pytestmark = pytest.mark.release_gate

MODULE = Path(__file__).stem
RTOL = 1e-6  # the recorded values: a change beyond this is a change in the results


CAUTION = re.compile(r"^Caution: (.*)$", re.MULTILINE)


# -- shared helpers (as tests/test_release_gates.py's, which needs openpyxl to be imported) ---------------------------

def _floats(values) -> list:
    """Floats for JSON: NaN as None."""
    return [None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v) for v in np.asarray(values, float)]


def _agree(a, b, where: str = "") -> None:
    """``a`` and ``b`` agree: numbers to 1e-9 (relative), everything else exactly; ``where`` names the first difference."""
    if isinstance(a, dict) and isinstance(b, dict):
        assert sorted(a) == sorted(b), f"{where}: keys {sorted(a)} != {sorted(b)}"
        for k in a:
            _agree(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b), f"{where}: {len(a)} items != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            _agree(x, y, f"{where}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert a is not None and b is not None and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12), f"{where}: {a!r} != {b!r}"
    else:
        assert a == b, f"{where}: {a!r} != {b!r}"


def _run_script_in_namespace(script: str) -> dict:
    """Run a session's script in a fresh namespace in this process (as the Code window's Run file would)."""
    namespace: dict = {"__name__": "__main__"}
    exec(compile(script, "<session script>", "exec"), namespace)  # noqa: S102 - the session's own script
    return namespace


def _reopen(project: Path) -> tuple[Session, list[str]]:
    """The project opened again, with the warnings opening gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opened = load_project(project, trust=True)
        for step in opened.held():  # exports are not run on opening: run them, as History's Run export... does
            opened.run_held(step)
    # a FormulaWarning is the note a formula carries every time it is read (gdp_nowcast's payrolls*consumption): not
    # something opening went wrong with
    return opened, [str(w.message) for w in caught
                    if issubclass(w.category, UserWarning) and not issubclass(w.category, FormulaWarning)]


# -- the three paths --------------------------------------------------------------------------------------------------

def _run_in_process(script: Path, summary: str, out: Path) -> None:
    """Run an exported script in a fresh Python process (its folder the working directory), then write ``summary``'s
    view of the namespace it leaves to ``out`` as JSON (as tests/test_release_gates.py does, for this module)."""
    code = ("import json, runpy\n"
            f"ns = runpy.run_path({str(script)!r}, run_name='__main__')\n"
            f"import {MODULE} as journeys\n"
            f"json.dump(journeys.{summary}(ns), open({str(out)!r}, 'w'))\n")
    paths = [str(Path(__file__).parent), *(p for p in sys.path if p)]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths), "QT_QPA_PLATFORM": "offscreen"}
    env.pop("PYMETRIX_SKIP_INPUT_CHECK", None)
    done = subprocess.run([sys.executable, "-c", code], cwd=script.parent, env=env, capture_output=True, text=True, timeout=300,
                          check=False)
    assert done.returncode == 0, done.stderr[-4000:]


def _read_and_remove(paths) -> dict:
    """The reports a path wrote, as text, removed so that the next path must write them again."""
    out = {}
    for path in paths:
        out[path.name] = path.read_text(encoding="utf-8")
        path.unlink()
    return out


def three_ways(root: Path, steps: list, summary: str, reports=()) -> dict:
    """``steps`` run through a session (a), its script in a fresh namespace (b1), its exported script in a fresh
    process (b2) and the project saved and reopened (c): each path's summary (this module's function ``summary``) and
    the reports it wrote; the session, its script and the reopened session's warnings too."""
    view = globals()[summary]
    out: dict = {}
    session = Session()
    session.set_mode("manual")
    for step in steps:
        session.run(step)
    out["session"], out["a"], out["a reports"] = session, view(session.objects), _read_and_remove(reports)
    out["script"] = session.script()
    out["b1"], out["b1 reports"] = view(_run_script_in_namespace(out["script"])), _read_and_remove(reports)
    exported = export_script(session, root / "exported")
    _run_in_process(exported, summary, root / "b2.json")
    out["b2"], out["b2 reports"] = json.loads((root / "b2.json").read_text()), _read_and_remove(reports)
    project = save_project(session, root / "journey.pymx")
    opened, out["c warnings"] = _reopen(project)
    # a step that took 2 s or more (EXPENSIVE) and whose saved result is not taken (another build, a result that
    # cannot be pickled) is deferred on opening in Manual mode: the app's Compute. Without it, a slow runner (gate 7's
    # tracking on macOS) leaves the result out and the summary fails with a KeyError
    opened.compute()
    out["opened"], out["c"], out["c reports"] = opened, view(opened.objects), _read_and_remove(reports)
    return out


PATHS = ["b1", "b2", "c"]


def _test(result) -> dict:
    return {"statistic": float(result.statistic), "p_value": float(result.p_value),
            "df": json.loads(json.dumps(result.df, default=float)) if result.df is not None else None}


def _sample(fit) -> dict:
    prov = fit.provenance
    return {"nobs": int(prov.nobs), "sample": list(prov.sample), "dropped": int(prov.dropped),
            "dropped_rows": json.loads(json.dumps(prov.dropped_rows)), "sample_source": prov.sample_source,
            "sample_definition": dict(prov.sample_definition or {}), "fingerprint": prov.data_fingerprint}


# == Gate 3: CSV -> growth rates -> robust equation -> residual tests -> forecast -> report =========================

G3_PERIODS = pd.period_range("2000Q1", periods=60, freq="Q")
G3_FIT_END = "2012Q4"
G3_FORECAST = ("2013Q1", "2014Q4")
G3_DATE = "2026-12-01"


def gate3_values() -> pd.DataFrame:
    """Output (gdp) driven by income (inc) in growth rates, and a price index: 2000Q1 to 2014Q4, 3 decimals."""
    rng = np.random.default_rng(20261201)
    inc = np.cumsum(rng.normal(0.5, 1.0, len(G3_PERIODS))) + 100
    gdp = np.empty(len(G3_PERIODS))
    gdp[0] = 100.0
    for t in range(1, len(gdp)):
        gdp[t] = gdp[t - 1] * np.exp(0.002 + 0.3 * (inc[t] - inc[t - 1]) / 100 + rng.normal(0, 0.004))
    prices = 100 * np.cumprod(np.r_[1.0, 1 + rng.normal(0.005, 0.002, len(gdp) - 1)])
    return pd.DataFrame({"gdp": np.round(gdp, 3), "inc": np.round(inc, 3), "prices": np.round(prices, 3)}, index=G3_PERIODS)


def gate3_csv(path: Path, frame: pd.DataFrame) -> Path:
    frame.rename_axis("quarter").reset_index().assign(quarter=lambda f: f["quarter"].astype(str)).to_csv(path, index=False)
    return path


def gate3_steps(csv: Path, report: Path) -> list:
    return [LoadData(str(csv), time="quarter", freq="Q"),
            GenerateSeries("g", "400*dlog(gdp)", keep_updated=False),  # growth rates, % a year
            GenerateSeries("gi", "400*dlog(inc)", keep_updated=False),
            DeriveSeries("real", "gdp / prices * 100"),  # a derived series: it follows its formula
            FitEquation("g ~ gi + g[-1]", cov="hac", hac_lags=4, end=G3_FIT_END, name="fit"),
            RunTest("fit", "breusch_godfrey", options="lags=4", name="bg"),
            RunTest("fit", "jarque_bera", options="", name="jb"),
            Forecast("fit", *G3_FORECAST, dynamic=True, name="fc"),
            ExportReport("fit, bg, jb, fc", path=str(report), title="Output and income", date=G3_DATE)]


def gate3_summary(objects) -> dict:
    data, fit, fc = objects["data"], objects["fit"], objects["fc"]
    frame = fc.to_frame()
    return {
        "data": {"periods": [str(p) for p in data.frame.index], **{k: _floats(data.frame[k]) for k in ("g", "gi", "real")},
                 "real derived": str(data.variables["real"].derived_from)},
        "fit": {"names": list(fit.params.names), "params": _floats(fit.params.values),
                "se": _floats(np.sqrt(np.diag(fit.params.cov))), "method": dict(fit.provenance.method), **_sample(fit)},
        "bg": _test(objects["bg"]), "jb": _test(objects["jb"]),
        "fc": {"periods": [str(p) for p in frame.index], **{k: _floats(frame[k]) for k in ("forecast", "se", "actual")}},
    }


@pytest.fixture(scope="module")
def gate3(tmp_path_factory):
    root = tmp_path_factory.mktemp("gate3")
    frame = gate3_values()
    csv = gate3_csv(root / "macro.csv", frame)
    report = root / "out" / "growth.md"
    report.parent.mkdir()
    return {"frame": frame, **three_ways(root, gate3_steps(csv, report), "gate3_summary", [report])}


@pytest.mark.parametrize("path", PATHS)
def test_gate3_paths_agree(gate3, path):
    _agree(gate3["a"], gate3[path], path)
    assert gate3[f"{path} reports"] == gate3["a reports"], path


def test_gate3_by_hand(gate3):
    """The growth rates, least squares with Newey-West standard errors (4 lags, the n/(n-k) correction) on the span
    and the Breusch-Godfrey and Jarque-Bera tests of its residuals, by statsmodels."""
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import acorr_breusch_godfrey
    from statsmodels.stats.stattools import jarque_bera

    a, frame = gate3["a"], gate3["frame"]
    g = 400 * np.log(frame["gdp"]).diff()
    gi = 400 * np.log(frame["inc"]).diff()
    np.testing.assert_allclose(a["data"]["g"][1:], g.to_numpy()[1:], rtol=1e-12)
    np.testing.assert_allclose(a["data"]["real"], (frame["gdp"] / frame["prices"] * 100).to_numpy(), rtol=1e-12)
    rows = pd.DataFrame({"g": g, "gi": gi, "lag": g.shift(1)}).loc[:pd.Period(G3_FIT_END, "Q")].dropna()
    X = sm.add_constant(rows[["gi", "lag"]].to_numpy())
    ols = sm.OLS(rows["g"].to_numpy(), X).fit(cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": True})
    np.testing.assert_allclose(a["fit"]["params"], ols.params, rtol=1e-10)
    np.testing.assert_allclose(a["fit"]["se"], ols.bse, rtol=1e-8)  # use_correction: statsmodels' n / (n - k)
    assert a["fit"]["nobs"] == len(rows) == 50 and a["fit"]["sample"] == ["2000Q3", G3_FIT_END]
    bg = acorr_breusch_godfrey(sm.OLS(rows["g"].to_numpy(), X).fit(), nlags=4)
    np.testing.assert_allclose([a["bg"]["statistic"], a["bg"]["p_value"]], bg[:2], rtol=1e-8)
    jb = jarque_bera(ols.resid)
    np.testing.assert_allclose([a["jb"]["statistic"], a["jb"]["p_value"]], jb[:2], rtol=1e-8)


G3_RECORDED = {  # the results as they are: a change beyond RTOL is a change in the results, to explain in the CHANGELOG
    "params": [0.5535130193, 0.3943589041, 0.0621770746], "se": [0.2453007345, 0.05975199952, 0.09359409232],
    "bg": [12.40816597, 0.01456061444], "jb": [0.4644352296, 0.7927735853],
    "forecast": [2.242880895, 0.9229754507, 1.560416516, 1.344887783, 1.027509591, 1.772408016, 4.955532269, 1.629457638],
    "forecast se": [1.698695155, 1.686824925, 1.687499773, 1.684927901, 1.685745612, 1.688568375, 1.769324405, 1.706841479],
}


def test_gate3_recorded_values(gate3):
    a = gate3["a"]
    assert a["fit"]["names"] == ["const", "gi", "g[-1]"]
    assert a["fit"]["method"]["cov"] == "hac" and a["fit"]["method"]["hac_lags"] == 4 and a["fit"]["method"]["hac_correction"]
    assert a["fit"]["sample_source"] == "explicit" and a["fit"]["sample_definition"] == {"span": [None, G3_FIT_END]}
    assert a["fit"]["dropped_rows"]["rows"] == [["2000Q1", "missing"], ["2000Q2", "lag"]]
    got = {"params": a["fit"]["params"], "se": a["fit"]["se"], "bg": [a["bg"]["statistic"], a["bg"]["p_value"]],
           "jb": [a["jb"]["statistic"], a["jb"]["p_value"]], "forecast": a["fc"]["forecast"], "forecast se": a["fc"]["se"]}
    for key, value in G3_RECORDED.items():
        np.testing.assert_allclose(got[key], value, rtol=RTOL, err_msg=key)
    assert a["data"]["real derived"] == "gdp / prices * 100"


def test_gate3_a_static_forecast_past_the_data_says_why(gate3):
    """Forecast with Dynamic unticked for quarters after the data's end used to give an empty result and no message;
    it now stops and says why (nothing is kept), and the same step with Dynamic ticked forecasts them."""
    session = gate3["session"]
    names = set(session.objects)
    with pytest.raises(SpecificationError) as refused:
        session.run(Forecast("fit", "2015Q1", "2015Q4", name="past"))
    assert str(refused.value).startswith("no forecast for 2015Q1 to 2015Q4; its data (data) end in 2014Q4: a static forecast")
    assert "Tick Dynamic" in str(refused.value) and set(session.objects) == names
    with pytest.raises(Exception, match=r"2015Q1: missing values for \['gi'\]"):
        session.run(Forecast("fit", "2015Q1", "2015Q4", dynamic=True, name="past"))  # gi is not known after 2014Q4
    session.run(FitEquation("g ~ g[-1]", end=G3_FIT_END, name="ar"))
    session.run(Forecast("ar", "2015Q1", "2015Q4", dynamic=True, name="past"))
    assert [str(p) for p in session["past"].frame.index] == ["2015Q1", "2015Q2", "2015Q3", "2015Q4"]


def test_gate3_forecast_and_report(gate3):
    """The forecast covers the quarters asked, after the span's end, with the outturns beside it; the report holds the
    equation with its HAC standard errors and sample, both tests and the forecast's table, and no caution."""
    a = gate3["a"]
    assert a["fc"]["periods"] == [str(p) for p in pd.period_range(*G3_FORECAST, freq="Q")]
    np.testing.assert_allclose(a["fc"]["actual"], a["data"]["g"][-8:], rtol=1e-12)
    md = gate3["a reports"]["growth.md"]
    assert not CAUTION.findall(md)
    for name, value, se in zip((r"const", r"gi", r"g\[-1\]"), a["fit"]["params"], a["fit"]["se"]):
        assert re.search(rf"\| {name} \| {value:.4f} \| {se:.4f} \|", md), name
    assert "*Method: OLS; HAC standard errors (Newey-West, Bartlett kernel, 4 lags in calendar periods)*" in md
    assert "*Sample: 2000Q3 to 2012Q4, 50 observations (2 dropped)*" in md
    assert "**Table 2. Breusch-Godfrey LM**" in md and "**Table 3. Jarque-Bera**" in md
    for period, value in zip(a["fc"]["periods"], a["fc"]["forecast"]):
        assert f"| {period} | {value:.4f} |" in md


# == Gate 4: VAR: lags chosen -> fit -> impulse responses with bands -> variance decomposition -> saved and reopened ==

G4_VARS = ["dly", "dli", "dlc"]


def gate4_steps() -> list:
    return [LoadExample("sample_macro"),
            *[GenerateSeries(f"dl{v}", f"400*dlog({v})", keep_updated=False) for v in ("y", "i", "c")],
            VARLagOrder(", ".join(G4_VARS), max_lags=6, name="lags"),
            FitVAR(", ".join(G4_VARS), lags="aic", max_lags=6, name="var"),
            ImpulseResponse("var", periods=12, draws=200, seed=7, coverage=0.9, name="irf"),
            VarianceDecomposition("var", periods=12, name="fevd")]


def gate4_summary(objects) -> dict:
    lags, var, irf, fevd = (objects[k] for k in ("lags", "var", "irf", "fevd"))
    prov = var.provenance
    return {
        "lags": {"best": {k: int(v) for k, v in dict(lags.best).items()}, "aic": _floats(lags.table.to_frame()["AIC"])},
        "var": {"lags": int(var.lags), "coefs": _floats(np.ravel(var.coefs)), "sigma": _floats(np.ravel(var.sigma)),
                "nobs": int(prov.nobs), "sample": list(prov.sample), "fingerprint": prov.data_fingerprint},
        "irf": {"shocks": list(irf.shocks), "responses": list(irf.responses), "coverage": float(irf.coverage),
                "bootstrap": str(irf.bootstrap), "identification": str(irf.identification),
                **{k: _floats(np.ravel(getattr(irf, k))) for k in ("values", "lower", "upper")}},
        "fevd": {"shocks": list(fevd.shocks), "values": _floats(np.ravel(fevd.values))},
    }


@pytest.fixture(scope="module")
def gate4(tmp_path_factory):
    return three_ways(tmp_path_factory.mktemp("gate4"), gate4_steps(), "gate4_summary")


@pytest.mark.parametrize("path", PATHS)
def test_gate4_paths_agree(gate4, path):
    _agree(gate4["a"], gate4[path], path)


def test_gate4_by_hand(gate4):
    """The lag length chosen by Akaike's criterion is the fit's; the VAR's coefficients and the Cholesky responses and
    variance shares, by statsmodels on the same rows."""
    from statsmodels.tsa.api import VAR as SmVAR

    a, session = gate4["a"], gate4["session"]
    assert a["lags"]["best"]["aic"] == a["var"]["lags"] == 2
    frame = session["data"].frame[G4_VARS].dropna()
    sm = SmVAR(frame.to_numpy()).fit(2, trend="c")
    np.testing.assert_allclose(a["var"]["coefs"], np.ravel(sm.coefs), rtol=1e-10)
    assert a["var"]["nobs"] == sm.nobs == 97 and a["var"]["sample"] == ["2000Q4", "2024Q4"]
    np.testing.assert_allclose(np.reshape(a["irf"]["values"], (13, 3, 3)), sm.irf(12).orth_irfs, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(np.reshape(a["fevd"]["values"], (12, 3, 3)), np.transpose(sm.fevd(12).decomp, (1, 0, 2)),
                               rtol=1e-8, atol=1e-12)


G4_RECORDED = {
    "aic": [6.838599595, 6.20452079, 6.111868894, 6.203207173, 6.254222588, 6.322011362, 6.448556963],
    "sigma": [18.96150422, 10.1726381, 20.00599739, 10.1726381, 27.99020574, 8.445795111, 20.00599739, 8.445795111, 22.39416741],
    "impact": [4.354480936, 0.0, 0.0, 2.336131044, 4.746861857, 0.0, 4.594347221, -0.4818345527, 1.026633569],
    "h4": [0.1371387841, -0.07124578475, 0.1021990573, 0.7366028542, -0.5039423495, 0.5283818595, 0.1394397429,
           -0.04895402099, 0.09606427884],
    "lower h4": [-0.06308352997, -0.3024632148, -0.1480146771, 0.2065061131, -1.217504641, -0.1723656648, -0.1260655106,
                 -0.319934105, -0.1811904496],
    "upper h4": [0.4311339569, 0.1896593113, 0.3536362156, 1.400304459, 0.1830603677, 1.264354076, 0.4669102293, 0.2734332643,
                 0.4078763784],
    "fevd h12": [0.9859704129, 0.008258507073, 0.005771080036, 0.2360908474, 0.7194456943, 0.04446345826, 0.9109394598,
                 0.01418893245, 0.07487160777],
}


def test_gate4_recorded_values(gate4):
    """The criteria, the error covariance, the responses on impact and at four quarters with their 90% bootstrap band
    (200 draws, seed 7) and the variance shares at twelve quarters, as they are."""
    a = gate4["a"]
    irf = {k: np.reshape(a["irf"][k], (13, 3, 3)) for k in ("values", "lower", "upper")}
    got = {"aic": a["lags"]["aic"], "sigma": a["var"]["sigma"], "impact": irf["values"][0], "h4": irf["values"][4],
           "lower h4": irf["lower"][4], "upper h4": irf["upper"][4], "fevd h12": np.reshape(a["fevd"]["values"], (12, 3, 3))[-1]}
    for key, value in G4_RECORDED.items():
        np.testing.assert_allclose(np.ravel(got[key]), value, rtol=RTOL, atol=1e-12, err_msg=key)
    assert a["irf"]["identification"] == "Cholesky (VAR order)" and a["irf"]["shocks"] == G4_VARS


def test_gate4_bands_hold_the_estimate(gate4):
    a = gate4["a"]
    values, lower, upper = (np.reshape(a["irf"][k], (13, 3, 3)) for k in ("values", "lower", "upper"))
    assert a["irf"]["coverage"] == 0.9 and "200 of 200 draws" in a["irf"]["bootstrap"]
    assert (lower <= upper).all() and (lower[0] <= values[0]).all() and (values[0] <= upper[0]).all()
    shares = np.reshape(a["fevd"]["values"], (12, 3, 3))
    np.testing.assert_allclose(shares.sum(axis=2), 1.0, rtol=1e-12)


# == Gate 6: forecast evaluation: two models backtested -> Diebold-Mariano -> combined -> fan chart ===================

def gate6_steps() -> list:
    return [LoadExample("sample_macro"),
            GenerateSeries("dly", "400*dlog(y)", keep_updated=False), GenerateSeries("dli", "400*dlog(i)", keep_updated=False),
            FitVAR("dly, dli", lags="1", name="var"),
            FitEquation("dly ~ dly[-1]", name="ar"),
            RunBacktest("var", "2015Q1", "2022Q4", horizon=4, name="bt_var"),
            RunBacktest("ar", "2015Q1", "2022Q4", horizon=4, name="bt_ar"),
            CompareBacktests("bt_var", "bt_ar", "dly", horizon=1, name="dm"),
            CombineForecasts("bt_var, bt_ar", name="combo"),
            Forecast("ar", "2025Q1", "2025Q4", dynamic=True, name="fc"),
            MakeRound("fc", "baseline", as_name="dly", name="rnd", made="2026-12-01T09:00:00"),
            MakeFanChart("rnd", uncertainty_from="backtest", backtest="combo", name="fan")]


def _errors(bt, variable: str = "dly") -> dict:
    e = bt.errors
    e = e[e["variable"] == variable]
    return {"origins": [str(p) for p in e["origin"]], "targets": [str(p) for p in e["target"]],
            "horizon": [int(h) for h in e["horizon"]], **{k: _floats(e[k]) for k in ("forecast", "actual", "error")}}


def gate6_summary(objects) -> dict:
    fan = objects["fan"]
    return {"bt_var": _errors(objects["bt_var"]), "bt_ar": _errors(objects["bt_ar"]), "combo": _errors(objects["combo"]),
            "weights": _floats(objects["combo"].weights["weight"]), "dm": {**_test(objects["dm"]), "name": objects["dm"].name},
            "fan": {"periods": [str(p) for p in fan.parameters.index],
                    **{k: _floats(fan.parameters[k]) for k in ("mode", "uncertainty")}}}


@pytest.fixture(scope="module")
def gate6(tmp_path_factory):
    return three_ways(tmp_path_factory.mktemp("gate6"), gate6_steps(), "gate6_summary")


@pytest.mark.parametrize("path", PATHS)
def test_gate6_paths_agree(gate6, path):
    _agree(gate6["a"], gate6[path], path)


G6_RECORDED = {"dm": [0.3728660383, 0.7117855571],
               "bt_var": [3.331911041, 3.256760975, 3.40773505, 3.466116987],  # RMSE at horizons 1 to 4
               "bt_ar": [3.317032617, 3.276352773, 3.38908966, 3.452173262],
               "mode": [2.798891752, 3.592840235, 3.450762941, 3.476187711],
               "uncertainty": [3.322709106, 3.265234888, 3.39785301, 3.458981352]}


def test_gate6_by_hand(gate6):
    """Diebold and Mariano's test with Harvey, Leybourne and Newbold's correction at horizon 1 from the two backtests'
    errors; the equal-weight combination's errors are the mean of the two; the fan's uncertainty is its RMSE by horizon
    and its mode the forecast."""
    from scipy import stats

    a = gate6["a"]
    one = [i for i, h in enumerate(a["bt_ar"]["horizon"]) if h == 1]
    e_var, e_ar = (np.array(a[k]["error"])[one] for k in ("bt_var", "bt_ar"))
    assert a["bt_var"]["targets"] == a["bt_ar"]["targets"] == a["combo"]["targets"]
    d = e_var ** 2 - e_ar ** 2
    n = len(d)
    assert n == 32 and a["bt_ar"]["origins"][0] == "2015Q1" and a["bt_ar"]["origins"][-1] == "2022Q4"
    dm = d.mean() / np.sqrt(d.var() / n) * np.sqrt((n - 1) / n)
    np.testing.assert_allclose(a["dm"]["statistic"], dm, rtol=1e-10)
    np.testing.assert_allclose(a["dm"]["p_value"], 2 * stats.t.sf(abs(dm), n - 1), rtol=1e-10)
    np.testing.assert_allclose(a["combo"]["error"], (np.array(a["bt_var"]["error"]) + np.array(a["bt_ar"]["error"])) / 2, rtol=1e-12)
    assert set(a["weights"]) == {0.5}
    errors = pd.DataFrame(a["combo"])
    rmse = errors.groupby("horizon")["error"].apply(lambda e: float(np.sqrt((e ** 2).mean())))
    assert a["fan"]["periods"] == [str(p) for p in pd.period_range("2025Q1", "2025Q4", freq="Q")]
    np.testing.assert_allclose(a["fan"]["uncertainty"], rmse.to_numpy(), rtol=1e-12)
    for key, value in G6_RECORDED.items():  # as they are
        if key == "dm":
            np.testing.assert_allclose([a["dm"]["statistic"], a["dm"]["p_value"]], value, rtol=RTOL)
        elif key in ("mode", "uncertainty"):
            np.testing.assert_allclose(a["fan"][key], value, rtol=RTOL, err_msg=key)
        else:
            e, h = np.array(a[key]["error"]), np.array(a[key]["horizon"])
            np.testing.assert_allclose([np.sqrt(np.mean(e[h == i] ** 2)) for i in (1, 2, 3, 4)], value, rtol=RTOL, err_msg=key)
    np.testing.assert_allclose(a["fan"]["mode"], gate6["session"]["fc"].to_frame()["forecast"].to_numpy(), rtol=1e-12)


# == Gate 8: one estimation on a sub-sample set every way: Sample dialog, span fields, Within, Rows where ==============

G8_SPAN = ("2001Q1", "2008Q4")
G8_YEARS = ("2001", "2002")  # year-only ends on quarterly data: how each way reads them is recorded below
G8_WAYS = ("dialog", "span", "within", "within_span", "where")


def _gate8_ways(start: str, end: str, tag: str) -> list:
    """The equation dly ~ dly[-1] on ``start`` to ``end``, each way a user can say so: an active sample from a named
    sample (Sample > Set sample), the equation's own Start and End, the dependent variable generated only within the
    sample (Generate series > Within: the named sample, or Start and End: EViews' smpl before an assignment), and
    Rows where; each fit saved as <way>_<tag>."""
    sample = f"sub_{tag}"
    return [NewSample(sample, start=start, end=end),
            SetSample("data", sample=sample), FitEquation("dly ~ dly[-1]", name=f"dialog_{tag}"), SetSample("data"),
            FitEquation("dly ~ dly[-1]", start=start, end=end, name=f"span_{tag}"),
            GenerateSeries(f"dly_{tag}", "dly", within=sample, keep_updated=False), FitEquation(f"dly_{tag} ~ dly[-1]", name=f"within_{tag}"),
            GenerateSeries(f"dly_{tag}_s", "dly", start=start, end=end, keep_updated=False),
            FitEquation(f"dly_{tag}_s ~ dly[-1]", name=f"within_span_{tag}"),
            FitEquation("dly ~ dly[-1]", where=f"time >= '{start}' and time <= '{end}'", name=f"where_{tag}")]


def gate8_steps() -> list:
    return [LoadExample("sample_macro"), GenerateSeries("dly", "400*dlog(y)", keep_updated=False),
            *_gate8_ways(*G8_SPAN, "q"), *_gate8_ways(*G8_YEARS, "y"), FitEquation("dly ~ dly[-1]", name="all")]


def gate8_summary(objects) -> dict:
    out = {}
    for name in [f"{w}_{t}" for t in ("q", "y") for w in G8_WAYS] + ["all"]:
        fit = objects[name]
        prov = fit.provenance
        out[name] = {"params": _floats(fit.params.values), "se": _floats(np.sqrt(np.diag(fit.params.cov))), "nobs": int(prov.nobs),
                     "sample": list(prov.sample), "sample_source": prov.sample_source}
    out["active"] = str(objects["data"].meta.sample)
    return out


@pytest.fixture(scope="module")
def gate8(tmp_path_factory):
    return three_ways(tmp_path_factory.mktemp("gate8"), gate8_steps(), "gate8_summary")


@pytest.mark.parametrize("path", PATHS)
def test_gate8_paths_agree(gate8, path):
    _agree(gate8["a"], gate8[path], path)


def test_gate8_every_way_gives_the_same_estimate(gate8):
    """The same rows, coefficients and standard errors whichever way the sub-sample is set, and by hand; the active
    sample is cleared afterwards (the last fit uses every row)."""
    a, data = gate8["a"], gate8["session"]["data"].frame
    for tag in ("q", "y"):
        first = a[f"dialog_{tag}"]
        for way in G8_WAYS[1:]:
            got = a[f"{way}_{tag}"]
            _agree({k: first[k] for k in ("params", "se", "nobs", "sample")}, {k: got[k] for k in ("params", "se", "nobs", "sample")},
                   f"{way}_{tag}")
    rows = pd.DataFrame({"y": data["dly"], "lag": data["dly"].shift(1)}).loc[pd.Period(G8_SPAN[0], "Q"):pd.Period(G8_SPAN[1], "Q")]
    X = np.column_stack([np.ones(len(rows)), rows["lag"]])
    params, *_ = np.linalg.lstsq(X, rows["y"].to_numpy(), rcond=None)
    np.testing.assert_allclose(a["dialog_q"]["params"], params, rtol=1e-10)
    assert a["dialog_q"]["nobs"] == 32 and a["dialog_q"]["sample"] == list(G8_SPAN)
    assert a["dialog_q"]["sample_source"] == "active sample of the dataset" and a["span_q"]["sample_source"] == "explicit"
    assert a["all"]["sample"] == ["2000Q3", "2024Q4"] and a["all"]["nobs"] == 98 and a["active"] == "None"
    np.testing.assert_allclose(a["dialog_q"]["params"], [5.132520594, -0.2422683283], rtol=RTOL)  # as they are
    np.testing.assert_allclose(a["dialog_q"]["se"], [1.095294428, 0.1575728728], rtol=RTOL)
    np.testing.assert_allclose(a["dialog_y"]["params"], [2.647989027, -0.0741750093], rtol=RTOL)  # 2001Q1 to 2002Q4
    np.testing.assert_allclose(a["all"]["params"], [4.093702665, -0.178950268], rtol=RTOL)


def test_gate8_rows_where_naming_what_the_data_lack_says_so(gate8):
    """Rows where naming neither a series nor an axis (year, on quarterly data whose axis is time) gave pandas'
    UndefinedVariableError; it is a SpecificationError naming the axes the condition can use, and nothing is kept."""
    session = gate8["session"]
    names = set(session.objects)
    with pytest.raises(SpecificationError) as refused:
        session.run(FitEquation("dly ~ dly[-1]", where="year >= 2015", name="where_year"))
    assert str(refused.value) == ("row condition 'year >= 2015': name 'year' is not defined: a condition reads the data's "
                                  "series and its axes (here: time)")
    assert set(session.objects) == names


def test_gate8_year_only_ends_on_quarterly_data(gate8):
    """Year-only ends on quarterly data ("2001" to "2002"): since 0.1.0a30 the end is the last quarter of its year, so
    the span is 2001Q1 to 2002Q4 (8 quarters), every way alike; before, the end was the year's first quarter (2002Q1,
    5 quarters)."""
    a = gate8["a"]
    for way in G8_WAYS:
        assert a[f"{way}_y"]["sample"] == ["2001Q1", "2002Q4"] and a[f"{way}_y"]["nobs"] == 8, way


# == Gate 9: a project with matrix steps and typed code, opened by someone who does not trust its code ================

G9_MARKER = "typed_code_ran.txt"  # the typed code writes this file: opened untrusted, it must not appear


def gate9_steps(folder: Path) -> list:
    marker = (folder / G9_MARKER).as_posix()
    return [LoadExample("sample_macro"), GenerateSeries("dly", "400*dlog(y)", keep_updated=False), FitEquation("dly ~ dly[-1]", name="fit"),
            MatrixFrom("coefficients", result="fit", name="b"), DefineMatrix("b.T @ b", name="bb"),
            EnterMatrix("1 2\n3 4", rows="r1, r2", cols="c1, c2", name="A"), DefineMatrix("A.inv()", name="Ainv"),
            RunCode("speed = -float(fit.params['dly[-1]'])\ndata = data.with_series(z='dly * 2')\n"
                    f"open({marker!r}, 'w').write('ran')"),
            FitEquation("z ~ dly[-1]", name="fit_z"),  # needs the typed code's series
            DefineMatrix("b * speed", name="bs"),  # needs the typed code's number
            GenerateSeries("w", "dly + 1", keep_updated=False)]  # needs nothing typed


def gate9_summary(objects) -> dict:
    out = {"names": sorted(k for k in objects if not k.startswith("_"))}
    for name in ("b", "bb", "Ainv", "bs"):
        if name in objects:
            out[name] = _floats(np.ravel(np.asarray(objects[name].values if hasattr(objects[name], "values") else objects[name])))
    for name in ("fit", "fit_z"):
        if name in objects:
            out[name] = _floats(objects[name].params.values)
    out["w"] = _floats(objects["data"].frame["w"])
    return out


@pytest.fixture(scope="module")
def gate9(tmp_path_factory):
    """The project made and saved by its author (their code runs: they typed it), then opened as another user who
    trusts nothing (``PYMETRIX_HOME`` elsewhere), saved again by them, and opened once more trusting it."""
    root = tmp_path_factory.mktemp("gate9")
    session = Session()
    for step in gate9_steps(root):
        session.run(step)
    out = {"root": root, "author": gate9_summary(session.objects), "author script": session.script()}
    (root / G9_MARKER).unlink()
    project = save_project(session, root / "shared.pymx")
    home = os.environ.get("PYMETRIX_HOME")
    os.environ["PYMETRIX_HOME"] = str(tmp_path_factory.mktemp("another_user"))
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            opened = load_project(project)  # trust=None: the code runs only if trusted, and this user trusts nothing
        out["opened"], out["warnings"] = opened, [str(w.message) for w in caught]
        out["ran"] = (root / G9_MARKER).exists()
        out["untrusted"] = gate9_summary(opened.objects)
        resaved = save_project(opened, root / "resaved.pymx")
        trusted = load_project(resaved, trust=True)
        out["trusted"], out["trusted ran"] = gate9_summary(trusted.objects), (root / G9_MARKER).exists()
    finally:
        if home is None:
            os.environ.pop("PYMETRIX_HOME", None)
        else:
            os.environ["PYMETRIX_HOME"] = home
    return out


def test_gate9_untrusted_runs_only_the_safe_steps(gate9):
    """The dialog steps run (the matrices among them: their expressions are checked, not Python); the typed code does
    not (its file is not written); the steps that need what it made are marked, saying why; nothing raises."""
    opened = gate9["opened"]
    steps = [(type(r.command).__name__, r.ok, r.skipped, r.error) for r in opened.history]
    assert [s[:3] for s in steps] == [
        ("LoadExample", True, False), ("GenerateSeries", True, False), ("FitEquation", True, False),
        ("MatrixFrom", True, False), ("DefineMatrix", True, False), ("EnterMatrix", True, False), ("DefineMatrix", True, False),
        ("RunCode", False, True), ("FitEquation", False, True), ("DefineMatrix", False, True), ("GenerateSeries", True, False)]
    assert steps[7][3] == "not run: the project's typed code is not trusted"
    assert steps[8][3].startswith("not run: unknown name(s) ['z']") and steps[8][3].endswith("(it may need typed code that was not run)")
    assert steps[9][3] == "not run: no object named 'speed' (it may need typed code that was not run)"
    assert not gate9["ran"]
    assert any("1 step(s) of typed code were not run" in w for w in gate9["warnings"]), gate9["warnings"]
    author, untrusted = gate9["author"], gate9["untrusted"]
    assert untrusted["names"] == ["A", "Ainv", "b", "bb", "data", "fit"]
    _agree({k: author[k] for k in ("b", "bb", "Ainv", "fit", "w")}, {k: untrusted[k] for k in ("b", "bb", "Ainv", "fit", "w")}, "untrusted")
    np.testing.assert_allclose(np.reshape(author["Ainv"], (2, 2)), np.linalg.inv([[1, 2], [3, 4]]), rtol=1e-12)
    np.testing.assert_allclose(author["fit"], [4.093702665, -0.178950268], rtol=RTOL)  # as they are
    np.testing.assert_allclose(author["fit_z"], [8.187405329, -0.357900536], rtol=RTOL)
    np.testing.assert_allclose(author["bs"], np.multiply(author["b"], -author["fit"][1]), rtol=1e-12)
    script = opened.script()
    assert "# Not run when the project was opened (its typed code is not trusted):\n# speed = " in script
    assert "\n# fit_z = " in script and "\n# bs = b * speed" in script and "\ndata = data.with_series(w='dly + 1')" in script


def test_gate9_saved_again_and_trusted_runs_everything(gate9):
    """The steps not run are kept in the project: saved again and opened trusting it, every step runs and every
    result is the author's."""
    assert gate9["trusted ran"]
    _agree(gate9["author"], gate9["trusted"], "trusted")


# == Gate 5: every bundled demo: built, its script run, saved and reopened ===========================================

def _is_result(value) -> bool:
    """A session's result, not what a script imports (pymetrix's names, modules, functions, classes)."""
    import inspect
    import types

    return not (isinstance(value, (types.ModuleType, type)) or inspect.isroutine(value) or callable(value) and not hasattr(value, "__dict__"))


def _numbers(value) -> dict:
    """A result's type and its numbers, by the first of: a dataset's numeric columns, the coefficients, ``to_frame()``'s
    numeric columns. Something that cannot say its numbers says which error it gave (the same in every path)."""
    out: dict = {"type": type(value).__name__}
    try:
        if hasattr(value, "frame") and hasattr(value, "names"):
            frame = value.frame.select_dtypes("number")
            out |= {"columns": [str(c) for c in frame.columns], "rows": [str(i) for i in frame.index]}
        elif hasattr(value, "params") and hasattr(value.params, "values"):
            return out | {"values": _floats(np.ravel(np.asarray(value.params.values, float)))}
        elif hasattr(value, "to_frame"):
            frame = value.to_frame().select_dtypes("number")
            out["rows"] = len(frame)
        else:
            return out
        out["values"] = _floats(np.ravel(frame.to_numpy(float)))
    except Exception as exc:  # noqa: BLE001 - recorded, and compared across the paths
        out["error"] = type(exc).__name__
    return out


def gate5_summary(objects) -> dict:
    import pymetrix

    return {k: _numbers(v) for k, v in sorted(objects.items())
            if not k.startswith("_") and v is not getattr(pymetrix, k, None) and _is_result(v)}


# each built four times (and its script run in a fresh process): over a minute each, and forecast_comparison some 30 s
DEMOS_SLOW = {"nk_estimation", "treasury_curve", "gdp_nowcast", "forecast_comparison"}


def _demo_params():
    import importlib

    demos = importlib.import_module("pymetrix.demos")
    return [pytest.param(name, marks=[pytest.mark.slow] if name in DEMOS_SLOW else []) for name in demos.demos()]


@pytest.mark.parametrize("name", _demo_params())
def test_gate5_demo_three_ways(name, tmp_path, tmp_path_factory, monkeypatch):
    """The demo built (its steps are dialog commands, on the bundled data: no network), its script in a fresh
    namespace and exported with its inputs in a fresh process, the project saved and reopened (its saved results
    read back), and opened by someone else (every step computed again, the slow ones on Compute): the same results,
    each one's numbers."""
    import importlib

    import pymetrix

    demos = importlib.import_module("pymetrix.demos")
    if demos.unavailable(name):
        pytest.skip(demos.unavailable(name))
    monkeypatch.setattr("socket.socket.connect", lambda *a, **k: (_ for _ in ()).throw(OSError("no network in the gates")))
    session = pymetrix.demo(name)
    assert all(r.ok for r in session.history), [(type(r.command).__name__, r.error) for r in session.history if not r.ok]
    a = gate5_summary(session.objects)
    assert set(a) == {k for k in session.objects if not k.startswith("_")}
    assert not [k for k, v in a.items() if "error" in v and v["type"] != "ScenarioSet"], a
    _agree(a, gate5_summary(_run_script_in_namespace(session.script())), "b1")
    exported = export_script(session, tmp_path / "exported")
    _run_in_process(exported, "gate5_summary", tmp_path / "b2.json")
    _agree(a, json.loads((tmp_path / "b2.json").read_text()), "b2")
    project = save_project(session, tmp_path / f"{name}.pymx")
    opened, warned = _reopen(project)
    assert not warned, warned
    opened.compute()  # a step that took 2 s or more (EXPENSIVE) is deferred on opening in Manual mode: the app's Compute
    _agree(a, gate5_summary(opened.objects), "c")
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path_factory.mktemp("another_user")))
    stranger = load_project(project)  # no code typed in a demo: every step runs, the saved results are not trusted
    stranger.compute()  # the slow steps, deferred on opening (Manual mode): the app's Compute
    assert all(r.ok for r in stranger.history), [(type(r.command).__name__, r.note or r.error) for r in stranger.history if not r.ok]
    _agree(a, gate5_summary(stranger.objects), "c stranger")


# == Gate 7: a nowcast from the bundled vintages -> its news release by release -> saved and reopened ================

G7_DAY = "2025-06-30"  # 2025Q2's last day: the bridge equation is estimated on the data as known then
G7_QUARTER = "2025Q2"
G7_MASK = "2020-03 to 2021-06"  # the pandemic's months, left out of estimation (as the GDP nowcast demo does)


def gate7_steps() -> list:
    import importlib

    demos = importlib.import_module("pymetrix.demos")
    return [LoadData(demos.us_snapshot_file("us_activity"), name="monthly"),
            LoadData(demos.us_snapshot_file("us_gdp"), name="quarterly"),
            ImportVintages(demos.us_vintages_file(), name="vintages"),
            GenerateSeries("gy", "400*dlog(gdpc1)", data="quarterly", keep_updated=True),
            GenerateSeries("payrolls", "100*dlog(payems)", data="monthly", keep_updated=True),
            GenerateSeries("ip", "100*dlog(indpro)", data="monthly", keep_updated=True),
            ReleaseCalendarFromVintages("vintages", name="calendar"),
            DataAsOf(G7_DAY, data="monthly", calendar="calendar", name="m_day"),
            DataAsOf(G7_DAY, data="quarterly", release_lags="gdpc1=30", name="q_day"),
            FitBridge("gy ~ payrolls + ip", low="q_day", high="m_day", start="2010Q1", mask=G7_MASK, name="bridge"),
            CombineNowcasts("bridge", low="q_day", high="m_day", name="nowcast"),
            TrackNowcast("bridge", "gy", G7_QUARTER, low="quarterly", high="monthly", before=30, after=29, step=0,
                         release_lags="gdpc1=30", calendar="calendar", vintages="vintages", name="tracking")]


def gate7_summary(objects) -> dict:
    bridge, nowcast, tracking = objects["bridge"], objects["nowcast"], objects["tracking"]
    path, by = tracking.path, tracking.contributions()
    known = {k: {"last": {c: str(objects[k].frame[c].last_valid_index()) for c in objects[k].names}} for k in ("m_day", "q_day")}
    return {**known,
            "bridge": {"params": _floats(bridge.params.values), "names": list(bridge.params.names), **_sample(bridge)},
            "nowcast": {"periods": [str(p) for p in nowcast.index], "values": _floats(nowcast)},
            "tracking": {"dates": [str(d) for d in path.index], "stage": list(path["stage"]),
                         **{k: _floats(path[k]) for k in ("nowcast", "change", "news", "revisions")},
                         "by": {str(c): _floats(by[c]) for c in by.columns}, "actual": float(tracking.actual)}}


@pytest.fixture(scope="module")
def gate7(tmp_path_factory):
    return three_ways(tmp_path_factory.mktemp("gate7"), gate7_steps(), "gate7_summary")


@pytest.mark.parametrize("path", PATHS)
def test_gate7_paths_agree(gate7, path):
    _agree(gate7["a"], gate7[path], path)


G7_RECORDED = {"params": [1.795889059, 4.143663075, 0.2311874923], "nowcast": [2.150355893],
               "path": [2.150483637, 2.162036744, 2.139413668, 2.139413668, 2.139413668, 2.187055565, 2.22065983, 2.22065983,
                        2.22065983],
               "by": {"indpro": -0.007952163545, "payems": 0.06014007106, "revisions": 0.01798828487}, "actual": 2.925051983}


def test_gate7_recorded_values(gate7):
    """The bridge equation (2010Q1 to 2025Q1, the pandemic's months masked), its nowcast on 30 June, the tracking's
    path on each release day to the advance estimate and each release's contribution, as they are."""
    a = gate7["a"]
    assert a["bridge"]["names"] == ["const", "payrolls", "ip"]
    assert a["bridge"]["sample"] == ["2010Q1", "2025Q1"] and a["bridge"]["nobs"] == 55
    t = a["tracking"]
    assert t["dates"] == ["2025-05-31", "2025-06-06", "2025-06-17", "2025-06-18", "2025-06-27", "2025-07-03", "2025-07-16",
                          "2025-07-17", "2025-07-18"]
    np.testing.assert_allclose(a["bridge"]["params"], G7_RECORDED["params"], rtol=RTOL)
    np.testing.assert_allclose(a["nowcast"]["values"], G7_RECORDED["nowcast"], rtol=RTOL)
    np.testing.assert_allclose(t["nowcast"], G7_RECORDED["path"], rtol=RTOL)
    np.testing.assert_allclose(t["actual"], G7_RECORDED["actual"], rtol=RTOL)
    assert sorted(t["by"]) == sorted(G7_RECORDED["by"])
    for name, value in G7_RECORDED["by"].items():
        np.testing.assert_allclose(np.nansum(t["by"][name]), value, rtol=RTOL, err_msg=name)


def test_gate7_news_adds_up_and_uses_only_what_was_out(gate7):
    """On 30 June the data end where their releases did (no figure of the quarter's GDP; June's indicators not out);
    each day's change is its news and revisions, and the releases' contributions add up to the whole change."""
    a = gate7["a"]
    assert a["q_day"]["last"]["gdpc1"] == "2025Q1" and a["m_day"]["last"]["payems"] == "2025-05"
    assert a["nowcast"]["periods"] == [G7_QUARTER]
    t = a["tracking"]
    assert t["dates"][0] == "2025-05-31" and t["dates"][-1] <= "2025-07-29"
    change = np.nan_to_num(t["change"][1:])
    np.testing.assert_allclose(change, np.nan_to_num(t["news"][1:]) + np.nan_to_num(t["revisions"][1:]), atol=1e-12)
    total = sum(np.nansum(v) for v in t["by"].values())
    np.testing.assert_allclose(total, t["nowcast"][-1] - t["nowcast"][0], atol=1e-10)


def test_gate7_a_bridge_estimated_through_an_earlier_quarter_nowcasts_the_next(gate7):
    """Recorded as it is: Start and End on a bridge equation (here to leave the pandemic out by ending in 2019Q4,
    rather than by Mask) make a historical nowcast, of the quarter after the sample's end, said in the nowcast's notes
    and its summary; the current quarter needs the sample to run to the data's end (Mask for the months left out)."""
    session = gate7["session"]
    session.run(FitBridge("gy ~ payrolls + ip", low="q_day", high="m_day", start="2010Q1", end="2019Q4", name="bridge_2019"))
    session.run(CombineNowcasts("bridge_2019", low="q_day", high="m_day", name="nowcast_2019"))
    early = session["nowcast_2019"]
    assert [str(p) for p in early.index] == ["2020Q1"]
    assert early.attrs["nowcast"] == "2020Q1, after the estimation sample's end, 2019Q4"
    assert any(n.startswith("Estimated through 2019Q4: nowcasts on data that run past it start in the quarter after it")
               for n in session["bridge_2019"].summary().notes)
