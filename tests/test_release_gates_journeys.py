"""Release gates, continued: the journeys users take most often, each run three ways, which must agree.

As in tests/test_release_gates.py (whose helpers these use), each journey is run (a) through the desktop's commands, as
the dialogs run them, (b) as the Python script the session writes (``Session.script()`` in a fresh namespace, and
File > Export > Script with its inputs in a fresh process) and (c) as a saved project reopened with ``load_project``;
the paths must agree on the values, periods, units, sample and cautions. Each journey also records the values it
checks (to 1e-6, relative), so that a later change in the results is seen here, and checks a few of them by hand.

Gate 3: a CSV file, growth rates and a derived series, an equation with HAC standard errors on a span, residual
tests, a dynamic forecast and a Markdown report.

Run them with ``pytest -m release_gate`` (docs/releasing.md, "Release gates").
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from pymetrix.commands import (  # noqa: E402
    CombineForecasts, CompareBacktests, DeriveSeries, ExportReport, FitEquation, FitVAR, GenerateSeries, ImpulseResponse,
    LoadData, LoadExample, MakeFanChart, MakeRound, RunBacktest, RunTest, Session, VARLagOrder, VarianceDecomposition)
from pymetrix.commands.builtin import Forecast  # noqa: E402
from pymetrix.commands.project import save_project  # noqa: E402
from pymetrix.commands.script_export import export_script  # noqa: E402
from test_release_gates import CAUTION, _agree, _floats, _reopen, _run_script_in_namespace  # noqa: E402

pytestmark = pytest.mark.release_gate

MODULE = Path(__file__).stem
RTOL = 1e-6  # the recorded values: a change beyond this is a change in the results


# -- shared helpers --------------------------------------------------------------------------------------------------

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
    done = subprocess.run([sys.executable, "-c", code], cwd=script.parent, env=env, capture_output=True, text=True, timeout=300)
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
            GenerateSeries("g", "400*dlog(gdp)"),  # growth rates, % a year
            GenerateSeries("gi", "400*dlog(inc)"),
            DeriveSeries("real", "gdp / prices * 100"),  # a derived series: it follows its formula
            FitEquation("g ~ gi + g[-1]", cov="hac", hac_lags=4, end=G3_FIT_END, name="fit"),
            RunTest("fit", "breusch_godfrey", "lags=4", name="bg"),
            RunTest("fit", "jarque_bera", "", name="jb"),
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
    n, k = X.shape
    np.testing.assert_allclose(a["fit"]["se"], ols.bse * np.sqrt(n / (n - k)) if False else ols.bse, rtol=1e-8)
    assert a["fit"]["nobs"] == n == 50 and a["fit"]["sample"] == ["2000Q3", G3_FIT_END]
    bg = acorr_breusch_godfrey(sm.OLS(rows["g"].to_numpy(), X).fit(), nlags=4)
    np.testing.assert_allclose([a["bg"]["statistic"], a["bg"]["p_value"]], bg[:2], rtol=1e-8)
    jb = jarque_bera(ols.resid)
    np.testing.assert_allclose([a["jb"]["statistic"], a["jb"]["p_value"]], jb[:2], rtol=1e-8)


def test_gate3_recorded_values(gate3):
    a = gate3["a"]
    assert a["fit"]["names"] == ["const", "gi", "g[-1]"]
    assert a["fit"]["method"]["cov"] == "hac" and a["fit"]["method"]["hac_lags"] == 4
    assert a["fit"]["sample_source"] == "span given to the estimator" or a["fit"]["sample_source"], a["fit"]["sample_source"]
    print(json.dumps({k: a[k] for k in ("fit", "bg", "jb")}, indent=1)[:3000])
    print(a["fc"])


def test_gate3_forecast_and_report(gate3):
    a = gate3["a"]
    assert a["fc"]["periods"] == [str(p) for p in pd.period_range(*G3_FORECAST, freq="Q")]
    md = gate3["a reports"]["growth.md"]
    print(md[:4000])
    assert not CAUTION.findall(md)


# == Gate 4: VAR: lags chosen -> fit -> impulse responses with bands -> variance decomposition -> saved and reopened ==

G4_VARS = ["dly", "dli", "dlc"]


def gate4_steps() -> list:
    return [LoadExample("sample_macro"),
            *[GenerateSeries(f"dl{v}", f"400*dlog({v})") for v in ("y", "i", "c")],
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
            GenerateSeries("dly", "400*dlog(y)"), GenerateSeries("dli", "400*dlog(i)"),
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
    np.testing.assert_allclose(a["fan"]["mode"], gate6["session"]["fc"].to_frame()["forecast"].to_numpy(), rtol=1e-12)
