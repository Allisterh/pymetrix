"""Release gates for 0.1.0a31: at risk and the evaluation of density forecasts, end to end.

Each journey is run three ways (tests/_three_ways.py): (a) every step through its dialog (offscreen Qt, filled in from
the step and accepted), (b) the session's script in a fresh namespace, (c) the project saved and reopened; the paths
must agree on the numbers, labels, periods, sample and provenance.

At risk: a CSV loaded, then Estimate → At risk… with each of the four distributions (skewed t, skew normal, normal on
the upper tail with a few block-bootstrap draws, interpolated on both tails with a restriction and bounds), and Estimate →
At-risk backtest… recursive (expanding) and rolling. Kupiec's and the dynamic quantile test have no dialog for an
at-risk backtest (pymetrix.stats.kupiec and dynamic_quantile; the finance plugin's VaR backtests use them): they are
applied here to each path's backtest hits, from the API, so that the hits agree.

Density evaluation: Forecast → Density calibration tests… on an equation's backtest (both tables, a tail interval and
a threshold), on the at-risk backtest (its predictive distributions) and on a quantile bridge's nowcast backtest (its
skewed-t densities); the PIT histogram's bands and the weighted CRPS columns kept by the backtests.

Run them with ``pytest -m release_gate``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

import _three_ways  # noqa: E402
from _three_ways import agree, floats, three_ways  # noqa: E402

from pymetrix.commands import (  # noqa: E402
    BacktestNowcasts,
    DensityCalibration,
    FitEquation,
    FitQuantileBridge,
    GenerateSeries,
    LoadData,
    LoadExample,
    RunBacktest,
)
from pymetrix.commands.projections import BacktestAtRisk, FitAtRisk  # noqa: E402

pytestmark = pytest.mark.release_gate

DRAWS = 9  # bootstrap draws: few, to keep the gate fast (999 is the usual number)
CALIBRATION_DRAWS = 99  # the fewest the dialog allows


def _plain(value):
    """JSON-safe: NaN to None, numpy scalars to Python."""
    return json.loads(json.dumps(value, default=lambda v: v.item() if hasattr(v, "item") else str(v)).replace("NaN", "null"))


def _frame(frame: pd.DataFrame) -> dict:
    return {"index": [str(i) for i in frame.index], "columns": [str(c) for c in frame.columns],
            **{str(c): floats(frame[c]) for c in frame.columns}}


def _table(table) -> dict:
    """A results table: its title, column names, row labels and cells (numbers as floats)."""
    rows = []
    for row in table.rows:
        rows.append([float(v) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else str(v) for v in row])
    return {"title": str(table.title), "columns": [str(c) for c in table.columns], "rows": _plain(rows)}


def _errors(bt) -> dict:
    """A backtest's rows: origins, targets, horizons, forecasts, outturns, densities, PITs and the (weighted) scores."""
    e = bt.errors
    numeric = [c for c in ("forecast", "actual", "error", "sd", "pit", "crps", "log score", "crps left", "crps right",
                           "crps centre", "crps tails") if c in e.columns]
    return {"origin": [str(v) for v in e["origin"]], "target": [str(v) for v in e["target"]], "horizon": [int(h) for h in e["horizon"]],
            "variable": [str(v) for v in e["variable"]], "density": [str(v) for v in e.get("density", [])],
            **{c: floats(e[c]) for c in numeric}}


# == at risk ===========================================================================================================

PERIODS = pd.period_range("1990Q1", periods=80, freq="Q")


def risk_values() -> pd.DataFrame:
    """Growth g whose location and scale move with financial conditions nfci (a location-scale model), and inflation
    infl on its lag and expectations: 1990Q1 to 2009Q4, 4 decimals."""
    rng = np.random.default_rng(20261221)
    T = len(PERIODS)
    x = np.maximum(rng.normal(0, 0.5, T), -1.6)
    g = np.zeros(T)
    for t in range(1, T):
        g[t] = 2 - 0.5 * x[t - 1] + (1 + 0.6 * x[t - 1]) * rng.normal()
    exp = rng.normal(2, 0.3, T)
    infl = 2 + 0.5 * (exp - 2) + rng.normal(0, 0.5, T)
    return pd.DataFrame({"g": np.round(g, 4), "nfci": np.round(x, 4), "infl": np.round(infl, 4), "expect": np.round(exp, 4)},
                        index=PERIODS)


def risk_steps(csv) -> list:
    return [LoadData(str(csv), time="quarter", freq="Q"),
            FitAtRisk("g", "nfci", horizons="1", name="gar"),  # the skewed t (slow: one horizon)
            FitAtRisk("g", "nfci", horizons="1, 4", fit="skewnormal", end="2007Q4", name="gar_sn"),
            FitAtRisk("g", "nfci", horizons="2", fit="normal", tail="upper", future="point", draws=DRAWS, name="gar_n"),  # with bands
            FitAtRisk("infl", "infl, expect", horizons="1", fit="interpolated", tail="both", restrictions="infl + expect = 1",
                      bounds="infl: 0, 1; expect: 0, 1", name="iar"),
            BacktestAtRisk("gar", "2005Q1", "2006Q4", name="bt_rec"),
            BacktestAtRisk("gar_sn", "2004Q1", "2005Q4", window=40, name="bt_roll"),
            DensityCalibration("bt_rec", interval="the lower tail (0 to 0.25)", draws=CALIBRATION_DRAWS, name="cal_rec"),
            DensityCalibration("bt_roll", table="weighted CRPS", threshold=0.0, name="wcrps_roll")]


def _at_risk(r) -> dict:
    out = {"label": r.label, "dependent": r.dependent, "regressors": list(r.regressors), "horizons": list(r.horizons),
           "levels": list(r.levels), "matched": list(r.matched), "fit": r.fit, "tail": r.tail, "future": r.future,
           "restrictions": list(r.restrictions), "bounds": _plain(r.bounds),
           "provenance": {"nobs": int(r.provenance.nobs), "sample": [str(p) for p in r.provenance.sample],
                          "method": _plain(dict(r.provenance.method)), "fingerprint": r.provenance.data_fingerprint},
           "summary": _table(r.summary())}
    for h in r.horizons:
        out[f"quantiles {h}"] = _frame(r.quantiles(h))
        out[f"risk {h}"] = _frame(r.risk(h))
        out[f"at risk {h}"] = _frame(r.at_risk(h))
        out[f"parameters {h}"] = _frame(r.parameters[h])
        out[f"coefficients {h}"] = {str(q): floats(r.fits[(h, q)].params.values) for q in r.levels}
        if r.bootstrap is not None:
            out[f"bands {h}"] = _frame(r.bands(h))
    if r.bootstrap is not None:
        out["coefficient bands"] = _frame(r.coefficient_bands())
        out["bootstrap"] = {"succeeded": int(r.bootstrap.report.succeeded), "block": int(r.bootstrap.report.block_length)}
    return out


def _hit_tests(bt) -> dict:
    """Kupiec's and the dynamic quantile test of the 5% quantile's hits at horizon 1 (PITs below 0.05), from the API."""
    from pymetrix.stats import dynamic_quantile, kupiec

    e = bt.errors[bt.errors["horizon"] == 1]
    hits = (e["pit"] < 0.05).astype(float).to_numpy()
    q05 = np.array([p.quantile(0.05) for p in e["predictive"]], float)
    k, dq = kupiec(hits, 0.05), dynamic_quantile(hits, q05, 0.05, lags=1)
    return {"hits": floats(hits), "kupiec": [float(k.statistic), float(k.p_value)], "dq": [float(dq.statistic), float(dq.p_value), dq.df]}


def risk_summary(objects) -> dict:
    data = objects["data"]
    out = {"data": {"periods": [str(p) for p in data.frame.index], **{k: floats(data.frame[k]) for k in ("g", "nfci")}}}
    for name in ("gar", "gar_sn", "gar_n", "iar"):
        out[name] = _at_risk(objects[name])
    for name in ("bt_rec", "bt_roll"):
        bt = objects[name]
        out[name] = {"errors": _errors(bt), "label": str(bt.label) if hasattr(bt, "label") else "",
                     "samples": _plain(bt.provenance.spec["estimation samples"]), "hit tests": _hit_tests(bt),
                     "density accuracy": _table(bt.density_accuracy())}
    out["cal_rec"] = _table(objects["cal_rec"])
    out["wcrps_roll"] = _table(objects["wcrps_roll"])
    return out


@pytest.fixture(scope="module")
def risk(tmp_path_factory):
    root = tmp_path_factory.mktemp("a31_risk")
    csv = root / "risk.csv"
    risk_values().rename_axis("quarter").reset_index().assign(quarter=lambda f: f["quarter"].astype(str)).to_csv(csv, index=False)
    return three_ways(root, risk_steps(csv), risk_summary)


@pytest.mark.parametrize("path", ["b", "c"])
def test_at_risk_paths_agree(risk, path):
    agree(risk["a"], risk[path], path)
    assert not risk["c warnings"], risk["c warnings"]


def test_at_risk_script_is_the_dialogs_calls(risk):
    script = risk["script"]
    for line in ("gar = at_risk(data, 'g', ['nfci'], horizons=[1])",
                 "bt_rec = gar.backtest(data, ('2005Q1', '2006Q4'))",
                 "bt_roll = gar_sn.backtest(data, ('2004Q1', '2005Q4'), window=40)",
                 "cal_rec = bt_rec.density_calibration(interval=[0.0, 0.25], draws=99)",
                 "wcrps_roll = bt_roll.weighted_accuracy(threshold=0.0)"):
        assert line in script, line


def test_at_risk_by_hand(risk):
    """What each fit and backtest must be, whichever path made it."""
    s = risk["session"].objects
    gar, sn, n, iar = s["gar"], s["gar_sn"], s["gar_n"], s["iar"]
    assert [r.fit for r in (gar, sn, n, iar)] == ["skewt", "skewnormal", "normal", "interpolated"]
    assert n.bootstrap.report.succeeded == DRAWS and n.bootstrap.draws[2].shape == (DRAWS, 5, 2)
    assert "Bootstrap('block', draws=9)" in risk["script"]
    assert str(sn.provenance.sample[-1]) <= "2007Q4"
    assert list(n.at_risk(2).columns) == ["at risk", "expected longrise", "median"]
    for q in iar.levels:  # the restriction and the bounds hold at every quantile
        p = iar.fits[(1, q)].params
        assert p["infl"] + p["expect"] == pytest.approx(1, abs=1e-8) and -1e-9 <= p["infl"] <= 1 + 1e-9
    rec, roll = s["bt_rec"], s["bt_roll"]
    assert set(rec.errors["horizon"]) == {1} and (rec.errors["density"] == "skewt").all()
    assert set(roll.errors["horizon"]) == {1, 4} and (roll.errors["density"] == "skewnormal").all()
    assert all(v[2] == 40 for v in roll.provenance.spec["estimation samples"].values())  # rolling: 40 periods each
    sizes = [v[2] for k, v in rec.provenance.spec["estimation samples"].items() if k.endswith("h=1")]
    assert sizes == sorted(sizes) and sizes[-1] > sizes[0]  # recursive: expanding
    row = rec.errors.iloc[0]
    assert row["pit"] == pytest.approx(row["predictive"].cdf(row["actual"]))
    assert row["crps"] == pytest.approx(row["predictive"].crps(row["actual"]))
    hits = risk["a"]["bt_rec"]["hit tests"]
    x, m = sum(hits["hits"]), len(hits["hits"])
    if 0 < x < m:  # Kupiec's likelihood ratio by hand
        lr = -2 * ((m - x) * np.log(0.95) + x * np.log(0.05) - (m - x) * np.log(1 - x / m) - x * np.log(x / m))
        assert hits["kupiec"][0] == pytest.approx(lr)


# == density evaluation: an equation's backtest and a quantile bridge's nowcasts =======================================

def density_steps() -> list:
    return [LoadExample("sample_macro", name="quarterly"),
            GenerateSeries("gy", "400*dlog(y)", data="quarterly", keep_updated=False),
            LoadExample("sample_monthly", name="monthly"),
            GenerateSeries("gr", "1200*dlog(retail)", data="monthly", keep_updated=False),
            FitEquation("c ~ c[-1] + y[-1]", data="quarterly", name="fit"),
            RunBacktest("fit", "2012Q1", "2022Q4", data="quarterly", horizon=2, name="bt"),
            DensityCalibration("bt", draws=CALIBRATION_DRAWS, name="cal"),
            DensityCalibration("bt", interval="the upper tail (0.75 to 1)", draws=CALIBRATION_DRAWS, seed=7, name="cal_upper"),
            DensityCalibration("bt", table="weighted CRPS", threshold=0.0, tail="upper", name="wcrps"),
            FitQuantileBridge("gy ~ gr + pmi", "quarterly", "monthly"),
            BacktestNowcasts("qbridge", "gy", "2023Q1", "2024Q4", low="quarterly", high="monthly", before=60, after=0, step=30,
                             reestimate="once", benchmark="none", name="nbt"),
            DensityCalibration("nbt", draws=CALIBRATION_DRAWS, name="cal_now"),
            DensityCalibration("nbt", table="weighted CRPS", name="wcrps_now")]


def density_summary(objects) -> dict:
    bt, nbt = objects["bt"], objects["nbt"]
    nb = nbt.as_backtest()
    pit = bt.pit_histogram("c", 1, bins=5)
    return {"bt": _errors(bt), "pit histogram": {"columns": [str(c) for c in pit.columns],
                                                  **{str(c): floats(pit[c]) for c in pit.columns if c != "bin"}},
            "cal": _table(objects["cal"]), "cal_upper": _table(objects["cal_upper"]), "wcrps": _table(objects["wcrps"]),
            "nbt": _errors(nb), "densities": _frame(nbt.densities.drop(columns=[c for c in nbt.densities.columns
                                                                                 if nbt.densities[c].dtype == object])),
            "cal_now": _table(objects["cal_now"]), "wcrps_now": _table(objects["wcrps_now"])}


def _session_code(session, step) -> str:
    """The code a step records in ``session``: a dialog whose call depends on the objects it names (a nowcast backtest
    is taken as ``nb.as_backtest()``) writes it from the session, not from the step alone."""
    from pymetrix.commands.session import _dialog_call

    call = _dialog_call(step, session)
    return call.to_code() if call is not None else step.to_code()


@pytest.fixture(scope="module")
def density(tmp_path_factory):
    """As three_ways, but the dialog's code is compared with the code the step records in the session (for the nowcast
    backtest's, ``nbt.as_backtest()...``; ``step.to_code()`` alone writes ``nbt.density_calibration``, see the QA notes)."""
    original = _three_ways.through_dialog

    def through_dialog(session, step):
        code = _session_code(session, step)
        if code == step.to_code():
            return original(session, step)
        real = type(step).to_code
        type(step).to_code = lambda self: _session_code(session, self)  # for the helper's comparison alone
        try:
            return original(session, step)
        finally:
            type(step).to_code = real

    _three_ways.through_dialog = through_dialog
    try:
        return three_ways(tmp_path_factory.mktemp("a31_density"), density_steps(), density_summary)
    finally:
        _three_ways.through_dialog = original


@pytest.mark.parametrize("path", ["b", "c"])
def test_density_paths_agree(density, path):
    agree(density["a"], density[path], path)
    assert not density["c warnings"], density["c warnings"]


def test_density_by_hand(density):
    """The PIT histogram's bands are a binomial's 90% interval under calibration; the tables name what they test; the
    weighted CRPS columns are kept by both backtests; a quantile nowcast is scored through its skewed t."""
    from scipy import stats

    a = density["a"]
    hist = a["pit histogram"]
    n = int(sum(hist["count"]))
    lo, hi = stats.binom.ppf([0.05, 0.95], n, 1 / 5) / n * 5  # on the heights' scale (1 is a uniform bar)
    assert hist["band low"] == pytest.approx([lo] * 5, abs=1e-12) and hist["band high"] == pytest.approx([hi] * 5, abs=1e-12)
    assert sum(hist["height"]) == pytest.approx(5)
    assert a["cal"]["title"].startswith("Density calibration tests") and a["wcrps"]["columns"][-1] == "above 0"
    for key in ("bt", "nbt"):
        assert {"crps left", "crps right", "crps centre", "crps tails"} <= set(a[key]), key
    assert set(a["nbt"]["density"]) == {"skewt"}
    assert all(0 <= p <= 1 for p in a["nbt"]["pit"] if p is not None)
    script = density["script"]
    assert "cal_now = nbt.density_calibration(draws=99)" in script or "cal_now = nbt.as_backtest().density_calibration(draws=99)" in script, script


def test_the_skewed_ts_degrees_of_freedom_never_warn():
    """Fitting a skewed t searched far enough to overflow exp in the degrees of freedom's transform, which printed a
    RuntimeWarning beside the dialog's result (0.1.0a31 QA); the bounds are unchanged."""
    import warnings

    from pymetrix.stats.predictive import _nu

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert (_nu(-1000.0), _nu(0.0), _nu(1000.0)) == (2.0, 31.0, 60.0)


def test_the_interpolated_fits_entropies_are_quick_and_right():
    """risk() of an interpolated fit (the At risk window's Risk view) took about a minute for 80 periods, rebuilding the
    spline at each of the integrand's evaluations and leaving quad to find the density's kinks (0.1.0a31 QA): the
    spline is now made once per distribution and the integral broken at the quantiles. The relative entropies agree
    with a dense integral in probability space."""
    import warnings

    from pymetrix import Dataset, at_risk
    from pymetrix.quantile_risk import _entropy

    data = Dataset.from_frame(risk_values().iloc[:40])
    r = at_risk(data, "g", ["nfci"], horizons=(1,), fit="interpolated")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        risk = r.risk(1)
    assert risk[["downside entropy", "upside entropy"]].notna().all().all()
    f, g = r.predictives(1).iloc[0], r.unconditional[1]
    u = np.linspace(1e-9, 1 - 1e-9, 400001)
    y = f.quantile(u)
    log_ratio = np.log(np.maximum(g.pdf(y), 1e-300)) - np.log(np.maximum(f.pdf(y), 1e-300))
    below = y < g.quantile(0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _entropy(f, g, True) == pytest.approx(-np.trapezoid(log_ratio * below, u), abs=1e-4)
        assert _entropy(f, g, False) == pytest.approx(-np.trapezoid(log_ratio * ~below, u), abs=1e-4)


def test_a_reopened_projects_saved_results_keep_the_nowcast_backtests_code(density, tmp_path, monkeypatch):
    """A slow step's results are saved with the project and restored on opening without running it; the restored step's
    code was written from the step alone, ``nbt.density_calibration(...)``, which fails (a nowcast backtest is taken
    as ``nbt.as_backtest()``). Restored steps now write their code from the session, as when they ran (0.1.0a31 QA)."""
    import pymetrix.commands.project as project
    from pymetrix.nowcast_backtest import NowcastBacktest

    assert not hasattr(NowcastBacktest, "density_calibration")
    monkeypatch.setattr(project, "EXPENSIVE", 0.0)  # every step's results saved
    saved = project.save_project(density["session"], tmp_path / "cached.pymx", as_copy=True)
    opened = project.load_project(saved, trust=True)
    lines = [line for line in opened.script().splitlines() if line.startswith(("cal_now =", "wcrps_now ="))]
    assert lines == ["cal_now = nbt.as_backtest().density_calibration(interval=[0.0, 1.0], draws=99)",
                     "wcrps_now = nbt.as_backtest().weighted_accuracy()"], lines
    assert opened.script() == density["script"]
