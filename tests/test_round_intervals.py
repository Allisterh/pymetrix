"""A forecast round keeps the forecast's own intervals: a VAR forecast with the 2025Q1 policy rate held between 2.10
and 2.25 has a simulated 90% interval inside the range, and its round, the store, a reopened project and the exported
script keep that interval exactly; the round's fan draws it, and any normal band it has to approximate is said so and
cut at the range. Rounds saved without intervals still open, with normal bands that say what they are."""

import json
import runpy

import numpy as np
import pandas as pd
import pytest

from pymetrix import VAR, Dataset
from pymetrix.forecasting import ForecastRound, ForecastStore
from pymetrix.var_conditions import Bounds

SPAN = ("2025Q1", "2025Q4")
Q1 = pd.Period("2025Q1", "Q")
BOUNDS = (2.1, 2.25)


def _frame():
    rng = np.random.default_rng(81471)
    period = pd.period_range("1995Q1", "2024Q4", freq="Q", name="time")
    shock = rng.standard_normal((len(period), 2)) @ np.array([[.25, .16], [0, .23]])
    rows = np.zeros_like(shock)
    for t in range(1, len(period)):
        rows[t] = np.array([.48, .47]) + np.array([[.58, -.20], [.23, .67]]) @ rows[t - 1] + shock[t]
    return pd.DataFrame(rows, index=period, columns=["output_gap", "rate"])


@pytest.fixture(scope="module")
def data():
    return Dataset.from_frame(_frame())


@pytest.fixture(scope="module")
def fit(data):
    return VAR(["output_gap", "rate"], lags=1).fit(data)


@pytest.fixture(scope="module")
def bounded(fit, data):
    return fit.conditional_forecast(data, SPAN, {"rate": {"2025Q1": Bounds(*BOUNDS)}}, coverage=0.9, draws=3000, seed=33)


@pytest.fixture(scope="module")
def bounded_round(bounded, data):
    return ForecastRound.from_forecast("bounded", bounded, data=data)


def _band(fig, coverage=0.9, panel=0):
    fan = fig.panels[panel].layers[0]
    k = list(fan.coverages).index(coverage)
    return float(fan.lower[k].loc[Q1]), float(fan.upper[k].loc[Q1])


def test_the_round_keeps_and_plots_the_bounded_forecasts_own_90_percent_interval(bounded, bounded_round):
    original = tuple(bounded.frame.loc[Q1, ["rate_lower", "rate_upper"]])
    assert BOUNDS[0] <= original[0] < original[1] <= BOUNDS[1]
    assert tuple(bounded_round.paths.loc[Q1, ["rate_lo90", "rate_hi90"]]) == original  # exactly
    assert bounded_round.paths.loc[Q1, "rate_median"] == bounded.frame.loc[Q1, "rate_median"]
    assert bounded_round.variables == ["output_gap", "rate"]
    iv = bounded_round.intervals
    assert iv["method"] == "quantiles" and iv["coverages"] == [0.9] and iv["simulated"] and "3000 simulated paths" in iv["detail"]
    fig = bounded_round.plot(variables=["rate"])  # by default, the forecast's own band
    assert [p.layers[0].coverages for p in fig.panels] == [(0.9,)]
    assert _band(fig) == original
    assert _band(bounded_round.plot(variables=["rate"], coverages=[0.9])) == original
    assert "approximation" not in fig.footnote
    notes = " ".join(bounded_round.table().notes)
    assert "90% intervals: the forecast's own quantiles of simulated paths" in notes and "rate 2.1 to 2.25 in 2025Q1" in notes
    table = bounded_round.intervals_table().to_frame()
    assert table.iloc[0].tolist()[:3] == ["output_gap", "2025Q1", "90%"]


def test_a_coverage_without_quantiles_is_a_disclosed_normal_band_cut_at_the_range(bounded_round):
    fig = bounded_round.plot(variables=["rate"], coverages=[0.3, 0.6, 0.9, 0.95])
    for c in (0.3, 0.6, 0.9, 0.95):
        lo, hi = _band(fig, c)
        assert BOUNDS[0] <= lo <= hi <= BOUNDS[1]
    assert "The 95%, 60%, 30% bands of rate are normal approximations from the standard errors" in fig.footnote
    assert "only at 90%" in fig.footnote
    assert "cut at the ranges the forecast was conditioned on: rate at 2.1 to 2.25 in 2025Q1" in fig.footnote
    se = bounded_round.paths.loc[Q1, "rate_se"]
    mean = bounded_round.paths.loc[Q1, "rate"]
    assert mean - 1.959964 * se < BOUNDS[0]  # uncut, the normal 95% band would cross the lower bound
    assert _band(fig, 0.95)[0] == BOUNDS[0]


def test_the_store_keeps_the_interval_and_its_method(bounded_round, tmp_path):
    store = ForecastStore(tmp_path)
    store.save(bounded_round)
    back = store.load("bounded")
    pd.testing.assert_frame_equal(back.paths, bounded_round.paths)
    assert back.intervals == bounded_round.intervals
    assert _band(back.plot(variables=["rate"])) == tuple(bounded_round.paths.loc[Q1, ["rate_lo90", "rate_hi90"]])
    store.save(back)  # the same round: nothing to do


def test_a_round_saved_without_intervals_opens_with_a_disclosed_normal_fan_inside_the_bounds(bounded_round, tmp_path):
    store = ForecastStore(tmp_path)
    store.save(bounded_round)
    # as pymetrix 0.1.0a25 saved it: the mean and standard error alone, no interval record
    record_file = tmp_path / "bounded.json"
    record = json.loads(record_file.read_text())
    for key in ("intervals", "condition_overrides", "paths_sha256"):
        record.pop(key, None)
    record_file.write_text(json.dumps(record))
    parquet = tmp_path / "bounded.parquet"
    frame = pd.read_parquet(parquet)
    frame[[c for c in frame.columns if not c.endswith(("_lo90", "_hi90", "_median"))]].to_parquet(parquet)
    old = store.load("bounded")
    assert old.intervals == {} and "rate_lo90" not in old.paths
    fig = old.plot(variables=["rate"])
    assert [round(c, 2) for c in fig.panels[0].layers[0].coverages] == [0.9, 0.6, 0.3]
    for c in (0.9, 0.6, 0.3):
        lo, hi = _band(fig, c)
        assert BOUNDS[0] <= lo <= hi <= BOUNDS[1]
    assert "normal approximations from the standard errors: the round records no interval quantiles" in fig.footnote
    assert "cut at the ranges the forecast was conditioned on" in fig.footnote
    assert "No interval method or quantiles recorded" in " ".join(old.table().notes)
    store.save(bounded_round)  # a replay of the old round into the old store is the same round


def test_judgement_moves_the_quantiles_with_the_path(bounded_round):
    adjusted = bounded_round.adjust("rate", {"2025Q1": 0.5}, reason="committee")
    before, after = bounded_round.paths.loc[Q1], adjusted.paths.loc[Q1]
    for c in ("rate", "rate_lo90", "rate_hi90", "rate_median"):
        assert after[c] == pytest.approx(before[c] + 0.5)
    assert after["rate_se"] == before["rate_se"]
    assert "moved with the path" in adjusted.intervals["judgement"]
    assert "Judgement moved the bands with the path (rate in 2025Q1)" in adjusted.plot(variables=["rate"]).footnote
    assert bounded_round.paths.loc[Q1, "rate_lo90"] == before["rate_lo90"]  # the parent is unchanged
    over = adjusted.condition_overrides()
    assert [(o["variable"], o["period"], o["condition"]) for o in over] == [("rate", "2025Q1", "2.1 to 2.25")]
    set_round = bounded_round.adjust("output_gap", {"2025Q2": 1.0}, reason="x", how="set")
    shift = 1.0 - bounded_round.paths.loc["2025Q2", "output_gap"]
    assert set_round.paths.loc["2025Q2", "output_gap_hi90"] == pytest.approx(bounded_round.paths.loc["2025Q2", "output_gap_hi90"] + shift)


def test_a_normal_forecasts_round_keeps_its_normal_bands(fit, data):
    rnd = ForecastRound.from_forecast("baseline", fit.forecast(data, SPAN, coverage=0.9), data=data)
    assert list(rnd.paths.columns) == ["output_gap", "output_gap_se", "rate", "rate_se"]
    assert rnd.intervals["method"] == "normal" and rnd.intervals["coverage"] == 0.9
    fig = rnd.plot()
    assert [round(c, 2) for c in fig.panels[0].layers[0].coverages] == [0.9, 0.6, 0.3]
    assert fig.footnote == "Dashed line: the forecast starts in 2025Q1, after data to 2024Q4."


def test_a_bayesian_vars_bounded_round_keeps_its_interval(data):
    from pymetrix import Bayes, Minnesota

    bvar = VAR(["output_gap", "rate"], lags=1).fit(data, method=Bayes(prior=Minnesota(), draws=200, seed=4))
    fc = bvar.conditional_forecast(data, SPAN, {"rate": {"2025Q1": Bounds(*BOUNDS)}}, coverage=0.9, draws=128, seed=33)
    rnd = ForecastRound.from_forecast("bvar", fc, data=data)
    original = tuple(fc.frame.loc[Q1, ["rate_lower", "rate_upper"]])
    assert tuple(rnd.paths.loc[Q1, ["rate_lo90", "rate_hi90"]]) == original
    lo, hi = _band(rnd.plot(variables=["rate"]))
    assert (lo, hi) == original and BOUNDS[0] <= lo <= hi <= BOUNDS[1]
    assert rnd.intervals["uncertainty"] == "shock and parameter uncertainty"


def test_a_reopened_project_and_its_script_keep_the_interval(data, tmp_path, monkeypatch):
    from pymetrix.commands import FitVAR, LoadData, Session, load_project, save_project
    from pymetrix.commands.builtin import ConditionalForecast
    from pymetrix.commands.forecasting import MakeRound
    from pymetrix.commands.script_export import export_script

    monkeypatch.chdir(tmp_path)
    data.write(str(tmp_path / "q.parquet"))
    s = Session()
    s.run(LoadData(str(tmp_path / "q.parquet")))
    s.run(FitVAR("output_gap, rate", lags="1", name="fit"))
    s.run(ConditionalForecast("fit", *SPAN, conditions="rate[2025Q1]=2.1..2.25", name="bounded", coverage=0.9, draws=3000, seed=33))
    s.run(MakeRound("bounded", "bounded", variables="output_gap, rate", name="bounded_round", made="2025-02-17"))
    rnd = s["bounded_round"]
    original = tuple(s["bounded"].frame.loc[Q1, ["rate_lower", "rate_upper"]])
    assert tuple(rnd.paths.loc[Q1, ["rate_lo90", "rate_hi90"]]) == original
    reopened = load_project(save_project(s, tmp_path / "p.pymx"), trust=False)
    pd.testing.assert_frame_equal(reopened["bounded_round"].paths, rnd.paths)
    assert reopened["bounded_round"].intervals == rnd.intervals
    script = export_script(s, tmp_path / "script")
    objects = runpy.run_path(str(script), run_name="__main__")
    pd.testing.assert_frame_equal(objects["bounded_round"].paths, rnd.paths)
    assert _band(objects["bounded_round"].plot(variables=["rate"])) == original


def test_an_equations_student_t_intervals_are_recorded_and_the_normal_fan_says_so(data):
    from pymetrix import Equation

    fit = Equation("rate ~ rate[-1]").fit(data, span=(None, "2004Q4"))  # few observations: t quantiles, not normal
    fc = fit.forecast(data, ("2005Q1", "2005Q4"), dynamic=True, coverage=0.95)
    rnd = ForecastRound.from_forecast("eq", fc, as_name="rate", data=data.select(span=(None, "2004Q4")))
    assert list(rnd.paths.columns) == ["rate", "rate_se"]
    assert rnd.intervals["method"] == "symmetric" and rnd.intervals["multiplier"]["rate"] > 1.96
    assert "Student t" in rnd.intervals_text()
    assert "the forecast's own 95% intervals are Student t" in rnd.plot().footnote
