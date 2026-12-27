"""Specification sensitivity (pymetrix.sensitivity): each cell is the specification fitted directly, the robustness
summaries are their hand computations, parallel runs equal serial ones, and a failed specification is recorded."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import pymetrix as pm
from pymetrix import IV, OLS, VAR, VECM, Cholesky, Equation, LocalProjection, Windows, specification_grid
from pymetrix.sensitivity import EstimateOf, ResponseAt, forecast_at, irf, long_run

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def data():
    return pm.Dataset.example("sample_macro").derive(dy="100*dlog(y)", dc="100*dlog(c)", di="100*dlog(i)", lc="log(c)",
                                                    ly="log(y)", li="log(i)")


def _close(a, b):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-12, atol=1e-12)


# -- each cell is the specification fitted directly --------------------------------------------------------------------

def test_var_cells_are_the_var_fitted_directly(data):
    base = VAR(["dy", "dc", "di"], lags=2).fit(data)
    orders = [["dy", "dc", "di"], ["di", "dc", "dy"]]
    spans = [(None, None), ("2005Q1", None), (None, "2019Q4")]
    grid = specification_grid(base, data, vary={"lags": [1, 2, 3], "sample": spans, "identification": orders},
                              quantity=irf("di", "dy", horizon=4))
    assert len(grid) == 18 and grid.ok.all() and grid.base == 6  # lags 2, all, the VAR's own order
    k = 0
    for p in (1, 2, 3):
        for span in spans:
            for order in orders:
                fit = VAR(["dy", "dc", "di"], lags=p).fit(data, span=span if span != (None, None) else None).identify(Cholesky(order))
                _close(grid.estimates[k], fit.irf(4, draws=0)["dy", "di"].iloc[4])
                _close(grid.ic.loc[k + 1, "bic"], fit.stats["bic"])
                assert grid.nobs[k] == fit.provenance.nobs
                assert grid.checks.loc[k + 1, "stable"] == fit.is_stable
                _close(grid.checks.loc[k + 1, "autocorrelation p"], fit.test("portmanteau").p_value)
                k += 1
    assert list(grid.settings.iloc[1]) == ["1", "all", "Cholesky: di, dc, dy"]


def test_a_path_quantity_and_bootstrap_bands(data):
    base = VAR(["dy", "dc"], lags=1)
    grid = specification_grid(base, data, vary={"lags": [1, 2]}, quantity=irf("dc", "dy", periods=6))
    assert grid.is_path and grid.estimates.shape == (2, 7) and grid.horizons == tuple(range(7))
    _close(grid.estimates[1], VAR(["dy", "dc"], lags=2).fit(data).irf(6, draws=0)["dy", "dc"])
    banded = specification_grid(base, data, vary={"lags": [1, 2]}, quantity=irf("dc", "dy", horizon=2, draws=40, seed=3))
    direct = VAR(["dy", "dc"], lags=2).fit(data).irf(2, draws=40, seed=3)
    _close([banded.lower[1], banded.upper[1]], [direct.lower[2, 0, 1], direct.upper[2, 0, 1]])
    assert np.isnan(banded.se).all()
    assert banded.values()["significant"].dtype == object or banded.values()["significant"].isin([True, False]).all()
    figure = grid.fan()
    assert figure.panels[0].title.startswith("response of dy")
    assert grid.values(horizon=3)["estimate"].tolist() == list(grid.estimates[:, 3])


def test_identification_objects_and_shock_names_by_scheme(data):
    from pymetrix import SignRestrictions

    base = VAR(["dy", "dc", "di"], lags=2).fit(data)
    signs = SignRestrictions({"demand": {"dy": "+", "dc": "+"}}, rotations=50, seed=1)
    grid = specification_grid(base, data, vary={"identification": [["dy", "dc", "di"], signs]}, quantity=irf("dy|demand", "dc", horizon=1))
    assert grid.ok.all() and grid.settings["identification"].iloc[1].startswith("Sign restrictions")
    _close(grid.estimates[1], base.identify(signs).irf(1, draws=0)["dc", "demand"].iloc[1])
    _close(grid.estimates[0], base.irf(1, draws=0)["dc", "dy"].iloc[1])
    wrong = specification_grid(base, data, vary={"identification": [["dy", "dc", "di"], signs]}, quantity=irf("dy", "dc", horizon=1))
    assert "no shock 'dy'" in wrong.errors[1]


def test_equation_cells_are_the_equations_fitted_directly(data):
    base = Equation("dc ~ dc[-1] + dy").fit(data)
    grid = specification_grid(base, data, vary={"lags": [0, 2], "deterministic": ["c", "ct", "n"], "controls": [(), ("di",)],
                                                "method": ["ols", "hac"]}, quantity="dy")
    texts = {(0, "c", ()): "dc ~ dy", (0, "ct", ()): "dc ~ dy + obsnum()", (0, "n", ()): "dc ~ dy - 1",
             (2, "c", ()): "dc ~ dc[-1] + dc[-2] + dy", (2, "ct", ()): "dc ~ dc[-1] + dc[-2] + dy + obsnum()",
             (2, "n", ()): "dc ~ dc[-1] + dc[-2] + dy - 1"}
    k = 0
    for p in (0, 2):
        for det in ("c", "ct", "n"):
            for controls in ((), ("di",)):
                for cov in ("classic", "hac"):
                    text = texts[(p, det, ())]
                    if controls:
                        text = text.replace(" - 1", "") + " + di" + (" - 1" if det == "n" else "")
                    fit = Equation(text).fit(data, method=OLS(cov=cov))
                    i = list(fit.params.names).index("dy")
                    _close([grid.estimates[k], grid.se[k]], [fit.params.values[i], fit.params.se[i]])
                    _close(grid.checks.loc[k + 1, "autocorrelation p"], fit.test("breusch_godfrey").p_value)
                    k += 1
    assert grid.base == len(grid) - 1  # one lag of dc is not in the grid: the base is shown beside it
    assert list(grid.settings.iloc[-1]) == ["1", "c", "none", "OLS"]
    _close(grid.estimates[-1], base.params.values[list(base.params.names).index("dy")])


def test_equation_lags_by_criterion_iv_and_long_run(data):
    eq = Equation("dc ~ dc[-1] + dy + dy[-1]")
    grid = specification_grid(eq, data, vary={"lags": [1, "bic"]}, quantity=long_run("dy"))
    chosen = Equation("dc ~ dy + dy[-1]").select_lags(data, max_lags=8, of=["dc"]).equation("bic")
    fit = chosen.fit(data)
    p = fit.params.as_dict()
    own = sum(v for n, v in p.items() if n.startswith("dc[-"))
    _close(grid.estimates[1], (p["dy"] + p["dy[-1]"]) / (1 - own))
    fit1 = eq.fit(data)
    p1 = fit1.params.as_dict()
    _close(grid.estimates[0], (p1["dy"] + p1["dy[-1]"]) / (1 - p1["dc[-1]"]))
    names = list(fit1.params.names)
    g = np.zeros(len(names))
    g[names.index("dy")] = g[names.index("dy[-1]")] = 1 / (1 - p1["dc[-1]"])
    g[names.index("dc[-1]")] = (p1["dy"] + p1["dy[-1]"]) / (1 - p1["dc[-1]"]) ** 2
    _close(grid.se[0], np.sqrt(g @ fit1.params.cov @ g))  # the delta method
    iv = IV(endog=["dy"], instruments=["di[-1]", "dy[-2]"])
    by_method = specification_grid(Equation("dc ~ dc[-1] + dy"), data, vary={"method": ["ols", iv]}, quantity=EstimateOf("dy"))
    direct = Equation("dc ~ dc[-1] + dy").fit(data, method=iv)
    _close(by_method.estimates[1], direct.params.as_dict()["dy"])
    assert by_method.settings["method"].tolist() == ["OLS", "IV (dy by di[-1], dy[-2])"]


def test_rolling_and_recursive_windows(data):
    base = Equation("dc ~ dc[-1] + dy").fit(data)
    grid = specification_grid(base, data, vary={"sample": Windows(kind="rolling", size=60, step=19)}, quantity="dy")
    spans = Windows(kind="rolling", size=60, step=19).spans(base.provenance.sample)
    assert spans == [("2000Q3", "2015Q2"), ("2005Q2", "2020Q1"), ("2010Q1", "2024Q4")]
    for k, span in enumerate(spans):
        _close(grid.estimates[k], Equation("dc ~ dc[-1] + dy").fit(data, span=span).params.as_dict()["dy"])
    assert Windows(kind="recursive", size=90, step=4).spans(base.provenance.sample) == [("2000Q3", "2022Q4"), ("2000Q3", "2023Q4"),
                                                                               ("2000Q3", "2024Q4")]
    with pytest.raises(pm.SpecificationError):
        Windows(kind="expanding", size=4)


def test_vecm_ranks_and_local_projections(data):
    vecm = VECM(["lc", "ly", "li"], lags=1, rank=1)
    grid = specification_grid(vecm, data, vary={"rank": [1, 2], "deterministic": ["co", "ci"]}, quantity=irf("ly", "lc", horizon=8))
    k = 0
    for rank in (1, 2):
        for det in ("co", "ci"):
            fit = VECM(["lc", "ly", "li"], lags=1, rank=rank, deterministic=det).fit(data)
            _close(grid.estimates[k], fit.irf(8)["lc", "ly"].iloc[8])
            k += 1
    assert grid.base == 0 and np.isfinite(grid.ic["bic"]).all()
    lp = LocalProjection("dy", "dc", horizons=4, lags=2)
    grid = specification_grid(lp, data, vary={"lags": [1, 2], "method": ["hac", "white"], "controls": [(), ("di",)]},
                              quantity=irf(horizon=3))
    assert grid.quantity == "response of dy to dc at h=3"
    fit = LocalProjection("dy", "dc", horizons=4, lags=1, controls=("di",), cov="white").fit(data)
    _close([grid.estimates[3], grid.se[3]], [fit.irf.loc[3, "response"], fit.irf.loc[3, "se"]])


def test_forecasts_and_functions_of_the_fit(data):
    grid = specification_grid(VAR(["dy", "dc"], lags=1), data, vary={"lags": [1, 2]}, quantity=forecast_at("dy", "2025Q4"))
    f = VAR(["dy", "dc"], lags=2).fit(data).forecast(data, ("2025Q1", "2025Q4")).frame
    _close([grid.estimates[1], grid.se[1], grid.lower[1], grid.upper[1]],
           [f.loc["2025Q4", "dy"], f.loc["2025Q4", "dy_se"], f.loc["2025Q4", "dy_lower"], f.loc["2025Q4", "dy_upper"]])
    lr = specification_grid(VAR(["dy", "dc"], lags=1), data, vary={"lags": [1, 2]}, quantity=long_run("dy", shock="dc"))
    fit = VAR(["dy", "dc"], lags=2).fit(data)
    total = np.linalg.solve(np.eye(2) - fit.coefs.sum(axis=0), fit.impact())
    _close(lr.estimates[1], total[0, 1])
    _close(lr.estimates[1], fit.irf(400, cumulative=True, draws=0)["dy", "dc"].iloc[-1])

    def r2(fit):
        return fit.stats["r2"]

    grid = specification_grid(Equation("dc ~ dy"), data, vary={"controls": [(), ("di",)]}, quantity=r2)
    assert grid.quantity == "r2"
    _close(grid.estimates[1], Equation("dc ~ dy + di").fit(data).stats["r2"])
    pair = specification_grid(Equation("dc ~ dy"), data, vary={"controls": [(), ("di",)]},
                              quantity=lambda f: (f.params.values[1], f.params.se[1]))
    _close(pair.lower[0], pair.estimates[0] - 1.959963984540054 * pair.se[0])


# -- the robustness summaries are their hand computations -------------------------------------------------------------

def test_robustness_summaries_match_a_hand_computation(data):
    grid = specification_grid(Equation("dc ~ dc[-1] + dy").fit(data), data,
                              vary={"lags": [0, 1, 2], "sample": [(None, None), ("2008Q1", None)], "controls": [(), ("di",), ("di", "dy[-1]")]},
                              quantity="dc[-1]")  # lags 0 has no dc[-1]: those specifications fail
    est, ok = grid.estimates, grid.ok
    assert ok.sum() == 12 and (~ok).sum() == 6
    assert all("dc[-1]" in e for e, good in zip(grid.errors, ok) if not good)
    e = est[ok]
    base = est[grid.base]
    r = grid.robustness()
    assert r["same sign"] == pytest.approx(np.mean(np.sign(e) == np.sign(base)))
    sig = (grid.lower[ok] > 0) | (grid.upper[ok] < 0)
    assert r["significant"] == pytest.approx(sig.mean())
    assert (r["median"], r["min"], r["max"], r["mean"]) == pytest.approx((np.median(e), e.min(), e.max(), e.mean()))
    bic = grid.ic["bic"].to_numpy(float).copy()
    bic[~ok] = np.nan
    assert grid.best == int(np.nanargmin(bic)) and r["lowest criterion"] == est[grid.best]
    frame = grid.settings[ok].assign(value=e)
    shares = grid.dimension_shares()
    for dim in grid.dimensions:  # eta squared: the variance of the means by choice over the total variance
        means = frame.groupby(dim)["value"].transform("mean")
        assert shares[dim] == pytest.approx(np.var(means) / np.var(e))
    table = grid.by_dimension().to_frame()
    sample_all = frame[frame["sample"] == "all"]["value"]
    row = table[(table["dimension"] == "sample") & (table["choice"] == "all")].iloc[0]
    assert (row["mean"], row["median"], row["specifications"]) == pytest.approx((sample_all.mean(), sample_all.median(), len(sample_all)))
    summary = grid.summary().to_frame()
    assert summary.loc["specifications run", "value"] == "12 of 18"
    assert summary.loc["dimension that moves it most", "value"].startswith(shares.index[0])


def test_the_curve_and_the_table(data):
    grid = specification_grid(VAR(["dy", "dc"], lags=1).fit(data), data, vary={"lags": [1, 2, 4], "sample": [(None, None), ("2005Q1", None)]},
                              quantity=irf("dc", "dy", horizon=1, draws=30))
    fig = grid.curve()
    top, bottom = fig.panels
    estimates = next(layer for layer in top.layers if getattr(layer, "label", "") == "estimate").y
    assert list(estimates) == sorted(grid.estimates) and list(estimates.index) == list(range(1, 7))
    labels = [getattr(layer, "label", "") for layer in top.layers]
    assert "base" in labels and "lowest BIC" in labels
    ticks = next(c for c in fig.style if c.props.get("yticklabels"))
    assert list(ticks.props["yticklabels"]) == ["sample: 2005Q1–end", "sample: all", "lags: 4", "lags: 2", "lags: 1"]
    frame = grid.frame()
    assert frame["base"].tolist().count("base") == 1 and frame["lowest BIC"].tolist().count("yes") == 1
    assert {"estimate", "se", "lower", "upper", "significant", "aic", "bic", "diagnostics", "nobs", "error"} <= set(frame.columns)
    from pymetrix.views import sections

    assert [name for name, _ in sections(grid)] == ["Summary", "Graph", "Specifications", "By choice", "Provenance"]
    pytest.importorskip("matplotlib")
    fig.draw()


# -- parallel equals serial; failures are recorded --------------------------------------------------------------------

def test_parallel_equals_serial(data):
    from _helpers import assert_close_to_rounding
    vary = {"lags": [1, 2, 3], "sample": [(None, None), ("2006Q1", None)], "controls": [(), ("nosuch",)]}
    serial = specification_grid(Equation("dc ~ dc[-1] + dy"), data, vary=vary, quantity="dy")
    parallel = specification_grid(Equation("dc ~ dc[-1] + dy"), data, vary=vary, quantity="dy", workers=2)
    assert_close_to_rounding(parallel.estimates, serial.estimates)  # equal but for rounding (macOS)
    assert_close_to_rounding(parallel.se, serial.se)
    assert serial.errors == parallel.errors and sum(e is not None for e in serial.errors) == 6
    assert_close_to_rounding(parallel.frame(), serial.frame())


def test_a_failing_specification_is_recorded_and_the_others_returned(data):
    grid = specification_grid(VECM(["lc", "ly"], lags=1, rank=1), data, vary={"rank": [1, "trace"], "lags": [1, 2]},
                              quantity=irf("ly", "lc", horizon=4))
    assert len(grid) == 4 and grid.ok.tolist() == [True, True, False, False]
    assert all("SpecificationError" in e for e in grid.errors[2:])
    frame = grid.frame()
    assert frame["error"].iloc[2].startswith("SpecificationError") and np.isnan(frame["estimate"].iloc[2])
    assert "2 failed" in grid.table().notes[0] and grid.summary().to_frame().loc["specifications run", "value"] == "2 of 4"
    fig = grid.curve()
    assert len(next(layer for layer in fig.panels[0].layers if getattr(layer, "label", "") == "estimate").y) == 2
    with pytest.raises(pm.SpecificationError, match="base specification does not run"):
        specification_grid(Equation("dc ~ nosuch"), data, vary={"lags": [1]}, quantity="nosuch")


def test_options_are_checked(data):
    eq = Equation("dc ~ dy")
    with pytest.raises(pm.SpecificationError, match="quantity"):
        specification_grid(eq, data, vary={"lags": [1]})
    with pytest.raises(pm.SpecificationError, match="not a dimension"):
        specification_grid(eq, data, vary={"colour": [1]}, quantity="dy")
    with pytest.raises(pm.SpecificationError, match="vary"):
        specification_grid(eq, data, quantity="dy")
    with pytest.raises(pm.SpecificationError, match="rank"):
        specification_grid(eq, data, vary={"rank": [1]}, quantity="dy")
    with pytest.raises(pm.SpecificationError, match="not both"):
        specification_grid(eq, data, vary={"lags": [1]}, specifications=[{"lags": 1}], quantity="dy")
    grid = specification_grid(eq, data, specifications=[{"lags": 1}, {"lags": 2, "sample": ("2005Q1", None)}], quantity="dy")
    assert grid.settings.to_numpy().tolist() == [["1", "all"], ["2", "2005Q1–end"], ["0", "all"]] and grid.base == 2
    assert isinstance(ResponseAt("r", "y", horizon=8), ResponseAt) and repr(grid).startswith("<SpecificationResults")


# -- the dialog, its code and the project ----------------------------------------------------------------------------

def test_the_dialog_records_the_call_and_round_trips_through_projects(data, tmp_path):
    from pymetrix.commands import COMMANDS, Session
    from pymetrix.testing import check_project

    s = Session()
    s.objects["data"] = data
    s.run(COMMANDS["FitVAR"].cls("dy, dc, di", lags="2", name="var"))
    cls = COMMANDS["SpecificationSensitivity"].cls
    cmd = cls("var", quantity="response at a horizon", variable="dy", shock="di", horizon=4, lags="1, 2, bic",
              samples="2000Q1:; 2005Q1:", orderings="dy, dc, di; di, dc, dy")
    assert cmd.validate(s) == []
    s.run(cmd)
    assert s.history[-1].code.startswith("sensitivity = specification_grid(var, data, vary={'lags': [1, 2, 'bic']")
    grid = s.objects["sensitivity"]
    direct = specification_grid(s.objects["var"], data, vary={"lags": [1, 2, "bic"], "sample": [("2000Q1", None), ("2005Q1", None)],
                                                              "identification": [["dy", "dc", "di"], ["di", "dc", "dy"]]},
                                quantity=irf("di", "dy", horizon=4))
    np.testing.assert_array_equal(grid.estimates, direct.estimates)
    namespace = {"data": data}
    exec(s.script(), namespace)  # noqa: S102 - the generated script reproduces the result
    np.testing.assert_array_equal(namespace["sensitivity"].estimates, grid.estimates)
    assert cls("var", variable="dy").validate(s)  # no choices
    assert cls("var", quantity="response at a horizon", variable="dy", lags="1, 2").validate(s)  # no shock
    assert cls("var", quantity="forecast", variable="dy", lags="1").validate(s)  # no date
    assert cls("var", variable="dy", samples="2005Q1", lags="1").validate(s)  # not a span
    s.run(COMMANDS["FitEquation"].cls("dc ~ dc[-1] + dy", name="eq"))
    check_project(s, cls("eq", variable="dy", windows="rolling", window=60, window_step=20, controls="none; di", methods="ols, hac",
                         name="eqgrid"), tmp_path)
    assert isinstance(s.objects["eqgrid"].settings, pd.DataFrame) and len(s.objects["eqgrid"]) == 2 * 2 * 2 + 1
