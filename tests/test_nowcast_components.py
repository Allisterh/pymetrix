"""Component bridges (GDPNow style): the aggregate nowcast built from its components (pymetrix.nowcast_components).

Independent checks: with nominal shares the aggregate is the previous quarter's shares (from the levels in the data,
or rolled forward by hand) times the components' nowcasts; each component's nowcast is its model fitted alone; the
chained aggregate is a Fisher quantity index computed from the levels and prices by hand, its contributions add up to
it, and with constant relative prices it equals the nominal-share aggregation (simple growth) or the exact Laspeyres
log growth, which differs from the share-weighted sum by the stated second-order term; the band is sqrt(g' D R D g) by
hand; the backtest's nowcasts are the component bridge's on each day's data, and tracking's per-component parts add
up to each day's change."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Bridge, ComponentBridge, ComponentNowcast, Dataset, DynamicFactor, FittedComponentBridge, nowcast_backtest, nowcast_tracking
from pymetrix.errors import PyMetrixError, SpecificationError
from pymetrix.nowcast_components import ComponentBridgeError, chained_contributions, share_contributions

LEVELS = {"gc": "c", "gi": "i", "gg": "g"}
LAGS = {"gc": 60, "gi": 60, "gg": 60, "gy": 30}  # the growth rates are published with the levels they are made from


def _models():
    return {"gc": Bridge("gc ~ gr + gemp"), "gi": Bridge("gi ~ gip + pmi"), "gg": Bridge("gg ~ gemp")}


@pytest.fixture(scope="module")
def data():
    q = Dataset.example("sample_macro").with_series(gc="400*dlog(c)", gi="400*dlog(i)", gg="400*dlog(g)", gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    return q, m


@pytest.fixture(scope="module")
def fitted(data):
    q, m = data
    return ComponentBridge(_models(), LEVELS, name="gy").fit(q, m)


def _shares(frame: pd.DataFrame, quarter: str) -> np.ndarray:
    v = frame.loc[pd.Period(quarter, freq="Q"), ["c", "i", "g"]].to_numpy(float)
    return v / v.sum()


def test_nominal_shares_aggregate_is_the_weighted_sum(data, fitted):
    q, m = data
    now = fitted.nowcast_components(q, m)
    assert isinstance(now, ComponentNowcast) and list(now.aggregate.index.astype(str)) == ["2025Q1"]
    s = _shares(q.frame, "2024Q4")
    x = now.components.loc[pd.Period("2025Q1", freq="Q")].to_numpy(float)
    assert abs(float(now.aggregate.iloc[0]) - float(s @ x)) < 1e-12
    np.testing.assert_allclose(now.contributions.iloc[0].to_numpy(float), s * x, rtol=0, atol=1e-12)
    np.testing.assert_allclose(now.weights.iloc[0].to_numpy(float), s, rtol=0, atol=1e-15)
    assert now.discrepancy < 1e-12
    assert fitted.nowcast(q, m).iloc[0] == now.aggregate.iloc[0]


def test_each_component_is_its_model_fitted_alone(data, fitted):
    q, m = data
    known_q, known_m = q.as_of("2025-02-15", lags=LAGS), m.as_of("2025-02-15")
    together = fitted.component_nowcasts(known_q, known_m)
    assert [str(p) for p in together.index] == ["2024Q4", "2025Q1"]
    for name, model in _models().items():
        alone = model.fit(q, m).nowcast(known_q, known_m)
        pd.testing.assert_series_equal(together[name], alone, check_names=False, rtol=0, atol=0)
        alone_density = model.fit(q, m).nowcast_density(known_q, known_m)
        now = fitted.nowcast_components(known_q, known_m)
        np.testing.assert_array_equal(now.component_se[name].to_numpy(float), alone_density.se.to_numpy(float))


def test_a_factor_model_component_is_its_model_alone(data):
    q, m = data
    q, m = q.select(span=("2010Q1", "2024Q4")), m.select(span=("2010-01", "2025-03"))
    dfm = DynamicFactor(monthly=["gr", "gemp"], quarterly=["gc"])
    cb = ComponentBridge({"gc": dfm, "gi": Bridge("gi ~ gip + pmi"), "gg": Bridge("gg ~ gemp")}, LEVELS).fit(q, m)
    alone = dfm.fit(q, m).update(q, m).nowcast("gc")
    together = cb.component_nowcasts(q, m)["gc"].dropna()
    np.testing.assert_allclose(together.to_numpy(float), alone.to_numpy(float), rtol=0, atol=1e-12)


def test_shares_roll_forward_when_last_quarter_levels_are_not_out(data, fitted):
    q, m = data
    known_q, known_m = q.as_of("2025-02-15", lags=LAGS), m.as_of("2025-02-15")
    now = fitted.nowcast_components(known_q, known_m)
    assert set(now.rolled) == {"gc", "gi", "gg"} and not now.published.to_numpy().any()
    q4, q1 = pd.Period("2024Q4", freq="Q"), pd.Period("2025Q1", freq="Q")
    v3 = known_q.frame.loc[pd.Period("2024Q3", freq="Q"), ["c", "i", "g"]].to_numpy(float)
    np.testing.assert_allclose(now.weights.loc[q4].to_numpy(float), v3 / v3.sum(), rtol=0, atol=1e-15)
    v4 = v3 * np.exp(now.components.loc[q4].to_numpy(float) / 400)  # rolled forward by the nowcasts, prices constant
    s = v4 / v4.sum()
    assert abs(float(now.aggregate[q1]) - float(s @ now.components.loc[q1].to_numpy(float))) < 1e-12


def _fisher(v, r, p):
    """A Fisher quantity index's growth from levels by hand: q0 = v (prices 1), q1 = v r, prices p."""
    laspeyres = (v * r).sum() / v.sum()
    paasche = (p * v * r).sum() / (p * v).sum()
    return np.sqrt(laspeyres * paasche)


def test_chained_contributions_are_the_fisher_index_and_add_up():
    rng = np.random.default_rng(5)
    for _ in range(50):
        v = rng.uniform(1, 10, 5)
        x = rng.normal(2, 8, 5)
        p = np.exp(rng.normal(0, 0.02, 5))
        for growth in ("log", "percent"):
            total, parts = chained_contributions(x, v, p, growth, 400.0)
            r = np.exp(x / 400) if growth == "log" else 1 + x / 400
            Q = _fisher(v, r, p)
            assert abs(total - (400 * np.log(Q) if growth == "log" else 400 * (Q - 1))) < 1e-12
            assert abs(parts.sum() - total) < 1e-12
    # constant relative prices (none, or all moving together): the Fisher is the Laspeyres, contributions s_i (r_i - 1)
    v, x = np.array([5.0, 2.0, 1.0]), np.array([3.0, -8.0, 12.0])
    s = v / v.sum()
    for p in (None, np.full(3, 1.013)):
        total, parts = chained_contributions(x, v, p, "percent")
        np.testing.assert_allclose(parts, s * x, rtol=0, atol=1e-12)
        assert abs(total - share_contributions(x, v)[0]) < 1e-12
        total_log, _ = chained_contributions(x, v, p, "log")
        assert abs(total_log - 400 * np.log(s @ np.exp(x / 400))) < 1e-12  # the exact Laspeyres log growth
        approx = share_contributions(x, v)[0]
        gap = s @ (x - approx) ** 2 / (2 * 400)  # the stated second-order term
        assert abs((total_log - approx) - gap) < 0.05 * gap


def test_chained_and_shares_agree_exactly_for_simple_growth_without_deflators(data):
    q, m = data
    q = q.with_series(pc="c/c", gc="400*(c/c[-1]-1)", gi="400*(i/i[-1]-1)", gg="400*(g/g[-1]-1)")
    shares = ComponentBridge(_models(), LEVELS, growth="percent").fit(q, m).nowcast_components(q, m)
    chained = ComponentBridge(_models(), LEVELS, aggregation="chained", growth="percent").fit(q, m).nowcast_components(q, m)
    np.testing.assert_allclose(chained.aggregate.to_numpy(float), shares.aggregate.to_numpy(float), rtol=0, atol=1e-12)
    np.testing.assert_allclose(chained.contributions.to_numpy(float), shares.contributions.to_numpy(float), rtol=0, atol=1e-12)
    # equal deflators everywhere: still the same
    same = ComponentBridge(_models(), LEVELS, aggregation="chained", growth="percent", deflators={"gc": "pc", "gi": "pc", "gg": "pc"})
    np.testing.assert_allclose(same.fit(q, m).nowcast_components(q, m).aggregate.to_numpy(float), shares.aggregate.to_numpy(float),
                               rtol=0, atol=1e-12)


@pytest.mark.reference("ComponentBridge", ref="closed form (the Fisher ideal quantity index, computed by hand)",
                       what="chained aggregate growth with deflators", tol="1e-12")
def test_chained_with_deflators(data):
    q, m = data
    t = np.arange(len(q.frame))
    q = q.with_series(pc=pd.Series(1.005 ** t, index=q.frame.index), pi=pd.Series(0.998 ** t, index=q.frame.index),
                      pg=pd.Series(1.01 ** t, index=q.frame.index))
    deflators = {"gc": "pc", "gi": "pi", "gg": "pg"}
    known_q = q.as_of("2025-02-15", lags={**LAGS, "pc": 60, "pi": 60, "pg": 60})
    known_m = m.as_of("2025-02-15")
    cb = ComponentBridge(_models(), LEVELS, aggregation="chained", deflators=deflators).fit(q, m)
    now = cb.nowcast_components(known_q, known_m)
    assert now.discrepancy < 1e-12
    q4, q1 = pd.Period("2024Q4", freq="Q"), pd.Period("2025Q1", freq="Q")
    p = np.array([1.005, 0.998, 1.01])  # the deflators' last known quarterly change, repeated
    v3 = known_q.frame.loc[pd.Period("2024Q3", freq="Q"), ["c", "i", "g"]].to_numpy(float)  # the levels taken as nominal
    r4 = np.exp(now.components.loc[q4].to_numpy(float) / 400)
    assert abs(float(now.aggregate[q4]) - 400 * np.log(_fisher(v3, r4, p))) < 1e-12
    v4 = v3 * r4 * p
    r1 = np.exp(now.components.loc[q1].to_numpy(float) / 400)
    assert abs(float(now.aggregate[q1]) - 400 * np.log(_fisher(v4, r1, p))) < 1e-12


def test_band_combines_the_components_with_their_correlation(data, fitted):
    q, m = data
    now = fitted.nowcast_components(q, m, coverage=0.8)
    s = now.weights.iloc[0].to_numpy(float)
    d = s * now.component_se.iloc[0].to_numpy(float)
    R = fitted.correlation.to_numpy(float)
    assert abs(float(now.se.iloc[0]) - np.sqrt(d @ R @ d)) < 1e-12
    resid = pd.DataFrame({c: f.equation.resid for c, f in fitted.fits.items()}).dropna()
    np.testing.assert_allclose(R, np.corrcoef(resid.to_numpy(float).T), rtol=0, atol=1e-12)
    density = now.density()
    assert density.coverage == 0.8 and density.forecast.iloc[0] == now.aggregate.iloc[0]
    assert fitted.nowcast_density(q, m).se.iloc[0] == now.se.iloc[0]
    zero = ComponentBridge(_models(), LEVELS, correlation=0.0).fit(q, m).nowcast_components(q, m)
    assert abs(float(zero.se.iloc[0]) - np.sqrt(np.sum(d**2))) < 1e-12
    half = ComponentBridge(_models(), LEVELS, correlation=0.5).fit(q, m)
    assert np.allclose(half.correlation.to_numpy() - np.eye(3), 0.5 * (1 - np.eye(3)))


def test_errors():
    with pytest.raises(SpecificationError, match="aggregation"):
        ComponentBridge(_models(), LEVELS, aggregation="fisher")
    with pytest.raises(SpecificationError, match="levels for every component"):
        ComponentBridge(_models(), {"gc": "c"})
    with pytest.raises(SpecificationError, match="nowcasts gc"):
        ComponentBridge({"consumption": Bridge("gc ~ gr")}, {"consumption": "c"})
    with pytest.raises(SpecificationError, match="between"):
        ComponentBridge(_models(), LEVELS, correlation=-0.9)
    with pytest.raises(SpecificationError, match="add gc"):
        ComponentBridge({"gc": DynamicFactor(monthly=["gr"], quarterly=["gy"])}, {"gc": "c"})
    assert issubclass(ComponentBridgeError, PyMetrixError)


def test_missing_series_and_saved_settings(data):
    from pymetrix.codec import decode, encode

    q, m = data
    with pytest.raises(ComponentBridgeError, match="no series nope"):
        ComponentBridge(_models(), {**LEVELS, "gg": "nope"}).fit(q, m)
    spec = ComponentBridge(_models(), LEVELS, aggregation="chained", correlation=0.2, name="gy")
    assert decode(encode(spec)) == spec


def test_fitted_from_a_fitted_model_and_views(data, fitted):
    q, m = data
    again = ComponentBridge({c: f for c, f in fitted.fits.items()}, LEVELS, name="gy")
    assert again.components == _models()
    now = fitted.nowcast_components(q, m)
    frame = now.to_frame()
    assert frame.loc[("2025Q1", "gy"), "growth"] == now.aggregate.iloc[0]
    assert "Component nowcast of gy" in str(now.summary()) and "Component bridge: gy" in str(fitted.summary())
    assert now.plot().panels and fitted.provenance.spec["aggregation"] == "shares"
    assert isinstance(fitted, FittedComponentBridge) and "gy" in repr(fitted) and "gy" in repr(now)


@pytest.fixture(scope="module")
def backtest(data):
    q, m = data
    cb = ComponentBridge(_models(), LEVELS, name="gy")
    return nowcast_backtest(cb, q, m, "gy", ("2024Q3", "2024Q4"), days=(-60, 0), step=30, reestimate="once", lags=LAGS)


def test_backtest_of_a_component_bridge(data, backtest):
    q, m = data
    assert backtest.component_names == ["gc", "gi", "gg"]
    row = backtest.nowcasts.iloc[-1]
    day = row["date"]
    monthly_lags = {"gr": 15, "gip": 45, "gemp": 5}  # inherited from retail, ip and emp
    lo, hi = q.as_of(day, lags=LAGS), m.as_of(day, lags=monthly_lags)
    first = backtest.nowcasts["date"].min()
    fit = ComponentBridge(_models(), LEVELS, name="gy").fit(q.as_of(first, lags=LAGS), m.as_of(first, lags=monthly_lags))
    assert abs(fit.nowcast(lo, hi, through=str(row["quarter"]))[row["quarter"]] - row["nowcast"]) < 1e-12
    errors = backtest.component_errors()
    assert list(errors.columns) == ["gc", "gi", "gg"] and len(errors) == len(backtest.nowcasts)
    actual = q.frame.loc[row["quarter"], "gc"]
    assert abs(errors["gc"].iloc[-1] - (actual - backtest.components["gc: nowcast"].iloc[-1])) < 1e-12
    scores = backtest.component_scores()
    assert list(scores.columns) == ["RMSE gc", "RMSE gi", "RMSE gg", "RMSE gy"]
    corr = ComponentBridge(_models(), LEVELS, correlation=backtest).fit(q, m)
    assert corr.correlation.shape == (3, 3) and "backtest" in corr.correlation_source


def test_tracking_parts_add_up_by_component(data):
    q, m = data
    track = nowcast_tracking(ComponentBridge(_models(), LEVELS, name="gy"), q, m, "gy", "2024Q4", days=(-90, 30), step=14,
                             reestimate="quarter", lags=LAGS)
    assert track.components == ("gc", "gi", "gg")
    assert track.discrepancy < 1e-10
    parts = track.contributions()
    change = track.path["change"].iloc[1:]
    np.testing.assert_allclose(parts.sum(axis=1).to_numpy(float), change.to_numpy(float), rtol=0, atol=1e-10)
    for c in track.components:
        np.testing.assert_allclose(track.within(c).sum(axis=1).to_numpy(float), parts[c].to_numpy(float), rtol=0, atol=1e-10)
    assert {"new data", "re-estimation"} <= set(track.news["release"])
    assert "gc" in str(track.summary())


def test_tracking_a_factor_component_splits_its_news_by_release(data):
    q, m = data
    q, m = q.select(span=("2012Q1", "2024Q4")), m.select(span=("2012-01", "2025-03"))
    cb = ComponentBridge({"gc": DynamicFactor(monthly=["gr", "gemp"], quarterly=["gc"]), "gi": Bridge("gi ~ gip + pmi"),
                          "gg": Bridge("gg ~ gemp")}, LEVELS, aggregation="chained", name="gy")
    track = nowcast_tracking(cb, q, m, "gy", "2024Q4", days=(-60, 30), step=30, groups={"retail": ["gr"], "labour": ["gemp"]},
                             lags=LAGS)
    assert track.discrepancy < 1e-10
    within = track.within("gc")
    assert {"retail", "labour"} <= set(within.columns)
    np.testing.assert_allclose(within.sum(axis=1).to_numpy(float), track.contributions()["gc"].to_numpy(float), rtol=0, atol=1e-10)
    figures = track.news[(track.news["component"] == "gc") & track.news["series"].isin(["gr", "gemp"])]
    assert len(figures) and figures["observed"].notna().all()


def test_a_factor_components_news_that_does_not_add_up_is_its_new_data_not_figures(data, monkeypatch):
    import pymetrix.nowcast as nowcast

    real = nowcast._reconciled
    monkeypatch.setattr(nowcast, "_reconciled", lambda d, r, b, a, what: real(d, r + 1.0, b, a, what))  # off by one
    q, m = data
    q, m = q.select(span=("2012Q1", "2024Q4")), m.select(span=("2012-01", "2025-03"))
    cb = ComponentBridge({"gc": DynamicFactor(monthly=["gr", "gemp"], quarterly=["gc"]), "gi": Bridge("gi ~ gip + pmi"),
                          "gg": Bridge("gg ~ gemp")}, LEVELS, aggregation="chained", name="gy")
    track = nowcast_tracking(cb, q, m, "gy", "2024Q4", days=(-60, 30), step=30, lags=LAGS)
    assert track.discrepancy < 1e-10  # still adds up: the factor component's change is its new data, not split
    gc = track.news[track.news["component"] == "gc"]
    assert "new data" in set(gc["release"]) and not gc["series"].isin(["gr", "gemp"]).any()
    assert "revisions" not in set(gc["release"])


def test_a_component_bridges_news_flow_adds_up_by_component_indicator_and_kind(data):
    q, m = data
    q, m = q.select(span=("2012Q1", "2024Q4")), m.select(span=("2012-01", "2025-03"))
    cb = ComponentBridge({"gc": DynamicFactor(monthly=["gr", "gemp"], quarterly=["gc"]), "gi": Bridge("gi ~ gip + pmi"),
                          "gg": Bridge("gg ~ gemp")}, LEVELS, name="gy")
    track = nowcast_tracking(cb, q, m, "gy", "2024Q4", days=(-60, 30), step=30, reestimate="quarter", lags=LAGS)
    change = track.path["change"].iloc[1:].to_numpy(float)
    by = {b: track.contributions(by=b) for b in ("group", "component", "indicator", "kind")}
    for frame in by.values():
        np.testing.assert_allclose(frame.sum(axis=1).to_numpy(float), change, rtol=0, atol=1e-10)
    assert list(by["component"].columns) == list(by["group"].columns) == ["gc", "gi", "gg"]
    assert {"gr", "gemp"} <= set(by["indicator"].columns) and "new data" in by["indicator"].columns
    assert by["kind"].columns[0] == "news" and {"new data", "shares"} <= set(by["kind"].columns)
    news = track.news[track.news["release"].map(lambda r: r not in ("new data", "revisions", "re-estimation", "shares", "other components")
                                                 and not r.endswith("(its figure)"))]
    assert by["kind"]["news"].sum() == pytest.approx(news["impact"].sum(), abs=1e-12)
    pytest.importorskip("matplotlib")
    from pymetrix.views import titles

    for b in ("component", "indicator", "kind"):
        bars = [layer.y for layer in track.plot_news_flow(by=b).panels[0].layers if type(layer).__name__ == "Bars"]
        np.testing.assert_allclose(pd.concat(bars, axis=1).iloc[1:].sum(axis=1).to_numpy(float), change, rtol=0, atol=1e-10)
    assert "by component" in track.plot_waterfall().subtitle
    assert {"News flow", "News flow by indicator", "News flow by kind", "Waterfall", "Contributions table"} <= set(titles(track))


def test_dialogs_replay_their_code_and_lead_on(data):
    from pymetrix.commands import BacktestNowcasts, COMMANDS, FitBridge, FitComponentBridge, NowcastComponents, Session, TrackNowcast
    from pymetrix.commands.menus import menu_order
    from pymetrix.ui.next_steps import steps_for

    q, m = data
    s = Session()
    s.objects.update(quarterly=q, monthly=m)
    for name, formula in (("c_bridge", "gc ~ gr + gemp"), ("i_bridge", "gi ~ gip + pmi"), ("g_bridge", "gg ~ gemp")):
        s.run(FitBridge(formula, "quarterly", high="monthly", name=name))
    fit = FitComponentBridge("gc: c_bridge; gi: i_bridge; gg: g_bridge", "gc: c; gi: i; gg: g", "quarterly", "monthly",
                             aggregation="chained", aggregate="gy", correlation="assumed", common=0.2)
    assert fit.validate(s) == []
    assert "ComponentBridge(components={'gc': c_bridge, 'gi': i_bridge, 'gg': g_bridge}" in fit.to_code()
    fitted = s.run(fit)
    direct = ComponentBridge(_models(), LEVELS, aggregation="chained", correlation=0.2, name="gy").fit(q, m)
    now = s.run(NowcastComponents("component_bridge", "quarterly", "monthly", coverage=0.8))
    expected = direct.nowcast_components(q, m, coverage=0.8)
    pd.testing.assert_series_equal(now.aggregate, expected.aggregate)
    pd.testing.assert_series_equal(now.se, expected.se)
    replay = Session()
    replay.objects.update(quarterly=q, monthly=m, c_bridge=s["c_bridge"], i_bridge=s["i_bridge"], g_bridge=s["g_bridge"])
    replay.run_code(fit.to_code())
    assert replay["component_bridge"].nowcast(q, m).equals(fitted.nowcast(q, m))
    assert FitComponentBridge("gc c_bridge", "gc: c", "quarterly", "monthly").validate(s)[0].startswith("write each component")
    assert FitComponentBridge("gc: nope", "gc: c", "quarterly", "monthly").validate(s) == ["no model named 'nope'"]
    assert FitComponentBridge("gc: c_bridge; gi: i_bridge", "gc: c", "quarterly", "monthly").validate(s)[0].startswith("give levels")
    assert NowcastComponents("quarterly", "quarterly", "monthly").validate(s)[0].startswith("quarterly is not a fitted component bridge")
    track = TrackNowcast("component_bridge", "gy", "2024Q4", "quarterly", "monthly", step=30, before=60)
    assert track.validate(s) == [] and s.run(track).components == ("gc", "gi", "gg")
    backtest = BacktestNowcasts("component_bridge", "gy", "2024Q4", "2024Q4", "quarterly", "monthly", before=30, after=0, step=30)
    assert backtest.validate(s) == [] and s.run(backtest).component_names == ["gc", "gi", "gg"]
    paths = {info.cls.__name__: path for info, path in menu_order(list(COMMANDS.values()))}
    assert paths["FitComponentBridge"] == "Estimate → Mixed frequency → Component bridge (GDPNow style)…"
    assert paths["NowcastComponents"] == "Estimate → Mixed frequency → Component nowcast…"
    assert [(label, cls.__name__) for label, cls, _, _ in steps_for(fitted)] == [
        ("Component nowcast…", "NowcastComponents"), ("Nowcast backtest by release day…", "BacktestNowcasts"),
        ("Track a nowcast…", "TrackNowcast")]
