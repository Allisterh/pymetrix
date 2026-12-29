"""Refreshing nowcasts with frozen parameters (GitHub #27): a fitted model's ``update`` on newer data holds its
parameters (and their fingerprint) while the state and nowcast move; ``refit=True`` is a fresh fit and leaves the old
one as it was; data published after the cut-off change nothing before it; filled months are never news; and
``nowcast_refresh(update_policy="frozen", fitted=...)`` splits the change into news, revisions, parameters and a
residual that add up, and replays from a saved project."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Bridge, Dataset, DynamicFactor
from pymetrix.nowcast import UPDATE_POLICIES, FillModel, FittedBridge, FittedDynamicFactor
from pymetrix.nowcast_refresh import NowcastRefreshError, nowcast_refresh

FIRST, SECOND = "2025-02-15", "2025-04-15"
MONTHLY = ["gr", "gip", "gemp", "pmi"]
SPEC = {"variable": "gy", "level": 0.9,
        "quarterly": {"example": "sample_macro", "derive": {"gy": "400*dlog(y)"}},
        "monthly": {"example": "sample_monthly", "derive": {"gr": "1200*dlog(retail)", "gip": "1200*dlog(ip)", "gemp": "1200*dlog(emp)"}},
        "models": [{"name": "dfm", "type": "DynamicFactor", "monthly": MONTHLY, "quarterly": ["gy"], "max_iter": 30},
                   {"name": "bridge", "type": "Bridge", "formula": "gy ~ gr + pmi"}]}


@pytest.fixture(scope="module")
def data():
    q = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    return q, m


@pytest.fixture(scope="module")
def fits(data):
    q, m = data
    lo, hi = q.as_of(FIRST), m.as_of(FIRST)
    return (DynamicFactor(monthly=MONTHLY, quarterly=["gy"], max_iter=30).fit(lo, hi), Bridge("gy ~ gr + pmi").fit(lo, hi))


def test_an_update_moves_the_state_and_nowcast_and_holds_the_parameters(data, fits):
    q, m = data
    dfm, bridge = fits
    params = dfm.result.params.copy()
    later = dfm.update(q, m, as_of=SECOND)
    assert isinstance(later, FittedDynamicFactor) and later is not dfm
    assert later.parameter_fingerprint == dfm.parameter_fingerprint
    pd.testing.assert_series_equal(later.result.params, params)
    assert not np.isclose(later.nowcast("gy").iloc[0], dfm.nowcast("gy").iloc[0])  # new figures, a new nowcast
    assert not np.allclose(later.factors.loc["2025-01"].to_numpy(float), dfm.factors.loc["2025-01"].to_numpy(float))  # a new state
    assert "not re-estimated" in later.provenance.method["parameters"]
    assert later.provenance.data_fingerprint != dfm.provenance.data_fingerprint
    # a bridge equation's frozen update holds its coefficients and its fill models
    held = bridge.update(q, m, as_of=SECOND)
    assert held.frozen and not bridge.frozen and held.parameter_fingerprint == bridge.parameter_fingerprint
    assert held.update(q, m) is held
    assert set(UPDATE_POLICIES) == {"refit", "frozen"} and FittedDynamicFactor.update_policies == FittedBridge.update_policies


def test_a_refit_is_a_fresh_fit_and_leaves_the_earlier_one(data, fits):
    q, m = data
    dfm, bridge = fits
    before = dfm.result.params.copy(), dfm.parameter_fingerprint, dfm.nowcast("gy")
    refit = dfm.update(q, m, as_of=SECOND, refit=True)
    fresh = DynamicFactor(monthly=MONTHLY, quarterly=["gy"], max_iter=30).fit(q.as_of(SECOND), m.as_of(SECOND))
    np.testing.assert_allclose(refit.result.params.to_numpy(float), fresh.result.params.to_numpy(float), rtol=1e-10)
    assert refit.parameter_fingerprint == fresh.parameter_fingerprint != before[1]
    pd.testing.assert_series_equal(dfm.result.params, before[0])
    pd.testing.assert_series_equal(dfm.nowcast("gy"), before[2])
    q2 = q.with_series(gy=q.frame["gy"].where(q.frame.index < pd.Period("2024Q4"), np.nan))  # one quarter fewer: different coefficients
    rebridge = bridge.update(q2, m, as_of=SECOND, refit=True)
    assert rebridge is not bridge and rebridge.parameter_fingerprint != bridge.parameter_fingerprint
    np.testing.assert_allclose(rebridge.params.values, Bridge("gy ~ gr + pmi").fit(q2.as_of(SECOND), m.as_of(SECOND)).params.values)


def test_figures_published_after_the_cutoff_change_nothing_before_it(data, fits):
    q, m = data
    dfm, bridge = fits
    lo, hi = q.as_of(FIRST), m.as_of(FIRST)
    known = hi.frame.notna()
    frame = m.frame.copy()
    late = frame.index > pd.Period("2025-01", "M")
    frame.loc[late, ["gr", "gip", "gemp", "pmi"]] += 50.0  # figures for months not yet published on the first day
    shifted = Dataset.from_frame(frame, variables=m.variables)
    assert (shifted.as_of(FIRST).frame.where(known).fillna(0) == hi.frame.where(known).fillna(0)).all().all()
    np.testing.assert_allclose(dfm.update(q, shifted, as_of=FIRST).nowcast("gy").to_numpy(float),
                               dfm.update(lo, hi).nowcast("gy").to_numpy(float), rtol=1e-12)
    np.testing.assert_allclose(bridge.nowcast(q.as_of(FIRST), shifted.as_of(FIRST)).to_numpy(float),
                               bridge.nowcast(lo, hi).to_numpy(float), rtol=1e-12)
    # the news between the days counts only figures published between them, never the months the fill imputed
    lo2, hi2 = q.as_of(SECOND), m.as_of(SECOND)
    news = bridge.news(lo2, hi2, lo, hi, period="2025Q1")
    for row in news.details.itertuples(index=False):
        period = pd.Period(row.period, "M")
        assert pd.isna(hi.frame.at[period, row.series]) and pd.notna(hi2.frame.at[period, row.series])
    filled = bridge.spec._fill(hi, pd.Period("2025-03", "M")).frame
    imputed = {(s, str(p)) for s in ("gr", "pmi") for p in filled.index if pd.isna(hi.frame[s].get(p)) and pd.notna(filled.at[p, s])}
    assert imputed  # the fill did impute months, and none of them is news unless its figure was then published (above)


def test_a_frozen_refresh_adds_up_and_records_the_parameters(fits, tmp_path):
    dfm, bridge = fits
    held = {"dfm": dfm, "bridge": bridge}
    nowcast_refresh(SPEC, tmp_path / "s.csv", day=FIRST, fitted=held, update_policy="frozen")
    out = nowcast_refresh(SPEC, tmp_path / "s.csv", day=SECOND, fitted=held, update_policy="frozen")
    rows = out.rows.set_index("model")
    for name, fit in held.items():
        r = rows.loc[name]
        assert r["policy"] == "frozen" and r["parameter fingerprint"] == fit.parameter_fingerprint
        assert np.isclose(r["change"], r["news"] + r["revisions"] + r["parameters"] + r["residual"], atol=1e-12)
        assert np.isclose(r["other"], r["parameters"] + r["residual"]) and abs(r["residual"]) < 1e-8
        assert out.provenance.spec["parameters"][name]["parameter fingerprint"] == fit.parameter_fingerprint
    # held: the factor model's parameters, and the bridge equation's coefficients and fill models; nothing re-estimated
    assert abs(rows.loc["dfm", "parameters"]) < 1e-10 and abs(rows.loc["bridge", "parameters"]) < 1e-10
    assert set(rows["auxiliary refit"]) == {"none"} and "re-estimated" not in rows.loc["bridge", "fills"]
    # the factor model's frozen nowcast is the update's
    expected = dfm.update(Dataset.example("sample_macro").derive(gy="400*dlog(y)").as_of(SECOND),
                          Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)",
                                                                   gemp="1200*dlog(emp)").as_of(SECOND)).nowcast("gy")
    assert np.isclose(rows.loc["dfm", "nowcast"], expected.iloc[0], rtol=1e-10)
    assert out.provenance.spec["update policy"].startswith("frozen") and out.provenance.spec["transformations"]["quarterly"] == {
        "derive": {"gy": "400*dlog(y)"}}
    # refitting: the parameters part is the re-estimation, and the parts still add up
    nowcast_refresh(SPEC, tmp_path / "r.csv", day=FIRST)
    refit = nowcast_refresh(SPEC, tmp_path / "r.csv", day=SECOND).rows.set_index("model").loc["dfm"]
    assert refit["policy"] == "refit" and refit["parameter fingerprint"] != dfm.parameter_fingerprint
    assert abs(refit["parameters"]) > 1e-6 and abs(refit["residual"]) < 1e-8
    assert np.isclose(refit["change"], refit["news"] + refit["revisions"] + refit["parameters"] + refit["residual"])


def test_unsupported_or_mismatched_freezes_are_refused(fits, tmp_path):
    dfm, bridge = fits
    store = tmp_path / "s.csv"
    with pytest.raises(NowcastRefreshError, match="give it: fitted="):
        nowcast_refresh(SPEC, store, day=FIRST, fitted={"dfm": dfm}, update_policy="frozen")
    with pytest.raises(NowcastRefreshError, match="another specification"):
        nowcast_refresh(SPEC, store, day=FIRST, fitted={"dfm": bridge, "bridge": bridge}, update_policy="frozen")
    with pytest.raises(NowcastRefreshError, match="cannot hold its parameters"):
        nowcast_refresh(SPEC, store, day=FIRST, fitted={"dfm": bridge.equation, "bridge": bridge}, update_policy="frozen")
    with pytest.raises(NowcastRefreshError, match="only with update_policy='frozen'"):
        nowcast_refresh(SPEC, store, day=FIRST, fitted={"dfm": dfm})
    with pytest.raises(NowcastRefreshError, match="not among the specification's models"):
        nowcast_refresh(SPEC, store, day=FIRST, fitted={"other": dfm}, update_policy="frozen")
    with pytest.raises(NowcastRefreshError, match="update_policy is"):
        nowcast_refresh(SPEC, store, day=FIRST, update_policy="sometimes")
    assert not store.exists()


def test_a_recorded_frozen_refresh_replays_from_a_saved_project(data, tmp_path):
    from pymetrix.commands import Session, load_project, save_project

    q, m = data
    s = Session()
    s.objects["q"], s.objects["m"] = q, m
    s.run_code(f"lo = q.as_of({FIRST!r})\nhi = m.as_of({FIRST!r})\n"
               f"dfm = DynamicFactor(monthly={MONTHLY!r}, quarterly=['gy'], max_iter=30).fit(lo, hi)\n"
               "bridge = Bridge('gy ~ gr + pmi').fit(lo, hi)\n"
               f"refresh = nowcast_refresh({SPEC!r}, {str(tmp_path / 'p.csv')!r}, day={SECOND!r}, "
               "fitted={'dfm': dfm, 'bridge': bridge}, update_policy='frozen')\n")
    first = s.objects["refresh"].rows
    assert "update_policy='frozen'" in s.script() and "fitted={'dfm': dfm, 'bridge': bridge}" in s.script()
    reopened = load_project(save_project(s, tmp_path / "frozen.pymx"), trust=True)
    if "refresh" not in reopened.objects:
        reopened.compute()
    again = reopened.objects["refresh"].rows
    pd.testing.assert_frame_equal(again.drop(columns=["run"]), first.drop(columns=["run"]))


MID = "2025-03-20"  # March still to come for both indicators: the fill forecasts it


@pytest.mark.parametrize("fill", ["ar", "var"])
def test_a_frozen_bridge_holds_its_fill_models_too(data, fill):
    q, m = data
    lo, hi = q.as_of(FIRST), m.as_of(FIRST)
    lo2, hi2 = q.as_of(MID), m.as_of(MID)
    fit = Bridge("gy ~ gr + pmi", fill=fill).fit(lo, hi)
    held = fit.update(lo2, hi2)
    assert isinstance(held.fill_model, FillModel) and held.fill_model.kind == fill
    # on the data fitted on, holding the fill changes nothing: it is the same estimate
    np.testing.assert_allclose(held.nowcast(lo, hi), fit.nowcast(lo, hi), rtol=1e-12)
    np.testing.assert_allclose(held.nowcast_density(lo, hi).se, fit.nowcast_density(lo, hi).se, rtol=1e-12)
    # on later data, the default re-estimates the fill and the frozen fit does not: different nowcasts
    assert not np.isclose(held.nowcast(lo2, hi2).iloc[0], fit.nowcast(lo2, hi2).iloc[0])
    assert np.isfinite(held.nowcast_density(lo2, hi2).se).all()
    assert any("held as estimated on" in n for n in held.summary().notes)
    if fill == "ar":  # by hand: each indicator's AR(2) by least squares on the months known on the first day
        march = pd.Period("2025-03", "M")
        filled = held._fill(hi2, march).frame
        for name in ("gr", "pmi"):
            y = hi.frame[name].dropna().to_numpy(float)
            X = np.column_stack([np.ones(len(y) - 2), y[1:-1], y[:-2]])
            beta = np.linalg.lstsq(X, y[2:], rcond=None)[0]
            np.testing.assert_allclose(held.fill_model.ar[name][0], beta, rtol=1e-10)
            known = hi2.frame[name].dropna()
            history = list(known.to_numpy(float)[-2:])
            for period in pd.period_range(known.index[-1] + 1, march, freq="M"):
                value = beta[0] + beta[1] * history[-1] + beta[2] * history[-2]
                assert filled.at[period, name] == pytest.approx(value, rel=1e-12)
                history.append(value)


def test_the_fill_models_are_in_the_fingerprint_and_needed_to_freeze(data):
    from dataclasses import replace

    q, m = data
    lo, hi = q.as_of(FIRST), m.as_of(FIRST)
    two, three = Bridge("gy ~ gr + pmi").fit(lo, hi), Bridge("gy ~ gr + pmi", fill_lags=3).fit(lo, hi)
    np.testing.assert_allclose(two.params.values, three.params.values)  # the same equation
    assert two.parameter_fingerprint != three.parameter_fingerprint  # but other fill models
    with pytest.raises(Exception, match="keeps no fill models"):
        replace(two, fill_model=None).update(lo, hi)


def test_a_frozen_midas_models_news_holds_its_fill(data, tmp_path):
    from pymetrix import MIDAS
    from pymetrix.nowcast import fill_edge

    q, m = data
    lo, hi = q.as_of(FIRST), m.as_of(FIRST)
    lo2, hi2 = q.as_of(MID), m.as_of(MID)
    fit = MIDAS("gy ~ gr + pmi", lags=6, weights="unrestricted").fit(lo, hi)
    held = fit.update(lo2, hi2)
    assert held.frozen and not fit.frozen and held.update(lo2, hi2) is held
    assert held.parameter_fingerprint == fit.parameter_fingerprint
    for name in ("gr", "pmi"):  # by hand: each indicator's AR(2) by least squares on the months known on the first day
        y = hi.frame[name].dropna().to_numpy(float)
        X = np.column_stack([np.ones(len(y) - 2), y[1:-1], y[:-2]])
        np.testing.assert_allclose(held.fill_model.ar[name][0], np.linalg.lstsq(X, y[2:], rcond=None)[0], rtol=1e-10)

    def nowcast(lo_, hi_, fixed):
        return held.nowcast(lo_, fill_edge(hi_, 2, through="2025-03", names=["gr", "pmi"], fixed=fixed), through="2025Q1")["2025Q1"]

    news = held.news(lo2, hi2, lo, hi, period="2025Q1")
    assert news.before == pytest.approx(nowcast(lo, hi, held.fill_model), abs=1e-12)
    assert news.after == pytest.approx(nowcast(lo2, hi2, held.fill_model), abs=1e-12)
    assert news.details["impact"].sum() + news.revisions == pytest.approx(news.after - news.before, abs=1e-12)
    loose = fit.news(lo2, hi2, lo, hi, period="2025Q1")
    assert news.before == pytest.approx(loose.before, abs=1e-12)  # the same fill on the data fitted on
    assert not np.isclose(news.after, loose.after)  # re-estimated on the later data, the fill differs
    spec = {**{k: v for k, v in SPEC.items() if k != "models"},
            "model": {"name": "midas", "type": "MIDAS", "formula": "gy ~ gr + pmi", "lags": 6, "weights": "unrestricted"}}
    nowcast_refresh(spec, tmp_path / "m.csv", day=FIRST, fitted={"midas": fit}, update_policy="frozen")
    row = nowcast_refresh(spec, tmp_path / "m.csv", day=SECOND, fitted={"midas": fit}, update_policy="frozen").rows.set_index("quarter").loc["2025Q1"]
    assert row["policy"] == "frozen" and row["parameter fingerprint"] == fit.parameter_fingerprint
    from dataclasses import replace

    with pytest.raises(Exception, match="keeps no fill models"):
        replace(fit, fill_model=None).update(lo, hi)
