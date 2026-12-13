"""The debt sustainability demo (pymetrix.demo("debt_sustainability")): built offline from the bundled WEO snapshot,
with the numbers it shows, the DSA's inputs and results recomputed by hand from the WEO's series, its script and a
reopened project giving the same numbers, and its live version (live=True) built, and refreshed, from a stand-in for
the IMF's service. Needs the pymetrix-fiscal plugin."""

import socket

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymetrix_fiscal")

from pymetrix import Dataset, demo  # noqa: E402

COUNTRIES = ["ITA", "JPN", "BRA", "ZAF", "IND"]
PROJECTION = [str(y) for y in range(2026, 2032)]


@pytest.fixture
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("no network in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(scope="module")
def s():
    return demo("debt_sustainability")


@pytest.fixture
def imf(monkeypatch, offline):
    """The IMF's SDMX service, stood in for by the snapshot: the countries the address asks for, up to ``until``."""
    from pymetrix.io import registry

    served = {"until": "2031", "asked": []}

    def read(source, **kw):
        served["asked"].append(source)
        data = Dataset.example("weo_fiscal")
        countries = source.split("/")[-1].split(".")[0].split("+")
        rows = data.frame.index.get_level_values("COUNTRY").isin(countries)
        rows &= data.frame.index.get_level_values("time") <= pd.Period(served["until"], "Y")
        return Dataset(data.frame[rows], data.axes, data.variables, data.flags, data.meta)

    monkeypatch.setitem(registry._READERS, "sdmx", read)
    return served


def weo(country):
    return Dataset.example("weo_fiscal").frame.xs(country, level="COUNTRY")


def test_the_snapshot_is_the_read_as_the_connector_returns_it():
    from pymetrix.demos import _DSA_COUNTRIES, weo_read

    data = Dataset.example("weo_fiscal")
    assert data.kind == "panel" and data.entity_axes[0].name == "COUNTRY" and data.time_axis.freq.startswith("Y")
    assert sorted(data.meta.extra["countries"]) == sorted(_DSA_COUNTRIES) == sorted(COUNTRIES)
    assert data.names == ["ggr_ngdp", "ggsb_npgdp", "ggxcnl_ngdp", "ggxonlb_ngdp", "ggxwdg", "ggxwdg_ngdp", "ggx_ngdp", "ngdp",
                          "ngdp_d", "ngdp_r", "ngdp_rpch"]
    assert data.variables["ggxwdg_ngdp"].source_key.startswith("IMF.RES,WEO/") and data.variables["ggxwdg_ngdp"].source_key.endswith(".GGXWDG_NGDP.A")
    assert weo_read(COUNTRIES) == ("IMF/IMF.RES,WEO/BRA+IND+ITA+JPN+ZAF.GGXWDG_NGDP+GGXWDG+GGR_NGDP+GGX_NGDP+GGXCNL_NGDP+"
                                   "GGXONLB_NGDP+GGSB_NPGDP+NGDP+NGDP_R+NGDP_RPCH+NGDP_D.A")
    years = data.frame.index.get_level_values("time")
    assert str(years.min()) == "2000" and str(years.max()) == "2031"
    for c in COUNTRIES:  # the DSA's series complete from 2001 for all five (Brazil's balances start then)
        assert weo(c).loc["2001":, ["ggxwdg_ngdp", "ggxwdg", "ggxonlb_ngdp", "ggxcnl_ngdp", "ngdp", "ngdp_d", "ngdp_rpch"]].notna().all().all()
    assert np.isnan(weo("BRA").loc["2000", "ggxonlb_ngdp"])  # as the IMF has it
    assert weo("ITA").loc["2025", "ggxwdg_ngdp"] == pytest.approx(137.1, abs=0.05)
    assert "International Monetary Fund" in data.meta.license and "copyright-and-terms" in data.meta.license
    assert data.meta.extra["retrieved"] == "2026-12-12" and data.meta.extra["weo_released"] == "2026-10-13"


def test_the_demo_builds_offline(offline):
    s = demo("debt_sustainability")
    assert all(r.ok for r in s.history) and not s.dirty
    assert "RunCode" not in [type(r.command).__name__ for r in s.history]  # no typed code: opens untrusted in full
    for c in COUNTRIES:
        assert {f"weo_{c}", f"profile_{c}", f"history_{c}", f"dsa_{c}", f"stress_{c}", f"cab_{c}"} <= set(s.objects)
    assert {"weo", "by_country", "debt_paths", "rg_heatmap", "growth_ZAF"} <= set(s.objects)


def test_the_inputs_are_the_weos_series(s):
    """Growth, inflation, the primary balance and the effective interest rate by hand from the WEO's series."""
    for c in COUNTRIES:
        w, f = weo(c), s[f"weo_{c}"].frame
        np.testing.assert_allclose(f["growth"], w["ngdp_rpch"], equal_nan=True)
        np.testing.assert_allclose(f["inflation"], 100 * w["ngdp_d"].pct_change(fill_method=None), equal_nan=True)
        np.testing.assert_allclose(f["primary_balance"], w["ggxonlb_ngdp"], equal_nan=True)
        interest = (w["ggxonlb_ngdp"] - w["ggxcnl_ngdp"]) * w["ngdp"] / w["ggxwdg"].shift(1)
        np.testing.assert_allclose(f["interest"], interest, equal_nan=True)
    assert s["weo_BRA"].frame.loc["2025", "interest"] == pytest.approx(9.06, abs=0.01)  # Brazil's effective rate
    sources = s["dsa_IND"].provenance.spec["assumptions"]["sources"]  # each assumption's source, kept with the result
    assert sources["growth"].startswith("IMF World Economic Outlook: NGDP_RPCH")
    assert "GGXONLB_NGDP less GGXCNL_NGDP" in sources["interest"] and "GGXWDG_NGDP" in sources["other_flows"]
    assert set(sources) == {"growth", "inflation", "interest", "primary_balance", "other_flows"}


def test_the_baseline_is_the_weos_debt_path_by_the_identity(s):
    """The projection is the WEO's own debt path (other flows are the stock-flow adjustment it implies), recomputed
    here with the identity d = d[-1](1 + i)/((1 + g)(1 + pi)) - pb + of, all debt in local currency."""
    for c in COUNTRIES:
        w, f, path = weo(c), s[f"weo_{c}"].frame, s[f"dsa_{c}"]
        assert [str(p) for p in path.frame.index] == PROJECTION
        np.testing.assert_allclose(path.frame["debt"], w.loc["2026":, "ggxwdg_ngdp"], atol=1e-9)
        d = [w.loc["2025", "ggxwdg_ngdp"]]
        for y in PROJECTION:
            r = f.loc[y]
            d.append(d[-1] * (1 + r["interest"] / 100) / ((1 + r["growth"] / 100) * (1 + r["inflation"] / 100))
                     - r["primary_balance"] + r["other_flows"])
        np.testing.assert_allclose(path.frame["debt"], d[1:], atol=1e-9)
        assert path.decomposition().drop(columns=["change"]).sum(axis=1).to_numpy() == pytest.approx(path.frame["change"].to_numpy(), abs=1e-12)
    assert s["dsa_BRA"].frame["debt"].iloc[-1] == pytest.approx(105.3, abs=0.05)  # rising
    assert s["dsa_IND"].frame["debt"].iloc[-1] == pytest.approx(75.1, abs=0.05)  # falling


def test_the_history_explains_each_countrys_debt(s):
    """The identity on 2001-2025: contributions adding up to the change, and the residual exactly the stock-flow
    adjustment computed from the WEO's series."""
    totals = {}
    for c in COUNTRIES:
        h, f = s[f"history_{c}"], s[f"weo_{c}"].frame
        assert h.kind == "history" and str(h.frame.index[0]) == "2001" and str(h.frame.index[-1]) == "2025"
        parts = h.decomposition().drop(columns=["change"])
        np.testing.assert_allclose(parts.sum(axis=1), h.frame["change"], atol=1e-12)
        np.testing.assert_allclose(parts["residual"], f.loc["2001":"2025", "other_flows"], atol=1e-9)
        totals[c] = h.decomposition().sum().round(1)
    assert totals["ITA"]["real_interest"] == pytest.approx(43.8) and totals["ITA"]["real_growth"] == pytest.approx(-13.6)
    assert totals["JPN"]["primary_deficit"] == pytest.approx(108.4)  # Japan's debt: primary deficits
    assert totals["IND"]["real_growth"] == pytest.approx(-114.5) and totals["IND"]["change"] == pytest.approx(9.3)
    assert totals["BRA"]["residual"] == pytest.approx(64.3)  # flows outside the balance
    assert (totals["ITA"][["real_exchange_rate", "relative_inflation", "intra_year_fx"]] == 0).all()  # no foreign currency


def test_the_stress_tests(s):
    """The Debt Dynamics Tool's scenarios; with no foreign-currency share in the WEO the exchange rate shock is not
    evaluated (not drawn as the baseline); a growth shock of one historical standard deviation in 2027-2028, checked
    by hand. The financing needs are partial: the WEO gives no amortisation or short-term debt."""
    st = s["stress_ZAF"]
    debt = {name: path.frame["debt"] for name, path in st.paths.items()}
    assert list(debt) == ["baseline", "Historical", "Constant primary balance", "Primary balance shock", "Growth shock",
                          "Interest rate shock"]
    assert "not supplied" in st.not_evaluated["Exchange rate shock"]
    assert st.tests_table().rows[-1][1].startswith("not evaluated")
    base = s["dsa_ZAF"]
    assert base.not_supplied == ("amortisation", "short_term") and base.financing_label.startswith("Partial financing needs")
    assert base.financing_table().rows[0][2] == "Not supplied" and "partial" in st.summary().title
    assert debt["Historical"].iloc[-1] == pytest.approx(96.2, abs=0.05) and debt["baseline"].iloc[-1] == pytest.approx(79.8, abs=0.05)
    f = s["weo_ZAF"].frame
    sd = f.loc["2016":"2025", "growth"].std(ddof=1)  # the last 10 years of history
    g = f.loc["2026":, "growth"].copy()
    g.loc["2027":"2028"] -= sd
    d = [f.loc["2025", "debt"]]
    for y in PROJECTION:
        r = f.loc[y]
        d.append(d[-1] * (1 + r["interest"] / 100) / ((1 + g[y] / 100) * (1 + r["inflation"] / 100)) - r["primary_balance"] + r["other_flows"])
    np.testing.assert_allclose(debt["Growth shock"], d[1:], atol=1e-9)
    for c in COUNTRIES:  # every shock raises debt above the baseline by the end
        last = {n: p.frame["debt"].iloc[-1] for n, p in s[f"stress_{c}"].paths.items()}
        assert all(last[n] >= last["baseline"] - 1e-9 for n in ("Primary balance shock", "Growth shock", "Interest rate shock"))


def test_the_cyclically_adjusted_balance(s):
    """The IMF's method with an HP gap on real GDP: the gap is pymetrix's own HP filter of log real GDP (lambda 100),
    and the balance is its cyclical part plus the cyclically adjusted balance."""
    from pymetrix import HP, Dataset as D

    for c in ("ITA", "IND"):
        cab, w = s[f"cab_{c}"].frame, weo(c)
        logy = D.from_frame(pd.DataFrame({"ly": np.log(w["ngdp_r"])}))
        trend = logy.filter("ly", HP(lamb=100)).frame["ly_trend"]
        gap = 100 * (np.exp(np.log(w["ngdp_r"]) - trend) - 1)
        np.testing.assert_allclose(cab["gap"], gap.reindex(cab.index), rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(cab["balance_scaled"], cab["cyclical"] + cab["cab"], atol=1e-12)
    assert s["cab_ITA"].frame.loc["2020", "gap"] == pytest.approx(-8.5, abs=0.05)  # COVID


def test_the_cross_country_views(s):
    """The headline: the debt paths (history and the WEO baseline) and the interest-growth differential by hand."""
    from pymetrix.demos import headline
    from pymetrix.views import view_sections

    for obj, view in headline("debt_sustainability")[0]:
        assert view in [t for t, _ in view_sections(s[obj])]
    wide = s["by_country"].frame
    assert wide.loc["2031", "BRA"] == pytest.approx(s["dsa_BRA"].frame["debt"].iloc[-1], abs=1e-9)
    assert s["by_country"].variables["ZAF"].label == "South Africa"  # its line: South Africa (ZAF)
    assert s["debt_paths"].shade[0][-1] == "2026-2031 WEO projections"
    w = weo("IND")
    interest = (w["ggxonlb_ngdp"] - w["ggxcnl_ngdp"]) * w["ngdp"] / w["ggxwdg"].shift(1)
    nominal = 100 * ((1 + w["ngdp_rpch"] / 100) * (w["ngdp_d"] / w["ngdp_d"].shift(1)) - 1)
    np.testing.assert_allclose(wide["r_g_IND"], interest - nominal, atol=1e-9, equal_nan=True)
    hm = s["rg_heatmap"].to_frame()
    assert hm.shape == (5, 31) and hm.index.tolist() == [f"r_g_{c}" for c in COUNTRIES]  # 2001-2031
    assert s["rg_heatmap"].spec.labels["r_g_ZAF"] == "South Africa"  # its row, as drawn
    assert (hm.loc["r_g_IND", pd.Period("2026", "Y"):] < 0).all()  # India: growth outruns interest
    assert (hm.loc["r_g_BRA", pd.Period("2026", "Y"):] > 0).all()  # Brazil: interest outruns growth


def test_its_script_and_a_reopened_project_reproduce_it(s, tmp_path):
    from pymetrix.commands import load_project, save_project

    script = s.script()
    assert "weo = Dataset.example('weo_fiscal')" in script and "from pymetrix_fiscal.app import decompose_debt" in script
    assert "profile_ITA = debt_profile(weo_ITA, 'debt'" in script and "span=(None, '2025')" in script
    ns = dict(s.initial)
    exec(script, ns)  # noqa: S102 - the script the steps recorded replays
    for c in COUNTRIES:
        np.testing.assert_allclose(ns[f"dsa_{c}"].debt, s[f"dsa_{c}"].debt, rtol=1e-14)
        np.testing.assert_allclose(ns[f"stress_{c}"].indicator("debt"), s[f"stress_{c}"].indicator("debt"), rtol=1e-14)
        np.testing.assert_allclose(ns[f"history_{c}"].decomposition(), s[f"history_{c}"].decomposition(), rtol=1e-14)
    reopened = load_project(save_project(s, tmp_path / "debt.pymx"))
    assert reopened.script() == script
    np.testing.assert_allclose(reopened["stress_BRA"].indicator("debt"), s["stress_BRA"].indicator("debt"), rtol=1e-14)
    np.testing.assert_allclose(reopened["cab_JPN"].frame["cab"], s["cab_JPN"].frame["cab"], rtol=1e-14)


def test_the_live_version_reads_the_imf_and_refresh_brings_it_up_to_date(imf):
    imf["until"] = "2030"  # the service as it had fewer projection years
    s = demo("debt_sustainability", live=True)
    assert all(r.ok for r in s.history) and "RunCode" not in [type(r.command).__name__ for r in s.history]
    assert s.refreshable() == ["weo"]
    assert any("IMF.RES,WEO/BRA+IND+ITA+JPN+ZAF.GGXWDG_NGDP" in a and "startPeriod=2000" in a for a in imf["asked"])
    assert str(s["dsa_ITA"].frame.index[-1]) == "2030"
    imf["until"] = "2031"  # and today: File > Refresh data..., then the results recomputed
    s.refresh()
    assert {"dsa_ITA", "stress_BRA", "cab_IND", "by_country"} <= set(s.stale())
    s.recompute()
    assert s.stale() == {}
    offline = demo("debt_sustainability")  # the same steps on the same data: the same numbers
    for c in COUNTRIES:
        np.testing.assert_allclose(s[f"stress_{c}"].indicator("debt"), offline[f"stress_{c}"].indicator("debt"), rtol=1e-12)


def test_the_live_version_takes_other_countries(imf):
    s = demo("debt_sustainability", live=True, countries=["ind", "BRA"])
    assert all(r.ok for r in s.history)
    assert {"dsa_IND", "dsa_BRA"} <= set(s.objects) and "dsa_ITA" not in s.objects
    assert s["rg_heatmap"].to_frame().index.tolist() == ["r_g_IND", "r_g_BRA"]
    with pytest.raises(Exception, match="only the capital_inflows and debt_sustainability demos"):
        demo("forecast_round", countries=["BRA"])


def test_a_scenario_holds_the_weos_other_flows(s):
    """Stressing the baseline is not rebuilding it: growth a point lower in 2027 with the WEO's other flows held raises
    2027's debt; recomputing those flows against the WEO's path would only absorb the change."""
    g, base, f = s["growth_ZAF"], s["dsa_ZAF"].frame["debt"], s["weo_ZAF"].frame
    (name,) = [n for n in g.paths if n != "baseline"]
    assert "other flows held" in name
    path = g.paths[name].frame
    np.testing.assert_allclose(path["other_flows"], s["dsa_ZAF"].frame["other_flows"], rtol=0, atol=1e-12)  # the WEO's
    r = f.loc["2027"]
    by_hand = base.loc["2026"] * (1 + r["interest"] / 100) / ((1 + (r["growth"] - 1) / 100) * (1 + r["inflation"] / 100)) \
        - r["primary_balance"] + r["other_flows"]
    assert path.loc["2027", "debt"] == pytest.approx(by_hand, abs=1e-9) and path.loc["2027", "debt"] > base.loc["2027"] + 0.5
    assert "changed by the" in g.paths[name].sources["growth"]


def test_a_project_opened_without_trusting_code_computes_in_full(s, tmp_path):
    from pymetrix.commands import load_project, save_project

    reopened = load_project(save_project(s, tmp_path / "debt.pymx"), trust=False)
    assert {f"dsa_{c}" for c in COUNTRIES} | {"debt_paths", "rg_heatmap", "growth_ZAF"} <= set(reopened.objects)


def test_the_views_the_website_shows_keep_their_names(s):
    """The pymetrix website's slideshow shows these objects' views and the script's growth_ZAF line: renaming any of
    them breaks it, so a change here goes with one there."""
    from pymetrix.views import view_sections

    for obj, view in (("debt_paths", "Figure"), ("dsa_ZAF", "Assumptions"), ("history_ZAF", "Decomposition"),
                      ("growth_ZAF", "Stress tests"), ("rg_heatmap", "Graph")):
        assert view in [t for t, _ in view_sections(s[obj])], (obj, view)
    assert any(line.startswith("growth_ZAF = stress_debt(profile_ZAF") for line in s.script().splitlines())
