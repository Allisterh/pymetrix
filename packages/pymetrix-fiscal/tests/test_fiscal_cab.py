"""Cyclically adjusted balances: the IMF technical note's worked examples (Fedelino, Ivanova and Horton 2009, Tables
1-5, pp. 7-11) to their printed decimals, hand-worked cases in levels (1e-12), the adding-up of the balance into its
cyclical and cyclically adjusted parts, the limits (zero elasticities, a zero gap), the Commission's semi-elasticity
and its agreement with the elasticity method to first order, and the gap computed from real GDP."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import HP, Dataset, Hamilton
from pymetrix.errors import DataError, SpecificationError
from pymetrix_fiscal import EC2014_SEMI_ELASTICITIES, CyclicalAdjustment, cyclically_adjusted_balance

TWO = pd.PeriodIndex(["2008", "2009"], freq="Y", name="year")


def _tnm(R, G, interest, Y=(100.0, 98.0), Yp=(100.0, 100.0)) -> pd.DataFrame:
    """A table of the technical note, in levels: revenue, primary spending, interest, GDP and potential GDP."""
    return pd.DataFrame({"R": R, "E": [g + i for g, i in zip(G, interest)], "INT": interest, "Y": Y, "Yp": Yp},
                        index=TWO, dtype=float)


def _changes(frame: pd.DataFrame, scaling: str) -> dict[str, float]:
    """The note's decomposition of the change in the overall balance: automatic stabilisers (the change in the
    cyclical primary balance), interest, and discretion (the change in the cyclically adjusted primary balance)."""
    r = cyclically_adjusted_balance(frame, revenue="R", expenditure="E", interest="INT", gdp="Y", real_gdp="Y",
                                    potential="Yp", scaling=scaling).frame
    d = r.diff().iloc[1]
    out = {"ob": d["balance_scaled"], "as": d["cyclical_primary"], "discretion": d["capb"]}
    out["interest"] = out["ob"] - out["as"] - out["discretion"]
    # the interest term is minus the change in interest over the scaling GDP (exactly)
    over = frame["Y"] if scaling == "actual" else frame["Yp"]
    np.testing.assert_allclose(out["interest"], -np.diff(100 * frame["INT"] / over)[0], atol=1e-12)
    return out


# Tables 1-5 (pp. 7-11): (inputs, Method 1, Method 2), each as (change in OB, automatic stabilisers, interest,
# discretion), to the decimals printed
TABLES = {
    "Table 1 (p. 7)": (_tnm((20, 19.6), (20, 20), (2, 2)), (-0.45, -0.41, -0.04, 0.00), (-0.40, -0.40, 0.00, 0.00), 2),
    "Table 2 (p. 8)": (_tnm((0, 0), (20, 20), (0, 0)), (-0.4, -0.4, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), 1),
    "Table 3 (p. 9)": (_tnm((40, 39.2), (0, 0), (0, 0)), (0.0, 0.0, 0.0, 0.0), (-0.8, -0.8, 0.0, 0.0), 1),
    "Table 4 (p. 10)": (_tnm((20, 16), (20, 20), (2, 2), Y=(100, 80)), (-5.50, -5.00, -0.50, 0.00),
                        (-4.00, -4.00, 0.00, 0.00), 2),
    "Table 5 (p. 11)": (_tnm((40, 39.2), (20, 20), (10, 10)), (-0.6, -0.4, -0.2, 0.0), (-0.8, -0.8, 0.0, 0.0), 1),
}


@pytest.mark.parametrize("table", list(TABLES))
@pytest.mark.reference("pymetrix_fiscal.cyclically_adjusted_balance", ref="published (Fedelino, Ivanova and Horton 2009, "
                       "IMF Technical Notes and Manuals, Tables 1-5, pp. 7-11)", what="the change in the balance split into "
                       "automatic stabilisers, interest and discretion, scaled by actual and by potential GDP",
                       tol="the decimals printed")
def test_the_technical_notes_worked_examples(table):
    frame, method1, method2, decimals = TABLES[table]
    for scaling, printed in (("actual", method1), ("potential", method2)):
        got = _changes(frame, scaling)
        found = [got["ob"], got["as"], got["interest"], got["discretion"]]
        np.testing.assert_allclose(np.round(found, decimals), printed, atol=1e-9, err_msg=f"{table}, {scaling}")


def test_method_two_cyclical_balance_is_r_times_the_gap_and_method_one_g_times_the_gap():
    """With unit and zero elasticities, cpb' = r x gap (eq. (16)) and cpb = g x gap (eq. (13)), exactly."""
    frame = _tnm((40, 39.2), (20, 20), (10, 10), Y=(103, 96), Yp=(100, 101))
    u = frame["Y"] / frame["Yp"] - 1
    for scaling, ratio in (("potential", frame["R"] / frame["Y"]), ("actual", (frame["E"] - frame["INT"]) / frame["Y"])):
        r = cyclically_adjusted_balance(frame, revenue="R", expenditure="E", interest="INT", gdp="Y", real_gdp="Y",
                                        potential="Yp", scaling=scaling)
        np.testing.assert_allclose(r.frame["cyclical_primary"], 100 * ratio * u, atol=1e-12)


def _random(n: int = 12, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2000", periods=n, freq="Y", name="year")
    return pd.DataFrame({"rev": 35 + rng.normal(0, 2, n), "exp": 38 + rng.normal(0, 2, n), "int": 2 + rng.normal(0, 0.3, n),
                         "oo": rng.normal(0, 0.3, n), "gap": rng.normal(0, 3, n), "pit": 8 + rng.normal(0, 0.5, n),
                         "cit": 3 + rng.normal(0, 0.3, n), "ub": 1 + rng.normal(0, 0.1, n)}, index=idx)


def test_a_hand_worked_case_in_levels():
    """Levels: Y* = 100, Y = 97; R = 40.2, primary G = 41.5, interest 2.3, one-offs -0.4, eR = 1.2, eG = -0.2.
    R* = R (Y*/Y)^eR, G* = G (Y*/Y)^eG (TNM eqs. (4), (6)); CAB = (R* - G* - INT)/Y*."""
    frame = pd.DataFrame({"R": [40.2], "E": [41.5 + 2.3], "INT": [2.3], "OO": [-0.4], "Y": [97.0], "Yp": [100.0]},
                         index=pd.PeriodIndex(["2020"], freq="Y"))
    r = cyclically_adjusted_balance(frame, revenue="R", expenditure="E", interest="INT", one_offs="OO", gdp="Y",
                                    real_gdp="Y", potential="Yp", elasticities={"revenue": 1.2, "expenditure": -0.2},
                                    source="a hand-worked case")
    rs, gs = 40.2 * (100 / 97) ** 1.2, 41.5 * (100 / 97) ** -0.2
    cab = (rs - gs - 2.3) / 100 * 100
    row = r.frame.iloc[0]
    assert row["gap"] == pytest.approx(-3.0, abs=1e-12)
    assert row["cab"] == pytest.approx(cab, abs=1e-12)
    assert row["capb"] == pytest.approx(rs - gs, abs=1e-12)
    assert row["balance"] == pytest.approx(100 * (40.2 - 43.8) / 97, abs=1e-12)
    assert row["balance_scaled"] == pytest.approx(40.2 - 43.8, abs=1e-12)  # over potential GDP, 100
    assert row["cyclical"] == pytest.approx((40.2 - 43.8) - cab, abs=1e-12)
    assert row["structural"] == pytest.approx(cab + 0.4, abs=1e-12)
    assert row["structural_primary"] == pytest.approx(cab + 0.4 + 2.3, abs=1e-12)
    assert r.elasticities == {"revenue": 1.2, "expenditure": -0.2}
    assert r.sources["revenue"] == "a hand-worked case"
    # the implied semi-elasticity (Mourre et al. 2014, eq. (4)): (eR - 1) r - (eG - 1) g, ratios as fractions
    assert row["semi_elasticity"] == pytest.approx(0.2 * 40.2 / 97 + 1.2 * 41.5 / 97, abs=1e-12)


def test_the_disaggregated_method_by_hand():
    """Two revenue parts and unemployment spending with their own elasticities, the rest at 0 (levels, Y*/Y = 1.05)."""
    frame = pd.DataFrame({"R": [30.0], "PIT": [8.0], "CIT": [3.0], "E": [33.0], "UB": [1.5], "INT": [2.0], "Y": [100.0],
                          "Yp": [105.0]}, index=pd.PeriodIndex(["2021"], freq="Y"))
    r = cyclically_adjusted_balance(frame, method="oecd", revenue="R", expenditure="E", interest="INT", gdp="Y",
                                    real_gdp="Y", potential="Yp", revenue_parts={"pit": "PIT", "cit": "CIT"},
                                    expenditure_parts={"unemployment": "UB"},
                                    elasticities={"pit": 1.6, "cit": 2.0, "unemployment": -3.0})
    k = 105 / 100
    rs = 8 * k ** 1.6 + 3 * k ** 2.0 + (30 - 11)
    gs = 1.5 * k ** -3.0 + (33 - 2 - 1.5)
    assert r.frame["cab"].iloc[0] == pytest.approx(100 * (rs - gs - 2) / 105, abs=1e-12)
    assert r.elasticities == {"pit": 1.6, "cit": 2.0, "unemployment": -3.0, "revenue": 0.0, "expenditure": 0.0}
    assert any("acyclical" in n for n in r.notes)
    # one part holding all revenue, with the aggregate elasticity: the IMF method
    whole = cyclically_adjusted_balance(frame, method="oecd", revenue="R", expenditure="E", interest="INT", gdp="Y",
                                        real_gdp="Y", potential="Yp", revenue_parts={"all": "R"}, elasticities={"all": 1.0})
    imf = cyclically_adjusted_balance(frame, revenue="R", expenditure="E", interest="INT", gdp="Y", real_gdp="Y", potential="Yp")
    np.testing.assert_allclose(whole.frame["cab"], imf.frame["cab"], atol=1e-12)


@pytest.mark.parametrize("method, scaling", [("imf", "potential"), ("imf", "actual"), ("oecd", "potential"),
                                             ("oecd", "actual"), ("eu", "actual")])  # the Commission's: over GDP only
def test_the_balance_is_its_cyclical_part_plus_the_cab(method, scaling):
    frame = _random()
    kw = {"imf": dict(elasticities={"revenue": 1.1, "expenditure": -0.1}),
          "oecd": dict(revenue_parts={"pit": "pit", "cit": "cit"}, expenditure_parts={"ub": "ub"},
                       elasticities={"pit": 1.7, "cit": 1.5, "ub": -2.5, "revenue": 0.9}),
          "eu": dict(semi_elasticity=0.52)}[method]
    r = cyclically_adjusted_balance(frame, method=method, revenue="rev", expenditure="exp", interest="int", one_offs="oo",
                                    gap="gap", scaling=scaling, **kw).frame
    np.testing.assert_allclose(r["cyclical"] + r["cab"], r["balance_scaled"], atol=1e-12)
    np.testing.assert_allclose(r["cyclical_primary"] + r["capb"], r["balance_scaled"] + (
        r["interest"] if scaling == "potential" or method == "eu" else frame["int"]), atol=1e-12)
    over = (1 + frame["gap"] / 100) if (scaling == "potential" and method != "eu") else 1.0
    np.testing.assert_allclose(r["balance_scaled"], (frame["rev"] - frame["exp"]) * over, atol=1e-12)
    np.testing.assert_allclose(r["structural"], r["cab"] - frame["oo"] * (1 if method == "eu" else 1 + frame["gap"] / 100), atol=1e-12)
    np.testing.assert_allclose(r["structural_primary"], r["structural"] + r["interest"], atol=1e-12)
    np.testing.assert_allclose(r["stance"].iloc[1:], np.diff(r["structural_primary"]), atol=1e-12)
    np.testing.assert_allclose(r["fiscal_impulse"].iloc[1:], -r["stance"].iloc[1:], atol=1e-12)
    assert np.isnan(r["stance"].iloc[0])


def test_the_limits():
    frame = _random(seed=1)
    # zero elasticities: nothing is adjusted, the CAB is the balance rescaled to potential GDP
    r = cyclically_adjusted_balance(frame, revenue="rev", expenditure="exp", gap="gap",
                                    elasticities={"revenue": 0.0, "expenditure": 0.0}).frame
    np.testing.assert_allclose(r["cab"], (frame["rev"] - frame["exp"]) * (1 + frame["gap"] / 100), atol=1e-12)
    np.testing.assert_allclose(r["cyclical"], 0.0, atol=1e-12)
    # a zero gap: the CAB is the balance, whatever the method
    flat = frame.assign(gap=0.0)
    for kw in (dict(), dict(method="oecd", revenue_parts={"pit": "pit"}, expenditure_parts={"ub": "ub"},
                            elasticities={"pit": 1.8, "ub": -3.0, "revenue": 1.0}), dict(method="eu", semi_elasticity=0.6)):
        for scaling in (("potential", "actual") if kw.get("method") != "eu" else ("actual",)):
            r = cyclically_adjusted_balance(flat, revenue="rev", expenditure="exp", interest="int", gap="gap",
                                            scaling=scaling, **kw).frame
            np.testing.assert_allclose(r["cab"], frame["rev"] - frame["exp"], atol=1e-12)
            np.testing.assert_allclose(r["cyclical"], 0.0, atol=1e-12)
    # the Commission's semi-elasticity of zero: the CAB is the balance
    r = cyclically_adjusted_balance(frame, method="eu", revenue="rev", expenditure="exp", gap="gap", semi_elasticity=0.0).frame
    np.testing.assert_allclose(r["cab"], frame["rev"] - frame["exp"], atol=1e-12)


def test_the_commissions_semi_elasticity():
    frame = _random(seed=2)
    frame["b"] = frame["rev"] - frame["exp"]
    r = cyclically_adjusted_balance(frame, method="eu", balance="b", interest="int", gap="gap", semi_elasticity="ec2014:DE")
    np.testing.assert_allclose(r.frame["cab"], frame["b"] - 0.55 * frame["gap"], atol=1e-12)
    np.testing.assert_allclose(r.frame["capb"], frame["b"] - 0.55 * frame["gap"] + frame["int"], atol=1e-12)
    assert r.elasticities == {"semi_elasticity": 0.55} and "Table 4.1, p. 21" in r.sources["semi_elasticity"]
    # Mourre, Astarita and Princen (2014), Table 4.1, p. 21, the 2014 budget-balance column: a few by hand
    assert (EC2014_SEMI_ELASTICITIES["BE"], EC2014_SEMI_ELASTICITIES["NL"], EC2014_SEMI_ELASTICITIES["BG"],
            EC2014_SEMI_ELASTICITIES["EU28"]) == (0.61, 0.65, 0.31, 0.50) and len(EC2014_SEMI_ELASTICITIES) == 29
    with pytest.raises(SpecificationError, match="ec2014:XX"):
        cyclically_adjusted_balance(frame, method="eu", balance="b", gap="gap", semi_elasticity="ec2014:US")


def test_the_semi_elasticity_is_the_elasticity_methods_first_order():
    """CAB(elasticities) = b - e gap + O(gap^2), with e from the elasticities (Mourre et al. 2014, p. 9, footnote 4):
    the difference shrinks with the square of the gap."""
    frame = _random(seed=3)
    errors = []
    for size in (1.0, 0.5, 0.25):
        f = frame.assign(gap=frame["gap"] * size / 3)
        imf = cyclically_adjusted_balance(f, revenue="rev", expenditure="exp", gap="gap", scaling="actual",
                                          elasticities={"revenue": 1.3, "expenditure": -0.2}).frame
        eu = f["rev"] - f["exp"] - imf["semi_elasticity"] * f["gap"]
        errors.append(float((imf["cab"] - eu).abs().max()))
    assert errors[0] < 0.05 and errors[1] / errors[0] < 0.3 and errors[2] / errors[1] < 0.3


def test_the_gap_from_real_gdp():
    data = Dataset.example("cab_example")
    hp = cyclically_adjusted_balance(data, revenue="revenue", expenditure="expenditure", real_gdp="real_gdp")
    cycle = data.derive(ly="log(real_gdp)").filter("ly", HP()).frame["ly_cycle"]
    np.testing.assert_allclose(hp.frame["gap"], 100 * (np.exp(cycle) - 1), atol=1e-12)
    np.testing.assert_allclose(hp.frame["potential"], data.frame["real_gdp"] / np.exp(cycle), rtol=1e-12)
    assert hp.gap_source == "HP(lambda=100) of log real_gdp" and any("end-point" in n for n in hp.notes)
    assert hp.title == "HP-based cyclically adjusted balance" and hp.summary().title == hp.title  # named by its gap
    assert hp.plot().title == hp.title
    assert any("structural balance is the cyclically adjusted balance" in n for n in hp.notes)  # no one-offs given
    ham = cyclically_adjusted_balance(data, revenue="revenue", expenditure="expenditure", real_gdp="real_gdp",
                                      filter=Hamilton())
    cycle = data.derive(ly="log(real_gdp)").filter("ly", Hamilton()).frame["ly_cycle"].dropna()
    assert str(ham.frame.index[0]) == "2002"  # h + p - 1 = 2 years lost
    np.testing.assert_allclose(ham.frame["gap"], 100 * (np.exp(cycle) - 1), atol=1e-12)
    assert ham.title == "Cyclically adjusted balance"
    # potential output given; the gap given as a log deviation (a QPM's y_gap)
    f = data.frame.assign(pot=data.frame["real_gdp"] / (1 + data.frame["output_gap"] / 100))
    pot = cyclically_adjusted_balance(f, revenue="revenue", expenditure="expenditure", real_gdp="real_gdp", potential="pot")
    np.testing.assert_allclose(pot.frame["gap"], data.frame["output_gap"], atol=1e-10)
    f = f.assign(lgap=100 * np.log(1 + data.frame["output_gap"] / 100))
    log = cyclically_adjusted_balance(f, revenue="revenue", expenditure="expenditure", gap="lgap", gap_form="log")
    np.testing.assert_allclose(log.frame["gap"], data.frame["output_gap"], atol=1e-12)


def test_levels_and_ratios_give_the_same_numbers():
    data = Dataset.example("cab_example").frame
    levels = data.assign(**{c: data[c] * data["gdp"] / 100 for c in ("revenue", "expenditure", "interest", "one_offs")})
    a = cyclically_adjusted_balance(data, revenue="revenue", expenditure="expenditure", interest="interest",
                                    one_offs="one_offs", gap="output_gap")
    b = cyclically_adjusted_balance(levels, revenue="revenue", expenditure="expenditure", interest="interest",
                                    one_offs="one_offs", gap="output_gap", gdp="gdp")
    pd.testing.assert_frame_equal(a.frame, b.frame, atol=1e-12)


def test_the_example_recovers_the_simulated_structural_balance():
    """cab_example is simulated with these elasticities; adjusted with them, the revenue items come back to their
    simulated shares of potential GDP (up to the simulation's noise), so the CAB has no cycle left in it."""
    data = Dataset.example("cab_example")
    r = cyclically_adjusted_balance(data, method="oecd", revenue="revenue", expenditure="expenditure", interest="interest",
                                    one_offs="one_offs", gap="output_gap",
                                    revenue_parts={"pit": "pit", "cit": "cit", "social": "social", "indirect": "indirect"},
                                    expenditure_parts={"unemployment": "unemployment"},
                                    elasticities={"pit": 1.6, "cit": 2.0, "social": 0.8, "indirect": 1.0, "unemployment": -3.0})
    assert isinstance(r, CyclicalAdjustment)
    assert abs(np.corrcoef(r.frame["gap"], r.frame["structural"])[0, 1]) < abs(np.corrcoef(r.frame["gap"], r.frame["balance"])[0, 1])
    assert (r.adjusted["pit, adjusted"] - 9.0).abs().max() < 0.25


def test_span_provenance_and_errors():
    data = Dataset.example("cab_example")
    r = cyclically_adjusted_balance(data, revenue="revenue", expenditure="expenditure", gap="output_gap", span=("2010", "2020"))
    assert [str(p) for p in r.frame.index[[0, -1]]] == ["2010", "2020"]
    method = dict(r.provenance.method)
    assert method["label"].startswith("PyMetrix's implementation, from the published guidance")
    assert "TNM 09/05" in method["formula"] and method["plugin"].startswith("pymetrix-fiscal")
    assert r.provenance.resolved["elasticities"] == {"revenue": 1.0, "expenditure": 0.0}
    assert "p. 6" in r.provenance.resolved["sources"]["revenue"]
    assert list(r.to_frame().columns) == list(r.frame.columns)
    bad = [dict(method="x"), dict(method="oecd", revenue_parts={"pit": "pit"}),
           dict(method="eu"), dict(elasticities={"pit": 1.0}), dict(scaling="nominal"),
           dict(method="eu", semi_elasticity=0.5, scaling="potential"), dict(revenue_parts={"pit": "pit"}),
           dict(semi_elasticity=0.5)]
    for kw in bad:
        with pytest.raises(SpecificationError):
            cyclically_adjusted_balance(data, revenue="revenue", expenditure="expenditure", gap="output_gap", **kw)
    with pytest.raises(SpecificationError, match="output gap"):
        cyclically_adjusted_balance(data, revenue="revenue", expenditure="expenditure")
    with pytest.raises(SpecificationError, match="not both"):
        cyclically_adjusted_balance(data, revenue="revenue", expenditure="expenditure", gap="output_gap", potential="gdp")
    with pytest.raises(DataError, match="no series"):
        cyclically_adjusted_balance(data, revenue="revenue", expenditure="spending", gap="output_gap")
