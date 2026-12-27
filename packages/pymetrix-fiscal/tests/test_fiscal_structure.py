"""A debt structure in the deterministic DSA (``DSA(..., structure=DebtStructure(...))``): ``project``, ``stress``,
``scenario`` and ``simulate`` through maturity buckets with repricing dates, against cases worked by hand and against
the identity with split rates. Synthetic data only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Paths
from pymetrix.errors import DataError, SpecificationError
from pymetrix_fiscal import (DSA, Assumptions, Custom, DebtBucket, DebtProfile, DebtStructure, HistoricalScenario, Shock,
                             StressTests, layout)


def _dsa(history: dict, projection: dict, **kw) -> DSA:
    return DSA(DebtProfile(layout.to_annual(pd.DataFrame(history))), Assumptions(layout.to_annual(pd.DataFrame(projection))),
               **kw)


FLAT = {"year": [2026, 2027, 2028], "growth": [0.0] * 3, "inflation": [0.0] * 3, "interest": [0.0] * 3,
        "primary_balance": [0.0] * 3}
BOND = DebtStructure((DebtBucket("bond", 100.0, rate=3.0, matures=2035, reprices=["2027"]),), market_rates={"local": 6.0})


@pytest.mark.reference("pymetrix_fiscal.DSA", ref="hand formula", what="project with a debt structure: repricing",
                       tol="1e-12")
def test_project_with_a_repricing_date():
    """The bond at 3 per cent repricing in 2027 to 6, from 50 with no growth: debt 51.5, 54.59, 57.8654; the
    effective rate 3, 3.09/51.5, 6; needs 1.5, 4.59, 7.8654 with the maturing new debt as amortisation; the
    identity's residual zero in both decompositions; the assumptions' interest rate set aside, with a note."""
    path = _dsa({"year": [2025], "debt": [50.0]}, FLAT, structure=BOND).project()
    np.testing.assert_allclose(path.debt, [51.5, 54.59, 57.8654], rtol=0, atol=1e-12)
    np.testing.assert_allclose(path.frame["interest"], [3.0, 309 / 51.5, 6.0], atol=1e-12)
    np.testing.assert_allclose(path.gfn, [1.5, 4.59, 7.8654], atol=1e-12)
    np.testing.assert_allclose(path.financing["amortisation"], [0.0, 1.5, 4.59], atol=1e-12)
    np.testing.assert_allclose(path.financing["short_term"], 0.0, atol=0)
    for style in ("srdsf", "mac2013"):
        np.testing.assert_allclose(path.decomposition(style)["residual"], 0.0, atol=1e-12)
    assert path.not_supplied == ()  # amortisation comes from the buckets
    st = path.structure
    np.testing.assert_allclose(st["bond"] + st["new debt, local"] + st["new debt, foreign"], path.debt, atol=1e-12)
    np.testing.assert_allclose(st["interest paid"], [1.5, 3.09, 3.2754], atol=1e-12)
    assert any("debt structure" in n and "interest" in n and "set aside" in n for n in path.provenance.resolved["defaults_used"])
    assert path.provenance.spec["structure"]["buckets"][0]["reprices"] == ["2027"]
    np.testing.assert_allclose(path.assumptions["market_rate_local"], 6.0)


def test_project_without_a_structure_is_unchanged():
    """No structure: the same path as before, no structure frame, no structure in the provenance."""
    dsa = _dsa({"year": [2025], "debt": [50.0]}, {**FLAT, "interest": [5.0] * 3})
    path = dsa.project()
    assert path.structure is None and "structure" not in path.provenance.spec
    np.testing.assert_allclose(path.debt, [52.5, 55.125, 57.88125], atol=1e-12)


def test_constant_rates_give_the_plain_projection():
    """Every bucket and new debt at the assumptions' constant 5 per cent: the plain projection, its gross financing
    needs aside (the buckets give the amortisation, which the plain one leaves out)."""
    years = list(range(2026, 2034))
    rng = np.random.default_rng(7)
    proj = {"year": years, "growth": list(rng.uniform(0, 4, 8)), "inflation": list(rng.uniform(1, 5, 8)),
            "interest": [5.0] * 8, "primary_balance": list(rng.uniform(-3, 2, 8))}
    s = DebtStructure((DebtBucket("a", 30.0, rate=5.0, matures=2027), DebtBucket("b", 50.0, rate=5.0, reprices="annual"),
                       DebtBucket("c", 20.0, rate=5.0, matures=2031, reprices=["2029"])),
                      market_rates={"local": 5.0}, new_maturity=3)
    plain = _dsa({"year": [2025], "debt": [60.0]}, proj).project()
    with_s = _dsa({"year": [2025], "debt": [60.0]}, proj, structure=s).project()
    np.testing.assert_allclose(with_s.debt, plain.debt, rtol=0, atol=1e-12)
    np.testing.assert_allclose(with_s.frame["interest"], 5.0, atol=1e-12)
    for style in ("srdsf", "mac2013"):
        np.testing.assert_allclose(with_s.decomposition(style).drop(columns="residual"),
                                   plain.decomposition(style).drop(columns="residual"), atol=1e-12)


@pytest.mark.reference("pymetrix_fiscal.DSA", ref="DSA.project with split rates (DDT equation (3))",
                       what="decomposition with a foreign-currency bucket", tol="1e-12")
def test_foreign_bucket_decomposes_as_split_rates():
    """60 of 50 in foreign currency at 2 per cent, 40 local at 4, a 30 per cent depreciation: debt 60.58, the 2013
    decomposition's exchange-rate term 9 + 0.6 x 0.02 x 0.3 x 50 = 9.18 and real interest 1.4, both as the identity
    with split rates (4 and 2 per cent, the foreign share the buckets give) has them."""
    hist = {"year": [2025], "debt": [50.0], "fx_share": [60.0], "exchange_rate": [100.0]}
    proj = {"year": [2026], "growth": [0.0], "inflation": [0.0], "primary_balance": [0.0], "exchange_rate": [130.0]}
    s = DebtStructure((DebtBucket("usd", 60.0, "foreign", rate=2.0), DebtBucket("lcl", 40.0, rate=4.0)),
                      market_rates={"local": 4.0, "foreign": 2.0}, new_foreign_share=0.0)
    path = _dsa(hist, {**proj, "interest": [0.0]}, structure=s).project()
    assert path.debt.iloc[0] == pytest.approx(60.58, abs=1e-12)
    mac = path.decomposition("mac2013").iloc[0]
    assert mac["exchange_rate"] == pytest.approx(9.18, abs=1e-12)
    assert mac["real_interest"] == pytest.approx(1.4, abs=1e-12)
    split = _dsa(hist, {**proj, "interest_domestic": [4.0], "interest_foreign": [2.0], "fx_share": [100 * 39 / 60.58]}).project()
    np.testing.assert_allclose(path.debt, split.debt, atol=1e-12)
    for style in ("srdsf", "mac2013"):
        np.testing.assert_allclose(path.decomposition(style), split.decomposition(style), atol=1e-12)


# stress ------------------------------------------------------------------------------------------------------------------


def _history(**extra) -> dict:
    """Ten years of history from a fictional country: debt, growth, inflation and an effective rate that moves."""
    years = list(range(2016, 2026))
    rate = [4.0, 4.5, 5.0, 3.5, 4.0, 6.0, 5.5, 4.0, 4.5, 5.0]
    return {"year": years, "debt": [50.0] * 10, "growth": [2.0] * 10, "inflation": [2.0] * 10, "interest": rate,
            "primary_balance": [0.0] * 10, **extra}


@pytest.mark.reference("pymetrix_fiscal.DSA", ref="hand formula", what="interest-rate stress on new and repriced debt only",
                       tol="1e-12")
def test_interest_shock_moves_market_rates_only():
    """With a structure an interest-rate shock moves the market rate, so only new and repriced debt pay it: a point on
    the market rate in 2026 leaves 2026 at 51.5 (the bond pays its coupon) and adds 0.01 x 1.5 to 2027's interest
    (the new debt issued at 7), 53.105 against 53.09; floating debt pays it at once, 50 x 0.01 more in 2026."""
    held = DebtStructure((DebtBucket("bond", 100.0, rate=3.0, matures=2035),), market_rates={"local": 6.0})
    dsa = _dsa(_history(), FLAT, structure=held)
    tests = StressTests((Shock("Interest +1", "interest", 1.0, "points", (1, 1)),))
    out = dsa.stress(tests)
    np.testing.assert_allclose(out.paths["baseline"].debt.iloc[:2], [51.5, 53.09], atol=1e-12)
    np.testing.assert_allclose(out.paths["Interest +1"].debt.iloc[:2], [51.5, 53.105], atol=1e-12)
    np.testing.assert_allclose(out.paths["Interest +1"].assumptions["market_rate_local"], [7.0, 6.0, 6.0])
    floating = DebtStructure((DebtBucket("loan", 100.0, reprices="annual"),), market_rates={"local": 6.0})
    shocked = _dsa(_history(), FLAT, structure=floating).stress(tests).paths["Interest +1"]
    assert shocked.debt.iloc[0] == pytest.approx(53.5, abs=1e-12)


def test_shock_in_standard_deviations_uses_the_effective_rates_history():
    """The market rate has no history of its own: a shock in standard deviations uses the effective rate's (sample sd
    over the window), and the historical scenario its mean."""
    rate = np.array(_history()["interest"])
    proj = {"year": [2026, 2027, 2028], "growth": [2.0] * 3, "inflation": [2.0] * 3, "primary_balance": [0.0] * 3}
    s = DebtStructure((DebtBucket("loan", 100.0, reprices="annual"),), market_rates={"local": 5.0})
    dsa = _dsa(_history(), proj, structure=s)
    out = dsa.stress(StressTests((Shock("Interest", "interest", 2.0, "sd", (2, 3)), HistoricalScenario())))
    sd = float(np.std(rate, ddof=1))
    np.testing.assert_allclose(out.paths["Interest"].assumptions["market_rate_local"], [5.0, 5.0 + 2 * sd, 5.0 + 2 * sd],
                               atol=1e-12)
    np.testing.assert_allclose(out.paths["Historical"].assumptions["market_rate_local"].iloc[1:], rate.mean(), atol=1e-12)
    for path in out.paths.values():
        np.testing.assert_allclose(path.decomposition("srdsf")["residual"], 0.0, atol=1e-12)


def test_ddt_stress_tests_with_a_structure_on_the_example_country():
    """The Debt Dynamics Tool's tests on the example country with its debt in two buckets: every path's identity
    holds (zero residual), the stocks add up to the debt, and the interest shock raises debt by the end."""
    f = layout.example_file()
    profile = DebtProfile.read(f)
    fx = float(profile.frame["fx_share"].iloc[-1])
    s = DebtStructure((DebtBucket("external", fx, "foreign", rate=3.0, matures=2029),
                       DebtBucket("domestic", 100 - fx, rate=7.0, reprices=["2027", "2030"])),
                      market_rates={"local": 7.5, "foreign": 4.0}, new_maturity=3)
    dsa = DSA(profile, Assumptions.read(f), structure=s)
    out = dsa.stress(StressTests.ddt2021())
    for name, path in out.paths.items():
        np.testing.assert_allclose(path.decomposition("mac2013")["residual"], 0.0, atol=1e-10, err_msg=name)
        stocks = path.structure.drop(columns=["issued", "interest paid", "amortisation", "effective_interest", "fx_share"])
        np.testing.assert_allclose(stocks.sum(axis=1), path.debt, atol=1e-10, err_msg=name)
    assert out.paths["Interest rate shock"].debt.iloc[-1] > out.paths["baseline"].debt.iloc[-1]


def test_custom_scenarios_and_scenario_keep_the_structure():
    """A custom scenario sets the market rate; one that sets what the buckets give is refused; ``scenario`` keeps the
    structure."""
    dsa = _dsa(_history(), FLAT, structure=BOND)
    out = dsa.stress(StressTests((Custom("Rates up", values={"market_rate_local": {"2027": 9.0}}),)))
    # 2027: the bond reprices at 9: 50 x 0.09 + 1.5 x 0.06
    assert out.paths["Rates up"].debt.iloc[1] == pytest.approx(51.5 + 4.5 + 0.09, abs=1e-12)
    with pytest.raises(SpecificationError, match="come from the"):
        dsa.stress(StressTests((Custom("Share", values={"fx_share": {"2027": 10.0}}),)))
    with pytest.raises(SpecificationError, match="debt structure"):
        _dsa(_history(), FLAT).stress(StressTests((Custom("M", values={"market_rate_local": {"2027": 9.0}}),)))
    alt = dsa.scenario("Tighter", primary_balance=1.0)
    np.testing.assert_allclose(alt.debt.iloc[0], 50.5, atol=1e-12)
    assert alt.structure is not None


def test_simulate_uses_the_dsa_structure():
    """``simulate`` takes the DSA's structure by default: draws equal to the assumptions give ``project``."""
    dsa = _dsa({"year": [2025], "debt": [50.0]}, FLAT, structure=BOND)
    paths = Paths.from_draws({"pb": np.zeros((2, 3))}, pd.PeriodIndex(["2026", "2027", "2028"], freq="Y"))
    sim = dsa.simulate(paths, mapping={"primary_balance": "pb"})
    np.testing.assert_allclose(sim.debt, np.tile(dsa.project().debt.to_numpy(), (2, 1)), atol=1e-12)
    np.testing.assert_allclose(sim.baseline["debt"], dsa.project().debt.to_numpy(), atol=1e-12)
    np.testing.assert_allclose(sim.structure["stocks"]["bond"][0], dsa.project().structure["bond"], atol=1e-12)


def test_structure_refused():
    with pytest.raises(SpecificationError, match="DebtStructure"):
        _dsa({"year": [2025], "debt": [50.0]}, FLAT, structure=[1, 2])
    with pytest.raises(DataError, match="fx_share"):
        _dsa({"year": [2025], "debt": [50.0], "fx_share": [30.0]}, FLAT, structure=BOND)
    with pytest.raises(TypeError):
        DSA(DebtProfile(layout.to_annual(pd.DataFrame({"year": [2025], "debt": [50.0]}))), None, None, "srdsf",
            "average", "baseline", BOND)  # keyword only
    # the history alone still decomposes
    assert len(DSA(DebtProfile(layout.to_annual(pd.DataFrame(_history()))), structure=BOND).decompose().debt) == 9  # the changes
