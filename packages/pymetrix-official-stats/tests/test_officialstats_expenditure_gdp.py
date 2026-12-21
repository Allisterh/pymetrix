"""The expenditure side of GDP, quarter by quarter: each component disaggregated from its own indicator, then
reconciled with an independent quarterly GDP at current prices, using each fit's covariance (sequential multivariate
disaggregation); then chain-linked, where the identity no longer holds and is refused.

Data: the package's simulated QNA example (annual expenditure components 2015 to 2024, quarterly indicators and
deflators). The quarterly GDP control stands in for a production-side estimate: annual GDP spread over the quarters
by Denton on a production proxy."""

from __future__ import annotations

import numpy as np
import pytest

import pymetrix_official_stats  # noqa: F401 - registers the example datasets
from pymetrix import Constraints, Dataset, TemporalDisaggregation, reconcile, with_chain_linked
from pymetrix.errors import SpecificationError

INDICATORS = {"consumption": "retail_sales", "government": "public_employment", "investment": "construction",
              "exports": "customs_exports", "imports": "customs_imports"}
DEFLATORS = {"consumption": "cpi", "government": "government_prices", "investment": "capital_prices",
             "exports": "export_prices", "minus_imports": "import_prices"}
IDENTITY = "gdp = consumption + government + investment + exports - imports"


@pytest.fixture(scope="module")
def expenditure():
    annual, quarterly = Dataset.example("qna_annual_example"), Dataset.example("qna_quarterly_example")
    # rho fixed: with ten years, maximum likelihood puts it at 0 for some components (a known Chow-Lin weakness)
    fits = {c: TemporalDisaggregation(f"{c} ~ {i}", rho=0.75).fit(annual, quarterly) for c, i in INDICATORS.items()}
    a = annual.frame
    with_gdp = annual.with_series(gdp=a.consumption + a.government + a.investment + a.exports - a.imports)
    proxy = quarterly.with_series(production=quarterly["retail_sales"] + quarterly["construction"])
    control = TemporalDisaggregation("gdp ~ 0 + production", method="denton").fit(with_gdp, proxy).series.loc[:"2024Q4"]
    q = quarterly.with_series(**{c: f.series for c, f in fits.items()}, gdp=control.reindex(quarterly.frame.index))
    return annual, q, fits


def test_components_reconciled_to_gdp_at_current_prices_keep_their_annual_values(expenditure):
    annual, q, fits = expenditure
    c = Constraints.from_identities(q, IDENTITY)
    before = c.report(q)
    assert before.rows[0][3] > 5  # the components estimated one by one miss GDP by up to about 10 a quarter
    rec = reconcile(q, constraints=c, fixed="gdp", covariance=fits)
    assert rec.check < 1e-9 * q["gdp"].max()
    for name in INDICATORS:  # not imposed again: the fits' covariances leave the annual values where they are
        sums = rec.series[name].groupby(rec.series.index.year).sum()
        assert np.allclose(sums.to_numpy(), annual[name].loc[:"2024"].to_numpy(), rtol=1e-10)
    pct = (rec.adjustments[list(INDICATORS)].abs() / rec.preliminary[list(INDICATORS)].abs()).max()
    assert pct.max() < 0.03  # each component moves by under 3% in any quarter
    # the components with the most uncertain quarters take most of the gaps
    sd = {k: float(np.sqrt(np.diag(f.covariance().to_numpy())).mean()) for k, f in fits.items()}
    moved = rec.adjustments[list(INDICATORS)].abs().mean()
    assert moved.idxmax() == max(sd, key=sd.get)
    paths = rec.draws(200, seed=1)
    assert paths.check() < 1e-9 * q["gdp"].max()


def test_chain_linked_volumes_do_not_add_up_and_are_refused(expenditure):
    _, q, fits = expenditure
    rec = reconcile(q, constraints=Constraints.from_identities(q, IDENTITY), fixed="gdp", covariance=fits)
    cp = q.with_series(**{k: rec.series[k] for k in INDICATORS}, minus_imports=-rec.series["imports"])
    cp = cp.select(span=("2015Q1", "2024Q4"))
    cv = with_chain_linked(cp, "gdp_cv", values=list(DEFLATORS), prices=list(DEFLATORS.values()), components=True)
    parts = " + ".join(f"gdp_cv_{k}" for k in DEFLATORS)
    discrepancy = cv["gdp_cv_discrepancy"].dropna()
    assert discrepancy.abs().max() > 0.05  # chain-linked components miss the chain-linked total
    with pytest.raises(SpecificationError, match="chain-linked volumes"):
        Constraints.from_identities(cv, f"gdp_cv = {parts}")
    with pytest.raises(SpecificationError, match="chain-linked volumes"):
        reconcile(cv, [f"gdp_cv_{k}" for k in DEFLATORS], "gdp_cv")
