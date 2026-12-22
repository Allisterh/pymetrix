"""The brief's section 14 Monte Carlo: its bookkeeping (a short run), and the comparison itself (slow)."""

from __future__ import annotations

import numpy as np
import pytest
from pymetrix.errors import SpecificationError

from pymetrix_mixedfreq import recovery_experiment
from pymetrix_mixedfreq.experiment import METHODS, simulate


def test_short_run_bookkeeping() -> None:
    r = recovery_experiment(replications=3, years=20, seed=1)
    t = r.table()
    assert set(t["method"]) == set(METHODS) and set(t["parameter"]) == {"rho", "beta"}
    assert (t["replications"] + t["failures"] == 3).all()
    assert t.loc[t["method"] == "annual", "coverage 95%"].isna().all()  # no standard errors for the annual mapping
    again = recovery_experiment(replications=3, years=20, seed=1)
    assert np.allclose(r.estimates["estimate"], again.estimates["estimate"])
    assert "Monte Carlo standard errors" in str(r.summary())


def test_simulated_history_adds_up() -> None:
    h = simulate(np.random.default_rng(0), 10, 0.6, 0.5, 0.8, 1.0, 0.5, 0.5)
    assert np.allclose(h["y"].reshape(10, 4).sum(1), h["Y"])
    assert np.isnan(h["z"][:20]).all() and np.isfinite(h["z"][20:]).all()


def test_refusals() -> None:
    with pytest.raises(SpecificationError, match="methods"):
        recovery_experiment(replications=2, methods=("ols",))
    with pytest.raises(SpecificationError, match="replications"):
        recovery_experiment(replications=1)


@pytest.mark.slow  # 40 replications of two methods: about a minute
def test_direct_likelihood_beats_interpolation() -> None:
    """The brief's comparison, smaller: interpolating first biases beta up and under-covers; the joint likelihood
    (with the indicator) is close to unbiased with near-nominal coverage (the 200-replication run is in the guide)."""
    r = recovery_experiment(replications=40, years=30, methods=("interpolate", "joint"), seed=20261220).table()
    row = lambda m, p: r[(r["method"] == m) & (r["parameter"] == p)].iloc[0]  # noqa: E731
    assert row("interpolate", "beta")["bias"] > 0.05
    assert row("interpolate", "beta")["coverage 95%"] < 0.7
    assert abs(row("joint", "beta")["bias"]) < 0.08 and abs(row("joint", "rho")["bias"]) < 0.08
    assert row("joint", "beta")["coverage 95%"] > 0.8 and row("joint", "rho")["coverage 95%"] > 0.8
    assert row("joint", "rho")["rmse"] < row("interpolate", "rho")["rmse"]


def test_example_data_and_provenance() -> None:
    from pymetrix_mixedfreq import example_data

    annual, quarterly = example_data(years=10)
    assert list(annual.variables) == ["cons"] and set(quarterly.variables) == {"income", "remit", "retail"}
    again, _ = example_data(years=10)
    assert np.allclose(annual.frame.to_numpy(), again.frame.to_numpy())
    r = recovery_experiment(replications=2, years=12, methods=("annual",), seed=4)
    assert r.provenance.seed == 4 and r.provenance.method["plugin"] == "pymetrix-mixedfreq"
