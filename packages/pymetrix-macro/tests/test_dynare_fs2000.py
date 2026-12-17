"""Dynare's fs2000 example estimated by pymetrix, against Dynare's own output.

The reference (tests/fixtures/dynare-fs2000.json) comes from Dynare itself, run by the dynare-reference workflow
(.github/workflows/dynare-reference.yml): numbers only. The model and data files are Dynare's (GPL), so they are not
kept here, and the tests download nothing: scripts/fetch_dynare_examples.py fetches them once, at the reference's
Dynare version, into ~/.pymetrix/dynare/<tag> or the folder PYMETRIX_DYNARE_EXAMPLES names (CI keeps that folder in
its cache), and the tests are skipped without them. The posterior mode, the log posterior there, standard errors and the Laplace
marginal density are checked on every run; the Metropolis-Hastings comparison (several minutes) only when
PYMETRIX_SLOW=1."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from pymetrix import read_mod
from pymetrix_macro.bayes import ess, mcse

CORE_TESTS = Path(__file__).resolve().parents[3] / "tests"  # the core tests' fixtures and helpers

REFERENCE = json.loads((CORE_TESTS / "fixtures" / "dynare-fs2000.json").read_text(encoding="utf-8"))
FILES = ("fs2000.mod", "fs2000_data.m")


def _folder() -> Path:
    """Where scripts/fetch_dynare_examples.py put the files: PYMETRIX_DYNARE_EXAMPLES, else its default folder."""
    named = os.environ.get("PYMETRIX_DYNARE_EXAMPLES")
    return Path(named) if named else Path.home() / ".pymetrix" / "dynare" / REFERENCE["source"]["tag"]


@pytest.fixture(scope="module")
def fs2000():
    folder = _folder()
    missing = [name for name in FILES if not (folder / name).exists()]
    if missing:
        pytest.skip(f"Dynare's fs2000 files are not in {folder} ({', '.join(missing)}): "
                    "run python scripts/fetch_dynare_examples.py")
    dyn = read_mod(folder / "fs2000.mod")
    return dyn, dyn.estimate()


def _reference(field: str, names: tuple[str, ...]) -> np.ndarray:
    return np.array([REFERENCE[field][n] for n in names], dtype=float)


def test_the_file_is_read_as_dynare_reads_it(fs2000):
    dyn, _ = fs2000
    assert dyn.loglinear and dyn.varobs == ("gp_obs", "gy_obs")
    assert set(dyn.estimated) == set(REFERENCE["posterior_mode"])
    assert len(dyn.data().frame) == REFERENCE["nobs"]


def test_the_posterior_mode_matches_dynares(fs2000):
    _, fit = fs2000
    names = fit.params.names
    assert fit.stats["logpost"] == pytest.approx(REFERENCE["log_posterior_at_mode"], abs=1e-3)
    mode, se = _reference("posterior_mode", names), _reference("posterior_std_at_mode", names)
    assert np.all(np.abs(fit.params.values - mode) < 0.05 * se), dict(zip(names, (fit.params.values - mode) / se))
    assert np.allclose(fit.params.se, se, rtol=0.1), dict(zip(names, fit.params.se / se))


def test_the_laplace_marginal_density_matches_dynares(fs2000):
    _, fit = fs2000
    assert fit.laplace() == pytest.approx(REFERENCE["marginal_density"]["laplace"], abs=0.05)


@pytest.mark.slow  # several minutes
def test_the_posterior_by_metropolis_hastings_matches_dynares(fs2000):
    _, fit = fs2000
    kept = int(REFERENCE["mh_replic"] * (1 - REFERENCE["mh_drop"]))
    post = fit.mcmc(draws=kept, chains=int(REFERENCE["mh_nblocks"]), seed=1)
    names = post.names
    sd, mean = _reference("posterior_std", names), _reference("posterior_mean", names)
    # Both sides are Monte Carlo estimates from chains of the same length and tuning, so each carries about the same
    # error: the gap is allowed four times its standard error (sqrt(2) times this side's). Measured over four seeds:
    # Monte Carlo errors of 0.04-0.06 posterior standard deviations, so limits of about 0.25; the largest gap 0.15
    # (del, the depreciation rate near its bound of 0, whose right tail is also where the standard deviations differ most)
    gaps, limits, ratios, std_limits = {}, {}, {}, {}
    for i, n in enumerate(names):
        chains = post.draws[:, :, i]
        x = chains.ravel()
        gaps[n], limits[n] = abs(x.mean() - mean[i]), 4 * np.sqrt(2) * mcse(chains)
        kurtosis = np.mean((x - x.mean()) ** 4) / x.var() ** 2  # the standard deviation's relative error: sqrt((k - 1) / 4 ess)
        ratios[n], std_limits[n] = x.std() / sd[i], 4 * np.sqrt(2) * np.sqrt((kurtosis - 1) / (4 * ess(chains)))
    assert all(gaps[n] < limits[n] for n in names), {n: gaps[n] / limits[n] for n in names}
    assert all(abs(ratios[n] - 1) < std_limits[n] for n in names), {n: (ratios[n], std_limits[n]) for n in names}
    assert post.marginal_likelihood() == pytest.approx(REFERENCE["marginal_density"]["modified_harmonic_mean"], abs=0.3)
