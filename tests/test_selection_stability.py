"""Bootstrap selection stability of the lasso and the elastic net (pymetrix.selection_stability), against R's glmnet."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from pymetrix import Bootstrap, Dataset, ElasticNet, Equation, Lasso, selection_stability  # noqa: E402
from pymetrix.errors import SpecificationError  # noqa: E402

REF = json.loads((Path(__file__).parent / "fixtures" / "reference" / "glmnet_selection.json").read_text(encoding="utf-8"))
FREE = ["kidslt6", "kidsge6", "huseduc", "husage", "huswage", "motheduc", "fatheduc", "unem", "city", "exper", "expersq"]
CONTROLS = ["age", "educ"]
FORMULA = "hours ~ " + " + ".join(CONTROLS + FREE)
SEED, DRAWS, FOLDS = 3, 40, 10


def write_glmnet_inputs(folder: Path, l1: float) -> None:
    """The design, and each draw's rows, fold labels and penalty grid (1-based, for R), as selection_stability makes them
    (tests/fixtures/reference/glmnet_selection.R reads them)."""
    from pymetrix._random import generator as make_rng
    from pymetrix.estimation.design import linear_design
    from pymetrix.selection_stability import _grid, _residualize, _standard

    d = linear_design(Equation(FORMULA), Dataset.example("mroz"), None, None, None, "drop")
    names = list(d.names)
    W = d.X[:, [names.index(c) for c in ["const"] + CONTROLS]]
    X = d.X[:, [names.index(c) for c in FREE]]
    y, n = d.y, len(d.y)
    pd.DataFrame(np.column_stack([y, W[:, 1:], X]), columns=["y"] + CONTROLS + FREE).to_csv(folder / "design.csv", index=False)

    def grid(rows: np.ndarray) -> np.ndarray:
        yr, Zr = _residualize(W[rows], y[rows], X[rows] / _standard(X[rows]))
        return _grid(Zr, yr, l1)

    out = [("full", np.arange(n), make_rng(SEED).permutation(np.arange(n) % FOLDS), grid(np.arange(n)))]
    rng = make_rng(SEED)
    for k in range(DRAWS):
        rows = rng.integers(0, n, n)
        folds = make_rng(int(rng.integers(0, 2**31 - 1))).permutation(np.arange(n) % FOLDS)
        out.append((str(k + 1), rows, folds, grid(rows)))
    pd.DataFrame({k: r + 1 for k, r, _, _ in out}).to_csv(folder / "rows.csv", index=False)
    pd.DataFrame({k: f + 1 for k, _, f, _ in out}).to_csv(folder / "folds.csv", index=False)
    pd.DataFrame({k: g for k, _, _, g in out}).to_csv(folder / "grids.csv", index=False)


@pytest.fixture(scope="module")
def mroz() -> Dataset:
    return Dataset.example("mroz")


def _check(st, ref: dict) -> None:
    assert st.names == tuple(FREE) and st.controls == tuple(CONTROLS) and st.draws == DRAWS
    for name in FREE:
        assert st.frequency[name] == pytest.approx(ref["frequency"][name], abs=1e-12)
        assert st.frame.at[name, "mean"] == pytest.approx(ref["mean"][name], rel=1e-5, abs=1e-6)
        assert st.frame.at[name, "full sample"] == pytest.approx(ref["full"][name], rel=1e-5, abs=1e-6)
    np.testing.assert_allclose(st.adj_r2, ref["adj_r2"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(st.penalty, ref["penalty"], rtol=1e-10)
    assert st.full_adj_r2 == pytest.approx(ref["full_adj_r2"], abs=1e-10)
    assert st.full_penalty == pytest.approx(ref["full_penalty"], rel=1e-10)


@pytest.mark.reference("selection_stability", ref="R glmnet 5.2 cv.glmnet on the same draws, folds and penalties; lm() after",
                       what="selection frequencies, coefficients, penalties chosen and post-lasso adjusted R-squared (lasso; elastic net "
                            "0.99 with the outcome scaled as glmnet)", tol="1e-5 (coefficients), 1e-10 (adjusted R-squared)")
@pytest.mark.parametrize("case", ["lasso", "elastic_net"])
def test_matches_glmnet_on_the_same_draws(mroz, case):
    method = Lasso() if case == "lasso" else ElasticNet(l1_ratio=0.99)
    st = selection_stability(Equation(FORMULA), mroz, method=method, controls=CONTROLS, draws=DRAWS, folds=FOLDS, seed=SEED,
                             scale_outcome=case == "elastic_net")
    _check(st, REF[case])
    assert 0 < st.frequency.min() < 1  # the selection does vary over the draws


def test_seeded_reproducible_and_the_same_with_workers(mroz):
    eq = Equation(FORMULA)
    a = selection_stability(eq, mroz, method=Lasso(), controls=CONTROLS, draws=12, folds=5, seed=11)
    b = selection_stability(eq, mroz, method=Lasso(), controls=CONTROLS, draws=12, folds=5, seed=11, workers=2)
    np.testing.assert_allclose(a.coefficients, b.coefficients, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(a.adj_r2, b.adj_r2, rtol=0, atol=1e-12)
    assert a.provenance.seed == 11 and a.bootstrap.seed == 11 and a.bootstrap.succeeded == 12
    assert a.provenance.method["stability"]["controls"] == CONTROLS
    c = selection_stability(eq, mroz, method=Lasso(), controls=CONTROLS, draws=12, folds=5, seed=12)
    assert not np.array_equal(a.coefficients, c.coefficients)
    assert (a.selected == (a.coefficients != 0)).all() and a.draws_frame().shape == (12, 3 + len(FREE))


def test_a_lasso_fit_blocks_and_time_series_folds():
    data = Dataset.example("sample_macro")
    fit = Equation("dlog(c) ~ dlog(y) + dlog(i) + dlog(g) + dlog(c)[-1] + dlog(y)[-1]").fit(data, method=Lasso())
    st = selection_stability(fit, draws=10, folds=5, cv="time_series", rule="1se", bootstrap=Bootstrap("pairs", block_length=8),
                             seed=2)
    assert st.cv == "time_series" and st.rule == "1se" and st.nobs == len(fit.resid)
    assert st.bootstrap.block_length == 8 and "moving blocks of 8" in st.bootstrap.procedure
    stationary = selection_stability(fit, draws=10, folds=5, bootstrap=Bootstrap("pairs", block_length=8, block_type="stationary"), seed=2)
    assert "stationary blocks" in stationary.bootstrap.procedure
    assert set(st.frame.columns) >= {"frequency", "mean", "sd", "5%", "median", "95%", "mean when kept", "full sample"}
    assert np.all((st.adj_r2 > -1) & (st.adj_r2 < 1))


def test_refusals(mroz):
    eq = Equation(FORMULA)
    with pytest.raises(SpecificationError, match="a lasso or an elastic net"):
        selection_stability(Equation("c ~ y").fit(Dataset.example("sample_macro")))
    with pytest.raises(SpecificationError, match="not a regressor"):
        selection_stability(eq, mroz, controls=["rainfall"])
    with pytest.raises(SpecificationError, match="rows of the data"):
        selection_stability(eq, mroz, bootstrap="wild")
    with pytest.raises(SpecificationError, match="data"):
        selection_stability(eq)


def test_the_dialog_records_a_call_and_replays(tmp_path):
    from pymetrix.commands import FitEquation, LassoStability, LoadExample, Session
    from pymetrix.testing import check_project

    session = Session()
    session.run(LoadExample("sample_macro"))
    session.run(FitEquation("dlog(c) ~ dlog(y) + dlog(i) + dlog(g) + dlog(c)[-1]", method="Lasso", name="lasso"))
    session.run(FitEquation("dlog(c) ~ dlog(y)", name="ols"))
    assert LassoStability("ols").validate(session) == ["ols is not estimated by Lasso or Elastic net"]
    command = LassoStability("lasso", controls="dlog(y)", draws=8, folds=5, block_length=6, seed=4)
    assert command.validate(session) == []
    result = session.run(command)
    assert session.history[-1].code == ("stability = selection_stability(lasso, controls=('dlog(y)',), draws=8, folds=5, "
                                        "bootstrap=Bootstrap('pairs', block_length=6), seed=4)")
    assert result.controls == ("dlog(y)",) and result.draws == 8
    check_project(session, LassoStability("lasso", draws=6, folds=4, name="again"), tmp_path)
