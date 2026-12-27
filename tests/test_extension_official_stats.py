"""Extension API 1.14: what the official-statistics plugin needs from core (docs/design/official-statistics.md,
section 3.5, items 6 to 10), under public names in ``pymetrix.extension``: large Parquet data, balancing, seasonal
adjustment as a call, and the confidentiality marker."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pymetrix import Dataset


# -- 1. large Parquet data -----------------------------------------------------------------------------------------------


@pytest.fixture
def quotes(tmp_path):
    rng = np.random.default_rng(1)
    n = 2_400
    df = pd.DataFrame({"outlet": np.arange(n) // 24, "month": np.tile(np.arange(24), n // 24),
                       "price": rng.uniform(1, 10, n), "weight": rng.uniform(0, 1, n)})
    path = tmp_path / "quotes.parquet"
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path, row_group_size=240)  # sorted by outlet
    return path, df


def test_the_parquet_names_are_the_io_modules_own(quotes):
    from pymetrix import extension as ext
    from pymetrix.io import selection

    assert ext.scan_parquet is selection.scan and ext.parquet_fingerprint is selection.fingerprint
    assert ext.ParquetScan is selection.ParquetScan and ext.ColumnSummary is selection.ColumnSummary
    assert ext.read_selected is selection.read_part
    for name in ("read_selected", "scan_parquet", "parquet_fingerprint", "ParquetScan", "ColumnSummary"):
        assert name in ext.__all__
    assert "pymetrix.io" not in ext.STABLE and "pymetrix.io.selection" not in ext.STABLE  # exposed, not made stable


def test_read_selected_reads_part_and_records_the_read(quotes):
    from pymetrix.extension import parquet_fingerprint, read_selected, scan_parquet

    path, df = quotes
    s = scan_parquet(path)
    assert s.rows == len(df) and s.row_groups == 10 and s.table().loc["outlet", "max"] == df.outlet.max()
    got = read_selected(path, columns=["price"], where="outlet < 20 and price > 5", entity=["outlet", "month"])
    expected = df[(df.outlet < 20) & (df.price > 5)]
    assert list(got.names) == ["price"] and len(got.frame) == len(expected)
    assert np.allclose(np.sort(got.frame["price"].to_numpy()), np.sort(expected.price.to_numpy()))
    load = got.meta.extra["loads"][-1]
    assert load["source"] == str(path) and load["selection"]["row_groups_read"] == 2  # outlets 0 to 19: two of ten
    assert "_selection" not in got.meta.extra  # moved into the load, as Dataset.read moves it
    assert got.meta.vintage["policy"] == "file" and got.meta.vintage["fingerprint"] == parquet_fingerprint(path)


# -- 2. balancing --------------------------------------------------------------------------------------------------------


def _kkt(A, G, g, p):
    """The reference: the Lagrangian's stationarity conditions, A (y - p) + G' lam = 0 and G y = g, solved as one
    linear system (G of full row rank)."""
    n, m = len(p), len(g)
    K = np.block([[A, G.T], [G, np.zeros((m, m))]])
    return np.linalg.solve(K, np.concatenate([A @ p, g]))[:n]


def _totals_matrix(r, c):
    """Row sums, then column sums but the last (it follows from the others and the rows), on a table flattened by rows."""
    rows = [np.kron(np.eye(r)[i], np.ones(c)) for i in range(r)]
    cols = [np.kron(np.ones(r), np.eye(c)[j]) for j in range(c - 1)]
    return np.vstack(rows + cols)


def test_a_two_by_two_table_balanced_by_hand():
    from pymetrix.extension import solve_balancing

    # minimise sum (y_ij - p_ij)^2 subject to row sums (4, 6) and column sums (5, 5). The Lagrangian gives
    # y_ij = p_ij + a_i + b_j; the row conditions 2 a_i + sum(b) = (1, -1) and column conditions sum(a) + 2 b_j = (1, -1)
    # make every adjustment a_i + b_j = (r_i + c_j) / 2 with r, c the rows' and columns' shortfalls: [[1, 0], [0, -1]].
    p = np.array([[1.0, 2.0], [3.0, 4.0]])
    got = solve_balancing("weighted", {"rows": [4, 6], "columns": [5, 5]}, p)
    assert np.allclose(got, [[2.0, 2.0], [3.0, 3.0]], atol=1e-12)
    # least squares with one total is pro rata: y_j = p_j (1 + lam), so y = p * total / sum(p)
    assert np.allclose(solve_balancing("least-squares", [(np.ones((1, 2)), [8.0])], np.array([1.0, 3.0])), [2.0, 6.0])


@pytest.mark.parametrize("criterion", ["weighted", "least-squares"])
def test_a_supply_and_use_shaped_table_against_the_lagrangian(criterion):
    from pymetrix.extension import solve_balancing

    rng = np.random.default_rng(7)
    r, c = 3, 4
    p = rng.uniform(5, 50, (r, c))
    w = rng.uniform(0.5, 2.0, (r, c))
    rows = p.sum(axis=1) * rng.uniform(0.9, 1.1, r)
    cols = p.sum(axis=0) * rng.uniform(0.9, 1.1, c)
    cols *= rows.sum() / cols.sum()  # consistent: both add up to the same grand total
    got = solve_balancing(criterion, {"rows": rows, "columns": cols}, p, weights=w)
    assert np.allclose(got.sum(axis=1), rows) and np.allclose(got.sum(axis=0), cols)
    variance = w if criterion == "weighted" else w * p
    expected = _kkt(np.diag(1 / variance.ravel()), _totals_matrix(r, c), np.concatenate([rows, cols[:-1]]), p.ravel())
    assert np.allclose(got.ravel(), expected, rtol=1e-10, atol=1e-10)
    scaled = (got - p) / variance  # the closed form: each adjustment is its variance times (a_i + b_j)
    assert np.allclose(scaled - scaled[:, :1] - scaled[:1, :] + scaled[0, 0], 0, atol=1e-10)


def test_fixed_cells_matrices_frames_and_contradictions():
    from pymetrix.errors import SpecificationError
    from pymetrix.extension import conversion_matrix, solve_balancing

    p = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], index=["agri", "manu"], columns=["hh", "gov"])
    fixed = np.array([[True, False], [False, False]])
    got = solve_balancing("weighted", {"rows": [4, 6], "columns": [5, 5]}, p, fixed=fixed)
    assert isinstance(got, pd.DataFrame) and list(got.index) == ["agri", "manu"]
    assert got.iloc[0, 0] == 1.0 and np.allclose(got.to_numpy(), [[1, 3], [4, 2]])  # the rest follows
    same = solve_balancing(np.eye(4), {"rows": [4, 6], "columns": [5, 5]}, p.to_numpy())  # the criterion's matrix
    assert np.allclose(same, solve_balancing("weighted", {"rows": [4, 6], "columns": [5, 5]}, p.to_numpy()))
    with pytest.raises(SpecificationError, match="contradict"):
        solve_balancing("weighted", {"rows": [4, 6], "columns": [5, 6]}, p)
    with pytest.raises(SpecificationError, match="positive"):
        solve_balancing("weighted", {"rows": [4, 6]}, p, weights=np.zeros((2, 2)))
    # with the conversion matrix, a benchmark: quarters that sum to their year
    C = conversion_matrix(pd.period_range("2020", "2020", freq="Y"), pd.period_range("2020Q1", "2020Q4", freq="Q"), "sum")
    assert C.tolist() == [[1.0, 1.0, 1.0, 1.0]]
    assert np.allclose(solve_balancing("weighted", [(C, [100.0])], np.array([20.0, 25.0, 25.0, 26.0])), [21.0, 26.0, 26.0, 27.0])


def test_reconcile_is_unchanged_by_the_shared_solver():
    from pymetrix import reconcile
    from pymetrix.reconciliation import _constrained_minimum

    data = Dataset.from_frame(pd.DataFrame({"a": [1.0, 2, 3, 4], "b": [2.0, 2, 2, 2], "t": [4.0, 4, 6, 6]},
                                           index=pd.period_range("2020Q1", periods=4, freq="Q")))
    rec = reconcile(data, ["a", "b"], "t", method="weighted")
    assert np.allclose(rec.series[["a", "b"]].sum(axis=1), [4, 4, 6, 6])
    assert np.allclose(rec.series["a"] - data["a"], [0.5, 0.0, 0.5, 0.0])  # each period's gap split equally
    assert not rec.provenance.confidential
    assert reconcile(data.mark_confidential(), ["a", "b"], "t", method="weighted").provenance.confidential
    y, miss = _constrained_minimum(np.eye(2), np.ones((1, 2)), np.array([3.0]), np.array([1.0, 1.0]))
    assert np.allclose(y, [1.5, 1.5]) and miss < 1e-12


# -- 3. seasonal adjustment as a call ------------------------------------------------------------------------------------


@pytest.fixture
def monthly():
    pytest.importorskip("statsmodels")
    rng = np.random.default_rng(0)
    idx = pd.period_range("2010-01", "2021-12", freq="M", name="time")
    factor = np.tile(1 + 0.1 * np.sin(2 * np.pi * np.arange(12) / 12), len(idx) // 12)
    frame = pd.DataFrame({"sales": 100 * factor * np.exp(rng.normal(0, 0.01, len(idx))),
                          "other": 50 * factor * np.exp(rng.normal(0, 0.01, len(idx)))}, index=idx)
    return Dataset.from_frame(frame)


def test_seasonally_adjust_runs_what_dataset_seasonal_adjust_runs(monthly):
    from pymetrix import STL, Classical
    from pymetrix import seasonal as module
    from pymetrix.extension import (seasonal_apply, seasonal_components, seasonal_method, seasonal_methods,
                                    seasonally_adjust)

    assert seasonal_apply is module.apply and seasonal_components is module.seasonal_components
    assert {"stl", "classical"} <= set(seasonal_methods())
    built = seasonal_method("STL", seasonal=13)
    assert isinstance(built, STL) and built.seasonal == 13 and isinstance(seasonal_method("classical"), Classical)
    by_dataset = monthly.seasonal_adjust("sales", STL(seasonal=13), derived=False)
    notes: dict[str, str] = {}
    sa, factor = seasonally_adjust(monthly["sales"], built, notes)
    assert np.allclose(sa, by_dataset["sales_sa"]) and np.allclose(factor, by_dataset["sales_seasonal"])
    assert sa.index.equals(monthly["sales"].index) and sa.name == "sales_sa"
    assert notes["seasonal_scale"] == "Multiplicative (log)" and "backend" in notes
    assert np.allclose(seasonally_adjust(monthly["sales"], "classical")[0],
                       monthly.seasonal_adjust("sales", Classical(), derived=False)["sales_sa"])
    applied = seasonal_apply(monthly, ["sales", "other"], STL(), derived=False)
    assert {"sales_sa", "other_seasonal"} <= set(applied.names)


def test_a_plugins_method_runs_by_name_and_a_missing_plugin_says_how_to_install(monthly, monkeypatch):
    from dataclasses import dataclass

    from pymetrix import plugins
    from pymetrix.errors import NotFoundError, PluginUnavailable
    from pymetrix.extension import seasonal_method, seasonal_methods, seasonally_adjust

    reg = plugins.registry("seasonal")
    monkeypatch.setattr(reg, "_entries", dict(reg._entries))

    @dataclass(frozen=True)
    class Flat:  # a plugin's method: a seasonal component of zero
        label = "Flat"

        def decompose(self, y, period, label):
            return np.zeros_like(y), False

    plugins.register("seasonal", Flat)
    assert "flat" in seasonal_methods()
    sa, component = seasonally_adjust(monthly["sales"], seasonal_method("Flat"))
    assert np.allclose(sa, monthly["sales"]) and np.allclose(component, 0)
    if reg.find("X13") is None:
        with pytest.raises(PluginUnavailable, match="pip install"):
            seasonal_method("X13")
    with pytest.raises(NotFoundError):
        seasonal_method("no-such-method")


# -- 4. the confidentiality marker ---------------------------------------------------------------------------------------

OUTLETS = [f"Shop_{c}{i}" for c in "ABC" for i in (7, 12)]


@pytest.fixture
def outlets():
    """Price quotes by outlet and month, some missing: the outlets' names must never reach a result's record."""
    rng = np.random.default_rng(4)
    idx = pd.MultiIndex.from_product([OUTLETS, pd.period_range("2024-01", periods=12, freq="M")], names=["outlet", "time"])
    frame = pd.DataFrame({"price": rng.uniform(1, 2, len(idx)), "cost": rng.uniform(0, 1, len(idx))}, index=idx)
    frame.iloc[[3, 15, 40], 0] = np.nan
    return Dataset.from_frame(frame.reset_index(), time="time", entity="outlet")


def _leaks(obj):
    text = repr(obj)
    return [o for o in OUTLETS if o in text]


def test_the_mark_is_off_by_default_and_kept_by_operations_and_files(outlets, tmp_path):
    from pymetrix.metadata import DatasetMeta

    assert DatasetMeta().confidential is False and not outlets.confidential
    secret = outlets.mark_confidential()
    assert secret.confidential and not outlets.confidential and not secret.mark_confidential(confidential=False).confidential
    assert secret.with_series(margin="price - cost").confidential and secret.select(where="price > 1.5").confidential
    secret.write(str(tmp_path / "q.parquet"))
    assert Dataset.read(str(tmp_path / "q.parquet")).confidential
    outlets.write(str(tmp_path / "plain.parquet"))
    assert not Dataset.read(str(tmp_path / "plain.parquet")).confidential


def test_provenance_counts_rows_by_reason_and_names_none(outlets):
    from pymetrix import Equation

    plain = Equation("price ~ cost").fit(outlets).provenance
    secret = Equation("price ~ cost").fit(outlets.mark_confidential()).provenance
    assert not plain.confidential and secret.confidential
    assert (secret.nobs, secret.dropped, secret.sample) == (plain.nobs, plain.dropped, plain.sample) and secret.dropped == 3
    assert secret.dropped_rows["by_reason"] == plain.dropped_rows["by_reason"] == {"missing": 3}
    assert secret.dropped_rows["rows"] == [] and secret.dropped_rows["confidential"] is True
    assert secret.rows is None and secret.presample == ()
    assert secret.data_fingerprint == plain.data_fingerprint and secret.data_fingerprint  # the fingerprint is kept
    assert _leaks(plain) and not _leaks(secret)  # the outlets are in the ordinary record, and not in this one
    from pymetrix.views import provenance_table

    shown = provenance_table(secret)
    assert "rows counted, not named" in repr(shown.rows) and not _leaks(shown.rows)


def test_from_data_and_from_inputs_for_a_plugins_result(outlets):
    from pymetrix.metadata import Provenance

    secret = outlets.mark_confidential()
    used = secret.frame.index[secret.frame["price"].notna().to_numpy()]
    prov = Provenance.from_data({"index": "elementary"}, secret, ["price"], used, {"formula": "jevons"})
    assert prov.confidential and prov.dropped == 3 and prov.dropped_rows["by_reason"] == {"missing": 3}
    assert not _leaks(prov) and prov.data_fingerprint
    ordinary = Provenance.from_data({"index": "elementary"}, outlets, ["price"], used, {"formula": "jevons"})
    assert not ordinary.confidential and ordinary.dropped_rows["rows"] and ordinary.rows
    assert Provenance.from_inputs({"aggregate": "food"}, {"formula": "lowe"}, inputs=[secret]).confidential
    assert Provenance.from_inputs({"aggregate": "food"}, {"formula": "lowe"}, inputs=secret).confidential
    assert Provenance.from_inputs({"aggregate": "food"}, {"formula": "lowe"}, confidential=True).confidential
    assert not Provenance.from_inputs({"aggregate": "food"}, {"formula": "lowe"}, inputs=[outlets]).confidential


def test_warnings_and_messages_do_not_name_confidential_rows(outlets):
    import warnings
    from dataclasses import replace

    from pymetrix._capture import WITHHELD, records_warnings, with_effective_sample
    from pymetrix.metadata import Provenance

    secret = outlets.mark_confidential()
    used = secret.frame.index[secret.frame["price"].notna().to_numpy()]
    base = Provenance.from_inputs({}, {})
    noisy = replace(base, warnings=("UserWarning: Shop_A12 has an outlier in 2024-03",),
                    messages=("Shop_B7 and Shop_B12 imputed",))
    out = with_effective_sample(noisy, secret, used, variables=["price"])
    assert out.warnings == (f"UserWarning: {WITHHELD} has an outlier in 2024-03",)  # the period stays: it names no one
    assert out.messages == (f"{WITHHELD} and {WITHHELD} imputed",)
    assert with_effective_sample(noisy, outlets, used).warnings == noisy.warnings  # nothing changes for other data

    class Result:
        def __init__(self, provenance):
            self.provenance = provenance

    @records_warnings
    def fit(data):
        warnings.warn("Shop_C7 left out", UserWarning, stacklevel=1)
        return Result(Provenance.from_data({}, data, ["price"], used, {}))

    with pytest.warns(UserWarning):
        assert fit(secret).provenance.warnings == (f"UserWarning: {WITHHELD} left out",)
    with pytest.warns(UserWarning):
        assert fit(outlets).provenance.warnings == ("UserWarning: Shop_C7 left out",)
    from pymetrix.extension import is_confidential, withhold_row_labels  # for a plugin's own messages

    assert is_confidential(secret) and is_confidential(out) and not is_confidential(outlets)
    assert withhold_row_labels(["Shop_A12 and Shop_A1 imputed"], secret) == (f"{WITHHELD} and Shop_A1 imputed",)


def test_the_mark_survives_a_project_and_the_assistant_is_told_no_row(outlets, tmp_path):
    from pymetrix.commands import FitEquation, Session, load_project, save_project
    from pymetrix.disclosure import describe_object, describe_session, to_text

    s = Session()
    s.objects["quotes"] = outlets
    s.run_code("quotes = quotes.mark_confidential()")
    s.run(FitEquation("price ~ cost", data="quotes", name="fit"))
    s.run_code("cheap = quotes.select(where=\"outlet == 'Shop_A7'\")")
    assert s["quotes"].confidential and s["fit"].provenance.confidential
    path = save_project(s, tmp_path / "cpi.pymx")
    s2 = load_project(path)
    assert s2["quotes"].confidential and s2["fit"].provenance.confidential and not _leaks(s2["fit"].provenance)
    assert not s2.initial["quotes"].confidential  # marked by a step, which the project replays

    facts = describe_object("quotes", s2["quotes"])
    assert facts["confidential"] is True and "span" not in facts and not _leaks(to_text(facts))
    assert describe_object("fit", s2["fit"])["confidential"] is True
    full = describe_session(s2, "full_context")
    assert not _leaks(to_text(full))  # not even the code of the step that selected one outlet
    assert any(step.get("confidential") for step in full["steps"])
    plain = Session()
    plain.objects["quotes"] = outlets
    plain.run_code("cheap = quotes.select(where=\"outlet == 'Shop_A7'\")")
    assert _leaks(to_text(describe_session(plain, "full_context")))  # ordinary data: the code is sent as before
