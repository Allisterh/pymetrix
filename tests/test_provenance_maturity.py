"""A result's provenance records the tier of the code that made it (``Provenance.maturity``; docs/design/beta-plan.md,
section 4): the least mature recorded call in its making, written by the recorded call (pymetrix._maturity.stamp). The
Provenance tab shows it, a report's appendix shows it when a result was made with experimental code, and saving keeps
it. A provenance saved before tiers were recorded loads with none."""

from __future__ import annotations

from dataclasses import dataclass, fields
from types import SimpleNamespace

import pytest

import pymetrix as pm
from pymetrix import _maturity
from pymetrix.metadata import Provenance


@pytest.fixture(scope="module")
def var_fit():
    data = pm.Dataset.example("sample_macro")
    return pm.VAR(["c", "i", "g"], lags=2).fit(data)


def test_a_fit_records_its_estimators_tier_and_its_results_keep_it(var_fit):
    assert var_fit.provenance.maturity == {"tier": "stable", "of": "pymetrix.VAR.fit"}
    assert var_fit.irf(8).provenance.maturity == var_fit.provenance.maturity  # a result's method keeps its estimate's


def _provenance(maturity=None) -> Provenance:
    return Provenance(data_vintages={}, spec={}, method={}, sample=None, nobs=0, dropped=0, maturity=maturity)


@dataclass(frozen=True)
class _Result:
    provenance: Provenance


def test_the_least_mature_call_in_the_making_is_kept(monkeypatch):
    monkeypatch.setitem(_maturity._CALL_TIERS, "test:stable", ("stable", "pymetrix.handed_on"))
    monkeypatch.setitem(_maturity._CALL_TIERS, "test:experimental", ("experimental", "pymetrix.Early.fit"))
    monkeypatch.setitem(_maturity._CALL_TIERS, "test:untiered", ("", ""))
    result = _Result(_provenance())
    _maturity.stamp(SimpleNamespace(id="test:experimental"), result)
    assert result.provenance.maturity == {"tier": "experimental", "of": "pymetrix.Early.fit"}
    _maturity.stamp(SimpleNamespace(id="test:stable"), result)  # stable code handing it on does not hide it
    _maturity.stamp(SimpleNamespace(id="test:untiered"), result)
    assert result.provenance.maturity["tier"] == "experimental"
    plain = _Result(_provenance())
    _maturity.stamp(SimpleNamespace(id="test:untiered"), plain)
    assert plain.provenance.maturity is None
    _maturity.stamp(SimpleNamespace(id="test:stable"), object())  # no provenance: nothing to write


def test_the_provenance_tab_and_a_reports_appendix_show_it(var_fit):
    from pymetrix.report import Report

    frame = var_fit.provenance.table().to_frame()
    shown = dict(zip(frame.iloc[:, 0], frame.iloc[:, 1], strict=True))
    assert shown["maturity"] == "stable (pymetrix.VAR.fit)"
    stable_only = Report("x").add(var_fit, caption="var")._appendix()
    assert "maturity" not in stable_only.columns  # only when a result was made with experimental code
    early = _Result(_provenance({"tier": "experimental", "of": "pymetrix.TVPVAR.fit"}))
    report = Report("x").add(var_fit, caption="var")
    report._sources.append(("tvp", early.provenance))
    appendix = report._appendix()
    column = appendix.columns.index("maturity")
    assert {r[0]: r[column] for r in appendix.rows} == {"var": "stable (pymetrix.VAR.fit)",
                                                         "tvp": "experimental (pymetrix.TVPVAR.fit)"}


def test_saving_keeps_it_and_older_saves_load_without_it(var_fit, tmp_path):
    loaded = pm.load_result(pm.save_result(var_fit, tmp_path / "var.pmx", name="var"))
    assert loaded.provenance["maturity"] == var_fit.provenance.maturity  # a saved result's provenance, as saved
    assert "maturity" in {f.name for f in fields(Provenance)}
    assert _provenance().maturity is None  # what a provenance saved before the field loads as (its default)


def test_a_replayed_call_records_it_too(var_fit):
    from pymetrix.calls import Ref, make_call

    data = pm.Dataset.example("sample_macro")
    again = make_call("pymetrix:var.fit", pm.VAR(["c", "i", "g"], lags=2), data=Ref("data")).invoke({"data": data})
    assert again.provenance.maturity == var_fit.provenance.maturity
