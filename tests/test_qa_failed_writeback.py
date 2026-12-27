"""A command whose write-back fails publishes nothing (independent QA of 0.1.0a24, December 2026).

Reconcile with "replace the components" published its result before writing the components back: when the data
refused the new values (a log seasonal adjustment built on a component that reconciliation made negative), the
command raised and kept the data, but left a new reconciliation in the workspace, or replaced an earlier one. The
replacement data is now made first; the result and the data are published together, or neither is. Temporal
disaggregation, which adds its series to the data, did the same.
"""

import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.commands import Disaggregate, Reconcile, Session
from pymetrix.errors import SpecificationError

from test_qa_seasonal_reconcile import _accounts


@pytest.fixture
def refused(monkeypatch):
    """The data refuses new values, as a recipe built on them would."""
    def refuse(self, *args, **kwargs):
        raise SpecificationError("a series built on these cannot take the new values")

    monkeypatch.setattr(Dataset, "with_series", refuse)


def _reconcile_session():
    quarterly, annual = _accounts()
    s = Session()
    s.objects.update(data=Dataset.from_frame(quarterly), annual=Dataset.from_frame(annual))
    return s


def _disaggregate_session():
    quarters = pd.period_range("2020Q1", "2022Q4", freq="Q")
    high = Dataset.from_frame(pd.DataFrame({"ip": [100 + 2.5 * i for i in range(12)]}, index=quarters))
    low = Dataset.from_frame(pd.DataFrame({"y": [440.0, 470.0, 500.0]}, index=pd.period_range("2020", periods=3, freq="Y")))
    s = Session()
    s.objects.update(low=low, data=high)
    return s


@pytest.mark.parametrize("earlier", [False, True], ids=["no earlier result", "an earlier result"])
def test_a_refused_reconciliation_publishes_nothing(refused, earlier):
    s = _reconcile_session()
    before = s["data"]
    if earlier:
        s.objects["reconciliation"] = "the earlier reconciliation"
    with pytest.raises(SpecificationError, match="cannot take the new values"):
        s.run(Reconcile("cons, inv, gov", "gdp", low="annual"))
    assert s["data"] is before
    assert s.objects.get("reconciliation") == ("the earlier reconciliation" if earlier else None)


@pytest.mark.parametrize("earlier", [False, True], ids=["no earlier result", "an earlier result"])
def test_a_refused_disaggregation_publishes_nothing(refused, earlier):
    s = _disaggregate_session()
    before = s["data"]
    if earlier:
        s.objects["disaggregation"] = "the earlier disaggregation"
    with pytest.raises(SpecificationError, match="cannot take the new values"):
        s.run(Disaggregate("y ~ ip", "low", high="data", method="denton"))
    assert s["data"] is before
    assert s.objects.get("disaggregation") == ("the earlier disaggregation" if earlier else None)


def test_without_replacing_the_result_is_published():
    s = _reconcile_session()
    rec = s.run(Reconcile("cons, inv, gov", "gdp", low="annual", replace=False))
    assert s["reconciliation"] is rec
