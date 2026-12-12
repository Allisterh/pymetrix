"""statcan:// and boc://: Statistics Canada's Web Data Service and the Bank of Canada's Valet, read from recorded
responses (the services' own JSON, cut to a few values)."""

import json
from dataclasses import fields

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.errors import SpecificationError
from pymetrix.ext import canada

INFO = {62305752: {"productId": 36100104, "frequencyCode": 9, "scalarFactorCode": 6, "memberUomCode": 81,
                   "SeriesTitleEn": "Canada;Chained (2017) dollars;Seasonally adjusted at annual rates;Gross domestic product at market prices"},
        41690914: {"productId": 18100006, "frequencyCode": 6, "scalarFactorCode": 0, "memberUomCode": 17, "SeriesTitleEn": "Canada;All-items"},
        41690973: {"productId": 18100006, "frequencyCode": 6, "scalarFactorCode": 0, "memberUomCode": 17, "SeriesTitleEn": "Canada;All-items"}}
POINTS = {62305752: [("2026-04-01", 2533841.0, "2026-11-28T08:30"), ("2026-07-01", 2547648.0, "2026-11-30T08:30")],
          41690914: [("2026-09-01", 170.0, "2026-10-21T08:30"), ("2026-10-01", 170.3, "2026-11-16T08:30")],
          41690973: [("2026-09-01", 169.0, "2026-10-21T08:30"), ("2026-10-01", None, "2026-11-16T08:30")]}
VALET = {"seriesDetail": {"V39079": {"label": "Target for the overnight rate (business daily)", "description": "The policy interest rate.",
                                     "metadata": {"unit": "Percent", "frequency": "Business daily"}},
                          "FXUSDCAD": {"label": "USD/CAD", "description": "Daily average exchange rate of the US dollar in Canadian dollars.",
                                       "metadata": {"unit": "Canadian dollars per US dollar"}}},
         "observations": [{"d": "2024-06-05", "V39079": {"v": "5.00"}, "FXUSDCAD": {"v": "1.3696"}},
                          {"d": "2024-06-06", "V39079": {"v": "4.75"}, "FXUSDCAD": {"v": "1.3686"}},
                          {"d": "2024-06-07", "V39079": {"v": "4.75"}}]}


@pytest.fixture
def services(monkeypatch):
    asked = []

    def fetch(url, body=None):
        asked.append((url, body))
        if url.endswith("/getSeriesInfoFromVector"):
            return json.dumps([{"status": "SUCCESS", "object": {"vectorId": b["vectorId"], **INFO[b["vectorId"]]}}
                               if b["vectorId"] in INFO else {"status": "FAILED", "object": "Vector not found"} for b in body]).encode()
        if url.endswith("/getCodeSets"):
            return json.dumps({"status": "SUCCESS", "object": {"uom": [{"memberUomCode": 81, "memberUomEn": "Dollars"},
                                                                       {"memberUomCode": 17, "memberUomEn": "2002=100"}]}}).encode()
        if "getDataFromVectorByReferencePeriodRange" in url:
            ids = [int(v) for v in url.split("vectorIds=")[1].split("&")[0].replace('"', "").replace("%22", "").split(",")]
            return json.dumps([{"status": "SUCCESS", "object": {"vectorId": v, "vectorDataPoint": [
                {"refPer": d, "value": x, "releaseTime": r} for d, x, r in POINTS[v]]}} for v in ids]).encode()
        if "valet/observations" in url:
            return json.dumps(VALET).encode()
        raise AssertionError(url)

    monkeypatch.setattr(canada, "_fetch", fetch)
    canada._UOM.clear()
    return asked


def test_statcan_reads_vectors_with_their_titles_units_scale_and_release(services):
    data = Dataset.read("statcan://v62305752?start=2026Q2&end=2026Q3")
    assert list(data.frame.index.astype(str)) == ["2026Q2", "2026Q3"] and data.frame["v62305752"].iloc[-1] == 2547648.0
    var = data.variables["v62305752"]
    assert var.label.startswith("Canada; Chained (2017) dollars") and var.units == "Dollars" and var.scale == 6
    assert var.source == "Statistics Canada, table 36-10-0104-01, vector v62305752" and var.source_key == "v62305752"
    assert str(var.vintage.released) == "2026-11-30"  # the latest release among its values, not the download
    url = services[1][0]
    assert "startRefPeriod=2026-04-01" in url and "endReferencePeriod=2026-09-30" in url  # 2026Q3 ends on 30 September
    assert "Open Licence" in data.meta.license


def test_statcan_keeps_missing_values_and_refuses_mixed_frequencies_and_unknown_vectors(services):
    data = Dataset.read("statcan://41690914,v41690973")  # with or without the v
    assert data.names == ["v41690914", "v41690973"] and np.isnan(data.frame["v41690973"].iloc[-1])
    assert data.frame.index.freqstr.startswith("M") and data.variables["v41690914"].units == "2002=100"
    with pytest.raises(SpecificationError, match="different frequencies"):
        Dataset.read("statcan://v62305752,v41690914")
    with pytest.raises(SpecificationError, match="no such vector"):
        Dataset.read("statcan://v1")
    with pytest.raises(SpecificationError, match="not a StatCan vector"):
        Dataset.read("statcan://gdp")


def test_boc_reads_valet_series_by_the_banks_names(services):
    data = Dataset.read("boc://V39079,FXUSDCAD?start=2024-06-05&end=2024-06-07")
    assert data.names == ["v39079", "fxusdcad"] and data.frame.index.freqstr.startswith("D")
    assert list(data.frame["v39079"]) == [5.0, 4.75, 4.75] and np.isnan(data.frame["fxusdcad"].iloc[-1])
    assert data.variables["fxusdcad"].units == "Canadian dollars per US dollar"
    assert data.variables["v39079"].source == "Bank of Canada, Valet: V39079"
    assert "start_date=2024-06-05" in services[0][0] and "end_date=2024-06-07" in services[0][0]
    with pytest.raises(SpecificationError, match="has no series"):
        Dataset.read("boc://V39079,NOPE")


def test_both_are_listed_for_the_load_from_connector_dialog():
    from pymetrix.io.registry import connectors

    found = connectors()
    assert found["statcan"].start == "start" and "Statistics Canada" in found["statcan"].label
    assert "Bank of Canada" in found["boc"].label


def test_a_fan_chart_takes_a_model_forecasts_draws_as_its_uncertainty():
    from pymetrix import fan_chart
    from pymetrix.models.solution import Solution
    from pymetrix.models.stochastic import Simulations

    periods = pd.period_range("2027Q1", periods=4, freq="Q", name="time")
    history = pd.period_range("2026Q1", periods=4, freq="Q", name="time")
    frame = pd.DataFrame({"pi4": [2.0, 2.1, 2.2, 2.3, 2.4, 2.3, 2.2, 2.1]}, index=history.append(periods))
    rng = np.random.default_rng(0)
    draws = rng.normal(0, 1, (500, 4, 1)) * np.array([0.2, 0.4, 0.6, 0.8])[None, :, None]
    base = Dataset.from_frame(frame)
    sol = Solution(**{f.name: getattr(base, f.name) for f in fields(Dataset)}, simulation=Simulations(draws, ("pi4",), periods))
    fan = fan_chart(sol, "pi4")
    assert list(fan.parameters.index.astype(str)) == ["2027Q1", "2027Q2", "2027Q3", "2027Q4"]  # the solved periods only
    assert np.allclose(fan.parameters["uncertainty"], draws[:, :, 0].std(axis=0, ddof=1))
