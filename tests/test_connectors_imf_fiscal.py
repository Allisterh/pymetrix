"""Fiscal years in the IMF's World Economic Outlook, read through sdmx://IMF: the fiscal year each country and indicator
is in, and the calendar year the IMF publishes it under, as the WEO states them; from a recorded response, so the tests
never use the network.

imf_weo_ngdp.xml is the IMF's own answer to
``https://api.imf.org/external/sdmx/2.1/data/IMF.RES,WEO/IND+PAK+EGY+USA.NGDP.A?startPeriod=2021&endPeriod=2024``,
recorded on 29 December 2026: nominal GDP of India, Pakistan, Egypt and the United States. Each country's <Group>
carries START_END_MONTHS_OF_REPORTING_YEAR (India "April/March", Pakistan and Egypt "July/June", the United States
"January/December") and METHODOLOGY_NOTES with the mapping: India "FY(t/t+1) = CY(t)" (named by the year it starts),
Pakistan and Egypt "FY(t-1/t) = CY(t)" (by the year it ends). The tests answer each request with the countries it asks
for, as the service does.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.errors import SpecificationError
from pymetrix.ext import connectors as ext

WEO = (Path(__file__).parent / "fixtures" / "connectors" / "imf_weo_ngdp.xml").read_text(encoding="utf-8")


def _answer(text: str, countries: list[str]) -> bytes:
    """The recorded answer with only ``countries``' groups and series, as the service answers a key naming them."""
    text = re.sub(r'<Group [^>]*COUNTRY="([A-Z]+)"[^>]*/>', lambda m: m.group(0) if m.group(1) in countries else "", text)
    text = re.sub(r'<Series [^>]*COUNTRY="([A-Z]+)".*?</Series>', lambda m: m.group(0) if m.group(1) in countries else "",
                  text, flags=re.S)
    return text.encode("utf-8")


@pytest.fixture()
def weo(monkeypatch):
    """sdmx://IMF answered from the recording; ``weo.text`` can be changed to answer something else."""
    asked: list[str] = []

    class Answer:
        text = WEO

    def fake(url: str, headers=None) -> bytes:
        asked.append(url)
        countries = re.search(r"IMF\.RES,WEO/([A-Z+]+)\.", url).group(1).split("+")
        return _answer(Answer.text, countries)

    monkeypatch.setattr(ext, "_get", fake)
    Answer.asked = asked
    return Answer


def _read(key: str, **kw) -> Dataset:
    return Dataset.read(f"sdmx://IMF/IMF.RES,WEO/{key}.NGDP.A", **kw)


def test_the_fiscal_year_each_country_states_is_kept_and_described(weo):
    data = _read("IND+PAK+EGY+USA")
    assert data.frame.index.freqstr == "Y-DEC"  # the periods as published, by default: existing reads are unchanged
    fiscal = {n: v.extra.get("fiscal_year") for n, v in data.variables.items()}
    assert fiscal == {
        "ind": {"months": "April/March", "freq": "Y-MAR", "named_by": "start"},
        "pak": {"months": "July/June", "freq": "Y-JUN", "named_by": "end"},
        "egy": {"months": "July/June", "freq": "Y-JUN", "named_by": "end"},
        "usa": None,  # January/December: calendar years, nothing to say
    }
    assert "2023 here is April 2023 to March 2024" in data.variables["ind"].description
    assert "2023 here is July 2022 to June 2023" in data.variables["pak"].description
    assert "fiscal=1" in data.variables["ind"].description
    assert data.variables["usa"].description == ""
    assert all("fiscal" not in url for url in weo.asked)  # the option is pymetrix's, not sent to the IMF


@pytest.mark.parametrize("key, freq, published, first", [
    ("IND", "Y-MAR", 2021, ("2021-04-01", "2022-03-31")),  # FY(t/t+1) = CY(t): the IMF's 2021 is April 2021 - March 2022
    ("PAK", "Y-JUN", 2021, ("2020-07-01", "2021-06-30")),  # FY(t-1/t) = CY(t): its 2021 is July 2020 - June 2021
    ("PAK+EGY", "Y-JUN", 2021, ("2020-07-01", "2021-06-30")),
])
def test_fiscal_1_puts_the_series_on_their_fiscal_years(weo, key, freq, published, first):
    as_published = _read(key)
    data = _read(key, fiscal=True)
    assert data.frame.index.freqstr == freq
    period = data.frame.index[0]
    assert (str(period.start_time.date()), str(period.end_time.date())) == first
    name = data.names[0]
    assert data[name].iloc[0] == as_published[name][pd.Period(str(published), "Y")]  # the same value, its own dates
    assert len(data.frame) == len(as_published.frame)
    assert "read as " + freq in data.variables[name].description
    assert list(Dataset.read(f"sdmx://IMF/IMF.RES,WEO/{key}.NGDP.A?fiscal=1").frame.index) == list(data.frame.index)


def test_calendar_years_are_left_as_they_are_with_fiscal_1(weo):
    data = _read("USA", fiscal=True)
    assert list(data.frame.index) == list(_read("USA").frame.index)


@pytest.mark.parametrize("key, listed", [
    ("IND+PAK", "Y-MAR: IND.NGDP.A; Y-JUN: PAK.NGDP.A"),
    ("IND+USA", "Y-MAR: IND.NGDP.A; Y (calendar years): USA.NGDP.A"),
])
def test_different_fiscal_years_are_refused_with_fiscal_1(weo, key, listed):
    with pytest.raises(SpecificationError, match=re.escape(listed)):
        _read(key, fiscal=True)


def test_a_panel_describes_each_country(weo):
    data = _read("IND+PAK", entity="COUNTRY")
    variable = data.variables[data.names[0]]
    assert set(variable.extra["fiscal_year"]) == {"IND.NGDP.A", "PAK.NGDP.A"}
    assert "IND.NGDP.A: Fiscal years (April/March)" in variable.description
    assert "PAK.NGDP.A: Fiscal years (July/June)" in variable.description
    panel = _read("PAK+EGY", entity="COUNTRY", fiscal=True)
    assert panel.frame.index.get_level_values("time").freqstr == "Y-JUN"


def test_fiscal_months_without_the_mapping_are_described_but_not_moved(weo):
    weo.text = re.sub(r"FY\(t/t\+1\) = CY\(t\)", "see the country's notes", WEO)
    data = _read("IND")
    variable = data.variables[data.names[0]]  # one series: named by the flow
    assert variable.extra["fiscal_year"] == {"months": "April/March", "freq": "Y-MAR", "named_by": ""}
    assert "does not say which calendar year names each" in variable.description
    with pytest.raises(SpecificationError, match="not which calendar year names each"):
        _read("IND", fiscal=True)


def test_fiscal_1_needs_a_source_that_states_fiscal_years(weo):
    weo.text = re.sub(r' START_END_MONTHS_OF_REPORTING_YEAR="[^"]*"', "", WEO)
    with pytest.raises(SpecificationError, match="this response states none"):
        _read("IND", fiscal=True)
    with pytest.raises(SpecificationError, match="fiscal= is 1"):
        _read("IND", fiscal="maybe")


def test_get_data_passes_fiscal_1_in_its_options(weo):
    from pymetrix.commands import LoadFromConnector, Session

    step = LoadFromConnector(provider="sdmx", codes="IMF/IMF.RES,WEO/IND.NGDP.A", options="fiscal=1", name="d")
    assert "fiscal=1" in step.to_code()
    s = Session()
    s.run(step)
    assert s["d"].frame.index.freqstr == "Y-MAR"
