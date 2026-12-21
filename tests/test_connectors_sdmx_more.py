"""Four more SDMX providers: the Australian Bureau of Statistics, the Deutsche Bundesbank, the ILO (ILOSTAT) and the UN
Statistics Division, from recorded and hand-written responses: the tests never use the network.

The Bundesbank's, the ILO's and the UN's data (bbk_exr.csv, ilo_une.csv, unsd_sdg.csv) and the Bundesbank's BBEX3
dataflow and BBK_ERX structure (search/bbk_bbex3_dataflow.xml, search/bbk_erx_structure.xml, its attributes and unused
code lists left out) are the providers' own answers, recorded on 20 December 2026; bbk_exr_de.csv is the first rows of
the Bundesbank's German answer (separated by semicolons, with a byte order mark), which it sends unless asked for
English. The ABS's data (abs_cpi.csv) and the dataflow lists (search/*_dataflows.xml) are still written by hand in the
SDMX-CSV 1.0 and SDMX-ML 2.1 structure formats the services publish, with each provider's dimension and attribute names;
the lists' entries for the flows read here follow the providers' current names.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pymetrix import Dataset
from pymetrix import connectors as C
from pymetrix.commands import LoadFromConnector, Session
from pymetrix.ext import connectors as ext

FIX = Path(__file__).parent / "fixtures" / "connectors"
SEARCH = FIX / "search"

ROUTES = [  # (a pattern in the URL, the fixture): the first that matches answers
    ("data.api.abs.gov.au/rest/data/CPI/", FIX / "abs_cpi.csv"),
    ("data.api.abs.gov.au/rest/dataflow/ABS", SEARCH / "abs_dataflows.xml"),
    ("api.statistiken.bundesbank.de/rest/data/BBEX3/", FIX / "bbk_exr.csv"),
    ("api.statistiken.bundesbank.de/rest/metadata/dataflow/BBK/BBEX3", SEARCH / "bbk_bbex3_dataflow.xml"),
    ("api.statistiken.bundesbank.de/rest/metadata/datastructure/BBK/BBK_ERX", SEARCH / "bbk_erx_structure.xml"),
    ("api.statistiken.bundesbank.de/rest/metadata/dataflow/BBK", SEARCH / "bbk_dataflows.xml"),
    ("sdmx.ilo.org/rest/data/DF_UNE_2EAP_SEX_AGE_RT/", FIX / "ilo_une.csv"),
    ("sdmx.ilo.org/rest/dataflow/ILO", SEARCH / "ilo_dataflows.xml"),
    ("data.un.org/ws/rest/data/IAEG-SDGs,DF_SDG_GLH/", FIX / "unsd_sdg.csv"),
    ("data.un.org/ws/rest/dataflow/all", SEARCH / "unsd_dataflows.xml"),
]


@pytest.fixture()
def net(monkeypatch, tmp_path):
    """Every request answered from a fixture; the URLs and the headers sent are recorded; a fresh cache."""
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    asked: list[tuple[str, dict[str, str]]] = []

    def fake(url: str, headers=None) -> bytes:
        asked.append((url, dict(headers or {})))
        for pattern, answer in ROUTES:
            if pattern in url:
                return answer.read_bytes()
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(ext, "_get", fake)
    return asked


CSV = {"Accept": "application/vnd.sdmx.data+csv;version=1.0.0"}
BBK_CSV = {**CSV, "Accept-Language": "en"}  # else the Bundesbank answers in German, separated by semicolons


def test_the_australian_bureau_of_statistics(net):
    cpi = Dataset.read("sdmx://ABS/CPI/1.10001.10.50.Q?startPeriod=2023-Q1")
    assert net[-1] == ("https://data.api.abs.gov.au/rest/data/CPI/1.10001.10.50.Q?format=csvfile&startPeriod=2023-Q1", {})
    assert cpi.names == ["cpi"] and cpi.frame.index.freqstr.startswith("Q") and str(cpi.frame.index[0]) == "2023Q1"
    assert list(cpi["cpi"]) == [132.6, 133.7, 135.3, 136.1, 137.4, 138.8]
    var = cpi.variables["cpi"]
    assert (var.units, var.scale) == ("IN", 0) and var.source == "ABS SDMX: CPI/1.10001.10.50.Q"
    assert var.source_key == "CPI/1.10001.10.50.Q"
    assert cpi.meta.license.startswith("Creative Commons Attribution 4.0") and "Australian Bureau of Statistics" in cpi.meta.license
    same = Dataset.read("sdmx://AUSSTATS/CPI/1.10001.10.50.Q")  # AUSSTATS is another name for ABS
    assert same.frame.equals(cpi.frame) and same.variables["cpi"].source.startswith("ABS SDMX")


def test_the_bundesbank_asks_for_sdmx_csv_in_english_by_its_headers(net):
    fx = Dataset.read("sdmx://BUNDESBANK/BBEX3/M.USD.EUR.BB.AC.A01")
    assert net[-1] == ("https://api.statistiken.bundesbank.de/rest/data/BBEX3/M.USD.EUR.BB.AC.A01", BBK_CSV)
    assert fx.names == ["bbex3"] and fx.frame.index.freqstr.startswith("M") and str(fx.frame.index[0]) == "2024-01"
    assert list(fx["bbex3"]) == [1.0837, 1.0826, 1.0811, 1.0718, 1.0852, 1.0705]
    var = fx.variables["bbex3"]
    assert (var.units, var.scale) == ("USD", 0)  # BBK_UNIT and BBK_UNIT_MULT
    assert var.label == "Euro foreign exchange reference rate of the ECB / EUR 1 = USD ... / United States / End of month"
    assert var.source == "BBK SDMX: BBEX3/M.USD.EUR.BB.AC.A01" and "Deutsche Bundesbank" in fx.meta.license


def test_the_bundesbanks_german_answer_separated_by_semicolons_is_read(net, monkeypatch):
    monkeypatch.setattr(ext, "_get", lambda url, headers=None: (FIX / "bbk_exr_de.csv").read_bytes())
    fx = Dataset.read("sdmx://BBK/BBEX3/M.USD.EUR.BB.AC.A01")
    assert (FIX / "bbk_exr_de.csv").read_bytes().startswith(b"\xef\xbb\xbfDATAFLOW;")  # a byte order mark; semicolons
    assert list(fx["bbex3"]) == [1.0837, 1.0826, 1.0811] and fx.variables["bbex3"].units == "USD"
    assert fx.variables["bbex3"].label.startswith("Euro-Referenzkurs der EZB")  # BBK_TITLE, when there is no English


def test_the_bundesbanks_structure_in_two_requests(net):
    """The Bundesbank answers a dataflow with the dataflow alone (references= ignored) and a versioned path (``/latest``)
    with 404: its structure is asked for next, by the dataflow's reference, without a version."""
    s = C.structure("sdmx", "BBK/BBEX3")
    base = "https://api.statistiken.bundesbank.de/rest/metadata"
    assert [url for url, _ in net] == [f"{base}/dataflow/BBK/BBEX3?references=all",
                                       f"{base}/datastructure/BBK/BBK_ERX?references=all"]
    assert [d.id for d in s.dimensions] == ["BBK_STD_FREQ", "BBK_STD_CURRENCY", "BBK_ERX_PARTNER_CURRENCY",
                                            "BBK_ERX_SERIES_TYPE", "BBK_ERX_RATE_TYPE", "BBK_ERX_SUFFIX"]
    assert ("USD", "US dollar") in s.dimension("BBK_STD_CURRENCY").codes
    assert ("A01", "End of month") in s.dimension("BBK_ERX_SUFFIX").codes
    assert s.title.startswith("ECB euro reference exchange rates")
    address = s.address(BBK_STD_FREQ="M", BBK_STD_CURRENCY="USD", BBK_ERX_PARTNER_CURRENCY="EUR",
                        BBK_ERX_SERIES_TYPE="BB", BBK_ERX_RATE_TYPE="AC", BBK_ERX_SUFFIX="A01")
    assert address == "sdmx://BBK/BBEX3/M.USD.EUR.BB.AC.A01"


def test_the_ilo_by_country_and_as_a_panel(net):
    une = Dataset.read("sdmx://ILOSTAT/DF_UNE_2EAP_SEX_AGE_RT/AUS+NZL.A.UNE_2EAP_RT.SEX_T.AGE_YTHADULT_YGE15")
    url, headers = net[-1]
    assert url == "https://sdmx.ilo.org/rest/data/DF_UNE_2EAP_SEX_AGE_RT/AUS+NZL.A.UNE_2EAP_RT.SEX_T.AGE_YTHADULT_YGE15"
    assert headers == CSV
    assert une.names == ["aus", "nzl"] and une.frame.index.freqstr.startswith("Y")  # named by the dimension that differs
    assert str(une.frame.index[0]) == "2021" and list(une["nzl"]) == [3.797, 3.316, 3.768]
    assert list(une["aus"]) == [5.022, 3.728, 3.668] and une.variables["aus"].units == "PT"
    assert "ILOSTAT terms of use" in une.meta.license and "International Labour Organization" in une.meta.license
    panel = Dataset.read("sdmx://ILO/DF_UNE_2EAP_SEX_AGE_RT/AUS+NZL.A.UNE_2EAP_RT.SEX_T.AGE_YTHADULT_YGE15?entity=REF_AREA")
    assert panel.kind == "panel" and panel.names == ["df_une_2eap_sex_age_rt"]


def test_the_un_statistics_division(net):
    key = "A.G.SH_DYN_MORT.242._T.Y0T4........."  # all 15 dimensions, the last 9 any code; under five years: Y0T4
    sdg = Dataset.read(f"sdmx://UNDATA/IAEG-SDGs,DF_SDG_GLH/{key}")
    url, headers = net[-1]
    assert url == f"https://data.un.org/ws/rest/data/IAEG-SDGs,DF_SDG_GLH/{key}" and headers == CSV
    assert sdg.names == ["df_sdg_glh"] and str(sdg.frame.index[0]) == "2019"
    assert list(sdg["df_sdg_glh"]) == [25.73191073, 27.21018876, 28.29437969, 28.94186868]
    var = sdg.variables["df_sdg_glh"]
    assert var.units == "PER_1000_LIVE_BIRTHS" and var.source == f"UNSD SDMX: IAEG-SDGs,DF_SDG_GLH/{key}"
    assert "UNdata terms of use" in sdg.meta.license and "United Nations Statistics Division" in sdg.meta.license


def test_their_dataflows_are_searchable(net):
    assert [s.code for s in C.search("sdmx", "consumer price index", source="ABS")][:1] == ["ABS/CPI"]
    assert net[-1][0] == "https://data.api.abs.gov.au/rest/dataflow/ABS"
    found = C.search("sdmx", "exchange rates", source="BUNDESBANK")
    assert [(s.code, s.title) for s in found][:1] == [("BBK/BBEX3", "Exchange rates")]
    assert net[-1][0] == "https://api.statistiken.bundesbank.de/rest/metadata/dataflow/BBK"
    assert [s.code for s in C.search("sdmx", "unemployment rate", source="ILO")][:1] == ["ILO/DF_UNE_2EAP_SEX_AGE_RT"]
    assert net[-1][0] == "https://sdmx.ilo.org/rest/dataflow/ILO"
    found = C.search("sdmx", "SDG", source="UNSD")  # its name: "SDG Harmonized Global Dataflow"
    assert found[0].code == "UNSD/IAEG-SDGs,DF_SDG_GLH"  # another agency's flow: AGENCY,ID
    assert net[-1][0] == "https://data.un.org/ws/rest/dataflow/all"
    assert found[0].address == "sdmx://UNSD/IAEG-SDGs,DF_SDG_GLH/all"
    assert {"ABS", "BBK", "ILO", "UNSD"} <= {c.path for c in C.browse("sdmx").categories}


@pytest.mark.parametrize("name, codes", [
    ("cpi", "ABS/CPI/1.10001.10.50.Q"),
    ("fx", "BBK/BBEX3/M.USD.EUR.BB.AC.A01"),
    ("une", "ILO/DF_UNE_2EAP_SEX_AGE_RT/AUS+NZL.A.UNE_2EAP_RT.SEX_T.AGE_YTHADULT_YGE15"),
    ("sdg", "UNSD/IAEG-SDGs,DF_SDG_GLH/A.G.SH_DYN_MORT.242._T.Y0T4........."),
])
def test_the_read_is_a_step_that_replays(net, monkeypatch, name, codes):
    s = Session()
    s.run(LoadFromConnector("sdmx", codes, name=name))
    script = s.script()
    assert f"{name} = Dataset.read('sdmx://{codes}', vintage='latest')" in script
    monkeypatch.setattr(C, "_SEARCHERS", {})
    C.clear_cache()
    before = len(net)
    ns: dict = {}
    exec(script, ns)
    assert len(net) == before + 1  # read afresh from the provider
    assert ns[name].frame.equals(s[name].frame) and ns[name].meta.license == s[name].meta.license
