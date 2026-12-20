"""SDMX output for official statistics (pymetrix_official_stats.sdmx, the [sdmx] extra): the structure read from a
recorded structure message, a compiled index checked against it and written as SDMX-CSV and SDMX-ML, then read back.
No network: the fixtures are recorded answers of the Pacific Data Hub (tests/fixtures/sdmx/README.md)."""

from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("pysdmx")
pytest.importorskip("lxml")  # the [xml] extra of pysdmx, for SDMX-ML

from pysdmx.io import get_datasets, read_sdmx  # noqa: E402

from pymetrix.errors import DataError, SpecificationError  # noqa: E402
from pymetrix_official_stats.sdmx import read_structure, sdmx_frame, validate, write_sdmx  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "sdmx"
STRUCTURE = FIXTURES / "spc_df_cpi_structure.xml"
DATA = FIXTURES / "spc_df_cpi_data.csv"
FIXED = {"FREQ": "M", "GEO_PICT": "FJ", "INDICATOR": "IDX"}


@pytest.fixture(scope="module")
def dsd():
    return read_structure(STRUCTURE)


@pytest.fixture
def index():
    """A compiled index's table: a row per month, a column per code (the all-items code and two divisions)."""
    periods = pd.period_range("2024-01", periods=3, freq="M")
    return pd.DataFrame({"_T": [100.0, 100.4, 101.1], "01": [100.0, 100.9, 101.5], "02": [100.0, 99.8, None]},
                        index=periods)


def test_structure_from_a_recorded_message(dsd):
    assert dsd.urn == "Dataflow=SPC:DF_CPI(3.2)"
    assert dsd.dimensions == ["FREQ", "GEO_PICT", "INDICATOR", "COMMODITY", "TIME_PERIOD"]
    assert dsd.measures == ["OBS_VALUE"]
    assert "UNIT_MEASURE" in dsd.attributes
    assert dsd.codes("INDICATOR") == {"INF": "Inflation rate", "IDX": "Index", "WGT": "Weight"}
    assert set(dsd.codes("FREQ")) == {"A", "M", "Q"}
    assert dsd.codes("TIME_PERIOD") is None and dsd.codes("OBS_COMMENT") is None
    with pytest.raises(SpecificationError, match="no component"):
        dsd.component("REF_AREA")
    # the message as bytes or a string reads the same
    assert read_structure(STRUCTURE.read_bytes()).dimensions == dsd.dimensions
    with pytest.raises(SpecificationError, match="no dataflow"):
        read_structure(STRUCTURE, flow="DF_NOPE")


def test_the_provider_data_validate_against_its_own_structure(dsd):
    data = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    report = validate(data, dsd)
    assert report.ok, str(report)
    assert report.rows == 8


def test_sdmx_frame_from_a_compiled_index(dsd, index):
    frame = sdmx_frame(index, dsd, code_dimension="COMMODITY", fixed=FIXED, attributes={"UNIT_MEASURE": "INDEX"})
    assert list(frame.columns) == ["FREQ", "GEO_PICT", "INDICATOR", "COMMODITY", "TIME_PERIOD", "OBS_VALUE", "UNIT_MEASURE"]
    assert len(frame) == 8  # the missing value is left out
    assert frame.loc[frame.COMMODITY == "_T", "TIME_PERIOD"].tolist() == ["2024-01", "2024-02", "2024-03"]
    assert validate(frame, dsd).ok


def test_sdmx_frame_takes_a_price_index(dsd, index):
    class Compiled:  # a PriceIndex's reading surface: to_frame() is the indices, a row per period
        def to_frame(self):
            return index

    frame = sdmx_frame(Compiled(), dsd, code_dimension="COMMODITY", fixed=FIXED)
    assert len(frame) == 8


def test_quarterly_periods_and_recoding(dsd):
    q = pd.DataFrame({"0": [100.0, 101.0]}, index=pd.period_range("2024Q1", periods=2, freq="Q"))
    frame = sdmx_frame(q, dsd, code_dimension="COMMODITY", fixed={**FIXED, "FREQ": "Q"}, codes={"0": "_T"})
    assert frame.TIME_PERIOD.tolist() == ["2024-Q1", "2024-Q2"]
    assert frame.COMMODITY.tolist() == ["_T", "_T"]


def test_validation_finds_each_kind_of_problem(dsd, index):
    frame = sdmx_frame(index, dsd, code_dimension="COMMODITY", fixed=FIXED)
    bad = frame.astype({"OBS_VALUE": object})
    bad.loc[0, "COMMODITY"] = "01.1"  # a national code the code list does not have
    bad.loc[1, "GEO_PICT"] = ""  # an empty dimension
    bad.loc[2, "OBS_VALUE"] = "n/a"
    bad.loc[3, "TIME_PERIOD"] = "2024Q1"  # monthly frequency, not a month
    bad = pd.concat([bad, bad.iloc[[5]]], ignore_index=True)  # a duplicate key and period
    bad["NOTE"] = "x"  # not a component
    bad = bad.drop(columns="INDICATOR")
    report = validate(bad, dsd)
    assert not report.ok
    kinds = {(i.component, i.kind) for i in report.issues}
    assert ("COMMODITY", "not in the code list") in kinds
    assert ("GEO_PICT", "empty") in kinds
    assert ("OBS_VALUE", "not a number") in kinds
    assert ("TIME_PERIOD", "period does not match FREQ") in kinds
    assert ("INDICATOR", "missing dimension") in kinds
    assert [w.component for w in report.warnings] == ["NOTE"]
    assert "'01.1'" in str(report)
    assert set(report.to_frame().severity) == {"error", "warning"}
    with pytest.raises(DataError, match="do not match Dataflow=SPC:DF_CPI"):
        report.raise_if_invalid()
    # the key check needs every dimension: with INDICATOR back, the repeated row is a duplicate
    again = validate(pd.concat([frame, frame.iloc[[0]]], ignore_index=True), dsd)
    assert [i.kind for i in again.issues] == ["duplicate key and period"]


def test_write_sdmx_csv_and_read_back(dsd, index, tmp_path):
    frame = sdmx_frame(index, dsd, code_dimension="COMMODITY", fixed=FIXED, attributes={"UNIT_MEASURE": "INDEX"})
    text = write_sdmx(frame, dsd, tmp_path / "cpi.csv", format="csv")
    assert text.splitlines()[0] == "DATAFLOW,FREQ,GEO_PICT,INDICATOR,COMMODITY,TIME_PERIOD,OBS_VALUE,UNIT_MEASURE"
    assert text.splitlines()[1] == "SPC:DF_CPI(3.2),M,FJ,IDX,01,2024-01,100.0,INDEX"
    assert "\r" not in text  # the same bytes on every platform
    assert (tmp_path / "cpi.csv").read_bytes().decode("utf-8") == text
    assert "STRUCTURE,STRUCTURE_ID,ACTION" in write_sdmx(frame, dsd, format="csv2")
    back = get_datasets(tmp_path / "cpi.csv")[0].data
    assert len(back) == len(frame)


@pytest.mark.parametrize("fmt", ["ml", "ml-generic", "ml3"])
def test_write_sdmx_ml_passes_the_schema_and_round_trips(dsd, index, tmp_path, fmt):
    frame = sdmx_frame(index, dsd, code_dimension="COMMODITY", fixed=FIXED, attributes={"UNIT_MEASURE": "INDEX"})
    path = tmp_path / "cpi.xml"
    text = write_sdmx(frame, dsd, path, format=fmt, sender="FJ_BOS", id="CPI_2024M03", test=True)
    assert 'id="FJ_BOS"' in text and "CPI_2024M03" in text
    message = read_sdmx(path, validate=True)  # checked against the SDMX XSD as it is read
    assert message.header.sender.id == "FJ_BOS"
    back = get_datasets(path, STRUCTURE)[0].data
    got = back.sort_values(["COMMODITY", "TIME_PERIOD"]).reset_index(drop=True)
    want = frame.sort_values(["COMMODITY", "TIME_PERIOD"]).reset_index(drop=True)
    assert got.COMMODITY.astype(str).tolist() == want.COMMODITY.tolist()
    assert got.TIME_PERIOD.astype(str).tolist() == want.TIME_PERIOD.tolist()
    assert pd.to_numeric(got.OBS_VALUE).tolist() == pytest.approx(want.OBS_VALUE.tolist())


def test_write_refuses_invalid_data_unless_told(dsd, index):
    frame = sdmx_frame(index, dsd, code_dimension="COMMODITY", fixed={**FIXED, "GEO_PICT": "XX"})
    with pytest.raises(DataError, match="not in the code list"):
        write_sdmx(frame, dsd)
    assert ",XX," in write_sdmx(frame, dsd, check=False)
    with pytest.raises(SpecificationError, match="format is one of"):
        write_sdmx(frame, dsd, format="json")
    with pytest.raises(SpecificationError, match="SDMX-CSV has no header"):
        write_sdmx(frame, dsd, format="csv", check=False, id="X")


def test_without_the_extra_the_message_says_how_to_install(monkeypatch):
    import sys

    from pymetrix.errors import PluginUnavailable

    monkeypatch.setitem(sys.modules, "pysdmx.io", None)  # as if pysdmx were not installed
    with pytest.raises(PluginUnavailable, match=r"pymetrix-official-stats\[sdmx\]"):
        read_structure(STRUCTURE)
