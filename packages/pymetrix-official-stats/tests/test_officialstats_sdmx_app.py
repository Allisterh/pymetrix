"""Compile → Write SDMX… (pymetrix_official_stats.sdmx_app): the dialog's form, help and checks, a compiled table
written through the step and read back, the problems it lists and refuses to write on, its recorded call replayed
by the script and by a saved project (where the step is held until run), and the message without the [sdmx] extra.
The structure message is the recorded, trimmed Pacific Data Hub answer in tests/fixtures/sdmx."""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.commands import Session
from pymetrix.errors import DataError, PluginUnavailable
from pymetrix.plugins import registry
from pymetrix.testing import check_form, check_help
from pymetrix_official_stats import sdmx_app
from pymetrix_official_stats.sdmx import INSTALL
from pymetrix_official_stats.sdmx_app import MISSING, WriteSdmx, pairs

STRUCTURE = Path(__file__).parent / "fixtures" / "sdmx" / "spc_df_cpi_structure.xml"
FIXED = "FREQ=M, GEO_PICT=FJ, INDICATOR=IDX"
FORMATS = {"SDMX-CSV 1.0": ".csv", "SDMX-CSV 2.0": ".csv", "SDMX-ML 2.1 (structure-specific)": ".xml",
           "SDMX-ML 2.1 (generic)": ".xml", "SDMX-ML 3.0": ".xml"}


def _session() -> Session:
    """A compiled table as a dataset: a row per month, a column per code (the all-items code as the office has it)."""
    s = Session()
    table = pd.DataFrame({"all": [100.0, 100.4, 101.1], "01": [100.0, 100.9, 101.5], "02": [100.0, 99.8, 100.2],
                          "01.1": [100.0, 101.2, 101.9]}, index=pd.period_range("2024-01", periods=3, freq="M"))
    s.objects["cpi"] = Dataset.from_frame(table)
    return s


def _step(path: Path, **changes) -> WriteSdmx:
    fields = {"structure": str(STRUCTURE), "code_dimension": "COMMODITY", "fixed": FIXED, "codes": "all=_T",
              "columns": "all, 01, 02", "path": str(path)}
    return WriteSdmx(**{**fields, **changes})


def test_the_form_help_and_menu():
    check_form(WriteSdmx)
    check_help(WriteSdmx, background_required=True)
    assert WriteSdmx.writes_files and WriteSdmx.topics == ("price-index-compilation",)
    menu = registry("menus").get("official_statistics").obj.entries
    assert menu[-2:] == [None, "WriteSdmx"]
    assert "WriteSdmx" in registry("workspaces").get("official_statistics").obj.tools


def test_pairs_as_the_dialog_takes_them():
    assert pairs("FREQ=M, GEO_PICT=FJ; INDICATOR = IDX\nUNIT=X", "x") == {"FREQ": "M", "GEO_PICT": "FJ",
                                                                         "INDICATOR": "IDX", "UNIT": "X"}
    assert pairs("", "x") == {}
    for bad in ("FREQ", "FREQ=", "=M"):
        with pytest.raises(Exception, match="ID=code"):
            pairs(bad, "other dimensions")


def test_the_recorded_call(tmp_path):
    step = _step(tmp_path / "cpi.xml", format="SDMX-ML 3.0", sender="FJ_BOS", attributes="UNIT_MEASURE=INDEX")
    assert step.written_files() == (str(tmp_path / "cpi.xml"),)
    code = step.to_code()
    assert code.startswith("write_sdmx_file(cpi, structure=")
    assert ("code_dimension='COMMODITY'" in code and "fixed={'FREQ': 'M', 'GEO_PICT': 'FJ', 'INDICATOR': 'IDX'}" in code
            and "attributes={'UNIT_MEASURE': 'INDEX'}" in code and "codes={'all': '_T'}" in code
            and "columns=('all', '01', '02')" in code and "format='ml3'" in code and "sender='FJ_BOS'" in code)
    # the defaults are left out; the sender only goes with SDMX-ML
    plain = _step(tmp_path / "cpi.csv", sender="FJ_BOS", columns="", codes="").to_code()
    assert "format=" not in plain and "sender" not in plain and "columns" not in plain and "codes" not in plain


def test_the_fields_are_checked(tmp_path):
    s = _session()
    if not sdmx_app.sdmx_available():
        pytest.skip("pysdmx is not installed")
    assert WriteSdmx().validate(s) == ["choose the structure message: the office's data structure and code lists "
                                       "(pymetrix never makes one up)",
                                       "name the dimension the table's columns are codes of, e.g. COMMODITY",
                                       "choose the file to write"]
    assert _step(tmp_path / "cpi.xml").validate(s) == ["save SDMX-CSV 1.0 as .csv"]
    assert _step(tmp_path / "cpi.csv", format="SDMX-ML 2.1 (generic)").validate(s) == ["save SDMX-ML 2.1 (generic) as .xml"]
    assert _step(tmp_path / "cpi.csv", fixed="FREQ M").validate(s) == ["other dimensions: write each as ID=code, not 'FREQ M'"]


def test_problems_are_listed_and_nothing_is_written(tmp_path):
    pytest.importorskip("pysdmx")
    pytest.importorskip("lxml")
    s = _session()
    out = tmp_path / "cpi.csv"
    assert _step(out).validate(s) == []
    # every column: 01.1 is not in the code list; quarterly periods for monthly data; an unknown dimension
    problems = _step(out, columns="", fixed="FREQ=Q, GEO_PICT=FJ, INDICATOR=IDX").validate(s)
    assert any("COMMODITY: not in the code list (3 rows): '01.1'" in p for p in problems), problems
    assert any("TIME_PERIOD: period does not match FREQ" in p for p in problems), problems
    assert all(p.startswith("not written, the data do not match Dataflow=SPC:DF_CPI(3.2)") for p in problems)
    assert _step(out, fixed="FREQ=M, REF_AREA=FJ").validate(s) == [
        "Dataflow=SPC:DF_CPI(3.2) has no component 'REF_AREA'; it has FREQ, GEO_PICT, INDICATOR, COMMODITY, "
        "TIME_PERIOD, OBS_VALUE, OBS_STATUS, UNIT_MULT, UNIT_MEASURE, BASE_PER, OBS_COMMENT"]
    assert _step(out, columns="all, 03").validate(s) == ["the table has no column 03"]
    assert _step(out, structure=str(tmp_path / "none.xml")).validate(s)[0].startswith("no structure message at")
    with pytest.raises(DataError, match="not in the code list"):
        _step(out, columns="").run(s)
    assert not out.exists()


@pytest.mark.parametrize("fmt", list(FORMATS))
def test_written_through_the_step_and_read_back(tmp_path, fmt):
    pytest.importorskip("pysdmx")
    pytest.importorskip("lxml")
    from pysdmx.io import get_datasets

    s = _session()
    out = tmp_path / f"cpi{FORMATS[fmt]}"
    s.run(_step(out, format=fmt, attributes="UNIT_MEASURE=INDEX", sender="FJ_BOS"))
    assert s.history[-1].ok and out.exists()
    (ds,) = get_datasets(out, STRUCTURE)
    got = ds.data.astype({"OBS_VALUE": float}).sort_values(["COMMODITY", "TIME_PERIOD"]).reset_index(drop=True)
    assert len(got) == 9 and set(got["COMMODITY"]) == {"_T", "01", "02"}
    assert got.loc[(got.COMMODITY == "_T") & (got.TIME_PERIOD == "2024-03"), "OBS_VALUE"].item() == 101.1
    assert set(got["FREQ"]) == {"M"} and set(got["UNIT_MEASURE"]) == {"INDEX"}
    if fmt.startswith("SDMX-ML"):
        assert "FJ_BOS" in out.read_text(encoding="utf-8")


def test_a_compiled_price_index_and_the_script_replay(tmp_path):
    """The example CPI as compiled (its all-items code `all`), its all-items index and one division written; the recorded script writes the
    same file again."""
    pytest.importorskip("pysdmx")
    pytest.importorskip("lxml")
    from pymetrix_official_stats import PriceIndexSpec, price_index
    from pymetrix_official_stats.datasets import example_classification, example_weights

    s = Session()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s.objects["cpi"] = price_index(PriceIndexSpec(example_classification(), aggregation="young"),
                                       Dataset.example("cpi_quotes_example"), example_weights())
    out = tmp_path / "cpi.csv"
    # the trimmed code list has _T, 01 and 02: the example's food division (01) under the all-items code
    assert _step(out, columns="").validate(s)  # 01.1, 07, ... are not in it
    s.run(_step(out, columns="all, 01"))
    first = out.read_text(encoding="utf-8")
    assert first.splitlines()[0].startswith("DATAFLOW,FREQ,GEO_PICT,INDICATOR,COMMODITY,TIME_PERIOD,OBS_VALUE")
    assert len(first.splitlines()) == 1 + 2 * len(s.objects["cpi"].periods)
    script = s.script()
    assert "from pymetrix_official_stats.sdmx_app import write_sdmx_file" in script
    out.unlink()
    ns = dict(s.initial)
    exec(script, ns)  # noqa: S102 - the script the step recorded writes the file again
    assert out.read_text(encoding="utf-8") == first


def test_a_saved_project_holds_the_step_until_run(tmp_path):
    pytest.importorskip("pysdmx")
    pytest.importorskip("lxml")
    from pymetrix.commands import load_project, save_project

    s = _session()
    out = tmp_path / "cpi.xml"
    s.run(_step(out, format="SDMX-ML 2.1 (structure-specific)"))
    first = out.read_text(encoding="utf-8")
    project = save_project(s, tmp_path / "cpi.pymx")
    out.unlink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        opened = load_project(project)
    held = opened.held()
    assert [type(r.command).__name__ for r in held] == ["WriteSdmx"] and not out.exists()  # opening writes nothing
    assert "cpi.xml" in held[0].note
    done = opened.run_held(held[0])
    assert done.ok and not opened.held()

    def body(text):  # the message's id and prepared time are new each time it is written
        import re

        return re.sub(r"<mes:(ID|Prepared)>[^<]*</mes:\1>", "", text)

    assert body(out.read_text(encoding="utf-8")) == body(first)
    elsewhere = tmp_path / "copy.xml"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        again = load_project(project)
    again.run_held(again.held()[0], str(elsewhere))
    assert body(elsewhere.read_text(encoding="utf-8")) == body(first)


def test_the_call_typed_as_code_is_held_too(tmp_path):
    """write_sdmx_file(...) run as a recorded call, not through the dialog: registered as writing its path
    (register_writing_call), so a saved project holds it as it holds the dialog's step."""
    pytest.importorskip("pysdmx")
    pytest.importorskip("lxml")
    from pymetrix.commands import load_project, save_project
    from pymetrix.commands.session import written_files

    s = _session()
    out = tmp_path / "cpi.csv"
    call = _step(out).to_call()
    assert written_files(call) == (str(out),)
    s.run(call)
    assert type(s.history[-1].command).__name__ == "Call" and out.exists()
    out.unlink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        opened = load_project(save_project(s, tmp_path / "typed.pymx"))
    assert [type(r.command).__name__ for r in opened.held()] == ["Call"] and not out.exists()
    opened.run_held(opened.held()[0])
    assert out.exists()


def test_without_the_sdmx_extra_the_dialog_says_how_to_get_it(tmp_path, monkeypatch):
    monkeypatch.setattr(sdmx_app, "sdmx_available", lambda: False)
    s = _session()
    step = _step(tmp_path / "cpi.csv")
    assert step.validate(s) == [MISSING]
    assert INSTALL in MISSING and "[sdmx]" in MISSING
    with pytest.raises(PluginUnavailable, match=r"pymetrix-official-stats\[sdmx\]"):
        step.run(s)
    assert not (tmp_path / "cpi.csv").exists()
    step.to_code()  # the step still records its Python
