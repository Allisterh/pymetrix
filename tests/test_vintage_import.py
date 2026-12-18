"""Vintages from your own archive (pymetrix.vintage_files.read_vintage_file; Data → Real-time data → Import vintages (real-time
archive)…): long and wide files, CSV and Excel, read into the VintageTables ALFRED gives; every problem named with its
row; the data as of a day, a historical vintage; the archive where vintages are taken (backtests, the nowcast as-of
path, revision analysis); and the dialog: its checks and preview, its code replayed, and the project that keeps a copy
of the file."""

import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Equation, VintageArchive, VintageFileError, VintageTable, backtest, read_vintage_file, revision_analysis
from pymetrix.commands import ImportVintages, Session, load_project, save_project
from pymetrix.testing import check_project, fingerprint
from pymetrix.vintages import as_tables

# a simulated archive of GDP: each release publishes a quarter and revises earlier ones; 2024Q1 is revised twice
GDP = """code,quarter,vintage,value
gdp,2023Q3,2023-10-30,548.0
gdp,2023Q3,2024-01-30,548.6
gdp,2023Q4,2024-01-30,546.0
gdp,2023Q4,2024-04-30,546.8
gdp,2024Q1,2024-04-30,549.9
gdp,2024Q1,2024-07-30,550.7
gdp,2024Q2,2024-07-30,559.6
gdp,2024Q1,2024-10-30,551.1
gdp,2024Q2,2024-10-30,560.5
gdp,2024Q3,2024-10-30,572.4
gdp,2023Q3,2025-01-30,549.2
gdp,2023Q4,2025-01-30,547.1
gdp,2024Q2,2025-01-30,561.0
gdp,2024Q3,2025-01-30,573.8
gdp,2024Q4,2025-01-30,584.3
"""


@pytest.fixture
def gdp_file(tmp_path):
    path = tmp_path / "gdp_vintages.csv"
    path.write_text(GDP, encoding="utf-8")
    return path


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


# -- reading ----------------------------------------------------------------------------------------------------------


def test_a_long_csv_gives_the_vintage_table_of_each_release(gdp_file):
    archive = read_vintage_file(str(gdp_file))
    assert isinstance(archive, VintageArchive) and list(archive) == ["gdp"] and isinstance(archive["gdp"], VintageTable)
    table = archive["gdp"]
    assert [str(d.date()) for d in table.vintage_dates] == ["2023-10-30", "2024-01-30", "2024-04-30", "2024-07-30", "2024-10-30", "2025-01-30"]
    assert table.periods.freqstr.startswith("Q") and list(table.periods.astype(str)) == ["2023Q3", "2023Q4", "2024Q1", "2024Q2", "2024Q3", "2024Q4"]
    v = table.values
    # a release lists only what it published or revised: the rest stands as before
    assert v.loc[pd.Period("2023Q3"), pd.Timestamp("2024-10-30")] == 548.6
    assert np.isnan(v.loc[pd.Period("2024Q1"), pd.Timestamp("2024-01-30")])
    # revised twice; each later vintage is a release too, as in ALFRED (the series as it stood on each release date)
    assert list(table.triangle().loc[pd.Period("2024Q1")].dropna()) == [549.9, 550.7, 551.1, 551.1]
    np.testing.assert_allclose(table.first_release().to_numpy(), [548.0, 546.0, 549.9, 559.6, 572.4, 584.3])
    np.testing.assert_allclose(table.latest().to_numpy(), [549.2, 547.1, 551.1, 561.0, 573.8, 584.3])
    assert archive.warnings == ()


def test_the_columns_are_found_from_the_headers_or_named(tmp_path):
    from pymetrix.vintage_files import infer_columns

    assert infer_columns(["Series_ID", "Observation Date", "Vintage Date", "Value"]) == {
        "series": "Series_ID", "period": "Observation Date", "released": "Vintage Date", "value": "Value"}
    assert infer_columns(["id", "date", "as_of", "value"]) == {"series": "id", "period": "date", "released": "as_of", "value": "value"}
    assert infer_columns(["period", "release", "value"])["series"] is None  # one series
    odd = _write(tmp_path, "odd.csv", "Serie;Ref;Pub;Obs\nunemp;2024-01;2024-02-03;3.9\nunemp;2024-01;2024-03-01;4.0\nunemp;2024-02;2024-03-01;4.1\n")
    with pytest.raises(VintageFileError, match="no period .*released .*value .*column found among Serie, Ref, Pub, Obs"):
        read_vintage_file(str(odd))
    archive = read_vintage_file(str(odd), series="Serie", period="Ref", released="Pub", value="Obs")
    assert archive.provenance["columns"] == {"series": "Serie", "period": "Ref", "released": "Pub", "value": "Obs"}
    assert archive["unemp"].periods.freqstr.startswith("M")
    assert list(archive["unemp"].latest()) == [4.0, 4.1]
    with pytest.raises(VintageFileError, match=r"no column 'Nope' \(value=\)"):
        read_vintage_file(str(odd), series="Serie", period="Ref", released="Pub", value="Nope")
    single = _write(tmp_path, "cpi.csv", "date,release date,value\n2024-03-31,2024-04-10,3.1\n2024-06-30,2024-07-10,2.9\n2024-09-30,2024-10-10,2.7\n")
    one = read_vintage_file(str(single))  # no series column: one series, named after the file; dates: quarters by their spacing
    assert list(one) == ["cpi"] and one["cpi"].periods.freqstr.startswith("Q") and str(one["cpi"].periods[0]) == "2024Q1"
    assert list(read_vintage_file(str(single), name="inflation")) == ["inflation"]
    assert read_vintage_file(str(single), freq="M")["cpi"].periods.freqstr.startswith("M")


def test_period_spellings_and_frequencies(tmp_path):
    spelt = _write(tmp_path, "q.csv", "series,period,released,value\nx,2024-Q1,2024-05-01,1\nx,Q2 2024,2024-08-01,2\nx,2024q3,2024-11-01,3\n")
    assert list(read_vintage_file(str(spelt))["x"].periods.astype(str)) == ["2024Q1", "2024Q2", "2024Q3"]
    monthly = _write(tmp_path, "m.csv", "series,period,released,value\nx,2024M01,2024-02-15,1\nx,2024M02,2024-03-15,2\n")
    assert list(read_vintage_file(str(monthly))["x"].periods.astype(str)) == ["2024-01", "2024-02"]
    years = _write(tmp_path, "y.csv", "series,period,released,value\nx,2022,2023-03-01,1\nx,2023,2024-03-01,2\n")
    assert read_vintage_file(str(years))["x"].periods.freqstr.startswith("Y")
    mixed = _write(tmp_path, "mixed.csv", "series,period,released,value\nx,2024Q1,2024-05-01,1\nx,2024-02,2024-05-01,2\n")
    with pytest.raises(VintageFileError, match="periods of x are written at different frequencies"):
        read_vintage_file(str(mixed))
    with pytest.raises(VintageFileError, match=r"row 3: the period 2024-02 is not a quarter \(freq=Q\)"):
        read_vintage_file(str(mixed), freq="Q")
    two = _write(tmp_path, "two.csv", "series,period,released,value\ngdp,2024Q1,2024-05-01,1\nemp,2024-01,2024-02-05,2\nemp,2024-02,2024-03-05,3\n")
    archive = read_vintage_file(str(two))  # each series at its own frequency
    assert archive["gdp"].periods.freqstr.startswith("Q") and archive["emp"].periods.freqstr.startswith("M")
    with pytest.raises(Exception, match="different frequencies"):
        archive.as_of("2024-06-01")
    assert archive.as_of("2024-06-01", series="emp").names == ["emp"]


def test_excel_long_and_a_real_time_triangle(tmp_path, gdp_file):
    pytest.importorskip("openpyxl")
    long = pd.read_csv(gdp_file)
    long["vintage"] = pd.to_datetime(long["vintage"])  # Excel cells that are dates, not text
    book = tmp_path / "archive.xlsx"
    triangle = read_vintage_file(str(gdp_file))["gdp"].to_frame()  # rows: periods; columns: release dates
    triangle.index.name = "quarter"
    with pd.ExcelWriter(book) as w:
        long.to_excel(w, sheet_name="long", index=False)
        triangle.to_excel(w, sheet_name="gdp")
        (triangle * 2).to_excel(w, sheet_name="gdp2")
    csv = read_vintage_file(str(gdp_file))["gdp"].values
    from_excel = read_vintage_file(str(book))  # the first sheet
    pd.testing.assert_frame_equal(from_excel["gdp"].values, csv)
    assert from_excel.provenance["sheet"] is None and from_excel.provenance["layout"] == "long"
    wide = read_vintage_file(str(book), sheet="gdp")  # told from the headings: release dates
    assert wide.provenance["layout"] == "wide" and list(wide) == ["gdp"]
    pd.testing.assert_frame_equal(wide["gdp"].values, csv)
    with pytest.raises(VintageFileError, match="sheet long: a real-time triangle has a release date heading each column"):
        read_vintage_file(str(book), sheet="all", layout="wide")  # the long sheet is not a triangle
    double = read_vintage_file(str(book), sheet="gdp2", name="double")
    pd.testing.assert_frame_equal(double["double"].values, csv * 2)
    tri = tmp_path / "triangle.csv"
    triangle.to_csv(tri)
    pd.testing.assert_frame_equal(read_vintage_file(str(tri))["triangle"].values, csv)


def test_every_sheet_a_series(tmp_path, gdp_file):
    pytest.importorskip("openpyxl")
    triangle = read_vintage_file(str(gdp_file))["gdp"].to_frame()
    book = tmp_path / "triangles.xlsx"
    with pd.ExcelWriter(book) as w:
        triangle.to_excel(w, sheet_name="gdp")
        (triangle / 10).to_excel(w, sheet_name="cons")
    archive = read_vintage_file(str(book), sheet="all")
    assert sorted(archive) == ["cons", "gdp"] and archive.provenance["layout"] == "wide"
    np.testing.assert_allclose(archive["cons"].latest().to_numpy(), archive["gdp"].latest().to_numpy() / 10)


# -- the checks: each problem named with its row ---------------------------------------------------------------------


BAD = """series,period,release,value
gdp,2024Q1,2024-04-30,1
gdp,2024Q1,2024-04-30,2
gdp,2024Q5,2024-07-30,3
gdp,2024Q2,soon,4
gdp,2024Q2,2024-07-30,abc
,2024Q2,2024-07-30,5
gdp,,2024-07-30,5
gdp,2024Q3,,5
"""


def test_each_error_is_named_with_its_row(tmp_path):
    bad = _write(tmp_path, "bad.csv", BAD)
    with pytest.raises(VintageFileError) as caught:
        read_vintage_file(str(bad))
    text = str(caught.value)
    assert text.startswith("bad.csv: 7 problems")
    for expected in ("rows 2 and 3: gdp 2024Q1 released 2024-04-30 has two values, 1 and 2",
                     "row 4: the period '2024Q5' cannot be read", "row 5: the release date 'soon' cannot be read",
                     "row 6: the value 'abc' is not a number", "row 7: no series", "row 8: no period", "row 9: no release date"):
        assert expected in text, expected
    from pymetrix.vintage_files import check

    archive, errors, _, _ = check(bad.read_bytes(), str(bad))
    assert archive is None and len(errors) == 7


def test_warnings_are_kept_and_the_import_goes_ahead(tmp_path):
    odd = _write(tmp_path, "odd.csv", "series,period,release,value\ngdp,2024Q1,2024-04-30,1\ngdp,2024Q1,2024-04-30,1\n"
                                      "gdp,2024Q2,2024-05-15,2\ngdp,2024Q3,2024-10-30,.\ngdp,2024Q3,2024-11-30,3\n")
    archive = read_vintage_file(str(odd))
    assert archive.warnings[0] == "1 repeated row (the same series, period, release and value) read once"
    assert "row 4: gdp 2024Q2 released 2024-05-15, before the period ends (2024-06-30)" in archive.warnings
    assert "row 5: gdp 2024Q3 released 2024-10-30 has no value; left out" in archive.warnings
    assert archive.provenance["counts"]["warnings"] == 3 and archive.provenance["counts"]["observations"] == 3
    report = str(archive.report())
    assert "SHA-256" in report and "before the period ends" in report


def test_provenance_records_the_file_its_hash_and_the_columns(gdp_file):
    import hashlib

    archive = read_vintage_file(str(gdp_file))
    p = archive.provenance
    assert p["file"] == str(gdp_file) and p["sha256"] == hashlib.sha256(gdp_file.read_bytes()).hexdigest()
    assert p["columns"] == {"series": "code", "period": "quarter", "released": "vintage", "value": "value"}
    assert p["counts"] == {"rows": 15, "observations": 15, "series": 1, "releases": 6, "warnings": 0, "errors": 0, "periods": 6}
    assert p["freq"] == {"gdp": "Q"} and p["layout"] == "long"
    assert archive["gdp"].source.startswith("gdp_vintages.csv (vintage file, SHA-256 " + p["sha256"][:12])
    assert "file" in str(archive.summary()) or "gdp_vintages.csv" in str(archive.summary())


# -- as of a day: a historical vintage --------------------------------------------------------------------------------


def test_as_of_takes_the_latest_release_on_or_before_the_day(gdp_file):
    archive = read_vintage_file(str(gdp_file))
    q1 = pd.Period("2024Q1")
    assert archive.as_of("2024-04-29").frame["gdp"].get(q1) is None or np.isnan(archive.as_of("2024-04-29").frame["gdp"][q1])
    assert archive.as_of("2024-04-30").frame["gdp"][q1] == 549.9  # the release day itself counts
    assert archive.as_of("2024-07-29").frame["gdp"][q1] == 549.9
    assert archive.as_of("2024-08-15").frame["gdp"][q1] == 550.7
    assert archive.as_of("2025-06-01").frame["gdp"][q1] == 551.1
    aug = archive.as_of("2024-08-15")
    assert list(aug.frame["gdp"].round(1).iloc[:4]) == [548.6, 546.8, 550.7, 559.6]
    assert aug.frame["gdp"].iloc[4:].isna().all()  # 2024Q3 and 2024Q4: not yet released
    before = archive.as_of("2020-01-01")
    assert before.frame["gdp"].isna().all() and before.meta.vintage["vintages"] == {"gdp": None}
    pd.testing.assert_series_equal(archive.latest().frame["gdp"], archive["gdp"].latest().rename("gdp").rename_axis("time"),
                                   check_freq=False)


def test_the_as_of_data_record_a_historical_vintage_from_the_file(gdp_file):
    from pymetrix.nowcast import cutoff_text
    from pymetrix.views import _vintage_text, dataset_overview

    archive = read_vintage_file(str(gdp_file))
    aug = archive.as_of("2024-08-15")
    request = aug.meta.vintage
    assert request["policy"] == "as_of" and request["date"] == "2024-08-15" and request["vintages"] == {"gdp": "2024-07-30"}
    assert request["file"] == str(gdp_file) and request["sha256"] == archive.provenance["sha256"]
    assert cutoff_text(request) == "Data as published on 2024-08-15: historical vintage from gdp_vintages.csv"
    assert _vintage_text(request) == "as published on 2024-08-15 (historical vintage from gdp_vintages.csv)"
    overview = dataset_overview(aug, "aug")
    assert "as published on 2024-08-15 (historical vintage from gdp_vintages.csv)" in str(overview)
    assert aug.variables["gdp"].vintage.released.isoformat() == "2024-07-30"
    # the nowcast as-of path on top: masked within the historical vintage, which it names
    known = aug.as_of("2024-08-15")
    assert known.meta.vintage["policy"] == "masked" and known.meta.vintage["from"]["policy"] == "as_of"
    assert "in the vintage published on 2024-08-15" in cutoff_text(known.meta.vintage)
    # a VintageTable's own as-of dataset is recorded the same way
    assert archive["gdp"].to_dataset("2024-08-15").meta.vintage["policy"] == "as_of"


# -- where vintages are taken ----------------------------------------------------------------------------------------


def _quarters(n=40, start="2010Q1"):
    idx = pd.period_range(start, periods=n, freq="Q")
    y = 101.0 + np.arange(n) + np.random.default_rng(0).normal(0, 1, n)
    return idx, y


def test_a_backtest_from_the_archive(tmp_path):
    """Each release 30 days after its quarter publishes that quarter and revises the one before by 0.5."""
    idx, y = _quarters()
    rows = []
    for i, p in enumerate(idx):
        day = (p.end_time.normalize() + pd.Timedelta(days=30)).date()
        rows.append(("y", str(p), day, y[i] - 0.5))
        if i:
            rows.append(("y", str(idx[i - 1]), day, y[i - 1]))
    path = tmp_path / "y.csv"
    pd.DataFrame(rows, columns=["series", "period", "released", "value"]).to_csv(path, index=False)
    archive = read_vintage_file(str(path))
    latest = archive.latest()
    vintages = archive.at_origins(("2015Q4", "2017Q4"), days=45)
    first = vintages[pd.Period("2015Q4")]
    assert first.frame["y"].last_valid_index() == pd.Period("2015Q4") and first.frame["y"]["2015Q4"] == y[23] - 0.5
    result = backtest(Equation("y ~ y[-1]").fit(latest), latest, ("2015Q4", "2017Q4"), horizon=2, vintages=vintages)
    assert len(result.errors) == 18 and np.isfinite(result.errors["error"]).all()
    assert result.provenance.vintage_request["origins"]["2015Q4"]["policy"] == "as_of"


def test_the_archive_where_vintage_tables_are_taken(tmp_path):
    from pymetrix import Bridge, ReleaseCalendar, nowcast_backtest

    q = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)")
    y = q.frame["y"]
    v = pd.DataFrame({"2022-11-15": (y * 1.02).where(y.index <= pd.Period("2022Q3")), "2023-05-01": (y * 1.01).where(y.index <= pd.Period("2023Q1")),
                      "2023-08-01": (y * 0.99).where(y.index <= pd.Period("2023Q2")), "2023-11-01": y})
    table = VintageTable("y", v)
    long = v.stack().rename("value").reset_index()
    long.columns = ["period", "released", "value"]
    long["period"] = long["period"].astype(str)
    path = tmp_path / "y.csv"
    long.to_csv(path, index=False)
    archive = read_vintage_file(str(path))
    pd.testing.assert_frame_equal(archive["y"].values, table.values)
    assert list(as_tables(archive)) == ["y"] and list(as_tables([archive])) == ["y"]
    short = dict(days=(-40, 0), step=40, benchmark=None)
    direct = nowcast_backtest(Bridge("gy ~ gr"), q, m, "gy", ("2023Q1", "2023Q2"), vintages=table, outturn="first", **short)
    from_file = nowcast_backtest(Bridge("gy ~ gr"), q, m, "gy", ("2023Q1", "2023Q2"), vintages=archive, outturn="first", **short)
    for column in ("nowcast", "actual"):  # the same vintage each day, and the same first releases scored against
        np.testing.assert_allclose(from_file.nowcasts[column].to_numpy(float), direct.nowcasts[column].to_numpy(float))
    assert from_file.nowcasts["actual"].notna().any()
    assert revision_analysis(archive).variable == "y"  # an archive of one series
    cal = ReleaseCalendar.from_vintages(archive)
    assert cal.release_date("y", "2023Q1") == pd.Timestamp("2023-05-01")


# -- the dialog ------------------------------------------------------------------------------------------------------


def test_the_dialog_checks_previews_and_records_code_that_replays(gdp_file, tmp_path):
    s = Session()
    assert ImportVintages("").validate(s) == ["choose the file of vintages"]
    assert ImportVintages(str(tmp_path / "nowhere.csv")).validate(s) == [f"no file {str(tmp_path / 'nowhere.csv')!r}"]
    assert ImportVintages(str(gdp_file), when="soon").validate(s) == ["the day is a date such as 2025-02-15, not 'soon'"]
    assert ImportVintages(str(gdp_file), dataset="vintages").validate(s) == ["the vintages and the as-of data need different names"]
    bad = _write(tmp_path, "bad.csv", BAD)
    problems = ImportVintages(str(bad)).validate(s)
    assert len(problems) == 7 and "row 6: the value 'abc' is not a number" in problems
    preview = ImportVintages(str(bad)).preview_rows(s)
    assert not preview["ok"] and preview["marks"] == ["error"] * 7 and preview["summary"].startswith("7 problems in the file")

    cmd = ImportVintages(str(gdp_file), when="2024-08-15", dataset="aug")
    assert cmd.validate(s) == []
    assert ImportVintages.guess_fields({"path": str(gdp_file)}) == {"series": "code", "period": "quarter", "released": "vintage", "value": "value"}
    preview = cmd.preview_rows(s)
    assert preview["ok"] and preview["headings"] == ["period", "gdp"]
    assert preview["rows"][2] == ("2024Q1", "550.7") and preview["rows"][4] == ("2024Q3", "")
    assert "series ← code" in preview["summary"] and "As of 2024-08-15 (historical vintage): gdp from the release of 2024-07-30" in preview["summary"]
    assert cmd.to_code() == f"vintages = read_vintage_file({str(gdp_file)!r})\naug = vintages.as_of('2024-08-15')"
    mapped = ImportVintages(str(gdp_file), series="code", period="quarter", released="vintage", value="value", freq="Q", name="v")
    assert mapped.to_code() == (f"v = read_vintage_file({str(gdp_file)!r}, series='code', period='quarter', released='vintage', "
                                "value='value', freq='Q')")
    archive = s.run(cmd)
    assert isinstance(s["vintages"], VintageArchive) and s["aug"].meta.vintage["policy"] == "as_of"
    direct = read_vintage_file(str(gdp_file))
    assert fingerprint(s["vintages"]) == fingerprint(direct)
    assert fingerprint(s["aug"]) == fingerprint(direct.as_of("2024-08-15"))
    fresh = Session()
    fresh.run_code(cmd.to_code())  # the generated code, run in a fresh session, gives the same objects
    assert fingerprint(fresh["vintages"]) == fingerprint(archive) and fingerprint(fresh["aug"]) == fingerprint(s["aug"])
    assert "read_vintage_file" in s.script()


def test_the_project_keeps_a_copy_of_the_file(gdp_file, tmp_path):
    check_project(Session(), ImportVintages(str(gdp_file), when="2024-08-15", dataset="aug"), tmp_path)
    moved = tmp_path / "moved.csv"
    shutil.copy(gdp_file, moved)
    s = Session()
    s.run(ImportVintages(str(moved), when="2024-08-15", dataset="aug"))
    path = save_project(s, tmp_path / "vintages.pymx")
    import zipfile

    with zipfile.ZipFile(path) as z:
        kept = [n for n in z.namelist() if n.startswith("opened/")]
        assert len(kept) == 1 and z.read(kept[0]) == moved.read_bytes()
    os.remove(moved)  # the project opens without the file, from its copy
    reopened = load_project(path)
    assert reopened.history[-1].ok
    assert fingerprint(reopened["vintages"]) == fingerprint(s["vintages"]) and fingerprint(reopened["aug"]) == fingerprint(s["aug"])
    assert reopened["aug"].meta.vintage["sha256"] == s["aug"].meta.vintage["sha256"]
    assert reopened.script() == s.script()


def test_the_dialog_is_in_the_data_menu_with_help_and_next_steps(gdp_file):
    from pymetrix.commands import COMMANDS
    from pymetrix.commands.menus import menu_order
    from pymetrix.help import topic
    from pymetrix.ui.next_steps import steps_for

    paths = {info.cls.__name__: path for info, path in menu_order(list(COMMANDS.values()))}
    assert paths["ImportVintages"] == "Data → Real-time data → Import vintages (real-time archive)…"
    words = paths["ImportVintages"].lower() + " " + topic("vintage-archives").title.lower()
    for word in ("vintage", "real-time", "release", "archive", "import vintages"):
        assert word in words, word
    assert "read_vintage_file" in topic("vintage-archives").text and "Import vintages" in topic("real-time-data").text
    archive = read_vintage_file(str(gdp_file))
    assert [cls.__name__ for _, cls, _, _ in steps_for(archive)] == ["BacktestNowcasts", "AnalyseRevisions"]
    from pymetrix.commands import AnalyseRevisions

    s = Session()
    s.objects["vintages"] = archive
    assert AnalyseRevisions("vintages").validate(s) == []


def test_the_qt_dialog_fills_the_columns_and_previews(gdp_file, tmp_path):
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from pymetrix.ui.qt import command_dialog

    dialog = command_dialog(ImportVintages, Session())
    dialog.editors["path"].set(str(gdp_file))
    dialog.refresh_guesses()
    assert {k: dialog.editors[k].get() for k in ("series", "period", "released", "value")} == {
        "series": "code", "period": "quarter", "released": "vintage", "value": "value"}
    dialog.editors["when"].set("2024-08-15")
    dialog.refresh_rows_preview()
    assert dialog.rows_preview.rowCount() == 6 and dialog.rows_preview.item(2, 1).text() == "550.7"
    assert dialog.rows_note.text().startswith("Preview: Columns: series ← code")
    assert dialog.ok_gate is not None
    dialog.editors["path"].set(str(_write(tmp_path, "bad.csv", BAD)))
    dialog.refresh_guesses()
    dialog.refresh_rows_preview()
    assert dialog.rows_note.text().startswith("7 problems in the file") and dialog.rows_preview.rowCount() == 7
    dialog.editors["path"].set(str(_write(tmp_path, "routput.csv", RTDSM_Q)))  # a Philadelphia Fed file
    for field in ("series", "period", "released", "value"):
        dialog.editors[field].set("")
    dialog.editors["when"].set("2000-03-01")
    dialog.refresh_guesses()
    dialog.refresh_rows_preview()
    assert dialog.rows_note.text().startswith("Preview: Philadelphia Fed real-time triangle (RTDSM), mnemonics ROUTPUT")
    assert dialog.rows_preview.item(0, 1).text() == "100.5"


# -- Philadelphia Fed Real-Time Data Set for Macroeconomists (RTDSM) files ---------------------------------------------

# simulated RTDSM triangles: vintages 1999Q4 (99 -> 1999), 2000Q1 and 2005Q1 (00 and 05 -> 2000s: the two-digit-year
# pivot), revisions, #N/A and blank cells; and monthly CPI vintages
RTDSM_Q = """DATE,ROUTPUT99Q4,ROUTPUT00Q1,ROUTPUT05Q1
1999:Q2,100.0,100.5,101.0
1999:Q3,102.0,102.4,#N/A
1999:Q4,#N/A,103.0,103.6
2004:Q4,,,110.0
"""
RTDSM_M = """DATE,CPI99M11,CPI99M12,CPI00M01
1999M09,166.0,166.1,166.1
1999M10,166.5,166.6,166.7
1999M11,#N/A,167.0,167.2
1999M12,#N/A,#N/A,167.8
"""


def test_a_philadelphia_fed_triangle_is_told_from_its_headings(tmp_path):
    path = _write(tmp_path, "routput.csv", RTDSM_Q)
    archive = read_vintage_file(str(path))
    assert list(archive) == ["routput"] and archive.provenance["layout"] == "rtdsm"
    table = archive["routput"]
    # quarterly vintages dated the 15th of the quarter's middle month; 99 -> 1999, 00 and 05 -> 2000 and 2005
    assert [str(d.date()) for d in table.vintage_dates] == ["1999-11-15", "2000-02-15", "2005-02-15"]
    assert list(table.periods.astype(str)) == ["1999Q2", "1999Q3", "1999Q4", "2004Q4"]
    v = table.values
    assert list(v.loc[pd.Period("1999Q2")]) == [100.0, 100.5, 101.0]  # revised in each vintage
    assert np.isnan(v.loc[pd.Period("1999Q3"), pd.Timestamp("2005-02-15")])  # #N/A: missing in that vintage, not carried
    assert np.isnan(v.loc[pd.Period("1999Q4"), pd.Timestamp("1999-11-15")]) and archive.warnings == ()
    p = archive.provenance
    assert p["series ids"] == {"routput": "ROUTPUT"} and p["rtdsm"]["two-digit year pivot"] == 65
    assert (p["rtdsm"]["vintage_day"], p["rtdsm"]["vintage_month"]) == (15, 2)
    assert "day 15 of month 2 of its quarter" in p["vintage dates"] and "65-99 are 1965-1999" in p["vintage dates"]
    assert "Philadelphia Fed real-time triangle (RTDSM)" in str(archive.report())
    # as of a day: the vintage in force
    assert archive.as_of("2000-02-14").frame["routput"]["1999Q2"] == 100.0
    assert archive.as_of("2000-02-15").frame["routput"]["1999Q2"] == 100.5
    assert np.isnan(archive.as_of("2000-03-01").frame["routput"]["2004Q4"])
    assert archive.as_of("2006-01-01").frame["routput"]["2004Q4"] == 110.0
    assert archive.as_of("2006-01-01").variables["routput"].source_key == "ROUTPUT"
    # the convention can be changed, and the layout named
    first = read_vintage_file(str(path), layout="philadelphia", vintage_day=1, vintage_month=1)
    assert [str(d.date()) for d in first["routput"].vintage_dates] == ["1999-10-01", "2000-01-01", "2005-01-01"]
    assert read_vintage_file(str(path), layout="rtdsm", name="gdp").series == ["gdp"]
    with pytest.raises(VintageFileError, match="a heading such as ROUTPUT65Q4"):
        read_vintage_file(str(_write(tmp_path, "plain.csv", "DATE,2024-04-30\n2024Q1,1\n")), layout="rtdsm")


def test_monthly_vintages_and_a_whole_rtdsm_workbook(tmp_path):
    pytest.importorskip("openpyxl")
    quarterly = _write(tmp_path, "routput.csv", RTDSM_Q)
    monthly = _write(tmp_path, "cpi.csv", RTDSM_M)
    cpi = read_vintage_file(str(monthly))
    assert cpi["cpi"].periods.freqstr.startswith("M")
    assert [str(d.date()) for d in cpi["cpi"].vintage_dates] == ["1999-11-15", "1999-12-15", "2000-01-15"]
    dec = cpi.as_of("1999-12-20").frame["cpi"]
    assert dec.iloc[:3].tolist() == [166.1, 166.6, 167.0] and np.isnan(dec.iloc[3])
    book = tmp_path / "rtdsm.xlsx"
    with pd.ExcelWriter(book) as w:  # a sheet per variable, #N/A as text
        pd.read_csv(quarterly, dtype=str, keep_default_na=False).to_excel(w, sheet_name="ROUTPUT", index=False)
        pd.read_csv(monthly, dtype=str, keep_default_na=False).to_excel(w, sheet_name="CPI", index=False)
    archive = read_vintage_file(str(book), sheet="all")
    assert sorted(archive) == ["cpi", "routput"]
    assert archive.provenance["rtdsm"]["mnemonics"] == {"routput": "ROUTPUT", "cpi": "CPI"}
    pd.testing.assert_frame_equal(archive["routput"].values, read_vintage_file(str(quarterly))["routput"].values)
    pd.testing.assert_frame_equal(archive["cpi"].values, cpi["cpi"].values)
    assert archive.as_of("2000-01-20", series="cpi").frame["cpi"]["1999-12"] == 167.8


def test_the_dialog_reads_a_philadelphia_fed_file(tmp_path):
    from pymetrix.forms import form_spec

    path = _write(tmp_path, "routput.csv", RTDSM_Q)
    s = Session()
    assert ImportVintages.guess_fields({"path": str(path)}) == {}  # a triangle: no columns to choose
    cmd = ImportVintages(str(path), when="2000-03-01", dataset="q1")
    assert cmd.validate(s) == []
    preview = cmd.preview_rows(s)
    assert preview["ok"] and preview["headings"] == ["period", "routput"] and preview["rows"][0] == ("1999Q2", "100.5")
    assert preview["summary"].startswith("Philadelphia Fed real-time triangle (RTDSM), mnemonics ROUTPUT; quarterly vintages "
                                         "dated day 15 of month 2 of the quarter")
    assert "routput from the release of 2000-02-15" in preview["summary"]
    assert cmd.to_code() == f"vintages = read_vintage_file({str(path)!r})\nq1 = vintages.as_of('2000-03-01')"
    shifted = ImportVintages(str(path), layout="rtdsm", vintage_day=1, vintage_month=1)
    assert shifted.to_code() == f"vintages = read_vintage_file({str(path)!r}, layout='rtdsm', vintage_day=1, vintage_month=1)"
    check_project(s, cmd, tmp_path)
    layout = next(f for f in form_spec(ImportVintages) if f.name == "layout")
    assert layout.display("rtdsm") == "Philadelphia Fed real-time triangle (RTDSM)"
