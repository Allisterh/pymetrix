"""The Philadelphia Fed's Real-Time Data Set for Macroeconomists (philly://): vintage names to dates, missing values in
early vintages, read_vintages' table shaped as ALFRED's, the cache by ALFRED's rules, one vintage through Dataset.read,
and a real-time backtest on its vintages. The workbooks are small ones written here with openpyxl in the layout of the
RTDSM's (a DATE column, then a column per vintage named ROUTPUT65Q4...; #N/A where a vintage has no value): never the
network."""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("openpyxl")

from pymetrix import Bridge, Dataset, connectors, nowcast_backtest
from pymetrix.errors import SpecificationError
from pymetrix.ext import philly
from pymetrix.vintages import (
    VintageTable,
    clear_vintage_cache,
    read_vintages,
    vintage_cache_dir,
    vintage_cache_info,
)

NA = "#N/A"


def _workbook(header, rows) -> bytes:
    import openpyxl

    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(header)
    for row in rows:
        sheet.append(row)
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


# real output: three quarterly vintages, each adding a quarter and revising the last; the first goes back only to
# 1965Q2 (its 1965Q1 is #N/A), and a vintage of the 2000s (00Q1) shows a two-digit year after 1999
ROUTPUT = _workbook(
    ["DATE", "ROUTPUT65Q4", "ROUTPUT66Q1", "ROUTPUT66Q2", "ROUTPUT00Q1"],
    [["1965:Q1", NA, 600.0, 601.0, 3000.0],
     ["1965:Q2", 610.0, 611.0, 612.0, 3050.0],
     ["1965:Q3", 620.0, 622.0, 623.0, 3100.0],
     ["1965:Q4", NA, 630.0, 633.0, 3150.0],
     ["1966:Q1", NA, NA, 640.0, 3200.0]])
# payroll employment: monthly data, monthly vintages, a month written M1 or M01
EMPLOY = _workbook(
    ["DATE", "EMPLOY98M11", "EMPLOY98M12", "EMPLOY99M01"],
    [["1998:09", 125000.0, 125010.0, 125020.0],
     ["1998:10", 125200.0, 125230.0, 125240.0],
     ["1998:11", NA, 125500.0, 125520.0],
     ["1998:12", NA, NA, 125800.0]])


@pytest.fixture()
def bank(monkeypatch, tmp_path):
    """The Bank's workbooks answered from those above; the URLs asked for."""
    from pymetrix.ext import connectors as ext

    books = {philly.workbook_url("ROUTPUT", "Q", "Q"): ROUTPUT, philly.workbook_url("EMPLOY", "M", "M"): EMPLOY}
    asked: list[str] = []

    def fake(url: str) -> bytes:
        asked.append(url)
        if url in books:
            return books[url]
        raise ConnectionError(f"HTTP 404 Not Found ({url})")

    monkeypatch.setattr(ext, "_get", fake)
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    yield asked
    connectors.configure_cache(enabled=True)


# -- vintage names and dates ------------------------------------------------------------------------------------------


def test_a_vintage_name_maps_to_the_15th_of_its_middle_month_or_its_month():
    assert philly.vintage_date("1965Q4") == pd.Timestamp("1965-11-15")
    assert philly.vintage_date("ROUTPUT65Q4", "ROUTPUT") == pd.Timestamp("1965-11-15")
    assert [philly.vintage_date(f"1998Q{q}") for q in range(1, 5)] == [pd.Timestamp(d) for d in
                                                                       ("1998-02-15", "1998-05-15", "1998-08-15", "1998-11-15")]
    assert philly.vintage_date("1998M11") == pd.Timestamp("1998-11-15")
    assert philly.vintage_date("EMPLOY98M11", "EMPLOY") == pd.Timestamp("1998-11-15")
    assert philly.vintage_date("EMPLOY99M1", "EMPLOY") == philly.vintage_date("EMPLOY99M01", "EMPLOY") == pd.Timestamp("1999-01-15")
    # two digits: the 1900s when later than this year's last two, the 2000s otherwise
    assert philly.vintage_label("ROUTPUT00Q1", "ROUTPUT") == pd.Period("2000Q1")
    assert philly.vintage_label("ROUTPUT24Q3", "ROUTPUT") == pd.Period("2024Q3")
    assert philly.vintage_label("ROUTPUT99Q4", "ROUTPUT") == pd.Period("1999Q4")
    assert philly.vintage_label("2020-04") == pd.Period("2020-04", freq="M")
    for bad in ("1998Q5", "1998M13", "ROUTPUT", "nonsense"):
        with pytest.raises(SpecificationError):
            philly.vintage_label(bad, "ROUTPUT")


def test_a_workbook_with_missing_values_in_early_vintages():
    frame = philly.parse_workbook(ROUTPUT, "ROUTPUT")
    assert list(frame.columns) == ["1965Q4", "1966Q1", "1966Q2", "2000Q1"]
    assert list(frame.index.astype(str)) == ["1965Q1", "1965Q2", "1965Q3", "1965Q4", "1966Q1"]
    assert np.isnan(frame.loc["1965Q1", "1965Q4"]) and frame.loc["1965Q2", "1965Q4"] == 610.0  # history starts later
    assert frame["1965Q4"].isna().sum() == 3 and frame["1966Q1"].isna().sum() == 1 and not frame["1966Q2"].isna().any()
    monthly = philly.parse_workbook(EMPLOY, "EMPLOY")
    assert list(monthly.columns) == ["1998-11", "1998-12", "1999-01"] and monthly.index.freqstr == "M"
    with pytest.raises(SpecificationError, match="names no vintage"):
        philly.parse_workbook(_workbook(["DATE", "OTHER65Q4"], [["1965:Q1", 1.0]]), "ROUTPUT")


# -- read_vintages ------------------------------------------------------------------------------------------------------


def test_read_vintages_gives_alfreds_shape(bank):
    rgdp = read_vintages("philly://ROUTPUT")
    assert bank == [philly.workbook_url("ROUTPUT", "Q", "Q")] and "routputqvqd.xlsx" in bank[0]
    assert isinstance(rgdp, VintageTable) and rgdp.variable == "routput"
    v = rgdp.values
    assert isinstance(v.index, pd.PeriodIndex) and v.index.name == "period" and v.columns.name == "vintage"
    assert isinstance(v.columns, pd.DatetimeIndex)
    assert [str(d.date()) for d in rgdp.vintage_dates] == ["1965-11-15", "1966-02-15", "1966-05-15", "2000-02-15"]
    assert rgdp.first_release().tolist()[:5] == [600.0, 610.0, 620.0, 630.0, 640.0]
    assert [str(d.date()) for d in rgdp.first_release_dates()] == ["1966-02-15", "1965-11-15", "1965-11-15", "1966-02-15", "1966-05-15"]
    assert rgdp.release(2).tolist()[1:3] == [611.0, 622.0]
    assert rgdp.as_of("1966-03-01").tolist()[:4] == [600.0, 611.0, 622.0, 630.0] and np.isnan(rgdp.as_of("1966-03-01").iloc[4])
    assert rgdp.as_of("1965-11-14").isna().all() and rgdp.vintage_on("1966-05-15") == pd.Timestamp("1966-05-15")
    assert "Federal Reserve Bank of Philadelphia" in rgdp.source and "1965Q4 to 2000Q1" in rgdp.source
    assert "base year of the vintage" in rgdp.units and "Federal Reserve Bank of Philadelphia" in rgdp.license
    assert any(n.startswith("Terms:") for n in rgdp.summary().notes)
    # growth within each vintage, and the revision triangle, as for ALFRED's tables
    growth = rgdp.transform("400*dlog")
    assert growth.license == rgdp.license and growth.units.startswith("400*dlog of")
    assert growth.values.loc["1965Q3", pd.Timestamp("1965-11-15")] == pytest.approx(400 * np.log(620 / 610))
    assert rgdp.triangle().loc["1965Q3"].tolist() == [620.0, 622.0, 623.0, 3100.0]
    # a monthly variable's monthly vintages, and the start and end kept
    emp = read_vintages("philly://EMPLOY?vintages=monthly", start="1998-10")
    assert "employmvmd.xlsx" in bank[-1] and emp.variable == "employ" and str(emp.periods[0]) == "1998-10"
    assert [str(d.date()) for d in emp.vintage_dates] == ["1998-11-15", "1998-12-15", "1999-01-15"]
    assert emp.units.startswith("thousands")


def test_chosen_days_a_list_and_what_is_refused(bank):
    rgdp = read_vintages("philly://ROUTPUT", vintages=["1966-03-01", "1965-12-01", "1965-01-01"])
    assert [str(d.date()) for d in rgdp.vintage_dates] == ["1965-01-01", "1965-12-01", "1966-03-01"]
    assert rgdp.values[pd.Timestamp("1965-01-01")].isna().all()  # before the first vintage
    assert rgdp.values[pd.Timestamp("1965-12-01")].tolist()[1:3] == [610.0, 620.0]  # 1965Q4's vintage
    assert rgdp.values[pd.Timestamp("1966-03-01")].tolist()[:4] == [600.0, 611.0, 622.0, 630.0]  # 1966Q1's
    both = read_vintages(["philly://ROUTPUT", "philly://EMPLOY?vintages=monthly"])
    assert set(both) == {"routput", "employ"}
    with pytest.raises(SpecificationError, match="quarterly or monthly"):
        read_vintages("philly://ROUTPUT?vintages=weekly")
    with pytest.raises(SpecificationError, match="one RTDSM variable"):
        read_vintages("philly://ROUTPUT,RCON")
    from pymetrix.vintages import VintageError

    with pytest.raises(VintageError, match="404"):
        read_vintages("philly://NOPE", cache=False)


def test_the_cache_follows_alfreds_rules(bank):
    first = read_vintages("philly://ROUTPUT")
    again = read_vintages("philly://ROUTPUT")
    assert len(bank) == 1 and not first.cached and "cached copy of the Philadelphia Fed's workbook" in again.cached
    pd.testing.assert_frame_equal(first.values, again.values)
    info = vintage_cache_info()
    assert list(info["series"]) == ["philly://ROUTPUT"] and info["realtime_end"].iloc[0] == "9999-12-31"
    assert not info["final"].iloc[0] and info["observations"].iloc[0] == int(first.values.notna().sum().sum())  # every period has a value
    # chosen days all past: a copy used for good
    past = read_vintages("philly://ROUTPUT", vintages=["1966-03-01"])
    assert len(bank) == 2 and bool(vintage_cache_info().set_index("realtime_end").loc["1966-03-01", "final"])
    assert read_vintages("philly://ROUTPUT", vintages=["1966-03-01"]).cached and len(bank) == 2
    pd.testing.assert_frame_equal(past.values, read_vintages("philly://ROUTPUT", vintages=["1966-03-01"]).values)
    read_vintages("philly://ROUTPUT", refresh=True)
    assert len(bank) == 3
    read_vintages("philly://ROUTPUT", cache=False)
    assert len(bank) == 4
    assert clear_vintage_cache(series="philly://ROUTPUT") == 2 and not list(vintage_cache_dir().glob("*.json"))


# -- Dataset.read ---------------------------------------------------------------------------------------------------------


def test_dataset_read_takes_one_vintage_or_the_latest(bank):
    latest = Dataset.read("philly://ROUTPUT")
    assert latest.names == ["routput"] and latest.frame["routput"].tolist() == [3000.0, 3050.0, 3100.0, 3150.0, 3200.0]
    var = latest.variables["routput"]
    assert str(var.vintage.released) == "2000-02-15" and var.units.startswith("billions") and "2000Q1" in var.source
    assert "Federal Reserve Bank of Philadelphia" in latest.meta.license and latest.meta.vintage["policy"] == "latest"
    one = Dataset.read("philly://ROUTPUT?vintage=1966Q1")
    assert one.frame["routput"].dropna().tolist() == [600.0, 611.0, 622.0, 630.0]
    assert one.meta.vintage == {"policy": "as_of", "date": "1966-02-15", "rtdsm_vintage": "1966Q1"}
    assert str(one.variables["routput"].vintage.released) == "1966-02-15"
    early = Dataset.read("philly://ROUTPUT", vintage="1965Q4")  # missing early values are left out, not zero
    assert early.frame["routput"].dropna().tolist() == [610.0, 620.0] and str(early.frame.index[0]) == "1965Q2"
    by_day = Dataset.read("philly://ROUTPUT", vintage="1966-04-30")  # the vintage in force that day
    assert by_day.meta.vintage["rtdsm_vintage"] == "1966Q1"
    month = Dataset.read("philly://EMPLOY?vintage=1998M12")  # a monthly label: the monthly vintages' workbook
    assert "employmvmd.xlsx" in bank[-1] and month.frame["employ"].dropna().tolist() == [125010.0, 125230.0, 125500.0]
    with pytest.raises(SpecificationError, match="no vintage 1970Q1"):
        Dataset.read("philly://ROUTPUT?vintage=1970Q1")
    with pytest.raises(SpecificationError, match="no RTDSM vintage"):
        Dataset.read("philly://ROUTPUT", vintage="1960-01-01")
    with pytest.raises(SpecificationError, match="two different vintages"):
        Dataset.read("philly://ROUTPUT?vintage=1966Q1", vintage="1965Q4")
    from pymetrix.io.registry import connectors as registered

    assert registered()["philly"].vintage and "ROUTPUT" in registered()["philly"].codes


# -- a real-time backtest on the RTDSM's vintages ------------------------------------------------------------------------


def test_a_real_time_backtest_on_the_rtdsms_vintages(monkeypatch, tmp_path):
    """The same backtest as on ALFRED's crafted vintages (test_nowcast_realtime), the vintages now read from a
    workbook: 2023Q1's (dated 15 February 2023) through 2022Q4, 1% lower; 2023Q3's (15 August 2023) the latest data."""
    from pymetrix.ext import connectors as ext

    q = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    y = q.frame["y"]
    rows = [[f"{p.year}:Q{p.quarter}", float(v) * 0.99 if p <= pd.Period("2022Q4") else NA, float(v)] for p, v in y.items()]
    book = _workbook(["DATE", "ROUTPUT23Q1", "ROUTPUT23Q3"], rows)
    monkeypatch.setattr(ext, "_get", lambda url: book)
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    table = read_vintages("philly://ROUTPUT")
    assert [str(d.date()) for d in table.vintage_dates] == ["2023-02-15", "2023-08-15"]
    bt = nowcast_backtest(Bridge("gy ~ gr + pmi"), q, m, "gy", quarters=("2023Q2", "2023Q3"), days=(-40, 0), step=20,
                          benchmark=None, vintages={"y": table})
    rows = bt.nowcasts.set_index("date")
    assert rows.loc[pd.Timestamp("2023-06-10"), "vintage"] == "y 2023-02-15"
    assert rows.loc[pd.Timestamp("2023-08-21"), "vintage"] == "y 2023-08-15"
    assert bt.provenance.spec["vintages"] == {"y": ["2023-02-15", "2023-08-15", 2]}
    assert bt.provenance.method["type"].startswith("real-time")
    plain = nowcast_backtest(Bridge("gy ~ gr + pmi"), q, m, "gy", quarters=("2023Q2", "2023Q3"), days=(-40, 0), step=20, benchmark=None)
    assert not np.allclose(plain.nowcasts["nowcast"], bt.nowcasts["nowcast"])


def test_the_module_documents_the_dating():
    text = Path(philly.__file__).read_text(encoding="utf-8")
    assert "15th day of the quarter's middle month" in text and "Croushore and Stark" in text
