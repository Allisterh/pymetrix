"""The debt profile and the assumptions: the documented layout read from CSV and Excel, a dataset's series mapped
(levels divided by GDP, growth and inflation from GDP, the effective rate from interest paid), the identity's check
on history, forecast rounds as assumptions, provenance, and the errors for data that cannot be right."""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, ForecastRound
from pymetrix.errors import DataError, SpecificationError
from pymetrix_fiscal import DSA, Assumptions, DebtProfile, layout


def test_the_example_file_in_the_layout():
    path = layout.example_file()
    frame = pd.read_csv(path)
    assert list(frame.columns)[0] == "year"
    assert not layout.unknown_columns(frame.drop(columns=["year"]))
    profile = DebtProfile.read(path)
    assert str(profile.years[0]) == "2010" and str(profile.last) == "2025"
    assert profile.creditors == ["multilateral", "bilateral", "commercial", "domestic"]
    assumptions = Assumptions.read(path)
    assert [str(p) for p in assumptions.years] == [str(y) for y in range(2026, 2032)]
    assert set(assumptions.sources.values()) == {f"file:{path}"}
    table = layout.layout_table()
    assert list(table.index)[:2] == ["year", "debt"] and "creditor_<group>" in table.index


def test_the_parquet_example_is_the_csv():
    data = Dataset.example("dsa_example")
    frame = pd.read_csv(layout.example_file())
    np.testing.assert_allclose(data.frame["debt"].dropna().to_numpy(), frame["debt"].dropna().to_numpy())
    assert data.meta.license.startswith("simulated by pymetrix")


def test_the_identity_check_finds_the_unrecorded_flows():
    """The example's 2020 has 1.8 points of arrears the balance did not record (scripts/make_datasets.py): the check
    flags that year and no other."""
    profile = DebtProfile.read(layout.example_file())
    check = profile.check().to_frame()
    assert list(check.index[check["flagged"] == "yes"]) == ["2020"]
    assert check.loc["2020", "residual"] == pytest.approx(1.8, abs=0.5)
    np.testing.assert_allclose(check["explained"] + check["residual"], check["change in debt"], atol=1e-12)


def test_from_data_with_levels():
    """With gdp, debt and the balance are levels divided by GDP; growth and inflation come from GDP and real GDP; the
    effective rate is interest paid over last year's debt."""
    years = pd.PeriodIndex(["2022", "2023", "2024", "2025"], freq="Y")
    ngdp = pd.Series([1000.0, 1100.0, 1200.0, 1300.0], index=years)
    rgdp = pd.Series([1000.0, 1030.0, 1050.0, 1080.0], index=years)
    frame = pd.DataFrame({"debt_lcu": [500.0, 540.0, 580.0, 600.0], "ngdp": ngdp, "rgdp": rgdp,
                          "pb_lcu": [-10.0, 5.0, 0.0, 12.0], "int_lcu": [np.nan, 25.0, 27.0, 29.0]}, index=years)
    data = Dataset.from_frame(frame)
    profile = DebtProfile.from_data(data, "debt_lcu", gdp="ngdp", real_gdp="rgdp", primary_balance="pb_lcu",
                                    interest_paid="int_lcu", name="levels")
    f = profile.frame
    assert f.loc["2023", "debt"] == pytest.approx(100 * 540 / 1100)
    assert f.loc["2023", "primary_balance"] == pytest.approx(100 * 5 / 1100)
    assert f.loc["2023", "growth"] == pytest.approx(3.0)
    assert f.loc["2023", "inflation"] == pytest.approx(100 * ((1100 / 1030) / (1000 / 1000) - 1))
    assert f.loc["2023", "interest"] == pytest.approx(100 * 25 / 500)
    # with every flow recorded and nothing else, the identity explains the ratio's change exactly
    explained = profile.identity()
    assert explained.loc["2023", "residual"] == pytest.approx(100 * (540 - (500 + 25 - 5)) / 1100, abs=1e-12)
    assert profile.provenance.spec["mapping"]["debt"] == "debt_lcu"
    assert set(profile.provenance.data_vintages) >= {"debt_lcu", "ngdp"}


def test_provenance_names_the_data_and_the_assumptions():
    data = Dataset.example("dsa_example")
    profile = DebtProfile.from_data(data, "debt", growth="growth", inflation="inflation", interest_domestic="interest_domestic",
                                    interest_foreign="interest_foreign", fx_share="fx_share", exchange_rate="exchange_rate",
                                    primary_balance="primary_balance")
    path = DSA(profile, Assumptions.from_data(data).with_paths(primary_balance={"2027": 0.0}, source="budget 2027",
                                                              note="the budget's target")).project()
    prov = path.provenance
    assert prov.method["plugin"].startswith("pymetrix-fiscal")
    assert prov.spec["assumptions"]["sources"]["primary_balance"] == "budget 2027"
    assert prov.spec["assumptions"]["notes"]["primary_balance"] == "the budget's target"
    assert prov.spec["inputs"]["years"][0] == "2026" and prov.resolved["history_end"] == "2025"
    assert prov.data_fingerprint and prov.vintage_request["name"] == "dsa_example"
    assert "defaults_used" not in prov.resolved  # the example gives every column
    bare = Assumptions(Assumptions.from_data(data).frame.drop(columns=["amortisation"]))
    path = DSA(profile, bare).project()
    assert "amortisation: not given, 0 used" in path.provenance.resolved["defaults_used"]
    assert any("leave out medium- and long-term amortisation" in n for n in path.notes)


def test_assumptions_from_a_forecast_round():
    paths = pd.DataFrame({"dly": [4.0, 4.5], "pi": [5.0, 5.0], "pb": [-1.0, 0.0], "i": [7.0, 7.0]},
                         index=pd.PeriodIndex(["2026", "2027"], freq="Y"))
    rnd = ForecastRound("October round", paths, adjustments=({"variable": "pb", "period": "2027", "base": -0.5,
                                                              "value": 0.0, "reason": "the new fiscal rule"},))
    a = Assumptions.from_round(rnd, growth="dly", inflation="pi", primary_balance="pb", interest="i")
    assert list(a.frame.columns) == ["growth", "inflation", "interest", "primary_balance"]
    assert a.sources["growth"].startswith("forecast round 'October round'")
    assert a.notes["primary_balance"] == "2027: the new fiscal rule"


@pytest.mark.skipif(importlib.util.find_spec("openpyxl") is None, reason="needs openpyxl (pymetrix[excel])")
def test_excel_reads_as_csv(tmp_path):
    frame = pd.read_csv(layout.example_file())
    frame.to_excel(tmp_path / "country.xlsx", index=False)
    a = DebtProfile.read(str(tmp_path / "country.xlsx"))
    b = DebtProfile.read(layout.example_file())
    pd.testing.assert_frame_equal(a.frame, b.frame, check_dtype=False)


def test_data_that_cannot_be_right(tmp_path):
    frame = layout.to_annual(pd.DataFrame({"year": [2024, 2025], "debt": [50.0, 52.0], "growth": [2.0, 2.0]}))
    with pytest.raises(DataError, match="not in the layout"):
        DebtProfile(frame.assign(gdp_growth=1.0))
    with pytest.raises(DataError, match="0 to 100"):
        DebtProfile(frame.assign(fx_share=[50.0, 120.0]))
    with pytest.raises(DataError, match="more than 100"):
        DebtProfile(frame.assign(creditor_a=[60.0, 60.0], creditor_b=[50.0, 30.0]))
    with pytest.raises(DataError, match="each year appears once"):
        layout.to_annual(pd.DataFrame({"year": [2024, 2024], "debt": [1.0, 2.0]}))
    (tmp_path / "bad.txt").write_text("a,b\n1,2\n")
    with pytest.raises(DataError, match="'year'"):
        DebtProfile.read(str(tmp_path / "bad.txt"))
    proj = pd.DataFrame({"growth": [2.0, 2.0], "inflation": [2.0, 2.0], "primary_balance": [0.0, 0.0]},
                        index=pd.PeriodIndex(["2026", "2027"], freq="Y"))
    with pytest.raises(SpecificationError, match="interest rate is missing"):
        DSA(DebtProfile(frame), Assumptions(proj))
    with pytest.raises(DataError, match="year after the history"):
        DSA(DebtProfile(frame), Assumptions(proj.set_axis(pd.PeriodIndex(["2027", "2028"], freq="Y"))))
    with pytest.raises(DataError, match="without gaps"):
        Assumptions(proj.set_axis(pd.PeriodIndex(["2026", "2028"], freq="Y")))
    both = proj.assign(interest=5.0, interest_domestic=5.0, interest_foreign=5.0)
    with pytest.raises(SpecificationError, match="not both"):
        DSA(DebtProfile(frame), Assumptions(both))
    with pytest.raises(SpecificationError, match="style"):
        DSA(DebtProfile(frame), Assumptions(proj.assign(interest=5.0)), style="escolano")


def test_assumptions_from_data_name_each_series_source():
    """Each column's source is the series' own (its metadata's source, as SeriesInfo or a connector sets it), or the
    dataset with the formula it was generated by; source= overrides them all."""
    from pymetrix import Dataset

    data = Dataset.example("dsa_example").with_info("growth", source="IMF World Economic Outlook: NGDP_RPCH")
    data = data.with_series(inflation2="inflation + 0")
    a = Assumptions.from_data(data, inflation="inflation2")
    assert a.sources["growth"] == "IMF World Economic Outlook: NGDP_RPCH"
    assert a.sources["inflation"].endswith("(inflation2 = inflation + 0)")
    assert a.sources["primary_balance"] == f"dataset: {data.meta.title}"
    assert set(Assumptions.from_data(data, source="budget").sources.values()) == {"budget"}


def test_financing_needs_without_amortisation_or_short_term_debt_are_partial_in_every_view():
    """With no amortisation and no short-term share, the needs are the primary deficit, interest and other flows
    only: every view names them partial financing needs, shows the parts missing as "Not supplied" rather than 0 and
    carries the caveat; given both, they are gross financing needs. The assumptions table gives each input's units
    and source, and the provenance the history's years and the data's own record."""
    data = Dataset.example("dsa_example")
    profile = DebtProfile.from_data(data, "debt", growth="growth", inflation="inflation", interest_domestic="interest_domestic",
                                    interest_foreign="interest_foreign", fx_share="fx_share", exchange_rate="exchange_rate",
                                    primary_balance="primary_balance", short_term_share="short_term_share")
    full = DSA(profile, Assumptions.from_data(data)).project()
    assert full.not_supplied == () and full.financing_label == "Gross financing needs" and not full.financing_caveat()
    assert full.financing_table().title == "Gross financing needs, per cent of GDP"
    bare = DSA(DebtProfile.from_data(data, "debt", growth="growth", inflation="inflation", interest_domestic="interest_domestic",
                                     interest_foreign="interest_foreign", fx_share="fx_share", exchange_rate="exchange_rate",
                                     primary_balance="primary_balance"),
               Assumptions(Assumptions.from_data(data).frame.drop(columns=["amortisation", "short_term_share"],
                                                                  errors="ignore"))).project()
    label = "Partial financing needs (excludes amortisation and short-term rollover)"
    assert bare.not_supplied == ("amortisation", "short_term") and bare.financing_label == label
    (caveat,) = bare.financing_caveat()
    table = bare.financing_table()
    assert table.title == f"{label}, per cent of GDP" and table.columns[-1] == label and caveat in table.notes
    parts = dict(zip(table.columns, table.rows[0]))
    assert parts["Amortisation (medium and long term)"] == "Not supplied" == parts["Short-term debt at original maturity"]
    assert parts[label] == pytest.approx(float(bare.gfn.iloc[0]))
    summary = bare.summary()
    assert f"{label[:1].lower() + label[1:]}, average" in summary.index and caveat in summary.notes
    figure = bare.plot_financing()
    assert figure.footnote == caveat and label in (figure.title, figure.panels[0].title)
    assumptions = full.assumptions_table()
    rows = dict(zip(assumptions.index, assumptions.rows))
    assert assumptions.columns[0] == "units" and assumptions.columns[-1] == "source" and rows["Real GDP growth"][0] == "%"
    assert rows["Primary balance"][0] == "% of GDP" and rows["Primary balance"][-1] == f"dataset: {data.meta.title}"
    prov = bare.provenance.resolved
    assert prov["history"] == [str(profile.frame.index[0]), "2025"] and prov["data"]["title"] == data.meta.title
