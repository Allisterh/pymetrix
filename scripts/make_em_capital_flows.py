"""Build the capital-flows example datasets (src/pymetrix/datasets) from the IMF's SDMX service (run from the repository root).

    python scripts/make_em_capital_flows.py

They are the two reads of the capital inflows demo, exactly as pymetrix's SDMX connector returns them, so the demo's
offline build (``pymetrix.demo("capital_inflows")``) and its live one (``live=True``, which reads the IMF) run the
same steps on the same kind of data:

    em_capital_flows   Dataset.read("sdmx://IMF/" + pymetrix.demos.imf_reads(countries)[0] + "?startPeriod=2000-Q1&entity=COUNTRY")
    em_gdp             Dataset.read("sdmx://IMF/" + pymetrix.demos.imf_reads(countries)[1] + "?startPeriod=2000&entity=COUNTRY&name=gdp")

em_capital_flows: the balance of payments (BPM6), quarterly, US dollars, a panel by COUNTRY: non-residents' net
incurrence of liabilities (l_nil_t_*: gross inflows) and residents' net acquisition of financial assets abroad
(a_nfa_t_*: gross outflows), by direct investment (d_f), portfolio investment (p_f; debt p_f3 and equity p_f5) and
other investment (o_f), and the SDR allocations within other investment liabilities (l_nil_t_o_f12_s1n). em_gdp: the
World Economic Outlook's GDP in current US dollars, annual.

The countries: the IMF's emerging market and middle-income economies (World Economic Outlook, April 2026,
statistical appendix Table E: the emerging market and developing economies not classed as low-income developing
countries; 96) whose four gross inflow series (direct, portfolio debt, portfolio equity, other) are complete from
2014Q4 to 2025Q4: 56. Outside that span the data are as the IMF has them, gaps included (China's before 2007, India's
before 2008, Uruguay's before 2012, the latest quarters of those that have not reported them).

Changes from the published data (stated, as the IMF's terms ask): none to the values (US dollars, as the IMF gives
them); the countries and periods above kept. The results are committed, so the package and its demo need no network.
Needs the network to api.imf.org.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from pymetrix import Dataset
from pymetrix.demos import imf_reads
from pymetrix.metadata import DatasetMeta

OUT = Path(__file__).resolve().parents[1] / "src" / "pymetrix" / "datasets"
FIRST, LAST = "2000Q1", "2026Q2"  # the data from FIRST to LAST
BALANCED, COMPLETE_TO = "2014Q4", "2025Q4"  # each country's inflows complete over this span
# The IMF's emerging market and middle-income economies: World Economic Outlook, April 2026, statistical appendix,
# Table E (per capita income classification; 95 of them in the WEO's group composites)
EMMIES = ("ABW AGO ALB ARE ARG ARM ATG AZE BGR BHR BHS BIH BLR BLZ BOL BRA BRB BRN BWA CHL CHN COL CPV CRI "
          "DMA DOM DZA ECU EGY FJI FSM GAB GEO GNQ GRD GTM GUY HUN IDN IND IRN IRQ JAM JOR KAZ KNA KOS KWT "
          "LBN LBY LCA LKA MAR MDV MEX MHL MKD MNE MNG MUS MYS NAM NRU OMN PAK PAN PER PHL PLW POL PRY QAT "
          "ROU RUS SAU SLV SRB SUR SWZ SYC THA TKM TON TTO TUN TUR TUV UKR URY VCT VEN VNM VUT WBG WSM ZAF").split()
INFLOWS = ["l_nil_t_d_f", "l_nil_t_p_f3", "l_nil_t_p_f5", "l_nil_t_o_f"]
LICENSE = ("Source: International Monetary Fund, Balance of Payments and International Investment Position Statistics "
           "(BOP) and World Economic Outlook database (WEO), https://data.imf.org. Redistributed under the IMF's terms "
           "for data (https://www.imf.org/en/About/copyright-and-terms: users may download, extract, copy, publish and "
           "distribute data with attribution; the changes are stated in the description). Not endorsed by the IMF. "
           "For commercial reuse of IMF data, the IMF asks users to request permission (its copyright and usage page says how).")


def _vintage(data: Dataset) -> tuple[str, str]:
    v = next(iter(data.variables.values())).vintage
    return (v.retrieved.date().isoformat() if v and v.retrieved else "", v.released.isoformat() if v and v.released else "")


def _choose() -> list[str]:
    """The countries: the emerging market and middle-income economies with complete inflows from BALANCED to COMPLETE_TO."""
    bop = Dataset.read(f"sdmx://IMF/IMF.STA,BOP/{'+'.join(EMMIES)}.L_NIL_T.D_F+P_F3+P_F5+O_F.USD.Q"
                       f"?startPeriod={BALANCED[:4]}-Q{BALANCED[-1]}&endPeriod={COMPLETE_TO[:4]}-Q{COMPLETE_TO[-1]}&entity=COUNTRY")
    quarters = pd.period_range(BALANCED, COMPLETE_TO, freq="Q")
    have = set(bop.frame.index.get_level_values(0))
    return sorted(c for c in EMMIES if c in have and bop.frame.loc[c].reindex(quarters).notna().all().all())


def main() -> None:
    countries = _choose()
    print("countries:", " ".join(countries))
    bop_codes, weo_codes = imf_reads(countries)
    bop = Dataset.read(f"sdmx://{bop_codes}?startPeriod={FIRST[:4]}-Q{FIRST[-1]}&endPeriod={LAST[:4]}-Q{LAST[-1]}&entity=COUNTRY")
    weo = Dataset.read(f"sdmx://{weo_codes}?startPeriod={FIRST[:4]}&endPeriod={LAST[:4]}&entity=COUNTRY&name=gdp")
    assert sorted(set(bop.frame.index.get_level_values(0))) == countries == sorted(set(weo.frame.index.get_level_values(0)))
    complete = bop.frame.loc[(slice(None), slice(pd.Period(BALANCED, "Q"), pd.Period(COMPLETE_TO, "Q"))), INFLOWS]
    assert complete.notna().all().all(), "inflows complete from BALANCED to COMPLETE_TO"
    retrieved, bop_updated = _vintage(bop)
    _, weo_released = _vintage(weo)
    common = (f"A snapshot of the IMF's data for the {len(countries)} emerging market and middle-income economies (World "
              f"Economic Outlook, April 2026, Table E) whose gross inflows are complete from {BALANCED} to {COMPLETE_TO}, read through pymetrix's SDMX connector on "
              f"{retrieved}, exactly as it returns them (US dollars; no values changed; the countries and periods kept). "
              "scripts/make_em_capital_flows.py builds it; pymetrix.demo(\"capital_inflows\", live=True) reads the same "
              "data live.")
    extra = {"retrieved": retrieved, "bop_updated": bop_updated, "weo_released": weo_released, "countries": countries}
    bop = replace(bop, meta=DatasetMeta(
        title=f"Gross capital flows of {len(countries)} emerging markets, {FIRST}-{LAST} (IMF balance of payments)", license=LICENSE,
        description=("Gross capital inflows (l_nil_t_*: non-residents' net incurrence of liabilities) and outflows "
                     "(a_nfa_t_*: residents' net acquisition of financial assets abroad), BPM6, quarterly, US dollars: "
                     "direct investment d_f, portfolio investment p_f (debt p_f3, equity p_f5), other investment o_f, "
                     "and the SDR allocations within other investment liabilities l_nil_t_o_f12_s1n (2009Q3, 2021Q3; "
                     f"blank where a country reports none). Inflows complete from {BALANCED} to {COMPLETE_TO}; outside that span, "
                     "and for outflows, gaps as the IMF has them. "
                     f"BOP data as updated {bop_updated}. " + common),
        extra=extra))
    weo = replace(weo, meta=DatasetMeta(
        title=f"GDP of {len(countries)} emerging markets, {FIRST[:4]}-{LAST[:4]} (IMF World Economic Outlook)", license=LICENSE,
        description=(f"GDP, current prices, US dollars, annual, from the World Economic Outlook of {weo_released} (its "
                     "latest years are estimates or projections). " + common),
        extra=extra))
    for name, data in (("em_capital_flows", bop), ("em_gdp", weo)):
        path = OUT / f"{name}.parquet"
        data.write(str(path))
        print(f"{path.name}: {len(data.frame)} rows, {len(data.names)} series, {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
