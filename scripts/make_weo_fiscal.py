"""Build the debt sustainability demo's example dataset (src/pymetrix/datasets/weo_fiscal.parquet) from the IMF's SDMX
service (run from the repository root).

    python scripts/make_weo_fiscal.py

It is the demo's one read, exactly as pymetrix's SDMX connector returns it, so the demo's offline build
(``pymetrix.demo("debt_sustainability")``) and its live one (``live=True``, which reads the IMF) run the same steps on
the same kind of data:

    weo_fiscal   Dataset.read("sdmx://" + pymetrix.demos.weo_read(countries) + "?startPeriod=2000&entity=COUNTRY")

The World Economic Outlook's general government series, annual, a panel by COUNTRY, 2000 to the WEO's last
projection year: gross debt (ggxwdg, national currency, and ggxwdg_ngdp, % of GDP), revenue (ggr_ngdp), total
expenditure (ggx_ngdp), net lending/borrowing (ggxcnl_ngdp), primary net lending/borrowing (ggxonlb_ngdp) and the
IMF staff's structural balance (ggsb_npgdp, % of potential GDP); GDP at current prices (ngdp, national currency) and
constant prices (ngdp_r), real growth (ngdp_rpch) and the deflator (ngdp_d). The WEO's later years are IMF staff
projections; which years are estimates differs by country (the WEO's notes say).

The countries are the demo's default (pymetrix.demos, _DSA_COUNTRIES; its docstring says why).

Changes from the published data (stated, as the IMF's terms ask): none to the values; the countries, series and years
above kept. The result is committed, so the package and its demo need no network. Needs the network to api.imf.org.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from pymetrix import Dataset
from pymetrix.demos import _DSA_COUNTRIES, weo_read
from pymetrix.metadata import DatasetMeta

OUT = Path(__file__).resolve().parents[1] / "src" / "pymetrix" / "datasets" / "weo_fiscal.parquet"
FIRST = "2000"
LICENSE = ("Source: International Monetary Fund, World Economic Outlook database (WEO), https://data.imf.org. "
           "Redistributed under the IMF's terms for data (https://www.imf.org/en/About/copyright-and-terms: users may "
           "download, extract, copy, publish and distribute data with attribution; the changes are stated in the "
           "description). Not endorsed by the IMF. For commercial reuse of IMF data, the IMF asks users to request "
           "permission (its copyright and usage page says how).")


def main() -> None:
    countries = sorted(_DSA_COUNTRIES)
    weo = Dataset.read(f"sdmx://{weo_read(countries)}?startPeriod={FIRST}&entity=COUNTRY")
    assert sorted(set(weo.frame.index.get_level_values(0))) == countries
    v = next(iter(weo.variables.values())).vintage
    retrieved = v.retrieved.date().isoformat() if v and v.retrieved else ""
    released = v.released.isoformat() if v and v.released else ""
    last = str(weo.frame.index.get_level_values("time").max())
    weo = replace(weo, meta=DatasetMeta(
        title=f"General government debt and balances of {len(countries)} economies, {FIRST}-{last} (IMF World Economic Outlook)",
        license=LICENSE,
        description=(f"The IMF World Economic Outlook of {released}, read through pymetrix's SDMX connector on {retrieved}, "
                     "exactly as it returns it (no values changed; the countries, series and years kept): general "
                     "government gross debt (ggxwdg, ggxwdg_ngdp), revenue (ggr_ngdp), expenditure (ggx_ngdp), net "
                     "lending/borrowing (ggxcnl_ngdp), primary net lending/borrowing (ggxonlb_ngdp) and the structural "
                     "balance (ggsb_npgdp, % of potential GDP); GDP (ngdp, ngdp_r), real growth (ngdp_rpch) and the "
                     "deflator (ngdp_d). Annual; % of GDP unless said; national currency for levels. The later years are "
                     "IMF staff projections. scripts/make_weo_fiscal.py builds it; pymetrix.demo(\"debt_sustainability\", "
                     "live=True) reads the same data live."),
        extra={"retrieved": retrieved, "weo_released": released, "countries": countries}))
    weo.write(str(OUT))
    print(f"{OUT.name}: {len(weo.frame)} rows, {len(weo.names)} series, {OUT.stat().st_size} bytes; WEO of {released}")


if __name__ == "__main__":
    main()
