# SDMX fixtures (recorded, trimmed)

- `spc_df_cpi_structure.xml`: the Pacific Data Hub's answer to
  `https://stats-sdmx-disseminate.pacificdata.org/rest/dataflow/SPC/DF_CPI/latest?references=all` (SDMX-ML 2.1,
  recorded 2026-12-20), trimmed so the tests stay small: each code list keeps a few codes (FREQ A, M, Q; GEO_PICT FJ,
  PG, TO, WS; COMMODITY _T, 01, 02; OBS_STATUS A, E, P; UNIT_MEASURE INDEX, PERCENT; UNIT_MULT 0, 3; all three
  INDICATOR codes), and category schemes, constraints, annotations, unused concepts and non-English names are removed.
  The data structure, its components and references are as published, including the concept id `OBS_SATUS` the
  provider spells that way. It still passes the SDMX 2.1 XSD.
- `spc_df_cpi_data.csv`: the answer to `.../rest/data/DF_CPI/A.PG+FJ.INF._T?startPeriod=2018&endPeriod=2022&format=csvfile`
  (SDMX-CSV 1.0), as received: annual inflation (%) of Fiji and Papua New Guinea.

Source: Pacific Data Hub, the Pacific Community (SPC), under its terms of use (pacificdata.org/terms-of-use).
