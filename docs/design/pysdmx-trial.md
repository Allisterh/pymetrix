# pysdmx trial: SDMX in the official-statistics plugin

> **Status (22 December 2026).** Adopted: the owner decided on 21 December to land it, so the `[sdmx]` extra and
> `pymetrix_official_stats.sdmx` ship in the plugin (step 1 of *Next steps* below). The rest of the note is the trial
> as written.

A time-boxed trial (December 2026) of pysdmx, the BIS's SDMX library, against pymetrix's own SDMX code, and a small
prototype in `pymetrix-official-stats`. Branch `trial/pysdmx`. Nothing in core changed.

## Recommendation

**Adopt pysdmx in the official-stats plugin only, as an optional extra (`pymetrix-official-stats[sdmx]`), for
SDMX output and work against an office's own structures. Do not replace core's SDMX reading.**

- For *reading* from public providers, pysdmx matched pymetrix's code in speed and coverage but solved none of the
  quirks recent live-check fixes dealt with; some it handles worse (the Bundesbank's semicolon CSV, headers the
  ECB and the Bundesbank need). pymetrix's reader also does the part pysdmx leaves to the caller: units, scale,
  labels, vintage and licence on each variable, and a `Dataset` in pymetrix's shape. Swapping would add ~25 MB of
  dependencies to core and re-open those quirks for no gain.
- For *writing* SDMX (SDMX-CSV 1.0/2.0, SDMX-ML 2.1 structure-specific and generic, SDMX-ML 3.0) and for working
  with a full data structure definition and its code lists, pysdmx clearly helps: it is what official-stats needs
  for transmission, and pymetrix has no writer. The design note for the plugin
  (`docs/design/official-statistics.md`: decision 6, section 1.6 and the phases in section 4) already anticipated wrapping pysdmx for SDMX-ML.

## The library

| | |
|---|---|
| Version tested | 1.24.0 (11 December 2026); pinned `>=1.24,<2` in the extra |
| Licence | Apache-2.0 (compatible with BSD-3-Clause; its required dependencies are BSD/MIT) |
| Python | `>=3.9`; pymetrix needs 3.11+, so no constraint added |
| Maintainers | the BIS's Monetary and Economic Department IT team (GitHub `bis-med-it/pysdmx`); "Production/Stable" |
| Release cadence | 1.0.0 in December 2023; in 2026 a minor release roughly every 3-5 weeks (1.13 in March to 1.24 in December), some with release candidates |
| Core dependencies | `httpx[http2]` (with httpcore, h11, h2, hpack, hyperframe, anyio, certifi, idna), `msgspec`, `parsy`: 16 packages in a bare venv, ~19 MB with pip |
| `[data]` extra | pandas and pyarrow (`>=14,<26`), already pymetrix dependencies; **note the pyarrow upper cap** |
| `[xml]` extra | lxml (~12 MB), xmltodict, sdmxschemas (the SDMX XSDs, ~4 MB) |
| Marginal footprint on top of pymetrix | ~25 MB, 13 packages (`pysdmx[data,xml]`) |

## Evidence: reading, side by side

Same dataflows and keys as `checks/live/providers.py`, from this container, single runs (seconds; network-bound and
noisy: the ECB's data took 4 to 46 s across runs with *either* library). pymetrix: `SdmxSearch().structure()` and
`read_sdmx()`. pysdmx: `pysdmx.io.read_sdmx(url)` on the structure URL (`references=all`) and `get_datasets(url)` on
the data URL pymetrix builds. OECD, BIS and ABS are blocked by this container's network and were not tried.

| Provider | Structure: pymetrix / pysdmx | Data: pymetrix / pysdmx | Notes |
|---|---|---|---|
| ECB | 1.2 / 1.1 | 4.3 / 4.3 (both varied up to 46 / 13) | Both fine. pysdmx's `RestService` asking SDMX-CSV by `Accept` gets **406**: the ECB wants `?format=csvdata` in the URL, which pymetrix sends. |
| Eurostat | 3.9 / 4.3 | 0.7 / 0.4 | Both fine (lower-case dimension ids). pysdmx also follows Eurostat's asynchronous extractions, which pymetrix does not; not needed for these small queries. |
| IMF | 0.9 / 0.8 | 0.6 / 0.5 | Both fine. |
| SPC | 2.7 / 2.1 | 1.5 / 1.1 | Both fine. |
| Bundesbank | 1.3 / 1.2 | 0.6 / 0.4 | pysdmx **does not do the two-step lookup**: the dataflow comes back alone and the DSD must be asked for separately, without `/latest` (the trial script did both by hand, as pymetrix does). Structures live under `/rest/metadata`. With SDMX-CSV asked for and no `Accept-Language: en`, the Bundesbank answers in German with semicolons and BOM: pysdmx **fails** ("Cannot parse input as SDMX"); pymetrix reads it. With the English answer pysdmx copes with the BOM. With no `Accept`, pysdmx gets SDMX-ML and reads it, German titles and all. |
| ILO | 2.4 / 2.5 | 1.2 / 1.2 | First attempt: HTTP 403 for *both* (transient on the ILO's side; fine a minute later). The answer is 1.5 MB. |
| UNSD | 4.0 / 3.9 | 1.0 / 0.6 | Both fine, 15-dimension key. |

What pysdmx did better: it resolves code lists itself (a component's own list or its concept's) and keeps the whole
DSD (attributes, measures, data types, attachment levels), where pymetrix keeps dimensions and codes for the Series
browser; it validates SDMX-ML against the XSD as it reads; it streams large messages. What it did not do: per-provider
URL formats and headers (`read_sdmx(url)` takes no headers; `RestService` sets only `Accept`), unversioned structure
paths, two-step structure lookups, renamed dataflows, provider licences and series metadata. Those are exactly the
fixes of the last few live-check rounds, so they would have to be kept around pysdmx anyway.

Not checked: whether pysdmx narrows codes by content constraints as `pymetrix.ext.sdmx_structure` does (it parses
them; the trial did not compare the narrowed code sets).

## Prototype (in the plugin, behind `[sdmx]`)

`packages/pymetrix-official-stats/src/pymetrix_official_stats/sdmx.py`, about 300 lines:

- `read_structure(source, flow=None)`: an SDMX-ML or SDMX-JSON structure message (path, string, bytes) as an
  `SdmxStructure` (pysdmx's `Schema` for the dataflow, its dimensions, measures, attributes and codes). pysdmx does
  the parsing, the XSD check and the code-list resolution.
- `sdmx_frame(index, structure, code_dimension=, fixed=, attributes=, codes=)`: a `PriceIndex` (or any period × code
  table) in SDMX's long form, periods written as SDMX wants them (`2024-01`, `2024-Q1`, `2024`), with a map from the
  office's codes to the code list's.
- `validate(frame, structure)`: **pymetrix's own code** on top of pysdmx's model, since pysdmx 1.24 has no
  dataset-against-DSD validation (its "validation" is the XSD check of a message). It reports missing or unknown
  components, codes outside their lists, empty mandatory values, non-numeric observations, periods that do not match
  `FREQ`, and duplicate keys, as a `ValidationReport` (`ok`, `issues`, `warnings`, `to_frame()`, `raise_if_invalid()`).
- `write_sdmx(frame, structure, path, format=, sender=, ...)`: validates, then writes through pysdmx's writer:
  `csv`, `csv2`, `ml`, `ml-generic`, `ml3`, with the message header's sender, id and test flag.

Tests (`tests/test_officialstats_sdmx.py`, 13, no network) use a recorded, trimmed SDMX-ML structure of the Pacific
Data Hub's `DF_CPI` (16 KB, still XSD-valid) and its recorded SDMX-CSV data: the provider's data validate against
its structure; each kind of error is caught; CSV output matches line by line; every SDMX-ML output passes the XSD on
re-reading and round-trips the keys, periods and values. They skip when pysdmx is not installed; CI's "every optional
library" install now includes the extra.

## Costs

- ~25 MB and 13 packages for users who install the extra; none for anyone else (core and the plugin's default
  install are unchanged).
- pysdmx's `pyarrow<26` cap could hold pyarrow back for anyone with the extra once pyarrow 26 is out; pymetrix itself
  is uncapped.
- A fast-moving dependency (monthly minors): the extra pins `<2`, and the plugin's tests are the canary.
- Small fidelity gaps seen in passing: SPC's `ObservationalTimePeriod` became pysdmx's `Period` type when written back;
  pysdmx's writer does not check codes against code lists (hence `validate`).

## Migration risk

- **In the plugin (recommended path): low.** Optional, new API, nothing existing depends on it; removing it later is
  deleting one module and an extra.
- **Replacing core's reader: high, for no gain found.** Every provider quirk now handled in `connectors.py` and
  `connector_search.py` would need re-doing around pysdmx (headers, URL formats, unversioned paths, two-step
  lookups), the `Dataset` metadata mapping would be rewritten, recorded-answer tests would change, and core would gain
  a hard dependency with an upper cap on pyarrow.

## Next steps (if the owner agrees)

1. Owner decision: keep the `[sdmx]` extra and the module in the plugin (and say so in the plugin's design note), or
   drop the trial.
2. A dialog in the app, using a structure file the office chooses; a recorded call so exports land in provenance.
   Done: Compile → Write SDMX… (`sdmx_app.WriteSdmx`, recorded as `write_sdmx_file(...)`).
3. Native SDMX-CSV 1.0 writing without pysdmx (design note, item 11 of section 3.5), so the common case needs no extra;
   keep pysdmx for SDMX-ML.
4. Content constraints (allowed series keys) in `validate`, using pysdmx's parsed constraints.
5. Watch pysdmx's pyarrow cap; revisit core only if a provider pymetrix wants needs SDMX 3.0 REST or SDMX-JSON data,
   which pysdmx already speaks.
