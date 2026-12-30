# pymetrix-timeseriesdesk

Reads series from a [TimeSeriesDesk](https://github.com/GeoffHeenan/timeseriesdesk) database into pymetrix, through
TimeSeriesDesk's read-only plug-in API (`timeseriesdesk` 1.x). TimeSeriesDesk (formerly PSETS) is a lightweight
time-series store for policy institutions; it records each figure with the publisher's release date, so pymetrix
can read the data as they stood on any date.

```python
from pymetrix import Dataset

data = Dataset.read("tsdesk://forecasts/NGDP_R.Q,NGDP.Q")                  # alias "forecasts", two codes
data = Dataset.read("tsdesk:///PCPI_LOC.M?start=2010-01-01")               # the user's default database
data = Dataset.read("tsdesk://forecasts/PCPI_LOC.M?freq=Q&agg=avg")        # converted downward by TimeSeriesDesk
data = Dataset.read("tsdesk://forecasts/NGDP_R.Q", vintage="2020-03-29")   # as released by that date
```

The read is recorded in the project like any other (`Dataset.read(...)`), so a project re-reads TimeSeriesDesk when it is
replayed.

| The address | |
| --- | --- |
| `tsdesk://<alias>/<code>,<code>` | a registry alias, so the project works on any machine with that alias; empty for the user's default database |
| `?start=&end=` | ISO dates, against TimeSeriesDesk's end-of-period convention |
| `?freq=&agg=` | TimeSeriesDesk's own downward conversion (`agg` is required: `avg`, `sum`, `eop`...) |
| `vintage=` (keyword) | TimeSeriesDesk's `as_of`: the publisher's release date, never the load date |

Each series keeps:
- **Metadata:** its TimeSeriesDesk metadata, as pymetrix's `Variable`: label, units, adjustment, source, and the release it
  came from.
- **A reference back:** `external_ref = tsdesk://<alias>/<code>@<vintage>`.
- **In `extra`:**
  - frequency, coverage, dataset, sector, topic and geography;
  - what a canonical code is built from;
  - the open publisher issues TimeSeriesDesk knows about.

  Open issues are also raised as a `TimeSeriesDeskIssueWarning` on reading, where they would stop someone.

**Backtests:** `tsdesk_vintages(source, origins)` builds the `vintages=` mapping for `backtest`, the data as released
by the end of each origin's period, so a backtest uses only what was known at each forecast origin.

**Browsing:** `TimeSeriesDeskCatalogue` answers the questions pymetrix's proposed *Get data* dialog would ask (`search`,
`facets`, `describe`, `vintages`). pymetrix has no catalogue hook yet, so nothing registers it.

## If you used it as `pymetrix-psets`

TimeSeriesDesk was called PSETS until December 2026, and this plugin was `pymetrix-psets`. Install it under its new
name, and remove the former one:

```bash
pip uninstall pymetrix-psets
pip install -e packages/pymetrix-timeseriesdesk
```

Work done under the former name still runs:
- **Addresses:** `psets://` reads as `tsdesk://` does, so saved projects replay as they are.
- **Scripts:** `import pymetrix_psets` still gives `read_psets`, `psets_vintages`, `PsetsCatalogue` and
  `PsetsIssueWarning`, with a `DeprecationWarning` naming the new module.
- **The database program:** a PSETS installed before its rename is read too.
- **Settings:** if you disabled the plugin in **Help → Plugins**, it stays disabled.

What a series carries in `extra` keeps its keys (`psets_freq`, `psets_issues` and the rest), since saved datasets
hold them. References are written with the new name (`tsdesk://...`).

## Installing

```bash
pip install -e packages/pymetrix-timeseriesdesk                       # from a clone of the pymetrix repository (not on PyPI yet)
pip install "TimeSeriesDesk @ git+https://github.com/GeoffHeenan/timeseriesdesk#subdirectory=python"
```

- **Why TimeSeriesDesk isn't a dependency:** TimeSeriesDesk isn't on PyPI, and its repository is private, so installing it from git
  needs access to that repository. Until it is installed, **Help → Plugins** lists this plugin as unavailable, with
  the command above.
- **What TimeSeriesDesk brings:** its base install includes the packages its Excel add-in uses (xlwings, openpyxl). Importing
  `timeseriesdesk` loads none of them.

The plugin checks TimeSeriesDesk's API major version (`timeseriesdesk.__version__`) when it opens a database, and refuses a version
it wasn't written for rather than misreading it.

## Tests

- `tests/test_stand_in.py` runs the plugin against a stand-in for `timeseriesdesk` 1.0, with the same calls and records, so
  it is tested where TimeSeriesDesk isn't installed, as in pymetrix's CI.
- `tests/test_with_timeseriesdesk.py` runs it against TimeSeriesDesk itself. It uses a real database built with TimeSeriesDesk's own
  migrations and opened by a registry alias, and checks:
  - revised figures;
  - a gap the publisher left;
  - reading the data as released on an earlier date;
  - TimeSeriesDesk's quarterly conversion;
  - an unknown code.

  It is skipped where TimeSeriesDesk isn't installed.

License: BSD-3-Clause.
