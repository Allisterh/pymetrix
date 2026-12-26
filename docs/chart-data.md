# The numbers behind the charts

Every principal chart in PyMetrix can be rebuilt from its numbers, without drawing it and without reading a formatted
table. This page lists, for each chart, where its numbers are: the result's own accessors where they already hold
exactly what is drawn, and `plot_data(kind)` for everything the chart computes on the way (a band's edges, a growth
rate, an at-risk quantile, a low-frequency value spread over its periods, the components a chart leaves out).

```python
from pymetrix import load_result, plot_data

data = fan.plot_data()        # a FanChart's fan: a PlotData
data.data                     # the values as drawn, unrounded, by period
data.series                   # one row per column: panel, layer, label, role, coverage, quantile, units, transformation
data.forecast_start           # "2025Q1": where the forecast begins
data.missing                  # True where nothing is drawn
data.to_frame()               # long form, one row per value, with its description: a spreadsheet's chart sheet

path.plot_data("decomposition")           # a debt path's contributions chart (pymetrix-fiscal)
plot_data(result, "term_structure")       # any result: its plot and plot_* methods
load_result("dsa.pymxr").plot_data("decomposition")   # from a saved result
```

## How it works

`plot_data(kind, **options)` calls the result's own plot method for `kind` with `options` and reads the series off
the figure it returns (`Figure.columns_drawn`, which `Figure.data()` also uses). There is no second calculation: the
numbers are the renderer's, so they cannot drift from what the chart shows. Nothing is drawn, so no window or
display is needed.

Display settings never touch the numbers: a table's decimals (`Table.to_markdown(digits=1)`), a heat map's cell
format, pandas' `display.precision`, a figure's `ylim` or theme. Missing values stay missing: a hatched heat-map cell
or a gap in a line is `NaN` in `data` and `True` in `missing`, never zero.

`PlotData` holds:

| Field | What it is |
|---|---|
| `data` | Every series drawn, side by side, unrounded. Series over dates are in date order. A heat map keeps its table: rows the indicators, columns the periods. |
| `series` | One row per column of `data`: `panel`, `layer` (line, band, bars, heatmap...), `label` (the legend's), `role`, `coverage` (a band's share of the distribution), `quantile` (the level a series is a quantile at), `units`, `transformation`, `axis`. |
| `marks` | The reference lines: zero, thresholds, and the dashed line where a forecast starts. |
| `forecast_start` | The first forecast period, where the chart has one. |
| `rows` | For a table drawn as cells (a heat map): each row's name, kind (series, group, composite), group, whether it was flipped (higher is better), and its transformation. |
| `provenance` | The result's provenance, as JSON-ready data. |
| `confidential` | Made from data marked confidential: the provenance names no rows (below). |

Roles say what a series is: `history`, `central` (a fan's centre), `lower` and `upper` (a band's edges), `median`,
`at risk`, `density`, `contribution` and `total` (stacked bars and their line), `actual` and `reconstruction`,
`specification` and `average`, `cell` (a heat map's column), and `line`, `bars` and so on where nothing more
specific applies.

## Figure by figure

| Figure | Draw it | Its numbers | What `plot_data` adds |
|---|---|---|---|
| Surveillance heat map | `SurveillanceHeatmap.plot(group=)` | `values` (normalised, as drawn), `raw` (the readings), `history` (every date), `weights` (the composite's), `latest` | `plot_data("heatmap", group=)`: rows relabelled as shown, `rows` (kind, group, flipped), the missing mask, the colour scale's units |
| Latest readings | `SurveillanceHeatmap.latest_plot()` | `latest["normalised"]` | `plot_data("latest")` |
| Clustering of the indicators | `SurveillanceHeatmap.dendrogram()` | `linkage` | `plot_data("dendrogram")`: each link's coordinates |
| Fan chart (two-piece normal) | `FanChart.plot(history=)` | `parameters` (mode, uncertainty, skew...), `band_edges()`, `quantiles()`, `probabilities()` | `plot_data("fan", history=)`: the history, the fan joined at the last actual value, each band's `coverage`, `forecast_start`, thresholds in `marks` |
| Stochastic simulation fan | `Solution.fan(variables, coverages, history)` | `Solution.bands(coverages)`, `quantiles(qs)`, `mean()`, `sd()` | `plot_data("fan", ...)`: the history, the median and bands with their `quantile` levels, `forecast_start` |
| At-risk quantiles | `AtRisk.plot()` | `quantiles(h)`, `at_risk(h)`, `risk(h)`, `density(h)`, `bands(h)` | `plot_data("distribution")`: the outer quantiles' band, the median, the at-risk quantiles (with their levels), the latest density; units and the target's transformation |
| At-risk term structure | `AtRisk.plot_term_structure(measure, level)` | `term_structure(measure, level)` | `plot_data("term_structure", measure=, level=)` |
| Tail calibration | `TailCalibration.plot()` (`AtRisk.calibration`) | `rows` (outcome, quantile, hit, quantile loss, flags), `stats` | `plot_data("calibration")`: the outcome, the tail quantile, the hits so far and those expected, the target's definition |
| Debt path (pymetrix-fiscal) | `DebtPath.plot()` | `frame` (debt, balances, drivers), `history` | `plot_data("path")`: history and projection roles, `forecast_start` |
| Fiscal decomposition (pymetrix-fiscal) | `DebtPath.plot_decomposition(style)` | `decomposition(style)` (every component, the residual and the change) | `plot_data("decomposition", style=)`: the components drawn, which ones were left out (zero in every year; a projection's residual), units "points of GDP" |
| Financing needs (pymetrix-fiscal) | `DebtPath.plot_financing()` | `financing`, `gfn`, `financing_label` | `plot_data("financing")`: the parts drawn and the parts not supplied |
| Disaggregated series | `FittedDisaggregation.plot()` | `series`, `low_values`, `contributions()`, `intervals()` | `plot_data("series")`: the low-frequency values spread evenly over their periods, as drawn |
| Disaggregation comparison | `DisaggregationStudy.plot(scenario, growth)` | `actual`, `fits[(method, scenario, 0)].series`, `results`, `table()` | `plot_data("comparison", scenario=, growth=)`: the growth rates drawn, with their transformation (100 x log difference, or first difference) |
| Average of disaggregations | `DisaggregationAverage.plot()` | `frame()`, `series`, `weights` | `plot_data("comparison")`: each specification and the average, with roles |

Any other result with a `plot` or `plot_*` method works the same way through the function, `plot_data(result,
kind)`: its kinds are `plot_kinds(result)` ("plot" for `plot`, "irf" for `plot_irf`...). Those results describe their
series by the figure alone (panel, layer, label, role, coverage, and the axis label as units).

## Saved results

`save_result` writes each chart's `PlotData` of a result with `plot_kinds` into the `.pymxr` file (`charts/`, beside
the views), so `load_result(path).plot_data(kind)` gives the same values (to the last digit), dates, labels, roles,
units, transformations and provenance as the live result did, without the live object or the plugin that made it.
`PlotData.to_dict()` and `to_json()` give the same record for an application's own store; `PlotData.from_dict` reads
it back.

## Confidential data

A result made from data marked confidential (`Dataset.mark_confidential`) has a provenance that counts rows and never
names them. `plot_data` keeps to that rule in what it exports: `confidential` is set, and the provenance it carries
(also in a saved file and in `to_dict()`) leaves out the rows used, the presample and the list of dropped rows, keeping
the counts by reason. The series drawn are aggregates and periods, as the chart shows them.

## What stays with the application

`plot_data` gives the numbers and what they are. Colour bands, thresholds of concern, house styles, spreadsheet
templates and native chart objects are the consuming application's to choose.
