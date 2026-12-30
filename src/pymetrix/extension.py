"""The extension API (1.24): everything a plugin imports from pymetrix, besides the stable modules in ``STABLE``.

A plugin registers its calls, dialogs, results' views, help, report templates, example datasets, workspace, menu and
panels through this module alone, so pymetrix can change its internals without breaking plugins:

    from pymetrix.extension import PluginInfo, api, command, plugin_context, register, register_view

Its other imports come from the stable modules (``STABLE``): the data, tables, figures, errors, estimators, the
state-space engine, the metadata and the session's commands. ``tests`` in a plugin made by ``new_plugin`` checks that.

The app's classes are plain, with no user interface in them, so a plugin can register its workspace, menu and
panels as pymetrix itself is imported, with no window and no Qt.

    from pymetrix.plugins import register
    from pymetrix.extension import AppPanel, MenuLayout, Workspace

    register("workspaces", Workspace("finance", "Finance", ("Finance",), ("Objects", "History"), ("FitDCC",), "risk and returns"))
    register("menus", MenuLayout("Finance", ["FitDCC", None, ("Risk", ["ValueAtRisk", "Backtest VaR"])]))
    register("panels", AppPanel("Assistant", lambda app: MyWidget(app), area="right"))

A plugin that keeps its own record of the work (a lab book, an activity log) registers a ``SessionObserver``: every
session, in scripts, notebooks, the app and the MCP server, then tells it each step run, failed, cancelled, undone or
removed, and each project opened or saved (``SessionEvent``; see ``pymetrix.commands.events``). It may keep files in
the project, in ``session.attachments[key]`` (name -> bytes): they are saved and reopened with it, and kept as they
are when the plugin is missing. Each save notes which recording observers were active (``session.save_log``).

    register("observers", SessionObserver("labbook", handle))   # handle(event), for every SessionEvent

A plugin can add a line about each result a report exports (``ReportNote``): how it was reached, say. The lines go
in a section under the note's heading, before the appendix.

    register("report_notes", ReportNote("tried", "What was tried", lambda session, name: f"{name}: 1 of 23 fitted"))

A plugin that involves AI in the work (an assistant) adds what it knows to the report's statement of AI use
(``AIUseNote``, 1.18): what it was asked, which model, and what was sent. The core writes the steps an assistant
proposed or an AI agent took; the plugin's lines follow, under "Use of AI".

    register("ai_use", AIUseNote("assistant", lambda session: ["3 questions to Claude, in metadata-only mode"]))

A panel's ``create(app)`` receives an ``AppInterface``: the session, the selection, opening a dialog filled in,
running a step the way the app does (in the background, with Cancel and Undo, one at a time) and (1.7) opening a demo
project (``open_demo``: the app asks to save unsaved work first). Panels use only this, never the window's own parts,
so they keep working as the app changes. A panel that proposes steps (an assistant) opens each in its dialog inside
``with app.session.proposing(CommandClass, "Claude"):`` (1.9): the step the user then runs is marked
``CommandRecord.proposed_by``, saved with the project, shown in History and noted in the script. A result class tells
the app its stage
(``stage = "forecast"``) and its next steps (``next_steps = (("Label…", "CommandClass", "field", "stage"), ...)``)
as class attributes.

A plugin that translates EViews programs uses the core EViews reader's text helpers (1.10): ``eviews_blank_comments``
and ``eviews_statements`` split a program into statements with their offsets in the text; ``parse_eviews_expression``
parses one expression into a tree of ``EViewsNumber``, ``EViewsName``, ``EViewsCoefficient``, ``EViewsCall``,
``EViewsNegative``, ``EViewsBinary`` and ``EViewsBrackets`` nodes, each with its offset ``at``;
``render_eviews_expression`` writes a tree as ``convert_expression`` does; text that does not read raises
``EViewsExpressionError`` with its place; ``Diagnostic`` and ``line_and_column`` report a problem at a line and column.

    clean = eviews_blank_comments(program)
    for text, at in eviews_statements(clean):
        lhs, _, rhs = text.partition("=")
        tree = parse_eviews_expression(rhs, at + len(lhs) + 1, {"c"})   # offsets in the whole program
        python = render_eviews_expression(tree, frequency="Q")

A plugin that translates programs written for other software (EViews, R) builds on ``pymetrix.translation`` (1.11),
a stable module: the intermediate representation a statement becomes, the report with a row per line, the readable
script and steps mode made from the one representation, the translation panel, and checks for its tests
(``pymetrix.translation.testing``). The plugin reads its language and gives each statement an outcome; a
``Translation`` subclass names its language, its steps' source and its attachments' key. The main names are here
too: ``Translation``, ``TranslationReport``, ``TranslationOutcome``, ``TranslationPanelSpec`` and
``translation_panel``.

    from pymetrix.translation import Outcome, Source, Step, Translation, render, report_rows
    register("panels", AppPanel("R translation", translation_panel(TranslationPanelSpec("R", ...)), area="bottom"))

1.13 makes public what the first-party plugins used from pymetrix's inside: ``capture`` (a block's warnings, for a
result's provenance) and ``blas_threads`` (BLAS limited as ``set_blas_threads`` says, around a solve); ``require``
(an optional library, or an ImportError saying how to install it); ``register_reader`` (a file extension or address
scheme read by the plugin, for Load data) and ``sniff_data_file`` (the period and unit columns Load data would guess);
``eviews_functions`` (the EViews functions a series' formula translates); ``view_sections`` (a result's views, the
plugins' included), ``json_schema`` (a settings or command class's JSON Schema) and ``menu_label`` (a dialog's own
label); and the stable module ``pymetrix.disclosure``, what a project may tell an AI assistant in each mode, so every
assistant sends the same.

1.14 adds what a plugin that compiles official statistics needs from core (``docs/design/official-statistics.md``,
section 3.5), without making ``pymetrix.io`` a stable module. Large Parquet data: ``read_selected(path, columns=,
where=, span=)`` reads only the columns, partition folders and row groups needed (the condition then applied exactly),
recording the read as ``Dataset.read`` does; ``scan_parquet(path)`` (a ``ParquetScan`` of ``ColumnSummary``) reports a
file's columns, rows, row groups and ranges from its footer alone; ``parquet_fingerprint(path)`` identifies its
contents without reading the data.

    part = read_selected("quotes.parquet", columns=["price", "outlet"], where="period >= '2025-01'")

Balancing: ``conversion_matrix(low, high, conversion)`` (``C @ high = low``, as temporal disaggregation and
reconciliation use it) and ``solve_balancing(criterion, constraints, initial, weights=, fixed=)``, the solver behind
``reconcile`` for any linear constraints: a supply and use table's row and column totals, say, by least squares
(``"least-squares"``, variances proportional to the values), ``"weighted"`` (reliability weights) or a criterion's
own matrix.

    balanced = solve_balancing("least-squares", {"rows": supply, "columns": uses}, table, weights=reliability)

Seasonal adjustment as a call, by the methods ``Dataset.seasonal_adjust`` uses (pymetrix-seasonal's X-13 and
TRAMO-SEATS included, when installed): ``seasonal_methods()`` names them, ``seasonal_method(name, **settings)``
builds one, ``seasonally_adjust(series, method)`` adjusts one pandas series, ``seasonal_components(data, name,
method)`` a dataset's series within each entity, and ``seasonal_apply(data, names, method)`` adds the series as
``Dataset.seasonal_adjust`` does.

    adjusted, factor = seasonally_adjust(total, seasonal_method("STL"))

Confidential data (price quotes by outlet, survey microdata): ``Dataset.mark_confidential()`` marks a dataset
(``DatasetMeta.confidential``, kept in Parquet files and projects). ``Provenance.from_data`` then records how many
rows were used and dropped and why, never which (``dropped_rows`` counts by reason; no ``rows`` or ``presample``), with
the rows' labels withheld from warnings and messages, and the fingerprint kept; ``Provenance.from_inputs(...,
inputs=[data])`` marks a result made from such data. ``is_confidential(obj)`` tells a dataset or result so marked, and
``withhold_row_labels(texts, data)`` withholds the data's unit labels from the plugin's own messages.

1.15 adds ``open_archive(path, label="")``: a zip archive (a project, say) opened as pymetrix opens its own, checked
before anything in it is read, so a damaged or hostile file cannot fill the memory or name a file outside itself: too
many files, a file or the whole too large unpacked, a file packed far more tightly than real data, or a path that is
absolute or goes through ``..``, are refused with a ``SpecificationError``, as is a file that is not a zip archive.

    with open_archive(path) as z:
        manifest = json.loads(z.read("manifest.json"))

It also adds the trading calendar pymetrix counts days on (realised volatility, daily data with holidays):
``trading_calendar(index, holidays)`` (every trading day from the first in the index to the last),
``on_trading_calendar(series, holidays)`` (a series on it, a missing trading day a blank), ``next_trading_days(last,
horizon, observed, holidays)`` (the days a forecast covers), ``holiday_dates(holidays, start, end)`` (a list, a
string of dates, a pandas holiday calendar or a ``CustomBusinessDay`` as ISO dates) and ``weekdays_only(index)``.

    closed = holiday_dates(USFederalHolidayCalendar(), "2024-01-01", "2024-12-31")
    rv = on_trading_calendar(rv, closed)   # a missing trading day is a gap; a listed holiday is not a day

1.16 is what the ``pymetrix-macro`` plugin needs now that the DSGE layer (rational-expectations solution, OccBin,
regimes, model estimation, DSGE-VAR, optimal policy, sweeps, Dynare and IRIS files) is a plugin of its own, built on
the core's equation-system engine (docs/design/plugin-split.md, "`pymetrix-macro`: a staged plan", stage 2):
three more stable modules, ``pymetrix.expr`` (the expression language: parse, differentiate, evaluate),
``pymetrix.mcmc`` (the samplers' diagnostics) and ``pymetrix.nuts``; the engine's parts beyond the names ``pymetrix``
exports (``Template``, ``SourceCheck``, ``Symbol``, the shock covariances, decompositions, plans, stochastic
simulation and the compiled model functions); recording and provenance (``method_call``, ``Fields``,
``fingerprint``, ``input_provenance``, ``derived_provenance``, ``model_record``...); the dialogs' text helpers
(``dialog_values``, ``dialog_model_fields``, ``dialog_priors``, ``dialog_bounds``...); the real-time study's registry
(``register_real_time``, ``RealTimeRun``); and the views, figures and samplers' parts it shares. ``check_eviews``
checks EViews model text without the plugin (what ``ModelSource(text, "eviews").check()`` gives).

1.17 adds catalogues (``pymetrix.catalogues``): a data plugin registers one beside its reader, and its store then
appears in *Data → Get data…*, browsed, searched with facets and described before anything is read. Subclass
``Catalogue`` and override what the store supports: ``children(node)``, ``search(text, facets, page, size)``
(a ``CataloguePage``), ``facets(chosen)`` (``CatalogueFacet``), ``describe(code)`` (a ``CatalogueDescription``) and
``dimensions(code)``. ``catalogue_page`` cuts a list found whole into pages; ``short_name`` is the series name made
from a code.

    def register() -> None:
        register_reader("tsdesk", read_tsdesk)
        register_catalogue("tsdesk", TimeSeriesDeskCatalogue())

1.18 adds the report's statement of AI use. ``CommandRecord.agent`` names the AI agent that took a step itself
(through the MCP server, where ``commands.events.acting`` marks it), as ``proposed_by`` names the assistant that
proposed one; both are saved with the project and noted in the script. ``ExportReport`` writes a "Use of AI" section
from them (``Report.ai_use``), and an ``AIUseNote`` adds a plugin's own lines to it.
It also lists ``pymetrix.ext.connectors`` among the stable modules, so a plugin that downloads files itself caps
them at the limit the core's connectors use (``download_limit``, ``DownloadTooLarge``: both there since 0.1.0a29).

1.19 adds the hit tests of quantile forecasts, ``kupiec`` and ``dynamic_quantile`` (each returns a ``TestResult``),
which at risk's backtests and pymetrix-finance's VaR backtests share.

1.20 lets ``solve_balancing`` take a ``Constraints`` (soft rows included) and ``covariance=`` (the conditional mean
given the constraints, for a covariance that may be singular), with ``None`` as the criterion.

1.21 adds ``bounds=(lower, upper)`` to ``solve_balancing``: the balanced cells kept within them (an exact quadratic
programme).

1.22 adds ``TimeVaryingSystem``, the time-varying state-space engine (exact diffuse start, simulation smoother) under
``TemporalDisaggregation(engine="state-space")``, and ``conversion_for``, the conversion a target's measure implies.

1.23 adds ``register_writing_call``: a plugin's recorded call that writes a file (an export) is held when a project
opens, typed as code or nested in another call, as the core's own exports are; a dialog step says so itself
(``Command.writes_files``).

    register_writing_call("officialstats:write_sdmx", "path")   # the argument naming the file; or "$receiver"

1.24 adds ``maturity``: ``@maturity("experimental")`` gives a function or a recorded call its tier, as a class declares
its own with ``maturity: ClassVar[str]`` (docs/design/beta-plan.md, decision 5). The tier is shown by ``help()`` and the
API pages, and a plugin's public functions carry one as its classes do. ``Provenance`` gains ``maturity``, the tier of
the code that made a result (``{"tier": "experimental", "of": "pymetrix_finance.tail_dependence"}``): a recorded call
writes it into its result's provenance, the least mature in the making, so a plugin's results carry it with nothing
more to do. It also adds ``positional``: a public function takes its leading arguments by position (those without a
default, and the data and span of a method) and the rest by keyword, warning ``DeprecationWarning`` for one of the
rest by position until 0.2 makes them keyword-only (docs/design/beta-plan.md, decision 6). A recorded call
(``@api``) is checked with nothing more to do; ``@positional()`` checks another function, and ``@positional(n)``
gives either a longer lead, for a specification argument with a default (``copula(data, series, "t")``). And it
splits the names into ``SUPPORTED`` and ``PROVISIONAL`` (decision 12): a supported name only gains within major 1
(nothing removed, renamed or changed so that a call written for an earlier minor version breaks), while a provisional
one, a core feature's internals given a public name for one first-party plugin, may change in a minor version of
pymetrix, with a CHANGELOG entry. tests/test_extension_api.py pins both, per minor version.

    @maturity("experimental")
    @api("finance:tail_dependence")
    def tail_dependence(data, ...): ...
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

# the stable modules a plugin may import from, besides this one (their public names: none starting with "_")
STABLE = ("pymetrix", "pymetrix.extension", "pymetrix.errors", "pymetrix.data", "pymetrix.output", "pymetrix.figures",
          "pymetrix.estimation", "pymetrix.statespace", "pymetrix.metadata", "pymetrix.commands",
          "pymetrix.translation", "pymetrix.disclosure",  # pymetrix.translation: 1.11; pymetrix.disclosure: 1.13
          "pymetrix.expr", "pymetrix.mcmc", "pymetrix.nuts",  # 1.16: the expression language, the samplers and NUTS
          "pymetrix.ext.connectors")  # 1.18: the download limit, for plugins' own downloads

# what plugins need from pymetrix's inside, under public names: name -> (module, attribute), loaded on first use
_PUBLIC = {
    "PluginInfo": ("pymetrix.plugins", "PluginInfo"),
    "plugin_context": ("pymetrix.plugins", "plugin_context"),
    "register": ("pymetrix.plugins", "register"),
    "api": ("pymetrix._api", "api"),  # @api("prefix:name"): a recorded, replayable call
    "make_call": ("pymetrix.calls", "make_call"),  # a dialog's call: make_call("prefix:name", output=..., **arguments)
    "Ref": ("pymetrix.codec", "Ref"),  # a workspace object by name, in a call
    "Command": ("pymetrix.commands.registry", "Command"),
    "Widget": ("pymetrix.commands.registry", "Widget"),
    "command": ("pymetrix.commands.registry", "command"),  # @command(menu="Menu/Item..."): a dialog
    "register_view": ("pymetrix.views", "register_view"),
    "figure_views": ("pymetrix.views", "_figure"),  # [("Graph", figure)] from a plot method, or [] without matplotlib
    "frame_table": ("pymetrix.views", "_frame_table"),  # a DataFrame as a Table view
    "views_frame": ("pymetrix.views", "_views_to_frame"),  # one view of a result as a DataFrame (for to_frame(view))
    "report_progress": ("pymetrix.progress", "report"),  # a long call's progress (the app's Cancel checks here too)
    "check_cancelled": ("pymetrix.progress", "check"),
    "add_help_topic": ("pymetrix.help", "add_topic"),
    "ReportTemplate": ("pymetrix.report", "ReportTemplate"),
    "numerical_hessian": ("pymetrix.estimation.numdiff", "hessian"),
    "point_estimate": ("pymetrix.estimation.params", "point"),  # a result's params: names, values and covariance
    "SessionEvent": ("pymetrix.commands.events", "SessionEvent"),  # 1.3: what happened to a session's history
    "SessionObserver": ("pymetrix.commands.events", "SessionObserver"),  # 1.3: register("observers", SessionObserver(...))
    "Actor": ("pymetrix.commands.events", "Actor"),  # 1.5: who took a step (SessionEvent.actor): a person or an agent
    "migration": ("pymetrix.commands.registry", "migration"),  # 1.4: @migration("prefix:dialog", 1), a dialog's old fields
    "call_migration": ("pymetrix._api", "call_migration"),  # 1.4: @call_migration("prefix:name", 1), a call's old arguments
    "renamed_arguments": ("pymetrix._api", "renamed_arguments"),  # 1.4: old keyword names, with a DeprecationWarning
    "random_number_generator": ("pymetrix._random", "generator"),
    "build_mcp_server": ("pymetrix.mcp_server", "build_server"),  # 1.8: pymetrix's MCP tools over a session that lives elsewhere (the app's)
    "MCPPolicy": ("pymetrix.mcp_server", "Policy"),  # 1.8: what those tools may do (code, file writes, network; the root folder)  # a numpy Generator from a seed, with the bit generator the user chose
    # 1.10: the core EViews reader's text helpers, for a plugin that translates EViews programs (offsets count from 0)
    "eviews_blank_comments": ("pymetrix.models.eviews", "_blank"),  # comments as spaces: every offset stays
    "eviews_statements": ("pymetrix.models.eviews", "_statements"),  # [(statement, offset)]; " _" joins lines
    "parse_eviews_expression": ("pymetrix.models.eviews", "_parse"),  # (text, base, vectors, comparison=False) -> a tree
    "render_eviews_expression": ("pymetrix.models.eviews", "_render"),  # a tree as convert_expression writes it
    "walk_eviews_expression": ("pymetrix.models.eviews", "_walk"),  # a tree's nodes, the root first
    "EViewsExpressionError": ("pymetrix.models.eviews", "_Refused"),  # a SpecificationError with .message, .at, .length
    "EViewsNumber": ("pymetrix.models.eviews", "_Num"),  # the tree's nodes: frozen dataclasses, each with .at
    "EViewsName": ("pymetrix.models.eviews", "_Ser"),  # a series or scalar at a lag: .name, .lag, .length
    "EViewsCoefficient": ("pymetrix.models.eviews", "_Coef"),  # c(2): .vector, .index
    "EViewsCall": ("pymetrix.models.eviews", "_Call"),  # .fn ("dlog", "@pch"), .args
    "EViewsNegative": ("pymetrix.models.eviews", "_Neg"),  # .x
    "EViewsBinary": ("pymetrix.models.eviews", "_Bin"),  # .op, .left, .right
    "EViewsBrackets": ("pymetrix.models.eviews", "_Par"),  # .x
    "Diagnostic": ("pymetrix.models.source_check", "Diagnostic"),  # a problem at a line and column (from 1), as check() reports
    "line_and_column": ("pymetrix.models.source_check", "line_and_column"),  # (text, offset) -> (line, column), both from 1
    # 1.11: the translation framework (the stable module pymetrix.translation has the rest), for a plugin that
    # translates programs written for other software
    "Translation": ("pymetrix.translation", "Translation"),  # a translation: script, report, run(session); subclassed per language
    "TranslationReport": ("pymetrix.translation", "TranslationReport"),  # a row per line: status, text, Python, reason
    "TranslationOutcome": ("pymetrix.translation", "Outcome"),  # one statement translated: status, reason, ops
    "TranslationPanelSpec": ("pymetrix.translation", "PanelSpec"),  # what a language's translation panel shows
    "translation_panel": ("pymetrix.translation", "translation_panel"),  # AppPanel(..., translation_panel(spec))
    # 1.12: renames that convert a value (renamed_arguments(alpha=("coverage", complement))), and migrations written
    # from the same renames
    "renamed_call": ("pymetrix._api", "renamed_call"),  # renamed_call("prefix:name", 1, old="new"): a call's migration
    "renamed_fields": ("pymetrix.commands.registry", "renamed_fields"),  # renamed_fields("prefix:dialog", 1, old="new")
    "complement": ("pymetrix._api", "complement"),  # 1 - x (a coverage as a size, and back), for a converting rename
    # 1.13: what the first-party plugins took from pymetrix's inside, under public names (tests/test_plugin_imports.py)
    "capture": ("pymetrix._capture", "capture"),  # with capture() as caught: a block's warnings recorded, then re-issued
    "blas_threads": ("pymetrix.threads", "blas_threads"),  # with blas_threads(): BLAS limited as set_blas_threads says
    "require": ("pymetrix.adapters", "require"),  # an optional library imported, or an ImportError saying how to install it
    "register_reader": ("pymetrix.io.registry", "register_reader"),  # register_reader(".ext" or "scheme", read[, connector])
    "sniff_data_file": ("pymetrix.io.registry", "sniff"),  # a data file's period and unit columns, as Load data guesses them
    "eviews_functions": ("pymetrix.models.eviews", "FUNCTIONS"),  # the EViews functions a series' formula translates: name -> (signature, meaning)
    "view_sections": ("pymetrix.views", "view_sections"),  # a result's views as [(title, Table or Figure)], plugins' views included
    "json_schema": ("pymetrix.schema", "json_schema"),  # the JSON Schema of a settings or command class, or a function's arguments
    "menu_label": ("pymetrix.wording", "menu_label"),  # a dialog's own label from its menu path ("Model/Solve..." -> "Solve...")
    # 1.14: what the official-statistics plugin needs from core (docs/design/official-statistics.md, section 3.5)
    "read_selected": ("pymetrix.io.selection", "read_part"),  # part of a large Parquet file or folder (columns=, where=, span=), the read recorded
    "scan_parquet": ("pymetrix.io.selection", "scan"),  # a Parquet file's columns, rows, row groups and each column's range, from its footer only
    "ParquetScan": ("pymetrix.io.selection", "ParquetScan"),  # what scan_parquet returns (.table(): one row per column)
    "ColumnSummary": ("pymetrix.io.selection", "ColumnSummary"),  # a column as ParquetScan describes it
    "parquet_fingerprint": ("pymetrix.io.selection", "fingerprint"),  # a Parquet file's (folder's) contents identified from its footers
    "conversion_matrix": ("pymetrix.aggregation", "conversion_matrix"),  # C with C @ high = low: (low, high, "sum"/"average"/"first"/"last")
    "TimeVaryingSystem": ("pymetrix.statespace_tv", "TimeVaryingSystem"),  # 1.22: the time-varying state-space engine
    "conversion_for": ("pymetrix.aggregation", "_conversion_for"),  # 1.22: (conversion or None, low, target) -> (conversion, why)
    "register_writing_call": ("pymetrix.calls", "register_writing_call"),  # 1.23: a call that writes a file, held on opening
    "maturity": ("pymetrix._maturity", "maturity"),  # 1.24: @maturity("beta"), a function's or recorded call's tier
    "positional": ("pymetrix._positional", "positional"),  # 1.24: @positional(n), the arguments a function takes by position
    "solve_balancing": ("pymetrix.reconciliation", "solve_balancing"),  # a table balanced to row, column and linear totals, moved as little as a criterion says
    "BALANCING_CRITERIA": ("pymetrix.reconciliation", "BALANCING_CRITERIA"),  # the named criteria: "least-squares", "weighted"
    "seasonally_adjust": ("pymetrix.seasonal", "adjust_series"),  # (adjusted, seasonal) of one series, as Dataset.seasonal_adjust computes them
    "seasonal_components": ("pymetrix.seasonal", "seasonal_components"),  # (adjusted, seasonal) of a dataset's series, within each entity
    "seasonal_apply": ("pymetrix.seasonal", "apply"),  # what Dataset.seasonal_adjust does: {name}_sa and {name}_seasonal added
    "seasonal_method": ("pymetrix.seasonal", "method"),  # a registered method by name, with settings: seasonal_method("X13"), plugins' included
    "seasonal_methods": ("pymetrix.seasonal", "methods"),  # the names of the methods there are
    "is_confidential": ("pymetrix._capture", "is_confidential"),  # a dataset marked confidential, or a result (provenance) made from one
    "withhold_row_labels": ("pymetrix._capture", "withhold_labels"),  # (texts, data): texts with the data's unit labels as "[withheld]"
    # 1.15: archives opened with pymetrix's own checks (pymetrix._archive)
    "open_archive": ("pymetrix._archive", "open_archive"),  # a zipfile.ZipFile, refused (SpecificationError) if too many files, too large unpacked or naming paths outside itself
    # 1.15: the trading calendar (pymetrix._calendar), so a plugin counts trading days as pymetrix does
    "trading_calendar": ("pymetrix._calendar", "trading_calendar"),  # (index, holidays=()) -> every trading day from the first to the last, or None undated
    "on_trading_calendar": ("pymetrix._calendar", "on_trading_calendar"),  # (series, holidays=()) -> the series on its trading days, a missing one blank
    "next_trading_days": ("pymetrix._calendar", "next_trading_days"),  # (last, horizon, observed, holidays=()) -> the next trading days
    "holiday_dates": ("pymetrix._calendar", "holiday_dates"),  # (holidays, start=None, end=None) -> sorted ISO dates
    "weekdays_only": ("pymetrix._calendar", "weekdays_only"),  # daily data observed on weekdays only (a weekend is not a gap)
    # 1.16: what the pymetrix-macro plugin (the DSGE layer, docs/design/plugin-split.md) takes from the core: the
    # equation-system engine beyond the names pymetrix exports, recording and provenance, the dialogs' text helpers and
    # the parts of the expression engine, samplers, views and figures it shares (pymetrix.expr, pymetrix.mcmc and
    # pymetrix.nuts are stable modules from 1.16)
    "method_call": ("pymetrix.calls", "method_call"),  # a dialog's call of a method on a workspace object
    "Fields": ("pymetrix.codec", "Fields"),  # a settings object given by its fields, some of them Ref
    "fingerprint": ("pymetrix._capture", "fingerprint"),  # the data and settings a result was made from, identified
    "derived_provenance": ("pymetrix._capture", "derived_provenance"),  # a result's provenance from the result it was made from
    "input_provenance": ("pymetrix._capture", "input_provenance"),  # a result's provenance from its inputs
    "fit_provenance": ("pymetrix._capture", "fit_provenance"),  # a fitted result's provenance
    "model_record": ("pymetrix._capture", "model_record"),  # a model as provenance records it
    "names_in": ("pymetrix._capture", "names_in"),  # the names a provenance records
    "records_forecast": ("pymetrix._lineage", "records_forecast"),  # a forecast's lineage recorded
    "run_in_processes": ("pymetrix._processes", "run_in_processes"),  # jobs run in worker processes
    "seed_sequence": ("pymetrix._random", "seed_sequence"),  # a numpy SeedSequence from a seed, as random_number_generator
    "dialog_values": ("pymetrix.commands.builtin", "_calibration"),  # 'b=0.99, k=0.1' -> {'b': 0.99, 'k': 0.1}
    "dialog_model_fields": ("pymetrix.commands.builtin", "_model_fields"),  # the Model a dialog names: Model([fc, fi], params=...)
    "dialog_names": ("pymetrix.commands.builtin", "_names"),  # 'a, b' -> ['a', 'b']
    "dialog_priors": ("pymetrix.commands.builtin", "_priors"),  # priors typed in a dialog, as prior objects
    "dialog_bounds": ("pymetrix.commands.builtin", "_bounds"),  # 'kappa=(0.01, 5)' -> {'kappa': (0.01, 5.0)}
    "dialog_prior_specs": ("pymetrix.commands.builtin", "_prior_specs"),  # priors typed in a dialog, as (kind, arguments)
    "dialog_assignments": ("pymetrix.commands.builtin", "_assignments"),  # 'g = 400*dlog(gdp); ...' -> names and expressions
    "dialog_regime_problems": ("pymetrix.commands.builtin", "_regime_problems"),  # what is wrong with regimes typed as text
    "dialog_span": ("pymetrix.commands.builtin", "_span"),  # two period boxes as a span (an empty one: no limit)
    "dialog_model": ("pymetrix.commands.model_tools", "_model"),  # the Model of named equations, with parameter values
    "dialog_missing": ("pymetrix.commands.model_tools", "_missing"),  # 'no object named ...' for each name not in a session
    "MODEL_PARTS": ("pymetrix.commands.model_tools", "MODEL_PARTS"),  # the kinds of object a model dialog takes as equations
    "as_span": ("pymetrix.data.sample", "as_span"),  # a span as (first, last) periods
    "numerical_jacobian": ("pymetrix.estimation.numdiff", "jacobian"),  # a function's Jacobian by finite differences
    "compile_expressions": ("pymetrix.expr.compile", "compile_exprs"),  # expressions compiled to one function
    "EXPRESSION_FUNCTIONS": ("pymetrix.expr.functions", "FUNCTIONS"),  # the functions expressions may call
    "EXPRESSION_DISTRIBUTIONS": ("pymetrix.expr.functions", "DISTRIBUTIONS"),  # the distribution functions
    "EXPRESSION_EXPANDING": ("pymetrix.expr.functions", "EXPANDING"),  # the expanding-window functions
    "EXPRESSION_MOVING": ("pymetrix.expr.functions", "MOVING"),  # the moving-window functions
    "expression_signature": ("pymetrix.expr.functions", "signature"),  # a function's signature, as help shows it
    "notation_expression": ("pymetrix.notation", "expression"),  # an expression in algebraic notation
    "notation_given": ("pymetrix.notation", "_given"),  # the notation's given names
    "from_latex": ("pymetrix.notation", "from_latex"),  # LaTeX read as an expression
    "safe_eval": ("pymetrix.models.safe_eval", "safe_eval"),  # a model file's arithmetic, evaluated without Python's eval
    "described_name": ("pymetrix.figures", "_described_name"),  # a series' name with its description
    "fitted_title": ("pymetrix.figures", "_fitted_title"),  # a panel's title, fitted to its width
    "in_full": ("pymetrix.figures", "_in_full"),  # a name written out in full
    "figure_notes": ("pymetrix.figures", "_notes"),  # a figure's notes
    "title_chars": ("pymetrix.figures", "_title_chars"),  # how many characters a panel's title line holds
    "table_rows": ("pymetrix.forms", "table_rows"),  # a table typed in a dialog, as rows
    "ViewSection": ("pymetrix.views", "Section"),  # a view: (title, Table or Figure)
    "provenance_view": ("pymetrix.views", "_provenance"),  # a result's Provenance view
    "DYNARE_COMMANDS_TITLE": ("pymetrix.views", "DYNARE_COMMANDS_TITLE"),  # the Dynare commands view's title
    "DYNARE_COMMANDS_NOTE": ("pymetrix.views", "DYNARE_COMMANDS_NOTE"),  # its note
    "DYNARE_SCHEDULE_NOTE": ("pymetrix.views", "DYNARE_SCHEDULE_NOTE"),  # the schedule's note
    "mcmc_chain": ("pymetrix.mcmc", "_chain"),  # the adaptive random-walk Metropolis-Hastings chain
    "mcmc_adapted": ("pymetrix.mcmc", "_adapted"),  # its proposal adapted
    "mcmc_proposal_factor": ("pymetrix.mcmc", "_proposal_factor"),  # its proposal's scale
    "mcmc_autocovariance": ("pymetrix.mcmc", "_autocovariance"),  # a chain's autocovariances
    "mcmc_sparsity": ("pymetrix.mcmc", "_sparsity"),  # a chain's thinning
    "MCMC_TARGET": ("pymetrix.mcmc", "_TARGET"),  # the acceptance rate the chain adapts to
    "RICCATI_TOL": ("pymetrix.statespace", "_RICCATI_TOL"),  # when the Kalman filter's Riccati recursion has converged
    "at_optimum": ("pymetrix.statespace", "_at_optimum"),  # a fit's standard errors at its optimum
    "compiled_kalman_available": ("pymetrix.models._kalman_compiled", "available"),  # the compiled Kalman loops can run (numba)
    "compiled_kalman_kernels": ("pymetrix.models._kalman_compiled", "kernels"),  # the compiled Kalman loops
    "VARArrays": ("pymetrix.var", "_Arrays"),  # a VAR's data as arrays
    "VAREstimate": ("pymetrix.var", "_Estimate"),  # a VAR's estimates
    "var_lag_matrices": ("pymetrix.var", "_lag_matrices"),  # a VAR's lag matrices
    "var_ma": ("pymetrix.var", "_ma"),  # a VAR's moving-average coefficients
    "model_path": ("pymetrix.models.model", "_path"),  # a model's path over a span
    "prepare_model": ("pymetrix.models.model", "_prepare"),  # a model's compiled form
    "with_simulation": ("pymetrix.models.model", "with_simulation"),  # a solution with its stochastic simulation
    "plan_path": ("pymetrix.models.plans", "_path"),  # a conditional plan's path
    "plan_periods": ("pymetrix.models.plans", "_periods"),  # a plan's periods
    "solve_plan": ("pymetrix.models.plans", "_solve_plan"),  # a conditional plan solved
    "plan_state_of": ("pymetrix.models.plans", "_state_of"),  # a plan's state
    "corr_pairs": ("pymetrix.models.covariance", "corr_pairs"),  # shock correlations as pairs
    "correlation_matrix": ("pymetrix.models.covariance", "correlation_matrix"),  # shock correlations as a matrix
    "normalise_correlations": ("pymetrix.models.covariance", "normalise"),  # shock correlations as {(a, b): r}, checked
    "shock_covariance": ("pymetrix.models.covariance", "shock_covariance"),  # the shocks' covariance matrix
    "shock_factor": ("pymetrix.models.covariance", "shock_factor"),  # its Cholesky factor
    "decompose_solution": ("pymetrix.models.decompose", "decompose"),  # a solution's shock decomposition
    "path_decomposition": ("pymetrix.models.decompose", "path_decomposition"),  # a path's decomposition
    "decomposition_provenance": ("pymetrix.models.decompose", "with_provenance"),  # a decomposition with its provenance
    "check_eviews": ("pymetrix.models.eviews", "check_eviews"),  # EViews model text or a program, checked (a SourceCheck)
    "eviews_data_functions": ("pymetrix.models.eviews", "DATA_FUNCTIONS"),  # the EViews functions of data
    "eviews_expression": ("pymetrix.models.eviews", "eviews_expression"),  # an expression in EViews's syntax
    "eviews_names": ("pymetrix.models.eviews", "eviews_names"),  # names as EViews writes them
    "fast_enabled": ("pymetrix.models.fast", "enabled"),  # the compiled model functions are on
    "fast_derivatives": ("pymetrix.models.fast", "_derivatives"),  # a model's compiled derivatives
    "fast_static": ("pymetrix.models.fast", "_static"),  # a model's compiled static form
    "fast_functions": ("pymetrix.models.fast", "functions"),  # a model's compiled residual functions
    "fast_parameter_values": ("pymetrix.models.fast", "parameter_values"),  # a model's parameter values for them
    "SourceCheck": ("pymetrix.models.source_check", "SourceCheck"),  # a model text's diagnostics and symbols
    "Symbol": ("pymetrix.models.source_check", "Symbol"),  # a name in a model's text, with its role
    "model_file_exists": ("pymetrix.models.source_files", "model_file_exists"),  # a model file (or one the project keeps) exists
    "read_model_file": ("pymetrix.models.source_files", "read_model_file"),  # a model file's text, or the project's copy
    "refuse_outside_read": ("pymetrix.models.source_files", "refuse_outside_read"),  # reading outside the project refused, where set
    "Simulations": ("pymetrix.models.stochastic", "Simulations"),  # a stochastic simulation's paths
    "stochastic_rng": ("pymetrix.models.stochastic", "_rng"),  # the random generator a stochastic simulation uses
    "stochastic_first_order": ("pymetrix.models.stochastic", "first_order"),  # a first-order solution simulated
    "stochastic_observables": ("pymetrix.models.stochastic", "observables"),  # the observed series of a simulation
    "stochastic_posterior": ("pymetrix.models.stochastic", "posterior"),  # a simulation over posterior draws
    "stochastic_fitted": ("pymetrix.models.stochastic", "_fitted"),  # the fitted equations of a model
    "stochastic_garch": ("pymetrix.models.stochastic", "_garch"),  # an equation with GARCH errors
    "stochastic_errors": ("pymetrix.models.stochastic", "_errors"),  # the errors a simulation draws
    "prior_text": ("pymetrix.models.system", "prior_text"),  # a prior as text
    "ModelLayer": ("pymetrix.models._layer", "ModelLayer"),  # register("model_layer", ModelLayer(package)): where the engine finds the DSGE layer
    "Template": ("pymetrix.models.template_base", "Template"),  # a model with its shocks, measurement and guess
    "regimes_within": ("pymetrix.models.template_base", "_within"),  # the regimes inside a sample, and after it
    "POLICY_RULES": ("pymetrix.policy_rules", "RULES"),  # the policy rules a benchmark compares
    "RealTimeRun": ("pymetrix.real_time_study", "RealTimeRun"),  # how real_time runs a kind of method
    "register_real_time": ("pymetrix.real_time_study", "register_real_time"),  # a kind of method registered for real_time
    "scenario_guarded": ("pymetrix.scenario_sets", "_guarded"),  # a scenario's run, its error kept
    "run_scenarios": ("pymetrix.scenario_sets", "_run_all"),  # jobs run in turn or in processes, as scenarios does
    # 1.17: catalogues, for Data → Get data… (pymetrix.catalogues; docs/design/plugins.md, decision 1, phase 1)
    "register_catalogue": ("pymetrix.catalogues", "register_catalogue"),  # register_catalogue("scheme", catalogue), beside register_reader
    "Catalogue": ("pymetrix.catalogues", "Catalogue"),  # a base class: override children, search, facets, describe, dimensions
    "CatalogueNode": ("pymetrix.catalogues", "Node"),  # a place in a catalogue's tree: folder, table or series
    "CatalogueDescription": ("pymetrix.catalogues", "Description"),  # a series' metadata before it is read
    "CataloguePage": ("pymetrix.catalogues", "Page"),  # a page of a search: items, page, size, total
    "CatalogueFacet": ("pymetrix.catalogues", "Facet"),  # a way to narrow a search: values with counts
    "catalogue_page": ("pymetrix.catalogues", "page_of"),  # a page of a list found whole
    "short_name": ("pymetrix.catalogues", "short_name"),  # a series name made from a store's code (PCPI_LOC.M -> pcpi_loc_m)
    # 1.19: the hit tests of quantile forecasts (value at risk, growth at risk)
    "kupiec": ("pymetrix.stats.evaluation", "kupiec"),  # Kupiec's proportion of failures: kupiec(hits, level) -> TestResult
    "dynamic_quantile": ("pymetrix.stats.evaluation", "dynamic_quantile"),  # Engle and Manganelli's DQ test -> TestResult
}

# Provisional names (docs/design/beta-plan.md, decision 12): a core feature's internals, given a public name for one
# first-party plugin (an alias of a private attribute that at most one of them uses, and pymetrix-macro's helpers from
# pymetrix's private modules). They may change in a minor version of pymetrix, with a CHANGELOG entry; only the
# first-party plugins, released with the core, should use them. Every other name is supported: within major 1, only
# additions (tests/test_extension_api.py pins the names and their parameters, per minor version).
PROVISIONAL = frozenset({
    "at_optimum", "compiled_kalman_available", "compiled_kalman_kernels", "conversion_for", "described_name",
    "dialog_assignments", "dialog_bounds", "dialog_missing", "dialog_model", "dialog_model_fields", "dialog_names",
    "dialog_prior_specs", "dialog_priors", "dialog_regime_problems", "dialog_span", "dialog_values",
    "eviews_blank_comments", "eviews_statements", "EViewsBinary", "EViewsBrackets", "EViewsCall",
    "EViewsCoefficient", "EViewsExpressionError", "EViewsName", "EViewsNegative", "EViewsNumber",
    "fast_derivatives", "fast_static", "figure_notes", "fingerprint", "fit_provenance", "fitted_title", "in_full",
    "mcmc_adapted", "mcmc_autocovariance", "mcmc_chain", "mcmc_proposal_factor", "mcmc_sparsity", "MCMC_TARGET",
    "model_path", "model_record", "ModelLayer", "names_in", "notation_given", "parse_eviews_expression",
    "plan_path", "plan_periods", "plan_state_of", "prepare_model", "provenance_view", "records_forecast",
    "regimes_within", "render_eviews_expression", "RICCATI_TOL", "run_in_processes", "run_scenarios",
    "scenario_guarded", "seed_sequence", "solve_plan", "stochastic_errors", "stochastic_fitted", "stochastic_garch",
    "stochastic_rng", "title_chars", "var_lag_matrices", "var_ma", "VARArrays", "VAREstimate",
    "walk_eviews_expression"
})

__all__ = ["STABLE", "SUPPORTED", "PROVISIONAL", "AIUseNote", "AppInterface", "AppPanel", "ExampleDataset", "MenuLayout",  # noqa: PLE0604
           "ReportNote", "Workspace", *_PUBLIC]  # (_PUBLIC is a dict of names)
SUPPORTED = frozenset(__all__) - PROVISIONAL


def __getattr__(name: str) -> Any:
    if name in _PUBLIC:
        import importlib

        module, attr = _PUBLIC[name]
        value = getattr(importlib.import_module(module), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pymetrix.extension' has no attribute {name!r}")


@dataclass(frozen=True)
class Workspace:
    """A stage of the work on the app's stage bar: its menus, panels and tool shortcuts."""

    key: str
    title: str
    menus: tuple[str, ...] | None  # the menus besides the ones always shown (None: every menu)
    docks: tuple[str, ...] | None  # the panels shown (None: as arranged)
    tools: tuple[str, ...]  # toolbar shortcuts: command class names, or "@" and an app action
    tip: str


@dataclass(frozen=True)
class ExampleDataset:
    """An example dataset a plugin ships: ``Dataset.example(name)`` reads the Parquet file at ``path``. ``path`` may be
    any path-like object; ``os.fspath`` is called on it only when the dataset is loaded, so it can download data the
    plugin may not redistribute into a cache on first use."""

    name: str
    description: str
    path: Any


@dataclass(frozen=True)
class MenuLayout:
    """The order of a plugin's own top menu: command class names, None for a separator, and (title, [entries]) for a
    submenu, as ``pymetrix.commands.menus.MENU_LAYOUT``. A plugin's dialogs in the core menus go at their end."""

    top: str
    entries: Sequence[Any] = ()
    label: str = ""

    def __post_init__(self) -> None:
        if not self.label:
            object.__setattr__(self, "label", self.top)


@dataclass(frozen=True)
class AppPanel:
    """A docked panel: its title, ``create(app) -> QWidget`` and where it docks first (left, right or bottom)."""

    title: str
    create: Callable[[AppInterface], Any]
    area: str = "right"
    label: str = ""

    def __post_init__(self) -> None:
        if self.area not in ("left", "right", "bottom"):
            from .errors import SpecificationError

            raise SpecificationError(f"a panel docks left, right or bottom, not {self.area!r}")
        if not self.label:
            object.__setattr__(self, "label", self.title)


@dataclass(frozen=True)
class AIUseNote:
    """What a plugin adds to a report's statement of AI use (extension API 1.18): ``lines(session)`` returns its
    sentences about how AI was used in the session's work (questions asked, the model, what was sent), or None or an
    empty list for none. They follow the core's lines (the steps an assistant proposed or an AI agent took)."""

    name: str
    lines: Callable[[Any], Sequence[str] | None]


@dataclass(frozen=True)
class ReportNote:
    """A line about each result a report exports (extension API 1.6): ``note(session, name)`` returns the line for the
    result called ``name``, or None for none. The lines go under ``heading``, before the appendix."""

    name: str
    heading: str
    note: Callable[[Any, str], str | None]


def _qt_owner(callback: Any) -> Any:
    """The Qt object ``callback`` is a method of (a panel's ``refresh``), or None (a plain function, or no Qt)."""
    owner = getattr(callback, "__self__", None)
    if owner is None:
        return None
    try:
        from PySide6.QtCore import QObject
    except ImportError:  # pragma: no cover - no Qt, so no panels
        return None
    return owner if isinstance(owner, QObject) else None


def _alive(obj: Any) -> bool:
    """``obj``'s C++ object is still there (False once Qt has deleted it)."""
    try:
        import shiboken6
    except ImportError:  # pragma: no cover
        return True
    return shiboken6.isValid(obj)


@dataclass
class AppInterface:
    """The desktop app as a plugin's panel sees it."""

    _session: Callable[[], Any]
    _selected: Callable[[], str | None]
    _open_dialog: Callable[[type, Any], Any]
    _run: Callable[[Any], Any]
    _status: Callable[[str], None]
    _listeners: list[Callable[[], None]] = field(default_factory=list)
    _open_demo: Callable[[str], None] | None = None  # 1.7; None: this app cannot open demos (open_demo says so)
    _closed: bool = False  # its window has closed (``_close``)

    @property
    def session(self) -> Any:
        """The open session (it changes when another project opens: read it each time)."""
        return self._session()

    def selected(self) -> str | None:
        """The name of the object selected in the Objects panel, if any."""
        return self._selected()

    def open_dialog(self, command_cls: type, initial: Any = None) -> Any:
        """Open a command's dialog, filled in from ``initial`` (a command); the user runs it, or not."""
        return self._open_dialog(command_cls, initial)

    def run(self, command: Any) -> Any:
        """Run a step as the app does: recorded, in the background with progress and Cancel, undoable, and refused
        while another step runs. Returns its result; raises its error."""
        return self._run(command)

    def status(self, message: str) -> None:
        """A message in the status bar."""
        self._status(message)

    def open_demo(self, name: str) -> None:
        """Open the demo project ``name`` (``pymetrix.demos()``) as it first was, as File → Examples → Open demo project does:
        the app asks to save unsaved work first, and nothing changes if the user cancels (extension API 1.7).

        Raises ``NotFoundError`` (with the demos there are) for an unknown name, and ``NotSupportedError`` from an
        interface made without a way to open demos; a panel written for 1.5 too checks for the method, or catches it."""
        if self._open_demo is None:
            from .errors import NotSupportedError

            raise NotSupportedError("this app cannot open demo projects from a panel: use File → Examples → Open demo project…")
        self._open_demo(name)

    def on_history_changed(self, callback: Callable[[], None]) -> None:
        """Call ``callback`` whenever a step is run, undone or the session replaced. A method of a Qt object (a
        panel's ``refresh``) is called while that object lives: once it is deleted it is dropped, not called."""
        if self._closed:
            return  # its window has closed: nothing of it follows the history any more
        self._listeners.append(callback)
        owner = _qt_owner(callback)
        if owner is not None:
            owner.destroyed.connect(lambda *_: self._drop(callback))

    def _drop(self, callback: Callable[[], None]) -> None:
        self._listeners[:] = [c for c in self._listeners if c is not callback and c != callback]

    def _close(self) -> None:
        """The app's window has closed: its panels stop following the history (a later window's code, run in the
        console all windows share, must not refresh a closed window's panels, whose widgets Qt may have deleted)."""
        self._closed = True
        self._listeners.clear()

    def _changed(self) -> None:
        if self._closed:
            return
        for callback in list(self._listeners):
            owner = _qt_owner(callback)
            if owner is not None and not _alive(owner):
                self._drop(callback)  # its panel is gone (deleted without the app seeing it): never touch its widgets
                continue
            try:
                callback()
            except Exception:  # noqa: BLE001 - a panel's mistake must not stop the app refreshing
                pass
