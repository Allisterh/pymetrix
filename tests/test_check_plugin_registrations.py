"""``pymetrix.testing.check_plugin`` counts everything a plugin can register, not only the declarative groups: a
plugin made of commands, views, menus, a workspace, a report template, recorded calls and a help topic
(pymetrix-fiscal), or of a reader alone (pymetrix-timeseriesdesk), conforms; one that registers nothing still fails."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from pymetrix import _api, help, plugins
from pymetrix.io import registry as io_registry
from pymetrix.testing import _plugin_registrations, check_plugin

NAME = "pymetrix-checkkit-test"


@dataclass
class _KitResult:
    value: float = 1.0


def _views(obj):
    import pandas as pd

    return [("Summary", pd.DataFrame({"value": [obj.value]}))]


def _read(location, **kwargs):  # a reader for the "checkkit" scheme
    raise NotImplementedError


@pytest.fixture()
def cleanup():
    """Remove what a test plugin registered, so other tests do not see it."""
    yield
    for group in plugins.GROUPS:
        reg = plugins.registry(group)
        for key in [k for k, e in reg._entries.items() if e.plugin.name == NAME]:
            del reg._entries[key]
    for cid in [cid for cid, spec in _api.API_CALLS.items() if spec.plugin == NAME]:
        del _api.API_CALLS[cid]
    for topic in ("checkkit-topic",):
        help._TOPICS.pop(topic, None)
        help._TOPIC_MODULES.pop(topic, None)
        help._TOPIC_PLUGINS.pop(topic, None)
    io_registry._READERS.pop("checkkit", None)
    plugins._PLUGINS.pop(NAME, None)


def test_a_plugin_of_views_calls_and_a_help_topic_conforms(cleanup):
    from pymetrix.extension import PluginInfo, add_help_topic, api, plugin_context, register_view

    info = PluginInfo(name=NAME, version="0.1", license="BSD-3-Clause")
    with plugin_context(info):
        register_view(_KitResult, _views)

        @api("checkkit:make_result")
        def make_result(value: float = 1.0) -> _KitResult:
            return _KitResult(value)

        add_help_topic("checkkit-topic", "A test plugin's topic", "Background for the conformance kit's test.")
    found = _plugin_registrations(info)
    assert {k: len(v) for k, v in found.items()} == {"views": 1, "calls": 1, "help topics": 1}
    assert found["calls"] == ["checkkit:make_result"] and found["help topics"] == ["checkkit-topic"]
    entries = check_plugin(info)
    assert [e.group for e in entries] == ["views"]


def test_a_reader_alone_is_a_registration_and_nothing_is_not(cleanup):
    from pymetrix.extension import PluginInfo, register_reader

    info = PluginInfo(name=NAME, version="0.1", license="BSD-3-Clause")
    plugins.add_plugin(info)
    with pytest.raises(AssertionError, match="registers nothing"):
        check_plugin(info)
    import sys

    module = sys.modules[__name__]
    saved = getattr(module, "PLUGIN", None)
    module.PLUGIN = info  # the plugin's package is the module that holds its PLUGIN, as pymetrix_timeseriesdesk
    try:
        register_reader("checkkit", _read)
        assert _plugin_registrations(info) == {"readers": ["checkkit"]}
        assert check_plugin(info) == []
    finally:
        if saved is None:
            del module.PLUGIN
        else:
            module.PLUGIN = saved


def test_pymetrix_fiscal_conforms():
    """pymetrix-fiscal registers no declarative extension: its commands, views, menu, workspace, report template,
    datasets, recorded calls and help topic are what the kit counts and checks."""
    fiscal = pytest.importorskip("pymetrix_fiscal")
    from pymetrix.testing import DECLARATIVE_GROUPS

    found = _plugin_registrations(fiscal.PLUGIN)
    assert not set(found) & set(DECLARATIVE_GROUPS)
    assert {"commands", "views", "menus", "workspaces", "report_templates", "datasets", "calls", "help topics"} <= set(found)
    assert sorted(found["help topics"]) == ["cyclically-adjusted-balance", "debt-sustainability"]
    assert {"fiscal:debt_profile", "fiscal:project_debt", "fiscal:stress_debt",
            "fiscal:cyclically_adjusted_balance"} <= set(found["calls"])
    entries = check_plugin(fiscal.PLUGIN)
    assert {e.group for e in entries} >= {"commands", "views", "menus", "workspaces", "report_templates", "datasets"}
    assert all(e.plugin.name == "pymetrix-fiscal" for e in entries)


def test_pymetrix_official_stats_conforms():
    """pymetrix-official-stats (phase 1a, a Python API) registers its recorded call and example dataset, which the kit
    counts and checks."""
    official = pytest.importorskip("pymetrix_official_stats")
    from pymetrix.testing import DECLARATIVE_GROUPS

    found = _plugin_registrations(official.PLUGIN)
    assert not set(found) & set(DECLARATIVE_GROUPS)
    assert {"datasets", "calls"} <= set(found)
    assert "officialstats:price_index" in found["calls"]
    entries = check_plugin(official.PLUGIN)
    assert {e.group for e in entries} >= {"datasets"}
    assert all(e.plugin.name == "pymetrix-official-stats" for e in entries)


def test_pymetrix_text_conforms():
    """pymetrix-text (phases 1 and 2) registers no declarative extension: its dialogs, views, menu, workspace, example dataset,
    recorded calls and help topics are what the kit counts and checks."""
    text = pytest.importorskip("pymetrix_text")
    from pymetrix.testing import DECLARATIVE_GROUPS

    found = _plugin_registrations(text.PLUGIN)
    assert not set(found) & set(DECLARATIVE_GROUPS)
    assert {"commands", "views", "menus", "workspaces", "datasets", "calls", "help topics"} <= set(found)
    assert sorted(found["help topics"]) == ["text-as-data", "text-complexity", "text-tone-and-dictionaries",
                                            "text-topic-models"]
    assert {"text:corpus.read", "text:tone", "text:complexity", "text:similarity", "text:to_series", "text:topic_model.fit",
            "text:fitted_topic_model.shares", "text:conceptual_complexity"} <= set(found["calls"])
    entries = check_plugin(text.PLUGIN)
    assert {e.group for e in entries} >= {"commands", "views", "menus", "workspaces", "datasets"}
    assert all(e.plugin.name == "pymetrix-text" for e in entries)
