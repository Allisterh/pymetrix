"""The report's statement of AI use (extension API 1.18): the steps an assistant proposed (CommandRecord.proposed_by)
and an AI agent took (CommandRecord.agent, marked by commands.events.acting), each with its code, and what plugins add
(AIUseNote), under "Use of AI"; written into the recorded script so a replay says the same; none when the record shows
no AI use."""

import pytest

from pymetrix import plugins
from pymetrix.commands import (
    ExportReport,
    FitVAR,
    LoadExample,
    Session,
    load_project,
    save_project,
)
from pymetrix.commands.events import Actor, acting
from pymetrix.commands.report import ai_use_statement
from pymetrix.commands.script_export import build_script
from pymetrix.extension import AIUseNote, PluginInfo, plugin_context


@pytest.fixture
def notes():
    saved = dict(plugins.registry("ai_use")._entries)
    yield
    plugins.registry("ai_use")._entries = saved


def _session(ai: bool = True) -> Session:
    s = Session()
    s.run(LoadExample("sample_macro"))
    if not ai:
        s.run(FitVAR(data="data", variables="c, y", lags="2", name="var"))
        return s
    with s.proposing(FitVAR, "Claude"):
        s.run(FitVAR(data="data", variables="c, y", lags="2", name="var"))
    with acting(s, Actor("agent", "Claude Code", "mcp")):
        s.run(FitVAR(data="data", variables="c, y, i", lags="1", name="var3"))
    return s


def test_no_ai_in_the_record_no_statement(tmp_path):
    s = _session(ai=False)
    assert ai_use_statement(s) == []
    s.run(ExportReport(objects="var", path=str(tmp_path / "r.md")))
    assert "Use of AI" not in (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "ai_use" not in s.history[-1].code


def test_the_steps_an_assistant_proposed_and_an_agent_took_are_named_with_their_code(tmp_path):
    s = _session()
    assert s.history[1].proposed_by == "Claude" and s.history[1].agent == ""
    assert s.history[2].agent == "Claude Code" and s.history[2].proposed_by == ""
    lines = ai_use_statement(s)
    assert lines[0] == ("Of the 3 steps recorded in this project, 1 was proposed by an AI assistant (Claude) and run "
                        "by a person from its dialog, and 1 was taken by an AI agent (Claude Code) through pymetrix's "
                        "MCP server.")
    assert lines[1] == "Step 2 (proposed by Claude): var = VAR(['c', 'y'], lags=2).fit(data)"
    assert lines[2].startswith("Step 3 (taken by Claude Code): var3 = VAR(")
    assert "Work done outside pymetrix is not recorded here." in lines[-1]
    path = tmp_path / "r.md"
    s.run(ExportReport(objects="var", path=str(path)))
    text = path.read_text(encoding="utf-8")
    assert text.index("## Use of AI") < text.index("Appendix: where the numbers come from")
    assert lines[1] in text
    # the recorded script writes the same statement, as it was when the report was written
    assert f"report.ai_use({lines!r})" in s.history[-1].code
    script = build_script(s)
    assert "# proposed by Claude (an assistant); run from its dialog" in script
    assert "# taken by Claude Code (an AI agent, through pymetrix's MCP server)" in script


def test_the_option_turns_it_off(tmp_path):
    s = _session()
    s.run(ExportReport(objects="var", path=str(tmp_path / "r.md"), ai_use=False))
    assert "Use of AI" not in (tmp_path / "r.md").read_text(encoding="utf-8")


def test_a_project_keeps_who_took_each_step(tmp_path):
    s = _session()
    save_project(s, tmp_path / "p.pymx")
    again = load_project(tmp_path / "p.pymx")
    assert [(r.proposed_by, r.agent) for r in again.history] == [("", ""), ("Claude", ""), ("", "Claude Code")]
    assert ai_use_statement(again) == ai_use_statement(s)


def test_a_recalculation_is_not_the_agents_step():
    s = _session()
    with acting(s, Actor("agent", "Claude Code", "mcp")):
        s._recomputing = True
        try:
            s.run(FitVAR(data="data", variables="c, y", lags="1", name="var1"))
        finally:
            s._recomputing = False
    assert s.history[-1].agent == ""


def test_plugins_add_their_lines_and_a_failing_one_is_left_out(notes, tmp_path):
    def broken(session):
        raise RuntimeError("no")

    with plugin_context(PluginInfo(name="pymetrix-helper", version="0.1")):
        plugins.register("ai_use", AIUseNote("helper", lambda s: ["The helper was asked 2 questions."]), name="helper")
        plugins.register("ai_use", AIUseNote("broken", broken), name="broken")
    s = _session(ai=False)
    with pytest.warns(UserWarning, match="AI-use note .*broken.* failed"):
        lines = ai_use_statement(s)
    assert lines[0] == "The helper was asked 2 questions."  # no step proposed or taken: the plugin's lines alone
    assert lines[-1].startswith("An AI assistant only proposes steps")
