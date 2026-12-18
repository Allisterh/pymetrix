"""The assistant's part of a report's "Use of AI" (pymetrix's AIUseNote, extension API 1.18), from its record: the
questions and the model, what was sent, the tables sent, and what became of the proposals."""

import pytest
from pymetrix_assistant import audit, register

from pymetrix import plugins
from pymetrix.commands import ExportReport, FitVAR, LoadExample, Session


def _asked(session, q, **extra):
    audit.append(session, "asked", question=q, provider="anthropic", model="claude-x", mode="metadata_only", text="?",
                 sent="{}", reply="ok", proposals=[{"n": 1, "command": "FitVAR", "code": "var = ...", "why": ""},
                                                  {"n": 2, "command": "VARLagOrder", "code": "...", "why": ""}], **extra)


def test_nothing_asked_nothing_said():
    assert audit.ai_use_lines(Session()) == []


def test_the_questions_what_was_sent_and_the_fate_of_each_proposal():
    s = Session()
    _asked(s, 1)
    audit.append(s, "opened", question=1, proposal=1, command="FitVAR", step=2, changed=["lags"])
    audit.append(s, "skipped", question=1, proposal=2, command="VARLagOrder")
    audit.append(s, "shown", question=1, object="data", section="", sent=True, text="...")
    lines = audit.ai_use_lines(s)
    assert lines[0] == ("An AI assistant (the pymetrix-assistant plugin) was asked 1 question, answered by Claude "
                        "(claude-x).")
    assert lines[1].startswith("What it was sent: metadata only to Anthropic: the names, kinds, sizes and periods")
    assert lines[2] == "1 table was sent to it when it asked to see them."
    assert lines[3] == ("It proposed 2 steps: 1 run by a person (1 after changing settings) and 1 skipped. It runs "
                        "nothing itself and never writes code.")


def test_a_local_model_is_said_to_keep_everything_on_the_computer():
    s = Session()
    audit.append(s, "asked", question=1, provider="local", model="qwen3:8b", mode="local_model", full=True, text="?",
                 sent="{}", reply="ok", proposals=[])
    lines = audit.ai_use_lines(s)
    assert "answered by qwen3:8b on this computer" in lines[0]
    assert "to a model running on this computer, so nothing left it, with full context" in lines[1]
    assert lines[-1] == "It proposed no steps; it runs nothing itself and never writes code."


def test_registered_its_lines_reach_the_report(tmp_path):
    if "ai_use" not in plugins.GROUPS:  # its floor, pymetrix 0.1.0a29, has extension API 1.17: nothing to register with
        pytest.skip("needs a pymetrix with extension API 1.18 (the report's statement of AI use)")
    saved = dict(plugins.registry("ai_use")._entries)
    try:
        register()
        assert any(e.name == "assistant" for e in plugins.registry("ai_use").entries())
        s = Session()
        s.run(LoadExample("sample_macro"))
        with s.proposing(FitVAR, "Claude"):
            s.run(FitVAR(data="data", variables="c, y", lags="2", name="var"))
        _asked(s, 1)
        audit.append(s, "opened", question=1, proposal=1, command="FitVAR", step=2)
        path = tmp_path / "r.md"
        s.run(ExportReport(objects="var", path=str(path)))
        text = path.read_text(encoding="utf-8")
        assert "## Use of AI" in text and "was asked 1 question" in text and "Step 2 (proposed by Claude)" in text
    finally:
        plugins.registry("ai_use")._entries = saved
