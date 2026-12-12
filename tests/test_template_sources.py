"""Where a template's values come from: Template.with_sources, the Template model dialog's Sources and the window's
Source columns (the QPM demo's calibration states the source of every value)."""

import pytest

from pymetrix.errors import SpecificationError

templates = pytest.importorskip("pymetrix_macro.templates")


def test_with_sources_adds_a_source_to_each_value_and_refuses_unknown_names():
    qpm = templates.qpm(g_ss=1.5).with_sources({"g_ss": "the central bank's estimate", "sd_e_pi": "estimated"})
    assert qpm.sources == {"g_ss": "the central bank's estimate", "sd_e_pi": "estimated"}
    assert qpm.with_sources({"pi_ss": "the target"}).sources["g_ss"] == "the central bank's estimate"  # added to those given
    assert qpm.model.params["g_ss"] == 1.5 and templates.qpm().sources == {}
    with pytest.raises(SpecificationError, match="no parameter or shock size 'nope'"):
        qpm.with_sources({"nope": "x"})
    with pytest.raises(SpecificationError, match="give a source for g_ss"):
        qpm.with_sources({"g_ss": " "})


def test_the_dialog_records_them_and_the_window_shows_them():
    from pymetrix.commands import LoadTemplate, Session
    from pymetrix.views import view_sections

    s = Session()
    s.run(LoadTemplate("qpm", params="g_ss=1.5", sources="g_ss: the central bank's estimate\nsd_e_pi: estimated", name="qpm"))
    assert "templates.qpm(g_ss=1.5).with_sources({'g_ss': \"the central bank's estimate\", 'sd_e_pi': 'estimated'})" in s.script()
    views = dict(view_sections(s["qpm"]))
    params, shocks = views["Parameters"], views["Shocks"]
    assert params.columns[-1] == "source" and params.rows[params.index.index("g_ss")][-1] == "the central bank's estimate"
    assert shocks.rows[shocks.index.index("e_pi")] == [1.0, "estimated"]
    assert LoadTemplate("qpm", sources="g_ss the bank").validate(s) == ["write each source as parameter: source, not 'g_ss the bank'"]
    s.run(LoadTemplate("qpm", name="plain"))  # without sources: no Source column
    assert "source" not in dict(view_sections(s["plain"]))["Parameters"].columns
