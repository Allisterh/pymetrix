"""A shared project opens without trusting its typed code when that code is only comments, and reads pymetrix's own
examples; series added from other data name both sources in the provenance of what is made from them; a surveillance
heatmap says what its colours, hatching and group rows show, and draws one group at a time."""

import warnings

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, surveillance_heatmap
from pymetrix.commands import (
    GenerateSeries,
    LoadExample,
    Session,
    load_project,
    save_project,
)
from pymetrix.commands.project import project_code


@pytest.fixture
def reviewer(tmp_path, monkeypatch):
    """Projects saved by one user, opened by another (who has trusted nothing)."""
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "author"))

    def switch():
        monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "reviewer"))

    return switch


def test_a_note_in_comments_does_not_stop_a_shared_project_opening(tmp_path, reviewer):
    s = Session()
    s.run_code("# where the data come from: a note, nothing to run")
    s.run(LoadExample("sample_macro"))
    s.run(GenerateSeries("ly", "log(y)"))
    path = save_project(s, tmp_path / "noted.pymx")
    reviewer()
    assert not project_code(path).needs_trust  # nothing to trust: no question asked
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # and no warning that code was not run
        opened = load_project(path, trust=False)
    assert all(r.ok for r in opened.history) and np.allclose(opened["data"].frame["ly"], s["data"].frame["ly"])


def test_code_that_runs_still_needs_trust(tmp_path, reviewer):
    s = Session()
    s.run_code("# a note\nx = 1")
    path = save_project(s, tmp_path / "code.pymx")
    reviewer()
    assert project_code(path).needs_trust
    with pytest.warns(UserWarning, match="1 step"):
        opened = load_project(path, trust=False)
    assert "x" not in opened.objects


def test_an_example_is_read_when_a_project_that_is_not_trusted_is_opened(tmp_path, reviewer):
    s = Session()
    s.run(LoadExample("sample_macro"))
    s.run_code("y2 = 2")  # typed code: the project is not trusted, and opens confined to itself
    path = save_project(s, tmp_path / "example.pymx")
    reviewer()
    with pytest.warns(UserWarning):
        opened = load_project(path, trust=False)
    assert "data" in opened.objects  # installed with pymetrix: not a file outside the project


def test_a_snapshot_example_is_kept_in_the_project_and_an_ordinary_one_is_not(tmp_path):
    import json
    from zipfile import ZipFile

    from pymetrix.commands.session import load_target, snapshot_example

    assert snapshot_example("em_gdp") and not snapshot_example("sample_macro") and not snapshot_example("no_such_example")
    assert load_target(LoadExample("em_gdp", name="gdp")) == "gdp" and load_target(LoadExample("sample_macro")) is None
    s = Session()
    s.run(LoadExample("em_gdp", name="gdp"))
    s.run(LoadExample("sample_macro"))
    with ZipFile(save_project(s, tmp_path / "kept.pymx")) as archive:
        assert json.loads(archive.read("manifest.json"))["datasets"] == ["gdp"]


def test_series_added_from_other_data_name_both_sources():
    from pymetrix.views import _vintage_text

    gdp = Dataset.example("em_gdp")
    flows = Dataset.example("em_capital_flows").add_from(gdp, "gdp")
    assert flows.meta.extra["added_from"] == [dict(gdp.meta.vintage)]
    assert flows.add_from(gdp.with_series(g2="gdp"), "g2").meta.extra["added_from"] == [dict(gdp.meta.vintage)]  # once
    assert gdp.meta.vintage["dates"] == {"retrieved": "2026-12-12", "bop_updated": "2026-12-09", "weo_released": "2026-10-13"}
    hm = surveillance_heatmap(flows.wide("gdp"), ["gdp_BRA", "gdp_MEX"], normalise="level")
    request = hm.provenance.vintage_request
    assert request["policy"] == "combined" and [p["name"] for p in request["parts"]] == ["em_capital_flows", "em_gdp"]
    text = _vintage_text(request)
    assert text.startswith("example data em_capital_flows") and "; and example data em_gdp" in text
    assert "retrieved 2026-12-12; BOP updated 2026-12-09; WEO released 2026-10-13" in text


def _panel() -> Dataset:
    index = pd.period_range("2000Q1", periods=24, freq="Q", name="time")
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({f"x{k}": rng.normal(size=24) for k in range(24)}, index=index)
    frame.iloc[:4, 0] = np.nan
    return Dataset.from_frame(frame)


def test_the_notes_follow_the_colours_and_say_what_is_hatched_and_averaged():
    data = _panel()
    names = list(data.names)
    groups = {"a": names[:12], "b": names[12:]}
    z = surveillance_heatmap(data, names, groups=groups, order="group")
    assert list(z.table().notes[:3]) == ["Colours: z-score (all periods up to each date); red is worse, blue is better.",
                                   "Hatched: no value in that period.",
                                   "Group rows (average): the mean over the group's rows with a value in each period."]
    counts = surveillance_heatmap(data.with_series(**{n: f"abs({n})" for n in names}), names, normalise="level", cmap="Blues",
                                  groups=groups, composite="none", legend="how far from zero", note="Hatched: not yet reported.")
    notes = counts.table().notes
    assert notes[0] == "Colours: how far from zero; the darker, the higher." and notes[-1] == "Hatched: not yet reported."
    assert not any(n.startswith("Hatched: no value") for n in notes)  # the note says why instead
    assert counts.latest.loc["a (average)", "rows with a value"] == 12 and np.isnan(counts.latest.loc["x0", "rows with a value"])


def test_a_group_is_drawn_alone_and_a_large_grouped_heatmap_has_a_view_for_each():
    from pymetrix.views import view_sections

    data = _panel()
    names = list(data.names)
    hm = surveillance_heatmap(data, names, groups={"a": names[:12], "b": names[12:]}, about="How it is made.\n\nAnd why.")
    figure = hm.plot(group="b")
    assert figure.title == "b: z-score (all periods up to each date)" and figure.panels[0].layers[0].values.shape[0] == 13
    with pytest.raises(Exception, match="no group 'c'"):
        hm.plot(group="c")
    titles = [t for t, _ in view_sections(hm)]
    assert "Graph: a" in titles and "Graph: b" in titles and "About" in titles
    assert hm.about_table().rows == [["How it is made."], ["And why."]]
    small = surveillance_heatmap(data, names[:4], groups={"a": names[:2], "b": names[2:4]})
    assert not any(t.startswith("Graph: ") for t, _ in view_sections(small))  # few rows: all at once is readable


def test_late_latest_readings_are_counted():
    data = _panel()
    frame = data.frame.copy()
    frame.iloc[-2:, 3] = np.nan
    hm = surveillance_heatmap(Dataset.from_frame(frame), list(data.names), normalise="level")
    assert "1 of 24 rows' latest readings are from before 2005Q4." in hm.latest_table().notes
