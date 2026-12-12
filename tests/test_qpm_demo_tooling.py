"""Tools the QPM demo's review asked for, checked on their own: fans of several series in one panel, scenarios named
in words in a comparison's legends, and a fan chart's note on how it was made."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, fan_chart
from pymetrix.errors import NotFoundError, SpecificationError


def _gaps():
    index = pd.period_range("2024Q1", periods=8, freq="Q", name="time")
    frame = pd.DataFrame({"a": np.linspace(-1, 0, 8), "a_se": 0.5, "b": np.linspace(-2, -1, 8), "b_se": 0.4}, index=index)
    return Dataset.from_frame(frame).with_info("a", label="Gap, one filter").with_info("b", label="Gap, another")


def test_a_fan_chart_of_several_series_can_share_one_panel():
    data = _gaps()
    apart = data.plot(["a", "b"], kind="fan", coverages=[0.9])
    together = data.plot(["a", "b"], kind="fan", coverages=[0.9], overlay=True)
    assert len(apart.panels) == 2 and len(together.panels) == 1 and len(together.panels[0].layers) == 2
    assert [layer.label for layer in together.panels[0].layers] == ["Gap, one filter", "Gap, another"]  # the legend, in words
    with pytest.raises(SpecificationError, match="overlay is for kind='fan'"):
        data.plot(["a", "b"], overlay=True)


def test_the_plot_series_dialog_records_it():
    from pymetrix.commands import PlotSeries, Session

    s = Session()
    s.objects["gaps"] = _gaps()
    s.run(PlotSeries("a, b", data="gaps", kind="fan", overlay=True, coverages="90", name="fig"))
    assert "overlay=True" in s.script() and len(s["fig"].panels) == 1


def test_scenarios_are_named_in_words_in_a_comparisons_legends():
    pytest.importorskip("pymetrix_macro")
    from pymetrix import compare_solutions, templates

    qpm = templates.qpm()
    data = qpm.system().filter(Dataset.example("sample_open_economy"))  # the filtered state the solution starts from
    sol = qpm.solve()
    from pymetrix import Scenario

    base = sol.solve(data, ("2025Q1", "2025Q4"))
    held = sol.solve(data, ("2025Q1", "2025Q4"), Scenario(shift={"e_rs": {"2025Q1": 1.0}}, unanticipated=["e_rs"]))
    c = compare_solutions(baseline=base, held=held).showing(["rs"], labels={"held": "Rate 1 point higher"})
    assert c.shown == ("rs",) and c.labels == {"held": "Rate 1 point higher"}
    assert [layer.label for layer in c.plot(deviations=True).panels[0].layers] == ["Rate 1 point higher"]
    assert c.showing(labels={"baseline": "The rule"}).shown == ("rs",)  # labels added, the variables kept
    with pytest.raises(NotFoundError, match="no scenario 'nope' to label"):
        c.showing(labels={"nope": "x"})


def test_a_fan_chart_says_under_it_how_it_was_made():
    path = pd.Series([2.0, 2.2, 2.1], index=pd.period_range("2027Q1", periods=3, freq="Q"), name="pi")
    fan = fan_chart(path, "pi", uncertainty=0.5, skew=0.1, thresholds=[1, 3], note="Model-based widths, with a judgemental skew")
    assert fan.note == "Model-based widths, with a judgemental skew"
    assert fan.plot().footnote.startswith("Model-based widths, with a judgemental skew\nBands of")
    from pymetrix.views import view_sections

    assert "each period's own probability" in dict(view_sections(fan))["Probabilities"].title
