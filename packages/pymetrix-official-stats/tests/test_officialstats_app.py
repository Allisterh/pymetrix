"""The plugin in the app: its registrations (help, dialogs, views, menu, workspace, report template, example data),
the dialogs run as steps and their recorded script replaying to the same numbers, the results' views, the settings
written as text, and a result saved and read back."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.commands import LoadExample, Session
from pymetrix.errors import SpecificationError
from pymetrix.plugins import registry
from pymetrix.testing import check_form, check_help, check_result
from pymetrix.views import view_sections
from pymetrix_official_stats import (PLUGIN, Classification, ElementaryAggregate, PriceIndex, PriceIndexSpec,
                                     QualityAdjustment, WeightSet, price_index)
from pymetrix_official_stats.app import (CompilePriceIndex, LinkPriceIndices, ReadClassification, ReadWeights,
                                         SetQualityAdjustment, parse_aggregates)
from pymetrix_official_stats.datasets import example_classification, example_quotes, example_weights

DIALOGS = [ReadClassification, ReadWeights, SetQualityAdjustment, CompilePriceIndex, LinkPriceIndices]


@pytest.fixture(scope="module")
def session():
    s = Session()
    s.run(LoadExample(dataset="cpi_classification_example", name="classification_table"))
    s.run(LoadExample(dataset="cpi_weights_example", name="weights_table"))
    s.run(LoadExample(dataset="cpi_quotes_example", name="quotes"))
    s.run(ReadClassification(level_names="division, group, class", title="example COICOP"))
    s.run(ReadWeights(weight_period="2023", source="simulated HBS 2023"))
    s.run(CompilePriceIndex(aggregation="Young (the weight period's shares)", rules="CPI Manual 2020",
                            seasonal="01.1.3", aggregates="07.1.2: regulated carry-forward"))
    # weights price-updated by the first index, a Lowe index from December 2025, linked onto the first in December
    s.run(ReadWeights(weight_period="2024-12", source="the 2023 weights, price-updated", prices="cpi",
                      price_reference="2025-12", name="weights_2025", data="weights_table"))
    return s


def _direct() -> PriceIndex:
    spec = PriceIndexSpec(example_classification(), aggregation="young", rules="cpi-manual-2020",
                          aggregates=[ElementaryAggregate("01.1.3", seasonal=True),
                                      ElementaryAggregate("07.1.2", regulated=True, imputation="carry-forward")])
    return price_index(spec, prices=Dataset.example("cpi_quotes_example"), weights=example_weights())


def test_the_plugin_registers_through_the_extension_api():
    from pymetrix.plugins import GROUPS

    groups = {g for g in GROUPS for e in registry(g).entries() if e.plugin.name == PLUGIN.name}
    assert {"commands", "views", "menus", "workspaces", "report_templates", "datasets"} <= groups
    assert registry("menus").get("official_statistics").obj.entries == ["ReadClassification", "ReadWeights", None,
                                                                        "SetQualityAdjustment", "CompilePriceIndex",
                                                                        "LinkPriceIndices", None, "DefineQNARound",
                                                                        "CompileQNA", "CompareQNARounds", None,
                                                                        "WriteSdmx"]
    assert registry("report_templates").get("cpi_release").obj.name == "cpi_release"
    for name in ("cpi_quotes_example", "cpi_classification_example", "cpi_weights_example"):
        assert Dataset.example(name).meta.description


@pytest.mark.parametrize("cls", DIALOGS)
def test_the_dialogs_forms_and_help(cls):
    check_form(cls)
    check_help(cls, background_required=True)
    assert cls.topics == ("price-index-compilation",)


def test_the_dialogs_give_the_index_the_api_gives(session):
    got, want = session.objects["cpi"], _direct()
    pd.testing.assert_frame_equal(got.levels, want.levels, rtol=1e-14)
    assert isinstance(session.objects["coicop"], Classification) and session.objects["coicop"].level_names == (
        "division", "group", "class")
    assert isinstance(session.objects["weights"], WeightSet) and session.objects["weights"].weight_period == "2023"
    assert session.objects["weights_2025"].updated and session.objects["weights_2025"].price_reference_period == "2025-12"


def test_the_script_replays_to_the_same_numbers(session):
    session.run(CompilePriceIndex(weights="weights_2025", price_reference="2025-12", seasonal="01.1.3",
                                  aggregates="07.1.2: regulated carry-forward", name="cpi_new"))
    session.run(LinkPriceIndices(old="cpi", new="cpi_new", at="2025-12", name="cpi_linked"))
    script = session.script()
    assert "from pymetrix_official_stats.app import compile_price_index" in script
    assert ("compile_price_index(quotes, coicop, weights, seasonal=('01.1.3',), aggregates='07.1.2: regulated "
            "carry-forward', aggregation='young', rules='cpi-manual-2020', name='cpi')") in script
    ns = dict(session.initial)
    exec(script, ns)  # noqa: S102 - the script the steps recorded replays
    for key in ("cpi", "cpi_new", "cpi_linked"):
        pd.testing.assert_frame_equal(ns[key].levels, session.objects[key].levels, rtol=1e-14)
    linked = session.objects["cpi_linked"]
    assert linked.periods[0] == session.objects["cpi"].periods[0] and linked.periods[-1] == session.objects["cpi_new"].periods[-1]
    path = linked.contributions_path()
    np.testing.assert_allclose(path.drop(columns="total").sum(axis=1), path["total"], atol=1e-10)  # across the link too


def test_the_views(session):
    tabs = [t for t, _ in view_sections(session.objects["cpi"])]
    assert tabs[:5] == ["Summary", "Index tree", "Contributions", "Contributions table", "Graph"]
    assert {"Indices", "Elementary aggregates", "Weights", "Imputed", "Provenance"} <= set(tabs)
    check_result(session.objects["cpi"], plugin="pymetrix-official-stats")
    assert [t for t, _ in view_sections(session.objects["coicop"])] == ["Summary", "Codes"]
    assert [t for t, _ in view_sections(session.objects["weights"])] == ["Summary", "Weights"]


def test_the_index_tree_and_the_aggregates():
    cpi = _direct()
    tree = cpi.tree()
    assert list(tree.index[:3]) == ["all", "01", "01.1"] and tree.loc["all", "weight"] == 100.0
    assert tree.attrs["over"] == 12 and tree.attrs["period"] == "2026-12"
    np.testing.assert_allclose(tree.loc["all", "change over 12"], cpi.change("2026-12", 12), rtol=1e-12)
    divisions = tree[tree["level"] == 1]
    np.testing.assert_allclose(divisions["contribution"].sum(), cpi.change("2026-12", 12), rtol=1e-10)
    np.testing.assert_allclose(divisions["weight"].sum(), 100.0, rtol=1e-12)
    detail = cpi.aggregates()
    assert detail.loc["01.1.3", "seasonal"] and detail.loc["07.1.2", "regulated"]
    assert detail.loc["01.1.3", "periods filled"] > 0  # out of season: filled from the level above
    text = detail.to_string() + tree.to_string()
    assert "P0" not in text  # counts only: no product identifier


def test_the_settings_written_as_text():
    default = ElementaryAggregate(formula="jevons")
    got = {ea.code: ea for ea in parse_aggregates("01.1.3: carli direct seasonal; 07.1.2: regulated carry-forward max=6\n"
                                                  "01.1.2: urban=60 rural=40 fallback=carry-forward", default)}
    assert got["01.1.3"].formula == "carli" and not got["01.1.3"].chained and got["01.1.3"].seasonal
    assert got["07.1.2"].imputation == "carry-forward" and got["07.1.2"].max_imputed == 6 and got["07.1.2"].regulated
    assert got["01.1.2"].strata == {"urban": 60.0, "rural": 40.0} and got["01.1.2"].fallback == "carry-forward"
    for bad in ("01.1.3 carli", "01.1.3: sideways", "01.1.3: max=-1", "01.1.3: urban=0", "01.1.3: replace=guess"):
        with pytest.raises(SpecificationError):
            parse_aggregates(bad, default)
    # what a line does not say is the default's: its seasonal and regulated marks and quality adjustment too
    marked = ElementaryAggregate(seasonal=True, regulated=True, quality=QualityAdjustment("quantity", size="grams"))
    (ea,) = parse_aggregates("01.1.3: dutot", marked)
    assert ea.seasonal and ea.regulated and ea.quality == marked.quality and ea.formula == "dutot"
    (ea,) = parse_aggregates("01.1.3: replace=bridged-overlap", marked)
    assert ea.quality == QualityAdjustment("bridged-overlap", size="grams")


def test_the_dialogs_validate():
    s = Session()
    assert ReadWeights().validate(s)  # no weight reference period
    assert ReadWeights(weight_period="2023", prices="cpi").validate(s)  # prices without the period
    assert LinkPriceIndices(old="cpi", new="cpi").validate(s)
    assert not ReadWeights(weight_period="2023").validate(s)


def test_a_rule_set_refuses_in_the_dialog(session):
    with pytest.raises(Exception, match="cpi-manual-2020|Carli"):
        session.objects["refused"] = CompilePriceIndex(formula="Carli (arithmetic mean of price relatives)",
                                                       rules="CPI Manual 2020", name="refused").run(session)


def test_a_result_saved_and_read_back(session, tmp_path):
    from pymetrix import load_result, save_result

    saved = load_result(save_result(session.objects["cpi"], tmp_path / "cpi"))
    assert [t for t, _ in view_sections(saved)][:-1] == [t for t, _ in view_sections(session.objects["cpi"])]


def _quotes_with_replacements() -> Dataset:
    """The example quotes with one product of 01.1.1 replaced from July 2026 by a product of twice the size,
    priced from June (an overlap), and one of 01.1.2 replaced from March 2026 without an overlap."""
    quotes = example_quotes()
    products = sorted(quotes.loc[quotes["aggregate"] == "01.1.1", "product"].unique())
    second = sorted(quotes.loc[quotes["aggregate"] == "01.1.2", "product"].unique())[0]
    old, other = products[0], products[1]
    rows = quotes[quotes["product"] == old].copy()
    keep = ~((quotes["product"] == old) & (quotes["period"] >= pd.Period("2026-07", "M")))
    keep &= ~((quotes["product"] == second) & (quotes["period"] >= pd.Period("2026-03", "M")))
    new = rows[rows["period"] >= pd.Period("2026-06", "M")].assign(product="R-1", price=lambda r: r["price"] * 1.9,
                                                                   replaces=old, size=2.0)
    late = quotes[(quotes["product"] == second) & (quotes["period"] >= pd.Period("2026-03", "M"))]
    late = late.assign(product="R-2", price=lambda r: r["price"] * 1.3, replaces=second)
    out = pd.concat([quotes[keep].assign(size=np.where(quotes[keep]["product"] == old, 1.0, np.nan)), new, late],
                    ignore_index=True)
    assert other in set(out["product"])
    return Dataset.from_frame(out, time="period", entity=["aggregate", "product"], freq="M")


def test_quality_adjustment_dialog_replays():
    """Compile → Quality adjustment… makes the setting, Compile → Price index… uses it; the recorded script replays
    to the same index, and the views count the replacements."""
    s = Session()
    s.run(LoadExample(dataset="cpi_classification_example", name="classification_table"))
    s.run(LoadExample(dataset="cpi_weights_example", name="weights_table"))
    s.objects["quotes_r"] = _quotes_with_replacements()
    s.run(ReadClassification(level_names="division, group, class"))
    s.run(ReadWeights(weight_period="2023"))
    s.run(SetQualityAdjustment(method="Quantity (by the ratio of sizes)", name="by_size"))
    s.run(CompilePriceIndex(prices="quotes_r", aggregation="Young (the weight period's shares)", quality="by_size",
                            aggregates="01.1.2: replace=bridged-overlap", rules="HICP 2024", link_month=12,
                            formula="Jevons (geometric mean of price relatives)", name="cpi_r"))
    qa, cpi = s.objects["by_size"], s.objects["cpi_r"]
    assert isinstance(qa, QualityAdjustment) and qa.method == "quantity"
    assert cpi.replacements().to_dict("records") == [{"aggregate": "01.1.1", "method": "quantity", "count": 1},
                                                     {"aggregate": "01.1.2", "method": "bridged-overlap", "count": 1}]
    assert cpi.aggregates().loc["01.1.1", "quality adjusted"] == 1
    tabs = [t for t, _ in view_sections(cpi)]
    assert "Replacements" in tabs and [t for t, _ in view_sections(qa)] == ["Summary"]
    check_result(cpi, plugin="pymetrix-official-stats")
    script = s.script()
    assert "quality_adjustment(method='quantity')" in script
    assert "quality=by_size" in script
    ns = dict(s.initial)
    exec(script, ns)  # noqa: S102 - the script the steps recorded replays
    pd.testing.assert_frame_equal(ns["cpi_r"].levels, cpi.levels, rtol=1e-14)
    text = cpi.aggregates().to_string() + cpi.replacements().to_string() + repr(cpi.provenance)
    assert "R-1" not in text and "P0" not in text  # counts only


def test_quality_adjustment_dialog_fits_a_hedonic_equation():
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"model": [f"m{i}" for i in range(30)], "capacity": rng.uniform(5, 12, 30)})
    table["cost"] = np.exp(4.8 + 0.17 * table["capacity"] + rng.normal(0, 0.03, 30))
    s = Session()
    s.objects["machines"] = Dataset.from_frame(table, entity="model")
    step = SetQualityAdjustment(method="Hedonic (a regression on characteristics)", characteristics="capacity",
                                data="machines", price="cost", name="hedonic")
    assert not step.validate(s)
    assert SetQualityAdjustment(method="Hedonic (a regression on characteristics)").validate(s)
    s.run(step)
    qa = s.objects["hedonic"]
    beta = np.polyfit(table["capacity"], np.log(table["cost"]), 1)
    assert qa.form == "log" and qa.coefficients["capacity"] == pytest.approx(beta[0], rel=1e-8)
    assert qa.coefficients["const"] == pytest.approx(beta[1], rel=1e-8)
    script = s.script()
    assert "data=machines" in script and "price='cost'" in script
    ns = dict(s.initial)
    exec(script, ns)  # noqa: S102
    assert ns["hedonic"] == qa
