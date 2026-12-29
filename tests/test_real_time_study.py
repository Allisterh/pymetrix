"""The real-time study (``pymetrix.real_time``): docs/design/multivariate-filter.md, sections 6 and 8 (item 3).

Checked by hand: the quasi-real-time HP gap at an end equals HP run on the data cut there; the revision statistics of
Orphanides and van Norden (2002) on a tiny example; with a small synthetic ``VintageTable``, each end uses the vintage
published when its figure first came out and nothing published later, nor any later period; the multivariate filter
reduced to HP gives HP's real-time gaps; held and re-estimated parameters; the registry; the dialog and the recorded
script replay; saving and loading the result."""

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from pymetrix import HP, BaxterKing, Dataset, Hamilton, RealTimeEstimates, real_time
from _macro import missing  # noqa: E402 - stand-ins for the pymetrix-macro plugin's names (tests/_macro.py)
try:  # the DSGE layer, the pymetrix-macro plugin's (without it, the tests that use it skip: tests/_macro.py)
    from pymetrix import templates
except (ImportError, LookupError):  # the plugin is not installed
    templates = missing("templates")
from pymetrix.errors import NotSupportedError, SpecificationError
from pymetrix.filters import hp_trend
from pymetrix.plugins import registry
from pymetrix.real_time_study import (
    GROUP,
    RealTimeError,
    RealTimeRun,
    register_real_time,
    revision_statistics,
)
from pymetrix.statespace import UnobservedComponents
from pymetrix.testing import fingerprint
from pymetrix.vintages import VintageTable


@pytest.fixture(scope="module")
def data():
    return Dataset.example("sample_macro").derive(ly="100*log(y)")


@pytest.mark.reference("real_time", ref="pymetrix.filters.hp_trend on the data cut at each end (the normal equations solved directly)",
                       what="quasi-real-time HP gaps of 100*log(y) in sample_macro at 2015Q1 and 2020Q2, and the final gaps",
                       tol="1e-10")
def test_quasi_real_time_hp_is_hp_on_the_data_cut_at_each_end(data):
    rt = real_time(HP(), data, ("2015Q1", "2024Q4"), variable="ly")
    y = data.frame["ly"]
    full = y.to_numpy(float) - hp_trend(y.to_numpy(float), 1600)
    for end in ("2015Q1", "2020Q2"):
        cut = y.loc[:end].to_numpy(float)
        assert rt.real[end] == pytest.approx(cut[-1] - hp_trend(cut, 1600)[-1], abs=1e-10)
        assert rt.final[end] == pytest.approx(full[y.index.get_loc(pd.Period(end))], abs=1e-10)
        assert rt.estimates.loc[pd.Period(end), "observations"] == len(cut)
    assert rt.real.iloc[-1] == pytest.approx(rt.final.iloc[-1], abs=1e-12)  # the last end is the full sample
    np.testing.assert_allclose(rt.revisions, rt.final - rt.real)
    assert "quasi-real time" in rt.provenance.method["type"] and rt.provenance.data_fingerprint
    assert rt.provenance.spec["parameters"].startswith("none to hold")


def test_the_statistics_by_hand():
    """Real time (1, -1, 2, 0), final (2, 1, 1, -1): revisions (1, 2, -1, -1)."""
    real = pd.Series([1.0, -1.0, 2.0, 0.0, np.nan])
    final = pd.Series([2.0, 1.0, 1.0, -1.0, 3.0])
    s = revision_statistics(real, final)
    rev = np.array([1.0, 2.0, -1.0, -1.0])
    sd = math.sqrt(sum((r - 0.25) ** 2 for r in rev) / 3)  # mean 0.25; n - 1
    sd_final = math.sqrt(sum((f - 0.75) ** 2 for f in (2, 1, 1, -1)) / 3)  # mean 0.75
    rms = math.sqrt((1 + 4 + 1 + 1) / 4)
    r, f = np.array([1, -1, 2, 0.0]), np.array([2, 1, 1, -1.0])
    corr = float(np.sum((r - r.mean()) * (f - f.mean())) / math.sqrt(np.sum((r - r.mean()) ** 2) * np.sum((f - f.mean()) ** 2)))
    assert s["ends"] == 4
    assert s["mean revision"] == pytest.approx(0.25)
    assert s["standard deviation of revisions"] == pytest.approx(sd)
    assert s["RMS revision"] == pytest.approx(rms)
    assert (s["smallest revision"], s["largest revision"]) == (-1.0, 2.0)
    assert s["correlation"] == pytest.approx(corr)
    assert s["noise to signal"] == pytest.approx(sd / sd_final)
    assert s["noise to signal (RMS)"] == pytest.approx(rms / sd_final)
    assert s["opposite signs"] == pytest.approx(0.25)  # only the second: -1 against 1 (0 against -1 is not opposite)
    assert s["standard deviation of final"] == pytest.approx(sd_final)


# a method that records what it was given: the registry, and what each end saw
class Spy:
    seen: ClassVar[list] = []


def _spy_refilter(method, data, run):
    Spy.seen.append(data.frame[run.variable].copy())
    values = data.frame[run.variable].astype(float)
    return values - values.mean()


@pytest.fixture
def spy():
    entry = register_real_time(Spy, _spy_refilter, name="spy_for_tests")
    Spy.seen = []
    yield entry
    entries = registry(GROUP)._entries
    for key in [k for k, e in entries.items() if e.obj is entry]:
        del entries[key]


def _vintages(y: pd.Series, name: str = "y") -> VintageTable:
    """Four vintages of y: each adds a quarter, and each revises every earlier value (scaled by 1 + k/100)."""
    days = pd.to_datetime(["2023-05-01", "2023-08-01", "2023-11-01", "2024-02-01"])
    last = [pd.Period(p) for p in ("2023Q1", "2023Q2", "2023Q3", "2023Q4")]
    frame = pd.DataFrame({d: (y * (1 + k / 100)).where(y.index <= q) for k, (d, q) in enumerate(zip(days, last), start=1)})
    return VintageTable(name, frame, "synthetic")


def test_real_time_uses_only_what_was_published_by_each_ends_first_release(data, spy):
    y = data.frame["y"]
    table = _vintages(y)
    rt = real_time(Spy(), data, ("2023Q1", "2023Q4"), vintages=table, variable="ly")
    assert list(rt.estimates["as of"]) == ["2023-05-01", "2023-08-01", "2023-11-01", "2024-02-01"]
    assert all("y 20" in v for v in rt.estimates["vintages"])
    final, *ends = Spy.seen  # the final estimate first, on the latest data
    assert final.index[-1] == y.index[-1]
    for k, (seen, end) in enumerate(zip(ends, ("2023Q1", "2023Q2", "2023Q3", "2023Q4")), start=1):
        assert seen.index[-1] == pd.Period(end)  # no later period
        # ly recomputed from the vintage of y published that day: none of a later vintage's values
        np.testing.assert_allclose(seen.to_numpy(float), 100 * np.log(y.loc[:end].to_numpy(float) * (1 + k / 100)))
    assert "real time" in rt.provenance.method["type"] and rt.provenance.spec["vintages"] == {"y": ["2023-05-01", "2024-02-01", 4]}


def test_real_time_hp_on_vintages_by_hand(data):
    y = data.frame["y"]
    rt = real_time(HP(), data, ("2023Q1", "2023Q4"), vintages=_vintages(y), variable="ly")
    for k, end in enumerate(("2023Q1", "2023Q2", "2023Q3", "2023Q4"), start=1):
        ly = 100 * np.log(y.loc[:end].to_numpy(float) * (1 + k / 100))
        assert rt.real[end] == pytest.approx(ly[-1] - hp_trend(ly, 1600)[-1], abs=1e-10)


def test_an_end_never_published_has_no_real_time_estimate(data):
    y = data.frame["y"]
    rt = real_time(HP(), data, ("2023Q3", "2024Q1"), vintages=_vintages(y), variable="ly")
    assert math.isnan(rt.real["2024Q1"]) and rt.estimates.loc[pd.Period("2024Q1"), "vintages"] == "not published"
    assert rt.statistics()["ends"] == 2 and "No real-time estimate at 1 ends" in str(rt.summary())


def test_the_multivariate_filter_reduced_to_hp_gives_hps_real_time_gaps():
    """Check 1 of the design note, in real time: the MVF with output alone, theta = phi = 0 and no level shock is HP."""
    y = 100 * np.log(Dataset.example("sample_macro").frame["y"])
    obs = Dataset.from_frame(pd.DataFrame({"obs_l_gdp": y}))
    mvf = templates.mvf(inflation=False, unemployment=False, theta=0, phi=0, shock_sd={"e_l_gdp_bar": 0.0, "e_g_bar": 1.0, "e_y_gap": 40.0})
    model = real_time(mvf, obs, ("2018Q1", "2024Q4"))
    hp = real_time(HP(), obs, ("2018Q1", "2024Q4"), variable="obs_l_gdp")
    np.testing.assert_allclose(model.estimates[["real time", "final"]], hp.estimates[["real time", "final"]], atol=1e-8)
    assert model.variable == "y_gap" and model.provenance.spec["parameters"] == "held at the template's own values"


def test_a_fitted_model_holds_its_estimates_and_a_template_reestimates():
    from test_mvf import simulate

    mvf = templates.mvf()
    _, sim = simulate(mvf, 30)
    fit = mvf.estimate(sim, cov="none")
    held = real_time(fit, sim, ("2007", "2009"))
    assert held.real.iloc[-1] == pytest.approx(fit.system.filter(sim)["y_gap"].iloc[-1], abs=1e-9)
    assert held.real["2007"] == pytest.approx(fit.system.filter(Dataset.from_frame(sim.frame.loc[:"2007"]))["y_gap"].iloc[-1], abs=1e-9)
    with pytest.raises(NotSupportedError, match="template"):
        real_time(fit, sim, ("2007", "2009"), reestimate=True)
    again = real_time(mvf, sim, ("2008", "2009"), reestimate=True)
    assert again.real["2008"] == pytest.approx(
        mvf.estimate(Dataset.from_frame(sim.frame.loc[:"2008"]), cov="none").system.filter(
            Dataset.from_frame(sim.frame.loc[:"2008"]))["y_gap"].iloc[-1], abs=1e-6)
    assert again.provenance.spec["parameters"] == "estimated again at each end"


def test_unobserved_components_held_and_reestimated(data):
    uc = UnobservedComponents("ly", trend="smooth trend", cycle=2, irregular=False)
    held = real_time(uc, data, ("2023Q3", "2024Q4"))
    fitted = uc.fit(data, cov="none")
    cut = data.select(span=(None, "2023Q3"))
    assert held.real["2023Q3"] == pytest.approx(float(fitted.model.filter(cut, fitted.values).smoothed.frame["cycle"].iloc[-1]), abs=1e-8)
    assert held.final["2024Q4"] == pytest.approx(float(fitted.smoothed.frame["cycle"].iloc[-1]), abs=1e-8)
    assert held.provenance.spec["parameters"].startswith("estimated once") and held.variable == "cycle"
    again = real_time(uc, data, ("2024Q3", "2024Q4"), reestimate=True)
    assert again.real["2024Q3"] == pytest.approx(float(uc.fit(cut := data.select(span=(None, "2024Q3")), cov="none").smoothed.frame["cycle"].iloc[-1]), abs=1e-6)
    assert len(cut.frame) == 99


def test_workers_give_the_same_estimates(data):
    one = real_time(Hamilton(), data, ("2023Q1", "2024Q4"), variable="ly")
    two = real_time(Hamilton(), data, ("2023Q1", "2024Q4"), variable="ly", workers=2)
    np.testing.assert_allclose(one.estimates["real time"], two.estimates["real time"])
    assert two.provenance.method["workers"] == "2 worker processes"


def test_compare_and_the_views(data):
    hp = real_time(HP(), data, ("2020Q1", "2024Q4"), variable="ly")
    ham = real_time(Hamilton(), data, ("2020Q1", "2024Q4"), variable="ly", label="Hamilton (2018)")
    table = hp.compare(ham, hp)
    assert table.to_frame().shape == (11, 3) and list(table.to_frame().columns) == ["HP", "Hamilton (2018)", "HP (2)"]
    titles = [t for t, _ in fingerprint(hp)]
    assert titles[:4] == ["Summary", "Graph", "Revisions", "Estimates"]
    assert list(hp.to_frame().columns[:3]) == ["real time", "final", "revision"]
    assert hp.to_frame("Summary").shape[0] == 11
    with pytest.raises(SpecificationError):
        hp.compare("HP")


def test_save_and_load(data, tmp_path):
    from pymetrix import load_result, save_result

    rt = real_time(HP(), data, ("2022Q1", "2024Q4"), variable="ly")
    saved = load_result(save_result(rt, tmp_path / "gaps"))
    assert saved.kind == "RealTimeEstimates" and [t for t, _ in saved.views][:4] == ["Summary", "Graph", "Revisions", "Estimates"]
    assert "noise to signal" in saved.summary() and saved.provenance["spec"]["method"] == "HP"


def test_what_is_refused(data):
    with pytest.raises(RealTimeError, match="no estimate at the end"):
        real_time(BaxterKing(), data, ("2023Q1", "2024Q4"), variable="ly")
    with pytest.raises(NotSupportedError, match="real_time does not know"):
        real_time(object(), data, ("2023Q1", "2024Q4"))
    with pytest.raises(RealTimeError, match="outside the data"):
        real_time(HP(), data, ("2023Q1", "2026Q4"), variable="ly")
    with pytest.raises(SpecificationError, match="variable="):
        real_time(HP(), data, ("2023Q1", "2024Q4"))
    with pytest.raises(RealTimeError, match="at the end 2000Q1"):
        real_time(Hamilton(), data, ("2000Q1", "2000Q2"), variable="ly")


def test_the_registry_takes_the_latest_and_most_specific(spy):
    from pymetrix.real_time_study import real_time_method

    class Sub(Spy):
        pass

    assert real_time_method(Sub()) is spy  # a subclass uses its base's registration
    newer = register_real_time(Spy, _spy_refilter, name="spy_for_tests_2", held="newer")
    try:
        assert real_time_method(Spy()) is newer
    finally:
        entries = registry(GROUP)._entries
        for key in [k for k, e in entries.items() if e.obj is newer]:
            del entries[key]
    assert isinstance(RealTimeRun(), RealTimeRun)


def test_the_dialog_records_the_call_and_the_script_replays(data):
    from pymetrix.commands import COMMANDS, RealTimeGaps, Session

    assert COMMANDS["RealTimeGaps"].menu == "Data/Real-time output gaps..."
    s = Session()
    s.objects["data"] = data
    dialog = RealTimeGaps(variable="ly", method="Hamilton", first="2022Q1", last="2024Q4")
    assert dialog.validate(s) == []
    assert RealTimeGaps(first="2022Q1", last="2024Q4").validate(s) == ["choose the series to filter"]
    s.run(dialog)
    assert s.history[-1].code == "real_time_gaps = real_time(Hamilton(), data, ('2022Q1', '2024Q4'), variable='ly')"
    s.run_code("hp_gaps = real_time(HP(), data, ('2022Q1', '2024Q4'), variable='ly')")
    namespace = {"data": data}
    exec(s.script(), namespace)  # noqa: S102 - the recorded script makes both again
    direct = real_time(Hamilton(), data, ("2022Q1", "2024Q4"), variable="ly")
    assert fingerprint(namespace["real_time_gaps"]) == fingerprint(s["real_time_gaps"]) == fingerprint(direct)
    assert fingerprint(namespace["hp_gaps"]) == fingerprint(s["hp_gaps"])
    assert isinstance(s["hp_gaps"], RealTimeEstimates)


def test_the_dialog_with_a_model_and_vintages(data):
    from pymetrix.commands import RealTimeGaps, Session

    s = Session()
    s.objects.update(data=data, gdp=_vintages(data.frame["y"]), uc=UnobservedComponents("ly", trend="smooth trend", cycle=2, irregular=False))
    dialog = RealTimeGaps(model="uc", first="2023Q2", last="2023Q4", vintages="gdp")
    assert dialog.validate(s) == []
    assert dialog.to_code() == "real_time_gaps = real_time(uc, data, ('2023Q2', '2023Q4'), vintages=gdp)"
    got = s.run(dialog)
    assert list(got.estimates["as of"]) == ["2023-08-01", "2023-11-01", "2024-02-01"]


def test_coverage_of_a_series_derived_from_the_vintages_and_strict(data):
    """ly is derived from the vintaged y: covered (real time). Without vintages strict refuses, naming ly."""
    rt = real_time(HP(), data, ("2023Q1", "2023Q4"), vintages=_vintages(data.frame["y"]), variable="ly", strict=True)
    assert rt.estimates["coverage"].iloc[0] == "full: ly derived from vintages"
    assert rt.provenance.method["type"].startswith("real time: ") and "Coverage: ly derived from vintages" in str(rt.summary())
    with pytest.raises(RealTimeError, match="strict: ly would come from the latest data"):
        real_time(HP(), data, ("2023Q1", "2023Q4"), variable="ly", strict=True)
    assert "coverage" not in real_time(HP(), data, ("2023Q1", "2023Q4"), variable="ly").estimates


def test_each_ends_data_are_those_of_recomputing_every_derived_series_twice(data, monkeypatch):
    """The data as of each end skip the recomputation over the whole sample that the vintaged data once had before the
    cut: frames, variables and their records are those of the full path. A series that is itself vintaged becomes a
    plain one, as before, and a recipe that carries its last run's notes (X-13) still takes the full path."""
    from pymetrix.data.derived import Filtered
    from pymetrix.nowcast_backtest import _Known
    from pymetrix.real_time_study import _as_of, _cut

    y = data.frame["y"]
    rich = data.derive(dly="ly - ly[-1]", z="2*y", trend=Filtered("ly", HP(), "trend"), gap="ly - trend")
    tables = {"y": _vintages(y), "z": _vintages(2 * y, "z")}

    def full(source: Dataset, end: str) -> tuple[Dataset, str]:
        day = pd.Timestamp(_as_of(source, tables, pd.Period(end))[1])
        used: list[str] = []
        return _cut(_Known(vintages=dict(tables))._vintage(source, day, used), pd.Period(end)), "; ".join(used)

    def same(got: Dataset, want: Dataset) -> None:
        assert got.frame.equals(want.frame) and list(got.frame.columns) == list(want.frame.columns)
        assert got.variables == want.variables and got.meta == want.meta
        assert (got.flags is None and want.flags is None) or got.flags.equals(want.flags)

    for end in ("2023Q1", "2023Q2", "2023Q3", "2023Q4"):
        known, _, used = _as_of(rich, tables, pd.Period(end))
        want, want_used = full(rich, end)
        same(known, want)
        assert used == want_used and known.variables["z"].recipe is None and known.variables["gap"].recipe is not None
    calls = []
    original = _Known._vintage
    monkeypatch.setattr(_Known, "_vintage", lambda self, d, *a: calls.append(d.derived) or original(self, d, *a))
    monkeypatch.setattr(Filtered, "compute_noted", lambda self, d, extra: (self.compute(d), dict(extra)), raising=False)
    known, _, _ = _as_of(rich, tables, pd.Period("2023Q4"))
    assert calls == [rich.derived]  # the full path, recipes and all
    monkeypatch.undo()
    same(known, full(rich, "2023Q4")[0])
