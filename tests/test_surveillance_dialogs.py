"""The dialogs: Data → Surveillance heatmap…, Estimate → Clusters → K-means clusters… and Number of clusters (k-means)….

Each records its API call: the generated code replays to the API called directly, the project round-trips, and a
heatmap is drawn again, with the same settings, when its data are refreshed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, kmeans, kmeans_k, surveillance_heatmap
from pymetrix.commands import ChooseKMeansClusters, FitKMeans, LoadData, MakeSurveillanceHeatmap, Session


def _monthly(n: int = 96, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    common = rng.standard_normal(n).cumsum() * 0.3
    return pd.DataFrame({"month": [str(p) for p in pd.period_range("2015-01", periods=n, freq="M")],
                         "gip": common + rng.standard_normal(n), "gr": common + rng.standard_normal(n),
                         "pmi": 50 + 2 * common + rng.standard_normal(n), "unemp": 5 - common + 0.3 * rng.standard_normal(n)})


def _session(tmp_path, frame=None) -> Session:
    path = tmp_path / "monthly.csv"
    (frame if frame is not None else _monthly()).to_csv(path, index=False)
    s = Session()
    s.run(LoadData(str(path), time="month", freq="M", name="data"))
    return s


def _replayed(s: Session, name: str):
    ns = dict(s.initial)
    exec(s.script(), ns)  # noqa: S102 - the script the steps recorded
    return ns[name]


def test_surveillance_heatmap_dialog_records_its_call(tmp_path):
    s = _session(tmp_path)
    s.run(FitKMeans("gip, gr, pmi, unemp", k=3, name="km"))
    cmd = MakeSurveillanceHeatmap("gip, gr, pmi, unemp", normalise="pctrank", window=36, higher_is_better="gip, gr, pmi",
                                  groups="activity: gip gr pmi; labour: unemp", order="cluster", thresholds="10, 25, 75, 90", last=24,
                                  clusters="km", name="hm")
    assert cmd.validate(s) == []
    from pymetrix.testing import check_project

    check_project(s, cmd, tmp_path)  # run, saved, reopened: the same heatmap and script
    hm = s.objects["hm"]
    data = s.objects["data"]
    direct = surveillance_heatmap(data, ["gip", "gr", "pmi", "unemp"], normalise="pctrank", window=36,
                                  higher_is_worse={"gip": False, "gr": False, "pmi": False},
                                  groups={"activity": ["gip", "gr", "pmi"], "labour": ["unemp"]}, order="cluster",
                                  thresholds=(10, 25, 75, 90), last=24, regimes=kmeans(data, ["gip", "gr", "pmi", "unemp"], k=3),
                                  dendrogram=True)
    pd.testing.assert_frame_equal(hm.values, direct.values)
    pd.testing.assert_frame_equal(hm.bands, direct.bands)
    code = cmd.to_code()
    assert "SurveillanceSpec(" in code and ".draw(data" in code and "regimes=km" in code
    again = _replayed(s, "hm")
    pd.testing.assert_frame_equal(again.values, hm.values)


def test_heatmap_dialog_checks():
    s = Session()
    s.objects["data"] = Dataset.from_frame(_monthly().set_index(pd.PeriodIndex(_monthly()["month"], freq="M")).drop(columns="month"))
    for fields, message in [({"series": "nope"}, "no series 'nope'"), ({"higher_is_better": "pmi"}, "not among the series"),
                            ({"groups": "a gip"}, "write each group"), ({"thresholds": "90, 10"}, "lowest to the highest"),
                            ({"thresholds": "a, b"}, "numbers separated"), ({"window": 1}, "at least 2 periods"),
                            ({"order": "group"}, "needs the groups"), ({"clusters": "km"}, "no k-means clusters"),
                            ({"regime_series": "rec"}, "for a band"), ({"more_data": "q"}, "no dataset named 'q'")]:
        cmd = MakeSurveillanceHeatmap(**{"series": "gip, gr", **fields})
        assert any(message in e for e in cmd.validate(s)), (fields, cmd.validate(s))


def test_mixed_frequency_and_regime_series_in_the_dialog(tmp_path):
    s = _session(tmp_path)
    rng = np.random.default_rng(2)
    q = Dataset.from_frame(pd.DataFrame({"gy": 2 + rng.standard_normal(32), "recession": (rng.random(32) < 0.2).astype(float)},
                                        index=pd.period_range("2015Q1", periods=32, freq="Q", name="time")))
    s.objects["q"] = q
    cmd = MakeSurveillanceHeatmap("gip, gy", more_data="q", fill="once", regime_series="recession", normalise="zscore", window=24,
                                  name="hm")
    assert cmd.validate(s) == []
    s.run(cmd)
    direct = surveillance_heatmap([s.objects["data"], q], ["gip", "gy"], normalise="zscore", window=24, fill="once", regimes="recession")
    pd.testing.assert_frame_equal(s.objects["hm"].values, direct.values)
    assert list(s.objects["hm"].bands.index) == ["recession"]
    assert "calendar" not in cmd.to_code()  # written only when set


def test_a_release_calendar_in_the_dialog(tmp_path):
    from pymetrix import ReleaseCalendar

    s = _session(tmp_path)
    rng = np.random.default_rng(2)
    q = Dataset.from_frame(pd.DataFrame({"gy": 2 + rng.standard_normal(32)},
                                        index=pd.period_range("2015Q1", periods=32, freq="Q", name="time")))
    s.objects["q"] = q
    s.objects["releases"] = ReleaseCalendar.from_table(pd.DataFrame({"series": ["gy"] * 3, "period": ["2016Q1", "2016Q2", "2016Q3"],
                                                                     "date": ["2016-05-25", "2016-08-24", "2016-11-23"]}))
    assert any("Fill latest" in e for e in MakeSurveillanceHeatmap("gip, gy", more_data="q", calendar="releases").validate(s))
    assert any("no release calendar" in e for e in MakeSurveillanceHeatmap("gip, gy", more_data="q", fill="latest",
                                                                             calendar="nope").validate(s))
    cmd = MakeSurveillanceHeatmap("gip, gy", more_data="q", fill="latest", normalise="level", calendar="releases", name="hm")
    assert cmd.validate(s) == []
    s.run(cmd)
    assert "calendar=releases" in cmd.to_code()
    direct = surveillance_heatmap([s.objects["data"], q], ["gip", "gy"], normalise="level", fill="latest", calendar=s.objects["releases"])
    pd.testing.assert_frame_equal(s.objects["hm"].raw, direct.raw)
    assert s.objects["hm"].raw.loc["gy", pd.Period("2016-05", "M")] == q.frame["gy"].loc["2016Q1"]
    pd.testing.assert_frame_equal(_replayed(s, "hm").raw, direct.raw)


def test_refreshing_the_data_redraws_the_heatmap(tmp_path):
    """File → Refresh data: the load runs again, and the heatmap is drawn again on the new data, with its settings."""
    frame = _monthly()
    s = _session(tmp_path, frame.iloc[:80])
    s.set_mode("automatic")  # what depends on refreshed data is recomputed at once (Manual mode marks it)
    s.run(MakeSurveillanceHeatmap("gip, gr, pmi", normalise="pctrank", window=24, last=12, name="hm"))
    before = s.objects["hm"]
    assert str(before.values.columns[-1]) == frame["month"].iloc[79]
    frame.to_csv(tmp_path / "monthly.csv", index=False)  # the source now has 16 months more
    s.refresh("data")
    after = s.objects["hm"]
    assert str(after.values.columns[-1]) == frame["month"].iloc[-1]
    pd.testing.assert_frame_equal(after.values, before.spec.draw(s.objects["data"]).values)


def test_kmeans_dialogs(tmp_path):
    s = _session(tmp_path)
    cmd = FitKMeans("gip, gr, pmi, unemp", k=3, seed=4, starts=5, name="km")
    assert cmd.validate(s) == []
    from pymetrix.testing import check_project

    check_project(s, cmd, tmp_path)
    direct = kmeans(s.objects["data"], ["gip", "gr", "pmi", "unemp"], k=3, seed=4, starts=5)
    assert s.objects["km"].labels.equals(direct.labels)
    assert _replayed(s, "km").labels.equals(direct.labels)
    choose = ChooseKMeansClusters("gip, gr, pmi, unemp", smallest=2, largest=5, starts=3, name="kc")
    s.run(choose)
    pd.testing.assert_frame_equal(s.objects["kc"].to_frame(), kmeans_k(s.objects["data"], ["gip", "gr", "pmi", "unemp"], k=range(2, 6),
                                                                      starts=3).to_frame())
    by_series = FitKMeans("gip, gr, pmi, unemp", k=2, by="series", name="ks")
    s.run(by_series)
    assert s.objects["ks"].by == "series"
    assert FitKMeans("gip, gr", k=2, by="series").validate(s) == ["at most 1 clusters of 2 series"]
    assert ChooseKMeansClusters("gip, gr", smallest=4, largest=3).validate(s)[-1].startswith("the most clusters")
    assert FitKMeans("gip").validate(s) == ["choose at least two series"]
    check_project(s, ChooseKMeansClusters("gip, gr, pmi", smallest=2, largest=3, starts=2, name="kc2"), tmp_path)


def test_next_step_from_clusters_to_the_heatmap(tmp_path):
    from pymetrix.ui.next_steps import prefilled, steps_for

    s = _session(tmp_path)
    s.run(FitKMeans("gip, gr, pmi", k=2, name="km"))
    steps = steps_for(s.objects["km"])
    label, cls, field, _ = next(step for step in steps if step[1].__name__ == "MakeSurveillanceHeatmap")
    assert field == "clusters" and label.startswith("Surveillance heatmap")
    assert prefilled(cls, clusters="km").clusters == "km"


def test_menus_place_the_dialogs():
    from pymetrix.commands import COMMANDS
    from pymetrix.commands.menus import menu_entries

    infos = list(COMMANDS.values())
    data = {e.label: e for e in menu_entries("Data", infos)}
    assert [e.label for e in data["Statistics"].entries][-1] == "Surveillance heatmap…"
    estimate = {e.label: e for e in menu_entries("Estimate", infos)}
    clusters = estimate["Clusters"]
    assert [e.label for e in clusters.entries] == ["K-means clusters…", "Number of clusters (k-means)…"]
