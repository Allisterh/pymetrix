"""The headless nowcast refresh: a specification file, the store each run appends to, the news since the previous
run (adding up to the change), the report and the command line."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, DynamicFactor
from pymetrix.nowcast_refresh import NowcastRefresh, NowcastRefreshError, main, nowcast_refresh

SPEC = """
variable = "gy"
level = 0.9

[quarterly]
example = "sample_macro"
derive = { gy = "400*dlog(y)" }

[monthly]
example = "sample_monthly"
derive = { gr = "1200*dlog(retail)", gip = "1200*dlog(ip)", gemp = "1200*dlog(emp)" }

[[models]]
name = "dfm"
type = "DynamicFactor"
monthly = ["gr", "gip", "gemp", "pmi"]
quarterly = ["gy"]
max_iter = 30

[[models]]
name = "bridge"
type = "Bridge"
formula = "gy ~ gr + pmi"
"""


@pytest.fixture()
def spec(tmp_path):
    path = tmp_path / "nowcast.toml"
    path.write_text(SPEC, encoding="utf-8")
    return path


def test_each_run_appends_the_days_nowcasts_and_their_news(spec, tmp_path):
    store = tmp_path / "out" / "nowcasts.csv"
    first = nowcast_refresh(spec, store, day="2025-02-15")
    assert isinstance(first, NowcastRefresh) and list(first.rows["model"]) == ["dfm", "bridge"]
    assert list(first.rows["quarter"]) == ["2025Q1", "2025Q1"] and first.rows["change"].isna().all()
    # the factor model's nowcast is the model's own, fitted on the data as known that day
    q = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    lags = {"gr": 15, "gip": 45, "gemp": 5, "gy": 30}
    lo, hi = q.as_of("2025-02-15", lags=lags), m.as_of("2025-02-15", lags=lags)
    direct = DynamicFactor(monthly=["gr", "gip", "gemp", "pmi"], quarterly=["gy"], max_iter=30).fit(lo, hi).nowcast_density("gy")
    np.testing.assert_allclose(first.rows.iloc[0][["nowcast", "se"]].to_numpy(float), [direct.forecast.iloc[0], direct.se.iloc[0]],
                               rtol=1e-10)
    second = nowcast_refresh(spec, store, day="2025-04-15", report=tmp_path / "report.md")
    row = second.rows.set_index("model").loc["dfm"]
    assert row["previous day"] == "2025-02-15" and np.isclose(row["previous"], first.rows.iloc[0]["nowcast"])
    assert np.isclose(row["change"], row["news"] + row["revisions"] + row["other"])  # the parts add up
    news = second.news[second.news["model"] == "dfm"]
    assert len(news) and np.isclose(news["impact"].sum(), row["news"])
    assert set(news["series"]) <= {"gr", "gip", "gemp", "pmi"}
    bridge = second.rows.set_index("model").loc["bridge"]  # a bridge equation's news figure by figure too
    assert np.isfinite(bridge["news"]) and np.isclose(bridge["change"], bridge["news"] + bridge["revisions"] + bridge["other"])
    assert np.isclose(second.news.loc[second.news["model"] == "bridge", "impact"].sum(), bridge["news"])
    stored = pd.read_csv(store)
    assert len(stored) == 4 and list(stored["day"]) == ["2025-02-15", "2025-02-15", "2025-04-15", "2025-04-15"]
    assert len(pd.read_csv(tmp_path / "out" / "nowcasts_news.csv")) == len(second.news)
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "# Nowcast, 2025-04-15" in text and "## News since the previous refresh" in text and "| dfm | gy | 2025Q1 |" in text
    # running again on the same day replaces that day's rows
    again = nowcast_refresh(spec, store, day="2025-04-15")
    assert len(pd.read_csv(store)) == 4 and np.allclose(again.rows["nowcast"], second.rows["nowcast"])
    assert second.plot().panels and "Nowcast refresh: 2025-04-15" in second.summary().title


def test_a_dict_specification_and_errors(tmp_path):
    spec = {"variable": "gy", "quarterly": {"example": "sample_macro", "derive": {"gy": "400*dlog(y)"}},
            "monthly": {"example": "sample_monthly", "derive": {"gr": "1200*dlog(retail)"}, "release_lags": {"pmi": 3}},
            "model": {"type": "Bridge", "formula": "gy ~ gr + pmi", "mask": {"2020Q1": "2021Q2"}}}
    out = nowcast_refresh(spec, tmp_path / "s.csv", day="2025-02-15")
    assert out.rows.iloc[0]["model"] == "Bridge" and np.isfinite(out.rows.iloc[0]["nowcast"])
    with pytest.raises(NowcastRefreshError, match="type is one of"):
        nowcast_refresh({**spec, "model": {"type": "VAR"}}, tmp_path / "s.csv", day="2025-02-15")
    with pytest.raises(NowcastRefreshError, match="names no variable"):
        nowcast_refresh({k: v for k, v in spec.items() if k != "variable"}, tmp_path / "s.csv")
    with pytest.raises(NowcastRefreshError, match="no nowcast specification"):
        nowcast_refresh(tmp_path / "missing.toml", tmp_path / "s.csv")


def test_the_command_line(spec, tmp_path, capsys):
    store = tmp_path / "n.csv"
    assert main(["refresh", str(spec), "--store", str(store), "--day", "2025-02-15"]) == 0
    out = capsys.readouterr().out
    assert "2025-02-15 dfm gy 2025Q1:" in out and f"stored in {store}" in out
    assert main(["refresh", str(tmp_path / "none.toml"), "--store", str(store)]) == 2
    import tomllib
    from pathlib import Path

    scripts = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    assert scripts["pymetrix-nowcast"] == "pymetrix.nowcast_refresh:main"
