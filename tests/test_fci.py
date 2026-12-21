"""Financial conditions indices (phase 4 of docs/design/growth-at-risk.md): partitions with the EM fill against
statsmodels' PCA(missing="fill-em"); with complete data, the first component of ``PCA``; signs; panels entity by
entity; the global index; growth at risk's contributions adding up to the predicted quantile; the dialogs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import PCA, Dataset, at_risk, global_index, partitions
from pymetrix.errors import NotFoundError, SpecificationError


def _frame(seed=3, T=120, late=True):
    rng = np.random.default_rng(seed)
    f = np.cumsum(rng.normal(size=T)) * 0.3
    X = pd.DataFrame({f"s{j}": (j + 1) * f + rng.normal(size=T) * (0.5 + 0.3 * j) + j for j in range(5)},
                     index=pd.period_range("1990Q1", periods=T, freq="Q"))
    if late:
        X.iloc[:30, 3] = np.nan
        X.iloc[:50, 4] = np.nan
        X.iloc[-5:, 0] = np.nan
    return X, f


def _panel(T=60, seed=5):
    rng = np.random.default_rng(seed)
    g = np.cumsum(rng.normal(size=T)) * 0.3
    rows = []
    for c in ("us", "uk", "jp"):
        f = g + rng.normal(size=T) * 0.3
        for t in range(T):
            rows.append((c, pd.Period("2000Q1", freq="Q") + t, f[t] + rng.normal(), 2 * f[t] + rng.normal(),
                         np.nan if c == "jp" else -f[t] + rng.normal(), 0.5 * f[t] + rng.normal()))
    frame = pd.DataFrame(rows, columns=["country", "time", "a", "b", "c", "e"])
    return Dataset.from_frame(frame, time="time", entity="country")


# -- the EM fill and the components ------------------------------------------------------------------------------------


@pytest.mark.reference("partitions", ref="statsmodels 0.15 PCA(ncomp=1, missing='fill-em')",
                       what="EM fill of series that start late or end early, and the first component", tol="1e-10")
def test_the_em_fill_is_statsmodels():
    from statsmodels.multivariate.pca import PCA as SMPCA

    from pymetrix.fci import _first_component

    X, _ = _frame()
    sm = SMPCA(X.to_numpy(), ncomp=1, missing="fill-em", tol_em=5e-8, max_em_iter=500)
    r = _first_component(X, True, "em", None, 500, 5e-8, "test")
    filled = sm._adjusted_data  # statsmodels keeps the EM-filled data here (``data`` keeps the gaps)
    assert X.isna().sum().sum() == 85 and not np.isnan(filled).any()
    np.testing.assert_allclose(r.filled.to_numpy(), filled, atol=1e-10)
    fac = np.asarray(sm.factors)[:, 0]
    assert abs(np.corrcoef(fac, r.index.to_numpy())[0, 1]) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(np.abs(r.loadings.to_numpy()), np.abs(np.asarray(sm.loadings)[:, 0]), atol=1e-10)
    # through partitions: the same index, signed and scaled
    p = partitions(Dataset.from_frame(X), {"risk": list(X.columns)}, sign={"risk": "s1"})
    np.testing.assert_allclose(p.indices["risk"].to_numpy(), r.index.to_numpy() * np.sign(p.loadings.loc[("risk", "s1"), "loading"]
                                                                                       * r.loadings["s1"]), atol=1e-12)
    assert p.observed["risk"].iloc[0] == 3 and p.observed["risk"].iloc[60] == 5 and p.observed["risk"].iloc[-1] == 4


@pytest.mark.reference("partitions", ref="by construction: pymetrix PCA", what="partitions of complete data", tol="1e-10")
def test_complete_data_give_the_first_principal_component():
    X, _ = _frame(late=False)
    data = Dataset.from_frame(X)
    p = partitions(data, {"a": ["s0", "s1", "s2"], "b": ["s3", "s4"]}, sign={"a": "s0", "b": "-s4"})
    for g, cols in (("a", ["s0", "s1", "s2"]), ("b", ["s3", "s4"])):
        pca = PCA(cols, n=1).fit(data)
        score = pca.scores["pc1"]
        z = (score - score.mean()) / score.std(ddof=1)
        flip = np.sign(np.corrcoef(z, p.indices[g])[0, 1])
        np.testing.assert_allclose(p.indices[g].to_numpy(), flip * z.to_numpy(), atol=1e-10)
        np.testing.assert_allclose(np.abs(p.loadings.loc[g, "loading"].to_numpy()), np.abs(pca.loadings["pc1"].to_numpy()), atol=1e-10)
        assert p.explained.loc[g, "share"] == pytest.approx(pca.explained["pc1"], abs=1e-12)
        assert p.indices[g].mean() == pytest.approx(0, abs=1e-12) and p.indices[g].std() == pytest.approx(1, abs=1e-12)
        assert p.iterations[g] == 0 and (p.observed[g] == len(cols)).all()
    assert p.loadings.loc[("a", "s0"), "loading"] > 0 and p.loadings.loc[("b", "s4"), "loading"] < 0
    assert p.signs == {"a": "rises with s0", "b": "falls with s4"}
    assert p.indices["a"].corr(data.frame["s0"]) > 0 and p.indices["b"].corr(data.frame["s4"]) < 0


def test_balanced_fill_and_unsigned_groups():
    X, _ = _frame()
    p = partitions(Dataset.from_frame(X), {"risk": list(X.columns)}, fill="balanced")
    assert len(p.indices) == X.dropna().shape[0] and p.indices.index[0] == X.index[50]
    v = p.loadings.loc["risk", "loading"]
    assert v.abs().idxmax() == v.idxmax() and p.signs["risk"] == "the largest loading positive"
    assert "largest loading" in str(p.summary()) and "balanced" in str(p.summary()).lower()


@pytest.mark.reference("partitions", ref="a simulated factor with known path", what="EM-filled index recovers the factor", tol="0.95 correlation")
def test_the_em_index_follows_the_factor_through_the_filled_periods():
    X, f = _frame(T=200, seed=11)
    p = partitions(Dataset.from_frame(X), {"risk": list(X.columns)}, sign={"risk": "s4"})
    assert p.indices["risk"].corr(pd.Series(f, index=X.index)) > 0.95
    early = p.indices["risk"].iloc[:30].to_numpy()
    assert np.corrcoef(early, f[:30])[0, 1] > 0.9  # the periods before s3 and s4 start, from the other three


# -- panels and the global index --------------------------------------------------------------------------------------


@pytest.mark.reference("partitions", ref="by construction: each entity alone", what="panel partitions entity by entity", tol="1e-12")
def test_a_panel_is_each_entity_alone():
    data = _panel()
    p = partitions(data, {"risk": ["a", "b", "c"], "lev": ["e", "a"]}, sign={"risk": "b"})
    assert p.entities == ("jp", "uk", "us") and p.dropped == {"jp": ("c",)} and p.entity_name == "country"
    for e in p.entities:
        one = Dataset.from_frame(data.frame.xs(e, level=0).reset_index(), time="time")
        cols = ["a", "b"] if e == "jp" else ["a", "b", "c"]
        alone = partitions(one, {"risk": cols, "lev": ["e", "a"]}, sign={"risk": "b"})
        np.testing.assert_allclose(p.indices.xs(e, level=0)["risk"].to_numpy(), alone.indices["risk"].to_numpy(), atol=1e-12)
        assert p.explained.loc["risk", e] == pytest.approx(alone.explained.loc["risk", "share"], abs=1e-12)
    assert np.isnan(p.loadings.loc[("risk", "c"), "jp"])
    added = p.add_to(data)
    assert added.frame["risk"].equals(p.indices["risk"].reindex(added.frame.index))
    s = str(p.summary())
    assert "risk: share of variance" in s and "jp: c" in s and "Signs: risk rises with b" in s
    assert "3 entities" in repr(p)


@pytest.mark.reference("global_index", ref="by construction: partitions of the entities as columns",
                       what="the global index: the first component across entities", tol="1e-12")
def test_the_global_index_is_the_first_component_across_entities():
    data = partitions(_panel(), {"risk": ["a", "b"]}, sign={"risk": "b"}).add_to(_panel())
    g = global_index(data, "risk")
    wide = data.frame["risk"].unstack(0)
    wide.columns = [str(c) for c in wide.columns]
    same = partitions(Dataset.from_frame(wide.rename_axis("time")), {"world": list(wide.columns)})
    np.testing.assert_allclose(np.abs(g.indices["global"].to_numpy()), np.abs(same.indices["world"].to_numpy()), atol=1e-12)
    assert (g.loadings["loading"] > 0).all() and g.signs["global"] == "the loadings' sum positive" and g.kind == "global"
    assert g.indices["global"].corr(wide.mean(axis=1)) > 0.9
    on_panel = g.add_to(data)
    assert on_panel.frame["global"].xs("us", level=0).equals(on_panel.frame["global"].xs("jp", level=0))
    flipped = global_index(data, "risk", sign="-uk")
    np.testing.assert_allclose(flipped.indices["global"].to_numpy(), -g.indices["global"].to_numpy(), atol=1e-12)
    assert "entities" in str(g.summary()) and "Global index of 3 entities" in repr(g)


def test_the_refusals():
    X, _ = _frame()
    data = Dataset.from_frame(X)
    with pytest.raises(SpecificationError, match="LDA"):
        partitions(data, {"a": ["s0", "s1"]}, method="lda")
    with pytest.raises(SpecificationError, match="not a group"):
        partitions(data, {"a": ["s0", "s1"]}, sign={"b": "s0"})
    with pytest.raises(SpecificationError, match="not one of its series"):
        partitions(data, {"a": ["s0", "s1"]}, sign={"a": "s2"})
    with pytest.raises(SpecificationError, match="cannot name a series"):
        partitions(data, {"price of risk": ["s0", "s1"]})
    with pytest.raises(NotFoundError):
        partitions(data, {"a": ["s0", "nope"]})
    with pytest.raises(SpecificationError, match="fill is one of"):
        partitions(data, {"a": ["s0", "s1"]}, fill="zero")
    with pytest.raises(SpecificationError, match="a panel"):
        global_index(data, "s0")
    one = X.copy()
    one.iloc[1:, 2] = np.nan
    with pytest.raises(SpecificationError, match="fewer than two observations"):
        partitions(Dataset.from_frame(one), {"a": ["s0", "s2"]})


# -- contributions ----------------------------------------------------------------------------------------------------


@pytest.mark.reference("at_risk", ref="by construction", what="at-risk contributions: beta_j(q) x_j,t summing to the predicted quantile", tol="1e-12")
def test_the_contributions_add_up_to_the_predicted_quantile():
    X, _ = _frame(late=False, T=160)
    rng = np.random.default_rng(2)
    X["g"] = 2 - 0.5 * X["s0"].shift(1).fillna(0) / 5 + rng.normal(size=len(X))
    data = Dataset.from_frame(X)
    m = at_risk(data, "g", ["s0", "s1"], horizons=(1, 4), fit="normal")
    for h in (1, 4):
        c = m.contributions(h)
        fit = m.fits[(h, 0.05)]
        Z = np.column_stack([np.ones(len(c)), m.design.reindex(c.index).to_numpy()])
        np.testing.assert_allclose(c["quantile"].to_numpy(), Z @ fit.params.values, atol=1e-12)
        np.testing.assert_allclose(c.drop(columns="quantile").sum(axis=1).to_numpy(), c["quantile"].to_numpy(), atol=1e-12)
        cc = m.contributions(h, centred=True)
        np.testing.assert_allclose(cc["quantile"].to_numpy(), c["quantile"].to_numpy(), atol=1e-12)
        np.testing.assert_allclose(cc[["s0", "s1"]].mean().to_numpy(), 0, atol=1e-12)
    assert list(m.contributions(1, 0.95).columns) == ["constant", "s0", "s1", "quantile"]
    assert m.contributions(1).columns.name == "0.05 quantile, h=1"
    with pytest.raises(SpecificationError, match="not estimated"):
        m.contributions(1, 0.1)
    up = at_risk(data, "g", ["s0"], horizons=(1,), fit="normal", tail="upper")
    assert up.contributions(1).columns.name.startswith("0.95")
    assert len(m.plot_contributions(4).panels) == 1


def test_the_contributions_of_a_panel_entity():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from test_at_risk_panel import _panel as at_risk_panel

    panel = at_risk_panel()
    par = at_risk(panel, "g", ["nfci"], horizons=(1, 2), fit="normal")
    c = par.contributions(2, entity="c1")
    fit = par.fits[(2, 0.05)]
    x = panel.frame.xs("c1", level=0)["nfci"].reindex(c.index)
    np.testing.assert_allclose(c["quantile"].to_numpy(), x.to_numpy() * fit.params.values[0] + fit.effects["c1"], atol=1e-12)
    assert list(c.columns) == ["effect", "nfci", "quantile"]
    assert par.entity("c1").contributions(2).equals(c)
    from pymetrix.views import sections

    titles = [t for t, _ in sections(par)]
    assert "Contributions, h=2" in titles


# -- dialogs and views -------------------------------------------------------------------------------------------------


def test_the_dialogs_and_the_view():
    from pymetrix.commands import AddToDataset, BuildGlobalIndex, BuildPartitions
    from pymetrix.commands.session import Session
    from pymetrix.views import sections

    s = Session()
    s.objects["data"] = _panel()
    c = BuildPartitions(groups="risk: a, b, c; lev: e, a", sign="risk: b")
    assert c.validate(s) == []
    assert c.to_code() == "fci = partitions(data, {'risk': ['a', 'b', 'c'], 'lev': ['e', 'a']}, sign={'risk': 'b'})"
    fci = c.run(s)
    assert isinstance(s["fci"], type(fci)) and fci.signs["risk"] == "rises with b"
    assert BuildPartitions(groups="risk: a, nope").validate(s) == ["no series 'nope' in data"]
    assert BuildPartitions(groups="risk: a", sign="other: a").validate(s) == ["the sign names 'other', which is not a group"]
    AddToDataset(source="fci", item="index:risk", data="data", series_name="risk").run(s)
    assert s["data"].frame["risk"].equals(fci.indices["risk"].reindex(s["data"].frame.index))
    g = BuildGlobalIndex(variable="risk", sign="-us")
    assert g.validate(s) == [] and g.to_code() == "global_fci = global_index(data, 'risk', sign='-us')"
    g.run(s)
    assert s["global_fci"].signs["global"] == "falls with us"
    assert [t for t, _ in sections(fci)] == ["Summary", "Graph", "Indices", "Loadings", "Variance explained", "Observed", "Provenance"]
