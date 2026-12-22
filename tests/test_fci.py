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


def _lda_data(T=120, seed=7, late=False):
    """Three indicators of a slow factor; GDP whose growth a year ahead falls as the factor rises."""
    rng = np.random.default_rng(seed)
    f = np.cumsum(rng.normal(size=T)) * 0.3
    x = np.column_stack([f + rng.normal(size=T) * s for s in (0.5, 1.0, 1.5)])
    g = 2 - 0.8 * np.r_[f[4:], np.zeros(4)] + rng.normal(size=T)
    frame = pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "c": x[:, 2], "gdp": 100 * np.exp(np.cumsum(g / 400))},
                         index=pd.period_range("1990Q1", periods=T, freq="Q"))
    if late:
        frame.iloc[:20, 2] = np.nan
    return frame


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


# -- linear discriminant analysis (phase 7) ----------------------------------------------------------------------------


@pytest.mark.reference("partitions", ref="scikit-learn LinearDiscriminantAnalysis(n_components=1) on scale(X), the IMF GaR tool's fit",
                       what="LDA partitions: index and weights", tol="1e-12")
def test_lda_is_scikit_learns_discriminant():
    sk = pytest.importorskip("sklearn.discriminant_analysis")
    from sklearn.preprocessing import scale

    frame = _lda_data()
    p = partitions(Dataset.from_frame(frame.rename_axis("time")), {"risk": ["a", "b", "c"]}, method="lda", outcome="gdp")
    growth = 100 * ((frame["gdp"].shift(-4) / frame["gdp"]) ** (4 / 4) - 1)  # the IMF tool's cum_gr: annualized compound
    known = growth.notna().to_numpy()
    low = (growth[known] < growth[known].quantile(0.3)).to_numpy()
    X = scale(frame[["a", "b", "c"]].to_numpy())
    fit = sk.LinearDiscriminantAnalysis(n_components=1).fit(X[known], low)
    z = fit.transform(X).ravel()
    z = (z - z.mean()) / z.std(ddof=1)
    z = z * np.sign(np.corrcoef(z, fit.decision_function(X))[0, 1])  # oriented towards the low class, as pymetrix's
    np.testing.assert_allclose(p.indices["risk"].to_numpy(), z, atol=1e-12)
    np.testing.assert_allclose(p.loadings["loading"].to_numpy(), fit.coef_.ravel() / np.linalg.norm(fit.coef_), atol=1e-12)
    # the classes: the 0.3 quantile of the growth known, every period indexed (the last four too)
    assert p.classes.loc["risk", "threshold"] == pytest.approx(float(np.quantile(growth[known], 0.3)))
    assert (p.classes.loc["risk", "low"], p.classes.loc["risk", "fitted"]) == (int(low.sum()), 116)
    assert len(p.indices["risk"].dropna()) == 120 and p.signs["risk"] == "rises towards the low-growth periods"
    # the index is higher in the low periods, and separates them
    index = p.indices["risk"].to_numpy()[known]
    assert index[low].mean() > index[~low].mean() and 0 < p.explained.loc["risk", "share"] < 1


def test_lda_options_signs_fill_and_summary():
    frame = _lda_data(late=True)
    data = Dataset.from_frame(frame.rename_axis("time"))
    p = partitions(data, {"risk": ["a", "b", "c"]}, method="lda", outcome="gdp", horizon=2, cutoff=0.2)
    growth = 100 * ((frame["gdp"].shift(-2) / frame["gdp"]) ** (4 / 2) - 1)
    assert p.classes.loc["risk", "threshold"] == pytest.approx(float(np.quantile(growth.dropna(), 0.2)))
    assert p.classes.loc["risk", "fitted"] == 118 and p.observed["risk"].iloc[0] == 2  # c filled by EM in its first periods
    flipped = partitions(data, {"risk": ["a", "b", "c"]}, method="lda", outcome="gdp", horizon=2, cutoff=0.2, sign={"risk": "-a"})
    np.testing.assert_allclose(flipped.indices["risk"].to_numpy(), -p.indices["risk"].to_numpy(), atol=1e-12)
    assert flipped.signs["risk"] == "falls with a"
    # growth="given": the outcome itself, horizon periods ahead
    data2 = Dataset.from_frame(frame.assign(g4=growth).rename_axis("time"))
    same = partitions(data2, {"risk": ["a", "b", "c"]}, method="lda", outcome="g4", horizon=2, growth="given")
    shifted = partitions(data2, {"risk": ["a", "b", "c"]}, method="lda", outcome="g4", horizon=1, growth="given")
    assert same.classes.loc["risk", "fitted"] == 116 and shifted.classes.loc["risk", "fitted"] == 117
    text = str(p.summary())
    assert "first linear discriminants" in text and "below its 0.2 quantile" in text and "low / fitted" in text
    assert "<Partitions (LDA): risk>" == repr(p) and p.provenance is not None
    with pytest.raises(SpecificationError, match="cutoff is a quantile"):
        partitions(data, {"risk": ["a", "b"]}, method="lda", outcome="gdp", cutoff=1.0)
    with pytest.raises(SpecificationError, match="zero or below"):
        partitions(Dataset.from_frame(frame.assign(neg=frame["gdp"] - 200).rename_axis("time")), {"risk": ["a", "b"]},
                   method="lda", outcome="neg")
    with pytest.raises(SpecificationError, match="each class needs at least two"):
        partitions(data, {"risk": ["a", "b"]}, method="lda", outcome="gdp", cutoff=0.005)


@pytest.mark.reference("partitions", ref="by construction: each entity alone", what="LDA panel partitions, each entity's own classes",
                       tol="1e-12")
def test_lda_on_a_panel_is_each_entity_alone():
    frames = {c: _lda_data(seed=s) for c, s in (("us", 1), ("uk", 2))}
    panel = Dataset.from_frame(pd.concat(frames, names=["country", "time"]).reset_index(), time="time", entity="country")
    p = partitions(panel, {"risk": ["a", "b", "c"]}, method="lda", outcome="gdp")
    for c, frame in frames.items():
        alone = partitions(Dataset.from_frame(frame.rename_axis("time")), {"risk": ["a", "b", "c"]}, method="lda", outcome="gdp")
        np.testing.assert_allclose(p.indices["risk"].xs(c, level=0).to_numpy(), alone.indices["risk"].to_numpy(), atol=1e-12)
        assert p.classes.loc[(c, "risk"), "threshold"] == pytest.approx(alone.classes.loc["risk", "threshold"])
    assert "each entity its own" in str(p.summary())


def test_the_refusals():
    X, _ = _frame()
    data = Dataset.from_frame(X)
    with pytest.raises(SpecificationError, match="LDA needs the outcome"):
        partitions(data, {"a": ["s0", "s1"]}, method="lda")
    with pytest.raises(SpecificationError, match="is for method"):
        partitions(data, {"a": ["s0", "s1"]}, outcome="s2")
    with pytest.raises(SpecificationError, match="method is"):
        partitions(data, {"a": ["s0", "s1"]}, method="pls")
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
    s.objects["ts"] = Dataset.from_frame(_lda_data().rename_axis("time"))
    lda = BuildPartitions(groups="risk: a, b, c", data="ts", method="lda", outcome="gdp", cutoff=0.25, name="lda_fci")
    assert lda.validate(s) == []
    assert lda.to_code() == "lda_fci = partitions(ts, {'risk': ['a', 'b', 'c']}, method='lda', outcome='gdp', cutoff=0.25)"
    assert [t for t, _ in sections(lda.run(s))][4:6] == ["Separation", "Classes"]
    assert BuildPartitions(groups="risk: a, b", data="ts", method="lda").validate(s) == [
        "LDA needs an outcome: the series, in levels, whose low growth the indices separate"]
