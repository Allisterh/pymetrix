"""Financial conditions indices from groups of indicators: the IMF's partitions and its Global FCI.

    fci = partitions(data, {"price_of_risk": ["vix", "spread"], "leverage": ["credit_gap", "house_gap"]},
                     sign={"price_of_risk": "spread", "leverage": "credit_gap"})
    fci.indices                      # one index per group, period by period
    fci.loadings; fci.explained      # each series' weight, and the share of the group's variance the index explains
    data = fci.add_to(data)          # the indices as series, ready for at_risk(data, "dlog(gdp)*400", ["price_of_risk", ...])
    world = global_index(panel, "fci")   # the first component of the countries' indices: a Global FCI

**Partitions** (Prasad, Elekdag, Jeasakul, Lafarguette, Alter, Feng and Wang 2019, the IMF's growth-at-risk
methodology): the indicators are grouped by what they measure, such as the price of risk, leverage and external
conditions, and each group is reduced to one index, its first principal component. The series are standardized
(``standardize``, the default) over their own observed periods, so each counts equally whatever its units.

**Series that start late or end early** are filled by the EM algorithm for principal components (Stock and Watson
2002): missing values start at the series' mean, then each is replaced by the first component's fit to it, and the
components are recomputed, until the filled values change by less than ``tol`` relative to their size (statsmodels'
``PCA(missing="fill-em")`` is the same algorithm). The index then covers every period in which at least one of the
group's series is observed, and ``observed`` counts the series behind each period: early periods resting on few
series are less reliable. ``fill="balanced"`` keeps only the periods every series has.

**Signs.** A component's sign is arbitrary. ``sign={"price_of_risk": "spread"}`` makes the index rise with the named
series (``"-equity"``: fall with it), so "higher means tighter" holds from one vintage of the data to the next.
Without it the largest loading is positive, as ``PCA`` does, and the summary says so.

**Panels.** On a panel (countries by quarter) each entity's groups are reduced separately, as the IMF builds each
country's indices; a series an entity lacks altogether is left out of its groups (``dropped`` lists them).
``global_index`` takes the first principal component of one series across the entities of a panel, the IMF's Global
FCI from its countries' FCIs, with the same EM fill; its sign makes the average loading positive (or follows a named
entity), so the global index rises when the countries' indices do.

**Linear discriminant analysis** (``method="lda"``), the IMF's supervised reduction, weighs a group's series to
separate low-growth periods from the rest rather than to explain their variance. As the IMF's tool forms them (its
technical appendix to WP 19/36, and its code), the classes come from the ``outcome`` (GDP, in levels): its annualized
compound growth over the next ``horizon`` periods (4: a year ahead) is "low" below its ``cutoff`` quantile (0.3) over
the sample, each country's own on a panel. The series are standardized and the index is the first (with two classes,
the only) discriminant, scaled to mean 0 and standard deviation 1; by default it rises as a period looks more like the
low-growth ones. The weights are fitted on the periods whose outcome is known, and the index covers every period of
the series, the last ``horizon`` included. The IMF's tool keeps only series observed throughout and chains indices
over the dates later series start; here the EM fill (or ``fill="balanced"``) fills the series first, as for PCA.
Because the outcome chooses the weights, an LDA index used to forecast that outcome fits better in sample than it
will out of sample: compare the two with ``AtRisk.backtest``.

    fci = partitions(data, groups, method="lda", outcome="gdp")    # low growth: the bottom 30% of growth a year ahead
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._api import api
from ._maturity import maturity
from .errors import NotFoundError, SpecificationError
from .output import Table

if TYPE_CHECKING:
    from .data import Dataset
    from .figures import Figure

__all__ = ["Partitions", "partitions", "global_index"]

FILLS = ("em", "balanced")
METHODS = ("pca", "lda")
GROWTHS = ("compound", "given")


@dataclass(frozen=True)
class _Reduced:
    """One group's first principal component: the index (one value per period kept), each series' loading, the share
    of the variance explained, the filled data and how the EM went."""

    index: pd.Series
    loadings: pd.Series
    explained: float
    observed: pd.Series
    filled: pd.DataFrame
    iterations: int
    converged: bool
    sign: str
    threshold: float = float("nan")  # LDA: the outcome below which a period is "low"
    low: int = 0  # LDA: the periods fitted in the low class
    fitted: int = 0  # LDA: the periods fitted (the outcome known)


def _first_component(frame: pd.DataFrame, standardize: bool, fill: str, sign: str | None, max_iter: int,
                     tol: float, what: str) -> _Reduced:
    """The first principal component of ``frame``'s columns, with missing values filled by EM (or the periods with any
    missing dropped); ``sign`` a column whose loading is made positive ("-name": negative), "mean" (the loadings'
    sum positive) or None (the largest loading positive)."""
    names = [str(c) for c in frame.columns]
    X = frame.astype(float)
    count = X.notna().sum(axis=1)
    X = X[count > 0] if fill == "em" else X[count == len(names)]
    if len(X) <= 2:
        raise SpecificationError(f"{what}: {len(X)} periods with data, too few for a principal component")
    thin = [n for n in names if X[n].notna().sum() < 2]
    if thin:
        raise SpecificationError(f"{what}: {', '.join(thin)} {'has' if len(thin) == 1 else 'have'} fewer than two observations")
    A = X.to_numpy(float)
    mask = np.isnan(A)
    mu = np.nanmean(A, axis=0)
    sd = np.sqrt(np.nanmean((A - mu) ** 2, axis=0)) if standardize else np.ones(len(names))
    if standardize and np.any(sd == 0):
        flat = [n for n, s in zip(names, sd) if s == 0]
        raise SpecificationError(f"{what}: {', '.join(flat)} never changes; leave it out")
    Z = (A - mu) / sd
    iterations, converged = 0, True
    if mask.any():  # Stock and Watson's EM: missing values at the mean, then the first component's fit, until settled
        Z[mask] = 0.0
        last = Z[mask]
        converged = False
        while iterations < max_iter:
            u, s, vt = np.linalg.svd(Z, full_matrices=False)
            fitted = s[0] * np.outer(u[:, 0], vt[0])[mask]
            Z[mask] = fitted
            iterations += 1
            change = np.linalg.norm(last - fitted) / max(np.linalg.norm(fitted), 1e-300)
            last = fitted
            if change <= tol:
                converged = True
                break
    filled = pd.DataFrame(Z * sd + mu, index=X.index, columns=names)
    # the component of the filled data, standardized afresh (as the balanced data are)
    F = filled.to_numpy(float)
    m = F.mean(axis=0)
    scale = F.std(axis=0) if standardize else np.ones(len(names))
    W = (F - m) / scale
    _, s, vt = np.linalg.svd(W, full_matrices=False)
    v = vt[0]
    if sign is None:
        flip, rule = np.sign(v[np.argmax(np.abs(v))]), "the largest loading positive"
    elif sign == "mean":
        flip, rule = np.sign(v.sum()), "the loadings' sum positive"
    else:
        name, negative = (sign[1:], True) if sign.startswith("-") else (sign, False)
        if name not in names:
            raise SpecificationError(f"{what}: the sign is set by {name!r}, which is not one of its series ({', '.join(names)})")
        flip = np.sign(v[names.index(name)]) * (-1 if negative else 1)
        rule = f"{'falls' if negative else 'rises'} with {name}"
    v = v * (flip if flip != 0 else 1.0)
    score = W @ v
    score = (score - score.mean()) / score.std(ddof=1)
    return _Reduced(pd.Series(score, index=X.index), pd.Series(v, index=names), float(s[0] ** 2 / np.sum(s**2)),
                    pd.Series((~mask).sum(axis=1).astype(int), index=X.index),
                    filled, iterations, converged, rule)


def _outcome(values: pd.Series, horizon: int, growth: str, per_year: int) -> pd.Series:
    """What LDA's classes are formed from, period by period: the annualized compound growth of ``values`` (levels) from
    t to t + horizon, in percent, as the IMF tool does; or (growth="given") the value horizon periods ahead."""
    ahead = values.shift(-horizon)
    if growth == "given":
        return ahead
    ratio = ahead / values
    if (values <= 0).any():
        raise SpecificationError("the outcome has values of zero or below, so its compound growth is undefined: give it in "
                                 "levels (such as real GDP), or growth=\"given\" if it already measures growth")
    return 100 * (ratio ** (per_year / horizon) - 1)


def _discriminant(frame: pd.DataFrame, target: pd.Series, cutoff: float, standardize: bool, fill: str, sign: str | None,
                  max_iter: int, tol: float, what: str) -> _Reduced:
    """The first linear discriminant of ``frame``'s columns between the periods whose ``target`` is below its
    ``cutoff`` quantile and the rest (Fisher's direction: the pooled within-class covariance's inverse times the gap
    between the class means), on the series filled as for the principal component; ``sign`` as there, or None: the
    index rises towards the low class."""
    filled = _first_component(frame, standardize, fill, None, max_iter, tol, what)
    names = [str(c) for c in frame.columns]
    F = filled.filled.to_numpy(float)
    m = F.mean(axis=0)
    scale = F.std(axis=0) if standardize else np.ones(len(names))
    W = (F - m) / scale
    t = target.reindex(filled.filled.index).to_numpy(float)
    known = ~np.isnan(t)
    if known.sum() < 4:
        raise SpecificationError(f"{what}: the outcome is known in {int(known.sum())} of the periods with data, too few for "
                                 "a discriminant")
    threshold = float(np.quantile(t[known], cutoff))
    low = t[known] < threshold
    if low.sum() < 2 or (~low).sum() < 2:
        raise SpecificationError(f"{what}: the cutoff {cutoff} leaves {int(low.sum())} low and {int((~low).sum())} other periods; "
                                 "each class needs at least two")
    Z = W[known]
    m1, m0 = Z[low].mean(axis=0), Z[~low].mean(axis=0)
    within = (Z[low] - m1).T @ (Z[low] - m1) + (Z[~low] - m0).T @ (Z[~low] - m0)
    v = np.linalg.pinv(within) @ (m1 - m0)
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm == 0:
        raise SpecificationError(f"{what}: the low-growth periods' means equal the others', so no direction separates them")
    v = v / norm
    if sign is None:
        rule = "rises towards the low-growth periods"
    else:
        name, negative = (sign[1:], True) if sign.startswith("-") else (sign, False)
        if name not in names:
            raise SpecificationError(f"{what}: the sign is set by {name!r}, which is not one of its series ({', '.join(names)})")
        flip = np.sign(v[names.index(name)]) * (-1 if negative else 1)
        v = v * (flip if flip != 0 else 1.0)
        rule = f"{'falls' if negative else 'rises'} with {name}"
    score = W @ v
    score = (score - score.mean()) / score.std(ddof=1)
    fit = score[known]
    between = low.mean() * (1 - low.mean()) * (fit[low].mean() - fit[~low].mean()) ** 2
    separation = float(between / fit.var()) if fit.var() > 0 else 0.0
    return _Reduced(pd.Series(score, index=filled.filled.index), pd.Series(v, index=names), separation, filled.observed,
                    filled.filled, filled.iterations, filled.converged, rule, threshold, int(low.sum()), int(known.sum()))


@dataclass(frozen=True, eq=False)
class Partitions:
    """Indices of financial conditions, one per group of indicators: each group's first principal component, or its
    first linear discriminant between low-growth periods and the rest (see ``pymetrix.fci``). With LDA, ``explained``
    holds each index's separation instead of a share of variance: the share of its variance (over the fitted periods)
    that lies between the two classes; ``classes`` gives each group's threshold and the periods in each class."""

    groups: dict[str, tuple[str, ...]]
    indices: pd.DataFrame  # period by group (entity and period on a panel); standardized: mean 0, standard deviation 1
    loadings: pd.DataFrame  # (group, series) by "loading" (by entity on a panel)
    explained: pd.DataFrame  # group by "share" (by entity on a panel): the share of the group's variance the index explains
    observed: pd.DataFrame  # period by group: the series observed behind each period's index (the rest filled)
    signs: dict[str, str]  # group -> how its sign was set
    fill: str = "em"
    standardize: bool = True
    iterations: dict[Any, int] = field(default_factory=dict, repr=False)  # group (or (entity, group)) -> EM iterations
    converged: bool = True
    dropped: dict[Any, tuple[str, ...]] = field(default_factory=dict)  # entity -> series it lacks altogether
    entities: tuple[Any, ...] = ()
    time_name: str = "time"
    entity_name: str | None = None
    kind: str = "partitions"  # or "global"
    provenance: Any = field(default=None, repr=False)
    method: str = "pca"  # or "lda"
    classes: pd.DataFrame | None = None  # LDA: group (entity and group on a panel) by threshold, low, fitted
    outcome: dict[str, Any] = field(default_factory=dict)  # LDA: the outcome, horizon, cutoff and growth

    stage = "transform"

    @property
    def dataset(self) -> Dataset:
        """The indices as a ``Dataset`` (a panel's by entity and period)."""
        from .data import Dataset

        frame = self.indices.reset_index()
        if self.entity_name is None:
            return Dataset.from_frame(frame, time=self.time_name)
        return Dataset.from_frame(frame, time=self.time_name, entity=self.entity_name)

    def add_to(self, data: Dataset) -> Dataset:
        """``data`` with the indices added as series (matched by period, and on a panel by entity; a global index is
        the same for every entity)."""
        return data.add_from(self.dataset)

    def summary(self) -> Table:
        word = "Global index" if self.kind == "global" else "Partitions"
        lda = self.method == "lda"
        measure = "separation" if lda else "share of variance"
        if self.entities:  # an entity per row: each group's share of the variance its index explains
            table = self.explained.T.astype(float)
            table.columns = [f"{g}: {measure}" for g in table.columns]
            table.index = pd.Index([str(e) for e in table.index], name=self.entity_name)
        else:
            rows = [[len(self.groups[g]), float(self.explained.loc[g, "share"]),
                     f"{self.indices[g].first_valid_index()} to {self.indices[g].last_valid_index()}",
                     int((self.observed[g] < len(self.groups[g])).sum()), self.signs[g]] for g in self.groups]
            table = pd.DataFrame(rows, index=pd.Index(list(self.groups), name="group"),
                                 columns=["entities" if self.kind == "global" else "series", measure, "periods",
                                          "periods filled", "sign"])
            if lda and self.classes is not None:
                table.insert(2, "low below", self.classes["threshold"].astype(float))
                table.insert(3, "low / fitted", [f"{int(r.low)} / {int(r.fitted)}" for r in self.classes.itertuples()])
        series = "standardized" if self.standardize else "demeaned"
        if lda:
            o = self.outcome
            what = (f"{o['outcome']}'s annualized compound growth over the next {o['horizon']} periods" if o["growth"] == "compound"
                    else f"{o['outcome']} {o['horizon']} periods ahead")
            first = (f"Each index is its group's first linear discriminant of the {series} series between low periods and the "
                     f"rest, scaled to mean 0 and standard deviation 1: low when {what} is below its {o['cutoff']:g} quantile"
                     f"{' (each entity its own)' if self.entities else ''}, as in the IMF's growth-at-risk tool. Separation: the "
                     "share of the index's variance between the classes. The outcome chose the weights, so the index fits it "
                     "better in sample than it will out of sample.")
        else:
            first = (f"Each index is its group's first principal component of the {series} series, scaled to mean 0 and "
                     "standard deviation 1.")
        notes = [first,
                 ("Missing values filled by the EM algorithm for principal components (Stock and Watson 2002): an index covers "
                  "every period with at least one of its series; observed counts the series behind each period."
                  if self.fill == "em" else "Only periods with every series observed (balanced).")]
        if self.entities:
            notes.append("Signs: " + "; ".join(f"{g} {rule}" for g, rule in self.signs.items()) + ".")
        if not self.converged:
            notes.append("The EM fill stopped at its iteration limit before settling: raise max_iter.")
        if self.dropped:
            notes.append("Left out where an entity lacks them: " + "; ".join(f"{e}: {', '.join(s)}" for e, s in self.dropped.items()))
        from ._capture import with_status

        title = "first linear discriminants (low growth against the rest)" if lda else "first principal components"
        return Table.from_frame(table, title=f"{word}: {title}", notes=with_status(notes, self.provenance))

    def plot(self) -> Figure:
        """The indices over time (on a panel, each group's index by entity, the first twelve)."""
        from .figures import Figure, Line, Panel, Rule

        if not self.entities:
            lines = tuple(Line(self.indices[g].dropna(), g) for g in self.groups)
            return Figure((Panel((*lines, Rule(0.0)), title="Financial conditions indices (higher: tighter)" if self.kind != "global"
                                 else "Global index"),))
        panels = []
        for g in self.groups:
            wide = self.indices[g].unstack(0)
            panels.append(Panel(tuple(Line(wide[e].dropna(), str(e)) for e in list(wide.columns)[:12]), title=f"{g} by {self.entity_name}"))
        return Figure(tuple(panels))

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.indices

    def __repr__(self) -> str:
        where = f", {len(self.entities)} entities" if self.entities else ""
        if self.kind == "global":
            return f"<Global index of {len(next(iter(self.groups.values())))} entities, {self.explained.iloc[0, 0]:.0%} of the variance>"
        return f"<Partitions{' (LDA)' if self.method == 'lda' else ''}: {', '.join(self.groups)}{where}>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def _check_groups(data: Dataset, groups: Mapping[str, Sequence[str]]) -> dict[str, tuple[str, ...]]:
    if not groups:
        raise SpecificationError("give at least one group: {name: [series, ...]}")
    out: dict[str, tuple[str, ...]] = {}
    for g, members in groups.items():
        members = [members] if isinstance(members, str) else list(members)
        if not members:
            raise SpecificationError(f"group {g!r} has no series")
        if not str(g).isidentifier():
            raise SpecificationError(f"{g!r} cannot name a series: use letters, digits and underscores")
        missing = [m for m in members if m not in data.names]
        if missing:
            raise NotFoundError(f"no series {', '.join(missing)} in the data")
        out[str(g)] = tuple(dict.fromkeys(str(m) for m in members))
    return out


def _check_options(fill: str, method: str, max_iter: int, tol: float) -> None:
    if method not in METHODS:
        raise SpecificationError(f"method is \"pca\" or \"lda\"; got {method!r}")
    if fill not in FILLS:
        raise SpecificationError(f"fill is one of {', '.join(FILLS)}; got {fill!r}")
    if int(max_iter) < 1 or not 0 < float(tol) < 1:
        raise SpecificationError("max_iter is at least 1 and tol between 0 and 1")


@maturity("beta")
@api("pymetrix:partitions")
def partitions(data: Dataset, groups: Mapping[str, Sequence[str]], sign: Mapping[str, str] | None = None,
               standardize: bool = True, fill: str = "em", method: str = "pca", span: Any = None, max_iter: int = 500,
               tol: float = 5e-8, outcome: str | None = None, horizon: int = 4, cutoff: float = 0.3,
               growth: str = "compound") -> Partitions:
    """One index per group of ``groups`` ({name: [series, ...]}): the group's first principal component, with series
    that start late or end early filled by EM (``fill="em"``; "balanced": only periods with every series). ``sign``
    ({group: series, or "-series"}) makes an index rise (fall) with a named series. On a panel, each entity's groups
    separately.

    ``method="lda"``: the group's first linear discriminant between low periods and the rest, as the IMF's tool forms
    them: low when ``outcome``'s annualized compound growth over the next ``horizon`` periods is below its ``cutoff``
    quantile (``growth="given"``: when ``outcome`` itself, ``horizon`` periods ahead, is). See ``pymetrix.fci``."""
    _check_options(fill, method, max_iter, tol)
    groups = _check_groups(data, groups)
    lda = method == "lda"
    if lda:
        if outcome is None:
            raise SpecificationError("LDA needs the outcome whose low periods the indices separate: outcome=\"gdp\" (in levels)")
        if outcome not in data.names:
            raise NotFoundError(f"no series {outcome} in the data")
        if growth not in GROWTHS:
            raise SpecificationError(f"growth is one of {', '.join(GROWTHS)}; got {growth!r}")
        if int(horizon) != horizon or int(horizon) < 1:
            raise SpecificationError(f"horizon is a whole number of periods, at least 1; got {horizon!r}")
        if not 0 < float(cutoff) < 1:
            raise SpecificationError(f"cutoff is a quantile between 0 and 1; got {cutoff!r}")
        horizon, cutoff = int(horizon), float(cutoff)
    elif outcome is not None:
        raise SpecificationError("outcome is for method=\"lda\": principal components do not use one")
    sign = dict(sign or {})
    unknown = [g for g in sign if g not in groups]
    if unknown:
        raise SpecificationError(f"sign names {', '.join(unknown)}, which {'is not a group' if len(unknown) == 1 else 'are not groups'}")
    if data.time_axis is None:
        raise SpecificationError("partitions need periods: time series, or a panel of entities over time")
    names = [s for members in groups.values() for s in members]
    frame = data.frame[data.sample_mask(span)][list(dict.fromkeys(names))]
    panel = data.kind == "panel"
    target: pd.Series | None = None
    if lda:  # the outcome over every period (the span limits the periods fitted, not the periods ahead)
        from .filters import periods_per_year

        values = data.frame[outcome].astype(float)
        if panel:
            per_year = periods_per_year(values.index.get_level_values(1).freqstr)
            target = values.groupby(level=0, group_keys=False).apply(lambda v: _outcome(v, horizon, growth, per_year))
        else:
            target = _outcome(values, horizon, growth, periods_per_year(values.index.freqstr))
        target = target.reindex(frame.index)

    def reduce(sub: pd.DataFrame, t: pd.Series | None, s: str | None, what: str) -> _Reduced:
        if lda:
            return _discriminant(sub, t, cutoff, standardize, fill, s, int(max_iter), float(tol), what)
        return _first_component(sub, standardize, fill, s, int(max_iter), float(tol), what)

    classes: dict[Any, tuple[float, int, int]] = {}
    indices, loadings, explained, observed, iterations, rules = {}, {}, {}, {}, {}, {}
    dropped: dict[Any, tuple[str, ...]] = {}
    converged = True
    entities: tuple[Any, ...] = ()
    if not panel:
        for g, members in groups.items():
            r = reduce(frame[list(members)], target, sign.get(g), f"group {g}")
            indices[g], loadings[g], explained[g], observed[g] = r.index, r.loadings, r.explained, r.observed
            iterations[g], rules[g], converged = r.iterations, r.sign, converged and r.converged
            classes[g] = (r.threshold, r.low, r.fitted)
        out = pd.DataFrame(indices)
        load = pd.concat({g: loadings[g].to_frame("loading") for g in groups}, names=["group", "series"])
        share = pd.DataFrame({"share": explained}).rename_axis("group")
        seen = pd.DataFrame(observed)
    else:
        level = data.frame.index.names[0]
        entities = tuple(dict.fromkeys(frame.index.get_level_values(0)))
        per_entity, per_load, per_share, per_seen = {}, {}, {}, {}
        for e in entities:
            sub = frame.xs(e, level=0)
            t = target.xs(e, level=0) if target is not None else None
            lacks = tuple(s for s in sub.columns if sub[s].notna().sum() == 0)
            if lacks:
                dropped[e] = lacks
            cols, lc, sh, ob = {}, {}, {}, {}
            for g, members in groups.items():
                kept = [m for m in members if m not in lacks]
                if not kept:
                    raise SpecificationError(f"{e} has none of group {g}'s series ({', '.join(members)})")
                s = sign.get(g)
                if s is not None and s.lstrip("-") not in kept:
                    s = None  # the naming series is missing for this entity: the largest loading sets the sign
                r = reduce(sub[kept], t, s, f"{e}, group {g}")
                cols[g], ob[g], sh[g] = r.index, r.observed, r.explained
                classes[(e, g)] = (r.threshold, r.low, r.fitted)
                lc[g] = r.loadings.reindex(list(members))
                iterations[(e, g)], converged = r.iterations, converged and r.converged
            per_entity[e], per_seen[e] = pd.DataFrame(cols), pd.DataFrame(ob)
            per_load[e] = pd.concat(lc, names=["group", "series"])
            per_share[e] = pd.Series(sh)
        out = pd.concat(per_entity, names=[level, data.frame.index.names[1]])
        seen = pd.concat(per_seen, names=[level, data.frame.index.names[1]])
        load = pd.DataFrame(per_load)
        load.columns.name = level
        share = pd.DataFrame(per_share).rename_axis("group")
        share.columns.name = level
        rules = {g: (f"{'falls' if sign[g].startswith('-') else 'rises'} with {sign[g].lstrip('-')}" if g in sign
                     else "rises towards the low-growth periods" if lda else "the largest loading positive") for g in groups}
    from ._capture import fit_provenance, names_in

    spec = {"type": "partitions", "groups": {g: list(m) for g, m in groups.items()}, "standardize": standardize, "fill": fill,
            "method": method}
    if sign:
        spec["sign"] = sign
    about: dict[str, Any] = {}
    table = None
    if lda:
        about = {"outcome": outcome, "horizon": horizon, "cutoff": cutoff, "growth": growth}
        spec.update(about)
        table = pd.DataFrame([list(v) for v in classes.values()], columns=["threshold", "low", "fitted"],
                             index=(pd.MultiIndex.from_tuples(list(classes), names=[data.frame.index.names[0], "group"]) if panel
                                    else pd.Index(list(classes), name="group")))
    method_record = {"type": ("financial conditions indices: each group's first linear discriminant between low-growth "
                              "periods and the rest" if lda else "financial conditions indices: each group's first principal component"),
                     "fill": ("EM for principal components (Stock and Watson 2002)" if fill == "em" else "balanced: periods with every series"),
                     "scale": "mean 0, standard deviation 1", "signs": rules}
    if lda:
        method_record["classes"] = (f"low: {outcome}'s " + ("annualized compound growth" if growth == "compound" else "value")
                                    + f" {horizon} periods ahead below its {cutoff:g} quantile"
                                    + (", each entity's own" if panel else "") + " (the IMF's growth-at-risk tool, WP 19/36)")
    if not converged:
        method_record["warning"] = f"the EM fill reached max_iter ({max_iter}) before settling"
    used = names + [outcome] if lda else names
    prov = fit_provenance(spec, data, names_in(data, *used), out.index, method_record, span=span, wraps="pymetrix.partitions",
                          converged=converged)
    return Partitions(groups, out, load, share, seen, rules, fill, standardize, iterations, converged, dropped, entities,
                      data.time_axis.name, data.frame.index.names[0] if panel else None, "partitions", prov, method,
                      table, about)


@maturity("beta")
@api("pymetrix:global_index")
def global_index(data: Dataset, variable: str, sign: str = "mean", fill: str = "em", span: Any = None, name: str = "global",
                 max_iter: int = 500, tol: float = 5e-8) -> Partitions:
    """The first principal component of ``variable`` across the entities of a panel (the IMF's Global FCI from its
    countries' FCIs), with entities whose data start late or end early filled by EM. ``sign`` "mean" makes the
    loadings' sum positive (the index rises when the entities' do), or names an entity ("-name": falls with it)."""
    _check_options(fill, "pca", max_iter, tol)
    if data.kind != "panel" or data.time_axis is None:
        raise SpecificationError("global_index needs a panel of entities over time (for a time series, use partitions)")
    if variable not in data.names:
        raise NotFoundError(f"no series {variable} in the data")
    if not name.isidentifier():
        raise SpecificationError(f"{name!r} cannot name a series: use letters, digits and underscores")
    wide = data.frame[data.sample_mask(span)][variable].unstack(0)
    wide.columns = [str(c) for c in wide.columns]
    wide = wide.loc[:, wide.notna().sum() > 0]
    if wide.shape[1] < 2:
        raise SpecificationError("a global index needs at least two entities with data")
    s = None if sign is None else str(sign)
    r = _first_component(wide, True, fill, s, int(max_iter), float(tol), "the global index")
    members = tuple(wide.columns)
    out = r.index.to_frame(name)
    out.index.name = data.time_axis.name
    load = pd.concat({name: r.loadings.to_frame("loading")}, names=["group", "series"])
    from ._capture import fit_provenance, names_in

    spec = {"type": "global index", "variable": variable, "sign": sign, "fill": fill, "name": name}
    method_record = {"type": "global index: the first principal component across entities",
                     "fill": "EM for principal components (Stock and Watson 2002)" if fill == "em" else "balanced",
                     "scale": "mean 0, standard deviation 1", "sign": r.sign, "entities": list(members)}
    prov = fit_provenance(spec, data, names_in(data, variable), data.frame.index[data.sample_mask(span)], method_record, span=span,
                          wraps="pymetrix.global_index", converged=r.converged)
    return Partitions({name: members}, out, load, pd.DataFrame({"share": {name: r.explained}}).rename_axis("group"),
                      r.observed.to_frame(name), {name: r.sign}, fill, True, {name: r.iterations}, r.converged, {}, (),
                      data.time_axis.name, None, "global", prov)
