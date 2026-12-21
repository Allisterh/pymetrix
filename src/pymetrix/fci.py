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
entity), so the global index rises when the countries' indices do. Linear discriminant analysis, the IMF's other
reduction, is not offered: how its outcome classes are formed could not be checked (``docs/design/growth-at-risk.md``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._api import api
from .errors import NotFoundError, SpecificationError
from .output import Table

if TYPE_CHECKING:
    from .data import Dataset
    from .figures import Figure

__all__ = ["Partitions", "partitions", "global_index"]

FILLS = ("em", "balanced")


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


@dataclass(frozen=True, eq=False)
class Partitions:
    """Indices of financial conditions, one per group of indicators: each group's first principal component (see
    ``pymetrix.fci``)."""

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
        if self.entities:  # an entity per row: each group's share of the variance its index explains
            table = self.explained.T.astype(float)
            table.columns = [f"{g}: share of variance" for g in table.columns]
            table.index = pd.Index([str(e) for e in table.index], name=self.entity_name)
        else:
            rows = [[len(self.groups[g]), float(self.explained.loc[g, "share"]),
                     f"{self.indices[g].first_valid_index()} to {self.indices[g].last_valid_index()}",
                     int((self.observed[g] < len(self.groups[g])).sum()), self.signs[g]] for g in self.groups]
            table = pd.DataFrame(rows, index=pd.Index(list(self.groups), name="group"),
                                 columns=["entities" if self.kind == "global" else "series", "share of variance", "periods",
                                          "periods filled", "sign"])
        notes = [f"Each index is its group's first principal component of the {'standardized' if self.standardize else 'demeaned'} "
                 "series, scaled to mean 0 and standard deviation 1.",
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

        return Table.from_frame(table, title=f"{word}: first principal components", notes=with_status(notes, self.provenance))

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
        return f"<Partitions: {', '.join(self.groups)}{where}>"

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
    if method == "lda":
        raise SpecificationError("LDA partitions are not offered yet: how the IMF forms their outcome classes could not be "
                                 "checked (docs/design/growth-at-risk.md); use method=\"pca\"")
    if method != "pca":
        raise SpecificationError(f"method is \"pca\"; got {method!r}")
    if fill not in FILLS:
        raise SpecificationError(f"fill is one of {', '.join(FILLS)}; got {fill!r}")
    if int(max_iter) < 1 or not 0 < float(tol) < 1:
        raise SpecificationError("max_iter is at least 1 and tol between 0 and 1")


@api("pymetrix:partitions")
def partitions(data: Dataset, groups: Mapping[str, Sequence[str]], sign: Mapping[str, str] | None = None,
               standardize: bool = True, fill: str = "em", method: str = "pca", span: Any = None, max_iter: int = 500,
               tol: float = 5e-8) -> Partitions:
    """One index per group of ``groups`` ({name: [series, ...]}): the group's first principal component, with series
    that start late or end early filled by EM (``fill="em"``; "balanced": only periods with every series). ``sign``
    ({group: series, or "-series"}) makes an index rise (fall) with a named series. On a panel, each entity's groups
    separately. See ``pymetrix.fci``."""
    _check_options(fill, method, max_iter, tol)
    groups = _check_groups(data, groups)
    sign = dict(sign or {})
    unknown = [g for g in sign if g not in groups]
    if unknown:
        raise SpecificationError(f"sign names {', '.join(unknown)}, which {'is not a group' if len(unknown) == 1 else 'are not groups'}")
    if data.time_axis is None:
        raise SpecificationError("partitions need periods: time series, or a panel of entities over time")
    names = [s for members in groups.values() for s in members]
    frame = data.frame[data.sample_mask(span)][list(dict.fromkeys(names))]
    panel = data.kind == "panel"
    indices, loadings, explained, observed, iterations, rules = {}, {}, {}, {}, {}, {}
    dropped: dict[Any, tuple[str, ...]] = {}
    converged = True
    entities: tuple[Any, ...] = ()
    if not panel:
        for g, members in groups.items():
            r = _first_component(frame[list(members)], standardize, fill, sign.get(g), int(max_iter), float(tol), f"group {g}")
            indices[g], loadings[g], explained[g], observed[g] = r.index, r.loadings, r.explained, r.observed
            iterations[g], rules[g], converged = r.iterations, r.sign, converged and r.converged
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
                r = _first_component(sub[kept], standardize, fill, s, int(max_iter), float(tol), f"{e}, group {g}")
                cols[g], ob[g], sh[g] = r.index, r.observed, r.explained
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
                     else "the largest loading positive") for g in groups}
    from ._capture import fit_provenance, names_in

    spec = {"type": "partitions", "groups": {g: list(m) for g, m in groups.items()}, "standardize": standardize, "fill": fill,
            "method": method}
    if sign:
        spec["sign"] = sign
    method_record = {"type": "financial conditions indices: each group's first principal component",
                     "fill": ("EM for principal components (Stock and Watson 2002)" if fill == "em" else "balanced: periods with every series"),
                     "scale": "mean 0, standard deviation 1", "signs": rules}
    if not converged:
        method_record["warning"] = f"the EM fill reached max_iter ({max_iter}) before settling"
    prov = fit_provenance(spec, data, names_in(data, *names), out.index, method_record, span=span, wraps="pymetrix.partitions",
                          converged=converged)
    return Partitions(groups, out, load, share, seen, rules, fill, standardize, iterations, converged, dropped, entities,
                      data.time_axis.name, data.frame.index.names[0] if panel else None, "partitions", prov)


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
