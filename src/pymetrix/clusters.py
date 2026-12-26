"""K-means cluster analysis: dates grouped into regimes, or indicators grouped by their profiles.

    from pymetrix import kmeans, kmeans_k

    km = kmeans(data, ["gy", "infl", "unemp", "spread"], k=3)          # each date in one of three regimes
    km.labels               # the cluster of each date (1, 2, 3: numbered in the order they first appear)
    km.centroids            # each cluster's centre (standardised units), also as km.centroid_plot()
    km.silhouette           # each date's silhouette, and km.mean_silhouette
    surveillance_heatmap(data, [...], regimes=km)       # the regimes as a band of colour above the heatmap's dates
    kmeans(data, [...], k=2, by="series")               # the indicators grouped by their standardised paths
    kmeans_k(data, [...], k=range(2, 9))                # the elbow and silhouette for each k (2 to 8 by default)

Lloyd's algorithm from ``starts`` k-means++ starts (greedy k-means++: each new centre the best of 2 + log k
candidates drawn in proportion to the squared distance to the nearest centre chosen, as scikit-learn draws them),
each run until no observation changes cluster (or ``max_iter`` rounds); the start with the smallest within-cluster sum
of squares is kept. A cluster left empty in a round takes the observation farthest from its centre. The starts are
drawn from the generator ``pymetrix.set_random_generator`` chose, seeded with ``seed``: the same seed gives the same clusters.

``by="observations"`` clusters the dates: each date a point whose coordinates are the series (standardised to mean 0
and standard deviation 1 with ``standardize=True``, the default, so each series counts equally whatever its units; the
sample standard deviation, with n - 1, where scikit-learn's ``StandardScaler`` divides by n, so its within-cluster sums
of squares are n / (n - 1) times these for the same clusters).
``by="series"`` clusters the series: each a point whose coordinates are its standardised values on every date. Dates
with a missing value are dropped (``missing="drop"``, said in the notes) or refused (``missing="refuse"``).

The silhouette of an observation is (b - a) / max(a, b), a its mean distance to the others in its cluster and b the
smallest mean distance to the observations of another cluster (Rousseeuw 1987); 0 for an observation alone in its
cluster, as scikit-learn's ``silhouette_score``. Near 1: well inside its cluster; near 0: between two; negative: closer
to another cluster.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from ._api import api
from .errors import NotFoundError, SpecificationError
from .output import Table
from ._maturity import maturity

if TYPE_CHECKING:
    from .figures import Figure

__all__ = ["KMeansChoice", "KMeansClusters", "kmeans", "kmeans_k", "lloyd", "silhouette_samples"]


# -- the algorithm -----------------------------------------------------------------------------------------------------


def _sq_distances(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances, (n, k)."""
    return np.maximum(((X**2).sum(axis=1)[:, None] - 2.0 * X @ C.T + (C**2).sum(axis=1)[None, :]), 0.0)


def _plus_plus(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Greedy k-means++ centres: each new one the best of 2 + log k candidates drawn in proportion to D^2."""
    n = len(X)
    trials = 2 + int(np.log(k))
    centres = np.empty((k, X.shape[1]))
    centres[0] = X[rng.integers(n)]
    closest = _sq_distances(X, centres[:1])[:, 0]
    for c in range(1, k):
        total = closest.sum()
        if total <= 0:
            centres[c] = X[rng.integers(n)]
            continue
        draws = np.searchsorted(np.cumsum(closest), rng.random(trials) * total)
        draws = np.clip(draws, 0, n - 1)
        candidate = np.minimum(closest[:, None], _sq_distances(X, X[draws]))  # (n, trials)
        best = int(np.argmin(candidate.sum(axis=0)))
        centres[c] = X[draws[best]]
        closest = candidate[:, best]
    return centres


def lloyd(X: np.ndarray, centres: np.ndarray, max_iter: int = 300) -> tuple[np.ndarray, np.ndarray, float, int, bool]:
    """Lloyd's iterations from ``centres``: (labels 0..k-1, centres, within-cluster sum of squares, rounds, converged)."""
    k = len(centres)
    C = centres.copy()
    labels = np.full(len(X), -1)
    converged = False
    rounds = 0
    for rounds in range(1, max_iter + 1):
        d = _sq_distances(X, C)
        new = np.argmin(d, axis=1)
        if (new == labels).all():
            converged = True
            break
        labels = new
        for j in range(k):
            members = labels == j
            if members.any():
                C[j] = X[members].mean(axis=0)
            else:  # an empty cluster takes the observation farthest from its centre
                far = int(np.argmax(d[np.arange(len(X)), labels]))
                C[j] = X[far]
                labels[far] = j
    inertia = float(((X - C[labels]) ** 2).sum())
    return labels, C, inertia, rounds, converged


def silhouette_samples(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Each observation's silhouette (b - a) / max(a, b) with Euclidean distances; 0 alone in its cluster."""
    from scipy.spatial.distance import cdist

    D = cdist(X, X)
    ids = np.unique(labels)
    if len(ids) < 2:
        raise SpecificationError("the silhouette needs at least two clusters")
    n = len(X)
    sums = np.column_stack([D[:, labels == j].sum(axis=1) for j in ids])  # (n, clusters)
    sizes = np.array([(labels == j).sum() for j in ids])
    own = np.searchsorted(ids, labels)
    a = sums[np.arange(n), own] / np.maximum(sizes[own] - 1, 1)
    means = sums / sizes[None, :]
    means[np.arange(n), own] = np.inf
    b = means.min(axis=1)
    out = (b - a) / np.maximum(a, b)
    out[sizes[own] == 1] = 0.0
    return np.nan_to_num(out)


# -- the result --------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class KMeansClusters:
    """K-means clusters: ``labels`` (each date's or series' cluster, 1 to k), ``centroids`` (each cluster's centre in
    the units clustered: standardised by default), ``centres`` (the same in the series' own units, by observations),
    ``within`` (each cluster's within-cluster sum of squares; ``inertia`` their total), ``sizes``, ``silhouette``
    (each observation's) and ``mean_silhouette``; the settings (``k``, ``by``, ``standardize``, ``starts``, ``seed``);
    ``inertias`` (every start's), ``iterations`` and ``converged`` (of the start kept); ``dropped`` (dates left out
    for missing values)."""

    labels: pd.Series
    centroids: pd.DataFrame
    centres: pd.DataFrame
    within: pd.Series
    sizes: pd.Series
    silhouette: pd.Series
    k: int
    by: str
    series: tuple[str, ...]
    standardize: bool
    starts: int
    seed: int
    inertias: tuple[float, ...]
    iterations: int
    converged: bool
    dropped: tuple[str, ...] = ()
    provenance: Any = None

    @property
    def inertia(self) -> float:
        """The within-cluster sum of squares, all clusters together (what the algorithm minimises)."""
        return float(self.within.sum())

    @property
    def mean_silhouette(self) -> float:
        return float(self.silhouette.mean())

    def _notes(self) -> list[str]:
        what = "dates" if self.by == "observations" else "series"
        notes = [f"{self.k} clusters of {len(self.labels)} {what}; {'standardised' if self.standardize else 'raw'} values; "
                 f"best of {self.starts} k-means++ starts (seed {self.seed}).",
                 f"Within-cluster sum of squares {self.inertia:.4f}; mean silhouette {self.mean_silhouette:.4f}."]
        if self.dropped:
            notes.append(f"Left out for missing values: {len(self.dropped)} dates ({', '.join(self.dropped[:6])}{'...' if len(self.dropped) > 6 else ''}).")
        if not self.converged:
            notes.append(f"Not converged in {self.iterations} rounds: raise max_iter.")
        return notes

    def summary(self) -> Table:
        """Each cluster's size, within-cluster sum of squares, mean silhouette and centre."""
        sil = self.silhouette.groupby(self.labels).mean()
        frame = pd.DataFrame({"size": self.sizes, "within SS": self.within, "silhouette": sil}).join(self.centroids)
        frame.index = [f"cluster {c}" for c in frame.index]
        frame.index.name = "cluster"
        return Table.from_frame(frame, title="K-means clusters", notes=self._notes())

    def labels_table(self) -> Table:
        """Each date's (or series') cluster and silhouette."""
        frame = pd.DataFrame({"cluster": self.labels.astype(int), "silhouette": self.silhouette})
        frame.index = [str(i) for i in frame.index]
        frame.index.name = "date" if self.by == "observations" else "series"
        return Table.from_frame(frame, title="Clusters")

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The cluster of each date (or series) and its silhouette."""
        if view is not None:  # a view by its title, as the window shows it
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return pd.DataFrame({"cluster": self.labels.astype(int), "silhouette": self.silhouette})

    def regime(self) -> pd.Series:
        """The clusters as a series by date, for a regime band (by observations only)."""
        if self.by != "observations":
            raise SpecificationError("clusters of series have no dates: cluster by observations for regimes over time")
        return self.labels.astype(float).rename("cluster")

    def centroid_plot(self) -> Figure:
        """The centres as a heatmap: clusters down the side, the series (or dates) across."""
        from .figures import heatmap_figure

        frame = self.centroids.copy()
        frame.index = [f"cluster {c}" for c in frame.index]
        if self.by == "series":
            frame.columns = [str(c) for c in frame.columns]
        return heatmap_figure(frame, title="Cluster centres", label="standardised" if self.standardize else "",
                              annotate=frame.size <= 400, scale="table")

    def plot(self) -> Figure:
        """By observations, the cluster of each date as a step line with the silhouette; by series, each series'
        silhouette by cluster."""
        from .figures import Bars, Figure, Line, Panel

        if self.by == "observations":
            labels = Panel((Line(self.labels.astype(float), "cluster", step=True),), title="Cluster of each date", legend=False,
                           ylabel="cluster")
            sil = Panel((Bars(self.silhouette, "silhouette"),), title="Silhouette", legend=False)
            return Figure((labels, sil), title=f"K-means: {self.k} clusters")
        order = self.labels.sort_values(kind="stable").index
        names = [f"{s} ({int(self.labels[s])})" for s in order]
        return Figure((Panel((Bars(pd.Series(self.silhouette[order].to_numpy(), index=names), "silhouette", horizontal=True),),
                             title="Silhouette of each series (its cluster)", legend=False),),
                      title=f"K-means: {self.k} clusters of series")

    def __repr__(self) -> str:
        return f"<KMeansClusters: {self.k} clusters of {len(self.labels)} {'dates' if self.by == 'observations' else 'series'}, mean silhouette {self.mean_silhouette:.3f}>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


@dataclass(frozen=True, eq=False)
class KMeansChoice:
    """K-means for each k: ``table`` (k, within-cluster sum of squares, its fall from k - 1, mean silhouette), the
    ``best`` k by silhouette, and ``fits`` (each k's clusters)."""

    table_frame: pd.DataFrame
    fits: dict[int, KMeansClusters]
    provenance: Any = field(default=None, repr=False)  # the fits' data and sample, with the choice of k under its method (pymetrix.metadata.Provenance)

    @property
    def best(self) -> int:
        """The k with the highest mean silhouette."""
        return int(self.table_frame["silhouette"].idxmax())

    def table(self) -> Table:
        return Table.from_frame(self.table_frame, title="Choosing the number of clusters",
                                notes=[f"Highest mean silhouette at k = {self.best}.",
                                       "Elbow: where the within-cluster sum of squares stops falling steeply."])

    def summary(self) -> Table:
        return self.table()

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:  # a view by its title, as the window shows it
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.table_frame.copy()

    def plot(self) -> Figure:
        """The elbow (within-cluster sum of squares by k) and the mean silhouette by k."""
        from .figures import Figure, Line, Panel

        t = self.table_frame
        ks = pd.Index(t.index.astype(float), name="k")
        elbow = Panel((Line(pd.Series(t["within SS"].to_numpy(), index=ks), "within SS"),), title="Within-cluster sum of squares",
                      xlabel="k", legend=False)
        sil = Panel((Line(pd.Series(t["silhouette"].to_numpy(), index=ks), "silhouette"),), title="Mean silhouette", xlabel="k",
                    legend=False)
        return Figure((elbow, sil), title="Choosing k", columns=2, height=3.2)

    def __repr__(self) -> str:
        return f"<KMeansChoice: k = {', '.join(str(k) for k in self.table_frame.index)}; best by silhouette {self.best}>"

    def _repr_html_(self) -> str:
        return self.table()._repr_html_()


# -- the functions -----------------------------------------------------------------------------------------------------


def _matrix(data: Any, series: Sequence[str], by: str, standardize: bool, missing: str,
            span: Any) -> tuple[np.ndarray, pd.Index, list[str], pd.DataFrame, tuple[str, ...], pd.Series, pd.Series]:
    from .data import Dataset

    if by not in ("observations", "series"):
        raise SpecificationError(f"by is 'observations' (cluster the dates) or 'series' (cluster the series), not {by!r}")
    if missing not in ("drop", "refuse"):
        raise SpecificationError(f"missing is 'drop' or 'refuse', not {missing!r}")
    names = list(series)
    if isinstance(data, Dataset):
        unknown = [n for n in names if n not in data.names]
        if unknown:
            raise NotFoundError(f"no series {', '.join(unknown)} in the data")
        frame = data.frame[data.sample_mask(span)][names].astype(float)
    elif isinstance(data, pd.DataFrame):
        frame = data[names].astype(float)
    else:
        raise SpecificationError(f"give a Dataset or a DataFrame, not {type(data).__name__}")
    gaps = frame.isna().any(axis=1)
    dropped = tuple(str(i) for i in frame.index[gaps.to_numpy()])
    if dropped and missing == "refuse":
        raise SpecificationError(f"{len(dropped)} dates have a missing value ({', '.join(dropped[:4])}...): drop them "
                                 "(missing='drop') or fill them first")
    frame = frame[~gaps.to_numpy()]
    if len(frame) < 3:
        raise SpecificationError(f"{len(frame)} complete dates: too few to cluster")
    mean, sd = frame.mean(), frame.std(ddof=1)
    if by == "observations":
        if standardize:
            if (sd <= 0).any():
                raise SpecificationError(f"{', '.join(sd.index[sd <= 0])} does not vary: it cannot be standardised")
            X = ((frame - mean) / sd).to_numpy()
        else:
            X = frame.to_numpy()
        return X, frame.index, names, frame, dropped, mean, sd
    if standardize:
        if (sd <= 0).any():
            raise SpecificationError(f"{', '.join(sd.index[sd <= 0])} does not vary: it cannot be standardised")
        X = ((frame - mean) / sd).to_numpy().T
    else:
        X = frame.to_numpy().T
    return X, pd.Index(names), [str(i) for i in frame.index], frame, dropped, mean, sd


def _relabel(labels: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Clusters numbered 1 to k in the order they first appear."""
    order = list(dict.fromkeys(labels.tolist()))
    order += [j for j in range(len(C)) if j not in order]
    new = {old: i for i, old in enumerate(order)}
    return np.array([new[x] for x in labels]) + 1, C[order]


def _fit(X: np.ndarray, k: int, starts: int, seed: int, max_iter: int) -> tuple[np.ndarray, np.ndarray, float, tuple[float, ...], int, bool]:
    if not 2 <= k <= len(X) - 1:
        raise SpecificationError(f"k is between 2 and {len(X) - 1} (one less than the observations clustered), not {k}")
    if starts < 1 or max_iter < 1:
        raise SpecificationError("starts and max_iter are at least 1")
    from ._random import generator

    rng = generator(seed)  # the session's generator (pymetrix.set_random_generator), seeded
    best = None
    inertias = []
    for _ in range(int(starts)):
        found = lloyd(X, _plus_plus(X, k, rng), int(max_iter))
        inertias.append(found[2])
        if best is None or found[2] < best[2] - 1e-12 * max(1.0, abs(best[2])):
            best = found
    assert best is not None
    labels, C, inertia, rounds, converged = best
    return labels, C, inertia, tuple(inertias), rounds, converged


@maturity("beta")
@api("pymetrix:kmeans")
def kmeans(data: Any, series: Sequence[str], k: int = 3, standardize: bool = True, starts: int = 10, seed: int = 0,
           max_iter: int = 300, by: Literal["observations", "series"] = "observations", span: tuple[Any, Any] | None = None,
           missing: Literal["drop", "refuse"] = "drop") -> KMeansClusters:
    """K-means clusters of the dates (``by="observations"``: regimes) or of the ``series`` (by their standardised
    paths) of ``data`` over ``span``: ``k`` clusters, the best of ``starts`` k-means++ starts drawn with ``seed``,
    each iterated at most ``max_iter`` rounds. See ``pymetrix.clusters``."""
    X, rows, columns, frame, dropped, mean, sd = _matrix(data, series, by, standardize, missing, span)
    labels, C, inertia, inertias, rounds, converged = _fit(X, int(k), int(starts), int(seed), int(max_iter))
    labels, C = _relabel(labels, C)
    ids = np.arange(1, int(k) + 1)
    within = pd.Series([float(((X[labels == j] - C[j - 1]) ** 2).sum()) for j in ids], index=ids, name="within SS")
    sizes = pd.Series([int((labels == j).sum()) for j in ids], index=ids, name="size")
    centroids = pd.DataFrame(C, index=pd.Index(ids, name="cluster"), columns=columns)
    if by == "observations" and standardize:
        centres = centroids * sd.to_numpy() + mean.to_numpy()
    else:
        centres = centroids.copy()
    sil = silhouette_samples(X, labels)
    prov = None
    from .data import Dataset

    if isinstance(data, Dataset):
        from ._capture import provenance_for

        prov = provenance_for({"k": int(k), "by": by, "standardize": standardize, "starts": int(starts), "seed": int(seed)}, data,
                              list(series), frame.index, frame, [], {"type": "k-means", "algorithm": "Lloyd, k-means++ starts"},
                              converged=converged, seed=int(seed), span=span)
    return KMeansClusters(pd.Series(labels, index=rows, name="cluster"), centroids, centres, within, sizes,
                          pd.Series(sil, index=rows, name="silhouette"), int(k), by, tuple(series), bool(standardize), int(starts),
                          int(seed), inertias, rounds, converged, dropped, prov)


@maturity("beta")
@api("pymetrix:kmeans_k")
def kmeans_k(data: Any, series: Sequence[str], k: Sequence[int] = (2, 3, 4, 5, 6, 7, 8), standardize: bool = True, starts: int = 10,
             seed: int = 0, max_iter: int = 300, by: Literal["observations", "series"] = "observations",
             span: tuple[Any, Any] | None = None, missing: Literal["drop", "refuse"] = "drop") -> KMeansChoice:
    """K-means for each number of clusters in ``k``: the within-cluster sum of squares (the elbow) and the mean
    silhouette, to choose k; each fit as ``kmeans`` makes it with the same seed."""
    ks = sorted({int(x) for x in k})
    if not ks:
        raise SpecificationError("give the numbers of clusters to try, e.g. range(2, 9)")
    fits = {j: kmeans(data, series, k=j, standardize=standardize, starts=starts, seed=seed, max_iter=max_iter, by=by, span=span, missing=missing) for j in ks}
    frame = pd.DataFrame({"within SS": [fits[j].inertia for j in ks], "silhouette": [fits[j].mean_silhouette for j in ks]},
                         index=pd.Index(ks, name="k"))
    frame.insert(1, "fall in within SS", frame["within SS"].shift(1) - frame["within SS"])
    from dataclasses import replace

    from ._capture import derived_provenance

    prov = derived_provenance(fits[ks[0]].provenance, type="k-means for each k", k=ks, choice="the mean silhouette (and the elbow)")
    if prov is not None:
        prov = replace(prov, spec={**dict(prov.spec), "k": ks})
    return KMeansChoice(frame, fits, prov)
