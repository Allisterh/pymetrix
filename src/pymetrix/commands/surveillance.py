"""Surveillance heatmap and k-means dialogs: Data → Statistics → Surveillance heatmap… (pymetrix.heatmap), Estimate → Clusters →
K-means clusters… and Number of clusters (k-means)… (pymetrix.clusters)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from .registry import Command, Widget, command
from .._positional import positional

if TYPE_CHECKING:
    from .session import Session

_TOPICS: tuple[str, ...] = ("surveillance-heatmaps",)
_CLUSTER_TOPICS: tuple[str, ...] = ("k-means-clusters", "surveillance-heatmaps")
_EXAMPLE = """
    from pymetrix import Dataset, kmeans, surveillance_heatmap

    monthly = Dataset.example("sample_monthly").with_series(gip="1200*dlog(ip)", gr="1200*dlog(retail)", gemp="1200*dlog(emp)")
"""


def _names(text: str) -> list[str]:
    return [s.strip() for s in text.replace(";", ",").split(",") if s.strip()]


def _span(start: str, end: str) -> tuple[str | None, str | None] | None:
    return (start or None, end or None) if start or end else None


def _numbers(text: str) -> list[float]:
    return [float(x) for x in _names(text)]


def _groups(text: str) -> dict[str, list[str]]:
    """``activity: gip gr; labour: gemp`` -> {"activity": ["gip", "gr"], "labour": ["gemp"]}."""
    out: dict[str, list[str]] = {}
    for part in [p.strip() for p in text.split(";") if p.strip()]:
        name, colon, members = part.partition(":")
        out[name.strip()] = [m.strip() for m in members.replace(",", " ").split() if m.strip()] if colon else []
    return out


def _labels(text: str) -> dict[str, str]:
    """``gip: Industrial production; gemp: Employment`` -> {"gip": "Industrial production", "gemp": "Employment"}."""
    out: dict[str, str] = {}
    for part in [p.strip() for p in text.split(";") if p.strip()]:
        name, colon, label = part.partition(":")
        if not colon or not name.strip() or not label.strip():
            from ..errors import SpecificationError

            raise SpecificationError(f"write the labels as series: name, separated by semicolons, not {part!r}")
        out[name.strip()] = label.strip()
    return out


def _datasets(session: Session, *names: str) -> list[str]:
    from ..data import Dataset

    return [f"no dataset named {n!r}" for n in names if n and not isinstance(session.objects.get(n), Dataset)]


def _available(session: Session, *names: str) -> set[str]:
    from ..data import Dataset

    out: set[str] = set()
    for n in names:
        obj = session.objects.get(n)
        if isinstance(obj, Dataset):
            out |= set(obj.names)
    return out


@positional()
@command(menu="Data/Surveillance heatmap...")
@dataclass(frozen=True)
class MakeSurveillanceHeatmap(Command):
    """A surveillance heatmap: indicators down the side, dates across, each reading coloured by how unusual it is.

    Each series is normalised over its own history: a z-score, a robust z-score (median and median absolute
    deviation), a percentile rank (0 to 100), its level, or its gap from a trend; over a rolling window, every period up
    to each date (Window: 0), or a fixed reference period. Higher is better for flips the series where a high reading is
    good (growth, surveys), so red means worse on every row. Groups (activity: gip gr; labour: gemp) add each group's
    average and a composite row, the average of the groups or weighted by the first principal component. Thresholds
    (10, 25, 75, 90) colour by bands instead of a continuous scale. Order by clustering puts series that move together
    next to each other. Data of another frequency puts quarterly series on the monthly calendar (or monthly on a
    quarterly one). K-means clusters, or regime series such as a recession dummy, are drawn as bands above the dates.
    The window shows the heatmap, each indicator's latest reading with its change over 3, 6 and 12 periods, the tables
    of normalised values and readings (exported to Excel, Word and HTML with coloured cells), and the composite's
    weights. The settings are kept: refreshing the data draws the same heatmap on the new figures.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = _EXAMPLE + """
    hm = surveillance_heatmap(monthly, ["gip", "gr", "gemp", "pmi"], normalise="pctrank", window=60,
                              higher_is_worse={"gip": False, "gr": False, "gemp": False, "pmi": False}, last=36)
    hm.latest_table()      # each indicator's latest reading, where it stands, and how that changed
    hm.plot()
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Graph", "the heatmap: rows the indicators, group averages and composite; columns the dates; bands above for regimes"),
        ("Latest", "each row's latest reading, its normalised value and its change over 3, 6 and 12 periods, coloured"),
        ("Latest heatmap", "the latest normalised readings as one column of colours"),
        ("Normalised", "the normalised values, coloured as the heatmap colours them"),
        ("Readings", "the readings themselves on the heatmap's calendar"),
        ("Graph: <group>", "with groups and more than 20 rows, the heatmap of each group's rows alone"),
        ("About", "how the heatmap is made, when its About text is given"),
    )
    topics: ClassVar[tuple[str, ...]] = _TOPICS

    series: Annotated[str, Widget("series", depends_on="data", multiple=True, ordered=True, help="the indicators, in the order to show them")]
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    normalise: Annotated[Literal["zscore", "robust_zscore", "pctrank", "level", "gap"],
                         Widget("choice", help="how unusual each reading is: its z-score, robust z-score, percentile rank (0 to 100), "
                                               "its level, or its gap from a trend")] = "zscore"
    window: Annotated[int, Widget("number", min=0, max=1000, help="periods each reading is compared with; 0 = every period up to it")] = 0
    higher_is_better: Annotated[str, Widget("text", help="the series where a high reading is good (growth, surveys), flipped so red means worse; "
                                                         "e.g. gip, pmi")] = ""
    groups: Annotated[str, Widget("text", help="name: series for each group, e.g. activity: gip gr; labour: gemp; adds group "
                                               "averages and a composite")] = ""
    order: Annotated[Literal["given", "group", "cluster"], Widget("choice", help="rows as listed, by group, or by clustering their "
                                                                                 "correlations (series that move together side by side)")] = "given"
    thresholds: Annotated[str, Widget("text", help="cut-offs that colour by bands, e.g. 10, 25, 75, 90 for percentile ranks; empty = "
                                                   "a continuous scale")] = ""
    last: Annotated[int, Widget("number", min=0, max=10000, help="show only the last n periods; 0 = all (the normalising still uses "
                                                                 "the whole history)")] = 0
    max_age: Annotated[int, Widget("number", min=0, max=10000, advanced=True,
                                   help="leave readings older than this many periods out of the group averages and the composite "
                                        "(a quarterly figure carried forward, a series that stopped); 0 = keep them all")] = 0
    clusters: Annotated[str, Widget("object", source="KMeansClusters", help="k-means clusters of the dates, drawn as a band above them")] = ""
    regime_series: Annotated[str, Widget("text", help="series drawn as bands above the dates, e.g. a recession dummy")] = ""
    more_data: Annotated[str, Widget("object", source="Dataset", help="a dataset of another frequency (quarterly beside monthly)")] = ""
    start: Annotated[str, Widget("period", group="Sample")] = ""
    end: Annotated[str, Widget("period", group="Sample")] = ""
    reference_start: Annotated[str, Widget("period", group="Reference period", help="normalise against this period's readings instead "
                                                                                    "of a window")] = ""
    reference_end: Annotated[str, Widget("period", group="Reference period", help="the reference period's last date")] = ""
    composite: Annotated[Literal["auto", "equal", "pca", "none"],
                         Widget("choice", advanced=True, help="the composite row: the average of the groups, weighted by the first "
                                                              "principal component, or none; automatic: an average when there are groups")] = "auto"
    gap_filter: Annotated[Literal["hp", "hamilton", "mean"], Widget("choice", advanced=True, help="the trend a gap is measured from")] = "hp"
    frequency: Annotated[str, Widget("text", advanced=True, help="the calendar: M, Q; empty = the highest frequency of the data")] = ""
    fill: Annotated[Literal["repeat", "once", "latest"],
                    Widget("choice", advanced=True, help="a lower-frequency reading on the calendar: in each period of its own, in its "
                                                         "last only, or from its release until the next")] = "repeat"
    changes: Annotated[str, Widget("text", advanced=True, help="periods over which the latest table shows changes")] = "3, 6, 12"
    labels: Annotated[str, Widget("text", advanced=True, help="the rows' names as shown, series: name for each, e.g. "
                                                       "gip: Industrial production; gemp: Employment; empty = the series' names")] = ""
    colours: Annotated[Literal["auto", "RdBu_r", "Reds", "Blues", "Greens", "Greys"],
                       Widget("choice", advanced=True, help="the colour scale; automatic: blue to red around zero when readings "
                                                            "fall either side of it, blues otherwise")] = "auto"
    legend: Annotated[str, Widget("text", advanced=True, help="what the colours show, in words, e.g. rules that flag a surge (0 to 4); "
                                                       "empty = the normalisation's name")] = ""
    note: Annotated[str, Widget("text", advanced=True, help="a note shown under the graph and the tables: how to read it, what to "
                                                     "look at next")] = ""
    about: Annotated[str, Widget("multiline", advanced=True, help="how the heatmap is made, for its About view: the definitions, "
                                                           "the data and their caveats (a blank line between paragraphs)")] = ""
    annotate: Annotated[bool, Widget("checkbox", advanced=True, help="write each value in its cell (small heatmaps)")] = False
    date_format: Annotated[str, Widget("text", advanced=True, help="how dates are written under the cells, e.g. %b %y; empty = as periods")] = ""
    title: Annotated[str, Widget("text", advanced=True, help="the heatmap's title; empty = Surveillance heatmap")] = ""
    name: str = "heatmap"
    calendar: Annotated[str, Widget("object", source="ReleaseCalendar", advanced=True, empty="fixed publication lags",
                                    help="with Fill latest: each lower-frequency reading from its actual release day (Release "
                                         "calendar from a table…); empty = each series' fixed publication lag")] = ""

    def validate(self, session: Session) -> list[str]:
        errors = _datasets(session, self.data, self.more_data)
        if errors:
            return errors
        known = _available(session, self.data, self.more_data)
        names = _names(self.series)
        if not names:
            return ["choose the series to show"]
        errors += [f"no series {n!r} in the data" for n in names if n not in known]
        errors += [f"{n!r} (higher is better) is not among the series shown" for n in _names(self.higher_is_better) if n not in names]
        for g, members in _groups(self.groups).items():
            if not members:
                errors.append(f"write each group as name: series, e.g. {g}: {' '.join(names[:2])}")
            errors += [f"group {g}: {m!r} is not among the series shown" for m in members if m not in names]
        try:
            cuts = _numbers(self.thresholds)
            if cuts != sorted(cuts):
                errors.append("thresholds go from the lowest to the highest")
        except ValueError:
            errors.append(f"thresholds are numbers separated by commas, e.g. 10, 25, 75, 90, not {self.thresholds!r}")
        try:
            if any(int(float(c)) < 1 for c in _names(self.changes)):
                errors.append("changes are numbers of periods, at least 1")
        except ValueError:
            errors.append(f"changes are numbers of periods separated by commas, e.g. 3, 6, 12, not {self.changes!r}")
        if self.window == 1:
            errors.append("a window of at least 2 periods (0: every period up to each date)")
        if self.normalise == "gap" and self.gap_filter == "mean" and not self.window:
            errors.append("a gap from a trailing mean needs the window")
        try:
            errors += [f"{n!r} (a label) is not among the series shown" for n in _labels(self.labels) if n not in names]
        except ValueError:
            errors.append(f"write the labels as series: name, separated by semicolons, not {self.labels!r}")
        if self.order == "group" and not _groups(self.groups):
            errors.append("ordering by group needs the groups")
        if self.clusters:
            from ..clusters import KMeansClusters

            obj = session.objects.get(self.clusters)
            if not isinstance(obj, KMeansClusters):
                errors.append(f"no k-means clusters named {self.clusters!r}")
            elif obj.by != "observations":
                errors.append(f"{self.clusters} clusters series, not dates: cluster by observations for a band")
        errors += [f"no series {n!r} in the data for a band" for n in _names(self.regime_series) if n not in known]
        if self.calendar:
            from ..release_calendar import ReleaseCalendar

            if not isinstance(session.objects.get(self.calendar), ReleaseCalendar):
                errors.append(f"no release calendar named {self.calendar!r}")
            elif self.fill != "latest":
                errors.append("a release calendar dates each reading from its release: choose Fill latest, or leave the calendar empty")
        return errors

    def _spec(self) -> Any:
        from ..heatmap import SurveillanceSpec

        names = _names(self.series)
        better = _names(self.higher_is_better)
        groups = _groups(self.groups)
        return SurveillanceSpec(
            tuple(names), normalise=self.normalise, window=self.window or None,
            reference=_span(self.reference_start, self.reference_end), gap_filter=self.gap_filter,
            higher_is_worse={n: False for n in better} if better else True, thresholds=tuple(_numbers(self.thresholds)),
            groups=groups or None, composite=None if self.composite == "auto" else self.composite, order=self.order,
            frequency=self.frequency.strip() or None, fill=self.fill, last=self.last or None,
            changes=tuple(int(float(c)) for c in _names(self.changes)), dendrogram=self.order == "cluster", annotate=self.annotate,
            date_format=self.date_format, title=self.title, cmap="" if self.colours == "auto" else self.colours,
            labels=_labels(self.labels) or None, legend=self.legend.strip(), note=self.note.strip(), about=self.about.strip(),
            max_age=self.max_age or None)

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        data: Any = [Ref(self.data), Ref(self.more_data)] if self.more_data else Ref(self.data)
        bands: list[Any] = ([Ref(self.clusters)] if self.clusters else []) + _names(self.regime_series)
        regimes = None if not bands else bands[0] if len(bands) == 1 else bands
        extra = {"calendar": Ref(self.calendar)} if self.calendar else {}  # written only when set: older steps replay unchanged
        return make_call("pymetrix:surveillance_spec.draw", self._spec(), output=self.name, recorded_by=self.command_id, data=data,
                         span=_span(self.start, self.end), regimes=regimes, **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Estimate/K-means clusters...")
@dataclass(frozen=True)
class FitKMeans(Command):
    """K-means cluster analysis: dates grouped into regimes, or series grouped by how they move.

    By observations, each date is a point whose coordinates are the series, and k-means puts dates with similar
    readings in the same cluster: regimes over time (expansion, slowdown, stress). By series, each series is a point
    whose coordinates are its standardised path, and series that move together share a cluster. Standardised (the
    default), each series counts equally whatever its units. The best of several k-means++ starts is kept, drawn with
    the seed, so the clusters are the same each time. The window shows each cluster's size, spread and centre, the
    cluster of each date with its silhouette (near 1: clearly in its cluster; near 0: between two), and the centres as
    a heatmap; Next ▸ draws the clusters as a band above a surveillance heatmap. Dates with a missing value are left out.
    Number of clusters (k-means)… helps choose k.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = _EXAMPLE + """
    km = kmeans(monthly, ["gip", "gr", "gemp", "pmi"], k=3)       # each month in one of three regimes
    km.summary(); km.labels.tail()
    surveillance_heatmap(monthly, ["gip", "gr", "gemp", "pmi"], regimes=km).plot()
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "each cluster's size, within-cluster sum of squares, mean silhouette and centre"),
        ("Graph", "the cluster of each date and its silhouette (by series: each series' silhouette)"),
        ("Centres", "the clusters' centres as a heatmap"),
        ("Clusters", "the cluster and silhouette of each date or series"),
    )
    topics: ClassVar[tuple[str, ...]] = _CLUSTER_TOPICS

    series: Annotated[str, Widget("series", depends_on="data", multiple=True, help="the series clustered on (two or more)")]
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    k: Annotated[int, Widget("number", min=2, max=50, label="Number of clusters", help="how many clusters; Number of clusters (k-means)… "
                                                                                     "helps choose")] = 3
    by: Annotated[Literal["observations", "series"], Widget("choice", help="cluster the dates (regimes over time) or the series "
                                                                         "(which move together)")] = "observations"
    standardize: Annotated[bool, Widget("checkbox", help="scale each series to mean 0 and standard deviation 1 first, so each counts "
                                                         "equally")] = True
    starts: Annotated[int, Widget("number", min=1, max=1000, help="k-means++ starts; the best is kept")] = 10
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, help="random seed for the starts: the same seed, the same clusters")] = 0
    start: Annotated[str, Widget("period", group="Sample")] = ""
    end: Annotated[str, Widget("period", group="Sample")] = ""
    max_iter: Annotated[int, Widget("number", min=1, max=100000, advanced=True, help="rounds of Lloyd's algorithm at most, per start")] = 300
    missing: Annotated[Literal["drop", "refuse"], Widget("choice", advanced=True, help="dates with a missing value: left out, or "
                                                                                     "stop with a message")] = "drop"
    name: str = "clusters"

    def validate(self, session: Session) -> list[str]:
        return _cluster_errors(session, self.data, self.series, self.by, [self.k])

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:kmeans", output=self.name, recorded_by=self.command_id, data=Ref(self.data),
                         series=_names(self.series), k=int(self.k), standardize=self.standardize, starts=int(self.starts),
                         seed=int(self.seed), max_iter=int(self.max_iter), by=self.by, span=_span(self.start, self.end), missing=self.missing)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


def _cluster_errors(session: Session, data: str, series: str, by: str, ks: list[int]) -> list[str]:
    from ..data import Dataset

    obj = session.objects.get(data)
    if not isinstance(obj, Dataset):
        return [f"no dataset named {data!r}"]
    names = _names(series)
    errors = [f"no series {n!r} in {data}" for n in names if n not in obj.names]
    if len(names) < 2:
        errors.append("choose at least two series")
    if by == "series" and max(ks) >= len(names):
        errors.append(f"at most {len(names) - 1} clusters of {len(names)} series")
    return errors


@positional()
@command(menu="Estimate/Number of clusters (k-means)...")
@dataclass(frozen=True)
class ChooseKMeansClusters(Command):
    """How many k-means clusters: the fit for each number of clusters, to choose one.

    For each k from the smallest to the largest, the within-cluster sum of squares (it always falls as k rises: look
    for the elbow, where it stops falling steeply) and the mean silhouette (higher is better: the clusters are compact
    and apart). The window shows both by k and marks the k with the highest silhouette; then make the clusters with
    K-means clusters… and that k.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = _EXAMPLE + """
    from pymetrix import kmeans_k

    choice = kmeans_k(monthly, ["gip", "gr", "gemp", "pmi"], k=range(2, 9))
    choice.table(); choice.best
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "for each k: the within-cluster sum of squares, its fall from k - 1, and the mean silhouette"),
        ("Graph", "the elbow and the silhouette by k"),
    )
    topics: ClassVar[tuple[str, ...]] = _CLUSTER_TOPICS

    series: Annotated[str, Widget("series", depends_on="data", multiple=True, help="the series clustered on (two or more)")]
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    smallest: Annotated[int, Widget("number", min=2, max=50, help="the fewest clusters tried")] = 2
    largest: Annotated[int, Widget("number", min=2, max=50, help="the most clusters tried")] = 8
    by: Annotated[Literal["observations", "series"], Widget("choice", help="cluster the dates or the series")] = "observations"
    standardize: Annotated[bool, Widget("checkbox", help="scale each series to mean 0 and standard deviation 1 first")] = True
    starts: Annotated[int, Widget("number", min=1, max=1000, help="k-means++ starts for each k; the best is kept")] = 10
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, help="random seed for the starts")] = 0
    start: Annotated[str, Widget("period", group="Sample")] = ""
    end: Annotated[str, Widget("period", group="Sample")] = ""
    name: str = "cluster_choice"

    def validate(self, session: Session) -> list[str]:
        errors = _cluster_errors(session, self.data, self.series, self.by, [self.smallest, self.largest])
        if self.largest < self.smallest:
            errors.append("the most clusters tried is at least the fewest")
        return errors

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:kmeans_k", output=self.name, recorded_by=self.command_id, data=Ref(self.data),
                         series=_names(self.series), k=list(range(int(self.smallest), int(self.largest) + 1)),
                         standardize=self.standardize, starts=int(self.starts), seed=int(self.seed), by=self.by,
                         span=_span(self.start, self.end))

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()
